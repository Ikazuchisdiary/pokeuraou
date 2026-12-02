"""The value net's training step as one CUDA graph, replayed once per batch.

Eager training on the card is bound by the CPU, not the card: about 10 ms a step of 1,024
rows, nearly all of it Python and kernel launches -- a dozen small host-to-device copies
per batch, widening each packed array, the forward and backward of a small net, clipping,
AdamW and a `loss.item()` that waits for the card every step. This module keeps the
arithmetic and removes the launches:

* `FlatLayout`: every array a step reads -- the inputs (packed as `load_dataset` holds
  them), the fitted target, the row weight and each auxiliary target -- is gathered for a
  batch by worker threads into one pinned host buffer and crosses to the card as one copy.
  The packed columns are widened on the card (`PackedFloat.widen`, the same code
  `Dataset.tensors` runs), so a step sees the same tensors bit for bit.
* `GraphRunner`: unpacking, the forward, the loss, the backward and the clipping are
  captured once and replayed per batch. The training loss is summed on the card and read
  once per epoch.
* The optimiser, its schedule and the moving average stay outside the graph, as the eager
  loop builds and steps them: the same `torch.optim.AdamW` and `OneCycleLR`, stepped after
  each replay. OneCycleLR moves AdamW's beta1 as well as its learning rate every step, and
  no AdamW in torch 2.11 can read a beta1 that changes under a graph: fused AdamW bakes it
  in as a number at capture (silently freezing the momentum half of the schedule), and the
  capturable foreach one reads a tensor beta1 with `.item()`, which capture refuses. Out
  of the graph the step costs a few hundred microseconds of the CPU, which run while the
  card works on the replay.

The batches, their order, the hyperparameters and the trailing partial batch (left out, as
in the eager loop) are unchanged, and so are the kernels: the two runs differ only where
the card itself is not deterministic (atomic adds in the embeddings' backward).

`value.train` uses this on a CUDA device unless told not to (`--no-cuda-graph`) or a
feature needs the host per batch (`eligible`).
"""

from __future__ import annotations

import collections
import concurrent.futures
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from .packed import PackedFloat

#: Eager steps (on a side stream, as CUDA graph capture asks) before the capture. They are
#: real training steps on the first batches, run by the same code the graph records.
WARMUP_STEPS = 3
#: Threads gathering batches into pinned buffers. Four hid the gather behind the card in
#: phase-0 profiling at 1,024 rows; more adds nothing there.
WORKERS = 4

_TORCH_DTYPES = {
    np.dtype(np.uint8): torch.uint8,
    np.dtype(np.int8): torch.int8,
    np.dtype(np.int16): torch.int16,
    # uint16 codes cross as int16 and are read back as unsigned (`FlatLayout.unpack`).
    np.dtype(np.uint16): torch.int16,
    np.dtype(np.int32): torch.int32,
    np.dtype(np.int64): torch.int64,
    np.dtype(np.float32): torch.float32,
    np.dtype(np.float64): torch.float64,
}
_ALIGN = 16
_ID_KEYS = ("species", "ability", "item", "moves")
_FLOAT_KEYS = ("mon", "mask", "side", "field")


def eligible(
    device: torch.device, *, swap_slots: Any, rows: int, batch_size: int
) -> str | None:
    """None when `value.train` can run its steps as a CUDA graph, else the reason not."""
    if torch.device(device).type != "cuda":
        return "not a CUDA device"
    if swap_slots is not None:
        return "--swap-slots draws each row's arrangement on the host per batch"
    if rows < batch_size:
        return "fewer training rows than one batch"
    return None


class _Slot:
    """One array's rows inside the flat batch buffer."""

    __slots__ = ("array", "form", "key", "nbytes", "np_dtype", "offset", "tail", "torch_dtype")

    def __init__(self, key: str, form: int | None, array: Any, offset: int, batch: int) -> None:
        self.key = key
        self.form = form
        self.array = array
        self.np_dtype = np.dtype(array.dtype)
        if self.np_dtype not in _TORCH_DTYPES:
            raise TypeError(f"{key}: no flat form for dtype {self.np_dtype}")
        self.torch_dtype = _TORCH_DTYPES[self.np_dtype]
        self.tail = tuple(int(n) for n in array.shape[1:])
        self.offset = offset
        self.nbytes = batch * int(np.prod(self.tail, dtype=np.int64)) * self.np_dtype.itemsize


class FlatLayout:
    """Where each array's rows of one batch sit in a single byte buffer.

    `fill` gathers a batch on the host into such a buffer; `unpack` reads a copy of it on
    any device back into the batch `Dataset.tensors` returns (the same tensors, bit for
    bit) and the per-row `extras` (each as `torch.from_numpy(array[index])` would give).
    """

    def __init__(self, dataset: Any, batch_size: int, extras: dict[str, np.ndarray]) -> None:
        self.batch_size = batch_size
        self.packed: dict[str, PackedFloat] = {}
        self.slots: list[_Slot] = []
        at = 0

        def add(key: str, form: int | None, array: Any) -> None:
            nonlocal at
            at = -(-at // _ALIGN) * _ALIGN
            slot = _Slot(key, form, array, at, batch_size)
            self.slots.append(slot)
            at += slot.nbytes

        e = dataset.encoded
        for key in _ID_KEYS:
            add(key, None, getattr(e, key))
        for key in _FLOAT_KEYS:
            array = getattr(e, key)
            if isinstance(array, PackedFloat):
                self.packed[key] = array
                for form in array.forms():
                    add(key, form, array.parts[form])
            else:
                add(key, None, array)
        for key, array in extras.items():
            if len(array) != len(dataset):
                raise ValueError(f"extra {key!r} has {len(array)} rows, the dataset {len(dataset)}")
            add("extra:" + key, None, array)
        self.nbytes = -(-at // _ALIGN) * _ALIGN

    def fill(self, buffer: np.ndarray, index: np.ndarray) -> None:
        """Writes the rows `index` (one batch) of every array into `buffer` (uint8)."""
        if len(index) != self.batch_size:
            raise ValueError(f"a flat batch is {self.batch_size} rows, not {len(index)}")
        for s in self.slots:
            out = buffer[s.offset : s.offset + s.nbytes].view(s.np_dtype)
            # mode="clip": the indices are in range, and "raise" would buffer `out`.
            np.take(s.array, index, axis=0, out=out.reshape(self.batch_size, *s.tail), mode="clip")

    def unpack(self, flat: Tensor) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """(the batch, the extras) from a filled buffer, as tensors on `flat`'s device."""
        device = flat.device
        batch: dict[str, Tensor] = {}
        extras: dict[str, Tensor] = {}
        parts: dict[str, dict[int, Tensor]] = collections.defaultdict(dict)
        for s in self.slots:
            view = flat[s.offset : s.offset + s.nbytes].view(s.torch_dtype)
            view = view.view(self.batch_size, *s.tail)
            if s.np_dtype == np.uint16:
                view = view.to(torch.int32) & 0xFFFF
            if s.key in _ID_KEYS:
                batch[s.key] = view.long()
            elif s.key.startswith("extra:"):
                extras[s.key[len("extra:") :]] = view
            elif s.form is None:
                batch[s.key] = view
            else:
                parts[s.key][s.form] = view
        for key, array in self.packed.items():
            batch[key] = array.widen(parts[key], device)
        return {k: batch[k] for k in (*_ID_KEYS, *_FLOAT_KEYS)}, extras


class GraphRunner:
    """The captured step of one `value.train` run, and the threads that feed it.

    `loss_of(batch, extras)` is the step's loss, the same function the eager loop calls.
    `after_step()` runs after each replay, outside the graph: the optimiser step, the
    schedule and the moving average, as the eager loop runs them after its backward.
    ``clip`` is the gradients' norm the graph clips to; None leaves them unclipped, for an
    `after_step` that adds gradients of its own before it clips (`tools/train_vpq.py`).
    """

    def __init__(
        self,
        net: nn.Module,
        layout: FlatLayout,
        loss_of: Callable[[dict[str, Tensor], dict[str, Tensor]], Tensor],
        after_step: Callable[[], None],
        *,
        device: torch.device,
        workers: int = WORKERS,
        clip: float | None = 1.0,
    ) -> None:
        self.net = net
        self.clip = clip
        self.layout = layout
        self.loss_of = loss_of
        self.after_step = after_step
        self.device = torch.device(device)
        self.flat = torch.empty(layout.nbytes, dtype=torch.uint8, device=self.device)
        self.loss_sum = torch.zeros((), dtype=torch.float64, device=self.device)
        self.side = torch.cuda.Stream(self.device)
        self.graph: torch.cuda.CUDAGraph | None = None
        self.steps = 0
        self.replays = 0
        # Two buffers per worker plus two, so the gather runs ahead while the card works.
        self.ring = [
            torch.empty(layout.nbytes, dtype=torch.uint8, pin_memory=True)
            for _ in range(2 * workers + 2)
        ]
        self.events: list[torch.cuda.Event | None] = [None] * len(self.ring)
        self.pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="value-gather"
        )

    def _gather(self, slot: int, index: np.ndarray, after: torch.cuda.Event | None) -> int:
        if after is not None:
            after.synchronize()  # the last copy out of this buffer has finished
        self.layout.fill(self.ring[slot].numpy(), index)
        return slot

    def _gradients(self) -> None:
        """What the graph holds: the batch's loss and its clipped gradients.

        The gradients are set to None and made afresh, as the eager loop's `zero_grad` does;
        under capture they come from the graph's own memory, so after it every parameter's
        `.grad` is the tensor each replay writes and the optimiser outside reads.
        """
        batch, extras = self.layout.unpack(self.flat)
        loss = self.loss_of(batch, extras)
        self.net.zero_grad(set_to_none=True)
        loss.backward()
        if self.clip is not None:
            nn.utils.clip_grad_norm_(self.net.parameters(), self.clip)
        self.loss_sum.add_(loss.detach().to(torch.float64) * self.layout.batch_size)

    def _run(self) -> None:
        if self.steps < WARMUP_STEPS:
            current = torch.cuda.current_stream(self.device)
            self.side.wait_stream(current)
            with torch.cuda.stream(self.side):
                self._gradients()
            current.wait_stream(self.side)
        else:
            if self.graph is None:
                torch.cuda.synchronize(self.device)
                self.graph = torch.cuda.CUDAGraph()
                # Records the step; nothing runs until the replay below.
                with torch.cuda.graph(self.graph):
                    self._gradients()
            self.graph.replay()
            self.replays += 1
        self.after_step()
        self.steps += 1

    def epoch(self, order: np.ndarray) -> tuple[float, int]:
        """Trains on every whole batch of `order`; (the summed loss x rows, the rows)."""
        bs = self.layout.batch_size
        batches = [order[s : s + bs] for s in range(0, len(order) - bs + 1, bs)]
        ring = len(self.ring)
        self.loss_sum.zero_()
        pending: collections.deque[concurrent.futures.Future[int]] = collections.deque()
        submitted = 0
        current = torch.cuda.current_stream(self.device)
        for i in range(len(batches)):
            # Step j uses buffer j % ring; its last user, step j - ring, was copied out
            # before this point, and the gather waits for that copy's event.
            while submitted < min(len(batches), i + ring):
                slot = submitted % ring
                pending.append(
                    self.pool.submit(self._gather, slot, batches[submitted], self.events[slot])
                )
                submitted += 1
            slot = pending.popleft().result()
            self.flat.copy_(self.ring[slot], non_blocking=True)
            event = torch.cuda.Event()
            event.record(current)
            self.events[slot] = event
            self._run()
        return float(self.loss_sum.item()), len(batches) * bs

    def close(self) -> None:
        self.pool.shutdown(wait=True)
        if self.graph is not None:
            self.graph.reset()
            self.graph = None
