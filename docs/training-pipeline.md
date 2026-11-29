# 生成・学習・評価パイプライン

M-C 本番モデルの状態、自己対戦から学習・Q 更新・対戦評価までの現行手順をまとめる。世代ごとの詳細実績とレーティング履歴は `GENERATIONS.md` と `records/` を参照する。

---

## 1. 現行本番モデル（M-C）

| 役割 | モデルファイル | 概要・根拠 |
|---|---|---|
| 評価モデル（2 本アンサンブル） | `data/models/value-mc7.pt`<br>`data/models/value-mc7-s1.pt` | `value-mc7x2`（対戦評価名 `value-mc7wx2`）。gen-0〜6 + gen-7w（120 構築プール 399,998 局）の計 2,279,967 局・27,059,262 決定をゼロから 30 エポック学習。120 構築で `value-mc6x2` に SPRT(0, 10) H1（+11.8 Elo）。IKA-451 |
| Q 網 | `data/models/q-mc6.pt` | `value-mc6x2` の答えで学習（状態入力＋縛り列あり）。`value-mc7x2` 上で `q-mc7` は非劣性が決まらなかったため `q-mc6` を継続採用。IKA-438・IKA-451 |
| レーティング原点 | `hp-share/w12/hidden-bench` | M-B と M-C は別尺度。`inference-server --hp-share-arm`（`--baseline-hp-share`）で網を使わず HP 比を返す |

---

## 2. 推論サーバと生成（自己対戦）

1. `tools/generate_queue.py` が推論サーバ（`--served`）とワーカーを起動し、局をキュー配分する。
2. **ワーカー:** Rust の `pokeuraou-damage selfplay-worker`（`rust/src/worker.rs`）。1 局の仕事（`prepGame`、未解決組の選出計算、`playGame`、記録 1 行出力）をプロセス内で完結させる。
   - `tools/selfplay.py --rust-config` が設定を 1 回読み取り、`<out>/worker-config.json` を書き出す（`rustworker.py`）。
   - 生成ワーカーは生成の形（`q-nocover`・深さ 1）のみ実行し、研究用フラグや未対応設定は `argparse` または `rustworker.unsupported` で止める。
   - 乱数種は局番号で決まるため、中断後の再開は `tools/queue_restart.py` を使う。
   - 両席を構築プール（基本 65 構築、拡張時 120 構築）から引き、選出はその場で葉により解いて `selection-solved/` に共有する。
3. **推論サーバ:** Rust の `pokeuraou-damage inference-server`（CUDA 必須）。評価モデルと Q 網を `.rnet` に書き出し、`cudarc` で GPU 推論する。
   - CUDA 12 の `cublas64_12`・`nvrtc64_120_0`（Toolkit または `.venv` の `torch/lib`）が必要で、起動時に版を検証する。
   - 対人戦・検討モードも推論サーバを自動起動するか `--inference` で指定する。テストは GPU 不要の代役サーバ（`tests/_served.py`）を使う。
4. **候補集合の既定:** `--rank-fill` 未指定時は `q-nocover`（`data/models/q-mc6.pt` 必須）。対人戦のみ `--width-only` かつ Q 不在時に注記付きで `refs2` へフォールバックする。検討・深掘り対人戦は Q が無ければ起動時に止める。

> **順伝播の CPU 移植メモ（IKA-452）:** 順伝播を torch に残す必須制約はないが、現行網を CPU で回すと 1 局 1.6〜1.7 CPU 秒となり推論サーバ付き全体（0.68 CPU 秒）の約 2.4 倍かかる。port 内 CPU 順伝播へ移すには現行の 0.14 倍以下の計算量の網が必要。

---

## 3. 符号化と評価モデル学習

### 符号化（revision 4）
- 記録（jsonl）を `tools/encode_dataset.py` で符号化する（port の `encode-games` を使用、並列時は `--jobs N`）。
- 1 世代 40 万局を一度に符号化すると密配列が 14 GB を超えるため、`--parts 16` で分割処理する。
- 世代結合は shard からストリーミングコピーするため RAM 約 3 GB で済む（`data/selfplay-mcN-encoded.npz` → `data/selfplay-mc01234567w-encoded.npz`）。

### 現行の学習レシピ（ゼロから 30 エポック × 2 本）
前の世代のデータに新世代を結合し、ウォームスタートなしで 2 シード（`--seed 10` / `--seed 11`）学習する（IKA-432・IKA-438・IKA-451）。

```bash
uv run python tools/train_value.py \
  --data <結合npz> \
  --state-inputs \
  --bind-inputs \
  --aux-weight 5 \
  --aux-targets search:1,ahead2:5 \
  --epochs 30 --lr 2e-3 --keep best \
  --split-seed 0 --holdout 0.15 \
  --seed 10 --out <出力.pt>
```

- `--state-inputs`: revision 3 列（トリックルーム・おいかぜ・壁の残りターン、ねむり・もうどく・ほろびカウンタ、固定技・直前技）。
- `--bind-inputs`: revision 4 列（場の 2 体どうしの「先制 1 撃 KO 可否」を port ダメージ計算で計数）。
- `--aux-weight 5 --aux-targets search:1,ahead2:5`: 終局残り・記録探索値・2 手番先残りの差を補助目標として同時学習（保存網に補助ヘッドは残らない）。
- 学習時間の目安: gen-0〜6 で約 80 分/本、gen-0〜7w で 183〜200 分/本。

---

## 4. Q 網の更新手順

評価モデルが対戦評価で本番採用されたあと、世代ごとに作り直しを検証する（IKA-401）。

1. 新世代の局面 10 万を新評価モデルで `tools/q_teach.py fill` する。
2. `tools/q_train.py --state-inputs --bind-inputs --checkpoint --stop-after` で 30 エポック学習する（30 分以内の呼び出しに分割）。
3. 新評価モデルの上で、生成の形（`match_queue.py --pool`、幅 12）にて旧 Q と **SPRT(-10, 0)（非劣性）** で比較し、H1（10 Elo 以上悪化とは言えない）なら採用する。
4. `tools/q_drift.py` の `r`（セル MAE の増え方）は記録のみ残し、採用判定には使わない。

---

## 5. 対戦評価・ドリフト監査・プロファイリング

- **対戦評価:** `tools/match_queue.py --pool --served --sprt 0 10`。ワーカーは Rust の `pokeuraou-damage pool-match-worker`（`rust/src/boardworker.rs`）。
  - `tools/pool_match.py --rust-config` が設定を書き出す。`--rust-binary` 指定時は該当 exe を子プロセス起動し `moveNode` を送る（`rust/src/armexe.rs`）。
  - 生成の形（`rank-leaf`, `q-nocover`, 深さ 1）のみ実行し、未対応設定は `rustworker.board_unsupported` で止める。
  - レーティング集計は `tools/ratings.py`。
- **設定ドリフト検査:** `uv run python tools/agent_drift.py --check`。生成設定（`rustworker.build_config`）と対戦評価設定（`rustworker.board_config`）を代役推論サーバ上で比較し、理由付き許可リスト（`ALLOWED_DIFFERENT`）以外の差異（対戦評価の `epsilon != 0` 等）や、既定 fill / Q / 対人戦設定のずれを検知する。
- **速度プロファイリング:** `tools/profile_stages.py`（generation / match は `--served` 必須）。Rust ワーカー末尾の段別秒数・手番数とプロセス別 CPU を集計する。
