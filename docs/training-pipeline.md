# 生成・学習・評価・昇格パイプライン

M-C 本番モデルの管理、自己対戦から学習・Q モデル更新・SPRT 採用ゲート・昇格までの現行手順をまとめる。世代ごとの詳細実績とレーティング履歴は `GENERATIONS.md` と `records/` を参照する。

---

## 1. 本番モデルとレジストリ（`configs/shipped.json`）

本番モデル・構築プール・SPRT 採用ゲートの既定値は **`configs/shipped.json`**（ローダー: `src/pokeuraou/shipped.py`）を単一正本とする。各ツールはここを参照するため、昇格時の手動書き換えは不要。

| 役割 | 現行値（`configs/shipped.json`） | 概要・根拠 |
|---|---|---|
| Value モデル（2 シードアンサンブル） | `data/models/value-mc7.pt`<br>`data/models/value-mc7-s1.pt` | `value-mc7x2`（対戦評価名 `value-mc7wx2`）。gen-0〜6 + gen-7w（120 構築プール 399,998 局）の計 2,279,967 局・27,059,262 決定をゼロから 30 エポック学習。120 構築で `value-mc6x2` に SPRT(0, 10) H1（+11.8 Elo）。IKA-451 |
| Q モデル | `data/models/q-mc6.pt` | `value-mc6x2` の教師データで学習（状態入力＋縛り特徴量あり）。`value-mc7x2` 上で `q-mc7` は非劣性が決まらなかったため `q-mc6` を継続採用。IKA-438・IKA-451 |
| 構築プール | `regmc-matchupweb`（65 構築）<br>拡張: `pool120`（120 構築） | M-C 構築プール |
| レーティング原点 | `hp-share/w12/hidden-bench` | M-B と M-C は別尺度。`inference-server --hp-share-arm`（`--baseline-hp-share`）でモデルを使わず HP 比を返す |

---

## 2. 推論サーバと自己対戦データ生成

1. `tools/generate_queue.py` が推論サーバ（`--served`）とワーカーを起動し、対局をキュー配分する。起動時に実行条件・git 状態・モデル SHA-256 を記録した **`<out>/run.json`** を出力する。
2. **ワーカー:** Rust エンジンの `pokeuraou-engine selfplay-worker`（`rust/src/worker.rs`）。1 局の仕事（`prepGame`、未解決組の選出計算、`playGame`、記録 1 行出力）をプロセス内で完結させる。
   - `tools/selfplay.py --rust-config` が設定を 1 回読み取り、`<out>/worker-config.json` を書き出す（`rustworker.py`）。
   - 生成ワーカーは生成の形（`q-nocover`・深さ 1）のみ実行し、研究用フラグや未対応設定は `argparse` または `rustworker.unsupported` で止める。
   - 乱数シードは対局番号で決まるため、中断後の再開は `tools/queue_restart.py` を使う（`merge` 時は両ディレクトリの `run.json` の pool / seed / モデル SHA-256 一致を自動検証する）。
   - 両サイドを構築プールから引き、選出はその場で Value モデルにより解いて `selection-solved/` に共有する。
3. **推論サーバ:** Rust エンジンの `pokeuraou-engine inference-server`（CUDA 必須）。Value モデルと Q モデルを `.rnet` に書き出し、`cudarc` で GPU 推論する。
   - CUDA 12 の `cublas64_12`・`nvrtc64_120_0`（Toolkit または `.venv` の `torch/lib`）が必要で、起動時に版を検証する。
   - 対人戦・検討モードも推論サーバを自動起動するか `--inference` で指定する。テストは GPU 不要のスタブサーバ（`tests/_served.py`）を使う。
4. **候補手の既定:** `--rank-fill` 未指定時は `q-nocover`（`configs/shipped.json` の Q モデル必須）。対人戦のみ `--width-only` かつ Q 不在時に注記付きで `refs2` へフォールバックする。検討・追探索対人戦は Q が無ければ起動時に止める。

> **長時間ジョブの監視ラッパー:** Windows / Linux 両対応の `tools/run_job.py --out <dir> [--expect-games] -- <command...>` を使うと、ログの保存・Traceback / Rust panic 検知・`<out>/run-status.json`・`DONE`/`FAILED` マーカー出力を一括管理できる。

> **CPU 推論への移植メモ（IKA-452）:** 順伝播を PyTorch に残す必須制約はないが、現行モデルを CPU で回すと 1 局 1.6〜1.7 CPU 秒となり推論サーバ付き全体（0.68 CPU 秒）の約 2.4 倍かかる。Rust エンジン内 CPU 推論へ移すには現行の 0.14 倍以下の計算量のモデルが必要。

---

## 3. 符号化と Value モデル学習

### 符号化（revision 4）
- 記録（jsonl）を `tools/encode_dataset.py` で符号化する（Rust エンジンの `encode-games` を使用、並列時は `--jobs N`）。
- 1 世代 40 万局を一度に符号化すると密配列が 14 GB を超えるため、`--parts 16` で分割処理する。
- 世代結合は shard からストリーミングコピーするためメモリ約 3 GB で済む（`data/selfplay-mcN-encoded.npz` → `data/selfplay-mc01234567w-encoded.npz`）。

### 現行の学習レシピ（ゼロから 30 エポック × 2 シード）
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

- `--state-inputs`: revision 3 特徴量（トリックルーム・おいかぜ・壁の残りターン、ねむり・もうどく・ほろびカウンタ、固定技・直前技）。
- `--bind-inputs`: revision 4 特徴量（場の 2 体どうしの「先制 1 撃 KO 可否」を Rust エンジンのダメージ計算で算出）。
- `--aux-weight 5 --aux-targets search:1,ahead2:5`: 終局残り・記録探索値・2 手番先残りの差を補助目標として同時学習（保存モデルに補助ヘッドは残らない）。
- 学習時間の目安: gen-0〜6 で約 80 分/本、gen-0〜7w で 183〜200 分/本。

---

## 4. Q モデルの更新手順

Value モデルが対戦評価で本番採用されたあと、世代ごとに作り直しを検証する（IKA-401）。

1. 新世代の局面 10 万を新 Value モデルで `tools/q_teach.py fill` する（`try/finally` で推論サーバを確実に終了し、実モデル名・SHA-256 を来歴に記録する）。
2. `tools/q_train.py --state-inputs --bind-inputs --checkpoint --stop-after` で 30 エポック学習する（30 分以内の呼び出しに分割）。
3. 新 Value モデルの上で、生成の形（探索幅 12）にて旧 Q と **`--gate q`（SPRT(-10, 0) 非劣性）** で比較し、H1（10 Elo 以上悪化とは言えない）なら `tools/promote.py --kind q` で昇格する。
4. `tools/q_drift.py` の `r`（セル MAE の増え方）は記録のみ残し、採用判定には使わない。

---

## 5. 対戦評価（SPRT 採用ゲート）・昇格・監査

### 対戦評価と SPRT ゲート
- **起動コマンド例:**
  ```bash
  # Value モデルの採用ゲート: SPRT(0, 10)
  uv run python tools/match_queue.py \
    --out data/matches/gate-mc8 --pool regmc-matchupweb --games 4000 \
    --value <新.pt> <新-s1.pt> --baseline data/models/value-mc7.pt data/models/value-mc7-s1.pt \
    --hide-bench --gate value -- --rank-leaf --baseline-rank-leaf --limit 12

  # 中断後の再開（sprt.json 登録条件と worker-config を検証し未完了分のみ実行）
  uv run python tools/match_queue.py ... --resume
  ```
- `--gate value` は `SPRT(0, 10)`、`--gate q` は `SPRT(-10, 0)` を `configs/shipped.json` から自動適用する（`--served` は既定オン）。
- 実行中はペアが進むたびに `<out>/sprt.json` を原子的かつ LF でライブ更新し、`<out>/run.json` にも実行来歴を残す。
- ワーカーは Rust エンジンの `pokeuraou-engine pool-match-worker`（`rust/src/match_worker.rs`）。`--rust-binary` 指定時は該当 exe を子プロセス起動して `moveNode` を送る（`rust/src/candidate_exe.rs`）。
- レーティング集計は `tools/ratings.py`（`DONE` / `FAILED` マーカーを自動認識）。

### 本番モデルへの昇格（`tools/promote.py`）
SPRT ゲート（`H1`）を通過したモデルを `data/models/` と `configs/shipped.json` へ安全に昇格する：

```bash
# dry-run（既定: ゲート検証・SHA-256・コピー計画の表示のみ）
uv run python tools/promote.py --kind value \
  --model <新.pt> <新-s1.pt> --name value-mc8 \
  --sprt data/matches/gate-mc8 --backup-dir D:/pokeuraou-backup/mc8

# 実行（--apply でコピーと configs/shipped.json の原子的更新を行う）
uv run python tools/promote.py ... --apply
```

### 設定ドリフト監査・プロファイリング
- **設定ドリフト検査:** `uv run python tools/agent_drift.py --check`。生成設定（`rustworker.build_config`）と対戦評価設定（`rustworker.board_config`）をスタブ推論サーバ上で比較し、許可リスト（`ALLOWED_DIFFERENT`）以外の差異や既定 fill / Q / 対人戦設定のずれを検知する。
- **速度プロファイリング:** `tools/profile_stages.py`（generation / match は `--served` 必須）。Rust ワーカー末尾の段別秒数・手番数とプロセス別 CPU を集計する。
