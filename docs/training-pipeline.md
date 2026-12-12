# 生成・学習・評価・昇格パイプライン

Reg M-D 本番モデルの管理、広域プール構築・自己対戦から学習・SPRT 採用ゲート・昇格までの現行手順をまとめる。世代ごとの詳細実績とレーティング履歴は `docs/current-state.md`・`records/`・`GENERATIONS.md`（参照専用）を参照する。

---

## 1. 本番モデルとレジストリ（`configs/shipped.json`）

本番モデル・構築プール・SPRT 採用ゲートの既定値は **`configs/shipped.json`**（ローダー: `src/pokeuraou/shipped.py`）を単一正本とする。各ツールはここを参照するため、昇格時の手動書き換えは不要。

| 役割 | 現行値（`configs/shipped.json` schema v2） | 概要・根拠 |
|---|---|---|
| M-D 本番モデル（`regulations.gen9championsvgc2026regmd`・既定） | `vpq-md4` / `vpq-md4-s1`<br>`value-md4` / `value-md4-s1`<br>Q: `q-mc6.pt`（`sm_root=q` / `d1` フォールバック専用） | M-D 第 4 世代（2 シードアンサンブル）。オフライン全スライス 8.3〜9.7σ 改善・4 秒実時間非劣性確認のうえ承認昇格。評価プールは完全未見の `regmd-eval-unseen103`（主）・`regmd-eval`（副）、実 SP 評価はプレイヤー完全分割 `regmd-sp-eval` / `regmd-sp-prior` |
| M-D 実 SP プール（`spreadPools` / 追加資産） | 既定 `spreadPools`: `regmc-matchupweb`, `pool120`<br>拡充取得済み: `regmd-vgcpastes`（166 構築・138 名）, `regmc-vgcpastes`（751 構築・529 名） | `tools/fetch_vgcpastes.py` で VGCPastes Master Repository から取得。3 段ハイブリッド SP 割り当て（`tools/augment_pool_sp.py`）の参照元 |
| M-C 参照モデル（`regulations.gen9championsvgc2026regmc`） | `value-mc7` / `value-mc7-s1`、`q-mc6.pt` | M-C 最終世代（`regmc-matchupweb` 65 構築・`pool120` 120 構築） |
| SPRT ゲート（`gates`） | `value` / `vpq`: `SPRT(0, 10)`<br>`q`: `SPRT(-10, 0)` | 3 種別を明示定義。未知レギュレーションは `UnknownRegulation` で拒否 |
| レーティング原点 | `hp-share/w12/hidden-bench` | レギュレーションごとに別尺度。`inference-server --hp-share-arm` でモデルを使わず HP 比を返す |

---

## 2. 推論サーバと自己対戦データ生成

1. `tools/generate_queue.py` が推論サーバ（`--served`）とワーカーを起動し、対局をキュー配分する。起動時に実行条件・git 状態・モデル SHA-256 を記録した **`<out>/run.json`** を出力する。
2. **ワーカー:** Rust エンジンの `pokeuraou-engine selfplay-worker`（`rust/src/worker.rs`）。1 局の仕事（`prepGame`、未解決組の選出計算、`playGame`、記録 1 行出力）をプロセス内で完結させる。
   - `tools/selfplay.py --rust-config` が設定を 1 回読み取り、`<out>/worker-config.json` を書き出す（`rustworker.py`）。
   - 生成ワーカーは生成の形（`q-nocover`・深さ 1）のみ実行し、研究用フラグや未対応設定は `argparse` または `rustworker.unsupported` で止める。
   - 乱数シードは対局番号で決まるため、中断後の再開は `tools/queue_restart.py` を使う（`merge` 時は両ディレクトリの `run.json` の pool / seed / モデル SHA-256 一致を自動検証する）。
   - 両サイドを構築プールから引き、選出はその場で Value モデルにより解いて `selection-solved/` に共有する。プール改変をまたいで未変更構築の選出を再利用する場合は、オプトインの `--selection-content-store <dir>` を `generate_queue.py`・`match_queue.py`（および `selfplay.py`・`pool_match.py`）に渡すと、モデル別のサブディレクトリ単位でワーカー起動前に事前展開し、完了後に新規解決分を自動保存する。
   - **広域プール・SP 水増し・均等 $K$ ペア事前解決パイプライン（Reg M-D 現行）:**
     - **実 SP 取得:** `tools/fetch_vgcpastes.py`（VGCPastes Master Repository および `--paste-file` から SP 付き実構築を取得・キャッシュ）。
     - **1 コマンドプール更新:** `tools/refresh_pools.py` が Limitless 大会取得（`tools/fetch_limitless_regmd.py`）→ 重複除去・評価プール分離・ホールドアウト分割（`tools/wide_pool.py`）→ 3 段ハイブリッド SP 割り当て・水増し（`tools/augment_pool_sp.py`・`(species, item, nature)` 階層実 SP＋役割整合独自 SP＋制約付き微摂動、`spSource` で実 SP 統計から分離）→ 均等 $K$ ペア抽出（`tools/sample_pairs.py`）を独立リーク検査付きで一括実行する。
     - **選出事前解決と自己対戦:** `tools/presolve_selection.py --pair-list <manifest> --selection-content-store <dir>` で抽出した $K$ ペア（例: 4,000 構築から 8,000 ペア）だけを 2 段階 M-SM で並列事前解決し、`tools/generate_queue.py ... -- --pair-list <manifest>` で $O(N^2)$ 全ペア解決なしに広域プール自己対戦を実行する。
     - **環境最適化 SP 設計:** `tools/optimize_sp.py`（`src/pokeuraou/sp_optimize.py`）はメタ上位構築の素早さ分位点・調和平均耐久効率・座標上昇（ヒューリスティックまたは `selection.solve_selection` 均衡値）で 6 体の SP を最適化し、`spSource="optimized:*"` タグ付きで出力する。
3. **推論サーバ:** Rust エンジンの `pokeuraou-engine inference-server`（CUDA 必須）。Value モデル・Q モデル・VPQ モデルを `.rnet` に書き出し、`cudarc` で GPU 推論する。
   - CUDA 12 の `cublas64_12`・`nvrtc64_120_0`（Toolkit または `.venv` の `torch/lib`）が必要で、起動時に版を検証する。
   - 2 モデルアンサンブルは Fork-Join CUDA Graph で並列実行し、同一バックボーンの Value＋VPQ はグラフを自動共有する。Windows WDDM 環境では 2 サーバ構成が既定（低 VRAM 時は `--servers 1`）。`POKEURAOU_INFER_SPIN_US`（既定 0・最大 10 ms）で完了ポーリングを任意有効化できる。
   - 対人戦・検討モードも推論サーバを自動起動するか `--inference` で指定する。テストは GPU 不要のスタブサーバ（`tests/_served.py`）を使う。
4. **候補手の既定:** `--rank-fill` 未指定時は `q-nocover`（`configs/shipped.json` の Q モデル必須）。対人戦のみ `--width-only` かつ Q 不在時に注記付きで `refs2` へフォールバックする。検討・追探索対人戦は Q が無ければ起動時に止める。

> **長時間ジョブの監視ラッパー:** Windows / Linux 両対応の `tools/run_job.py --out <dir> [--expect-games] -- <command...>` を使うと、ログの保存・Traceback / Rust panic 検知・`<out>/run-status.json`・`DONE`/`FAILED` マーカー出力を一括管理できる。

> **CPU 推論への移植メモ（IKA-452）:** 順伝播を PyTorch に残す必須制約はないが、現行モデルを CPU で回すと 1 局 1.6〜1.7 CPU 秒となり推論サーバ付き全体（0.68 CPU 秒）の約 2.4 倍かかる。Rust エンジン内 CPU 推論へ移すには現行の 0.14 倍以下の計算量のモデルが必要。

---

## 3. 符号化と Value モデル学習

### 符号化（revision 4・1 パス VPQ 符号化）
- **Value のみ:** `tools/encode_dataset.py` で符号化する（Rust エンジンの `encode-games` を使用、並列時は `--jobs N`）。
- **VPQ（Value＋Policy 1 パス、Phase D-1）:** `tools/encode_vpq.py`（`encode-games --policy-out`）は自己対戦 JSONL を Rust 側で 1 回だけ走査し、Value `.npz`（キャッシュシャード互換）と 64 バイト整列の非圧縮バイナリ **`.vpqp`**（`src/pokeuraou/policy_file.py`）を同時に出力する。50,000 局での旧 2 パス（`encode_sm_policy.py` ＋ `encode_dataset.py`）比 **7.4〜7.8 倍高速**・全 27 配列完全ビット一致。
- `tools/train_vpq.py` は `.vpqp` を `numpy.memmap` でゼロコピー読み込み（追加メモリ約 4 MB）し、バックグラウンドのプリフェッチスレッドで次バッチを先読みする。
- **チェックポイント統一マニフェスト v1（`src/pokeuraou/ckptinfo.py`）:** Value・Q・VPQ の全保存経路が共通の `manifest` v1（`schema`・`kind`・`regulation`・`encoding`・`config`・`active_feature`）を書き出す。既存チェックポイント（旧形式）は読み込み時に後方互換マニフェストを合成し、旧形式と新形式の混在アンサンブルも `tools/promote.py` で一貫して検証できる。
- **特徴量拡張ウォームスタート（`--grow-mon-inputs auto|AT|end`）:** `train_value.py` / `train_vpq.py` はマニフェストの列名差分（`diff_mon_columns`）から追加列の位置を自動判定し、`mon_mlp.0` を複数区間にわたりゼロ初期化で拡張できる（`MOVE_ID_FEATURES` 配置検証および `ValueNet.active_feature` 公開プロパティの自動補正付き）。
- 1 世代 40 万局を一度に符号化すると密配列が 14 GB を超えるため、`--parts 16` で分割処理する。
- 世代結合は shard からストリーミングコピーするためメモリ約 3 GB で済む（`data/selfplay-mcN-encoded.npz` → `data/selfplay-mc01234567w-encoded.npz`）。
- **ホールドアウト分割（世代間ネスト・チーム分離、`src/pokeuraou/value.py`）:** `Dataset.split_by_game` と Policy / Q ビュー分割は既定で安定ハッシュ（`--split-method hash`、SplitMix64）を共有する。旧世代データの末尾へ新世代を追記する限り旧ゲームの学習／検証割当は変化せず、Value と Policy の検証ゲーム集合も一致する（旧実行の再現時は `--split-method permutation` を指定）。`train_vpq.py` / `q_train.py` / `make_distill_targets.py` では `--holdout-pool <pool>`（`--holdout-pool-mode any|both`）によるチーム分離ホールドアウトも使える。符号化行は選出 4 体のみ保持するため、4 体が対象 6 体の部分集合かで判定し（メガ・バトル専用フォルム・かわりものメタモンを正規化）、該当構築を含む対局を学習から除外する。

### 現行の学習レシピ（Reg M-D VPQ 2 シード学習: `tools/train_vpq.py`）
M-SM＋VPQ 運用では `tools/encode_vpq.py` で生成した Value `.npz` と Policy `.vpqp` を使い、`tools/train_vpq.py` で 2 シードアンサンブルを学習し、バックボーンから `-value.pt` を抽出する。古い世代による希釈を防ぐため、`--min-game`・`--game-weight`・`--search-value-weight-range` による範囲重み付け・ウィンドウ学習に対応する（無指定時は均等学習と完全ビット一致）。

```bash
uv run python tools/train_vpq.py --regulation gen9championsvgc2026regmd \
  --data <結合npz> --policy-data <結合vpqp> \
  --init-vpq <初期モデル.pt> --out <出力.pt> --seed 112 \
  --split-method hash --split-seed 0 --holdout 0.15 --properties \
  --epochs 8 --batch 1024 --policy-batch 256 --policy-every 1 --policy-weight 1.0 \
  --lr 3e-4 --weight-decay 1e-2 --pct-start 0.15 \
  --aux-weight 5 --aux-targets search:1,ahead2:5 \
  --search-value-weight 0.35 --search-value-full-only --search-value-sym \
  --endgame-max-alive 4 --endgame-search-weight 0.75 --endgame-loss-weight 1.0 \
  --min-game 150000 --game-weight 949999::4.0 --search-value-weight-range 949999::0.75 \
  --average ema --ema-decay 0.999 --keep last --device cuda --cuda-graph
```

- 学習時間の目安: 100〜115 万局・8 エポックで約 35〜49 分/本（継続学習 4 エポックで約 25 分/本）。
- ※旧 Reg M-C の Value 単体ゼロから学習（`tools/train_value.py`, `--state-inputs --bind-inputs`, 30 エポック）は M-C 互換・参照用として残置。

---

## 4. Q モデルの更新手順

Value モデルが対戦評価で本番採用されたあと、世代ごとに作り直しを検証する（IKA-401）。

1. 新世代の局面 10 万を新 Value モデルで `tools/q_teach.py fill` する（`try/finally` で推論サーバを確実に終了し、実モデル名・SHA-256 を来歴に記録する）。
2. `tools/q_train.py --state-inputs --bind-inputs --checkpoint --stop-after` で 30 エポック学習する（30 分以内の呼び出しに分割）。
3. 新 Value モデルの上で、生成の形（探索幅 12）にて旧 Q と **`--gate q`（SPRT(-10, 0) 非劣性）** で比較し、H1（10 Elo 以上悪化とは言えない）なら `tools/promote.py --kind q` で昇格する。

---

## 5. 対戦評価（SPRT 採用ゲート）・昇格・監査

### 対戦評価と SPRT ゲート
- **起動コマンド例:**
  ```bash
  # Value モデルの採用ゲート: SPRT(0, 10)（シャドウ実績蓄積のため --aivat を併記）
  uv run python tools/match_queue.py \
    --out data/matches/gate-mc8 --pool regmc-matchupweb --games 4000 \
    --value <新.pt> <新-s1.pt> --baseline data/models/value-mc7.pt data/models/value-mc7-s1.pt \
    --hide-bench --gate value --aivat -- --rank-leaf --baseline-rank-leaf --limit 12

  # 中断後の再開（sprt.json 登録条件と worker-config を検証し未完了分のみ実行）
  uv run python tools/match_queue.py ... --resume
  ```
- `--gate value` は `SPRT(0, 10)`、`--gate q` は `SPRT(-10, 0)` を `configs/shipped.json` から自動適用する（`--served` は既定オン）。
- 実行中は 2 秒間隔（`--poll` で変更可）で `<out>/sprt.json` を原子的かつ LF でライブ更新し、判定確定時は進行中ワーカーを即時打ち切る（旧来の完了待ちは `--drain-on-stop`）。未計算の選出組はペア単位のロックファイルで排他計算し重複解決を防ぐ。`<out>/run.json` にも実行来歴を残す。
- 補助オプション: `--compact`（決定ごとの `position` を省略しログ容量を約 86% 削減、既定オフ）、`-- --keyed-rng`（ターン・目的別の共通乱数ストリーム、既定オフ）。`time_match.py` はカウント時計時に `--parallel auto` で論理コア数を自動使用する。
- ワーカーは Rust エンジンの `pokeuraou-engine pool-match-worker`（`rust/src/match_worker.rs`）。`--rust-binary` 指定時は該当 exe を子プロセス起動して `moveNode` を送る（`rust/src/candidate_exe.rs`）。
- レーティング集計は `tools/ratings.py`（`DONE` / `FAILED` マーカーを自動認識）。

### プロセス内 AIVAT による分散削減（`--aivat` / `--sprt-aivat`）
- `tools/time_match.py` および `tools/match_queue.py` の両方で、行動項＋確率項の運補正（AIVAT）による分散削減に対応している。
  - **`--aivat`（シャドウ計測）:** 現行の 3 値 SPRT で停止判定を行いつつ、`NormalSprt`（Welford 母分散、burn-in 30 ペア）の LLR・分散比・ペア単位クラスター z 検定を `sprt.json` に並行記録する。検証・較正は `tools/sprt_replay.py --aivat` を使う。
  - **`--sprt-aivat`（AIVAT 停止駆動・オプトイン）:** `NormalSprt` により早期停止する。開発実験で使えるのは `time_match.py` だけである（下の手順 2）。
  - **実装方式の違い:** `time_match.py` は正確な確率列挙（`ChanceConfig.exact()`）と探索ルート行列を使い、`match_queue.py` は Rust プロセス内で独立乱数による MC 確率項（既定 $K = 8$、`--aivat-samples` で変更可）＋行動項を計算する（実測オーバーヘッド約 3.5%、分散比約 0.40 ≒ 有効サンプル数約 2.5 倍）。
- **段階的な導入手順（必須運用）:**
  1. **シャドウ蓄積フェーズ（`match_queue.py` は現在この段階）:** `match_queue.py`・`time_match.py` の実行には原則 `--aivat` を付与し、3 値 SPRT での判定と同時に AIVAT の記録を最低 5 件以上蓄積する。各実行後に `sprt.json` のペア単位 z 値（`zC`, `zA0`, `zA1`）が偏っていないことと、`uv run python tools/sprt_replay.py --aivat <dir>` の較正 α/β が 4〜6% 帯に収まることを確認する。
  2. **開発実験での解禁（`time_match.py` は 2026-12-01 に解禁）:** 上記で問題がなければ、開発中の反復実験で `--sprt-aivat`（AIVAT による早期停止）を利用する。
     - `time_match.py`: 実戦ログ 4 件（board-h2h5-w4、board-h2h5-16v4、board-h5-w4、tm-f16。`match_queue.py` の 1 件と合わせて 5 件）で、分散比は 0.16〜0.23、較正 α/β は 3.9〜6.3%、z 値で |z| > 2 は 16 個中 1 個（tm-f16 の C 再開 −2.45）だった。
     - `match_queue.py`: 実戦ログは 1 件だけである。比べる 2 つの条件がほぼ同じ（行列積の f16 と fp32）だったため補正後の分散がつぶれ、正規 SPRT が burn-in 直後の 30 組で LLR −431 となり、較正 α/β も 0% だった。Phase E-1b で相対分散フロア（`AIVAT_REL_VAR_FLOOR = 0.05`・`effective_aivat_variance`）とコード強制ガード（`AIVAT_DRIVE_ALLOWED = frozenset({"time_match"})`）を導入し、当該ログの異常 LLR を −4,328.7 → −2.95 へ抑止した。今後は 5 件以上の実戦シャドウログで較正 α/β（4〜6% 帯）を確認してから `match_queue.py` の駆動を解禁する。
  3. **本番昇格ゲートの安全ガード（`tools/promote.py`）:** 既定では `aivat.drive == "aivat"` を拒否し 3 値 SPRT を要求する。`time_match.py --sprt-aivat` による H1 結果を正規ゲートで昇格する場合は、オプトインの **`--allow-aivat`**（任意で `--calibrate 2000`・`--max-bias-z 3.0`）を付ける。`--allow-aivat` では ① `settings.tool == "time_match"`（`match_queue` は不可）、② 登録ゲートが `configs/shipped.json` 以上・burn-in ≥ 30・相対分散フロア ≥ 0.05、③ AIVAT H1 確定・LLR 境界超過、④ 相対分散フロア未発火、⑤ すべてのペア単位バイアス z が `|z| <= max_bias_z`、⑥（`--calibrate` 指定時）較正 α/β が公称値の 0.2〜1.5 倍帯内、のすべてを検査する。
- なお、実時間 `time_match.py` で `--other-value` を併用すると参照モデルの評価負荷が片側サーバに偏るため、同一速度モデルの比較ではカウント時計を推奨する。

### 本番モデルへの昇格（`tools/promote.py`）
SPRT ゲート（`H1`）を通過したモデルを `data/models/` と `configs/shipped.json` へ安全に昇格する。`--kind` は `value`・`q`・**`vpq`**（単体／アンサンブル）に対応し、`--regulation`（`regmd`・`M-D` 等の別名可）で `regulations.<format_id>` へ書き込む。既定で `src/pokeuraou/ckptinfo.py` による torch 不要の安全なチェックポイント検査（種別・語彙/構造一致・レギュレーション一致）を実行する：

```bash
# dry-run（既定: ゲート検証・チェックポイント検査・SHA-256・コピー計画の表示のみ）
uv run python tools/promote.py --kind vpq --regulation regmd \
  --model <新.pt> <新-s1.pt> --name vpq-md5 \
  --sprt data/time/gate-md5 --allow-aivat --calibrate 2000 \
  --backup-dir D:/pokeuraou-backup/md5

# 実行（--apply でコピーと configs/shipped.json の原子的更新を行う）
uv run python tools/promote.py ... --apply
```

### 設定ドリフト監査・プロファイリング
- **設定ドリフト検査:** `uv run python tools/agent_drift.py --check`。生成設定（`rustworker.build_config`）と対戦評価設定（`rustworker.board_config`）をスタブ推論サーバ上で比較し、許可リスト（`ALLOWED_DIFFERENT`）以外の差異や既定 fill / Q / 対人戦設定のずれを検知する。
- **速度プロファイリング:** `tools/profile_stages.py`（generation / match は `--served` 必須）。Rust ワーカー末尾の段別秒数・手番数とプロセス別 CPU を集計する。

---

## 6. 現環境（M-SM＋VPQ＋AIVAT）の強さ評価方針（時間予算と指標の使い分け）

2026-12-12 の M-SM＋VPQ 時間スケーリング実測（未見 103 構築・`md4 ×2`、`records/2026-12-12-gen5-md5-scaling-and-overnight-evals.md`）に基づき、旧 `deepen` 時代の 4 秒固定基準を見直した。
現行のカウント時計では **2 秒カウント時計が実時間約 4.5 秒・中央値 5,560 ステップ・深さ中央値 6** に達し（`1s→2s: +11.0 Elo/倍増`、`2s→4s: +2.3 Elo/倍増`）、300 組が約 55 分（AIVAT 較正 α=5.2%/β=4.8%）で完了する。変更の種類に応じて最軽量かつ妥当な指標を選ぶ。

### 変更種別ごとの判定マトリクス

| 変更の種類 | 標準の計測条件 | 目安時間 | 注意点・補足 |
|---|---|---|---|
| **純粋な高速化**<br>（探索内容は不変、処理のみ高速化） | **対戦せず換算**: カウント時計で一致確認 → 同一対局の ABBA 実時間計測 → $\text{slope} \times \log_2(\text{倍率})$ で Elo 換算 | 数分〜十数分 | 現行 M-SM＋VPQ の基準傾き: `1s→2s` 約 `+11.0 Elo/倍増`、`2s→4s` 約 `+2.3 Elo/倍増` |
| **NN・学習レシピ・コスト増なしの信念変更** | **事前スクリーニング**: 1 秒カウント時計（14〜16 並列、約 2,470 歩・深さ 5）＋AIVAT<br>**標準判定**: **2 秒カウント時計（14〜16 並列、約 5,560 歩・深さ 6）＋AIVAT** | 1 秒: 160 組 約 21 分<br>2 秒: 300 組 約 55 分 | 評価プールは **完全未見プール（`regmd-eval-unseen103`）** または **プレイヤー完全分割実 SP プール（`regmd-sp-eval` / `regmd-sp-prior`）** を主とする（`regmd-eval` 60 構築は学習プールと重複するため副扱い）。+3〜+6 Elo の小改善を見る場合は固定 300 組の AIVAT 95% CI または `SPRT(0, +5)` を併用 |
| **速度と探索内容の両方が変わる変更**<br>（世界数・粒子数増、並列探索、構造刷新など） | **4 秒実時間（7 並列、または本番相当 4 スレッド）＋AIVAT** | 250 組 約 85 分 | 実時間は他ジョブの負荷に左右されるため、実行中は他負荷をかけない |
| **固定深さ（depth 指定）対戦** | **動作確認（失敗確認テスト）専用** | 数分〜数十分 | 計算コストを無視するため採用判定には使わない |

### 守るべき運用ルール
- **同一計算量は 2 秒カウント時計（14〜16 並列）＋未見プールを標準にする:** 4 秒カウント時計は現行単価 `SM_LOCAL_1`（12/07 計測）では実時間約 10 秒・12,500 ステップと過剰に長く 2.6 倍の時間を要するため、NN・信念比較では 2 秒カウント時計を標準とする。
- **`0.25 秒` / `0.5 秒` を M-SM 評価の代理にしない:** 素の OTS はルートオラクル固定費（約 609 ms）により探索構造が変わるため、下限は **1 秒カウント時計** とする。
- **途中打ち切り判定（`--adjudicate`）は採用ゲート禁止:** 過去 19,316 局のリプレイ検証で特定候補の Elo 差を −14〜−25 Elo ゼロ方向へ縮めるバイアスが確認されている。事前スクリーニング専用とする。
- **AIVAT 検証の徹底:** `time_match.py --sprt-aivat` 完了後は毎回ペア単位バイアス z 値（`|z| <= 3.0`）と `sprt_replay.py --aivat --calibrate 2000` の較正 α/β（4〜6% 帯）を確認し、本番昇格時は `tools/promote.py --allow-aivat --calibrate 2000` を通す。
