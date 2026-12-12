# アーキテクチャ（現行仕様）

複数ファイルにまたがる責務境界と、探索・選出・取り込みの現行仕様をまとめる。削除された旧経路の経緯は `records/`（主に IKA-212, IKA-458, IKA-460, IKA-463, IKA-464）を参照する。

---

## 1. Showdown → sim-bridge → Rust エンジン → Python

| 層 | パス | 責務 |
|---|---|---|
| Showdown（固定 submodule） | `vendor/pokemon-showdown` | 規則の正本。`packages/sim-bridge` だけが参照する |
| sim-bridge（TypeScript） | `packages/sim-bridge` | 1. dex からレギュレーションダンプ生成<br>2. 局面正規形の定義（`position.ts` ⇔ `src/pokeuraou/position.py`）<br>3. シード固定の決定論オラクル（JSONL over stdio） |
| Rust エンジン | `rust/`（`pokeuraou-engine`） | 1 ターン解決、ノード評価、HiGHS LP 均衡、追探索、選出、自己対戦・対戦評価ワーカー、GPU 推論サーバ |
| Python ソルバ・UI・ツール | `src/pokeuraou/`, `tools/` | 局面表現、エンジン IPC（`engine_client.py` / `engine.py`）、対人戦進行（`humanplay.HumanGame`）、検討 UI、Studio API、学習・評価・運用ツール |

### Rust エンジンが扱わない規則とプロトコル v3
- **注記:** 答えを返しつつ unmodelled の注記を出す。
- **統一エラーエンベロープとプロトコル v3（`rust/src/protocol.rs`, `src/pokeuraou/engine_client.py`）:** `RustNode` は起動時に `{"kind": "handshake"}` で `protocolVersion >= 3` を検証し、古いバイナリを `EngineUnavailable` で止める（Python から過去バイナリを比較する `tools/diff_turn.py --exes` 等は Phase F-1a 以降のビルドが必要。Rust の対戦ワーカー `candidate_exe.rs` は `protocol::error_of` のフォールバックにより旧バイナリ互換を維持する）。
- **例外への写像:** エンジンのエラー応答は `{"err": {"class", "msg", ...}}` のみで送信され（旧トップレベルエラーキーは撤去済み）、全 Python 読取経路が `raise_for_reply` / `refusal_of` を通じて `protocol`（`EngineProtocolError` / `EngineUnavailable`）・`refused`（`EngineRefused`、`reason` と `cells` を保持）・`fault`（`EngineFault`）・`tooBig`（`EngineTooBig`）・`invalid`（`EngineInvalid`）・`server`（`ServerOutOfMemory` / `RuntimeError`）へ変換する。スレッド競合の原因だった `node.refusal` は削除し、拒否理由は例外で返す。決定論的エラーで `engine.ask` は再起動しない。
- **対応ガード:** `rust/src/resolve.rs` の `UNHANDLED_MOVE_FIELDS` はレギュレーションダンプに出ているフィールドしか検査できない。ダンプに無いフィールドは素通りする（IKA-235・IKA-246）。
- **生成表:** `rust/src/inert.rs`（名前を出さず通してよい id）と `rust/src/modelled.rs`（注記を出さない id）は、dex の `customHooks` とエンジンのソースから `tools/engine_coverage.py` で生成する。

### 試合進行と乱数再現
- 試合を進める exact 解決（`ChanceConfig.exact()`）は分岐の重みだけを返す。Python 側（対人戦など）が自分の numpy 乱数で 1 分岐を引き、その局面を取得することで、同じシードの対局をビット単位で再現できる。
- 自己対戦・対戦評価の 1 局ループはすべて Rust ワーカー（`playGame`）で実行する。Python 側に残る対局進行は対人戦用の `humanplay.HumanGame` のみ。
- `playGame` が返す `handoff`（控えがシートで説明できない、候補手が空など）は異常ではなく、Rust ワーカーは記録せず件数だけ出力する。

---

## 2. 探索・均衡・追探索

### 深さ 1 のノードと候補手
- `search.py` が `action_filter.py`（`narrow`）と行動ランキングで候補手を作り、利得行列を計算する。
- 控え非公開の局面も公開局面も、深さ 1 のノードは Rust エンジンの `beliefNode` で解く（`search.belief_solve`。公開局面は各サイドの決定化 `Determinization` を 1 つにする）。
- 控え非公開ノードの制御は `beliefnode.py` / `hidden.py` が担う。Value 評価は推論サーバ（`inference.RemoteValue`）のみを前提とし、それ以外は `beliefnode.UnservedLeaf` で止める。
- `search.search`（公開局面の深さ 1 を Python LP で解く経路）は研究用ツールとテストのみが呼び、本番経路では使わない。

### 均衡 LP（`equilibrium.py` / `engine_lp.py`）
- 本番の深さ 1 ノード、選出（`selection.solve_selection`）、選出の追探索の 90×90 ゲーム、交代ノード（`replacenode.solve`）はすべて Rust エンジン側（HiGHS）で解く。
- Python 側の `equilibrium.solve` / `solve_bayesian` を呼ぶのは `search.search`、1 手番解析 CLI（`pokeuraou` / `cli.py`）、`tools/q_train.py`、`tools/why_action.py` のみ。

### 追探索（対人戦・検討・時間制対戦評価）
- Rust エンジンの `deepenStart` / `deepenRun` / `deepenEnd` のみを使う（`engine_deepen.py`, `rust/src/deepen/`）。探索木はエンジンプロセス内に保持し、Python は区切りごとに計算予算を管理する。
- **バッチ展開:** 1 手で広げるセル数は `engine_deepen.BATCH`（既定 8）。K 個のセルの子ノードの利得行列計算をスレッドで並列実行し、根を 1 回解き直す。
- **子ノードの候補手:** 推論サーバの Q モデル上位 8 手を使うため、追探索には Q モデルが必須（未設定なら起動時に停止。`--width-only` は追探索しない）。テスト時はスタブ Q（`stubs.stub_q`、`tests/conftest.py`）を使う。
- **ひんし後の交代（`engine_deepen.REPLACE`、既定 on）:** 広げたセルの枝がひんし後の交代を残す場合、交代局面を Value モデルで解き、均衡が選ぶ交代後の局面を子ノードにする（IKA-476）。
- **途中交代（とんぼがえり等）:** 交代サイドが Value モデルの値で最善候補を選んで最大 4 段まで読み進める（深さ 1 の利得行列計算と同じ期待値集約。IKA-477）。割引率は既定 `0.3`（`humanplay.PLAY_DISCOUNT`）。
- `deepen.py` に残る責務は型付き探索予算 `SearchBudget`（`WallBudget` / `CountedBudget` / `SimBudget` / `EndlessBudget`、`Price`・`PonderGate`・`Tally`・`Halt`）、報告型（`Deepened` / `_lost_options` / `Step` / `Root` / `Grow`）、定数（`MAX_LEVELS` / `ALL_ACTIONS` / `DEFAULT_DEEPEN`）。画面の主な手の組は根の組のみで、追探索した根のセルに `deep` が付く。

### M-SM（同時手番 MCTS）・VPQ・ランクマ CTS 推論
- **M-SM（`rust/src/deepen/sm/`, `rust/src/smnode/`）:** VPQ モデル（Value＋Policy 統合ネットワーク）を事前分布・価値評価に用いる同時手番 MCTS。VP 要求をターン解決と重ねて実行し（`overlap=true`）、バッチ内の中間交代評価は GPU バケット単位でまとめて 1 要求にパックする（`POKEURAOU_REPLACEMENT_PACK`、固定シードで完全一致）。
- **メモリ共有とノード上限:** 子局面は未変更のポケモン・リストを親と `Rc` 共有し（`Position::share_from`、約 10.7 KB/node）、カウント時計は既定 400k 上限、実時間読みは `clamp(seconds × 30k, 400k, 2M)` で自動拡張する。
- **ルート候補手の `vp` 事前ランキング（`sm_root=vp`）:** M-SM＋`sm_prior=vp` では既定で `sm_root=vp` を用い、Q モデルなしで VPQ の Policy ロジットから直接ルート候補手を組む（2026-12-07 4 秒カウント時計 `SPRT(-10, 0)` H1 採択・AIVAT +3.2 Elo・VRAM −144 MB。明示指定で `sm_root=q` も選択可）。
- **CTS 信念推定・真 OTS 非公開 SP 推定と単一 Bayesian M-SM ルート（`cts_belief.py`, `ots_belief.py`, `cts_soft.py`, `cts_likelihood.py`, `rust/src/ctslike.rs`）:**
  - `FieldPrior`（平滑化＋大会データ＋`configs/shipped.json` の `spreadPools` 由来 SP 事前分布）と決定的ルール、Rust エンジン単一基準の素早さ順・ダメージ尤度（`ctsLikelihood` RPC、偽ゼロガード＋ターン途中局面再構成＋候補ごとのかるわざ判定、`tools/cts_likelihood_audit.py` で監査）に加え、チーム結合事前分布・有界な否定証拠 5 規則（`cts_soft.py`）・もちもの重複ルールを組み合わせて事後分布を更新する（`cts_belief=v1|v2|v3`、`v2_old` で旧挙動を再現可能）。
  - **真 OTS 非公開 SP 推定（`ots_belief.py`, `OtsSeatBelief`）:** Pokémon Champions の OTS 仕様（種族・持ち物・特性・技 4 つ・性格は公開、能力ポイント SP のみ非公開：`--ots-hidden sp` 既定、`nature+sp` も選択可）に対応し、公開シート条件付きの SP 型事前分布を対局中の素早さ順・ダメージ観測でオンライン更新して Bayesian M-SM で解く（`tools/time_match.py --ots-hidden sp`、`tools/play_human.py --hidden-sp`、`analysis.py`、`tools/belief_replay.py --mode ots` 対応）。
  - CTS / OTS 非公開 SP の 1 手番読みは `theirsByWorld` により単一の Rust Bayesian M-SM ルートで解く（世界別候補手ユニオン＋未公開持ち物・`choicelock` 秘匿）。`tools/analyze.py --search sm --sm-prior vp` も同経路を使用する。
  - **CTS / OTS 非公開 SP 対戦評価（`tools/time_match.py --cts` / `--ots-hidden sp`、`src/pokeuraou/ctsmatch.py`）:** 両席が独立した `CtsSeat` 信念を保持し、毎ターンの構造化公開観測で事後分布を更新しながら K-シート選出（`--cts-sheets`・`--cts-selection sm|d1`）と Bayesian M-SM で対局する（`--cts-exclude-pool` で評価プール重複除外、`--spread-pools` でプレイヤー分割 SP 事前分布指定、`--cts-log`＋`tools/belief_replay.py` でオフライン検証、`--aivat`・`sprt_replay.py` 対応）。

---

## 3. 選出（6→4）

- 順序付き 90×90 のベイズ型ゼロ和ゲームとして解く（`selection.py`、`selection_cache.py`）。
- **Value モデルで解く選出（`selection.solve_selection`）:** Rust エンジンの `selectionSolve` 1 要求で処理し、Rust ワーカーが選出キャッシュ（`selection-solved/`）へ書き出す処理と同一の計算を行う（`rust/src/selection.rs`）。テスト時のスタブ評価器は `stubs.RowStub`。
- **K-シート 2 段階 M-SM 選出（`rust/src/selsm.rs`, `ctsSelectionSolve`、オプトイン `--cts-sheets K`）:** `FieldPrior.worlds` で重み付き K 枚の相手シートを生成し、Stage 1 で全シートを評価、Stage 2 で残り実時間予算に応じてコア深化と矩形拡大を交互に行う。失敗時や予算不足時は Stage 1 へ安全にフォールバックする。
- **対人戦・ランクマ入力の選出追探索（`selection_deep.py`, `humanplay.py`）:** VPQ モデルが有効なときは `M-SM 512`（`stage=sm, sims=512, width=16, rects=8-11, confirm=2, shift=add, fill=off`、約 1.5 秒）を既定とし、VPQ 不在時は `d1`（90 秒上限・全コア）へ安全にフォールバックする（`humanplay.play_selection_reading`、`--selection-reading default|sm|d1|none`）。
- 自己対戦データ生成と対戦評価の選出は、事前に解いたキャッシュ（`selection-solved/`）を使う。
- **内容ハッシュ選択キャッシュ（`selection_cache.py`, `poolplay.py`）:** Rust ワーカー共有の `{lo:03d}-{hi:03d}.json` 形式を保ったまま、6 体の編成内容（種族・特性・持ち物・性格・努力値・技・パーティ順・レギュレーション・レベル）から 16 桁 SHA-256 を算出する `team_content_hash` / `pair_cache_key` と、オプトインの `SolvedSelections(content_store=..., leaf_tag=...)` を備える。`selfplay.py`・`generate_queue.py`・`pool_match.py`・`match_queue.py` は共通フラグ `--selection-content-store <dir>` に対応し、モデル別のサブディレクトリ（`content_store_for_leaf`）へ自動分離しつつワーカー起動前の事前展開（`seed_index_from_content`）と完了後の還元（`backfill_content_from_index`）を行う。`BookEntry` は対称な `row_*` / `col_*` 読み取りプロパティを提供する。

---

## 4. エージェント設定・Web UI・統一棋譜 v2 と Studio API

- **エージェント設定の共通化（`src/pokeuraou/agent_config.py`）:** `play_human.py`・`analyze.py`・`ranked_entry.py`・`time_match.py`・`ranked_position_controls.py` のモデル解決（`AgentConfig.resolve`）、CLI フラグ（`--value`・`--q-model`・`--vpq-model` / `--vpq`）、推論サーバ接続（`build_served_arms`）、Q 候補手設定（`install_agent_menus`）を集約し、ツール間の直接 import を廃止した（`tools/agent_drift.py` で継続監査する）。
- **共通 HTTP カーネルと `StudioHost`（`src/pokeuraou/http_server.py`, `studio_api.py`）:** `liveview.py` と `rankedweb.py` の HTTP 基盤（上限 64 MB の本文読取、`hmac.compare_digest` による定数時間トークン照合、XSS エスケープ、構造化 `Router`）を `http_server.py` に統合した。`studio_api.py` は `analysis.Service` の非公開属性を参照せず、公開プロトコル `StudioHost` 経由で連携する。
- `tools/analyze.py --live` は外部キャプチャツールが送るフレームと局面を `/api/*` で受信する。対人戦（`play_human.py --save-match`）、ランクマ入力（`ranked_entry.py --save-match`）、対戦評価（`time_match.py --save-match-dir`）、過去棋譜変換（`show_game.py --export-match-v2`）のすべてが統一形式 **`pokeuraou-match-v2`**（`src/pokeuraou/kifu_v2.py`、`seenVersion: 2` 構造化場・交代スロット記録対応）を出力する。`kifu_to_record.py` の `view="live"`（CTS）は各ターン開始前の公開観測のみから `SeatBelief(v3)`（大会データ不在時は `PriorCompleter`）で因果的に相手シートを補完し、未来ターンの判明情報を漏らさない。
- 記録 v2 は `GameRecord` の全項目に加え `ctsBeliefSummary` を保持し、`analyze.py` と `ranked_entry.py` の共通ビューア **`/matches`**（`web/matches.{html,js,css}`）で勝率推移グラフ・OTS/CTS 表示・手動上書きを含めて閲覧できる。録画からの棋譜化は `tools/extract_video.py` を使う。
- Studio API（`studio_api.py`）は動画取り込み・AI 同士対局の閲覧・what-if 解析に加え、**戦略コーチ分解・損益分岐 API**（`studio_coach.py`、サイドカー `<id>.coach.json` / `pokeuraou-coach-v1`）を HTTP で提供する（`GET /api/matches/<id>/coach/choices`・`POST /api/matches/<id>/coach`・`POST /api/studio/coach`）。Bayesian ルートの世界重み・世界別利得行列・相手均衡戦略と `simulate_what_if` の 1 ターン解決事実から、候補手と基準手のセル寄与分解（咎め筋・上振れ筋）、型信念の損益分岐確率、行動読みの損益分岐確率を決定論的に算出する。行動ごとの期待値損失と利得行列は `solve_move(include_payoff=True)` のときだけ計算し、対人戦・対戦評価では計算しない。
