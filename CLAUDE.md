# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Pokémon Champions（VGC 2026 Reg M-C）のダブルバトル検討ソルバ。同時手番・確率的・不完全情報のゲームとして解き、
均衡の混合戦略を出す。価値関数は自己対戦で学ぶ。説明と記録は日本語（README.md・rust/README.md・records/）。

## コマンド

```bash
# 初回（vendor の Showdown・HiGHS、sim-bridge、Rust の port、Python）
# port の build は vendor/HiGHS（1.12.0、scipy と同じ commit）を cmake で作る。cmake と C++ の compiler が要る
# （Windows は MinGW-Builds 14.2.0 の g++ を ~/.cargo/config.toml の CXX_x86_64_pc_windows_gnu で指す。rust/README.md）
git submodule update --init
cd vendor/pokemon-showdown && npm ci && node build decl && cd -
npm install && npm run build                       # packages/sim-bridge/dist（オラクル。テストが使う）
cd rust && cargo build --release && cd -           # port の exe（rust/target/release/pokeuraou-damage.exe）
uv sync                                            # 価値関数を使うなら uv sync --group learn

# テスト（既定で -n auto --dist worksteal）
uv run pytest
uv run pytest tests/test_foo.py::test_bar -n 0     # 1 本。pdb を使うなら -n 0 が要る
uv run pytest -m "not slow"
cd rust && cargo test --release

# CI と同じ検査
uv run ruff check .
uv run python tools/agent_drift.py --check         # 対戦・計測の道具が生成と同じ打ち手を作っているか
uv run python tools/port_gate_audit.py --check     # port の門の一覧
uv run python tools/port_coverage.py --check       # 生成物 rust/src/inert.rs・modelled.rs が source と一致するか
uv run pytest --junitxml=reports/pytest.xml && uv run python tools/ci_skip_audit.py --junit reports/pytest.xml --absent standings=9 --absent vendor=2
```

- port の exe が無い・ソースより古いと、テストも本番の経路も skip せずに止まる（`rustnode.PortUnavailable`）。Rust を触ったら必ずビルドし直す。
- sim-bridge の `src/` を変えたら `npm run build` で dist を作り直す（dist は git に無い）。レギュレーションの dump（`configs/regulations/*.json`）は `npm run dump-regulation` で作る生成物で、コミットする。
- 規則の門や特性の表を変えたら `tools/port_coverage.py --rust` / `--rust-modelled` で inert.rs・modelled.rs を作り直す。

## 構成（複数のファイルを読まないと分からないこと）

**正しさの鎖は Showdown → port の 1 段。**
- `vendor/pokemon-showdown` は固定した submodule で、`packages/sim-bridge`（TypeScript）だけがそれを使う。sim-bridge の役目は次の 3 つ。
  - dex からレギュレーションの dump を作る
  - 局面の正規形を定める（`position.ts` ⇔ `src/pokeuraou/position.py`）
  - 乱数を固定できる決定論のオラクル（JSONL over stdio）
- 1 ターンの解決は Rust の port（`rust/`）だけが行う。Python の resolver は IKA-212 で消えた。
- 規則の正しさは Showdown で決める。port の規則を足したら、`tests/test_*_oracle.py` の形（port 対 Showdown）のテストを付け、直す前の exe で落ちることを陽性対照として示す。
- 広い確認は `tools/diff_turn.py`（port 対 Showdown のターンごとの乖離）と `tools/diverge_report.py`。

**port が扱わない規則の扱い:**
- **注記:** 答えつつ unmodelled の注記を出す。
- **拒否:** `PortRefused` で止める。
- **門:** `rust/src/resolve.rs` の `UNHANDLED_MOVE_FIELDS` は dump に出ている field しか見えない。dump に無い field は黙って素通りする（IKA-235・246 の見落とし）。
- **表:** inert.rs（port が名前を出さず、通してよい id）と modelled.rs（注記を出さない id）は、dex の `customHooks` と port の source から生成する。

**Python（`src/pokeuraou/`）と port の境界はノード単位。**
- `port.py` / `rustnode.py` は、局面と両側の行動リストを渡し、利得の行列を受け取る。
- 学習した葉は、葉を `encode.py` 形の配列にして Python に返し、torch で順伝播する。今は順伝播を torch で行っているが、torch に残す必要は無い（ユーザー 11/26）。順伝播を port の中に移して推論サーバとの往復と待ちを減らす案は、加算順が変わって局が変わってもよく、変化の大きさを記録して同じ費用で判定する。ただし今の網を CPU で順伝播すると 1 局 1.6〜1.7 CPU 秒で、推論サーバ付きの 1 局全体（0.68 CPU 秒）の 2.4 倍だった。移すなら、費用が今の網の 0.14 倍以下の網が要る（IKA-452）。
- 試合を進める exact の解決は重みだけを返す。Python が自分の numpy の乱数で 1 つ引き、その分岐の局面を取りに行く。これで同じ種の対局がビット単位で再現する。
- 既存の経路の純粋な高速化・リファクタは「前後で同じ種の局がビット一致すること」で確かめる（バグを見つける道具）。
- 決定性は検証の道具で、製品の制約ではない（ユーザー、9/28）。局が少し変わる高速化（浮動小数の足し順・順伝播の積み上げ・スレッドの並べ方など）は、一致しないことでは捨てず、変化の大きさを記録して同じ費用で判定する。テストと A/B のためにノード時間・固定スレッドの決定的な読み方は残し、人と打つ・検討は実時間・全コア・非決定の並列を使ってよい。

**探索:**
- `search.py`（narrow で候補を絞り、葉の順位付けで候補集合を作り、行列を埋める）。深さ 1 のノードは、裏が開いた局面も裏を隠す局面も port の `beliefNode` で解く（`search.belief_solve`。開いた局面は各側の裏の決定化を 1 つにする。IKA-463）。`search.search` は開いた局面の深さ 1 のノードを Python の LP で解く。呼ぶのは研究用の道具とテストだけで、局の道は通らない。固定の深さ 2 の読み・研究用の knob（`depth`・`restricted`・`depth2_auto` など）・均衡の選び方（`eqselect`）は IKA-463 で消した
- 深掘り（人と打つ道具・検討・時間の対戦評価の 1 手）は、port の `deepenStart`・`deepenRun`・`deepenEnd` だけで読む（`portdeepen.py`、`rust/src/deepen.rs`。IKA-464）。読みの木は port の過程の中にあり、Python は区切りごとに予算を読む。1 手で広げるセルの数は `batch`（`portdeepen.BATCH`、既定 8。ユーザーの判断 11/28）で、K にすると K 個のセルの子の fill をスレッドで同時に進め、根を 1 回だけ解き直す。同じ時間の対戦評価で、K = 8 は K = 1 に 1,200 対で決まらなかった（−7.5 Elo [−19.6, +4.5]。IKA-467）。子の候補集合は推論サーバの Q の上位 8 手なので、深掘りには Q が要る。Q が無いと道具は始めに止まる（`--width-only` は深掘りしない）。テストでは Q を入れない打ち手の深掘りが代役の Q（`standin.stub_q`）を読む（`tests/conftest.py`）
  - 広げたセルの枝がひんしのあとの交代を残すときは、交代の局面を葉で解き、均衡が打つ交代のあとの局面を子にする（`portdeepen.REPLACE`、既定 on。IKA-476）。前は空いた席のまま次のターンを読んでいた。同じ時間の対戦評価で、直した深掘りは直す前に SPRT(0, 10) H1（+40.7 Elo [+19.0, +62.7]、369 対）。古い Python の深さ 2 の読みも交代を解いていなかった
  - 途中交代（とんぼがえりなど）で止まるターンは、交代する側が葉の値で一番良い候補を選んで読み進める（4 段まで、深さ 1 の fill と同じ畳み方。IKA-477）。交代で割れた枝はもう一度切らず、3 本目と同じ確率の分岐と終わった試合は残す。割引は既定で 0.3（`humanplay.PLAY_DISCOUNT`、ユーザーの判断 11/29）。同じ時間（1 手 4 秒）で、この深掘りは幅だけの読みに SPRT(0, 10) H1（+35.8 Elo [+14.8, +57.0]、419 組）、4 秒は 1 秒に H1（+33.3）
  - Python の深掘り（`deepen.py` の木・先読みのワーカー・LP を 2 つ同時に解く仕組み）、道の切り替え（`road`・`--road`）、子の候補集合の幅（`child_q`・`--child-q`）、梯子（`ladder.py`）は IKA-464 で消した。同じ時間の対戦評価では、port の深掘りが Python の深掘りに SPRT(−10, 0) で H1 だった（919 対、+12.5 Elo [−2.2, +27.2]）
  - `deepen.py` に残るのは、予算（`Cost`・`COSTS`・`cells_for_seconds`・`_Meter`）、報告（`Deepened`・`_lost_options`）、途中の答え（`Step`・`Root`・`Grow`）、深さの上限の既定（`MAX_LEVELS`）、oracle の候補が合法手すべてであることを表す値（`ALL_ACTIONS`）、深掘りしない側の記録のラベル（`DEFAULT_DEEPEN`）である。画面に出る主な手の組は根の組だけで、port が深く読んだ根のセルは `deep` と示される。根より下の分岐は出ない
  - 深さ 2 の読み（`search._refine_cells`）と、その道具（`portserved`・`subshare`・`portlp.solve_subs`・`solve_one`・`solve_bayesian_one`・`portmenus` の Q の候補集合の道と切り替え・`port.pending_payoffs` など）も IKA-464 で消した。Python が送らなくなった Rust の側の要求（`fillsServed`・`qMenus`・多くの fill を 1 回で送る `fills`・LP の `folds`・`lpCounts`・`positions`・`turn` の `bare` と `digest`）も、IKA-464 で消した
- `equilibrium.py`（HiGHS の LP で均衡を解く）。Python の LP（`solve`・`solve_bayesian`）を呼ぶのは次の所だけ。`search.search`、1 手番の解析の CLI（`pokeuraou` コマンド、`cli.py` の `solve_bayesian`）、`tools/q_train.py`、`tools/why_action.py`。開いた局面の深さ 1 のノード・選出の解き（`selection.solve_selection`）・選出の深い読みの 90×90 の game・交代の局面（`replacenode.solve`）は、port の要求で解く（IKA-463・IKA-464）
- 裏を隠すノードは `beliefnode.py` / `hidden.py`（裏の決定化ごとに解いて fold する）
- 選出（6→4）は順序付きの 90×90 のベイズ型ゲーム（`selection.py`）。葉で解く選出（`selection.solve_selection`）は port の `selectionSolve` の 1 要求で、Rust のワーカーが store に書く選出と同じ埋め方をする（`rust/src/selection.rs`）。葉は推論サーバの葉だけで、テストの代役は `standin.RowStub`（IKA-463）。人と打つ道具は、答えに関わるセルを深く読み直す（`selection_deep.py`、90 秒・全コア）。各セルは深さ 1 で読む（`humanplay.PLAY_SELECTION_READING`。深さ 2 の段で読む前の既定に、同じ費用で +12.7 Elo [−0.1, +25.6]、900 組。IKA-440）。深さ 2 の段で読む前の既定は IKA-464 で梯子と一緒に消した。`--selection-reading default` は今の既定（深さ 1）を指す。生成と対戦評価の選出は、先に解いた store のまま

**動画とライブの取り込み（IKA-479）:**
- `tools/analyze.py --live` は外部のキャプチャ道具が送るフレームと局面を `/api/*` で受け取る。受け取った局は記録 v2（`match_store.py` の `pokeuraou-match-v2`）にして、試合後に自動で分析する。記録 v2 は `GameRecord` の項目をすべて持つので `--record` でも読める。録画は `tools/extract_video.py` で棋譜にする。
- Studio API（`studio_api.py`）は動画の取り込み・AI 同士の対局の閲覧・what-if を HTTP で出す。行動ごとの期待値の損失と利得行列は `solve_move(include_payoff=True)` のときだけ計算する（対人戦と対戦評価では計算しない）。

**生成と学習の流れ:**
1. `tools/generate_queue.py` がワーカーと推論サーバ（`--served`）を立て、局をキューで配る。ワーカーは Rust の `pokeuraou-damage selfplay-worker`（`rust/src/worker.rs`。IKA-458 §16）で、1 局の仕事（`prepGame`、無い組の選出の解、`playGame`、記録の 1 行）を過程の中で行う。フラグは `tools/selfplay.py --rust-config` が 1 回だけ読み、局ごとに変わらない設定を `<out>/worker-config.json` に書く（`rustworker.py`）。前の Python のワーカーと同じ種で、記録は時計の欄を除いて一致した（1,200 局 × 3 組、手は 14,602/14,602）。局/分 +1.2%、1 局の CPU −1.3%、主記憶 −1.9 GB。生成の形（Q の q-nocover、深さ 1）だけを打つ。研究用のフラグは道具から消したので、渡すと argparse が止める。`rustworker.unsupported` は、葉が推論サーバに無いときと、葉の順位付けが無いとき、q-nocover 以外の順位付けを止める。Python のワーカー（`poolplay.generate_pool` と `tools/selfplay.py` の局のループ、`--python-worker`）は IKA-458 §18 で消した。`tools/selfplay.py` は設定を書くだけの道具になった。局の種は局の番号で決まるので、再開は `tools/queue_restart.py` で行う。推論サーバは Rust 版（`pokeuraou-damage inference-server`。評価モデルと Q の網を `.rnet` に書き出して、cudarc が GPU で回す。IKA-461）だけで、CUDA が要る。Python 版（`tools/inference_server.py`）と `--python-server`・`POKEURAOU_PYTHON_SERVER`・`--merge`・`--inference local` は IKA-460 で消した。人と打つ道具・検討も、推論サーバを自分で立てるか `--inference` で名指しする。テストは `tests/_served.py` の代役サーバ（GPU 不要）に載る。hp-share（M-C のレーティングの原点）の葉は、サーバの網を使わない HP 比の打ち手の設定（`inference-server --hp-share-arm`。`--baseline-hp-share` が立てる）で、HP の割合を符号化から出す。生成の形の ABBA 16 回で 2,040 局/分（Python 版は 1,372）、1 局のサーバの CPU は −79%、対戦評価の SPRT(−10, 0) は 2,611 対で H1（Elo −2.0 [−8.3, +4.3]）。値は torch と float32 の誤差（最大 1e-6）で、局は変わる（Q の順位が入れ替わるため 4,000 局中 2,424 局で選んだ手が違う）。DLL は CUDA 12 の `cublas64_12`・`nvrtc64_120_0`（Toolkit か `.venv` の torch/lib）で、起動時に版を確かめる。
2. 局を打つ。
   - M-C は Rust のワーカーが打つ。両席を構築プール（65 構築）から引き、選出をその場で葉で解いて `selection-solved/` に共有する（`rust/src/selection.rs`。Python の `poolplay.SolvedSelections` も同じ置き場を読み書きする）。
   - M-B（自陣のロスタ対プール）と、裏を隠さない局（開いた局）の道は IKA-460 で消した。
   - Python の局のループ（`selfplay.play_game`・`playgame.py`・`hiddenstep.py`・`replacephase.py`）は IKA-463 で消した。局の記録を読むテスト（符号化・局の頁・`final_position`・`reread`）は、Rust のワーカーが代役サーバで打った局を読む（`tests/_worker_games.py`）。Python に残る局の進行は人と打つ道具の `humanplay.HumanGame` だけ。
3. 記録（jsonl）を `tools/encode_dataset.py` で符号化し（局ごとの処理は port の `encode-games`、並べるなら `--jobs N`。IKA-347）、`tools/train_value.py` で学ぶ（ウォームスタートは `--init-from`）。
4. 対戦評価は `tools/match_queue.py --pool --served`（止めるのは `--sprt 0 10`）。ワーカーは Rust の `pokeuraou-damage pool-match-worker`（`rust/src/boardworker.rs`。IKA-458 §17）で、条件ごとの葉・幅・Q・選出の store・exe を持つ。2 つの条件でノードが違うときは、側ごとに候補集合と解きを作る（`playGame` の `nodes`）。`--rust-binary` の条件は、その exe を子過程に立てて `moveNode` を送る（`rust/src/armexe.rs`）。フラグは `tools/pool_match.py --rust-config` が 1 回だけ読む。生成の形（rank-leaf、q-nocover、深さ 1）だけを打つ。研究用のフラグは道具から消したので、渡すと argparse が止める。`rustworker.board_unsupported` は、条件ごとに同じ 3 つを止める。前の Python のワーカーと同じ種で、選んだ手・選出・勝敗は 3,800 局ですべて一致し、方策と値の最後の桁（最大 1.8e-13）だけが違った。別の評価モデルの対戦評価で局/分 +23%。Python のワーカー（`pool_match_game` と `tools/pool_match.py` の局のループ、`--python-worker`）と、それだけが打っていた研究用のフラグは IKA-458 §18 で消した。`tools/pool_match.py` は設定を書くだけの道具になった。レーティングは `tools/ratings.py`。
5. 今の M-C の本番の評価モデルは `data/models/value-mc7.pt`・`value-mc7-s1.pt`（value-mc7x2。対戦評価では value-mc7wx2 と記録した。gen-0〜6 に gen-7w を足したデータ 2,279,967 局・27,059,262 決定を、ウォームスタートなしでゼロから 30 エポック学んだ 2 本。gen-7w は 65 構築に大会の構築 55 を足した 120 構築のプール（`C:/tmp/ika451/pool120.json`、IKA-448 の構築）で作った 399,998 局。value-mc6x2 に対して、65 構築では 4,000 対で決まらず +4.5 Elo [−2.6, +11.7]、120 構築では SPRT(0,10) が 2,145 対で H1、+11.8 Elo [+2.2, +21.5]。差は大会の構築が入った組から来た（プールどうしは +2.8）。ユーザーの判断 11/26 で本番にした。IKA-451）。網の形・入力・目標は value-mc4bindaux と同じで、次の 3 つがある。前の本番は value-mc6x2（gen-0〜6 のデータでゼロから学んだ 2 本。value-mc5x2 に 8,000 対の合計で +9.1 Elo [+4.1, +14.2]。IKA-438）、その前は value-mc5x2（gen-0〜5 のデータでゼロから学んだ 2 本。value-mc4bindauxx2 に SPRT(0,10) H1 +22.5。IKA-432）、その前は value-mc4bindaux（gen-0〜4 のデータを value-mc3 の種ごとからウォームスタートで学んだ 2 本。IKA-429・IKA-430）。状態入力は符号化の revision 3 の列で、トリックルーム・おいかぜ・壁の残りターン、ねむり・もうどく・ほろびのカウンタ、固定された技と直前の技を読む（`train_value.py --state-inputs`。IKA-425）。縛りの列は revision 4 の列で、場の 2 体どうしの「先に動いて 1 回で倒せるか」を port のダメージ計算で数える（`--bind-inputs`。IKA-429）。補助の目標は勝敗と並べて終局の残り・記録の探索値・2 手番先の残りの差を学ぶ（`--aux-weight 5 --aux-targets search:1,ahead2:5`。保存した網に補助の頭は残らない。IKA-428）。その前は value-mc4st（IKA-427）、gen-4 の状態入力なしは value-mc4（IKA-409）、gen-3 は value-mc3（IKA-402・IKA-405）。次の世代は前の世代のデータに足した結合のデータを、ゼロから 30 エポックで種 2 本学ぶ（`train_value.py --data <結合の npz> --state-inputs --bind-inputs --aux-weight 5 --aux-targets search:1,ahead2:5 --epochs 30 --lr 2e-3 --keep best --split-seed 0 --holdout 0.15 --seed 10 --out <出力>`。2 本目は `--seed 11`。`--init-from` は付けない）。根拠は IKA-433・IKA-432・IKA-438 で、gen-0〜5 の同じ保留局の 2 本平均の損失は、ウォームスタート 0.37588、ゼロから 0.37229 だった（前の本番 0.37770）。gen-0〜6 の保留局では、gen-6 の局（本番が学んでいない局）の損失が value-mc5x2 の 0.37030 に対し value-mc6x2 は 0.36569。ゼロから 2 本は value-mc4bindauxx2 に +22.5 Elo、次の世代は value-mc5x2 に +9.1 Elo。1 本は gen-0〜6 のデータで約 80 分、gen-0〜7w のデータで 183〜200 分（IKA-451、原因は調べていない）。ウォームスタートの作り方（`--init-from <前の種 k> ... --epochs 6 --lr 5e-4 --keep last`）は gen-4・gen-5 の途中までの作り方で、経緯として残す。世代ごとの符号化 `data/selfplay-mcN-encoded.npz`（gen-7w は `selfplay-mc7w-encoded.npz`）と結合 `data/selfplay-mc01234567w-encoded.npz`（gen-0〜6 の結合 `data/selfplay-mc0123456-encoded.npz`、gen-0〜5 の結合 `data/selfplay-mc012345-encoded.npz`、gen-0〜4 の結合 `data/selfplay-mc01234-encoded.npz` も残る）は revision 4（revision 3 は `-encoded-rev3.npz`、revision 2 は `-encoded-rev2.npz` に改名して残した。IKA-430）。1 世代 40 万局を一度に符号化すると密な配列が 14 GB を超えるので、`encode_dataset.py --parts 16` で分けて読む（IKA-427）。世代の結合は shard のファイルから少しずつ写すので、主記憶は 3 GB ほどで済む（IKA-430）。ウォームスタートの 6 エポックの根拠（経緯）: gen-0〜3 で 6 エポックが 4 エポックに SPRT(0,10) H1（+15.4 [+2.9, +28.0]）、4 が 2 に H1（+10.8 [+1.3, +20.2]）。8 エポックは保留局の損失が 6 と同じで過学習の向き（IKA-405）。ゼロから学ぶ 30 エポックの学習は、27 エポック目から保留の損失が 0.3749〜0.3751 で止まった（IKA-432）。
- Q（`data/models/q-mc6.pt`、value-mc6x2 の答えで学び、胴体も状態入力と縛りの列を読む（`q_train.py --state-inputs --bind-inputs`）。value-mc6x2 の上で q-mc5 に SPRT(−10,0) H1、−0.1 [−8.0, +7.8]。IKA-438。value-mc7x2 の答えで作り直した q-mc7 は、value-mc7x2 の上で q-mc6 に SPRT(−10,0) が 4,000 対で決まらず −3.8 [−10.6, +2.9] だったので、Q は q-mc6 のまま。IKA-451。前の Q は q-mc5（IKA-432）、その前は q-mc4bindaux、IKA-430）は、評価モデルの世代を替えるたびに作り直す（9/30 ユーザーの決定。強さの本体は評価モデルの世代で、Q は小さな上乗せと扱う。IKA-401）: 新しい評価モデルが対戦評価で本番になったあと、新しい世代の局面 10 万を新しい評価モデルで `q_teach.py fill` し、`q_train.py --checkpoint --stop-after` で 30 エポック学ぶ（30 分以内の呼び出しに分ける）。新しい評価モデルの上、生成の形（`match_queue.py --pool`、幅 12）で前の Q と **SPRT(−10, 0)（非劣性）** で比べ、H1（10 Elo 以上悪いとは言えない）なら替える。`tools/q_drift.py` の r（Q のセルの MAE の増え方）は記録に残すだけで、判断には使わない。経緯: 以前は「r が 11% 以上なら作り直しを試し、SPRT(0,10) で H1 のときだけ替える」だった。q-mc1 は q-mc0 に H0（−7.6 [−20.1, +5.0]、IKA-348）。q-mc2 は q-mc0 に 3,999 対で決まらず +7.5 [+0.6, +14.3] で、ユーザーの判断で本番にした（IKA-400）。IKA-401 で、Q の差は候補集合が狭いほど効き、幅 64 ではほぼ消えることが分かった。q-mc0・q-mc1・q-mc4・q-mc4st・q-mc4bindaux は `data/models` に残る。
- M-C のデータ生成と対戦評価の候補集合は、葉の順位付けで `--rank-fill` を名指ししなければ `q-nocover`（Q は `data/models/q-mc6.pt`、無ければ止まる。IKA-338、IKA-438 から q-mc6）。`refs2` は人と打つ道具・検討で名指しすれば打てる。生成と対戦評価の Rust のワーカーは `q-nocover` だけを打ち、ほかの葉の順位付けを名指しすると止まる（`rustworker.unsupported`・`board_unsupported`）。IKA-341 からライブラリ（`_menus`・`PoolArm`）も同じで、名指しが無い葉の順位付けは `q-nocover`（Q が入っていなければ止まる）。人と打つ道具は、読める Q が無ければ `--width-only` のときだけ注記して `refs2` で打つ。検討と、深掘りする人と打つ道具は、Q が無ければ始めに止まる。refs の仕組み（`leaf_ranking`・`refs<N>`）は名指しでだけ打つ研究用に残す。
- 生成の設定と、対戦・計測の道具の設定がずれていないかは `agent_drift.py` が見る。`agent_drift.py` は、生成の設定（`rustworker.build_config`）と対戦評価の条件ごとの設定（`rustworker.board_config`）を、同じ生成の形のフラグから代役の推論サーバの上で実際に作る（`pokeuraou.workeragent`）。2 つの条件のそれぞれを生成の設定と値で比べ、違う欄があると `--check` が落ちる（`tests/test_worker_drift.py`）。比べから外す欄は `ALLOWED_DIFFERENT` に理由と一緒に書いたものだけで、対戦評価の `epsilon` は 0 でなければならない。ほかに 2 つを見る。道具が fill と Q の既定を生成と同じ形で解くか。時間で打つ対戦評価が、人と打つ道具と同じ打ち手を作るか（`play_game` の呼びを読む検査は IKA-463 で `play_game` と一緒に消した）。
- 裏を隠すノードの解き（基準の fill・計画・補完ごとの fill・積み・採点・fold・LP）は、生成（`generate_queue.py`）と対戦評価（`match_queue.py --pool`）では、port の 1 要求（`beliefnode.belief_payoffs`、`rust/src/beliefplan.rs`）で行う（IKA-455）。IKA-457 から、裏なしのノード・交代のノード・候補集合づくり・候補集合とノードの 1 要求（`moveNode`）も port の道で、IKA-458 から、手番の進行・裏の決定化・局の準備・自己交代・交代・1 局の手番も port の 1 要求で打つ（`playGame`。Rust のワーカーが過程の中で呼ぶ）。IKA-460 の段 4 で、これらの道の切り替え（環境変数 `POKEURAOU_GEN_PORT_*`、`--no-port-node`、`portlp.NODE` などのフラグ、`default_on_for_generation`・`default_on_for_play`）と、それが守っていた Python の道（補完ごとの積み・fold・`_per_completion`・Python の LP・交代の Python の行列）を消した。道は 1 つで、葉は推論サーバの葉（`inference.RemoteValue`）だけ。ほかの葉は `beliefnode.UnservedLeaf` で止まる。port が `fault` を返した要求は `portlp.PortFault` で、何が起きたかの文を出して局を止める（Python では解き直さない）。`playGame` が局の状態として返す `handoff`（裏が sheet で説明できない・候補集合が空など）は誤りではない。Rust のワーカーは handoff の局を記録せず、数だけを出す。
- 速さの内訳は `tools/profile_stages.py`（段の計時・重複呼び出しの計数・標本採り。既定で off）で測る。generation と match の workload は `--served` が要る。Rust のワーカーは timing の報告を書かないので、道具はワーカーの記録の最後の行（段の秒と手番の数）と過程ごとの CPU を読む。

## 守ること

- **記録:** 作業の記録は `records/IKA-NNN.md`（1 課題 1 ファイル、日本語）。`TODO.md` は 9/24 から凍結で、読むだけ（1.3 MB あるので grep で位置を出して読む）。記録を探すときは `grep -rn '<語>' records/ TODO.md GENERATIONS.md`。世代とレーティングの表は `GENERATIONS.md`。M-B と M-C は別の尺度で、M-C の原点は `hp-share/w12/hidden-bench`。
- **課題:** 管理は Notion のデータベース「Issues」（ページ「pokeuraou」の下、https://app.notion.com/p/f58fae0e4bf843e5b00c03873f17b328）。番号は IKA-NNN を手で振る（最大の No + 1）。9/25 に Linear から移った。Linear に残っているのは、未完了の子を持たない Done の課題。
  - ページのアイコンは Status に合わせる: Backlog ⚪・Todo 🔵・In Progress 🟡・Done ✅・Canceled ❌。課題を作るときも Status を変えるときも、同じ更新でアイコンを付け替える（`notion-update-page` の `icon`）。
  - ユーザーへの報告と Notion の本文で課題に触れるときは、番号をその課題のページへのリンクにする（例: `[IKA-372](https://app.notion.com/p/3e94b8acaa6c819788e7c10aef4379a7)`）。URL は Issues を `ID` で引いて得る。
  - 結果（取り込み・段の報告など）は Notion のコメントにせず、本文の先頭に地の文で書く: `notion-update-page` の `insert_content`・`position: {type: start}` で、`### YYYY-MM-DD HH:MM UTC — 書き手` の見出し、結果、`---`（区切り線）の順。区切り線で下の課題の本文と分ける。新しい結果ほど上に来る。
  - 今わかっていることのまとめは同じページの下のデータベース「Documents」（https://app.notion.com/p/60f5d15faf434348aafc7244996bbe58）に置く。課題は「何をするか」、ドキュメントは「今どうなっているか」（例: レーティングの履歴とランキング、読みの時間と精度）。結果が出て数字や結論が変わったら、該当するドキュメントを書き換えて `更新日` を上げ、`関連課題` に課題を足す。当てはまるドキュメントが無ければ作る。ドキュメントは記録や課題を読まなくても単独で意味が通じるように書く: 冒頭に要点、その次に「この資料で使う言葉」の表を置き、内部の略語（「今の規則」「過程」など）は使わずに言い換える。
  - 起票も報告も読んで分かることを優先する。数字の比較は表に、流れや依存は図（Notion の mermaid のコードブロック）に、曲線や分布は必要なら画像にする。タイトルは短く（目安 40 字以内）、何をするか・何を問うかだけを書く。経緯・条件・数字は本文に回す。
- **用語:** 同じページの下の「用語集」（https://app.notion.com/p/3e64b8acaa6c8195a66ce7bc42f24256）に従う。たとえば「控え」は「裏」、「完成形」は「裏の決定化」、「盤」は「対戦評価」と書く。コードの識別子・フラグ・JSON のキーは変えず、古い記録は旧名のまま読む。
- **日本語の書き方:** 報告・記録・Notion・担当への指示の日本語は、yomiyasu スキル（`~/.claude/skills/yomiyasu`）の規則を基本にする（ユーザー 10/1）。1 文ごとに誰が何をどうしたかを書き、道具や概念を擬人化しない。「壊れる・倒す・効く・潰す」などの比喩の動詞は、直接の操作や状態の変化に言い換える。「重要なのは」のような前置きと、修辞の否定対比を使わない。原文に無い主体・数値・原因・効果を足さない。1 文は 30〜45 字・読点は 0〜2 個を目安にし、絵文字・文末のコロン・ダッシュ記号・言い換えのカッコ・英単語の前後の不要な半角空白を使わない。数字の比較は表、流れは図にする決まりはそのまま。日本語で定着したカタカナ語（フラグなど）は、直訳の造語（旗など）に置き換えない（ユーザー 10/2）。
- **ファイル:** すべて LF（`tests/test_line_endings.py`）。Python の `write_text` は Windows で CRLF になるので、bytes で書く。`tools/` と `src/` に機械ごとの絶対パスを書かない（`tests/test_no_machine_specific_paths.py`）。`scratchpad/` は当時のコードをそのまま残す記録なので、lint しない・書き換えない。
- **master と Notion に入れる前のレビュー:** master に入れる変更はすべてサブエージェントのレビューを通す。文章を含む変更は yomiyasu スキルの検査も通す（ユーザー 11/27。コミットメッセージとコード内の日本語も対象にする）。運用は次のとおり。
  - どのエージェントが書いた変更も、同じレビューを通す。
  - レビューのサブエージェントは変更を書いたエージェントとは別にする。レビューのサブエージェントは差分（`git diff origin/master <tip>`）を読み、指摘か「指摘なし」を返す。返答にはレビューした tip の SHA を書く。ff や push をする tip がレビューした SHA と違うときは、レビューをやり直す。
  - 文章のファイルは、git が管理する `.md` のファイルと、人が書いた文章の `.txt` のファイルを指す。`scratchpad/`・`vendor/` の下と、計測の出力などの機械が書いたファイルは除く。
  - 文章には文章のファイルのほかに、コミットメッセージの日本語と、コードのコメント・docstring の日本語も入る。これらは足した日本語と直した日本語の部分だけを、標準入力から `run --stdin` と `verify --final -` に渡す。
  - yomiyasu の検査は変更を書いた側が回す（`yomiyasu_check.py run` と `verify`）。verify の 1 行目が「ハッシュが記録と合いました」を含めば通ったと数え、`not_run` のときは通ったと数えない。verify の 2 行目（`yomiyasu-check:` で始まる行）をレビューに添える。
  - 指摘を受けて直したら、直した差分をもう一度レビューに出す。直した文章には yomiyasu の検査もやり直す。レビューと、文章を含むときの yomiyasu の検査の両方が通るまで、ff も push もしない。
  - Notion への書き込み（課題の本文と結果の欄、ドキュメント、用語集、コメント）も、同じレビューと yomiyasu の検査を通す（ユーザー 11/27）。書き込む文は先に下書きにし、両方を通ってから書き込む。Status やアイコンだけを替える更新は除く。
- **本番の経路:** 生成を遅くする変更は遅れを上回る強さを対戦評価で示し、ユーザーが受け入れたときだけ入れる（ユーザーの判断 10/4。IKA-430 では、縛りの列の計算が生成を 3〜4% 遅くし（IKA-429）、評価モデルは +19.8 Elo だった。新しい評価モデルと Q での生成は 1 局 +5.4%、1 決定 +4.1%）。速さは前後を交互（ABBA）に回し、同じ窓で実時間を比べる（同じ exe、同じ長さのパスで）。規則を変えて局が変わるなら、対戦評価で弱くならないことを確かめる。
- **速さと強さの引き換え:** 探索を安くして局が変わる変更（順位付けや予算を安くするなど）は、同じ費用で判定する。生成向けは、同じ実時間で作ったプールから学んだ葉の強さで比べる（IKA-73 の形）。打ち手向けは、同じ時間の対戦評価で比べる。設定を固定した対戦評価で弱くなるだけでは捨てない（IKA-268・IKA-270 は捨てずにブランチに残してある）。
- **データ:** `data/` は git の外。生成データ・モデル・大会データ（standings）・使用率（priors）はここに置く。
- **環境:** Windows（PowerShell と Git Bash）。Git Bash の MSYS は `/` で始まる引数をパスに書き換える。1 コアや 30 秒を超える仕事を並べるときは、機械（8 物理・16 論理コア、主記憶 94 GB（2026-11 に 31 GB から増設）、RTX 5070）を取り合わないようにする。
