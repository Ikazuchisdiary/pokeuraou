# 2026-12-12 戦略コーチ分解・損益分岐 API と録画・ライブ棋譜の因果的 S2 / CTS `v3` 対応

CTS BO1（ランクマッチ・録画検討）向けに、候補手と基準手の期待値差を相手世界・反撃行動・1 ターン解決事実へ厳密分解して損益分岐点を返す **戦略コーチ API** と、`kifu_to_record`（`view="live"`）の未来リーク解消・S2 構造化タイムライン対応、およびフロントエンド（`pokestudio`）連携を実装した。

---

## 1. 戦略コーチ分解・損益分岐 API（`studio_coach.py`・`studio_api.py`・`analysis.py`・`match_store.py`）

### 正規化バンドル（`pokeuraou-coach-v1`）とサイドカー保存
- `analysis.Service` の 3 つのルート解析経路（経路 A: Bayesian M-SM `q_source`、経路 B: `solve_world_game`、経路 C: OTS / 控え非公開 / 公開局面の `q_source`）を単一の `CoachTurnBundle`（`schema: "pokeuraou-coach-v1"`）へ正規化した。
- バンドルは世界重み $w_k$、世界別利得行列（`pricesB64`, `<f8`）、有効行動マスク `avail`、相手均衡戦略 $y_k^*$、世界別の `position`・`sets`・`foeChoices` を保持し、`MatchStore.lock` 下で `<matchId>.coach.json` サイドカーへ原子的に保存する（16 件 LRU キャッシュ付き、試合削除時に連動削除）。
- 合わせて Bayesian M-SM ルート経路で `summary["ctsWorlds"]` が設定されていなかった欠落を修正し、`cts_world_summaries` から出力するよう揃えた。

### 反実仮想分解と 2 種の損益分岐逆算
比較対象の候補手 $B$ と基準手 $A$（既定 `"best"` 最善純粋手、`"equilibrium"` 均衡混合、または任意の `choice` 指定）について、LLM を介さず以下の数理分解と事実要約をミリ秒単位で返す。

1. **セル寄与の厳密分解と 1 ターン解決事実（`refutations` / `upsides`）:**
   - 各世界 $k$・相手反撃行動 $j$ の寄与 $c_{k,j} = w_k y_{k,j}^* \bigl(P_k[B, j] - P_k[A, j]\bigr)$ を計算し、総和 $\sum_{k,j} c_{k,j}$ が全体の期待値差 `evDelta` と一致する形でマイナス寄与上位（咎め筋）とプラス寄与上位（上振れ筋）を抽出する。
   - 上位セルは世界 $k$ の推定シートを反映した `Position` 上で `simulate_what_if`（Rust エンジン 1 ターン解決）を実行し、行動順・ダメージ・ひんし差（`turnFacts`・`keyDiffs`）および盤面投影用の `outcomeB` / `outcomeA` を付与する。
2. **型信念の損益分岐（`beliefBreakEven`）:**
   - 他の世界の相対重み比を固定したまま特定の世界 $k$（`perWorld`）または「種族×持ち物 / 技 / 特性 / テラス / SP」の特徴グループ $S$（`perFeature`）の事後確率を動かした線形条件から、手 $B$ が手 $A$ 以上になる損益分岐確率 `breakEvenWeight` を逆算する。全世界で $\Delta_k \le 0$ の場合は `globallyDominated: true` とする。
3. **行動読みの損益分岐（`actionReadBreakEven`）:**
   - `tools/why_action.py` の行動固定損益分岐を Bayesian 複数世界＋`avail` マスクへ拡張し、特定の相手行動（または「まもる系」「交代」等の行動カテゴリ）の選択確率 $p$ を動かしたときに手 $B$ が手 $A$ を逆転する閾値 `breakEvenProb` を算出する。
4. **決定論的要約文（`coachLinesJa`）:**
   - 上記の数値と 1 ターン解決事実のみからテンプレートで日本語要約文を生成し、ハルシネーションをゼロに保つ。

### 追加した HTTP エンドポイント
- `GET /api/matches/<id>/coach/choices?decision=N`: ルート全候補手（`narrow` 通過手）の勝率・均衡比率一覧を返す。
- `POST /api/matches/<id>/coach`: 保存済みサイドカーから任意の 2 手比較を即時分解する。サイドカーを持たない旧記録には HTTP `409`（`code: "coach_unavailable"`）を返し、UI からの再解析導線へ繋ぐ。
- `POST /api/studio/coach`: バンドル JSON を直接受け取るステートレス分解 API。

---

## 2. 録画・ライブ棋譜の因果的 S2（`seenVersion: 2`）と CTS `v3` 対応

- **S2 構造化タイムライン（`match_store.py`）:** `SEEN_VERSION = 2` とし、`build_turn_timeline` の `field` イベントに `field_scope()`（`global` / `own` / `foe`）、`switch` イベントに盤面追跡で入場スロットが一意に定まる場合の `slot`（`0` / `1`）を追加した。
- **`view="live"` の未来リーク解消と CTS `v3` 補完（`kifu_to_record.py`）:** 後半ターンで判明した相手技・持ち物・特性がターン 1 のシートに漏れていた旧挙動を廃止した。`_CausalSets` でターン $t$ 開始前の公開観測のみを蓄積し、`FieldPrior` が利用可能な環境では `SeatBelief(reg, fp, belief_config("v3"))`、大会データ不在時は `PriorCompleter` にフォールバックして各ターンのシートを因果的に補完する（HP 比率・消費 PP・`used`・メガ可能スロットを維持）。
- **ターン照合の汚染防止（`kifu_verify.py`）:** 当該ターンに初めて見えた相手技・持ち物は一時局面 `_with_revealed` にのみ注入し、`Position` 自体への未来情報混入を防止した。`ownChosen` と `foeChosen` の更新を分離し、記録上のシートで相手行動を再現できる場合（`foeChoiceOnRecord`）のみ `foeChosen` を更新する。

---

## 3. PokéStudio フロントエンド連携（別リポジトリ `pokestudio`）

- `src/lib/studioApi.ts` に戦略コーチ API 型定義と `fetchTurnCoach` / `fetchTurnCoachChoices` を追加した。
- `src/components/StudioView.tsx` に「戦略コーチ（なぜこの手？）」パネルを新設し、`対 最善手` / `対 均衡混合` 切替、全候補手プルダウン、推奨手リストからの `コーチ比較` 選択、`409` 旧記録のワンクリック再解析、4 セクション表示（結論＋カテゴリ寄与、咎め筋・上振れ筋カード、型信念の損益分岐、行動読みの損益分岐）を実装した。
- 咎め筋・上振れ筋カードの `盤面: 候補手B` / `盤面: 基準手A` 操作では、解決済みの `outcomeB` / `outcomeA` を追加リクエストなしで左ペインの 2vs2 アリーナへ直接投影し、`overlayCoachWorldPosition` により世界 $k$ 固有の技スロットで相手行動ラベルを復号する。

---

## 4. 検証

- **失敗確認テスト（未来リーク解消）:** 旧 `kifu_to_record(..., view="live")` では 4 ターン目に判明する `haze` 等や後から見えた持ち物・特性が 1 ターン目の相手シートに出現していたのに対し、新実装では 1 ターン目が既知技（`['protect']`）のみとなり、4 ターン目以降に初めて反映されることを確認した。
- **`pokeuraou` 単体テスト・静的検査:**
  - `tests/test_studio_coach.py`（10 件）＋ `tests/test_kifu_causal_s2.py`（10 件）：全 20 件 PASS（`-n 0`）。
  - 既存の棋譜・CTS 信念・解析・HTTP 系テスト（`test_kifu_record_fixes`・`test_video_kifu`・`test_kifu_verify`・`test_cts_bayesian_msm`・`test_unified_kifu_v2`・`test_live_http`・`test_http_server`・`test_live_capture`・`test_cts_belief`・`test_cts_likelihood_v3`・`test_analysis` 等）：計 200 件超 PASS（`-n 0`）。
  - `uv run python tools/check.py`（ruff / drift / gate / coverage / LF / 絶対パス / 用語チェック）：7/7 PASS。
- **`pokestudio` 検査:**
  - `npm run fmt:check`・`npm run lint`（oxlint）・`npm run typecheck`（`tsgo -b`）・`npx vitest run --maxWorkers=1`（10 件）：全通過。
