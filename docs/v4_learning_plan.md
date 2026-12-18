# Argon Football v4.0 Master Plan — 雙向閉環自學引擎（Dual-Sided Closed-Loop Learning Engine）

> **建立日期**：2026-12-18 HKT  
> **定位**：由「人手寫 `if` 規則揀 1 場波」正式升級為 **「全量預測 → 雙向誤差拆解（買錯輸單 ＋ 誤殺走寶）→ 8 大聯賽每週獨立自學進化 → 同馬會收盤價正面鬥準」** 嘅閉環學習系統。  
> **設計原則**：100% 純 Python 標準庫、零第三方依賴、跑於免費 GitHub Actions、嚴格防過擬合、絕不改動真金實盤主帳本（`autopilot_ledger.jsonl`）。

---

## 一、現狀診斷（v3.0 為何未做到真正學習）

| 現狀問題 | 實測證據（2026-12-18 審計） | v4.0 根本解法 |
| --- | --- | --- |
| 預測大腦零自動進化 | `config/model_params.json` 自 12/07 鎖定後 `evolution_history = 0`；已核銷 52 場實盤 `RPS = 0.2259`（隨機 `0.250`，頂尖市場收盤價約 `0.190–0.200`） | 拆出 **8 大聯賽獨立參數檔** `config/league_params.json`，逢星期二自動執行嚴格樣本外 Walk-Forward 重訓與概率校準 |
| 樣本太少無法學習 | 過去只記錄落注嘅 1–2 場波，每星期得 2 個數據點 | 8 大主戰場每週 **40–80 場全部賽前鎖定預測＋完場全量核銷**（每月 250–300 場真實誤差樣本） |
| 單向加閘口導致越篩越死 | 每次輸單就人手加一條 `if` 封殺，週末 44 場被攔走 11+ 個正 EV 候選（包括 4 場 57%–62% 有效勝率受讓盤），但從未統計「每條閘口到底係避雷定走寶」 | 建立 **閘口反事實審計帳本（Gate Counterfactual Audit）**，逐條規則結算「避雷值 (+) vs 誤殺走寶值 (-)」 |
| Gemini 缺乏持久化記憶 | 每次新對話重頭睇今日資料，冇定量錯題本 | 每週自動更新 `docs/learning_report.md`（系統錯題本＋誤殺走寶清單），Gemini 開波前必讀 |

---

## 二、v4.0 核心架構（4 個純標準庫模組）

```text
[HKJC 8 大聯賽全量賽程 (40–80 場/週)]
        │
        ▼ (開波前 <=24h 鎖定預測；T-90m~T-3m 刷新馬會收盤價)
1. football_v2/learning_ledger.py  ──► data/learning_ledger.jsonl
   ├─ 全量純足球預測（1X2 / O/U / AH / 預期主客入球）
   ├─ 馬會去水收盤價隱含機率（計算 Market RPS 基準線）
   └─ 影子候選紀錄（所有 EV >= +4% 但被閘口攔截之盤口 + 精確 blocked_by 閘口代碼）
        │
        ▼ (完場 FT + 110 分鐘自動抓 ESPN 官方賽果與射門)
   自動雙向核銷：
   ├─ 預測能力打分：Model RPS vs Market RPS、O/U Brier、入球誤差、隊伍/聯賽殘差
   └─ 閘口反事實核銷：每張被攔截影子單照算贏/輸/走盤盈虧與 CLV%
        │
        ▼ (每逢星期二 09:00 HKT 觸發 .github/workflows/weekly_evolution.yml)
2. football_v2/learning_engine.py  ──► config/league_params.json
   ├─ 8 大聯賽各自獨立 Walk-Forward 優化（半衰期、xG 權重、主場修正、溫度校準、入球偏差修正）
   ├─ 嚴格晉升守衛：僅當樣本外 RPS 與 O/U Brier 嚴格改善（且樣本 >= 60 場）先升級，防過擬合
   └─ 自動輸出雙向診斷：Top 失敗盲點（Type I）＋ Top 過嚴誤殺閘口（Type II）
        │
        ▼ (每次完場核銷／每週進化後自動繪製)
3. football_v2/learning_chart.py   ──► docs/learning_chart.svg + docs/learning_report.md
   ├─ 圖 1：每週預測誤差走勢（Argon Model RPS vs 馬會收盤價 Market RPS）
   ├─ 圖 2：概率校準檢驗（預測 50% / 55% / 60% / 65%+ vs 實際命中率）
   ├─ 圖 3：閘口避雷 vs 走寶淨價值橫條圖（綠＝避雷神器｜紅＝走寶元兇）
   └─ 專區：《給 Gemini 嘅本週雙向錯題本＋走寶清單》
```

---

## 三、關鍵技術規格（供下次實作一步到位）

### 1. 標準化閘口代碼表（`GATE_CODES`）
為了精確衡量每條規則到底係「幫你慳錢」定「累你走寶」，[`_evaluate_pick_options`](file:///home/antigravity/argon-football-v2/football_v2/autopilot.py#L420-L588) 將拆出無副作用診斷函數 `evaluate_candidates_with_gate_audit(...)`，為每個 `EV >= +4.0%` 且賠率 `1.60–2.60` 嘅候選標記攔截代碼：

| 閘口代碼 | 現行規則說明 | 屬於邊類風險控制 |
| --- | --- | --- |
| `BAN_UNDERDOG_HDC` | 禁止所有受讓盤（`own_line > 0.0`） | 早期主觀偏好（極大機會屬過嚴誤殺，優先驗證！） |
| `EV_CAP_EXCEEDED` | 帳面 `EV > 22%` 視為異常數據攔截 | 防壞數據（需驗證於 8 大真實 xG 聯賽係咪過緊） |
| `ODDS_OUT_OF_RANGE` | 賠率超出主區（HAD/HDC `1.70–2.25`、HIL `1.65–2.20`） | 避開低水磨盤與高賠波動 |
| `PROB_BELOW_FLOOR` | 有效勝率低於門檻（HAD `<50%`、HDC `<56%`、HIL `<58%`） | 高勝率紀律護欄 |
| `LEAKY_DEFENSE_GA` | 該方主／客場均失球 `>= 1.60` 或近 5 場均失 `>= 1.80` | 防漏水防線爆冷 |
| `LOW_L4_WINS` | 主隊近 4 輪 `<1` 勝或客隊近 4 輪 `<2` 勝 | 防狀態低迷隊 |
| `HIL_L5_TEMPO_MISMATCH` | 細盤近 5 場均球過高／主客大炒；大盤近 5 場多細波或均球過低 | 防近期節奏與模型背離 |
| `FATIGUE_CONTINENTAL` | 5 日內曾踢歐聯／歐霸／歐協聯 | 防體能與輪換疲勞 |
| `T45M_LINEUP_CANCEL` | 開波前官方正選觸發龍門／火力 `%`／Top 2 後衛撤回 | 臨場陣容紅線 |

> **自動評級標準（防樣本雜訊）**：
> - 樣本 `< 10` 場：`⏳ 累積樣本中`（**絕不因一兩場輸贏就亂改規則！**）
> - 樣本 `>= 10` 場且被攔截單假設盈虧 `<= -1.5u`：`🛡️ 有效避雷神器（保留）`
> - 樣本 `>= 10` 場且被攔截單勝率 `>= 58%` 兼假設盈虧 `>= +2.0u`（且平均 CLV `>= 0%`）：`💎 疑似走寶元兇（建議放寬／鬆綁，交用戶拍板）`

### 2. 「同莊家鬥準」公平基準計算（Market RPS）
- 讀取馬會開波前最後鎖定之 `HAD` 收盤價 `(O_H, O_D, O_A)`，以比例去水法（Proportional Devig）計算市場隱含真實機率：
  - `q_i = (1 / O_i) / sum(1 / O_j)`
- 完場後同時計算：
  - `model_rps = ranked_probability_score_1x2(p_H, p_D, p_A, hg, ag)`
  - `market_rps = ranked_probability_score_1x2(q_H, q_D, q_A, hg, ag)`
  - `rps_edge = market_rps - model_rps`（**正數＝我哋比馬會收盤價更準！**）

### 3. 8 大聯賽各自獨立參數與防過擬合守則（`config/league_params.json`）
- 每個核心聯賽（`EPL`, `LALIGA`, `SERIEA`, `BUNDESLIGA`, `LIGUE1`, `CHAMPIONSHIP`, `EREDIVISIE`, `LIGA_PORTUGAL`）各自維護獨立參數：
  - `half_life_days`（時間衰減）
  - `xg_weight`（真實 HxG vs 實際入球融合比例）
  - `home_adv_scale`（該聯賽主場優勢乘數）
  - `rho`（Dixon-Coles 低比分平局修正）
  - `temperature`（概率溫度校準，修正過度自信）
  - `goal_bias_scale`（修正該聯賽系統性高估／低估總入球）
- **晉升護欄**：必須於「嚴格時序樣本外（至少最近 60 場未見比賽）」同時達到 `new_rps <= old_rps - 0.0005` 且 `new_ou_brier <= old_ou_brier + 0.002`，先允許覆寫升級，並永久記錄前後對比到 `evolution_history`。

### 4. 一併執行的 3 個 v3.0 細修補（納入第一步）
1. **副區 `xG 雷達` 邊界微調**：欠運反彈改 `1.85–3.20`（唔再漏報西布朗 `@1.92` 類嚴重欠運隊）、靠運假熱門改 `1.35–2.10`（捉到拉素 `@1.91` 類過熱隊，同時剔除無人買嘅 `1.06` 超熱隊）。
2. **`daily_raw_packet.md` 視野延長**：由 `30 小時` 加至 `42 小時`，逢星期五中午已可提早覆蓋星期六晚英超／德甲／意甲主戰場。
3. **補齊德甲隊名別名**：於 [`team_names.py`](file:///home/antigravity/argon-football-v2/football_v2/team_names.py) 補上 `Monchengladbach → mgladbach`。

---

## 四、下次開工執行步驟（分 2 個獨立可驗證里程碑）

- **Milestone 1（資料閉環＋雙向審計看板＋3 個細修補）**：
  1. 補齊 `team_names.py`、`raw_packet.py` (42h)、`autopilot.py` (雷達邊界 + `evaluate_candidates_with_gate_audit`)。
  2. 新增 `football_v2/learning_ledger.py` 與 `football_v2/learning_chart.py`，寫入 `data/learning_ledger.jsonl`、`docs/learning_report.md`、`docs/learning_chart.svg`。
  3. 接駁入 `autopilot.py`、`autopilot_247.yml` 及主看板頂部按鈕列；新增單元測試覆蓋全量核銷、Market RPS 去水、閘口避雷/走寶評級。
- **Milestone 2（8 大聯賽獨立自學進化）**：
  1. 新增 `football_v2/learning_engine.py` 與 `.github/workflows/weekly_evolution.yml`（逢星期二 09:00 HKT 自動重訓）。
  2. 以 26/27 現有 1,200+ 場歷史執行首輪 8 聯賽獨立 Walk-Forward 進化，生成 `config/league_params.json` 並驗證 `RPS` 實質改善。
  3. 將 `league_params.json` 接駁入 `autopilot.py` 取代單一寫死參數，全套單元測試＋雲端實跑綠燈驗證。

---

## 五、Antigravity 離線期間可交予 Gemini 協作嘅任務（Zero Code，純分析驗證）

1. **藍圖壓力測試（同 Gemini 傾完再微調規格）**：請 Gemini 讀本文件 `docs/v4_learning_plan.md`，由足球分析師角度檢視：
   - 上面 9 個 `GATE_CODES` 有冇漏咗最容易「誤殺好波」或者「漏放伏波」嘅條件？
   - 8 大聯賽各自有冇特別需要獨立建模嘅特徵（例如德甲／荷甲高入球方差、英冠密集賽程疲勞、意甲低節奏平局）？
2. **本週末 44 場人手「雙向模擬學習」實戰（12/18–12/20）**：
   - 利用現有 [`docs/daily_raw_packet.md`](https://github.com/cuckoodown911-cmd/argon-football-v2/blob/main/docs/daily_raw_packet.md)，叫 Gemini 幫你記低兩組清單，星期一朝早對結果：
     - **A 組（實戰／重點看好）**：高勝率主區候選
     - **B 組（影子走寶追蹤，唔落真錢只記錄）**：特別揀 4–6 場「被系統現行規則擋走、但 Whole Picture 睇落好合理」嘅場次（例如今晚 **西布朗** 欠運 `-4.62`、**拉素** 靠運 `+6.23`、週末 **帕爾馬/富咸/博洛尼亞/柏林聯受讓盤**、**賓福特/羅馬假熱門**）
   - 星期一對完實戰結果，Antigravity 回來實作 v4.0 時就可以直接將呢輪真實反饋融入設計！
