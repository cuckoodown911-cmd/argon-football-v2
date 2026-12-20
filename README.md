# Argon Football v4.0 Whole Picture 雙分區與雙向閉環自學引擎

[![雙分區主看板](https://img.shields.io/badge/Live_Dashboard-Dual_Zone_v4.0-2563eb?style=for-the-badge)](./docs/autopilot_latest.md)
[![TEST v4.0 一鍵掃描＋推送 Telegram & Muse](https://img.shields.io/badge/TEST_v4.0-Run_Scan_%2B_Push_Telegram_%26_Muse-16a34a?style=for-the-badge)](https://github.com/cuckoodown911-cmd/argon-football-v2/issues/new?title=%5BTEST%5D+%E7%AB%8B%E5%8D%B3%E6%B8%AC%E8%A9%A6+Argon+v4.0+%E6%8E%83%E6%8F%8F%E4%B8%A6%E7%99%BC%E9%80%81+Telegram+%E5%90%8C+Muse&body=%E7%9B%B4%E6%8E%A5%E6%92%B3%E4%B8%8B%E9%9D%A2%E7%B6%A0%E8%89%B2%E3%80%8CCreate%E3%80%8D%E6%88%96%E3%80%8CSubmit+new+issue%E3%80%8D%E6%8E%A3%E5%8D%B3%E5%8F%AF%EF%BC%88%E4%B8%8D%E5%BF%85%E6%94%B9%E4%BB%BB%E4%BD%95%E5%AD%97%EF%BC%89%E3%80%82%E9%9B%B2%E7%AB%AF%E6%9C%83%E6%96%BC+15+%E7%A7%92%E5%85%A7%E9%87%8D%E8%B7%91+v4.0+%E6%8E%83%E6%8F%8F%E3%80%81%E7%99%BC%E9%80%81%E6%B8%AC%E8%A9%A6%E9%80%9A%E7%9F%A5%E5%8E%BB+Telegram+%E5%90%8C+Muse%EF%BC%8C%E5%AE%8C%E6%88%90%E5%BE%8C%E6%9C%83%E8%87%AA%E5%8B%95%E5%9B%9E%E8%A6%86%E4%B8%A6%E9%97%9C%E9%96%89%E6%AD%A4%E6%B8%AC%E8%A9%A6%E5%96%AE%E3%80%82)
[![雙向自學與錯題本](https://img.shields.io/badge/Learning_%26_Error_Book-v4.0_Dual_Loop-9333ea?style=for-the-badge)](./docs/learning_report.md)
[![戰績與 CLV 圖表](https://img.shields.io/badge/Results_%26_CLV-Charts-0284c7?style=for-the-badge)](./docs/results.md)
[![盲測原始資料包](https://img.shields.io/badge/Blind_Raw_Packet-42h_5_Groups-4f46e5?style=for-the-badge)](./docs/daily_raw_packet.md)

> 💡 **一鍵即測用法（免識 GitHub）**：撳上面綠色 **「TEST v4.0｜RUN SCAN + PUSH TELEGRAM & MUSE」** 掣 → 新頁直接撳綠色 **Create** 掣 → 約 15 秒內雲端重跑 v4.0 並即時發送測試通知去 **Telegram 同 Muse**。

一套**鎖定 8 大真實 HxG 聯賽獨立自學參數（五大聯賽＋英冠＋荷甲＋葡超）、預測階段 100% 唔睇莊家賠率**嘅純足球情報分析、雙分區自動監控、CLV 與雙向閘口反事實閉環自學系統。

## 核心設計原則

1. **預測階段 100% 賠率盲測**：數據採集層以白名單強制丟棄一切莊家賠率欄位；攻守戰力模型、球員陣容量化、體能與戰術特徵、波膽模擬及自我進化優化全程唔讀取任何賠率。
2. **四層由底而上架構**：
   - **第一層（`football_v2/ratings.py`）**：時間衰減、L2 正則化、對手強度修正之主客分拆泊松攻守戰力模型，融合 2026/27 真實 `HxG / AxG` 與射門／角球合成 `xG`。
   - **第二層（`football_v2/intelligence.py`）**：以 ESPN 全季球員真實統計計算「今場正選 11 人 vs 慣常主力 11 人」嘅球員級攻守覆蓋率、主力門將撲救影響、精準休息日數與 14 日賽程密集度、死球角球相剋，以及近期 `入球 - xG` 把握力回歸雷達。
   - **第三層（`football_v2/predictor.py`）**：Dixon-Coles 雙變量泊松波膽矩陣與對稱溫度校準，輸出主/和/客真實機率、頭 5 大波膽、完整讓球與入球大細公平線及逐項歸因明細。
   - **第四層（`football_v2/evolution.py`）**：嚴格按比賽日順序進行樣本外滾動驗證（Walk-Forward），以 `RPS`、`Brier`、`Log-Loss` 及 `xG MAE` 對比聯賽歷史先驗與舊版簡易泊松基準，僅於樣本外表現嚴格提升時自動升級參數。
3. **可選最終派彩對照（`football_v2/hkjc_overlay.py`）**：預設關閉；只有當用戶主動提供香港馬會實盤賠率時，先將已鎖定嘅獨立純足球機率拎嚟檢核期望值，絕不反向影響模型。
4. **Google Sheets 雲端工作庫（`football_v2/sheets_sync.py`）**：一鍵建立並更新四個全中文分頁（總覽與自我進化、五大聯賽真實戰力榜、純足球預測工作台、預測核銷與誤差歸因）。

## 常用指令

```bash
# 執行全套單元測試（零警告）
python3 -W error -m unittest discover -s tests -v

# 一鍵同步五大聯賽真實數據、執行 2026/27 樣本外自我進化、預測未來賽事並同步 Google Sheets
python3 -m football_v2.cli run-all --days-ahead 4 --sync-sheets --force-refresh
```
