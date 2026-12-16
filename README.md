# Real-World Traffic Signal Optimization Using Deep Reinforcement Learning

**2026-12-16 版本快照：v5／M6–M7，正式訓練保存 108／180 回合，目前因北側行人 jam 阻擋。** 完成／待完成事項、版本分支與可直接查看的 CSV／曲線見 [v5 分支說明](docs/branches/nchu-v5-m6-m7-checkpoint.md)。候選對向條帶修正尚未套用，尚未完成正式演算法比較。

Windows / Conda `sumo_rl` 的中興大學路網、機車停車場及 GUI 啟動方式見 [路網更新與驗證](docs/nchu_simulation.md)。東西向每方向一條汽車車道加機車路肩，南北向每方向兩條；請由 Python GUI 入口啟用停車場跟燈與行人清空控制。

目前進度與下次接續事項：[2026-12-13 路網檢查節點及 RL 比較規劃](docs/progress/2026-12-13.md)，標籤 `checkpoint/nchu-layout-2026-12-13`。

M2／M3 的獨立號誌回放、65 維研究觀測與 balanced_wait 已完成合成驗證，使用方式見 [執行說明](docs/nchu_m2_m3.md)。M4 已開始 DQN／PPO 短程驗證及可續跑多種子訓練，規格、Windows 指令與 GPU 選配見 [M4 執行說明](docs/nchu_m4.md)。正式完整訓練與最終比較仍須依實驗進度確認。[先前暫停紀錄](docs/progress/2026-12-14-m2-m3-wip.md) 保留供追溯。

[最新完成節點與下次接續清單](docs/progress/2026-12-14-m2-m3-complete.md)。

[M4 目前節點、時限存檔與接續指令](docs/progress/2026-12-14-m4.md)。

[本次研究分支的範圍、驗證與已知阻擋](docs/branches/nchu-research-m2-m4.md)。

2026-12-15 已處理 CI 版本、左轉等待點與停車場速度覆寫問題，並補上不需原模型的安全回歸；驗收進度見 [第 1～3 項修復紀錄](docs/progress/2026-12-15-safety-fixes.md) 與 [操作說明](docs/nchu_safety.md)。v3 模型及失敗證據保留作歷史；正式 v4 訓練尚未開始，不能視為完整演算法比較。

M5 背景校正依使用者決定略過；M6 的正式實驗協定、版本守門與新 CPU v4 bundle 見 [M6 執行說明](docs/nchu_m6.md) 及 [準備節點](docs/progress/2026-12-15-m6.md)。本節點只凍結及驗證，不啟動正式訓練；下一步是 M7 的獨立 pilots 與 DQN／PPO 多種子實驗。

M7 的 55 分鐘獨立背景批次與防重複啟動方式見 [M7 接續節點](docs/progress/2026-12-15-m7.md)；目前 PID、協定雜湊、日誌與模型進度見 [自動交接文件](docs/progress/2026-12-15-m7-live.md)。新執行入口改用 `scripts/nchu_m7.py start/status`，新 study 為 `results/m4/session-20261215-cpu-v4-m7`；原 M6 bundle 保留作歷史。

最新接管進度：[M7 行人接點互阻修復與 v5 接續](docs/progress/2026-12-15-m7-recovery.md)。v4 失敗及 18 個完整正式回合保留作診斷；v5 使用共用 walking-area 平滑參數，改用 `results/m4/session-20261215-cpu-v5-m7`，不混用不同環境的模型。

v5 第一批已於 2026-12-15 19:58 正常到期暫停，六組模型各 8／30、共 48／180 正式回合，checkpoint 已核對；下一批沿用同一目錄，見 [收尾與續跑紀錄](docs/progress/2026-12-15-m7-v5-batch1.md)。尚未完成全部 M7 或最終演算法比較。

2026-12-16 使用者取消分批限制，改以 [M7 連續訓練入口](docs/progress/2026-12-16-m7-continuous.md) 接續相同 v5 study，完成剩餘 132 回合。新入口為 `nchu_m7_continuous.py`，保留 checkpoint／OS 鎖／品質門檻，實際狀態見即時交接文件。

2026-12-14 研究規劃：[先 DQN／PPO 多種子、後 A2C，現場時制、觀測與獎勵設計](docs/nchu_research_plan.md)。[現場人工調查範本](data/nchu/field_templates/README.md) 的未知秒數與數量仍留白；匯入器與兩種獎勵已可使用，公平性／動態獎勵仍待後續實作。

強化學習期末專題。正式研究路口為臺中市南區興大路 × 學府路（國立中興大學校門口）。目標是在此路口，比較 Fixed-Time、DQN 與 PPO 面對時變實測車流的表現。第一階段用合成十字路口驗證環境。每個進口一條直行車道，採固定時制；真實地圖、行人與模型訓練排在後續階段。

## 安裝

Ubuntu 24.04、Python 3.11，使用固定 SUMO 1.29.0 wheel 與相同版本的 Python 介面。先安裝 python3.11 及對應 venv，或用既有 Python 3.11 環境。圖形示範需要桌面顯示；CI 使用 xvfb。

```bash
sudo apt-get update
sudo apt-get install xvfb xauth libgl1 libglu1-mesa
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt eclipse-sumo==1.29.0
export SUMO_HOME="$(python -c 'import sumo; print(sumo.SUMO_HOME)')"
export PATH="$SUMO_HOME/bin:$PATH"
python scripts/check_environment.py --require-sumo-version 1.29.0
```

## 執行與驗收

從專案根目錄執行。每個指令都會使用 netconvert 從版本控制內的 XML 建立路網。

```bash
python scripts/demo.py
python scripts/demo.py --gui --output results/demo-gui.csv
python scripts/smoke_rl.py
```

固定時制 Demo 每秒寫出號誌相位、燈色、各進口停止車輛數及累積出發／抵達數。南北方向各每 6 秒一車，東西方向各每 8 秒一車，注入 240 秒，再觀察 120 秒。驗收條件為 140 輛車全數抵達、期末待處理數為零，且曾出現排隊與相位變換。GUI 與無圖形版本使用相同種子，應產生一致的 CSV。

SUMO-RL 測試每 5 秒送出一次動作，檢查 observation、reward、實際綠燈切換，以及第 12 次決策的 episode 結束訊號。此處的固定動作序列僅用於介面測試。真實路口後續須另建轉向衝突、全紅及行人清空限制，並驗證 RL 控制下的每次轉相。

## 實驗順序

1. 已定位[中興大學校門口與 OSM 路網](docs/data_sources.md)。確認各進口可通行車種、時段與號誌時相。
2. [校門口 Phase 3／4](docs/nchu_simulation.md) 已提供 15 分鐘觀測匯入、三組合成需求、OSM 道路幾何、行穿線與可執行的 SUMO-GUI 場景。本地實測需求、現行時制及校準仍待補。
3. 已完成 [Phase 5 Gymnasium 環境與 Baseline](docs/phase5.md)，可執行固定時制與排隊感應控制。[Phase 6 訓練與模型重播](docs/phase6.md)使用相同環境，比較 DQN、PPO 及兩項單因素試驗。
4. [Phase 7 配對評估及 Phase 8 繳交成果](docs/final.md)涵蓋 1,000 次模擬、兩項 PPO 消融、英文報告、簡報與展示影片。

GitHub Actions 的 Phase 1 SUMO smoke test 可重跑上述驗收並保留兩份逐秒 CSV。

## 既有資料處理範例

臺北 EI035 的[調查來源](docs/ei035_sources.md)、[需求轉檔及核對結果](docs/demand.md)保留供重現。現有 `scripts/process_demand.py` 與 `data/processed/ei035_*` 專屬臺北案例。
