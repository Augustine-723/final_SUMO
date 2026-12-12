# 中興校門智慧交通控制中心
> [新版說明](control-v2.md) 涵蓋新增的模型權重、時相與影片分析；下文記錄第一版行為。


本機工具沿用 Phase 6 的 19 維觀測、雙向請求、號誌清空限制與每秒負排隊獎勵。原有訓練、評估、GitHub Pages 和繳交檔案保留。介面使用 Python 本機伺服器與原生 JavaScript，無需 Node 建置。功能設計參考 [RL_SUMO_24 v39](https://github.com/hank050392/RL_SUMO_24/tree/8d988b0f01ab99316252ac88f313a45424c79f50) 的合法動作、驗證選模與影片校正概念。

![PPO 東向高流量回放](control.png)

## 安裝與執行

在專案根目錄，Ubuntu 或 WSL2 的 Python 3.11 / 3.12 環境執行。若系統已提供 SUMO 1.18.0 和 netconvert，可略過 eclipse-sumo 安裝。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install eclipse-sumo==1.18.0 -r requirements-control.txt
sumo --version
netconvert --version
python scripts/control.py --port 8765
```

開啟 [127.0.0.1:8765](http://127.0.0.1:8765/)。只綁定本機，請用終端機印出的完整網址。一台伺服器同時只跑一個工作。關閉分頁不會停止執行，重新開啟「實驗紀錄」可讀回結果。Ctrl+C 結束伺服器會中止進行中的工作。

## 從第一個實驗開始

1. 保留 Queue、PPO、模型種子 22、東向高流量與交通種子 701，按「執行實驗」。預設從 submission/Source_Code.zip 讀取封存權重。若要使用其他模型，只載入自己訓練且可信任的本機權重。
2. 各策略依序使用同一批路線，程式核對 SHA-256。切換模型可回放同一模擬時間點。地圖每五個模擬秒取樣一次。播放速度只影響回放，不改變 SUMO 或訓練速度。最後一步連線已關閉，請以未完成欄位判斷是否清空。
3. 「訓練模型」可選 DQN、PPO、DoubleDQN、MaskablePPO。新演算法先跑 3 回合測試，正式比較請各用相同預算和多個模型種子。訓練沿用原校門三組合成需求，不使用自訂評估檔。每五回合及最後一回合用 3 情境 × 2 個驗證種子 101、102，依未完成車輛與行人合計、車輛傳送與碰撞合計、平均排隊的順序最小化。測試路線不參與選模。
4. 回到配對模擬，選取相同種子與本機訓練來源，可比較 best 和 final。midpoint 僅支援原始封存 DQN/PPO。每次工作寫入 results/control/時間戳，包含設定、事件、日誌及適用的訓練紀錄與模型。新模型不隨程式發布。
5. Queue 依原始四臂排隊決策。MaxPressure 採簡化的均勻轉向假設，各入口壓力等於停止車數減去三個合法出口的平均停止車數，同組相加，平手維持。出口短且少有回堵時可能與 Queue 相同。DoubleDQN 以線上網路選擇下一動作，由目標網路估值。MaskablePPO 依五秒內能否切換遮罩，過渡時只保留無操作效果的目前群組，強制切換時只保留另一群組。原環境仍逐秒執行限制。沒有新增獨立行人時相。

## 匯入資料與限制

- 座標 CSV 沿用 sumo/nchu/geometry.csv 的 arm、latitude、longitude。每臂以同一中心開始，向外依序排列。限 NESW 四岔路、每方向一車道、相容號誌、主方向長度 20–2000 公尺。不支援任意 SUMO 網路、圓環與多路口。
- 需求 CSV 使用 data/nchu/offpeak_synthetic.csv 格式。每 900 秒需完整提供 28 組，最多八段，總需求上限 15000。site 欄沿用 nchu_gate 介面代碼，自訂路口請在 source 清楚標出來源。單獨匯入座標仍會使用選定的合成需求。
- MP4 在瀏覽器本機解碼。固定俯視、北朝上、路口置中的畫面可用背景差分與位置追蹤提出轉向候選。需人工核對、分類或略過。重播同一段可能重複計數，請勿重複採納。行人由人工記錄穿越臂。未校準真實車流、遮擋或密集車群辨識精度。匯出前確認未記錄項目可視為零，尾段按完整 15 分鐘模擬。匯出的 synthetic CSV 需在「配對模擬」匯入，原始影片不會送到伺服器。

## PPO Seed 22 診斷

以 SUMO 1.18.0、Python 3.12、PyTorch 2.5.1 CPU、SB3 2.4.1 執行。每組平均等待為五個回合各自完成車輛平均等待的算術平均；未完成是五個回合的合計。東西向請求比例以每組 2700 個決策計算，並非綠燈時間。詳見 [25 回合明細](../experiments/control/ppo22.csv)。

|控制器與推論|平均車輛等待（秒）|未完成車輛合計|東西向請求|
|---|---:|---:|---:|
|Queue|8.73|0|65.11%|
|PPO 最終，確定性|155.05|62|2.11%|
|PPO 中途，確定性|10.42|0|73.00%|
|PPO 最終，抽樣種子 42|14.92|0|46.00%|
|PPO 最終，抽樣種子 43|15.17|0|45.89%|

最終確定性策略在實際到訪狀態的平均東西向機率為 45.17%，取機率最大動作卻只請求東西向 2.11%。中途與最終模型差距支持繼續研究訓練後期的方向偏差。改變推論模式也會改變後續到訪狀態，無法單憑這組結果確認訓練失敗的原因。僅檢查一個失敗模型與五組既有交通種子，不足以推論新演算法表現。下一步用固定驗證集比較三個模型種子的最佳與最終版本，再用未參與選模的車流測試。

下列輸出目錄需為新目錄。可加 --seeds 701 縮小到單一路線。前兩個測試指令分別使用 Python 和 Node.js。

```bash
python -m unittest discover -s tests
node tests/test_motion.js
python scripts/control_audit.py results/ppo22-check
```

另有 [150 回合研究分支](https://github.com/Augustine-723/final_SUMO/blob/e7c35a78503b7c8c4a335099afb60123214a9bf6/experiments/checkpoint_learning_curves/findings.md)，訓練執行環境與測試種子不同，本次未混用其權重或結果。
