# 興大路 × 學府路｜平手時提前切換，值得嗎？

建議保留 Queue 作主要基準。這批 SUMO 模擬延續 [04 的六份 Q 表](control-v4.md)，未再訓練，也未重測 PPO 或 DQN。以下結果適用於專案的五種模擬需求，無法直接推論現場成效。

## 固定策略與新車流

[逐回合資料](../experiments/residual/holdout/episodes.csv) · [分情境與訓練種子統計](../experiments/residual/holdout/summary.csv)

1201–1220 × 五種情境，每組比較兩條規則及兩種殘差策略各三份模型（11、22、33）。同組核對路線 SHA-256、需求與 2,700 秒時長。平均等待以每回合完成者為分母，回合等權。每組都無未完成者及碰撞。以交通種子為單位保留情境及模型配對，重抽 10,000 次（亂數種子 42），列出百分位 95% 區間。區間只反映這些固定模型在新車流的變異。

|策略|車等秒數|相對 Queue 差值 [95% 區間]|行人等秒數|車等較短|車輛傳送次數|
|---|---:|---:|---:|---:|---:|
|Queue|8.752|基準|13.753|—|0/100 回合|
|Trend|8.766|+0.014 [−0.405, +0.729]|13.408|66/100|1/100 回合|
|ResidualQ|8.737|−0.015 [−0.269, +0.351]|13.904|162/300|3/300 回合|
|ResidualPed|8.863|+0.111 [−0.191, +0.500]|14.193|146/300|6/300 回合|

三種車等差值區間均跨零。Trend 在 balanced 1203 多等 35.16 秒。ResidualQ 與 ResidualPed 的最差車等均在 ped_peak 1205、模型 33，分別增加 46.555 與 38.900 秒。ResidualPed 加入 0.5 倍行人成本後，行人等待相對 Queue 仍增加 0.440 秒 [0.153, 0.698]。這無法單獨證明成本權重造成退步。各項區間未校正多重比較。

## 1105 的十組決策重播

[結果](../experiments/residual/diagnosis/cases.csv) · [前十分鐘軌跡](../experiments/residual/diagnosis/trace.csv)

balanced 1105 是先前已知的異常案例。Trend 車等 42.175 秒，Queue 9.0825 秒。第 40 秒兩側排隊皆空，Trend 要求切換。只在這一步沿用 Queue，後續按即時狀態重新決策，車等降至 8.6275 秒，最大排隊從 51 降至 11 輛，傳送由 1 降至 0。只允許第 10、40 秒使用 Trend 仍達 42.1625 秒。只允許第 40 秒時，前段狀態已不同，實際未改變 Queue 動作。結論限於該路徑，尚未定位路口內部阻塞的物理原因。

![切換新車流與重播方案](control-v5.jpg)

## 前 60 秒由 Queue 控制

[獨立試驗](../experiments/residual/warmup/episodes.csv) · [含直接配對差值](../experiments/residual/warmup/summary.csv)

事先固定 Warm60，從第 60 秒起使用 Trend。1301–1310 × 五情境 × 三規則，共 150 回合。Queue、Trend、Warm60 車等分別為 8.780、8.299、8.306 秒。Warm60 相對 Queue −0.473 秒 [−0.681, −0.262]，相對 Trend +0.008 秒 [−0.216, +0.228]。相對 Queue 最差增幅由 Trend 的 2.338 降至 1.272 秒，但三組都沒有傳送，無法驗證罕見堵塞風險。此批與前批車流不同，不跨批排名。

[已知失敗重播 1203](../experiments/residual/case1203/cases.csv) 中 Queue 為 10.56 秒，Trend 與 Warm60 皆為 45.72 秒、最多 52 輛排隊及一次傳送。兩者 SUMO 訊息都顯示 car_126 在第 906 秒由 :gate_4_0 傳送，與 1105 同車道。啟動限制不足以處理此案例，建議優先診斷共通阻塞點。

|順序|下一個實驗|判讀方式|
|---|---|---|
|1|balanced 1203，Queue、Trend、Warm60 共三次，記錄首次分歧與內部車道停滯|只檢查已知失敗能否重現與緩解|
|2|ped_peak 1205，固定模型 33，兩個殘差策略各撤銷首次不同於 Queue 的動作|檢查是否共享觸發點|
|3|固定候選後用全新種子分批評估|同時報平均、最差差值、傳送與未完成數，保留全部失敗回合|

## 重現

沿用專案環境與 SUMO 1.18.0，在根目錄執行。輸出目錄須尚未建立。控制中心的殘差頁可切換 800 回合資料及 1105 對照圖，Warm60 為離線實驗。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/residual_study.py results/hold05 --workers 8 --holdout
python scripts/residual_report.py results/hold05 --holdout
python scripts/trace_1105.py results/trace05
python scripts/warmup_study.py results/warm05 --workers 7
python scripts/warmup_study.py results/case05 --case1203
python scripts/residual_report.py results/warm05 --warmup
python -m unittest discover -s tests
node tests/test_motion.js
python scripts/control.py
```
