# SUMO 1.29 與路口安全回歸

本節點處理 CI 版本、原 PPO／22 失敗案例，以及控制器共用規則。沒有啟動新的正式 DQN／PPO 訓練，也未使用測試集調整超參數。

## 版本一致

SUMO、sumo-gui、netconvert、TraCI 及 sumolib 均使用 **1.29.0**。CI 共用 `.github/actions/setup-sumo`，由 `eclipse-sumo==1.29.0` 安裝模擬器，避免 Ubuntu apt 安裝 1.18.0。大型舊訓練／評估 workflow 仍僅供手動觸發，本輪不執行。

Windows 已安裝 SUMO 1.29.0 的環境可執行：

```powershell
conda activate sumo_rl
python -m pip install -r requirements.txt
python scripts/check_environment.py --require-sumo-version 1.29.0
python -m pip check
```

版本檢查會拒絕不同的模擬器或 Python 介面版本。CI 額外安裝 CPU 測試依賴，讓 SB3 的 toy-task 續跑測試確實執行；這些測試不啟動正式交通策略訓練。

## 兩個修復

**主路等待位置。** 原北側左轉連接的第一段只有約 2.43 m；車輛在路口內等待時，車頭會停在北側行穿線附近。保守行人互鎖持續等待車輛清空，行人長時間等候後發生 jam 與車人碰撞。

路網產生來源現在依 `layout.json` 的 `internal_waiting_policy=approach`，為主路連接輸出 `contPos=0`，讓間隙接受／讓行等待留在進口停止線。道路形狀、每方向車道數、行穿線位置、內部行駛車道與衝突／讓行關係仍保留。這是緊湊路口的保守建模假設，尚未現地校準；可能減少左轉利用路口內等待的容量。`automatic` 僅供舊問題診斷。

**停車場速度覆寫。** 紅參考燈的 `setSpeed(0)` 會持續生效。舊程式只在 `P_in` 上管理它，機車越過邊界後便無法解除，連 teleport 到出口道路仍維持零速。現在追蹤該連線上曾受限制的車輛，離開 `P_in` 後以 `setSpeed(-1)` 交回 SUMO 正常跟車與讓行。出口仍沒有專屬號誌，僅能往東、西、北；不增加隨機違規比例或主路優先權。

保守的已進路口車輛清空、黃燈／全紅與行人互鎖繼續保留。安全控制不再依觀測選擇切換：同一需求與請求序列使用 19 維或 65 維時，控制物理規則相同。研究固定／感應／回放基準、DQN 及 PPO 都經同一個 `GateEnv`；基準動作計算另共用 `nchu_control.py`。

## 不需要原模型的回歸

原 PPO／22、evening／1220001 的 540 個請求與完整合成輸入已納入 `data/nchu/regressions/`。原場景可重現 1 次碰撞、17 次車輛 teleport、3 次行人 jam 警告；它們都是失敗證據，不是允許值。

```powershell
python scripts/nchu_safety_validation.py --out results/safety/recorded --trace
python scripts/nchu_safety_validation.py --suite --out results/safety/acceptance
python -m unittest discover -s tests -v
```

輸出目錄必須不存在或為空。單案 `--trace` 會保存 FCD、號誌、成本、SUMO 警告與完整 summary；固定請求回放不載入 RL 模型、不進行梯度更新。單元測試另逐人確認 112 位行人走過指定行穿線。

十案矩陣包含 recorded 交通種子 1220001／42／101、三種基準，以及交替、隨機、持續 EW／NS 請求。全部含雙向行人；共同種子核對路徑、時間與名義行人計畫。驗收要求全部完成、零碰撞、零車／人 teleport、零行人 jam 警告。

原種子另逐項核對 `reference.rou.xml` 的完整出發事件，跨平台只允許步行端點位置 0.02 m 的 netconvert 數值差異，其他 ID、車種、出發時刻與路徑必須一致。同平台的控制器仍比較完整路由檔雜湊，安全計數一律零。

0.02 m 只是跨平台資料比較的容差，不代表現場幾何已達此測量精度。

`nchu_quality.py` 將上述條件集中，訓練、基準及回歸共用；缺少計數也拒絕通過。`jammed_pedestrians` 是 SUMO 警告事件數，不保證是不同人的數量。急煞仍另外呈現，不因品質通過就宣稱現地安全已驗證。

## 接下來的 M4 邊界

驗收結果見 [2026-12-15 進度](progress/2026-12-15-safety-fixes.md) 與 [驗證摘要](../experiments/checkpoints/nchu-safety-2026-12-15/validation.json)。舊 v3 的 `BLOCKED.json`、模型及歷史結果維持原樣，不能接著當新環境模型比較。

目前設定名稱為 `nchu_m4_v4_approach_waiting`。本輪只修復與回歸，不建立正式訓練進度。之後確認執行預算，再使用新的實驗目錄 prepare／train，兩個演算法都重新訓練。新模型仍須通過長程品質檢查，不從有限回歸案例推論所有情境安全或 RL 已收斂。

舊的手動 Phase 6／7 workflow 仍屬歷史流程，不是 v4 正式研究入口；本輪未觸發它們，也不將下載的舊模型套用到新環境排名。

SUMO 參考：[contPos 與內部等待點](https://sumo.dlr.de/docs/Networks/PlainXML.html)、[setSpeed 與 -1 交回控制](https://sumo.dlr.de/docs/TraCI/Change_Vehicle_State.html)、[官方 Python wheel 安裝](https://sumo.dlr.de/docs/Downloads.php)。
