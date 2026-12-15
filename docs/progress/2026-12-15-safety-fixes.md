# 2026-12-15：CI、車人衝突與共用安全規則

本輪執行下一步第 1～3 項：版本對齊、失敗重現與修復、補強回歸。沒有啟動新的正式 RL 多種子訓練、A2C 或 GPU 實驗。保留原簡報及 v3 模型／診斷資料，不合併 main。

## 1. CI 與本機版本

- 模擬器、GUI、netconvert、TraCI、sumolib 都對齊 **1.29.0**。本機 Python 介面由 1.18.0 升級，`pip check` 通過。
- 共用 CI action 以固定版本的官方 wheel 安裝模擬器，移除 apt 的舊 SUMO 來源。`check_environment.py --require-sumo-version 1.29.0` 會拒絕錯誤版本。
- CI 安裝 CPU 測試依賴，執行完整單元／整合測試、十案安全矩陣與原有 12 案基準；失敗計數不放寬。
- 初次只對齊版本時，原先失敗的場景建置已通過，但後續 legacy 早峰 fixed 基準仍驗出碰撞。因此版本差異不是唯一問題，不能只靠版本更新宣稱修好。

## 2. 已修復的兩個問題

**左轉車占住行穿線。** 固定回放原 PPO／22 的 540 個請求，重現 1 次碰撞、17 次車輛 teleport、3 次行人 jam 警告。主路自動生成的路口內等待段只有約 2.43 m，北側左轉車在此停等，與行穿線重疊，阻擋行人及安全互鎖。

主路連接改以 `contPos=0` 在進口停止線接受間隙／讓行，保留內部行駛路徑、交錯形狀、車道數、行穿線與 G/g 讓行關係。`layout.json` 明列 `internal_waiting_policy=approach`，這是容量可能較保守的工程假設；`automatic` 只用於診斷。

**停車場零速命令沒有解除。** 擴大驗證後，感應控制出現另一個僵局：受 `setSpeed(0)` 限制的機車越過 `P_in` 後，舊控制器便不再管理它；其零速命令連 teleport 後仍持續。現在追蹤本連線的速度覆寫，車輛離開支路後以 `setSpeed(-1)` 交回 SUMO 跟車／讓行。參考燈、無專屬號誌、出口僅往 E/W/N 及入口車流讓行規則保留。

保守清空互鎖沒有為此放寬；沒有停用碰撞偵測、刪除交通種子、禁止原本合法的轉向，或增加隨機違規比例。

## 3. 回歸與共用規則

- 固定動作資料與全部合成輸入納入 `data/nchu/regressions/`，新的回歸不需要原模型或任何 RL 梯度更新。
- `GateEnv` 對 19／65 維觀測共用相同安全控制，觀測選擇不改變交通物理規則；固定／感應基準共用 `nchu_control.py`。
- `nchu_quality.py` 將碰撞、車／人 teleport、未完成及行人 jam 的零失敗條件集中；缺少計數也不能通過。
- 單元測試保護進口等待設定、速度命令解除、觀測間物理一致、停車場需求計算、版本拒絕、固定動作的完整通行及 112 人的指定行穿線。
- 本機最後一輪完整測試：**34 項通過，257.093 秒**。使用共用安全規則重跑的 12 案 fixed／actuated 基準也全部通過品質檢查。
- 十案矩陣的逐案結果及 CI 狀態見 [validation.json](../../experiments/checkpoints/nchu-safety-2026-12-15/validation.json)。輸入含三個 recorded 種子、三種基準與四種邊界請求；全部保留雙向行人。

十案已全數完成，每案 378 車、112 人通行，零碰撞、零車／人 teleport、零行人 jam 警告。原種子的四種控制器亦在執行後逐項核對完整路由參考。驗證資料包含 [十案明細](../../experiments/checkpoints/nchu-safety-2026-12-15/acceptance.json)、[12 案基準](../../experiments/checkpoints/nchu-safety-2026-12-15/legacy_baselines.csv) 與 [修正前後證據](../../experiments/checkpoints/nchu-safety-2026-12-15/before_after.json)。

| 固定輸入案例 | 碰撞 | 車輛 teleport | 行人 jam 警告 |
|---|---:|---:|---:|
| 原 PPO／22 請求、原場景 | 1 | 17 | 3 |
| 只修進口等待、感應控制 | 0 | 9 | 2 |
| 兩項修正後、原 PPO／22 請求 | 0 | 0 | 0 |
| 兩項修正後、感應控制 | 0 | 0 | 0 |

新增回歸原先將 Windows 路由 XML byte hash 寫死，導致 Linux CI 在安全計數已通過後仍因位元組差異失敗。現改為核對所有 ID、車種、出發秒數、路徑與行人方向；只有步行端點位置允許 0.02 m 數值差，並有拒絕較大偏移／出發時刻／路徑改動的測試。此容差不是現地測量精度。同平台各控制器仍要求完整路由雜湊一致，沒有放寬碰撞等安全條件。

CI 的每次結果由 GitHub 按提交保存，請以 [本分支最新檢查](https://github.com/Augustine-723/final_SUMO/actions?query=branch%3Afeature%2Fnchu-research-m2-m4) 為準；本輪驗收 JSON 記錄的是本機測試，不將尚未完成的遠端檢查預先標成通過。

上述是有限回歸與模擬品質驗收，不是現地安全保證，也不代表新環境的 RL 已完成訓練或收斂。

## Windows 重跑

```powershell
conda activate sumo_rl
Set-Location C:\master\DRL_course\final_project\final_SUMO
python scripts/check_environment.py --require-sumo-version 1.29.0
python -m unittest discover -s tests -v
python scripts/nchu_safety_validation.py --out results/safety/new-recorded --trace
python scripts/nchu_safety_validation.py --suite --out results/safety/new-acceptance
```

每次使用新的空輸出目錄。原始 FCD、號誌、成本及警告留在本機 `results/safety-20261215/`，Git 保存輕量驗收報表與可重跑輸入。

## 下一節點

目前設定名稱已更新為 `nchu_m4_v4_approach_waiting`；本輪沒有 prepare／啟動新的正式訓練。第 1～3 項的完整驗收結束後，再確認時間預算，為 v4 建立新的實驗目錄並重新訓練 DQN／PPO。

v3 的 `BLOCKED.json` 及舊模型維持歷史狀態，不能直接續跑或納入 v4 排名。先前宣稱 root cause 尚未定位的紀錄保留作歷史，修復說明以本文件及 [安全回歸說明](../nchu_safety.md) 為準。後續仍須完成六模型各 30 回合、獨立選模與最終測試；現場調查、A2C 及動態獎勵尚未啟動。
