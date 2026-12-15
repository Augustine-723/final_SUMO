# 固定動作安全回歸

`ppo22-evening-1220001/` 保存原 v3 PPO／22 第 2 回合的 540 個車行請求（每 5 秒一次，共 2,700 秒），以及相同的合成需求、雙向行人資料與名義號誌時間表。它是失敗案例的固定輸入，**不是訓練成果，也不是現場量測**。

原場景使用自動路口內等待點時，這組輸入可重現 378 車／112 人完成、1 次車人碰撞、17 次車輛 teleport 及 3 次行人卡住警告。完成數包含 teleport，不能據此判定有效。

請從專案根目錄執行：

```powershell
python scripts/nchu_safety_validation.py --out results/safety/recorded --trace
python scripts/nchu_safety_validation.py --suite --out results/safety/acceptance
```

回歸只回放請求，不載入 SB3、不進行梯度更新，也不需原模型或 replay buffer。每次使用新輸出目錄，避免覆寫結果。套件及 SUMO／netconvert 應使用 1.29.0。

`--suite` 包含三個 recorded 交通種子、固定／感應／回放基準，以及交替、隨機、持續請求單一車行組等邊界案例，共十案；所有案例都包含雙向行人。相同種子核對相同路徑、時間長度與名義行人計畫。驗收要求零碰撞、零 teleport、零行人卡住警告，以及全部完成。

`actions.json` 的 `original_failure` 是修正前的歷史證據，不是允許失敗的門檻；修正後仍以零失敗驗收。資料夾的 `.gitattributes` 保留原始位元組，避免 Git 的換行轉換破壞輸入 SHA-256。`internal_waiting_policy=automatic` 僅供重現舊問題，正式設定使用 `approach`。

`reference.rou.xml` 保存原交通種子全部出發事件。跨 Windows／Linux 逐項比較 ID、車種、出發秒數、道路路徑及行人方向；只有由 netconvert 車道長度導出的步行端點允許 0.02 m 數值差異，不以 Windows XML 的整檔 byte hash 判定跨平台相同。各控制器在同一平台仍須有相同完整路由 SHA-256，碰撞／teleport／jam 條件不放寬。
