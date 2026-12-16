# 2026-12-16：接續 v5 全部剩餘模型訓練

**最新狀態：本次已於 09:39:54 因 DQN／11 第 19 回合的行人 jam 停止，未完成全部訓練。六組各保存 18／30，共 108／180 回合，尚缺 72。** 失敗證據已自動保存；沒有略過或重試失敗回合。來源與模型未變更，等待研究方案的選擇後才可恢復。

使用者已明確取消分批及 55 分鐘限制，要求完成所有模型的剩餘回合。沿用 `results/m4/session-20261215-cpu-v5-m7`，由六組各 8／30、共 48／180 回合接續，剩餘 132 回合；不重新 prepare 或重做已保存進度。

## 本次執行政策

新增外部執行入口 `scripts/nchu_m7_continuous.py`，使用原 `run_training(root, infinity)`，單一背景 worker 跑到全部目標完成或品質／runtime 失敗。沒有修改凍結的環境、訓練器、需求、演算法超參數、互動預算、種子或安全層，因此原 study 的協定與 checkpoint 保持相容。

v5 contract SHA-256：`8eb53a6a713fac5b3b4934efcaeab7dec432b62d0d6e68802544957a9ca661c1`。

原 frozen config／protocol 中的每批 60／55 分鐘屬於舊執行政策；使用者的新指示優先，本次以獨立 execution-policy 記錄覆寫牆鐘時限，不改寫舊契約或偽造舊雜湊。新 launcher 自身的 SHA-256、完整原始碼副本、初始進度與政策文字保存在該次 `batches/<run_id>/`。仍有每回合 checkpoint 與共用 OS 鎖。

目前資料仍為合成需求／時制。此次只完成剩餘訓練，不自動啟動 M8 驗證選模或 1,080 案最終測試；訓練達到 30 回合不代表收斂或優於基準。

## 查看／恢復

```powershell
conda activate sumo_rl
python scripts/nchu_m7_continuous.py status --root results/m4/session-20261215-cpu-v5-m7
# 僅在程序已停止、無品質失敗且來源／版本相符時恢復：
python scripts/nchu_m7_continuous.py start --root results/m4/session-20261215-cpu-v5-m7
```

請使用新的 continuous 入口；舊 `nchu_m7.py start` 仍保留原本 55 分鐘行為，不應用它來接續本次無時限要求。兩者共用相同 OS 鎖，因此不能同時訓練。

PID、日誌、開始時間、心跳與八組進度見 [即時交接文件](2026-12-15-m7-live.md) 及 study 下 `active-run.json`。每 15 秒更新，斷電後可能殘留舊文字；狀態查詢會同時檢查 PID 與 OS 鎖。

品質失敗會停止並保存固定動作重播證據，不盲目重試或排除失敗回合。若交通規則需要變動，必須另開 study，不將不同環境的模型混入排名。一般程序中斷則從上一完整 checkpoint 的 model／optimizer／DQN replay／RNG 接續。

## 啟動前驗證

本次 run ID：`20261216T003708Z-continuous-d690d3d8`；PID `8256`；台灣時間 2026-12-16 08:37:08 啟動，無牆鐘截止。已在 launcher 返回後核對程序、心跳及 OS 鎖，實際重複 start 被拒絕（退出碼 2），沒有新增第二個 worker。當前狀態仍以即時交接／status 為準。

確認目前無 worker、六組各 8 回合、v5 source 與 runtime 相符。連續執行入口的兩項測試通過（1.568 秒、退出碼 0），核對不重設預算、無牆鐘截止、部分進度不能誤標完成，以及重複啟動／鎖競爭的拒絕行為。正式啟動前另外核對現有 checkpoint 的 identity、步數與所有 artifact 雜湊。

程式、輕量進度與報表已整理為 [v5 Git 版本快照](../branches/nchu-v5-m6-m7-checkpoint.md)；完整模型及原始模擬輸出保留本機。使用者背景校正納入版本快照，未追蹤簡報保留本機。

09:18 監看節點：六組各完成 15／30、共 90／180 正式回合，尚無品質失敗；第 15 回合候選 checkpoint 全部保存，未進行 validation 選模或 final test。當時狀態快照見 [halfway.json](../../experiments/checkpoints/nchu-m7-continuous-2026-12-16/halfway.json)，連續 worker 繼續推進剩餘回合。

## 09:39 的新失敗與待決策事項

失敗回合：DQN／11，第 19 回合，morning／traffic_seed=1110018。所有 336 車／120 人完成，碰撞／車人 teleport／未完成皆為 0；`pedestrian_109` 在北側 `:gate_c0` 於 508.4 秒 jam 一次，仍不符合目前零 jam 契約。

自動保存的 fixture 在 `models/DQN-11/failures/episode_0019_26baa221/`，含 540 個動作、原始需求、路由、路網與 SUMO 日誌；已另存 [可重播 fixture](../../data/nchu/regressions/dqn11-morning-1110018/actions.json) 與 [失敗快照](../../experiments/checkpoints/nchu-m7-blocked-2026-12-16/failed_episode_0019.json)。

以相同動作及車流重播，20／40／80 點 walking-area 平滑均在同一時間產生同一警告，顯示提高插值精度不足以解決。FCD 顯示 498～508 秒兩位相向行人在北側 crossing／walking-area 接點互阻。

診斷候選設定 `--pedestrian.striping.reserve-oncoming.junctions 0.5`（原預設 0.34）可消除此案例；若再將一般 sidewalk 的 reserve-oncoming 改為 0.5 也通過，但涉及更多行為變動，因此候選優先只改 junctions。兩案皆保留原 jam 門檻／碰撞檢查並完成全部需求。這是工程候選，不是現場校準。

待使用者決策：保留零 jam 門檻並修正行人模型，必須另建 v6、六組重訓，108 回合保留為診斷；若要保留現行模型並續接 108 回合，需明確將 jam 改列診斷並建立新的驗收契約，不能假裝仍符合原零 jam 規則。兩者都不會悄悄混用原契約或刪除失敗。

候選 junctions=0.5 已通過三個固定動作回歸：本次北側 DQN 第 19 回合、先前西側 DQN 第 4 回合、PPO／22 歷史失敗動作。各案六項品質欄位皆為 0，詳見 [候選驗證](../../experiments/checkpoints/nchu-m7-blocked-2026-12-16/candidate-validation.json)。這仍是診斷候選；未修改目前 v5 的模型或驗收規則，後續正式採用前仍需完整驗收。
