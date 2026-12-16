# v5：M6／M7 版本快照（2026-12-16）

分支：`feature/nchu-v5-m6-m7-checkpoint-20261216`。

此分支由 `feature/nchu-research-m2-m4` 的 `8accfb8` 接續，保存 M6 凍結、M7 執行器與 v5 目前進度；不合併 main，也不宣稱 M7 全部完成。

目前版本：`nchu_m4_v5_smooth_walkpaths`；協定：`nchu_m6_v2`；本機 frozen contract SHA-256：`8eb53a6a713fac5b3b4934efcaeab7dec432b62d0d6e68802544957a9ca661c1`。

## 已完成

- M6：65 維 research_v1 觀測、balanced_wait 獎勵、兩個動作、共用安全規則、需求／種子／互動預算及 runtime／source／input 雜湊凍結；新增 audit 與錯誤設定／版本拒絕。
- DQN、PPO 各 seeds 11／22／33，各 30 回合／16,200 次決策的框架；兩個 pilots 各 2 回合及推論檢查已通過。
- M7：Windows 獨立背景程序、PID／心跳／日誌、跨程序 OS 鎖、防重複啟動、逐回合 checkpoint（含 optimizer／DQN replay／RNG），以及 2026-12-16 使用者授權的無牆鐘時限連續執行入口。
- v5：共用 walking-area 20 點平滑，涵蓋 RL、基準與 GUI；新增西側 DQN 固定動作回歸與品質失敗自動證據保存。
- 正式訓練已保存 **108／180 回合**：六組各 **18／30**、共 **58,320 次正式決策**，這些已保存回合的六項品質計數皆為 0。
- 現有報表：訓練曲線、108 回合的 25 個交通結果指標、訓練進度、獨立失敗回合表、版本與失敗證據摘要。
- 保留使用者的 GUI 空拍背景對齊值（centerX=118.9、centerY=50.5、width=130.2、height=105.3）；這是人工展示校正，沒有新增現地精度聲明。

## 目前阻擋與待完成

1. **v5 已停止，尚缺 72 回合。** 2026-12-16 09:39:54，DQN／11 第 19 回合 morning／1110018 出現 1 次北側行人 jam；336 車／120 人全部完成、零碰撞／teleport／未完成，但不符合零 jam 契約。沒有排除失敗或更換種子重試。
2. **待決定研究方案。** 診斷候選 `pedestrian.striping.reserve-oncoming.junctions=0.5` 已通過三個固定動作回歸，但尚未套用。若改行人模型並維持原品質門檻，需另建 v6、六組重訓；若保留行人模型並續接 108 回合，必須明確建立新的驗收契約，不能偽稱仍符合原零 jam 規則。尚未啟動 v6，未放寬門檻。
3. 完成可比較的六組正式訓練後，再進行 M8：獨立 validation 選第 15／30 回合 checkpoint、凍結選擇、執行 1,080 案 RL／基準最終比較及不確定性報表。目前沒有正式排名或優於基準的結論。
4. 現場號誌／車流尚待人工調查；目前全部合成資料／工程假設。A2C、公平性／動態獎勵及 GPU 提速實測仍待後續。

## 在 GitHub 查看結果

- [訓練曲線](../../experiments/checkpoints/nchu-v5-m6-m7-2026-12-16/training.png)
- [108 回合詳細指標](../../experiments/checkpoints/nchu-v5-m6-m7-2026-12-16/episode_metrics.csv)
- [獨立失敗回合指標](../../experiments/checkpoints/nchu-v5-m6-m7-2026-12-16/failed_episode_metrics.csv)
- [版本與進度摘要](../../experiments/checkpoints/nchu-v5-m6-m7-2026-12-16/checkpoint-status.json)
- [本次中斷與候選修正](../progress/2026-12-16-m7-continuous.md)
- [候選修正診斷結果](../../experiments/checkpoints/nchu-m7-blocked-2026-12-16/candidate-validation.json)

Git 僅保存程式、設定、測試、可重播合成 fixture 與輕量報表。model／optimizer／replay／RNG、完整 FCD／SUMO 原始輸出與未追蹤簡報保留本機；此分支不能當作已上傳完整模型備份。

原始本機路徑是歷史追溯資訊。另一台電腦應用同版本環境 prepare 新 study；目前 v5 因品質失敗仍拒絕盲目續跑。不要對非空目錄再次 prepare。

## 驗證

本次推送前完整測試 **45 項通過，222.157 秒，退出碼 0**；暫存差異檢查通過。見 [本機驗證紀錄](../../experiments/checkpoints/nchu-v5-m6-m7-2026-12-16/push-validation.json)。先前 v5 共用物理規則另通過十案安全矩陣與十二案基準。北側新失敗仍保留，有限回歸通過不代表所有訓練情境已驗證，亦不會解除 M7 已知阻擋；遠端 CI 以該次提交的 GitHub Actions 結果為準。
