# M6：正式實驗協定與續跑準備

後續更新：M7 新增背景執行器與共用鎖，已另建 `results/m4/session-20261215-cpu-v4-m7`；目前啟動／續跑請使用 [M7 接續節點](progress/2026-12-15-m7.md)。下列 M6 目錄與雜湊保留作開訓前歷史，不再用目前來源續跑舊 M6 bundle。

M5 背景校正依使用者決定略過。本節點沿用安全修復後的 v4 路網與控制，完成 DQN／PPO 實驗凍結；不啟動正式交通策略訓練，也不更動 GUI 背景或現場調查範本。

## 凍結內容

設定來源是 [configs/m4.json](../configs/m4.json)。保留既有 M4 執行入口，M6 是開訓前的協定與稽核節點，並非另一套訓練器。

| 項目 | 本輪設定 |
|---|---|
| 實驗／協定 | `nchu_m4_v4_approach_waiting`／`nchu_m6_v1` |
| 演算法與模型種子 | DQN、PPO，各 11／22／33 |
| 正式預算 | 每模型 30 回合 × 540 決策＝16,200 次；六模型共 97,200 次 |
| Pilot | 各演算法 2 回合，獨立模型與 checkpoint，不計入正式預算 |
| 每回合 | 1,800 秒合成需求注入＋900 秒清空；0.2 秒模擬步長，每 5 秒請求一次 |
| 訓練情境 | offpeak／morning／evening；每三回合各一次隨機排序，每模型各情境 10 回合 |
| 配對需求 | 同一模型種子的 DQN／PPO 使用相同情境順序、交通種子與需求；三個模型種子彼此獨立 |
| 觀測與網路 | `research_v1`，65 維 float32，固定正規化並截於 [0,1]；兩層 [64,64] MLP |
| 動作 | 0 請求 EW 車行服務；1 請求 NS 車行服務；共用安全層決定實際燈色 |
| 獎勵 | `balanced_wait`，三項等待成本權重均為 1；不加切換、公平性逾時或動態權重 |
| 調參 | 本輪使用事先指定的兩組超參數，各演算法新增調參試驗數為 0；不宣稱最佳調參 |
| 計算裝置 | 本機正式 bundle 固定 CPU，Torch 單執行緒；同一 study 不切換 CPU／CUDA |
| 分批時限 | 每次 train／validate／test 最多 60 分鐘；到時回退至上一完整回合 checkpoint |

DQN 超參數：learning_rate=0.0005、gamma=0.98、buffer_size=20000、learning_starts=180、batch_size=64、train_freq=4、gradient_steps=1、target_update_interval=540、exploration_fraction=0.55、exploration_final_eps=0.05。

PPO 超參數：learning_rate=0.0003、gamma=0.98、n_steps=180、batch_size=60、n_epochs=5、gae_lambda=0.95、clip_range=0.2。兩者互動預算相同，更新次數及訓練耗時不強制相等。PPO rollout、minibatch 與 DQN 更新批次必須整除單回合決策數，避免套件向上湊整造成超額互動。

## 觀測與獎勵的解讀

65 維包含 N/E/S/W/P 的排隊、車數、最長累積停止時間、距離上次服務時間、未入網車數；四條主路行穿線的等待人數、等待時間與占用；實際車行／行人燈色；階段／回合時間與獎勵權重。完整順序保存在 `protocol.json`，不能任意重排。

車數／排隊的參考量由產生後的進口車道長度計算：一般車道每 7.5 m 一個儲車單位、機車專用帶每 3.5 m 一個；等待、服務間隔與階段時間除以 120 秒，行人排隊除以 20，回合時間除以 2700 秒。這些是模擬代理值，不是量測容量；超出範圍會截斷，觀測也假設能取得全模擬網路狀態。

```text
reward = -(vehicle_stopped_s + departure_delay_s + pedestrian_wait_s)
```

- 每 0.2 秒取樣；汽機車速度小於 0.1 m/s 的停止時間全部計入，包括停車場與路口內部。已到預定出發時間但尚未插入路網者另計延遲，避免把等待推到模擬邊界之外。
- 行人計入首次進入行穿線之前的停止時間；穿越中受阻另列診斷。車輛乘載人數未建模，因此一車秒與一人秒各扣一分，不能稱為等人數加權。
- 例如車輛停止 10 秒、入網延遲 3 秒、路側行人等待 5 秒，reward=-18。沒有抵達正獎勵或額外切燈懲罰；安全是控制與驗收條件。
- 公平性、最長等待仍需報告，但目前沒有額外逾時懲罰。日後改獎勵應開獨立實驗，DQN／PPO 都重訓。

## 安全、驗證與最終測試

名義共同綠最短 10 秒、最長 45 秒；清空階段 5 秒、黃燈至少 3 秒、全紅至少 2 秒。獨立行人時間表、路口內車輛、讓行與行穿線互鎖可能延遲實際服務；45 秒不是對實際紅燈或等待時間的上限承諾。這些都是工程假設，沒有新增現場箭頭燈或違規比例。

停車場出口無專屬號誌：往 E 參考 EW，往 W／N 參考 NS，不允許 P→S。維持正常跟車、衝突與讓行；沿用停止線等待間隙及解除停車場速度覆寫的兩項修復。

訓練、選模及基準使用相同的零失敗條件：碰撞、車輛 teleport、行人 teleport、未完成車輛、未完成行人、行人 jam 警告事件均為 0，缺少欄位也不通過。緊急煞車另列診斷。有限案例通過不代表現地安全認證。

驗證只比較第 15／30 回合 checkpoint，使用三個訓練情境 × 交通種子 101／102。所有案例先通過品質門檻，再選平均 balanced_wait return 最大者；同分選較早回合。六模型預算完成後才能選模；模型選擇固定後才可跑最終測試。

最終測試使用 6 情境 × 20 個共同交通種子 2001～2020，包含 directional／reversal／pedestrian_parking_peak。RL 共 720 案，加上合成回放、假設固定時制、排隊感應共 360 案，合計 1,080 案。不得根據最終測試調參、改獎勵或挑種子；不完整報表不發布正式排名。

目前沒有現場量測，因此 replay 是**合成時制回放**。之後取得現場資料需建立新 study，不能把本輪結果改名為實測成效。

## 凍結與續跑檔案

`prepare` 拒絕覆寫非空目錄，保存以下檔案：

- `experiment.json`：設定、路網／程式／依賴來源及六情境輸入的 SHA-256。
- `protocol.json`：可閱讀的觀測、獎勵、控制、預算、完整訓練順序、資料分割與續跑規則。
- `runtime.json`：實際 Python、OS／架構、SUMO／netconvert 與訓練套件版本。Torch、SB3、Gymnasium、NumPy、TraCI、sumolib 必須符合指定版本；同一 study 執行前要求與凍結 runtime 完全一致。
- `hardware.json`：裝置盤點，不能當作 GPU 提速證據。
- `readiness.json`：`audit` 驗證實際產生的路網、名義號誌、空間維度、需求數及獎勵核算，不啟動 SUMO 車流或學習。

版本要求：SUMO／netconvert／TraCI／sumolib 1.29.0；SB3 2.4.1、Gymnasium 0.29.1、NumPy 1.26.4；CPU Torch 2.5.1+cpu（CUDA 選配為 2.5.1+cu121，需另建 study）。`status` 可用來查看紀錄；訓練、評估與基準執行前另檢查 runtime。跨平台重新執行應在該平台 prepare 新 bundle，不承諾跨平台逐位元訓練重現。

完整回合 checkpoint 保留 policy、optimizer、DQN replay、Python／NumPy／Torch RNG、探索進度與來源協定雜湊。未完成回合不接續 SUMO 中間狀態，而是從上一完整回合重跑；因此牆鐘耗時可能含被捨棄的互動，正式預算計算僅使用保存的完整回合。v3 或本輪前建立的 v4 bundle 不續入此新協定。

## Windows 操作

本次已準備的本機目錄為 `results/m4/session-20261215-cpu-v4-m6`。以下是檢查指令，不會開始訓練：

```powershell
conda activate sumo_rl
python scripts/nchu_m4.py audit --root results/m4/session-20261215-cpu-v4-m6
python scripts/nchu_m4.py status --root results/m4/session-20261215-cpu-v4-m6
```

另一台電腦要新建 bundle，先安裝對應固定版環境，再執行一次：

```powershell
python scripts/nchu_m4.py prepare --root results/m4/my-v4-m6-study --device cpu
python scripts/nchu_m4.py audit --root results/m4/my-v4-m6-study
```

M7 開始時才執行以下訓練指令；重複相同命令會從完整 checkpoint 續跑，先完成獨立 pilots，再輪流推進六組模型：

```powershell
python scripts/nchu_m4.py train --root results/m4/session-20261215-cpu-v4-m6 --budget-minutes 60
```

程式的時限檢查發生於決策回呼之間，單次 SUMO 啟動、決策或 checkpoint 寫入可能有收尾超時；不是作業系統強制終止的硬時限。本輪只 prepare／audit／status 及測試，不執行上述正式 train。
