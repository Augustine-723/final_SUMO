# M4：DQN／PPO 可續跑多種子實驗

2026-12-15：目前開訓入口以 [M6 凍結協定與指令](nchu_m6.md) 為準；舊 v3 及 M6 前的 bundle 保留作歷史。M6 新增 `audit`、完整 protocol／runtime 檢查及每批最多 60 分鐘，不啟動正式訓練。以下為既有框架與歷史操作說明。

本階段比較 DQN、PPO；A2C 等兩者完成多種子實驗後才加入。所有 M4 需求與號誌均為**合成資料／工程假設**，不是現場調查成果。現場資料填寫入口仍在 `data/nchu/field_templates/`。

2026-12-15 更新：CI／本機對齊 SUMO 與 Python 介面 1.29.0；共用環境已修正路口內等待與停車場速度覆寫，見 [安全回歸紀錄](progress/2026-12-15-safety-fixes.md)。設定已進入 v4，但尚未啟動新的正式訓練。下文 v3 失敗及封鎖狀態保留作歷史，不可直接續跑舊研究。

## 實驗規格與節點

設定來源：[configs/m4.json](../configs/m4.json)。`prepare` 將設定、來源程式與路網雜湊、六種情境輸入凍結到實驗資料夾，之後修改來源或輸入會拒絕續跑，必須建立新實驗。

| 節點 | 內容 | 完成判定 |
|---|---|---|
| M4a | 套件、短程訓練、存檔／重載、推論及基準流程 | DQN／PPO 各 2 回合，重載推論及基準配對檢查；不能據此排名 |
| M4b | 正式多種子訓練 | DQN／PPO 各 11、22、33 三個種子，各 30 回合 |
| M4c | 獨立驗證及模型選擇 | 各模型第 15／30 回合，在三種情境 × 101／102 交通種子評估，選擇完整且無碰撞／teleport的平均 return 較高者 |
| M4d | 最終測試與統計 | 六種情境 × 2001–2020 共 20 個共同交通種子；六個 RL 模型及三個基準共 1,080 個案例 |

- 相同 65 維 `research_v1` 觀測、2 個車行服務請求、`balanced_wait` 獎勵、[64,64] MLP 及共用車／人安全互鎖。
- 每回合 2,700 秒：1,800 秒注入需求，再保留 900 秒清空；SUMO 步長 0.2 秒、每 5 秒決策，共 540 次互動。每個正式模型 16,200 次互動；六個共 97,200 次。短程 pilot 不計入正式預算。
- 訓練：離峰、早峰、晚峰按模型種子決定順序，相同種子的 DQN／PPO 接收相同情境順序及交通種子。三個訓練種子獨立初始化。
- 最終測試另加入單向偏流、流向反轉、行人／停車場高需求。不得從這些測試結果調參。
- 此輪超參數固定，沒有額外搜尋；pilot 只檢查工程流程，兩者搜尋預算皆為零。第 15／30 回合的模型選擇只用驗證集。
- 時間比例包含在觀測中；M4 訓練 wrapper 將固定回合終點視為 terminal，避免 bootstrap 到另一個獨立交通回合。核心 `GateEnv` 的既有語義保留。
- 目前仍有最短／最長綠燈等工程假設；RL 提出請求後由共用控制層執行，不直接寫任意燈色。

## Windows 啟動與續跑

在專案根目錄使用 PowerShell：

```powershell
conda activate sumo_rl
python -m pip install -r requirements-m4-cpu.txt
python -m pip check

# 新實驗只執行一次；不可指向已有資料的目錄。
python scripts/nchu_m4.py prepare --root results/m4/my-cpu-study --device cpu
python scripts/nchu_m4.py train --root results/m4/my-cpu-study --budget-minutes 45
python scripts/nchu_m4.py status --root results/m4/my-cpu-study

# 再次執行相同指令即可續跑，依自己的時間預算調整。
python scripts/nchu_m4.py train --root results/m4/my-cpu-study --budget-minutes 45
```

2026-12-14 的 v3 研究位於 `results/m4/session-20261214-cpu-v3`，但 PPO／22 第 2 回合出現車人碰撞與 17 次 teleport，已封鎖正式續跑。先讀 [目前阻擋與診斷入口](progress/2026-12-14-m4.md)，不要直接 train 或再次 prepare 此目錄。以下指令只讀取狀態與整理報表：

```powershell
python scripts/nchu_m4.py status --root results/m4/session-20261214-cpu-v3
python scripts/nchu_m4_results.py report --root results/m4/session-20261214-cpu-v3
```

`--budget-minutes` 限制本次命令的訓練／評估時間。`train`／`validate`／`test` 另支援絕對截止時間，例如 `--deadline-utc 2026-12-14T09:40:00Z`，以兩者較早者為準。單次 SUMO 呼叫、退出與存檔仍有短暫收尾時間，不是作業系統強制殺程序。

對沒有品質失敗的新研究，正式訓練全部完成後，再依序執行；每步均可重複執行以接續未完成案例。此處沿用前面的 my-cpu-study 範例，不能用已封鎖的 v3 取代：

```powershell
python scripts/nchu_m4.py validate --root results/m4/my-cpu-study --budget-minutes 45
python scripts/nchu_m4.py test --root results/m4/my-cpu-study --budget-minutes 45
python scripts/nchu_m4_results.py baselines --root results/m4/my-cpu-study --budget-minutes 45
python scripts/nchu_m4_results.py report --root results/m4/my-cpu-study
```

驗證在六個正式模型訓練完成前會拒絕執行；最終測試／測試基準在模型選擇凍結前會拒絕執行。短程基準另使用 `baselines --stage pilot`，只跑 offpeak／101，與最終測試分開。

## 存檔內容及中斷規則

每完成一個回合且梯度更新結束後，先寫完整暫存資料夾再發布 checkpoint，最後更新 `state.json`。截止時未完成的回合會丟棄，只從前一個完整 checkpoint 續跑；因此可能重做最多一回合，不將半個 PPO rollout 當成已完成訓練。

每個 checkpoint 保存 `model.zip`（含 optimizer）、DQN 的 `replay.pkl`、Python／NumPy／Torch 隨機狀態、版本與雜湊、互動次數和完整回合指標。每個模型另帶相對路徑的輸入副本。載入檢查雜湊，DQN 探索率依**完整實驗預算**衰減，分段續跑不重新開始衰減。

Toy task 的續跑測試確認 DQN／PPO 在同一環境、CPU 與套件版本下，分段存檔重載後的參數更新與連續執行一致；不宣稱不同 GPU、驅動、SUMO 版本或作業系統間逐位元一致。只載入自己產生的 checkpoint；RNG／replay 檔案使用 pickle。

`results/` 不加入 Git。換電腦時需自行備份整個實驗資料夾，並保留相同來源版本、SUMO 及 Python 套件。若修改路網、獎勵、安全控制或凍結來源，應建立新研究，不能混用本次模型及成績。

## 基準與報表如何解讀

三種基準為：合成時制回放、原有 20 秒請求切換的假設固定控制、排隊感應。它們共用需求、行人計畫、觀測與安全控制。合成回放絕不能標成「現場時制」；未來填妥調查表後需另建 observed timing 實驗。

`report/` 輸出 `progress.csv`、`training.csv`、`training.png`、`pilot.csv`、`test.csv`、`summary.json`。曲線中的情境會變動，不能只憑訓練 return 的上下變化推斷改善。

每個測試結果保存車／人平均、P95、最大等待、各進口／P 等待、排隊、抵達、未完成、碰撞、teleport、急煞與安全介入。配對比較先核對路徑雜湊、時長與名義行人時間表。不同控制器的實際安全介入可以不同，需一起呈現。

有案例時才建立對應 CSV；只有全部 1,080 個預定案例存在且通過品質檢查時，才輸出正式 `comparisons.csv`／`comparisons.json`：以共同交通種子配對，模型種子分層重抽樣，計算 2,000 次 bootstrap 的差值與 95% 區間。DQN 與 PPO 的模型種子各自重抽，交通種子共同重抽；不將個別車輛當成獨立實驗。僅三個模型種子的區間精度有限，且這些是未校正多重比較的探索性區間。

品質通過代表完整通行、零碰撞與零 teleport，**不代表零急煞或安全已在現地驗證**。急煞、緊急停止及安全互鎖介入仍須檢視；修正前 v1 訓練／pilot 曾出現急煞及一次碰撞。v3 加入實際綠燈的至少 3 秒黃燈與 2 秒全紅過渡，保留較長的名義黃燈；有衝突的新 WALK 及另一軸車行請求延後，避免獨立行人時表把綠燈瞬間改成紅燈。這些秒數是共用工程假設，回放偏差仍記錄。失敗種子的回歸結果見下方驗證證據，不代表其他情境已全部驗收。無效案例會保留，報表不偷偷刪除；正式訓練遇碰撞、teleport 或未完成會停止並保存 `failed_episode_*.json` 及失敗狀態；再次 train 會拒絕盲目重試。v1 的 checkpoint 與證據仍保留在原目錄，但其協定已停用，不能混入 v3；中間的 v2 僅供過渡檢查，也不納入正式比較。

## GPU 選配

本機偵測到 NVIDIA GeForce GTX 1650（4 GB）。本次使用 PyTorch 2.5.1+cpu、SB3 2.4.1，沒有安裝 CUDA wheel，也沒有測得 GPU 加速比。

GPU 需求在 [requirements-m4-gpu.txt](../requirements-m4-gpu.txt)，指定 PyTorch 2.5.1+cu121。建議另建 Conda 環境，保留本次 CPU 研究的套件版本：

```powershell
conda create -n sumo_rl_gpu --clone sumo_rl
conda activate sumo_rl_gpu
python -m pip install -r requirements-m4-gpu.txt
python -m pip check
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"

python scripts/nchu_m4.py prepare --root results/m4/my-gpu-study --device cuda
python scripts/nchu_m4.py train --root results/m4/my-gpu-study --budget-minutes 10
```

CUDA 不可用時會明確拒絕訓練，不悄悄換回 CPU。裝置在 prepare 時凍結，不把已跑一半的 CPU 主實驗直接切成 GPU。PyTorch wheel 含所需 CUDA runtime；仍需要相容的 NVIDIA 驅動，不必為此先裝完整 CUDA Toolkit。

SUMO／TraCI 主要在 CPU 上執行，這個 [64,64] MLP 很小，GPU 的傳輸與呼叫成本可能抵銷更新加速。SB3 也建議非 CNN 的 PPO 優先使用 CPU。要比較速度，另建相同設定的 CPU／GPU 短程研究，以相同回合、種子、硬體負載與是否含啟動時間量測；比較 `last_episode_wall_s` 及完整耗時，不能以顯卡存在或 GPU 使用率當作加速證據。

參考：[SB3 PPO 2.4.1](https://stable-baselines3.readthedocs.io/en/v2.4.1/modules/ppo.html)、[PyTorch 版本與 CUDA 安裝](https://pytorch.org/get-started/previous-versions/)。

## 驗證

```powershell
python -m unittest discover -s tests -v
```

M4 新增測試覆蓋：兩種演算法的 optimizer／RNG／DQN replay 續跑、完整預算探索率、可攜輸入與竄改拒絕、配對 bootstrap 消除共同交通噪音及保留模型種子變異。SUMO 的真實短程驗證、正式模型進度及耗時以進度紀錄和實驗報表為準。

2026-12-14 最終 v3 完整測試：25 項通過（119.032 秒），含黃燈／全紅逐步時長、較長名義黃燈、衝突軸及已入路口車輛的阻擋檢查。PPO／33、morning／1330000 回歸：336 車、120 人全數完成，碰撞、teleport、急煞、緊急停止皆為零；216 個黃燈區間最短 3 秒，沒有綠燈直接轉紅或紅燈重轉黃。這是單一回歸案例，其他訓練案例仍可能有急煞。證據見 [regression.json](../experiments/m4/safety-regression-PPO33/regression.json)。

報表另有 5 項單元測試通過（包含完整案例網格的已知差值驗算；其中 4 項已包含在上述完整測試）。
