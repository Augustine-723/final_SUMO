# M2／M3：獨立號誌回放、研究觀測與等待成本

本文件說明 M2／M3 的合成驗證入口。尚未取得現場資料，所有內建案例都是 synthetic；M2／M3 驗收時未啟動 RL 訓練。後續已開始 [M4 訓練及安全過渡修正](nchu_m4.md)，本文件末尾的基準數字保留為修正前的歷史結果，不與新版本模型直接排名。現場填寫表保持空白，不能將範本或合成案例改稱實測成果。

## 快速執行（Windows／Conda）

從專案根目錄執行，輸出路徑須為不存在或空資料夾，以免覆寫既有實驗。

```powershell
conda activate sumo_rl
Set-Location C:\master\DRL_course\final_project\final_SUMO

# 產生原始合成調查表，再經同一匯入器產生 prepared 輸入
python scripts/nchu_synthetic_research.py --out results/nchu/research-fixture

# 三種基準：獨立時序回放、假設固定時制、含 P 排隊的研究版感應控制
python scripts/nchu_research_compare.py --prepared results/nchu/research-fixture/prepared --out results/nchu/research-comparison --seeds 42

# 全部測試（不訓練）
python -m unittest discover -s tests -v
```

合成案例包含 900 秒車流注入及完整 1,800 秒號誌紀錄，每次 186 輛車（72 汽車、114 機車）、48 位雙向行人及全部 7 個停車場進出配對。行人放行與車行綠燈有獨立起迄，例如行人事件在第 3 秒發生，不會被延到第 5 秒決策點。

三個方法使用相同 route 雜湊、相同名義行人時間表、相同模擬長度與研究版安全控制層。fixed／actuated 只改變車行服務；它們不是現場車行時制。實際行人放行若因衝突被延後，會逐步記錄，不能宣稱實際燈色完全相同。這是基準流程的合成驗收，不是 DQN／PPO 優劣結論。

## 調查資料匯入

先複製 [field_templates](../data/nchu/field_templates/README.md) 至自己的日期／時段資料夾，填寫同一 session 的表格。

```powershell
# 完整車流＋雙向行人＋號誌紀錄
python scripts/nchu_field.py data/nchu/field/my-survey --session my_session --basis observed --out results/nchu/my-survey-prepared
```

若原始事件包含行人閃燈，必須另外確認並明確提供 `--flashing-policy clearance_only`；此模型將閃燈作為「不再開放新行人、已進入者繼續清空」。目前不支援把閃燈當成可持續新入場的 WALK，不自動推測現地閃燈法規或行為。

匯入檢查包含：來源、臺灣時區、初始八盞燈組狀態、0.2 秒格、事件重複／未知狀態、衝突車行軸、完整 900 秒需求區間、缺漏／重複／負數、停車場禁止方向及行人兩方向加總。與實際路網綁定時，會再拒絕車行直行與行人綠燈的直接衝突。無法判定的原始資料須先補查，不能補零或自行加入相位。

完整需求匯入要求開始時間對齊臺灣整點、15、30、45 分；號誌本身不必從新週期開始，但第一列必須記錄每個燈組於觀測起點的狀態。時序是有限的 `[0, duration_s)`，不會自動重播週期或延伸最後一個狀態。不要放入等於觀測終點的事件；最後狀態只延續到明確記錄的觀測終點，不推算下一次變燈。

輸出：

- `counts.csv`：相容原有需求格式，保持 observed／synthetic 來源標記。
- `signal_plan.json`：4 個車行與 4 個行人燈組的獨立事件、觀測長度與閃燈模型。
- `pedestrian_directions.json`：雙向數量 sidecar，與 counts 合計嚴格一致。
- `survey_manifest.json`：原始檔雜湊及資料涵蓋範圍。

若明確只調查主路、未調查 P，可加 `--exclude-parking`，但必須在 session 的 coverage_notes 說明範圍；這是排除該需求，不能聲稱停車場真實流量是 0。預設仍要求七個 P 配對完整填寫。

### 先只量號誌，搭配合成車流

只有 sessions／signal_events 已填妥時，不需要將未知車流填零：

```powershell
python scripts/nchu_field.py data/nchu/field/my-survey --session my_session --basis observed --signals-only --out results/nchu/my-signals

python scripts/nchu_research_compare.py --counts data/nchu/morning_synthetic.csv --signal-plan results/nchu/my-signals/signal_plan.json --out results/nchu/field-timing-synthetic-demand --seeds 42
```

此時應解讀為「實測時制＋合成需求」。只匯入號誌允許任意臺灣觀測開始時間，不要求整刻對齊；相對事件仍須符合 0.2 秒格。原始更細時間可保留於 source／notes，程式不靜默四捨五入。

時序必須涵蓋所有需求注入；建議另外記錄需求停止後的清空時段。若紀錄結束時仍未完成，runner 會標示驗收失敗，而不是延長／循環一段未量到的號誌。未提供方向 sidecar 的舊需求仍使用原先單向行人代理，不能宣稱已包含實測雙向行人。

## 單次執行與輸出

```powershell
python scripts/nchu_research_run.py --prepared results/nchu/research-fixture/prepared --controller replay --reward-profile balanced_wait --out results/nchu/one-replay
```

`--controller` 可選 replay／fixed／actuated；`--reward-profile` 可選 legacy_main_queue／balanced_wait。使用 `--prepared` 時三種控制器會讀取同一獨立行人計畫；手動提供檔案時，回放使用 `--signal-plan`，固定／感應使用 `--pedestrian-plan`。

| 輸出 | 用途 |
|---|---|
| comparison.csv／comparison.json | 三種基準的同車流對照，分列時制與需求來源、等待、尾端等待、P 等待、未完成及安全計數 |
| 各方法的 summary.json | 全部等待成本、各進口／車種／行穿線等待分布、排隊與安全介入 |
| signal_trace.csv | 每 0.2 秒的名義車／人燈色、requested_tls、actual_tls、held_signals |
| cost_trace.csv | 每個決策區間的各項成本、該步 reward 與累計 reward |
| run.json | 交通種子、觀測名稱、需求／時序／路徑雜湊及執行時程式雜湊 |
| gate.net.xml／gate.rou.xml／trace.xml.gz／trips.xml／stats.xml | 可查核的路網、實際行人方向、軌跡、完成車程及 SUMO 統計 |

原始時序與實際 TLS 不同時，replay_label 會標為 `timing_with_safety_adjustment`，否則為 `nominal_timing`。安全介入包括：行人尚未清空時擋住衝突的直行進口、已承諾轉向車尚未清空時延後新的 WALK、換車行軸時等候路口內車流清空。轉向仍保留 SUMO minor-link 讓行；P 另保留沒有專屬號誌的跟燈及入口車流讓行。保守互鎖可能減少名義綠燈的實際服務，不是增加了新的現場號誌規定。

`safety_intervention_s` 是至少一個 TLS 連接受保護修改的模擬時間，包含工程模型的 P 步行連接；不是把每盞燈的延遲秒數相加。逐燈差異請看 held_signals。只有同車流、同時間範圍且完成／安全合格的執行，才適合進一步比較等待。

## M3 的觀測與成本

舊版 GateEnv 預設仍是 `legacy_main_queue`＋`legacy_v1`（19 維），保留舊模型入口。選擇 balanced_wait 預設使用 `research_v1`（65 維）；完整獨立回放及共用行人計畫必須使用 research_v1。

65 維內容：

| 維度數 | 內容 |
|---:|---|
| 25 | N/E/S/W/P 各自的進口排隊、車數、累計停止時間最大值、距離上次服務時間、未進網數 |
| 12 | 4 條行穿線的路側等待人數、累計等待最大值、是否有人正在穿越 |
| 12 | 4 個車燈的 red／yellow／green one-hot |
| 12 | 4 個行人燈的 red／clearance／green one-hot |
| 4 | 距離名義時序改變時間、episode 進度、車輛及行人的獎勵權重 |

車行 service age 以實際綠燈更新；P 沒有專屬號誌，改用實際出口入場事件。儲車參考量採車道長度／7.5 m（一般車道）或／3.5 m（機車專用計算帶）；等待尺度 120 秒、行人隊列尺度 20 人。它們是固定工程正規化參考，非現場容量或等待上限；原始指標仍不截斷。

balanced_wait 的每步成本為：

`reward = -(vehicle_stopped_s + departure_delay_s + pedestrian_wait_s)`

三項權重均為 1，以 0.2 秒採樣。車輛涵蓋 P、所有主路及路口內部；尚未到預定出發時間者不算延遲，已到時間但尚未進網者才算 departure_delay。行人只計尚未完成第一次穿越前、位於路側且速度小於 0.1 m/s 的停止秒數；正在穿越或穿越後的停滯不重複計入，正常走得慢也不扣作等候。此停止定義可能含出發啟動及行人彼此阻擋，不等於人工量到的純紅燈等待。

legacy_queue_s 則仍按每秒的四主路進口停止車數核算，與上述連續 0.2 秒成本定義不同。comparison 同時列出同一軌跡的兩種 return，供核算成本；不能將不同定義的 reward 數字當成誰比較好的排名。

有效車輛等待的平均／P95／最大值涵蓋已到預定出發時間的車輛，含未完成者已累積的等待。路側行人統計以已在模擬出現者為分母，並列 scheduled／seen 覆蓋數；未完成數另列，不能只看已完成車程的 SUMO 平均值。仍保留舊版 completed-trip waitingTime 與全部行人停止統計，名稱與新版指標分開。

公平性 fair_wait、動態權重 adaptive_load 仍是提案，runtime 會拒絕選用。A2C 也尚未加入；下一階段先完成 DQN／PPO 多種子協定。

## 訓練入口的相容性範圍

訓練腳本已可傳遞 reward／observation 選項，並保存 env_options；重播與 Phase 7 載入該 metadata，舊 checkpoint 沒有此欄位時仍回到 legacy。禁止把 balanced_wait 再疊上舊 PPO pedestrian wrapper，以免重複扣行人成本。這次只檢查程式及模擬，沒有訓練、載入驗證新模型或實作 A2C。

M2／M3 驗收時 `sumo_rl` 尚缺 stable_baselines3，當時訓練模組僅做語法檢查。後續 M4 已安裝 CPU 訓練依賴、測試 checkpoint 續跑，並以新入口接入／保存各情境的共同行人計畫，見 [M4 執行說明](nchu_m4.md)。舊 CLI 不代表已對齊的新協定，M2／M3 合成基準也不能當成 RL 成果。

## 本次合成驗證結果

Windows、SUMO 1.29.0、seed 42，同一份雙向行人與停車場需求，各跑 1,800 秒。16 項測試通過，另將強化後的車行軸衝突案例獨立重跑通過。

| 方法 | 有效車輛平均等待（秒） | 行人路側平均等待（秒） | P 來源平均等待（秒） | 安全介入時間（秒） |
|---|---:|---:|---:|---:|
| 合成獨立時序回放 | 12.24 | 21.83 | 17.18 | 172.4 |
| 假設固定車行時制＋共同行人表 | 11.12 | 20.33 | 15.40 | 156.8 |
| 研究版排隊感應＋共同行人表 | 17.40 | 18.38 | 46.94 | 354.6 |

每個方法均 186 輛車與 48 位行人全數完成、48 位實際經過指定行穿線，零碰撞、零車輛及行人 teleport、零急煞；三者 route 雜湊與名義行人計畫雜湊相同。這是一個合成種子的工程結果，不能用來宣稱 RL 改善或哪個控制方法普遍最佳。

可攜驗證資料：[比較 CSV](../experiments/m2_m3/sumo_1.29_seed42_comparison.csv)、[完整摘要及來源雜湊](../experiments/m2_m3/validation.json)。逐步燈色／成本／FCD 原始檔保留於本機 `results/nchu/m2-m3-acceptance/`。
