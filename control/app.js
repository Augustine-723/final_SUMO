"use strict";
const $ = (id) => document.getElementById(id);
const get = async (url) => (await fetch(url)).json();
const num = (n) => (n == null ? "—" : Number(n).toFixed(2));
const sum = (q) => q.reduce((a, b) => a + b, 0);
const names = [
  "Queue",
  "Fixed",
  "MaxPressure",
  "DQN",
  "PPO",
  "DoubleDQN",
  "MaskablePPO",
];
const clearanceMethods = [
  "Queue",
  "Trend",
  "TieSwitch",
  "Arrival",
  "TieDQN",
  "Residual300",
];
const extra = ["Trend", "ResidualQ", "ResidualPed"];
const selected = () =>
  [...document.querySelectorAll("#methods input:checked")].map((i) => i.value);
const train = () => $("mode").value === "train";
const table = (head, rows) =>
  "<table><thead><tr>" +
  head.map((x) => "<th>" + x + "</th>").join("") +
  "</tr></thead><tbody>" +
  rows
    .map(
      (row) => "<tr>" + row.map((x) => "<td>" + x + "</td>").join("") + "</tr>",
    )
    .join("") +
  "</tbody></table>";
const bar = (value, max) =>
  '<div class="bar"><div style="width:' +
  (100 * value) / Math.max(1, max) +
  '%"></div></div>';
const option = (v, t) => new Option(t || v, v);
let historyRows = [],
  archive = [],
  current = "",
  series = {},
  results = [],
  cursor = 0,
  playing = true,
  last = 0;

function page(id) {
  for (const b of document.querySelectorAll("nav button")) {
    $(b.dataset.page).hidden = b.dataset.page !== id;
    b.classList.toggle("on", b.dataset.page === id);
  }
  if (id === "history") refresh();
}
document
  .querySelectorAll("nav button")
  .forEach((b) => (b.onclick = () => page(b.dataset.page)));
function references() {
  const data = archive.filter((r) => r.profile === $("profile").value);
  if (!data.length) return;
  const key = $("sort").value;
  data.sort((a, b) => Number(a[key]) - Number(b[key]));
  const max = Math.max(...data.map((r) => Number(r[key])));
  $("context").textContent =
    $("profile").selectedOptions[0].text +
    "　／　按" +
    $("sort").selectedOptions[0].text +
    "排序";
  $("archive").innerHTML = table(
    [
      "控制器",
      "相對長度",
      "車輛 s",
      "行人 s",
      "排隊",
      "未完成／回合",
      "傳送／回合",
      "對 Queue 差值 s（95% CI）",
    ],
    data.map((r) => [
      r.method,
      bar(+r[key], max),
      num(r.wait_s),
      num(r.ped_s),
      num(r.queue),
      num(r.unfinished_per_run),
      num(r.teleports_per_run),
      r.method === "Queue"
        ? "基準"
        : num(r.delta_s) + " [" + num(r.ci_low) + ", " + num(r.ci_high) + "]",
    ]),
  );
}
$("sort").onchange = references;
function featuresLabel(cfg) {
  const o = cfg.features || {};
  return [
    o.extended ? "28D" : "",
    o.balanced ? "多目標" : "",
    o.exclusive ? "行人專用" : "",
  ]
    .filter(Boolean)
    .map((x) => " · " + x)
    .join("");
}
function controls() {
  $("evaluation").hidden = train();
  $("training").hidden = !train();
  $("runs").dataset.active = "";
  $("methods").innerHTML = (
    train() ? names.slice(3) : names.concat(extra, clearanceMethods.slice(2))
  )
    .map(
      (m) =>
        '<label><input type="' +
        (train() ? "radio" : "checkbox") +
        '" name="policies" value="' +
        m +
        '" ' +
        ((train() ? m === "MaskablePPO" : ["Queue", "PPO"].includes(m))
          ? "checked"
          : "") +
        "> " +
        m +
        "</label>",
    )
    .join("");
  models();
}
function models() {
  const saved = Object.fromEntries(
    [...$("runs").querySelectorAll("select")].map((s) => [s.id, s.value]),
  );
  $("runs").replaceChildren();
  const clearance = !train() && $("point").value === "clearance";
  $("exclusive").disabled = clearance;
  $("geometry").disabled = clearance;
  if (clearance) {
    $("exclusive").checked = $("sample").checked = false;
    $("geometry").value = "";
    $("sample").disabled = $("random").hidden = true;
    const inputs = [...$("methods").querySelectorAll("input")];
    for (const item of inputs) {
      item.disabled =
        !clearanceMethods.includes(item.value) ||
        (item.value === "TieDQN" && $("seed").value === "33");
      item.parentElement.hidden = !clearanceMethods.includes(item.value);
      if (item.disabled) item.checked = false;
    }
    if ($("runs").dataset.active !== "clearance") {
      for (const item of inputs)
        item.checked = ["Queue", "Trend", "Residual300"].includes(item.value);
    }
    $("runs").dataset.active = "clearance";
    $("runs").textContent =
      "Residual300 由五個模型投票修正 Trend。TieDQN 只在平手時介入，支援種子 11、22。Arrival 估計 5 秒內抵達的綠燈車流。";
    return;
  }
  $("runs").dataset.active = "";
  for (const item of $("methods").querySelectorAll("input")) {
    const hidden = clearanceMethods.slice(2).includes(item.value);
    item.parentElement.hidden = hidden;
    if (hidden) item.checked = false;
  }
  const study = !train() && $("point").value === "study";
  $("sample").disabled = study;
  if (study) {
    $("sample").checked = false;
    $("random").hidden = true;
    for (const item of $("methods").querySelectorAll("input")) {
      item.disabled = !["Queue", "DoubleDQN", "MaskablePPO"].includes(
        item.value,
      );
      if (item.disabled) item.checked = false;
    }
    if (!selected().some((m) => m !== "Queue"))
      document.querySelector('#methods input[value="MaskablePPO"]').checked =
        true;
    $("runs").textContent =
      "依序評估內建最終模型、驗證最佳模型及最佳模型＋排隊修正。";
    return;
  }
  for (const item of $("methods").querySelectorAll("input")) {
    item.disabled =
      clearanceMethods.slice(2).includes(item.value) ||
      (extra.includes(item.value) && $("point").value !== "final");
    if (item.disabled) item.checked = false;
  }
  if (train()) return;
  for (const m of selected().filter((m) => names.indexOf(m) >= 3)) {
    const label = document.createElement("label"),
      s = document.createElement("select");
    label.textContent = m + " 來源";
    s.id = "run" + m;
    if (["DQN", "PPO"].includes(m) && $("point").value !== "best")
      s.add(option("", "Phase 6 封存"));
    if (
      ["DoubleDQN", "MaskablePPO"].includes(m) &&
      $("point").value !== "midpoint"
    )
      s.add(
        option(
          "",
          "內建 · " + ($("point").value === "best" ? "驗證最佳" : "30 回合"),
        ),
      );
    if ($("point").value !== "midpoint") {
      for (const r of historyRows.filter(
        (r) =>
          r.mode === "train" &&
          r.methods[0] === m &&
          r.seed === +$("seed").value &&
          r.state === "完成",
      ))
        s.add(
          option(
            r.id,
            r.id.slice(0, 14) + " · " + r.episodes + " 回合" + featuresLabel(r),
          ),
        );
    }
    if (!s.length) s.add(option("", "尚無模型，請先訓練"));
    if (saved[s.id] && [...s.options].some((o) => o.value === saved[s.id]))
      s.value = saved[s.id];
    label.append(s);
    $("runs").append(label);
  }
}
async function refresh() {
  historyRows = await get("/history");
  models();
  $("records").innerHTML = table(
    ["時間", "工作", "控制器", "情境", "交通 / 模型種子", "版本", "狀態", ""],
    historyRows.map((r) => [
      r.id.slice(0, 14),
      r.mode,
      r.methods.join(" · "),
      r.profile,
      r.mode === "train" ? r.seed : r.traffic + " / " + r.seed,
      r.mode === "train"
        ? r.episodes + " 回合" + featuresLabel(r)
        : r.point + featuresLabel(r) + (r.sample ? " · RNG " + r.rng : ""),
      r.state,
      '<button data-id="' + r.id + '">開啟</button>',
    ]),
  );
  $("records")
    .querySelectorAll("button")
    .forEach(
      (b) =>
        (b.onclick = () => {
          page("lab");
          watch(b.dataset.id);
        }),
    );
}
$("mode").onchange = controls;
for (const id of ["seed", "point", "methods"]) $(id).onchange = models;
$("sample").onchange = () => ($("random").hidden = !$("sample").checked);
$("profile").onchange = references;
$("clear").onclick = () => {
  $("geometry").value = $("demand").value = "";
};
$("go").onclick = async () => {
  $("message").textContent = "";
  $("go").disabled = true;
  try {
    const features = { exclusive: $("exclusive").checked };
    if (train())
      Object.assign(features, {
        extended: $("extended").checked,
        balanced: $("balanced").checked,
      });
    const cfg = {
      features,
      methods: selected(),
      runs: {},
      sample: $("sample").checked,
    };
    for (const id of ["mode", "profile", "point"]) cfg[id] = $(id).value;
    for (const id of ["traffic", "rng", "episodes", "seed"])
      cfg[id] = +$(id).value;
    for (const s of $("runs").querySelectorAll("select"))
      if (s.value) cfg.runs[s.id.slice(3)] = s.value;
    if (!train())
      for (const id of ["geometry", "demand"])
        if ($(id).files.length) cfg[id] = await $(id).files[0].text();
    const response = await fetch("/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(cfg),
    });
    const value = await response.json();
    if (!response.ok) throw Error(value);
    await watch(value);
  } catch (e) {
    $("message").textContent = e.message;
    $("go").disabled = false;
  }
};
function plot(values) {
  const c = $("plot").getContext("2d");
  c.clearRect(0, 0, 950, 110);
  const lo = Math.min(...values),
    hi = Math.max(...values);
  c.strokeStyle = "#56e5c2";
  c.lineWidth = 2;
  c.beginPath();
  values.forEach((v, i) =>
    c.lineTo(
      5 + (940 * i) / Math.max(1, values.length - 1),
      102 - (94 * (v - lo)) / Math.max(1, hi - lo),
    ),
  );
  c.stroke();
}
function paint(canvas, s, f) {
  const ctx = $(canvas).getContext("2d");
  ctx.clearRect(0, 0, 1000, 500);
  const xy = ([x, y]) => [
    500 + (x - s.center[0]) * 6.25,
    250 - (y - s.center[1]) * 6.25,
  ];
  ctx.strokeStyle = "#102331";
  ctx.lineWidth = 1;
  for (let x = 0; x <= 1000; x += 50) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, 500);
    ctx.moveTo(0, x);
    ctx.lineTo(1000, x);
    ctx.stroke();
  }
  ctx.strokeStyle = "#2c4354";
  ctx.lineWidth = 17;
  for (const road of s.roads) {
    ctx.beginPath();
    for (const p of road) ctx.lineTo(...xy(p));
    ctx.stroke();
  }
  ctx.fillStyle = "#263c4c";
  ctx.fillRect(454, 204, 92, 92);
  for (const [x, y, k] of f.points) {
    ctx.fillStyle = {
      car: "#67bfff",
      motorcycle: "#ffb257",
      pedestrian: "#fff",
    }[k];
    ctx.beginPath();
    ctx.arc(...xy([x, y]), k === "car" ? 7 : 4, 0, 7);
    ctx.fill();
  }
  [
    [583, 268],
    [418, 232],
    [482, 333],
    [518, 167],
  ].forEach(([x, y], i) => {
    ctx.fillStyle =
      Math.floor(i / 2) !== Math.floor(f.phase / 4) || f.phase % 4 === 3
        ? "#ff6868"
        : f.phase % 4 === 2
          ? "#ffc55c"
          : "#54e9ae";
    ctx.beginPath();
    ctx.arc(x, y, 8, 0, 7);
    ctx.fill();
  });

  ctx.fillStyle = "#aac8d9";
  ctx.font = "bold 22px sans-serif";
  for (const [a, x, y] of [
    ["N", 440, 34],
    ["E", 965, 193],
    ["S", 485, 477],
    ["W", 15, 320],
  ])
    ctx.fillText(a, x, y);
  if (f.walk) {
    ctx.fillStyle = f.walk <= 10 ? "#56e5c2" : "#ffc57f";
    ctx.fillText("WALK", 468, 257);
  }
}
function draw() {
  const s = series[$("view").value];
  if (!s || !s.frames.length) return;
  cursor = Math.min(cursor, s.frames.length - 1);
  const f = s.frames[cursor];
  $("seek").max = s.frames.length - 1;
  $("seek").value = cursor;
  paint("map", s, f);
  const alt = series[$("compare").value],
    dual = $("split").checked && Boolean(alt) && alt !== s;
  $("screens").classList.toggle("dual", dual);
  $("second").hidden = !dual;
  const label = (f) =>
    f.time +
    " s　排隊 " +
    sum(f.after) +
    (f.walk ? "　" + (f.walk <= 10 ? "行人通行" : "行人清空") : "");
  $("caption").textContent = label(f);
  $("delta").textContent = "";
  if (dual) {
    const g = alt.frames[cursor];
    if (g && g.time === f.time && s.route_sha256 === alt.route_sha256) {
      paint("map2", alt, g);
      $("caption2").textContent = label(g);
      const diff = sum(f.after) - sum(g.after);
      $("delta").textContent =
        "同一路線 · " +
        f.time +
        " s　左側比右側" +
        (diff === 0
          ? "排隊數相同"
          : (diff > 0 ? "多 " : "少 ") + Math.abs(diff) + " 輛排隊");
    } else {
      $("map2").getContext("2d").clearRect(0, 0, 1000, 500);
      $("caption2").textContent = "等待同秒資料";
    }
  }
  const direction = ["東西", "南北"];
  $("metrics").innerHTML = ["模擬秒數", "當前排隊", "本步獎勵"]
    .map(
      (k, i) =>
        "<div>" +
        k +
        "<strong>" +
        [f.time, sum(f.after), f.reward][i] +
        "</strong></div>",
    )
    .join("");
  $("action").textContent =
    (f.requested != null && f.requested !== f.action
      ? "排隊修正 · 原始請求 " + direction[f.requested] + "　"
      : "") +
    "決策前時相 " +
    f.before +
    "　請求 " +
    direction[f.action] +
    "　→　" +
    direction[Math.floor(f.phase / 4)] +
    ["綠燈", "行人清空", "黃燈", "全紅"][f.phase % 4] +
    " " +
    f.elapsed +
    " s　可選 " +
    direction.filter((d, i) => f.mask[i]).join(" / ") +
    (f.probability
      ? "　P(東西) " + (f.probability[0] * 100).toFixed(1) + "%"
      : "");
  const changes = s.frames.filter(
    (x) => x.requested != null && x.action !== x.requested,
  );
  $("nextChange").hidden = !changes.length;
  $("nextChange").textContent = "下一次修正 →　共 " + changes.length + " 次";
  if (f.residual_state) $("action").textContent += "　狀態 " + f.residual_state;
  $("queues").innerHTML = f.queues
    .map(
      (n, i) =>
        "<div>" +
        "北東南西"[i] +
        "　" +
        n +
        bar(n, Math.max(10, ...f.queues)) +
        "</div>",
    )
    .join("");
  $("lineTitle").textContent = "排隊車輛總數　·　每 5 秒取樣";
  plot(s.frames.slice(0, cursor + 1).map((v) => sum(v.after)));
}
function play(on) {
  playing = on;
  $("pause").textContent = on ? "暫停" : "播放";
}
$("pause").onclick = () => {
  if (!playing && cursor === +$("seek").max) cursor = 0;
  play(!playing);
};
$("seek").oninput = () => {
  play(false);
  cursor = +$("seek").value;
  draw();
};
function syncChoice() {
  if ($("view").value === $("compare").value) {
    const other = Object.keys(series).find((k) => k !== $("view").value);
    if (other) $("compare").value = other;
  }
  draw();
}
$("view").onchange = syncChoice;
$("compare").onchange = syncChoice;
$("split").onchange = syncChoice;
setInterval(() => {
  const s = series[$("view").value];
  if (!s || !playing || cursor >= s.frames.length - 1) return;
  if (Date.now() - last >= 5000 / parseInt($("speed").value)) {
    cursor++;
    last = Date.now();
    draw();
  }
}, 50);
async function watch(id) {
  current = id;
  series = {};
  results = [];
  cursor = 0;
  play(true);
  $("live").hidden = false;
  $("playback").hidden = true;
  $("view").replaceChildren();
  $("compare").replaceChildren();
  $("summary").innerHTML =
    $("links").innerHTML =
    $("lineTitle").textContent =
      "";
  plot([]);
  const cfg = await get("/" + id + "/config.json");
  if (id !== current) return;
  $("title").textContent = cfg.custom ? "自訂四岔路" : "興大路 × 學府路";
  $("job").textContent =
    cfg.profile +
    " · " +
    cfg.methods.join(" / ") +
    " · Seed " +
    cfg.seed +
    (cfg.mode === "eval"
      ? " · " +
        cfg.traffic +
        " · " +
        cfg.point +
        (cfg.sample ? " · RNG " + cfg.rng : "")
      : "");
  $("job").textContent += featuresLabel(cfg);
  $("go").disabled = true;
  let offset = 0;
  const rewards = [];
  async function poll() {
    const r = await get("/" + id + "/" + offset);
    if (id !== current) return;
    offset = r.offset;
    $("state").textContent = r.state;
    for (const e of r.events) {
      if (e.roads) {
        series[e.method] = { ...e, frames: [] };
        $("view").add(option(e.method));
        $("compare").add(option(e.method));
        syncChoice();
      }
      if (e.time) series[e.method].frames.push(e);
      if (e.result) results.push(e);
      if (e.episode) {
        rewards.push(e.reward);
        $("lineTitle").textContent =
          "訓練回報 · 回合 " +
          e.episode +
          " / " +
          cfg.episodes +
          "　" +
          e.reward;
        plot(rewards);
      }
      if (e.validation)
        $("summary").textContent =
          "第 " +
          e.validation +
          " 回合驗證　未完成 / 異常 / 平均排隊　" +
          e.score.map(num).join(" / ");
    }
    if (Object.keys(series).length) {
      $("playback").hidden = false;
      draw();
    }
    if (results.length)
      $("summary").innerHTML = table(
        [
          "控制器",
          "車輛等待 s",
          "行人等待 s",
          "平均排隊",
          "到達",
          "未完成車輛",
          "傳送",
          "碰撞",
          "修正次數",
        ],
        results.map(({ method, result: v, interventions }) => [
          method,
          num(v.mean_vehicle_wait_s),
          num(v.mean_pedestrian_wait_s),
          num(v.mean_total_queue),
          v.vehicle_arrivals,
          v.unfinished_vehicles,
          v.vehicle_teleports,
          v.collisions,
          interventions ?? "—",
        ]),
      );
    if (r.events.length === 100 || r.state === "執行中") {
      setTimeout(poll, r.events.length === 100 ? 0 : 650);
      return;
    }
    $("go").disabled = false;
    const files = ["config.json", "log.txt", "events.jsonl"];
    if (cfg.mode === "train" && r.state === "完成")
      files.push("training.csv", "validation.csv", "selection.json");
    $("links").innerHTML = files
      .map((f) => '<a download href="/' + id + "/" + f + '">' + f + "</a>")
      .join("");
    if (r.state !== "完成")
      $("message").textContent = "執行中斷，請查看 log.txt";
    await refresh();
  }
  await poll();
}
for (const id of ["arm", "exit"]) for (const a of "NESW") $(id).add(option(a));
$("exit").value = "E";
let entries = [],
  source;
function tally() {
  $("count").textContent = "已記錄 " + entries.length + " 筆";
  $("entries").textContent = entries
    .slice(-10)
    .map((e) => e.join(" / "))
    .join("　｜　");
  $("confirm").checked = false;
}
$("mp4").onchange = () => {
  $("tracks").value = "";
  if (!$("mp4").files.length) return;
  stopScan();
  candidates = [];
  renderCandidates();
  if (source) URL.revokeObjectURL(source);
  source = URL.createObjectURL($("mp4").files[0]);
  $("video").src = source;
  entries = [];
  tally();
};
$("record").onclick = () => {
  const v = $("video"),
    a = $("arm").value,
    k = $("kind").value,
    b = k === "pedestrian" ? a : $("exit").value;
  if (
    !v.duration ||
    v.duration > 7200 ||
    v.currentTime >= v.duration ||
    (a === b && k !== "pedestrian")
  )
    return alert("請確認影片、時間與方向，車輛不可迴轉");
  entries.push([Math.floor(v.currentTime), a, b, k]);
  tally();
};
$("undo").onclick = () => {
  entries.pop();
  tally();
};
$("export").onclick = async () => {
  if (!$("confirm").checked || !entries.length)
    return alert("請先完成記錄與確認");
  const template = (await (await fetch("/demand.csv")).text())
    .trim()
    .split(/\r?\n/);
  const lines = [template[0]];
  for (let t = 0; t < $("video").duration; t += 900) {
    for (const line of template.slice(1, 29)) {
      const [a, b, k] = line.split(",").slice(5, 8);
      const n = entries.filter(
        ([s, x, y, z]) =>
          s >= t && s < t + 900 && x === a && y === b && z === k,
      ).length;
      lines.push(
        ["nchu_gate", "synthetic", "manual_video", "", t, a, b, k, n].join(","),
      );
    }
  }
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([lines.join("\n")], { type: "text/csv" }),
  );
  link.download = "video-demand.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
controls();
refresh();
get("/archive").then((data) => {
  archive = data;
  references();
});

let candidates = [],
  scanner;
function stopScan() {
  clearInterval(scanner);
  scanner = null;
  $("scan").disabled = false;
  $("video").pause();
}
function renderCandidates() {
  const box = $("suggestions");
  box.replaceChildren();
  box.append("待確認 " + candidates.length + " 筆");
  for (const entry of candidates.slice(0, 10)) {
    const [time, a, b] = entry,
      row = document.createElement("div");
    row.className = "row";
    row.textContent =
      time +
      " s　" +
      a +
      " → " +
      b +
      (entry[3] ? (entry[3] === "car" ? " · YOLO 汽車" : " · YOLO 機車") : "");
    for (const [text, kind] of [
      ["重看", "play"],
      ["汽車", "car"],
      ["機車", "motorcycle"],
      ["略過", "skip"],
    ]) {
      const btn = document.createElement("button");
      btn.textContent = text;
      btn.onclick = () => {
        if (kind === "play") {
          stopScan();
          $("video").currentTime = time;
          return;
        }
        if (kind !== "skip") {
          entries.push([time, a, b, kind]);
          tally();
        }
        candidates.splice(candidates.indexOf(entry), 1);
        renderCandidates();
      };
      row.append(btn);
    }
    box.append(row);
  }
}
$("stop").onclick = stopScan;
$("video").onended = stopScan;
$("scan").onclick = async () => {
  const v = $("video");
  if (!v.videoWidth || !v.duration || v.duration > 7200)
    return alert("請先載入 2 小時以內的 MP4");
  const canvas = document.createElement("canvas");
  canvas.width = 200;
  canvas.height = Math.max(
    32,
    Math.min(360, Math.round((200 * v.videoHeight) / v.videoWidth)),
  );
  const ctx = canvas.getContext("2d", { willReadFrequently: true }),
    detector = new Motion(canvas.width, canvas.height);
  await v.play();
  $("scan").disabled = true;
  let previous = -1;
  scanner = setInterval(() => {
    if (v.paused) {
      stopScan();
      return;
    }
    if (v.seeking || previous === v.currentTime) return;
    previous = v.currentTime;
    ctx.drawImage(v, 0, 0, canvas.width, canvas.height);
    const rows = detector.step(
      ctx.getImageData(0, 0, canvas.width, canvas.height).data,
      previous,
    );
    if (rows.length) {
      candidates.push(...rows);
      renderCandidates();
    }
  }, 100);
};

get("/audit").then((rows) => {
  const variants = [
    "Queue",
    "最終 · 確定",
    "中途 · 確定",
    "最終 · 隨機 42",
    "最終 · 隨機 43",
  ];
  const groups = variants.map((_, i) => rows.filter((r, j) => j % 5 === i));
  $("audit").innerHTML = table(
    ["設定", "車輛等待 s", "未完成合計", "東西向請求", ""],
    groups.map((g, i) => [
      variants[i],
      num(sum(g.map((r) => +r.mean_vehicle_wait_s)) / g.length),
      sum(g.map((r) => +r.unfinished_vehicles)),
      num((sum(g.map((r) => +r.ew_requests)) / (540 * g.length)) * 100) + "%",
      '<button data-variant="' + i + '">套用</button>',
    ]),
  );
  $("audit")
    .querySelectorAll("button")
    .forEach(
      (b) =>
        (b.onclick = () => {
          const v = groups[+b.dataset.variant][0];
          $("exclusive").checked = false;
          $("mode").value = "eval";
          $("seed").value = "22";
          $("profile").value = "directional";
          $("traffic").value = "701";
          $("point").value = v.point || "final";
          $("sample").checked = v.sample === "True";
          $("rng").value = v.rng || 42;
          $("sample").onchange();
          $("clear").click();
          $("runs").replaceChildren();
          controls();
          references();
          if (v.method === "Queue") {
            document.querySelector('#methods input[value="PPO"]').checked =
              false;
            models();
          }
          $("go").scrollIntoView({ block: "center" });
          $("go").focus();
        }),
    );
});
$("tracks").onchange = async () => {
  const video = $("mp4").files[0],
    file = $("tracks").files[0];
  if (!file) return;
  try {
    if (!video || !$("video").duration) throw Error("請先載入原始影片");
    if (video.size > 512 * 1024 * 1024 || file.size > 5000000)
      throw Error("覆核上限為 512 MB 影片、5 MB JSON，請先分段");
    const data = JSON.parse(await file.text());
    const sha = Array.from(
      new Uint8Array(
        await crypto.subtle.digest("SHA-256", await video.arrayBuffer()),
      ),
      (n) => n.toString(16).padStart(2, "0"),
    ).join("");
    if (sha !== data.video_sha256 || video !== $("mp4").files[0])
      throw Error("影片與追蹤檔不符");
    if (
      !Array.isArray(data.proposals) ||
      !data.proposals.every((row) => {
        if (!Array.isArray(row) || row.length !== 4) return false;
        const [t, a, b, k] = row;
        return (
          Number.isInteger(t) &&
          t >= 0 &&
          t < $("video").duration &&
          ["N", "E", "S", "W"].includes(a) &&
          ["N", "E", "S", "W"].includes(b) &&
          a !== b &&
          ["car", "motorcycle"].includes(k)
        );
      })
    )
      throw Error("候選格式錯誤");
    if (candidates.length && !confirm("以 YOLO 候選取代尚未覆核的清單？"))
      return;
    stopScan();
    candidates = data.proposals;
    renderCandidates();
  } catch (err) {
    alert(err.message);
  } finally {
    $("tracks").value = "";
  }
};

let trialRows = [];
const labels = {
  rule: "Queue",
  final: "最終模型",
  best: "驗證最佳",
  guard: "最佳＋修正",
};
const accents = {
  rule: "#95b7cd",
  final: "#ffa960",
  best: "#72b7ff",
  guard: "#56e5c2",
};
for (const opt of $("profile").options)
  $("studyProfile").add(option(opt.value, opt.text));
function drawStudy() {
  const rows = trialRows.filter(
    (r) =>
      r.profile === $("studyProfile").value &&
      r.model === $("studyAlg").value &&
      r.seed === $("studySeed").value,
  );
  if (!rows.length) return;
  const max = Math.max(...rows.map((r) => +r.wait));
  $("race").innerHTML = rows
    .map(
      (r) =>
        '<div class="race"><span>' +
        labels[r.variant] +
        '</span><div class="bar"><div style="background:' +
        accents[r.variant] +
        ";width:" +
        (100 * r.wait) / max +
        '%"></div></div><b>' +
        num(r.wait) +
        " s</b></div>",
    )
    .join("");
  const guard = rows.find((r) => r.variant === "guard"),
    diff = +guard.vs_queue;
  $("studyHint").textContent =
    "最佳＋修正與 Queue 的車輛平均等待差為 " + num(diff) + " 秒。";
  $("effects").innerHTML = rows
    .filter((r) => ["best", "guard"].includes(r.variant))
    .map(
      (r) =>
        '<div class="dual-stat">' +
        labels[r.variant] +
        " − " +
        labels[r.reference] +
        '<strong style="color:' +
        accents[r.variant] +
        '">' +
        num(r.delta) +
        " s</strong>[" +
        num(r.low) +
        ", " +
        num(r.high) +
        "]</div>",
    )
    .join("");
  $("service").innerHTML = table(
    [
      "設定",
      "回合",
      "行人等待 s",
      "平均排隊",
      "未完成車輛",
      "傳送",
      "碰撞",
      "修正率",
    ],
    rows.map((r) => [
      labels[r.variant],
      r.runs,
      num(r.ped),
      num(r.queue),
      r.incomplete,
      r.teleports,
      r.collisions,
      r.variant === "guard" ? num(r.overrides) + "%" : "—",
    ]),
  );
}
for (const id of ["studyAlg", "studySeed", "studyProfile"])
  $(id).onchange = drawStudy;
get("/study").then((rows) => {
  trialRows = rows;
  drawStudy();
});
$("studyApply").onclick = () => {
  $("mode").value = "eval";
  $("point").value = "study";
  $("profile").value =
    $("studyProfile").value === "all" ? "directional" : $("studyProfile").value;
  $("traffic").value = $("studyTraffic").value;
  $("seed").value =
    $("studySeed").value === "all" ? "33" : $("studySeed").value;
  $("exclusive").checked = false;
  $("clear").click();
  controls();
  for (const item of $("methods").querySelectorAll("input"))
    item.checked = ["Queue", $("studyAlg").value].includes(item.value);
  models();
  references();
  page("lab");
  $("go").focus();
};

$("nextChange").onclick = () => {
  const s = series[$("view").value];
  if (!s) return;
  const differs = (f) => f.requested != null && f.action !== f.requested;
  let next = s.frames.findIndex((f, i) => i > cursor && differs(f));
  if (next < 0) next = s.frames.findIndex(differs);
  if (next >= 0) {
    play(false);
    cursor = next;
    draw();
  }
};
let residualRows = [],
  confirmRows = [],
  holdoutRows = [];
for (const opt of $("profile").options)
  $("resProfile").add(option(opt.value, opt.text));
function drawResidual() {
  const rows = (
    $("resSet").value === "confirm"
      ? confirmRows
      : $("resSet").value === "holdout"
        ? holdoutRows
        : residualRows
  ).filter(
    (r) => r.profile === $("resProfile").value && r.seed === $("resSeed").value,
  );
  if (!rows.length) return;
  const key = $("resMetric").value;
  $("resCaption").textContent =
    $("resMetric").selectedOptions[0].text + "（秒）";
  const max = Math.max(...rows.map((r) => +r[key]));
  const colors = ["#93afc4", "#efb972", "#74b9ff", "#5ce4c1"];
  $("resChart").innerHTML = rows
    .map(
      (r, i) =>
        '<div class="race"><span>' +
        r.method +
        '</span><div class="bar"><div style="background:' +
        colors[i] +
        ";width:" +
        (100 * r[key]) / max +
        '%"></div></div><b>' +
        num(r[key]) +
        " s</b></div>",
    )
    .join("");
  $("resNote").textContent =
    "相較 Queue，各模型等待較短的回合數　" +
    rows
      .slice(1)
      .map((r) => r.method + " " + r[key + "_wins"] + "/" + r.runs)
      .join("　");
  $("worstCases").replaceChildren();
  for (const r of rows.slice(1)) {
    const button = document.createElement("button");
    const profile = r[key + "_worst_profile"],
      traffic = r[key + "_worst_traffic_seed"],
      seed = r[key + "_worst_seed"];
    const label = [...$("resProfile").options].find(
      (o) => o.value === profile,
    ).text;
    button.textContent =
      r.method +
      " 最大差值 " +
      num(r[key + "_worst"]) +
      " s · " +
      label +
      " / " +
      traffic +
      " →";
    button.style.margin = "3px";
    button.onclick = () => {
      $("resProfile").value = profile;
      $("resTraffic").value = traffic;
      $("resSeed").value = seed || "all";
      drawResidual();
      $("resLoad").click();
      for (const input of $("methods").querySelectorAll("input"))
        input.checked = ["Queue", r.method].includes(input.value);
      models();
    };
    $("worstCases").append(button);
  }
  $("resTable").innerHTML = table(
    [
      "控制器",
      "車輛 s",
      "行人 s",
      "所選指標差值 s [95%]",
      "修正率",
      "未完成",
      "傳送",
      "碰撞",
    ],
    rows.map((r, i) => [
      r.method,
      num(r.wait),
      num(r.ped),
      i === 0
        ? "基準"
        : num(r[key + "_delta"]) +
          " [" +
          num(r[key + "_low"]) +
          ", " +
          num(r[key + "_high"]) +
          "]",
      num(r.change_pct) + "%",
      r.unfinished_vehicles,
      r.vehicle_teleports,
      r.collisions,
    ]),
  );
}
for (const k of ["resMetric", "resProfile", "resSeed"])
  $(k).onchange = drawResidual;
get("/residual").then((data) => {
  residualRows = data;
  drawResidual();
});
$("resLoad").onclick = () => {
  $("mode").value = "eval";
  $("point").value = "final";
  $("traffic").value = $("resTraffic").value;
  $("profile").value =
    $("resProfile").value === "all" ? "directional" : $("resProfile").value;
  $("seed").value = $("resSeed").value === "all" ? "11" : $("resSeed").value;
  $("exclusive").checked = $("sample").checked = false;
  $("sample").onchange();
  $("clear").click();
  controls();
  for (const input of $("methods").querySelectorAll("input"))
    input.checked = (
      $("resSet").value === "confirm" ? ["Queue", "Trend"] : ["Queue", ...extra]
    ).includes(input.value);
  models();
  references();
  page("lab");
  $("go").focus();
};
get("/confirm").then((data) => {
  confirmRows = data;
  drawResidual();
});
$("resSet").onchange = () => {
  const holdout = $("resSet").value === "holdout";
  const confirmMode = $("resSet").value === "confirm";
  $("resSeed").disabled = confirmMode;
  $("resSeed").value = "all";
  $("resInfo").textContent = holdout
    ? "固定六份 Q 表，以 1201–1220 二十個交通種子配對重抽。"
    : confirmMode
      ? "獨立驗證以 1101–1120 二十個交通種子配對重抽。"
      : "探索以 1001–1005 五個交通種子配對重抽。";
  $("resTraffic").replaceChildren();
  for (let i = 0; i < (confirmMode || holdout ? 20 : 5); i++)
    $("resTraffic").add(
      option((holdout ? 1201 : confirmMode ? 1101 : 1001) + i),
    );
  $("resLoad").textContent = confirmMode
    ? "載入兩組控制器 →"
    : "載入四組控制器 →";
  drawResidual();
};
get("/holdout").then((data) => {
  holdoutRows = data;
  drawResidual();
});
get("/diagnosis").then(({ cases, trace }) => {
  const selector = $("caseChoice");
  const labels = {
    Queue: "全程 Queue",
    skip10: "第 10 秒沿用 Queue",
    skip40: "第 40 秒沿用 Queue",
    skip180: "第 180 秒沿用 Queue",
    only10: "只在第 10 秒允許 Trend",
    only40: "只在第 40 秒允許 Trend",
    only180: "只在第 180 秒允許 Trend",
    first_two: "只在第 10、40 秒允許 Trend",
    delay60: "前 60 秒沿用 Queue",
  };
  for (const [id, label] of Object.entries(labels))
    selector.add(option(id, label));
  selector.value = "skip40";
  selector.onchange = () => {
    const row = (id) => cases.find((r) => r.case === id);
    const stats = (id) =>
      Number(row(id).mean_vehicle_wait_s).toLocaleString("zh-TW", {
        minimumFractionDigits: 2,
        maximumFractionDigits: 2,
      }) +
      " 秒 · 最大排隊 " +
      row(id).max_total_queue +
      " 輛 · 傳送 " +
      row(id).vehicle_teleports +
      " 次";
    $("caseStats").textContent =
      "平均車輛等待｜Trend " +
      stats("Trend") +
      " ｜所選方案 " +
      stats(selector.value);
    const x = (t) => 40 + t * 1.05,
      y = (q) => 150 - q * 2.3;
    const line = (id, color) =>
      '<polyline fill="none" stroke="' +
      color +
      '" stroke-width="2" points="' +
      trace
        .filter((r) => r.case === id)
        .map((r) => x(r.t) + "," + y(r.queues))
        .join(" ") +
      '"/>';
    $("caseChart").innerHTML =
      '<g fill="currentColor" font-size="12">' +
      [0, 20, 40, 60]
        .map(
          (q) =>
            '<text x="10" y="' +
            (y(q) + 4) +
            '">' +
            q +
            '</text><path stroke="currentColor" opacity=".2" d="M40 ' +
            y(q) +
            'h630"/>',
        )
        .join("") +
      [0, 40, 200, 421, 600]
        .map(
          (t) =>
            '<text text-anchor="middle" x="' +
            x(t) +
            '" y="173">' +
            t +
            's</text><path stroke="currentColor" opacity=".45" stroke-dasharray="3 5" d="M' +
            x(t) +
            ' 12v138"/>',
        )
        .join("") +
      "</g>" +
      line("Trend", "#efb972") +
      line(selector.value, "#5ce4c1");
  };
  selector.onchange();
});
