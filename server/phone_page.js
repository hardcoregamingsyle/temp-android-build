// The phone browser page of the Cloak helper. It only talks to the laptop that sent it.
// Words from the laptop or from a file name go on the page with textContent, never as HTML.
"use strict";

const MAX_UPLOAD = 64 * 1024 * 1024;   // the same limits the laptop has
const MAX_PIXELS = 50000000;
const MAX_SIDE = 12000;
const REFRESH_MS = 5000;
const KEY = "cloakToken";
const LEVELS = {
  clean: ["Cleanest", "Face and skin untouched. Protects least."],
  balanced: ["Balanced", "Natural face, marks on hair, clothes and background. Protects much less than Strongest."],
  strong: ["Strongest", "Protects best. Marks show on face and skin."]
};

const STYLE = `
  body { font: 17px/1.4 system-ui, sans-serif; margin: 0 auto; max-width: 34em; padding: 12px;
         background: #fff; color: #111; }
  [hidden] { display: none !important; }
  h1 { font-size: 1.5em; } h2 { font-size: 1.15em; }
  section { margin-bottom: 24px; }
  label { display: block; font-weight: bold; }
  input[type=text] { font-size: 1.6em; width: 7em; letter-spacing: .2em; padding: 6px; }
  input[type=file] { font-size: 1em; width: 100%; padding: 12px 0; }
  input[type=file]::file-selector-button { font-size: 1em; padding: 10px 16px; }
  button { font-size: 1em; padding: 10px 16px; margin: 8px 8px 0 0; }
  #levels label { font-weight: normal; margin: 10px 0; }
  ul { list-style: none; padding: 0; }
  li { border: 1px solid #999; border-radius: 8px; padding: 10px; margin-bottom: 10px; }
  li p { margin: 4px 0; overflow-wrap: anywhere; }
  progress { width: 100%; }
  #net { background: #fde9a8; padding: 8px; border-radius: 6px; }
  footer { border-top: 1px solid #999; font-size: .9em; color: #444; }
`;

const $ = (id) => document.getElementById(id);

let token = readToken();
let timer = null;
let refreshing = false;
let refreshAgain = false;
let sending = false;
const rows = new Map();   // job id -> the parts of its list entry

// ---- small helpers

function readToken() {
  try { return localStorage.getItem(KEY) || ""; } catch (e) { return ""; }
}

function keepToken(value) {
  token = value;
  try {
    if (value) localStorage.setItem(KEY, value);
    else localStorage.removeItem(KEY);
  } catch (e) { /* the browser will not store it: pair again next time */ }
}

function say(id, words) {
  $(id).textContent = words;
}

function netTrouble(words) {
  $("net").textContent = words;
  $("net").hidden = !words;
}

const NO_LAPTOP = "Cannot reach the laptop. Check the Wi-Fi and that the laptop is on. Still trying.";

// One request. Answers {status, data} or {status, blob}. Throws if the laptop cannot be reached.
async function ask(method, path, options = {}) {
  const stop = new AbortController();
  const alarm = setTimeout(() => stop.abort(), options.wait || 30000);
  const used = token;
  try {
    const headers = {};
    if (used) headers["Authorization"] = "Bearer " + used;
    if (options.body) headers["Content-Type"] = "application/json";
    const answer = await fetch(path, { method: method, headers: headers, body: options.body,
                                       cache: "no-store", signal: stop.signal });
    if (answer.status === 401) lost(used);
    if (options.file && answer.status === 200) {
      return { status: 200, blob: await answer.blob() };
    }
    let data = {};
    if (answer.status !== 204) {
      try { data = await answer.json(); } catch (e) { data = {}; }
    }
    return { status: answer.status, data: data };
  } finally {
    clearTimeout(alarm);
  }
}

function words(data) {
  return (data && typeof data.error === "string" && data.error) || "The laptop could not do that. Try again.";
}

// ---- paired or not

function show() {
  $("pair").hidden = !!token;
  $("main").hidden = !token;
}

function lost(used) {
  if (!used || used !== token) return;   // an old answer, from before pairing again
  keepToken("");
  stopTimer();
  netTrouble("");   // nothing is being tried again from here on
  rows.clear();
  $("jobs").textContent = "";
  $("levels").textContent = "";
  $("why").textContent = "The laptop does not know this phone any more. Pair again with a new code.";
  $("why").hidden = false;
  say("pairSaid", "");
  show();
}

async function pair() {
  if ($("pairButton").disabled) return;   // Enter pressed again while the first try is on its way
  const code = $("code").value.trim();
  if (!/^[0-9]{6}$/.test(code)) {
    say("pairSaid", "Type all 6 digits of the code.");
    return;
  }
  $("pairButton").disabled = true;
  say("pairSaid", "Pairing.");
  try {
    const answer = await ask("POST", "/pair",
                             { body: JSON.stringify({ code: code, device: "Phone browser" }) });
    if (answer.status === 200 && typeof answer.data.token === "string") {
      keepToken(answer.data.token);
      $("code").value = "";
      $("why").hidden = true;
      say("pairSaid", "");
      say("sendSaid", "");
      netTrouble("");
      show();
      refresh();
    } else {
      say("pairSaid", words(answer.data));
    }
  } catch (e) {
    say("pairSaid", "Cannot reach the laptop. Check the Wi-Fi and that the laptop is on.");
  } finally {
    $("pairButton").disabled = false;
  }
}

// ---- strength levels: only the ones the laptop can do now

function showLevels(list) {
  const can = Object.keys(LEVELS).filter((name) => list.includes(name));
  const box = $("levels");
  if (box.dataset.shown === can.join(",") && box.firstChild) return;
  const picked = document.querySelector("input[name=level]:checked");
  let choice = picked ? picked.value : "strong";
  if (!can.includes(choice)) choice = can[can.length - 1];
  box.textContent = "";
  box.dataset.shown = can.join(",");
  for (const name of can) {
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "radio";
    input.name = "level";
    input.value = name;
    input.checked = name === choice;
    const title = document.createElement("strong");
    title.textContent = " " + LEVELS[name][0] + ". ";
    const line = document.createElement("span");
    line.textContent = LEVELS[name][1];
    label.append(input, title, line);
    box.append(label);
  }
}

// ---- sending a photo

async function kindOf(file) {
  const head = new Uint8Array(await file.slice(0, 8).arrayBuffer());
  if (head[0] === 0x89 && head[1] === 0x50 && head[2] === 0x4e && head[3] === 0x47) return "image/png";
  if (head[0] === 0xff && head[1] === 0xd8 && head[2] === 0xff) return "image/jpeg";
  return "";
}

// A camera JPEG often lies on its side, with a note saying how to turn it. Send it
// already turned, as a PNG, the way the app does. If the phone cannot, send it as it is.
async function upright(file) {
  let picture;
  try {
    picture = await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch (e) {
    return null;
  }
  try {
    if (picture.width * picture.height > MAX_PIXELS || Math.max(picture.width, picture.height) > MAX_SIDE) {
      return null;   // the laptop will say it has too many pixels
    }
    const canvas = document.createElement("canvas");
    canvas.width = picture.width;
    canvas.height = picture.height;
    canvas.getContext("2d").drawImage(picture, 0, 0);
    const png = await new Promise((done) => canvas.toBlob(done, "image/png"));
    canvas.width = canvas.height = 0;
    return png && png.size > 0 && png.size <= MAX_UPLOAD ? png : null;
  } catch (e) {
    return null;
  } finally {
    picture.close();
  }
}

// XMLHttpRequest, because it can say how much of the photo has gone.
function upload(level, body, kind, used) {
  return new Promise((done, failed) => {
    const request = new XMLHttpRequest();
    request.open("POST", "/jobs?level=" + level);
    request.setRequestHeader("Authorization", "Bearer " + used);
    request.setRequestHeader("Content-Type", kind);
    request.timeout = 20 * 60 * 1000;
    request.upload.addEventListener("progress", (event) => {
      if (event.lengthComputable) {
        say("sendSaid", "Sending the photo. " + Math.floor(event.loaded * 100 / event.total) + " percent.");
      }
    });
    request.addEventListener("load", () => {
      let data = {};
      try { data = JSON.parse(request.responseText); } catch (e) { data = {}; }
      done({ status: request.status, data: data });
    });
    for (const name of ["error", "abort", "timeout"]) request.addEventListener(name, failed);
    request.send(body);
  });
}

async function send() {
  if (sending) return;
  const file = $("photo").files[0];
  const picked = document.querySelector("input[name=level]:checked");
  if (!file) { say("sendSaid", "Choose a photo first."); return; }
  if (!picked) { say("sendSaid", "Wait a moment for the strength choices, then try again."); return; }
  if (file.size > MAX_UPLOAD) { say("sendSaid", "That photo is too big. The limit is 64 MB."); return; }
  sending = true;
  $("send").disabled = true;
  $("photo").disabled = true;   // a new pick now would be thrown away when this one is sent
  try {
    let kind = await kindOf(file);
    if (!kind) { say("sendSaid", "That is not a JPEG or PNG photo."); return; }
    say("sendSaid", "Getting the photo ready.");
    let body = file;
    if (kind === "image/jpeg") {
      const turned = await upright(file);
      if (turned) { body = turned; kind = "image/png"; }
    }
    const used = token;
    say("sendSaid", "Sending the photo.");
    const answer = await upload(picked.value, body, kind, used);
    if (answer.status === 201) {
      say("sendSaid", "Sent. The laptop has your photo. You can close this page and come back later.");
      $("photo").value = "";
      refresh();
    } else if (answer.status === 401) {
      lost(used);
    } else {
      say("sendSaid", words(answer.data));
    }
  } catch (e) {
    say("sendSaid", "The photo could not be sent. Check the Wi-Fi and try again.");
  } finally {
    sending = false;
    $("send").disabled = false;
    $("photo").disabled = false;
  }
}

// ---- the list

function timeLeft(seconds) {
  if (typeof seconds !== "number") return "Time left is not known yet.";
  if (seconds < 90) return "About 1 minute left.";
  let minutes = Math.round(seconds / 60);
  if (minutes >= 60) minutes = Math.round(minutes / 5) * 5;
  if (minutes < 60) return "About " + minutes + " minutes left.";
  const hours = Math.floor(minutes / 60);
  const rest = minutes % 60;
  return "About " + hours + (hours === 1 ? " hour" : " hours") +
         (rest ? " " + rest + " minutes" : "") + " left.";
}

function statusWords(job) {
  if (job.state === "queued") {
    if (!job.position) return "Waiting. It is next.";
    return "Waiting. " + job.position + (job.position === 1 ? " photo is" : " photos are") + " ahead.";
  }
  if (job.state === "working") {
    return job.message + " " + Math.floor(job.progress * 100) + " percent done. " + timeLeft(job.eta_seconds);
  }
  return job.message;   // done or failed: the laptop's own words
}

function saveName(job, type) {
  const d = new Date(job.created * 1000);
  const two = (n) => String(n).padStart(2, "0");
  const when = d.getFullYear() + two(d.getMonth() + 1) + two(d.getDate()) + "-" +
               two(d.getHours()) + two(d.getMinutes()) + two(d.getSeconds());
  return "cloak-" + job.level + "-" + when + (type === "image/png" ? ".png" : ".jpg");
}

async function save(row) {
  const job = row.job;
  row.save.disabled = true;
  row.said.textContent = "Getting the photo from the laptop.";
  try {
    const answer = await ask("GET", "/jobs/" + encodeURIComponent(job.id) + "/result",
                             { file: true, wait: 20 * 60 * 1000 });
    if (answer.status !== 200) {
      row.said.textContent = words(answer.data);
      return;
    }
    const url = URL.createObjectURL(answer.blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = saveName(job, job.result_type);
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    row.said.textContent = "Saved. Look in your phone's downloads.";
  } catch (e) {
    row.said.textContent = "Could not get the photo. Check the Wi-Fi and try again.";
  } finally {
    row.save.disabled = false;
  }
}

async function remove(row) {
  const job = row.job;
  const question = job.state === "done" ? "Remove this photo from the laptop?"
    : job.state === "failed" ? "Remove this entry?"
    : "Stop this photo and remove it from the laptop?";
  if (!window.confirm(question)) return;
  row.remove.disabled = true;
  try {
    const answer = await ask("DELETE", "/jobs/" + encodeURIComponent(job.id));
    if (answer.status === 204 || answer.status === 404) refresh();
    else row.said.textContent = words(answer.data);
  } catch (e) {
    row.said.textContent = "Could not remove it. Check the Wi-Fi and try again.";
  } finally {
    row.remove.disabled = false;
  }
}

function makeRow() {
  const row = { item: document.createElement("li"), title: document.createElement("strong"),
                status: document.createElement("p"), bar: document.createElement("progress"),
                save: document.createElement("button"), remove: document.createElement("button"),
                said: document.createElement("p"), job: null };
  row.bar.max = 1;
  row.save.type = row.remove.type = "button";
  row.save.textContent = "Save to phone";
  row.remove.textContent = "Remove";
  row.save.addEventListener("click", () => save(row));
  row.remove.addEventListener("click", () => remove(row));
  row.item.append(row.title, row.status, row.bar, row.save, row.remove, row.said);
  return row;
}

function showJobs(jobs) {
  const seen = new Set();
  jobs.forEach((job, place) => {   // the laptop sends the newest first
    let row = rows.get(job.id);
    if (!row) {
      row = makeRow();
      rows.set(job.id, row);
    }
    row.job = job;
    seen.add(job.id);
    const level = LEVELS[job.level] ? LEVELS[job.level][0] : "";
    const when = new Date(job.created * 1000).toLocaleString([], { day: "numeric", month: "short",
                                                                   hour: "2-digit", minute: "2-digit" });
    row.title.textContent = level + ", sent " + when;
    row.status.textContent = statusWords(job);
    row.bar.hidden = job.state !== "working";
    row.bar.value = job.progress;
    row.save.hidden = job.state !== "done";
    const there = $("jobs").children[place];
    if (there !== row.item) $("jobs").insertBefore(row.item, there || null);
  });
  for (const [id, row] of rows) {
    if (!seen.has(id)) {
      row.item.remove();
      rows.delete(id);
    }
  }
  $("none").hidden = jobs.length > 0;
}

// ---- refreshing: every few seconds while the page is on screen

function stopTimer() {
  clearTimeout(timer);
  timer = null;
}

async function refresh() {
  stopTimer();
  if (!token) return;
  if (refreshing) { refreshAgain = true; return; }
  refreshing = true;
  const used = token;
  try {
    // Asked every time: the laptop may still be finding out, or may have been restarted.
    const levels = await ask("GET", "/levels");
    if (used === token && levels.status === 200 && Array.isArray(levels.data.levels)) {
      showLevels(levels.data.levels);
    }
    if (used === token) {
      const list = await ask("GET", "/jobs");
      if (used === token) {
        if (list.status === 200 && Array.isArray(list.data.jobs)) {
          showJobs(list.data.jobs);
          netTrouble("");
        } else {
          netTrouble(words(list.data));
        }
      }
    }
  } catch (e) {
    if (used === token) netTrouble(NO_LAPTOP);
  } finally {
    refreshing = false;
    const again = refreshAgain;
    refreshAgain = false;
    if (token && !document.hidden) {
      stopTimer();
      timer = setTimeout(refresh, again ? 0 : REFRESH_MS);
    }
  }
}

// ---- start

const sheet = new CSSStyleSheet();
sheet.replaceSync(STYLE);
document.adoptedStyleSheets = [sheet];

$("pairButton").addEventListener("click", pair);
$("code").addEventListener("keydown", (event) => { if (event.key === "Enter") pair(); });
$("send").addEventListener("click", send);
$("photo").addEventListener("change", () => {
  const file = $("photo").files[0];
  if (!file) say("sendSaid", "");
  else if (file.size > MAX_UPLOAD) say("sendSaid", "That photo is too big. The limit is 64 MB.");
  else say("sendSaid", "Chosen: " + file.name);
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopTimer();
  else refresh();
});

show();
refresh();
