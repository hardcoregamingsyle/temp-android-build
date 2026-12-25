// Runs the REAL phone_page.js through a whole visit against a running helper, with a
// small stand-in for the browser's page (elements, events, fetch, XMLHttpRequest,
// storage). test_server.py starts the helper on 127.0.0.1 and then runs this file.
// The helper's own certificate is trusted by its exact fingerprint, as the phone app
// does; nothing else is trusted and no check is switched off.
//
//   node phone_page_story.js <phone_page.js> <phone_page.html> <cert.pem> <pairing code>
//                            <a .png photo> <a .jpg photo> <host> <port>
//
// It is not a real browser: it cannot see the looks, the turning of a sideways camera
// photo, or what a browser's own safety rules do. Those need a phone.
"use strict";
const fs = require("fs");
const https = require("https");
const vm = require("vm");
const crypto = require("crypto");
const { resolveObjectURL } = require("buffer");

const [scriptFile, htmlFile, certFile, CODE, pngFile, jpgFile, HOST, PORT_TEXT] = process.argv.slice(2);
const PORT = Number(PORT_TEXT);
const ORIGIN = `https://${HOST}` + (PORT === 443 ? "" : `:${PORT}`);
const certPem = fs.readFileSync(certFile);
const PIN = new crypto.X509Certificate(certPem).fingerprint256;

const wire = [];   // every request the page made and got an answer to: method, path, status
const sent = [];   // every request the page made, noted the moment it is sent
let onTheWay = 0;
let lastSent = 0;
function call(method, path, headers, body) {
  sent.push(`${method} ${path}`);
  onTheWay += 1;
  lastSent = Date.now();
  const over = () => { onTheWay -= 1; };
  return new Promise((done, failed) => {
    const h = Object.assign({ "Sec-Fetch-Site": "same-origin" }, headers);
    if (method !== "GET") h["Origin"] = ORIGIN;   // what a browser adds to its own page's POST and DELETE
    if (body) h["Content-Length"] = body.length;
    const req = https.request({ host: HOST, port: PORT, method, path, headers: h, ca: certPem,
      checkServerIdentity: (name, cert) => (cert.fingerprint256 === PIN ? undefined : new Error("not the pinned certificate")) },
      (res) => {
        const parts = [];
        res.on("data", (c) => parts.push(c));
        res.on("end", () => {
          wire.push(`${method} ${path.replace(/[0-9a-f]{16}/, "<id>")} ${res.statusCode}`);
          over();
          done({ status: res.statusCode, headers: res.headers, body: Buffer.concat(parts) });
        });
      });
    req.on("error", (e) => { over(); failed(e); });
    if (body) req.write(body);
    req.end();
  });
}

// ---- the stand-in page
const downloads = [];
const sentKinds = [];
class El {
  constructor(tag) {
    this.tagName = tag.toUpperCase(); this.kids = []; this.ears = {}; this.hidden = false; this.disabled = false;
    this._text = ""; this.value = ""; this.dataset = {}; this.parent = null; this.files = []; this.checked = false; this.id = "";
  }
  get textContent() { return this._text + this.kids.map((k) => k.textContent).join(""); }
  set textContent(v) { this.kids.forEach((k) => { k.parent = null; }); this.kids = []; this._text = String(v); }
  get firstChild() { return this.kids[0] || null; }
  get children() { return this.kids; }
  append(...els) { for (const e of els) { if (e.parent) e.remove(); e.parent = this; this.kids.push(e); } }
  insertBefore(e, ref) {
    if (e.parent) e.remove();
    e.parent = this;
    const i = ref ? this.kids.indexOf(ref) : -1;
    if (i < 0) this.kids.push(e); else this.kids.splice(i, 0, e);
  }
  remove() {
    if (!this.parent) return;
    const i = this.parent.kids.indexOf(this);
    if (i >= 0) this.parent.kids.splice(i, 1);
    this.parent = null;
  }
  addEventListener(name, f) { (this.ears[name] = this.ears[name] || []).push(f); }
  fire(name, event) { for (const f of this.ears[name] || []) f(event || {}); }
  click() {
    if (this.tagName === "A") downloads.push({ name: this.download, href: this.href });
    this.fire("click");
  }
  all(out = []) { out.push(this); this.kids.forEach((k) => k.all(out)); return out; }
}
const html = fs.readFileSync(htmlFile, "utf8");
const byId = {};
for (const m of html.matchAll(/<([a-z0-9]+)\b[^>]*\bid="([^"]+)"[^>]*>/g)) {
  const e = new El(m[1]);
  e.id = m[2];
  e.hidden = /\shidden[\s>]/.test(m[0]);
  byId[m[2]] = e;
}
const body = new El("body");
Object.values(byId).forEach((e) => body.append(e));
const docEars = {};
global.document = {
  getElementById: (id) => { if (!byId[id]) throw new Error("the page has no element with id " + id); return byId[id]; },
  createElement: (tag) => new El(tag),
  querySelector: (q) => {
    if (q !== "input[name=level]:checked") throw new Error("unexpected query " + q);
    return body.all().find((e) => e.tagName === "INPUT" && e.name === "level" && e.checked) || null;
  },
  addEventListener: (n, f) => { (docEars[n] = docEars[n] || []).push(f); },
  body, hidden: false, adoptedStyleSheets: [],
};
global.CSSStyleSheet = class { replaceSync(text) { this.text = text; } };
const store = new Map();
global.localStorage = { getItem: (k) => (store.has(k) ? store.get(k) : null), setItem: (k, v) => store.set(k, String(v)),
                        removeItem: (k) => store.delete(k) };
let confirmAnswer = true;
const confirms = [];
global.window = { confirm: (q) => { confirms.push(q); return confirmAnswer; } };
global.fetch = async (path, o = {}) => {
  if (o.signal && o.signal.aborted) throw new Error("aborted");
  const r = await call(o.method || "GET", path, o.headers || {}, o.body ? Buffer.from(o.body) : null);
  return { status: r.status, json: async () => JSON.parse(r.body.toString("utf8")),
           blob: async () => new Blob([r.body], { type: r.headers["content-type"] }) };
};
global.XMLHttpRequest = class {
  constructor() { this.headers = {}; this.ears = {}; this.upload = { addEventListener: (n, f) => { this.upEar = f; } }; }
  open(method, path) { this.method = method; this.path = path; }
  setRequestHeader(k, v) { this.headers[k] = v; }
  addEventListener(n, f) { this.ears[n] = f; }
  send(blob) {
    sentKinds.push(this.headers["Content-Type"]);
    blob.arrayBuffer().then((b) => {
      const buf = Buffer.from(b);
      if (this.upEar) this.upEar({ lengthComputable: true, loaded: buf.length, total: buf.length });
      return call(this.method, this.path, this.headers, buf);
    }).then((r) => { this.status = r.status; this.responseText = r.body.toString("utf8"); if (this.ears.load) this.ears.load(); },
            (e) => { if (this.ears.error) this.ears.error(e); });
  }
};

// ---- helpers for the story below
const $ = (id) => byId[id];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function until(what, test, seconds = 90) {   // generous: the laptop may be busy with long runs
  const end = Date.now() + seconds * 1000;
  while (Date.now() < end) { if (test()) return; await sleep(100); }
  throw new Error("timed out waiting for: " + what);
}
const results = [];
function check(name, ok, detail) {
  results.push(ok);
  console.log((ok ? "pass  " : "FAIL  ") + name + (detail ? "   [" + detail + "]" : ""));
}
const rowsOf = () => $("jobs").children;
const part = (row, tag, n = 0) => row.all().filter((e) => e.tagName === tag)[n];
const visit = (hidden) => { document.hidden = hidden; (docEars.visibilitychange || []).forEach((f) => f()); };

(async () => {
  vm.runInThisContext(fs.readFileSync(scriptFile, "utf8"), { filename: "phone_page.js" });
  check("the script loads and runs to its end without an error", true);
  check("styles were handed to the page", document.adoptedStyleSheets.length === 1 && document.adoptedStyleSheets[0].text.includes("button"));
  check("not paired: the pairing box shows, the main part is hidden", !$("pair").hidden && $("main").hidden);

  $("code").value = "12";
  $("pairButton").click();
  await sleep(200);
  check("a short code is refused on the page, nothing is sent",
        $("pairSaid").textContent === "Type all 6 digits of the code." && wire.length === 0, $("pairSaid").textContent);

  $("code").value = CODE === "000000" ? "000001" : "000000";
  $("pairButton").click();
  $("code").fire("keydown", { key: "Enter" });   // an impatient second press
  await until("answer to the wrong code", () => $("pairSaid").textContent !== "Pairing." && !$("pairButton").disabled);
  check("a wrong code shows the laptop's own words and sends ONE request",
        wire.filter((w) => w.startsWith("POST /pair")).length === 1 && /code/i.test($("pairSaid").textContent),
        $("pairSaid").textContent + " | " + wire.join(", "));

  $("code").value = CODE;
  $("pairButton").click();
  await until("pairing", () => !$("main").hidden);
  check("the right code pairs: main part shows, token kept, code box emptied",
        $("pair").hidden && /^[A-Za-z0-9_-]{20,}$/.test(store.get("cloakToken") || "") && $("code").value === "");

  await until("levels", () => $("levels").children.length > 0);
  const radios = () => $("levels").all().filter((e) => e.tagName === "INPUT");
  check("the strength choices come from the laptop, one is picked",
        radios().length >= 1 && radios().filter((r) => r.checked).length === 1 && radios().every((r) => r.type === "radio" && r.name === "level"),
        radios().map((r) => r.value + (r.checked ? "*" : "")).join(" "));
  await until("the empty list", () => !$("none").hidden);
  check("no photos yet: the list is empty and its \"No photos yet\" line shows", rowsOf().length === 0);

  $("send").click();
  await sleep(200);
  check("Protect without a photo asks for one", $("sendSaid").textContent === "Choose a photo first.", $("sendSaid").textContent);

  $("photo").files = [new File([Buffer.from("this is not a picture at all")], "notes.txt", { type: "text/plain" })];
  $("photo").fire("change");
  $("send").click();
  await until("junk refused", () => !$("send").disabled && /not a JPEG or PNG/.test($("sendSaid").textContent));
  check("a file that is not a photo is refused before any upload", !wire.some((w) => w.startsWith("POST /jobs")), $("sendSaid").textContent);

  const bytes = fs.readFileSync(pngFile);
  $("photo").files = [new File([bytes], "my photo.png", { type: "image/png" })];
  $("photo").fire("change");
  check("choosing a photo names it", $("sendSaid").textContent === "Chosen: my photo.png", $("sendSaid").textContent);
  const level = radios().find((r) => r.checked).value;
  $("send").click();
  $("send").click();   // double tap
  check("while sending, the button and the chooser are locked", $("send").disabled && $("photo").disabled);
  await until("upload answer", () => !$("send").disabled);
  check("the photo is sent once, as a PNG, and the page says so",
        wire.filter((w) => w.startsWith("POST /jobs")).length === 1 && wire.includes(`POST /jobs?level=${level} 201`) &&
        sentKinds.join() === "image/png" && /^Sent\./.test($("sendSaid").textContent), $("sendSaid").textContent);

  await until("the photo in the list", () => rowsOf().length === 1);
  const row = rowsOf()[0];
  await until("the photo to be done", () => /ready/i.test(part(row, "P").textContent));
  const [saveButton, removeButton] = row.all().filter((e) => e.tagName === "BUTTON");
  check("when done: Save to phone shows, the progress bar is hidden",
        !saveButton.hidden && saveButton.textContent === "Save to phone" && part(row, "PROGRESS").hidden,
        part(row, "STRONG").textContent + " | " + part(row, "P").textContent);

  saveButton.click();
  await until("the download", () => downloads.length === 1);
  const got = Buffer.from(await resolveObjectURL(downloads[0].href).arrayBuffer());
  check("Save to phone hands the browser the laptop's file under a sensible name",
        new RegExp(`^cloak-${level}-\\d{8}-\\d{6}\\.png$`).test(downloads[0].name) && got.equals(bytes),
        downloads[0].name + ", " + got.length + " bytes (sent " + bytes.length + ")");
  check("the page says where to look", /Saved\./.test(part(row, "P", 1).textContent), part(row, "P", 1).textContent);

  confirmAnswer = false;
  removeButton.click();   // the question, the answer and any request all happen inside this click
  await sleep(300);
  check("Remove asks first; saying no keeps the photo and sends nothing",
        confirms.length === 1 && rowsOf().length === 1 && !sent.some((w) => w.startsWith("DELETE")), confirms[0]);
  confirmAnswer = true;
  removeButton.click();
  await until("removal", () => rowsOf().length === 0);
  check("saying yes removes it from the laptop and the list", wire.some((w) => w.startsWith("DELETE /jobs/<id> 204")) && !$("none").hidden);

  // A camera JPEG. This stand-in cannot turn pictures, so the page must fall back to sending it as it is.
  const jpeg = fs.readFileSync(jpgFile);
  $("photo").files = [new File([jpeg], "IMG_0001.JPG", { type: "image/jpeg" })];
  $("photo").fire("change");
  $("send").click();
  await until("the JPEG's upload answer", () => !$("send").disabled && sentKinds.length === 2);
  await until("the JPEG in the list", () => rowsOf().length === 1);
  const row2 = rowsOf()[0];
  await until("the JPEG to be done", () => /ready/i.test(part(row2, "P").textContent));
  row2.all().filter((e) => e.tagName === "BUTTON")[0].click();
  await until("the JPEG's download", () => downloads.length === 2);
  check("a JPEG the phone cannot turn is sent as it is, and saved as .jpg",
        sentKinds[1] === "image/jpeg" && /\.jpg$/.test(downloads[1].name), sentKinds[1] + ", " + downloads[1].name);

  // Hide the page while a refresh is still on its way, let that one end, then demand
  // silence for longer than the page's 5 second refresh period.
  visit(false);   // a shown page asks at once
  visit(true);    // hidden before the answer is back
  await until("the refresh on its way to end", () => onTheWay === 0 && Date.now() - lastSent > 1500);
  const before = sent.length;
  await sleep(6500);
  const quiet = sent.length - before;
  visit(false);
  await until("a refresh after coming back", () => sent.length > before + quiet);
  check("a hidden page stops asking the laptop, a shown page starts again", quiet === 0, quiet + " requests while hidden");

  // The laptop forgets this phone: the page must go back to pairing and say why.
  vm.runInThisContext("token = 'A'.repeat(43);");
  visit(false);
  await until("the pairing box to come back", () => !$("pair").hidden);
  check("a phone the laptop no longer knows is sent back to pairing, with the reason",
        $("main").hidden && !$("why").hidden && /Pair again/.test($("why").textContent) && !store.has("cloakToken") && rowsOf().length === 0,
        $("why").textContent);

  console.log("      requests made: " + [...new Set(wire)].join(", "));
  const bad = results.filter((r) => !r).length;
  console.log(bad ? `${bad} of ${results.length} checks FAILED` : `all ${results.length} checks passed`);
  process.exit(bad ? 1 : 0);
})().catch((e) => {
  console.log("FAIL  the story stopped: " + ((e && e.stack) || e));
  console.log("      requests made: " + wire.join(", "));
  process.exit(1);
});
