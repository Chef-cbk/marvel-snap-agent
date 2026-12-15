"use strict";
const el = id => document.getElementById(id);
const lanes = ["ซ้าย", "กลาง", "ขวา"];
const outcomes = {VICTORY:"ชนะ", DEFEATED:"แพ้", DEFEAT:"แพ้", TIE:"เสมอ", DRAW:"เสมอ",
                  RETREATED:"ถอนตัว", ESCAPED:"ถอนตัว"};
let snapshot, busy = false, pending = false, connected = false, latestId, lastDetail;
const active = state => state === "running" || state === "stopping";

function node(tag, text, css) {
  const item = document.createElement(tag);
  if (css) item.className = css;
  if (text != null) item.textContent = text;
  return item;
}
function notify(message) {
  el("message").textContent = message || "";
  el("message").hidden = !message;
}
function timeLabel(id) {
  const [, date, time] = id.split("_");
  return date.slice(6) + "/" + date.slice(4,6) + "/" + date.slice(0,4)
    + " · " + time.slice(0,2) + ":" + time.slice(2,4) + ":" + time.slice(4);
}
function drawMatch() {
  const list = snapshot.matches;
  const match = list.find(item => item.id === el("match").value) || list[0];
  const live = active(snapshot.state) && match === list[0];
  const key = JSON.stringify([live, match]);
  if (key === lastDetail) return;
  lastDetail = key;
  el("empty").hidden = !!match;
  el("details").hidden = !match;
  if (!match) return;
  const outcome = outcomes[match.result];
  el("result").textContent = outcome || (live ? "กำลังเล่น" : "ไม่มีผลจบเกม");
  el("result").className = "outcome" + (outcome === "ชนะ" ? " win" :
    (outcome && outcome !== "เสมอ" ? " loss" : ""));
  el("cubes").textContent = match.cubes == null ? (outcome ? "ยังไม่ยืนยัน Cube" : "— Cube")
    : (match.cubes > 0 ? "+" : "") + match.cubes + " Cube";
  const deck = snapshot.decks[match.deck];
  el("turn").textContent = (deck ? deck + " · " : "") + (match.scores.length
    ? "แต้มก่อนตัดสินใจล่าสุด · เทิร์น " + (match.turn ?? "สุดท้าย") : "รอข้อมูลแต้มจากเกม");
  el("lanes").replaceChildren(...lanes.map((lane, index) => {
    const data = match.scores[index];
    const box = node("div", lane, "lane");
    const score = node("div", null, "score");
    score.append(node("b", data?.mine ?? "–"), node("i","/"), node("span", data?.enemy ?? "–"));
    box.append(score);
    return box;
  }));
  el("total").textContent = match.plays.length + " ใบ";
  const plays = match.plays.map(play => {
    const row = node("div", null, "play");
    row.append(node("span","เทิร์น " + (play.turn ?? "ท้าย")),node("em","ϟ " + (play.cost ?? "–")),
               node("strong",play.name || "ไม่ทราบชื่อ"),node("span","เลน" + (lanes[play.lane-1] || "–")));
    return row;
  });
  el("plays").replaceChildren(...(plays.length ? plays : [node("p","ยังไม่มีการลงการ์ดที่ยืนยันแล้ว","caption")]));
  if (live) el("plays").scrollTop = el("plays").scrollHeight;
}
function drawHistory() {
  const list = snapshot.matches;
  const ids = list.map(m => m.id).join();
  const picker = el("match");
  if (picker.dataset.ids !== ids) {
    const previous = picker.value;
    const options = list.map(m => new Option(timeLabel(m.id), m.id));
    picker.replaceChildren(...(options.length ? options : [new Option("ยังไม่มีแมตช์","")]));
    if (list[0]?.id === latestId && list.some(m => m.id === previous)) picker.value = previous;
    latestId = list[0]?.id;
    picker.dataset.ids = ids;
    picker.disabled = list.length < 2;
  }
  drawMatch();
}
function render() {
  const {state, checks, message, matches} = snapshot;
  const running = active(state);
  const picker = el("deckChoice");
  if (!picker.dataset.loaded) {
    picker.replaceChildren(...Object.entries(snapshot.decks).map(([id, name]) => new Option(name, id)));
    picker.value = snapshot.deck;
    picker.dataset.loaded = "1";
  }
  if (running) picker.value = snapshot.deck;
  picker.disabled = pending || running;
  const cards = snapshot.deck_cards?.[picker.value] || [];
  el("deckInfo").hidden = !cards.length;
  if (el("deckInfo").dataset.deck !== picker.value) {
    el("deckInfo").dataset.deck = picker.value;
    el("deckLabel").textContent = snapshot.decks[picker.value] + " · ดูการ์ด " + cards.length + " ใบ";
    el("deckCards").replaceChildren(...cards.map(name => node("span", name)));
  }
  const ok = Object.values(checks).filter(Boolean).length;
  const ready = ok === 4;
  el("connection").textContent = "เชื่อมต่อ localhost";
  el("connection").className = "connection online";
  el("count").textContent = ok + " / 4";
  for (const [key, yes] of Object.entries(checks)) {
    const item = el(key);
    item.classList.toggle("good", yes);
    item.textContent = yes ? "พร้อม" : key === "window" && !checks.screen ? "รอสิทธิ์"
      : key === "model" || key === "window" ? "ไม่พบ" : "ไม่มีสิทธิ์";
  }
  const problem = !checks.screen || !checks.mouse ? "ตรวจสิทธิ์ Screen Recording และ Accessibility ของ Terminal แล้วเปิดเว็บใหม่"
    : !checks.window ? "เปิด SNAP บนเดสก์ท็อปนี้ แล้วเลือกเด็คและโหมดที่หน้า Main"
    : !checks.model ? "ตรวจไฟล์ runs/policy-opponent.npz ในโปรเจกต์" : "";
  const turn = matches[0]?.turn;
  const headings = {stopping:"กำลังหยุดบอต", running:turn ? "กำลังเล่นเทิร์น " + turn : "กำลังเริ่มแมตช์",
                    error:"บอตหยุดทำงาน", stopped:"หยุดบอตแล้ว", finished:"จบแมตช์แล้ว"};
  el("headline").textContent = headings[state] || (ready ? "พร้อมเริ่มแมตช์" : "เตรียมก่อนเล่น");
  el("hint").textContent = running ? "ให้ SNAP อยู่ด้านหน้า บอตจะหยุดถ้าเกมเสียโฟกัส"
    : problem || "เลือกเด็ค " + snapshot.decks[picker.value] + " ที่หน้า Main ในเกมให้ตรงกับแผนก่อนเริ่ม";
  el("note").textContent = running || state === "stopped"
    ? "หยุดบอตแล้วต้องเล่นแมตช์ที่ค้างอยู่ต่อเอง" : "ถ้าเลือก Ranked ผลการเล่นจะมีผลต่อ Cube";
  el("actionIcon").setAttribute("d", running ? "M3 3H15V15H3Z" : "M4 2L16 9L4 16Z");
  el("action").classList.toggle("stop",running);
  el("label").textContent = running ? "หยุดบอต" : "เล่น 1 แมตช์";
  el("action").disabled = pending || state === "stopping" || (!running && !ready);
  const error = message.includes("lost focus") ? "เกมเสียโฟกัส บอตหยุดแล้ว หากยังอยู่ในแมตช์ให้กลับไปเล่นต่อเอง"
    : message || "ตรวจรายละเอียดในไฟล์ .log ของแมตช์นี้ที่โฟลเดอร์ runs";
  notify(state === "error" ? error : "");
  drawHistory();
}
async function refresh() {
  if (busy || pending) return;
  busy = true;
  try {
    const response = await fetch("/api/status", {signal:AbortSignal.timeout(4500)});
    if (!response.ok) throw new Error();
    const data = await response.json();
    if (!pending) {
      snapshot = data;
      render();
      connected = true;
    }
  } catch {
    connected = false;
    el("connection").textContent = "ขาดการเชื่อมต่อ";
    el("connection").className = "connection";
    el("action").disabled = true;
    el("deckChoice").disabled = true;
    el("headline").textContent = "ติดต่อเซิร์ฟเวอร์ไม่ได้";
    el("hint").textContent = snapshot && !snapshot.decks
      ? "ปิดเซิร์ฟเวอร์เดิมด้วย Ctrl+C แล้วเปิด SNAP-Web.command อีกครั้ง"
      : "ตรวจหน้าต่าง Terminal ที่เปิด SNAP-Web.command";
    notify("หากบอตกำลังเล่นอยู่และต้องการหยุด ให้กด Ctrl+C ใน Terminal");
  } finally {
    busy = false;
  }
}
el("match").addEventListener("change",drawMatch);
el("deckChoice").addEventListener("change",render);
el("action").addEventListener("click",async () => {
  if (!connected || pending || el("action").disabled) return;
  pending = true;
  el("action").disabled = true;
  el("deckChoice").disabled = true;
  const action = active(snapshot.state) ? "stop" : "start";
  el("label").textContent = action === "start" ? "กำลังเริ่ม…" : "กำลังหยุด…";
  let issue;
  try {
    const headers = {"X-Snap-Control":"1"};
    if (action === "start") headers["X-Snap-Deck"] = el("deckChoice").value;
    const response = await fetch("/api/" + action, {method:"POST", headers,
                                                    signal:AbortSignal.timeout(5000)});
    if (!response.ok) issue = (await response.json()).message || "ส่งคำสั่งไม่สำเร็จ";
  } catch {
    issue = "ยังไม่ยืนยันคำสั่ง ตรวจสถานะเกมและ Terminal ก่อนลองอีกครั้ง";
  } finally {
    pending = false;
    await refresh();
    if (issue) notify(issue);
  }
});
refresh();
setInterval(refresh, 2000);
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
