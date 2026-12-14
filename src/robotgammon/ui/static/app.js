// The side screen. Everything here is drawn from the events the game manager sends;
// the page itself holds no game logic, it just shows what the robot believes.
"use strict";

const SVG = "http://www.w3.org/2000/svg";
const state = { board: null, robot: "white", dice: null, cube: null, score: null, phase: null, ranking: [] };
let paused = false;

const PHASES = {
  setup: "setting up", opening: "opening roll", robot_cube: "my turn", robot_roll: "my roll",
  robot_move: "my move", human_cube_or_roll: "your roll", human_move: "your move",
  wait_help: "need a hand", game_over: "game over",
};

// ---------------------------------------------------------------------- geometry
// Drawn from the human's side: their home board bottom right, the robot across the table.
const G = { W: 900, H: 600, edge: 30, pw: 60, bar: 60, tray: 60, r: 26.5, tri: 230 };
const leftX = G.edge, barX = G.edge + 6 * G.pw, rightX = barX + G.bar, trayX = rightX + 6 * G.pw + 15;

function pointCentre(n) { // n = the human's own point number, 1..24
  if (n <= 6) return { x: rightX + 6 * G.pw - G.pw / 2 - (n - 1) * G.pw, bottom: true };
  if (n <= 12) return { x: leftX + 6 * G.pw - G.pw / 2 - (n - 7) * G.pw, bottom: true };
  if (n <= 18) return { x: leftX + G.pw / 2 + (n - 13) * G.pw, bottom: false };
  return { x: rightX + G.pw / 2 + (n - 19) * G.pw, bottom: false };
}

function el(name, attrs, parent) {
  const e = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

function checker(g, x, y, color, label) {
  const fill = color === "white" ? "var(--white)" : "var(--black)";
  const ring = color === "white" ? "#b9b2a4" : "#55575c";
  el("circle", { cx: x, cy: y, r: G.r, fill, stroke: ring, "stroke-width": 2.5 }, g);
  el("circle", { cx: x, cy: y, r: G.r * 0.62, fill: "none", stroke: ring, "stroke-width": 1.5, opacity: 0.8 }, g);
  if (label) {
    const t = el("text", { x, y: y + 6, "text-anchor": "middle", "font-size": 18, "font-weight": 700,
                           fill: color === "white" ? "#333" : "#eee" }, g);
    t.textContent = label;
  }
}

function stack(g, x, bottom, count, color, baseY) {
  const shown = Math.min(count, 5);
  for (let k = 0; k < shown; k++) {
    const y = bottom ? baseY - G.r - k * 2 * G.r : baseY + G.r + k * 2 * G.r;
    checker(g, x, y, color, k === shown - 1 && count > 5 ? String(count) : "");
  }
}

function drawDie(g, x, y, value, size) {
  el("rect", { x: x - size / 2, y: y - size / 2, width: size, height: size, rx: 7, fill: "#fbfaf6", stroke: "#999" }, g);
  const s = size * 0.27;
  const layout = { 1: [[0, 0]], 2: [[-1, -1], [1, 1]], 3: [[-1, -1], [0, 0], [1, 1]],
    4: [[-1, -1], [1, -1], [-1, 1], [1, 1]], 5: [[-1, -1], [1, -1], [0, 0], [-1, 1], [1, 1]],
    6: [[-1, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [1, 1]] }[value] || [];
  for (const [dx, dy] of layout) el("circle", { cx: x + dx * s, cy: y + dy * s, r: size * 0.085, fill: "#222" }, g);
}

function drawBoard() {
  const svg = document.getElementById("board");
  svg.innerHTML = "";
  el("rect", { x: 0, y: 0, width: G.W, height: G.H, rx: 14, fill: "var(--frame)" }, svg);
  el("rect", { x: leftX, y: G.edge, width: 6 * G.pw, height: G.H - 2 * G.edge, fill: "var(--felt)" }, svg);
  el("rect", { x: rightX, y: G.edge, width: 6 * G.pw, height: G.H - 2 * G.edge, fill: "var(--felt)" }, svg);
  el("rect", { x: trayX, y: G.edge, width: G.tray - 15, height: G.H - 2 * G.edge, rx: 6, fill: "#4a3220" }, svg);
  for (let n = 1; n <= 24; n++) {
    const p = pointCentre(n);
    const base = p.bottom ? G.H - G.edge : G.edge;
    const tip = p.bottom ? base - G.tri : base + G.tri;
    el("polygon", { points: `${p.x - G.pw / 2 + 2},${base} ${p.x + G.pw / 2 - 2},${base} ${p.x},${tip}`,
                    fill: n % 2 ? "var(--point-a)" : "var(--point-b)" }, svg);
    const num = el("text", { x: p.x, y: p.bottom ? G.H - 10 : 22, "text-anchor": "middle", "font-size": 13, fill: "#d8c7a8" }, svg);
    num.textContent = n;
  }
  if (!state.board) return;
  const robot = state.robot || "white";
  const human = robot === "white" ? "black" : "white";
  const rs = state.board[robot], hs = state.board[human];
  const g = el("g", {}, svg);
  for (let n = 1; n <= 24; n++) {
    const p = pointCentre(n);
    const base = p.bottom ? G.H - G.edge : G.edge;
    if (hs[n - 1]) stack(g, p.x, p.bottom, hs[n - 1], human, base);
    if (rs[24 - n]) stack(g, p.x, p.bottom, rs[24 - n], robot, base);
  }
  // bar: the human's waiting checkers on their entry side (top), mine at the bottom
  const bx = barX + G.bar / 2;
  if (hs[24]) stack(g, bx, false, hs[24], human, G.H / 2 - 5 * G.r * 2 - 10 + 0);
  if (rs[24]) stack(g, bx, true, rs[24], robot, G.H / 2 + 5 * G.r * 2 + 10);
  // borne off: slabs in the tray, mine at the top, the human's at the bottom
  const off = (side) => 15 - side.reduce((a, b) => a + b, 0);
  const slab = (k, top, color) => el("rect", {
    x: trayX + 4, width: G.tray - 23, height: 9, rx: 2,
    y: top ? G.edge + 6 + k * 11 : G.H - G.edge - 15 - k * 11,
    fill: color === "white" ? "var(--white)" : "var(--black)", stroke: "#777" }, g);
  for (let k = 0; k < off(rs); k++) slab(k, true, robot);
  for (let k = 0; k < off(hs); k++) slab(k, false, human);
  // cube: centred, or on its owner's side
  if (state.cube) {
    const owner = state.cube.owner;
    const cy = owner === robot ? G.H / 2 - 70 : owner === human ? G.H / 2 + 70 : G.H / 2;
    const cx = bx;
    el("rect", { x: cx - 22, y: cy - 22, width: 44, height: 44, rx: 6, fill: "#f0eee8", stroke: "#888" }, g);
    const t = el("text", { x: cx, y: cy + 8, "text-anchor": "middle", "font-size": 22, "font-weight": 700, fill: "#222" }, g);
    t.textContent = owner ? state.cube.value : 64;
  }
  if (state.dice && state.dice.length === 2) {
    drawDie(g, rightX + 3 * G.pw - 38, G.H / 2, state.dice[0], 54);
    drawDie(g, rightX + 3 * G.pw + 38, G.H / 2, state.dice[1], 54);
  }
}

// ---------------------------------------------------------------------- panel
function setText(id, text) { document.getElementById(id).textContent = text; }

function drawPanel() {
  setText("phase", PHASES[state.phase] || state.phase || "waiting");
  if (state.score) {
    const robot = state.robot || "white";
    const human = robot === "white" ? "black" : "white";
    setText("score", `Robot ${state.score[robot]}  -  You ${state.score[human]}`);
  }
  const top = state.ranking && state.ranking[0];
  if (top && top.win != null) {
    const pct = Math.round(top.win * 100);
    document.getElementById("win-bar").style.width = `${pct}%`;
    setText("win-text", `I'm ${pct}% to win`);
  }
  const ol = document.getElementById("ranking");
  ol.innerHTML = "";
  for (const m of (state.ranking || []).slice(0, 3)) {
    const li = document.createElement("li");
    const a = document.createElement("span"); a.textContent = m.play || "no move";
    const b = document.createElement("span"); b.textContent = (m.equity >= 0 ? "+" : "") + m.equity.toFixed(3);
    li.append(a, b);
    ol.appendChild(li);
  }
  const ask = document.getElementById("ask");
  if (state.ask) {
    ask.classList.remove("hidden");
    setText("ask-text", state.ask.text);
    const box = document.getElementById("ask-options");
    box.innerHTML = "";
    for (const o of state.ask.options.slice(0, 24)) {
      const b = document.createElement("button");
      b.textContent = o;
      b.onclick = () => send("answer", o);
      box.appendChild(b);
    }
  } else {
    ask.classList.add("hidden");
  }
  drawReport();
}

// The post-game report: PR for the game and the most expensive slips.
function drawReport() {
  const card = document.getElementById("report");
  const r = state.report;
  if (!r) { card.classList.add("hidden"); return; }
  card.classList.remove("hidden");
  setText("report-pr", r.decisions ? `PR ${r.pr.toFixed(1)} over ${r.decisions} decisions` : "No real decisions that game");
  const ol = document.getElementById("report-slips");
  ol.innerHTML = "";
  for (const b of r.blunders || []) {
    const li = document.createElement("li");
    li.textContent = `${b.dice[0]}-${b.dice[1]}: you played ${b.played}, ${b.best} was better `;
    const s = document.createElement("span"); s.className = "loss"; s.textContent = `(-${b.loss.toFixed(3)})`;
    li.appendChild(s);
    ol.appendChild(li);
  }
}

function addLog(kind, text) {
  if (!text) return;
  const ul = document.getElementById("log");
  // A help request arrives twice (as "help" and as the question that waits on it).
  if (ul.firstChild && ul.firstChild.textContent === text) return;
  const li = document.createElement("li");
  li.className = kind;
  li.textContent = text;
  ul.prepend(li);
  while (ul.children.length > 60) ul.removeChild(ul.lastChild);
}

// ---------------------------------------------------------------------- events
function apply(msg) {
  for (const k of ["board", "score", "cube", "phase", "robot"]) if (msg[k] !== undefined) state[k] = msg[k];
  switch (msg.event) {
    case "hello":
      Object.assign(state, msg.state || {});
      document.getElementById("log").innerHTML = "";
      for (const l of msg.log || []) addLog(l.event, l.text);
      break;
    case "roll": case "opening": state.dice = msg.dice; break;
    case "move":
      if (msg.dice) state.dice = msg.dice;
      if (msg.by === "robot" && msg.ranking) state.ranking = msg.ranking;
      state.ask = null;
      break;
    case "ask": state.ask = { text: msg.text, options: msg.options || [] }; addLog("ask", msg.text); break;
    case "say": case "help": case "comment": addLog(msg.event, msg.text); break;
    case "take": case "drop": case "game_over": state.ask = null; break;
    case "report": state.report = { pr: msg.pr, decisions: msg.decisions, blunders: msg.blunders, game: msg.game }; break;
  }
  drawBoard();
  drawPanel();
}

function send(kind, value) {
  const body = value === undefined ? { kind } : { kind, value };
  if (kind === "answer") { state.ask = null; drawPanel(); }
  return fetch("/action", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}

document.querySelectorAll("button[data-action]").forEach((b) => {
  b.addEventListener("click", () => {
    let kind = b.dataset.action;
    if (kind === "pause") { kind = paused ? "resume" : "pause"; paused = !paused; b.textContent = paused ? "Resume" : "Pause"; }
    if (kind === "resign" && !confirm("Resign this game?")) return;
    send(kind);
  });
});

function connect() {
  const es = new EventSource("/events");
  const conn = document.getElementById("conn");
  es.onopen = () => { conn.textContent = "live"; conn.className = "pill on"; };
  es.onerror = () => { conn.textContent = "offline"; conn.className = "pill off"; };
  es.onmessage = (e) => apply(JSON.parse(e.data));
}

// Some networks (and screenshot tools) don't like a stream that never ends: ?poll
// asks for the whole state once a second instead.
function poll() {
  const conn = document.getElementById("conn");
  const tick = () => fetch("/state").then((r) => r.json()).then((s) => {
    conn.textContent = "polling"; conn.className = "pill on";
    apply({ event: "hello", ...s });
  }).catch(() => { conn.textContent = "offline"; conn.className = "pill off"; });
  tick();
  setInterval(tick, 1000);
}

drawBoard();
if (location.search.includes("poll") || !window.EventSource) poll(); else connect();
