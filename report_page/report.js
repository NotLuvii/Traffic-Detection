const R = window.REPORT;
const $ = (id) => document.getElementById(id);
const COLOURS = { car: "#ffc72c", bus: "#58b7ff", truck: "#ff7a59" };
const video = $("video"), canvas = $("boxes"), pen = canvas.getContext("2d");
const byId = new Map(R.vehicles.map((v) => [v.id, v]));
const name = (v) => `${v.cls[0].toUpperCase()}${v.cls.slice(1)} ${v.number}`;
const clock = (f) => { const s = Math.floor(f / R.fps); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };
const seconds = (v) => (v.to - v.from + 1) / R.fps;
const why = (v) => ({
  repeat: () => `Might be ${name(byId.get(v.check.of)).toLowerCase()}, counted again`,
  type: () => `Mostly looked like a ${v.check.seen}`,
  brief: () => "Seen for under half a second",
})[v.check.kind]();
let picked = null, only = false, shown = -1;

$("about").append(`${R.name}, ${clock(R.length)}. Found by ${R.model.replace(/\.pt$/, "").replace("yolo", "YOLO")}, followed by DeepSORT.`);
if (R.credit) {
  const by = document.createElement(R.link ? "a" : "span");
  if (R.link) by.href = R.link;
  by.textContent = R.credit;
  $("about").append(" ", by);
}

// The lanes: one line a vehicle, stacked in the order they were counted.
const lanes = $("lanes"), NS = "http://www.w3.org/2000/svg";
lanes.setAttribute("viewBox", `0 0 ${R.length} ${Math.max(1, R.vehicles.length) + 1}`);
R.vehicles.forEach((v, i) => {
  const bar = document.createElementNS(NS, "rect");
  for (const [k, x] of Object.entries({ x: v.from, y: i + 0.65, width: v.to - v.from + 1, height: 0.7, fill: COLOURS[v.cls] })) bar.setAttribute(k, x);
  lanes.append(bar);
  v.bar = bar;
});
const now = document.createElementNS(NS, "line");
now.setAttribute("y2", R.vehicles.length + 1); now.setAttribute("stroke", "#fff"); now.setAttribute("stroke-width", "2"); now.setAttribute("vector-effect", "non-scaling-stroke");
lanes.append(now);

// The log: every row is made once, and shown when its vehicle has been counted.
for (const v of R.vehicles) {
  const row = document.createElement("li"), b = document.createElement("button"), words = document.createElement("div");
  b.type = "button"; b.dataset.cls = v.cls;
  const img = new Image(); img.alt = ""; if (v.picture) img.src = v.picture;
  const who = document.createElement("strong"); who.textContent = name(v);
  const long = document.createElement("span"); long.textContent = `In view for ${seconds(v) < 1 ? "under a second" : `${Math.round(seconds(v))} s`}`;
  words.append(who, long);
  if (v.check) { const w = document.createElement("span"); w.className = "why"; w.textContent = why(v); words.append(w); }
  const at = document.createElement("time"); at.textContent = clock(v.from);
  b.append(img, words, at);
  b.addEventListener("click", () => {
    picked = picked === v ? null : v;
    if (picked) { video.pause(); go(Math.round(v.from + (v.to - v.from) * 0.4)); }
    shown = -1; draw();
  });
  row.append(b); row.hidden = true;
  $("log").prepend(row);
  Object.assign(v, { row, button: b });
}
$("only").addEventListener("click", () => { only = !only; $("only").setAttribute("aria-pressed", only); shown = -1; draw(); });

const frame = () => Math.min(R.length - 1, Math.max(0, Math.round(video.currentTime * R.fps)));
function go(f) { video.currentTime = Math.min(R.length - 1, Math.max(0, f)) / R.fps + 0.0005; }

function draw(f = frame()) {
  const w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(2, devicePixelRatio || 1);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
  const k = Math.min(w / R.width, h / R.height), ox = (w - R.width * k) / 2, oy = (h - R.height * k) / 2;
  pen.setTransform(dpr, 0, 0, dpr, 0, 0);
  pen.clearRect(0, 0, w, h);
  pen.font = "700 14px Overpass, Arial, sans-serif"; pen.textBaseline = "middle";
  const seen = R.vehicles.filter((v) => v.boxes[f - v.from]);
  const items = seen.map((v) => { const b = v.boxes[f - v.from]; return { v, x: ox + b[0] * k, y: oy + b[1] * k, w: b[2] * k, h: b[3] * k }; }).sort((p, q) => q.w * q.h - p.w * p.h);
  for (const i of items) {
    pen.globalAlpha = picked && picked !== i.v ? 0.3 : 1;
    pen.strokeStyle = COLOURS[i.v.cls]; pen.lineWidth = picked === i.v ? 4 : 2;
    pen.beginPath(); pen.roundRect(i.x, i.y, i.w, i.h, 4); pen.stroke();
  }
  const taken = [];
  for (const i of items) {
    const text = name(i.v), tw = pen.measureText(text).width + 12;
    const spot = [[i.x - 1, i.y - 23], [i.x + 3, i.y + 3]].find(([x, y]) => y > 0 && x + tw < w && taken.every((t) => x + tw < t[0] || x > t[0] + t[2] || y + 20 < t[1] || y > t[1] + 20));
    if (!spot) continue;
    taken.push([spot[0], spot[1], tw]);
    pen.globalAlpha = picked && picked !== i.v ? 0.3 : 1;
    pen.fillStyle = COLOURS[i.v.cls]; pen.beginPath(); pen.roundRect(spot[0], spot[1], tw, 20, 4); pen.fill();
    pen.fillStyle = "#14201d"; pen.fillText(text, spot[0] + 6, spot[1] + 11.5);
  }
  pen.globalAlpha = 1;

  if (f === shown) return;
  shown = f;
  const counted = R.vehicles.filter((v) => v.from <= f), flagged = counted.filter((v) => v.check);
  for (const cls of Object.keys(COLOURS)) document.querySelector(`.sign [data-cls=${cls}] dd`).textContent = counted.filter((v) => v.cls === cls).length;
  for (const v of R.vehicles) {
    v.row.hidden = v.from > f || (only && !v.check);
    v.button.setAttribute("aria-current", String(picked === v));
    v.bar.setAttribute("opacity", v.from > f ? 0.25 : picked && picked !== v ? 0.35 : 1);
  }
  $("only").hidden = !flagged.length && !only;
  $("only").textContent = `${flagged.length} worth checking`;
  $("empty").hidden = counted.length > 0 && !(only && !flagged.length);
  $("empty").textContent = counted.length ? "None of these need checking so far." : "Nothing counted yet. Press Play.";
  $("time").textContent = `${clock(f)} of ${clock(R.length)}`;
  $("view").textContent = `${seen.length} in view`;
  now.setAttribute("x1", f); now.setAttribute("x2", f);
  $("seek").value = f;
  $("seek").setAttribute("aria-valuetext", `${clock(f)}, ${counted.length} counted`);
}

$("seek").max = R.length - 1;
$("seek").addEventListener("input", () => go(+$("seek").value));
$("play").addEventListener("click", () => { if (video.paused) { picked = null; if (frame() >= R.length - 2) go(0); video.play(); } else video.pause(); });
for (const e of ["play", "pause", "ended"]) video.addEventListener(e, () => { $("play").textContent = video.paused ? "Play" : "Pause"; });
video.addEventListener("error", () => { $("empty").hidden = false; $("empty").textContent = "This browser can't play the video's format. The log below still works."; });
video.addEventListener("timeupdate", () => { if (frame() >= R.length - 1) video.pause(); });
video.addEventListener("seeked", () => draw());
video.addEventListener("loadeddata", () => draw());
addEventListener("resize", () => draw());
document.fonts.load("700 14px Overpass").then(() => draw());
// Draw with the frame that is on the screen, where the browser can say which it is.
if ("requestVideoFrameCallback" in video) {
  const step = (_, m) => { draw(Math.min(R.length - 1, Math.round(m.mediaTime * R.fps))); video.requestVideoFrameCallback(step); };
  video.requestVideoFrameCallback(step);
} else (function step() { if (!video.paused) draw(); requestAnimationFrame(step); })();
video.src = R.clip;
draw(0);
