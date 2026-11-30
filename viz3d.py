"""
viz3d.py - interactive 3D flood viewer (flood_3d.html) for flood_sim.py.

Writes one HTML file: terrain in 3D, water depth painted on it frame by frame,
communities as pins (green / orange / red), a rain chart you can click to jump
in time, play / pause, speed and height-exaggeration controls.

Open it in a web browser (double-click). It loads the three.js 3D library from
the internet the first time, so the computer needs to be online.
"""
from __future__ import annotations

import base64
import json
import math

import numpy as np

MAX_SIDE = 260   # longest side of the 3D grid (vertices); keeps the file small and smooth


def _b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def write_3d_html(path, frames, T, sea, towns, kk, dx, series, labels, forecast, title="", evac_depth=0.5, warn_depth=0.3):
    """frames: list of dicts with 'd' (depth, already subsampled by kk, NaN = dry), 't', 'rain', 'cum',
    'dmax', 'area', 'status'. T/sea: full-resolution terrain and sea mask. dx: full-res cell size (m)."""
    if len(frames) < 2:
        return None
    d0 = frames[0]["d"]
    k3 = max(1, int(math.ceil(max(d0.shape) / MAX_SIDE)))
    step = kk * k3
    Ts = np.nan_to_num(T[::step, ::step], nan=0.0).astype(np.float32)
    Ss = sea[::step, ::step].astype(np.uint8)
    ny, nx = Ts.shape
    depth = np.stack([np.nan_to_num(f["d"][::k3, ::k3][:ny, :nx], nan=0.0) for f in frames])
    depth_cm = np.clip(np.round(depth * 100), 0, 65535).astype(np.uint16)
    def pool(a, k):
        if k <= 1:
            return a
        py, px = (-a.shape[0]) % k, (-a.shape[1]) % k
        b = np.pad(a, ((0, py), (0, px)))
        return b.reshape(b.shape[0] // k, k, b.shape[1] // k, k).max(axis=(1, 3))
    cls = np.stack([pool(f["cls"], k3)[:ny, :nx] for f in frames]).astype(np.uint8) if "cls" in frames[0] else None
    pins = []
    for i, tw in enumerate(towns):
        pins.append({"name": tw.name, "r": tw.row / step, "c": tw.col / step, "rad": max(tw.radius / step, 1.0),
                     "pop": tw.population,
                     "st": "".join({"safe": "0", "WARNING": "1", "EVACUATE": "2"}[f["status"][i]] for f in frames)})
    th = [round(t / 3600, 3) for t in series["t"]]
    data = {
        "title": title, "nx": nx, "ny": ny, "cell_km": dx * step / 1000.0,
        "elev": _b64(Ts), "sea": _b64(Ss), "depth": _b64(depth_cm), "nf": len(frames),
        "cls": _b64(cls) if cls is not None else None,
        "labels": labels, "forecast": forecast,
        "info": [[round(f["rain"], 1), round(f["cum"]), round(f["dmax"], 2), round(f["area"], 2)] for f in frames],
        "ft": [round(f["t"] / 3600, 3) for f in frames],
        "rain_t": th, "rain": [round(r, 2) for r in series["rain"]],
        "towns": pins, "evac": evac_depth, "warn": warn_depth,
        "vmax": float(min(3.0, max(1.0, np.percentile(depth.max(axis=(1, 2)), 90)))),
    }
    html = TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False))
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>3D 淹水模擬 Flood simulation</title>
<link rel="icon" href="data:,">
<style>
  :root { --bg:#0f1720; --panel:rgba(16,24,34,.86); --ink:#e8eef5; --muted:#9fb0c3; --line:#2a3a4c; --accent:#5aa9ff; }
  * { box-sizing:border-box; }
  html,body { margin:0; height:100%; background:var(--bg); color:var(--ink);
    font:14px/1.4 -apple-system, "PingFang TC", "Noto Sans TC", "Microsoft JhengHei", system-ui, sans-serif; }
  #view { position:fixed; inset:0; }
  .panel { position:fixed; background:var(--panel); border:1px solid var(--line); border-radius:10px;
    padding:10px 12px; backdrop-filter:blur(6px); }
  #top { left:12px; top:12px; max-width:min(420px, calc(100vw - 24px)); }
  #top h1 { font-size:15px; margin:0 0 2px; font-weight:600; }
  #time { font-size:20px; font-weight:600; font-variant-numeric:tabular-nums; }
  .tag { display:inline-block; font-size:11px; padding:1px 7px; border-radius:99px; margin-left:6px; vertical-align:3px; }
  .tag.fc { background:#7a4a00; color:#ffd59a; } .tag.past { background:#22364a; color:#b9d3ee; }
  #stats { display:grid; grid-template-columns:auto auto; gap:2px 14px; margin-top:6px; color:var(--muted); font-size:12.5px; }
  #stats b { color:var(--ink); font-weight:600; font-variant-numeric:tabular-nums; }
  #evac { margin-top:6px; font-size:12.5px; }
  #legend { right:12px; top:12px; width:200px; font-size:12px; }
  .seg { display:flex; gap:4px; margin-bottom:8px; }
  .seg button { flex:1; padding:4px 6px; font-size:12px; background:#22364a; color:#cfe0f2; }
  .seg button.on { background:var(--accent); color:#04121f; }
  .sq { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:6px; vertical-align:-1px; }
  .bar { height:10px; border-radius:3px; background:linear-gradient(90deg,#d6ecff,#6fb2ea,#1f6fbf,#0b3a7a); margin:4px 0 2px; }
  .row { display:flex; justify-content:space-between; color:var(--muted); }
  .dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:5px; }
  #bottom { left:12px; right:12px; bottom:12px; display:flex; gap:12px; align-items:center; flex-wrap:wrap; }
  #chart { flex:1 1 360px; height:70px; min-width:240px; cursor:pointer; }
  button { background:var(--accent); color:#04121f; border:0; border-radius:8px; padding:7px 14px; font-weight:600; cursor:pointer; font-size:14px; }
  label { color:var(--muted); font-size:12px; display:flex; flex-direction:column; gap:2px; }
  input[type=range] { width:120px; }
  #slider { width:100%; flex-basis:100%; }
  #err { position:fixed; inset:0; display:none; place-items:center; text-align:center; padding:30px; color:var(--ink); }
  #hint { color:var(--muted); font-size:11.5px; margin-top:6px; }
  .lbl { position:absolute; transform:translate(-50%,-100%); font-size:12px; padding:1px 6px; border-radius:5px;
    background:rgba(255,255,255,.88); color:#13202c; white-space:nowrap; pointer-events:none; font-weight:600; }
  @media (max-width:700px){ #legend{display:none} }
</style>
<script type="importmap">
{ "imports": { "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
               "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/" } }
</script>
</head><body>
<div id="view"></div><div id="labels"></div>
<div id="top" class="panel">
  <h1 id="ttl">3D 淹水模擬 Flood simulation</h1>
  <div><span id="time">-</span><span id="tag" class="tag"></span></div>
  <div id="stats">
    <span>雨量 rain now</span><b id="s_rain">-</b>
    <span>累積雨量 total so far</span><b id="s_cum">-</b>
    <span>最大水深 deepest (off river)</span><b id="s_dmax">-</b>
    <span>淹水 ≥0.3 m area</span><b id="s_area">-</b>
  </div>
  <div id="evac"></div>
  <div id="hint">拖曳旋轉 drag to rotate · 右鍵平移 right-drag to pan · 滾輪縮放 scroll to zoom · 空白鍵 space = play · D = 危險區 danger view</div>
</div>
<div id="legend" class="panel">
  <div class="seg"><button id="m_depth" class="on">水深 depth</button><button id="m_danger">危險區 danger</button></div>
  <div id="lg_depth"><div>水深 water depth</div><div class="bar"></div>
  <div class="row"><span>0</span><span id="vmax"></span></div></div>
  <div id="lg_danger" style="display:none">
    <div><span class="sq" style="background:#8cc4ef"></span>淺水 shallow water</div>
    <div><span class="sq" style="background:#f5a623"></span>警戒 caution ≥ <span id="wd"></span> m</div>
    <div><span class="sq" style="background:#e03131"></span>危險 danger ≥ <span id="ed"></span> m or fast flow</div>
  </div>
  <div style="margin-top:8px;color:#9fb0c3">社區 communities</div>
  <div style="margin-top:8px"><span class="dot" style="background:#2e9d4a"></span>安全 safe</div>
  <div><span class="dot" style="background:#f08a00"></span>警戒 warning</div>
  <div><span class="dot" style="background:#e03131"></span>撤離 evacuate</div>
</div>
<div id="bottom" class="panel">
  <button id="play">▶ Play</button>
  <label>速度 speed<input id="speed" type="range" min="1" max="30" value="8"></label>
  <label><span>高度誇張 height ×<span id="exv"></span></span><input id="exag" type="range" min="1" max="10" step="0.5" value="2"></label>
  <canvas id="chart"></canvas>
  <input id="slider" type="range" min="0" value="0">
</div>
<div id="err"><div><h2>3D view could not start</h2><p id="errmsg"></p>
<p>This page loads the free three.js library from the internet. Check that you are online, then reload.</p></div></div>
<script>window.FLOOD = __DATA__;</script>
<script type="module">
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
const D = window.FLOOD;
const dec = (b64, T) => { const s = atob(b64), u = new Uint8Array(s.length); for (let i=0;i<s.length;i++) u[i]=s.charCodeAt(i); return new T(u.buffer); };
const elev = dec(D.elev, Float32Array), sea = dec(D.sea, Uint8Array), depth = dec(D.depth, Uint16Array);
const cls = D.cls ? dec(D.cls, Uint8Array) : null;
const nx = D.nx, ny = D.ny, N = nx*ny, ck = D.cell_km;
let mode = "depth";
if (D.title) document.getElementById("ttl").textContent = D.title;
document.getElementById("vmax").textContent = D.vmax.toFixed(1) + " m+";

// ---------- scene ----------
const view = document.getElementById("view");
const renderer = new THREE.WebGLRenderer({ antialias:true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.setSize(innerWidth, innerHeight);
view.appendChild(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x0f1720);
const W = (nx-1)*ck, H = (ny-1)*ck, span = Math.max(W,H);
scene.fog = new THREE.Fog(0x0f1720, span*1.6, span*4);
const camera = new THREE.PerspectiveCamera(45, innerWidth/innerHeight, span/1000, span*20);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.maxPolarAngle = Math.PI*0.495;
scene.add(new THREE.HemisphereLight(0xdfefff, 0x334433, 1.0));
const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(-span, span*1.2, -span*0.6); scene.add(sun);

// ---------- terrain ----------
const geo = new THREE.PlaneGeometry(W, H, nx-1, ny-1); geo.rotateX(-Math.PI/2);   // row 0 = north = -z
const pos = geo.attributes.position, col = new Float32Array(N*3);
geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
let emin = Infinity, emax = -Infinity;
for (let i=0;i<N;i++) if (!sea[i]) { emin = Math.min(emin, elev[i]); emax = Math.max(emax, elev[i]); }
if (!isFinite(emin)) { emin = 0; emax = 1; }
const base = new Float32Array(N*3);
const stops = [[0,[0.42,0.62,0.36]],[0.25,[0.62,0.70,0.40]],[0.5,[0.66,0.56,0.38]],[0.8,[0.55,0.46,0.38]],[1,[0.93,0.93,0.92]]];
for (let i=0;i<N;i++) {
  let c;
  if (sea[i]) c = [0.30,0.50,0.70];
  else { const u = (elev[i]-emin)/Math.max(emax-emin,1);
    let k=0; while (k<stops.length-2 && u>stops[k+1][0]) k++;
    const [u0,c0]=stops[k],[u1,c1]=stops[k+1], f=Math.min(1,Math.max(0,(u-u0)/(u1-u0)));
    c = [0,1,2].map(j=>c0[j]+(c1[j]-c0[j])*f); }
  base.set(c, i*3);
}
const mat = new THREE.MeshLambertMaterial({ vertexColors:true });
const mesh = new THREE.Mesh(geo, mat); scene.add(mesh);
let exag = 2;
function setHeights() {
  for (let i=0;i<N;i++) pos.setY(i, sea[i] ? 0 : Math.max(elev[i],0)/1000*exag);
  pos.needsUpdate = true; geo.computeVertexNormals(); placePins();
}
// water colour ramp
const ramp = [[0,[0.84,0.93,1.0]],[0.33,[0.44,0.70,0.92]],[0.66,[0.12,0.44,0.75]],[1,[0.04,0.23,0.48]]];
function waterColor(d) { const u=Math.min(d/D.vmax,1); let k=0; while(k<ramp.length-2&&u>ramp[k+1][0])k++;
  const [u0,c0]=ramp[k],[u1,c1]=ramp[k+1],f=(u-u0)/(u1-u0); return [0,1,2].map(j=>c0[j]+(c1[j]-c0[j])*f); }
const DANGER = [null, [0.55,0.77,0.94], [0.96,0.65,0.14], [0.88,0.19,0.19]];
function paint(fi) {
  const off = fi*N;
  if (mode === "danger" && cls) {
    for (let i=0;i<N;i++) {
      const k = sea[i] ? 0 : cls[off+i];
      if (k) { const c = DANGER[k], a = k === 1 ? 0.6 : 0.9;
        for (let j=0;j<3;j++) col[i*3+j] = base[i*3+j]*(1-a) + c[j]*a; }
      else { col[i*3]=base[i*3]; col[i*3+1]=base[i*3+1]; col[i*3+2]=base[i*3+2]; }
    }
    geo.attributes.color.needsUpdate = true; return;
  }
  for (let i=0;i<N;i++) {
    const d = depth[off+i]/100;
    if (d >= 0.03 && !sea[i]) { const w = waterColor(d), a = Math.min(1, 0.55 + d*0.6);
      for (let j=0;j<3;j++) col[i*3+j] = base[i*3+j]*(1-a) + w[j]*a; }
    else { col[i*3]=base[i*3]; col[i*3+1]=base[i*3+1]; col[i*3+2]=base[i*3+2]; }
  }
  geo.attributes.color.needsUpdate = true;
}

// ---------- community pins ----------
const STC = [0x2e9d4a, 0xf08a00, 0xe03131];
const labels = document.getElementById("labels");
const pins = D.towns.map(t => {
  const g = new THREE.Group();
  const stick = new THREE.Mesh(new THREE.CylinderGeometry(span/900, span/900, span/40, 8), new THREE.MeshBasicMaterial({color:0xffffff}));
  const head = new THREE.Mesh(new THREE.SphereGeometry(span/180, 16, 12), new THREE.MeshBasicMaterial({color:STC[0]}));
  const ring = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({color:STC[0]}));
  stick.position.y = span/80; head.position.y = span/40;
  g.add(stick, head); scene.add(g, ring);
  const el = document.createElement("div"); el.className = "lbl"; el.textContent = t.name; labels.appendChild(el);
  return { t, g, head, ring, el };
});
function heightAt(r, c) { const i = Math.min(ny-1, Math.max(0, Math.round(r))), j = Math.min(nx-1, Math.max(0, Math.round(c)));
  return pos.getY(i*nx + j); }
function heightBilinear(r, c) {
  r = Math.min(ny-1, Math.max(0, r)); c = Math.min(nx-1, Math.max(0, c));
  const i0 = Math.floor(r), j0 = Math.floor(c), i1 = Math.min(ny-1, i0+1), j1 = Math.min(nx-1, j0+1), a = r-i0, b = c-j0;
  const y = k => pos.getY(k);
  return y(i0*nx+j0)*(1-a)*(1-b) + y(i0*nx+j1)*(1-a)*b + y(i1*nx+j0)*a*(1-b) + y(i1*nx+j1)*a*b; }
function placePins() { for (const p of pins) {
  p.g.position.set(-W/2 + p.t.c*ck, heightAt(p.t.r, p.t.c) + span/2000, -H/2 + p.t.r*ck);
  const pts = [];
  for (let k=0;k<96;k++) { const a = k/96*Math.PI*2, r = p.t.r + Math.sin(a)*p.t.rad, c = p.t.c + Math.cos(a)*p.t.rad;
    pts.push(new THREE.Vector3(-W/2 + c*ck, heightBilinear(r, c) + span/700, -H/2 + r*ck)); }
  p.ring.geometry.dispose();
  p.ring.geometry = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts, true), 192, span/450, 6, true); } }

// ---------- camera ----------
if (H > 1.6*W) {        // long north–south strip: look at it from the east so it fills the wide screen
  camera.position.set(W/2 + span*0.62, span*0.42, H*0.10);
} else if (W > 1.6*H) { // long east–west strip: look from the south
  camera.position.set(-W*0.10, span*0.42, H/2 + span*0.62);
} else {
  camera.position.set(-span*0.35, span*0.75, H/2 + span*0.55);
}
controls.target.set(0, 0, 0); controls.update();

// ---------- UI ----------
const slider = document.getElementById("slider"); slider.max = D.nf-1;
const $ = id => document.getElementById(id);
let fi = 0, playing = false, acc = 0;
function show(i) {
  fi = i; slider.value = i; paint(i);
  $("time").textContent = D.labels[i];
  const tag = $("tag");
  if (D.forecast[i] === null) { tag.style.display = "none"; } else {
    tag.style.display = ""; tag.className = "tag " + (D.forecast[i] ? "fc" : "past");
    tag.textContent = D.forecast[i] ? "預報 forecast" : "過去 past"; }
  const [r, c, dm, ar] = D.info[i];
  $("s_rain").textContent = r.toFixed(1) + " mm/h"; $("s_cum").textContent = c + " mm";
  $("s_dmax").textContent = dm.toFixed(2) + " m"; $("s_area").textContent = ar.toFixed(2) + " km²";
  const ev = [], wn = [];
  for (const p of pins) { const s = +p.t.st[i]; p.head.material.color.setHex(STC[s]); p.ring.material.color.setHex(STC[s]);
    if (s === 2) ev.push(p.t.name); else if (s === 1) wn.push(p.t.name); }
  $("evac").innerHTML = D.towns.length ? (`<span style="color:#ff8a8a">撤離 evacuate:</span> ${ev.join("、") || "-"}` +
     (wn.length ? `<br><span style="color:#ffc069">警戒 warning:</span> ${wn.join("、")}` : "")) : "";
  drawChart();
}
slider.oninput = () => show(+slider.value);
$("play").onclick = () => { playing = !playing; $("play").textContent = playing ? "❚❚ Pause" : "▶ Play"; if (playing && fi >= D.nf-1) show(0); };
addEventListener("keydown", e => { if (e.code === "Space") { e.preventDefault(); $("play").click(); }
  if (e.code === "ArrowRight") show(Math.min(D.nf-1, fi+1)); if (e.code === "ArrowLeft") show(Math.max(0, fi-1)); });
$("exag").oninput = () => { exag = +$("exag").value; $("exv").textContent = exag; setHeights(); };
$("exv").textContent = exag;
$("wd").textContent = D.warn; $("ed").textContent = D.evac;
function setMode(m) { mode = m; $("m_depth").classList.toggle("on", m==="depth"); $("m_danger").classList.toggle("on", m==="danger");
  $("lg_depth").style.display = m==="depth" ? "" : "none"; $("lg_danger").style.display = m==="danger" ? "" : "none"; show(fi); }
$("m_depth").onclick = () => setMode("depth"); $("m_danger").onclick = () => setMode("danger");
if (!cls) $("m_danger").style.display = "none";
addEventListener("keydown", e => { if (e.key === "d" || e.key === "D") setMode(mode === "depth" ? "danger" : "depth"); });

// rain chart
const cv = $("chart"), cx = cv.getContext("2d");
const rt = D.rain_t, rv = D.rain, tmax = Math.max(rt[rt.length-1] || 1, D.ft[D.ft.length-1]), rmax = Math.max(1, ...rv);
function drawChart() {
  const w = cv.clientWidth, h = cv.clientHeight, dpr = devicePixelRatio || 1;
  if (cv.width !== w*dpr) { cv.width = w*dpr; cv.height = h*dpr; }
  cx.setTransform(dpr,0,0,dpr,0,0); cx.clearRect(0,0,w,h);
  const X = t => 30 + (w-36) * t / tmax, Y = v => h-14 - (h-22) * v / rmax;
  const fcStart = D.forecast.indexOf(true);
  if (fcStart > 0) { cx.fillStyle = "rgba(255,170,60,.12)"; cx.fillRect(X(D.ft[fcStart]), 4, w, h-18); }
  cx.fillStyle = "#4a8fd0"; const bw = Math.max(1, (w-36) * ((rt[1]-rt[0])||0.1) / tmax);
  for (let i=0;i<rt.length;i++) { const y = Y(rv[i]); cx.fillRect(X(rt[i]), y, bw, h-14-y); }
  cx.fillStyle = "#9fb0c3"; cx.font = "10px system-ui"; cx.fillText(rmax.toFixed(0)+" mm/h", 0, 12); cx.fillText("0", 18, h-14);
  for (let t=0; t<=tmax; t += tmax > 72 ? 24 : (tmax > 24 ? 12 : 6)) cx.fillText(t+"h", X(t)-6, h-2);
  const x = X(D.ft[fi]); cx.strokeStyle = "#fff"; cx.lineWidth = 2; cx.beginPath(); cx.moveTo(x, 2); cx.lineTo(x, h-14); cx.stroke();
}
cv.onclick = e => { const r = cv.getBoundingClientRect(), t = (e.clientX - r.left - 30) / (r.width-36) * tmax;
  let best = 0; for (let i=0;i<D.nf;i++) if (Math.abs(D.ft[i]-t) < Math.abs(D.ft[best]-t)) best = i; show(best); };

// ---------- loop ----------
addEventListener("resize", () => { camera.aspect = innerWidth/innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight); drawChart(); });
const v = new THREE.Vector3(); let last = performance.now();
function loop(now) {
  const dt = (now - last) / 1000; last = now;
  if (playing) { acc += dt * +$("speed").value; while (acc >= 1) { acc -= 1;
      if (fi < D.nf-1) show(fi+1); else { playing = false; $("play").textContent = "▶ Play"; break; } } }
  controls.update(); renderer.render(scene, camera);
  for (const p of pins) { v.copy(p.g.position); v.y += span/36; v.project(camera);
    const vis = v.z < 1 && Math.abs(v.x) < 1.1 && Math.abs(v.y) < 1.1;
    p.el.style.display = vis ? "" : "none";
    if (vis) { p.el.style.left = ((v.x+1)/2*innerWidth) + "px"; p.el.style.top = ((1-v.y)/2*innerHeight) + "px"; } }
  requestAnimationFrame(loop);
}
setHeights(); show(0); requestAnimationFrame(loop);
</script>
<script>
setTimeout(() => { if (!document.querySelector("#view canvas")) { document.getElementById("err").style.display = "grid";
  document.getElementById("errmsg").textContent = "The 3D library did not load."; } }, 8000);
</script>
</body></html>
"""
