"""RS3 / Slide3-style 3D Solid Geological Block Model with Date Animation, Rain & Slope Failure."""

from __future__ import annotations

import json
from typing import List, Optional

import numpy as np


def build_geotech_block_3d_html(
    elev_grid: np.ndarray,
    disp_frames: List[np.ndarray],
    frame_labels: List[str],
    rain_mm: float = 0.0,
    temp_c: float = 26.0,
    show_rain_controls: bool = False,
    title: str = "3D Solid Block Displacement & Slip-Surface Model",
    height_px: int = 620,
) -> str:
    """Build a Three.js WebGL RS3/Slide3-style 3D solid block model.

    Features:
    - Solid terrain mesh with 4 vertical side-wall skirts down to a flat base.
    - Smooth scientific color ramp (Blue -> Cyan -> Green -> Yellow -> Orange -> Red).
    - 3D slip-surface wireframe arcs over the peak displacement zone.
    - Multi-date animation Play/Pause + date scrubber across selected Date A -> Date B.
    - Animated 3D rain streaks scaled by `rain_mm` and thermal atmosphere by `temp_c`.
    - Interactive rockfall fragmentation & ground-impact simulation.
    """
    elev_min = float(elev_grid.min())
    elev_max = float(elev_grid.max())
    cmax = float(max(max(float(g.max()) for g in disp_frames), 0.25))

    elev_json = json.dumps(np.round(elev_grid, 2).tolist())
    frames_json = json.dumps([np.round(g, 3).tolist() for g in disp_frames])
    labels_json = json.dumps(frame_labels)

    return f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
  html, body {{
    margin: 0; padding: 0; width: 100%; height: {height_px}px;
    overflow: hidden; background: #070D19;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #E2E8F0;
  }}
  #wrap {{
    position: relative; width: 100%; height: 100%;
    border-radius: 12px; overflow: hidden;
    border: 1px solid rgba(66, 198, 217, 0.25);
  }}
  #canvas-box {{ width: 100%; height: 100%; cursor: grab; }}
  #canvas-box:active {{ cursor: grabbing; }}
  .hud-top {{
    position: absolute; top: 12px; left: 12px; right: 12px;
    display: flex; justify-content: space-between; align-items: flex-start;
    pointer-events: none; z-index: 10; gap: 8px; flex-wrap: wrap;
  }}
  .hud-group {{ display: flex; gap: 7px; flex-wrap: wrap; pointer-events: auto; }}
  .btn {{
    background: rgba(17, 28, 46, 0.88); color: #E2E8F0;
    border: 1px solid rgba(66, 198, 217, 0.35); border-radius: 8px;
    padding: 6px 11px; font-size: 12px; font-weight: 600; cursor: pointer;
    backdrop-filter: blur(6px); transition: all 0.15s ease;
  }}
  .btn:hover {{ background: rgba(37, 137, 216, 0.4); border-color: #42C6D9; }}
  .btn.active {{ background: rgba(37, 137, 216, 0.65); border-color: #42C6D9; color: #FFF; }}
  .btn.danger {{ border-color: rgba(215, 71, 71, 0.7); color: #FCA5A5; }}
  .btn.danger:hover {{ background: rgba(215, 71, 71, 0.4); color: #FFF; }}
  .badge {{
    pointer-events: auto;
    background: rgba(214, 168, 79, 0.18); border: 1px solid rgba(214, 168, 79, 0.6);
    color: #FCD34D; font-family: monospace; font-size: 11px; font-weight: 600;
    padding: 5px 10px; border-radius: 6px;
  }}
  .legend-bar {{
    position: absolute; right: 14px; top: 58px; width: 68px;
    background: rgba(11, 18, 32, 0.85); border: 1px solid rgba(255,255,255,0.12);
    border-radius: 8px; padding: 8px; z-index: 10; text-align: center;
    font-size: 10.5px; pointer-events: none;
  }}
  .grad-strip {{
    width: 16px; height: 150px; margin: 6px auto; border-radius: 4px;
    background: linear-gradient(to top, #0A2463, #1E6FD9, #42C6D9, #28A66A, #E9BB43, #ED8735, #D74747);
  }}
  .hud-bottom {{
    position: absolute; bottom: 12px; left: 12px; right: 12px;
    display: flex; justify-content: space-between; align-items: center;
    background: rgba(11, 18, 32, 0.86); border: 1px solid rgba(255,255,255,0.1);
    border-radius: 10px; padding: 8px 14px; z-index: 10; gap: 12px;
  }}
  .scrubber {{ flex: 1; accent-color: #42C6D9; cursor: pointer; }}
  .mono {{ font-family: monospace; font-size: 11.5px; color: #42C6D9; white-space: nowrap; }}
</style>
</head>
<body>
<div id="wrap">
  <div class="hud-top">
    <div class="hud-group">
      <button id="btn-play" class="btn active" onclick="togglePlay()">⏸ Pause</button>
      <button class="btn" onclick="toggleWire()">🕸️ Mesh</button>
      <button class="btn" onclick="toggleSlip()">⭕ Slip Arcs</button>
      <button class="btn" onclick="resetCam()">🎥 Reset</button>
      <button class="btn danger" onclick="triggerFailure()">🚨 Simulate Failure</button>
    </div>
    <div class="badge">{title} · SIMULATED</div>
  </div>

  <div class="legend-bar">
    <div style="font-weight:600;color:#CBD5E1;">Disp (cm)</div>
    <div style="color:#FCA5A5;margin-top:2px;">{cmax:.2f}</div>
    <div class="grad-strip"></div>
    <div style="color:#93C5FD;">0.00</div>
    <div style="margin-top:6px;color:#94A3B8;font-size:9.5px;">🌧️ {rain_mm:.0f} mm<br>🌡️ {temp_c:.1f}°C</div>
  </div>

  <div class="hud-bottom">
    <span class="mono" id="lbl-date">{frame_labels[-1]}</span>
    <input id="scrubber" class="scrubber" type="range" min="0" max="{max(0, len(frame_labels)-1)}" value="{max(0, len(frame_labels)-1)}" oninput="onScrub(this.value)" />
    <span class="mono">Left: Orbit · Right: Pan · Scroll: Zoom</span>
  </div>

  <div id="canvas-box"></div>
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
const ELEV = {elev_json};
const FRAMES = {frames_json};
const LABELS = {labels_json};
const E_MIN = {elev_min:.2f};
const E_MAX = {elev_max:.2f};
const C_MAX = {cmax:.3f};
const RAIN_MM = {rain_mm:.1f};
const TEMP_C = {temp_c:.1f};

let scene, camera, renderer, topMesh, wireMesh, slipGroup, rainPts;
let fragList = [], impactRings = [], isFailing = false, failProg = 0;
let isPlaying = FRAMES.length > 1, frameIdx = FRAMES.length - 1, frameTick = 0;
let showWire = false, showSlip = true;
let sph = {{ r: 145, theta: Math.PI * 0.28, phi: Math.PI * 0.32 }};
let lookAtPt = new THREE.Vector3(0, 6, 0);
let isDown = false, btn = 0, px = 0, py = 0;

function dispToColor(val) {{
  const t = Math.max(0, Math.min(1, val / C_MAX));
  const c = new THREE.Color();
  if (t < 0.2) c.setRGB(0.04 + t*0.4, 0.14 + t*1.4, 0.39 + t*2.2);
  else if (t < 0.4) c.setRGB(0.12 + (t-0.2)*0.7, 0.43 + (t-0.2)*1.7, 0.85);
  else if (t < 0.6) c.setRGB(0.16, 0.65 + (t-0.4)*0.5, 0.42 + (0.6-t)*1.8);
  else if (t < 0.8) c.setRGB(0.91, 0.73 - (t-0.6)*0.8, 0.26);
  else c.setRGB(0.84 + (t-0.8)*0.5, 0.53 - (t-0.8)*1.8, 0.20);
  return c;
}}

function init() {{
  const box = document.getElementById('canvas-box');
  const w = box.clientWidth || 800, h = box.clientHeight || {height_px};
  scene = new THREE.Scene();

  // Subtle thermal sky tint
  const warm = Math.max(0, Math.min(1, (TEMP_C - 15) / 25));
  scene.background = new THREE.Color().setRGB(0.03 + warm*0.03, 0.05, 0.10 - warm*0.02);
  scene.fog = new THREE.FogExp2(scene.background.getHex(), 0.0032);

  camera = new THREE.PerspectiveCamera(42, w / h, 0.5, 1000);
  updCam();

  renderer = new THREE.WebGLRenderer({{ antialias: true }});
  renderer.setSize(w, h);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  box.appendChild(renderer.domElement);

  scene.add(new THREE.AmbientLight(0xffffff, 0.62));
  const sun = new THREE.DirectionalLight(0xfff8e7, 1.15);
  sun.position.set(80, 130, 70);
  scene.add(sun);
  const fill = new THREE.DirectionalLight(0x42C6D9, 0.4);
  fill.position.set(-70, 50, -60);
  scene.add(fill);

  buildSolidBlock();
  buildSlipArcs();
  buildRain();
  buildFragments();
  applyFrame(frameIdx);

  box.addEventListener('mousedown', e => {{ isDown = true; btn = e.button; px = e.clientX; py = e.clientY; }});
  window.addEventListener('mouseup', () => isDown = false);
  box.addEventListener('mousemove', e => {{
    if (!isDown) return;
    const dx = e.clientX - px, dy = e.clientY - py;
    px = e.clientX; py = e.clientY;
    if (btn === 0) {{
      sph.theta -= dx * 0.008;
      sph.phi = Math.max(0.12, Math.min(Math.PI/2 - 0.05, sph.phi - dy * 0.008));
    }} else if (btn === 2) {{
      const right = new THREE.Vector3();
      camera.getWorldDirection(right);
      right.cross(camera.up).normalize();
      lookAtPt.addScaledVector(right, -dx * 0.1);
      lookAtPt.y += dy * 0.1;
    }}
    updCam();
  }});
  box.addEventListener('wheel', e => {{
    e.preventDefault();
    sph.r = Math.max(45, Math.min(260, sph.r + e.deltaY * 0.08));
    updCam();
  }}, {{ passive: false }});
  box.addEventListener('contextmenu', e => e.preventDefault());
  window.addEventListener('resize', () => {{
    const nw = box.clientWidth, nh = box.clientHeight;
    camera.aspect = nw / nh; camera.updateProjectionMatrix(); renderer.setSize(nw, nh);
  }});

  animate();
}}

function updCam() {{
  camera.position.x = lookAtPt.x + sph.r * Math.sin(sph.phi) * Math.sin(sph.theta);
  camera.position.y = lookAtPt.y + sph.r * Math.cos(sph.phi);
  camera.position.z = lookAtPt.z + sph.r * Math.sin(sph.phi) * Math.cos(sph.theta);
  camera.lookAt(lookAtPt);
}}

function normY(r, c) {{
  const span = Math.max(E_MAX - E_MIN, 1.0);
  return 6.0 + ((ELEV[r][c] - E_MIN) / span) * 28.0;
}}

function buildSolidBlock() {{
  const rows = ELEV.length, cols = ELEV[0].length;
  const size = 110;
  const geom = new THREE.PlaneGeometry(size, size, cols - 1, rows - 1);
  geom.rotateX(-Math.PI / 2);

  const pos = geom.attributes.position;
  const colors = new Float32Array(pos.count * 3);
  for (let r = 0; r < rows; r++) {{
    for (let c = 0; c < cols; c++) {{
      pos.setY(r * cols + c, normY(r, c));
    }}
  }}
  geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geom.computeVertexNormals();

  const mat = new THREE.MeshStandardMaterial({{
    vertexColors: true,
    roughness: RAIN_MM > 40 ? 0.38 : 0.78,
    metalness: RAIN_MM > 40 ? 0.15 : 0.05,
    flatShading: false
  }});
  topMesh = new THREE.Mesh(geom, mat);
  scene.add(topMesh);

  wireMesh = new THREE.Mesh(
    geom.clone(),
    new THREE.MeshBasicMaterial({{ color: 0x42C6D9, wireframe: true, transparent: true, opacity: 0.18 }})
  );
  wireMesh.position.y += 0.08;
  wireMesh.visible = showWire;
  scene.add(wireMesh);

  // Build 4 solid geological side skirts down to y = -10
  const baseY = -10.0;
  const skirtMat = new THREE.MeshStandardMaterial({{ color: 0x1E293B, roughness: 0.9, side: THREE.DoubleSide }});
  const half = size / 2;

  function makeEdgeWall(getPt) {{
    const len = rows;
    const verts = [];
    for (let i = 0; i < len - 1; i++) {{
      const p0 = getPt(i), p1 = getPt(i + 1);
      verts.push(p0.x, p0.y, p0.z,  p1.x, p1.y, p1.z,  p0.x, baseY, p0.z);
      verts.push(p1.x, p1.y, p1.z,  p1.x, baseY, p1.z,  p0.x, baseY, p0.z);
    }}
    const wg = new THREE.BufferGeometry();
    wg.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
    wg.computeVertexNormals();
    scene.add(new THREE.Mesh(wg, skirtMat));
  }}
  makeEdgeWall(i => ({{ x: -half + (i/(cols-1))*size, y: normY(0, i), z: -half }}));
  makeEdgeWall(i => ({{ x: -half + (i/(cols-1))*size, y: normY(rows-1, i), z: half }}));
  makeEdgeWall(i => ({{ x: -half, y: normY(i, 0), z: -half + (i/(rows-1))*size }}));
  makeEdgeWall(i => ({{ x: half, y: normY(i, cols-1), z: -half + (i/(rows-1))*size }}));
}}

function buildSlipArcs() {{
  slipGroup = new THREE.Group();
  // Find peak displacement cell to center slip-surface wireframe arcs
  const lastF = FRAMES[FRAMES.length - 1];
  let bestR = 30, bestC = 30, bestV = -1;
  for (let r = 0; r < lastF.length; r++) {{
    for (let c = 0; c < lastF[0].length; c++) {{
      if (lastF[r][c] > bestV) {{ bestV = lastF[r][c]; bestR = r; bestC = c; }}
    }}
  }}
  const cx = -55 + (bestC / (lastF[0].length - 1)) * 110;
  const cz = -55 + (bestR / (lastF.length - 1)) * 110;
  const cy = normY(bestR, bestC);

  for (let k = 0; k < 7; k++) {{
    const radius = 8 + k * 2.5;
    const pts = [];
    for (let a = 0; a <= 24; a++) {{
      const ang = -Math.PI * 0.1 + (a / 24) * Math.PI * 1.2;
      pts.push(new THREE.Vector3(cx + Math.cos(ang)*radius, cy - Math.sin(ang)*5.5 + 3.5, cz + (k-3)*3.2));
    }}
    const lg = new THREE.BufferGeometry().setFromPoints(pts);
    slipGroup.add(new THREE.Line(lg, new THREE.LineBasicMaterial({{ color: 0xF59E0B, transparent: true, opacity: 0.78 }})));
  }}
  scene.add(slipGroup);
}}

function buildRain() {{
  const count = Math.min(1800, Math.floor(RAIN_MM * 8));
  if (count <= 0) return;
  const geom = new THREE.BufferGeometry();
  const pos = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {{
    pos[i*3] = (Math.random() - 0.5) * 120;
    pos[i*3+1] = Math.random() * 75;
    pos[i*3+2] = (Math.random() - 0.5) * 120;
  }}
  geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  rainPts = new THREE.Points(geom, new THREE.PointsMaterial({{
    color: 0x60A5FA, size: 0.85, transparent: true, opacity: 0.65
  }}));
  scene.add(rainPts);
}}

function buildFragments() {{
  const fg = new THREE.DodecahedronGeometry(1.0, 0);
  for (let i = 0; i < 45; i++) {{
    const m = new THREE.Mesh(fg, new THREE.MeshStandardMaterial({{ color: i%2===0?0xEF4444:0xD97706, flatShading: true }}));
    m.visible = false;
    scene.add(m);
    fragList.push({{ m, v: new THREE.Vector3(), b: 0, s: false }});
  }}
}}

function applyFrame(idx) {{
  const grid = FRAMES[idx];
  const rows = grid.length, cols = grid[0].length;
  const colAttr = topMesh.geometry.attributes.color;
  for (let r = 0; r < rows; r++) {{
    for (let c = 0; c < cols; c++) {{
      const col = dispToColor(grid[r][c]);
      colAttr.setXYZ(r * cols + c, col.r, col.g, col.b);
    }}
  }}
  colAttr.needsUpdate = true;
  document.getElementById('lbl-date').textContent = LABELS[idx];
  document.getElementById('scrubber').value = idx;
}}

function togglePlay() {{
  isPlaying = !isPlaying;
  document.getElementById('btn-play').textContent = isPlaying ? '⏸ Pause' : '▶ Play';
  document.getElementById('btn-play').classList.toggle('active', isPlaying);
}}
function toggleWire() {{ showWire = !showWire; wireMesh.visible = showWire; }}
function toggleSlip() {{ showSlip = !showSlip; slipGroup.visible = showSlip; }}
function resetCam() {{ sph = {{ r: 145, theta: Math.PI * 0.28, phi: Math.PI * 0.32 }}; lookAtPt.set(0,6,0); updCam(); }}
function onScrub(v) {{ isPlaying = false; document.getElementById('btn-play').textContent = '▶ Play'; frameIdx = parseInt(v); applyFrame(frameIdx); }}
function triggerFailure() {{
  isFailing = true; failProg = 0;
  fragList.forEach(f => {{
    f.m.visible = true; f.b = 0; f.s = false;
    f.m.position.set(15 + (Math.random()-0.5)*14, 32 + Math.random()*6, 15 + (Math.random()-0.5)*14);
    f.v.set(-0.2 - Math.random()*0.15, 0.05, -0.2 - Math.random()*0.15);
  }});
}}

function animate() {{
  requestAnimationFrame(animate);
  if (isPlaying && FRAMES.length > 1) {{
    frameTick++;
    if (frameTick % 28 === 0) {{
      frameIdx = (frameIdx + 1) % FRAMES.length;
      applyFrame(frameIdx);
    }}
  }}
  if (rainPts) {{
    const p = rainPts.geometry.attributes.position.array;
    const fallSpeed = 0.8 + Math.min(1.6, RAIN_MM / 120);
    for (let i = 1; i < p.length; i += 3) {{
      p[i] -= fallSpeed;
      if (p[i] < 0) p[i] = 75;
    }}
    rainPts.geometry.attributes.position.needsUpdate = true;
  }}
  if (isFailing) {{
    failProg += 0.01;
    fragList.forEach(f => {{
      if (f.s) return;
      f.v.y -= 0.015;
      f.m.position.add(f.v);
      f.m.rotation.x += 0.08; f.m.rotation.z += 0.06;
      if (f.m.position.y <= 8) {{
        f.m.position.y = 8;
        f.b++;
        f.v.y = Math.abs(f.v.y) * 0.35;
        f.v.x *= 0.75; f.v.z *= 0.75;
        if (f.b >= 3) f.s = true;
      }}
    }});
    if (failProg > 2.0) isFailing = false;
  }}
  renderer.render(scene, camera);
}}

window.addEventListener('DOMContentLoaded', init);
</script>
</body>
</html>
"""
