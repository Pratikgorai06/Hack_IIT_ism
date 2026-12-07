"""Three.js (WebGL) 3D Digital Elevation Model (DEM) & Slope Failure Simulation Engine."""

from __future__ import annotations

import json
import numpy as np


def build_threejs_dem_html(
    elev_grid: np.ndarray,
    disp_grid: np.ndarray,
    date_label: str,
    height_px: int = 580,
) -> str:
    """Build a self-contained Three.js WebGL DEM + slope failure simulation HTML component."""
    # Normalize 60x60 elevation & displacement for WebGL world space (-70..70)
    elev_min = float(elev_grid.min())
    elev_max = float(elev_grid.max())
    disp_max = float(max(disp_grid.max(), 0.1))

    elev_payload = json.dumps(np.round(elev_grid, 2).tolist())
    disp_payload = json.dumps(np.round(disp_grid, 3).tolist())

    return f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
  html, body {{
    margin: 0;
    padding: 0;
    width: 100%;
    height: {height_px}px;
    overflow: hidden;
    background: #060913;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #E2E8F0;
  }}
  #dem-wrapper {{
    position: relative;
    width: 100%;
    height: 100%;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid rgba(66, 198, 217, 0.25);
  }}
  #dem-three-canvas {{
    width: 100%;
    height: 100%;
    cursor: grab;
  }}
  #dem-three-canvas:active {{
    cursor: grabbing;
  }}
  .hud-top-left {{
    position: absolute;
    top: 12px;
    left: 12px;
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    z-index: 10;
  }}
  .hud-btn {{
    background: rgba(17, 28, 46, 0.88);
    color: #E2E8F0;
    border: 1px solid rgba(66, 198, 217, 0.35);
    border-radius: 8px;
    padding: 7px 12px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    backdrop-filter: blur(6px);
    transition: all 0.18s ease;
  }}
  .hud-btn:hover {{
    border-color: #42C6D9;
    background: rgba(37, 137, 216, 0.35);
  }}
  .hud-btn.danger {{
    border-color: rgba(215, 71, 71, 0.65);
    color: #FCA5A5;
  }}
  .hud-btn.danger:hover {{
    background: rgba(215, 71, 71, 0.35);
    color: #FFFFFF;
  }}
  .hud-btn.active {{
    background: rgba(37, 137, 216, 0.55);
    border-color: #42C6D9;
    color: #FFFFFF;
  }}
  .hud-badge {{
    position: absolute;
    top: 12px;
    right: 12px;
    background: rgba(214, 168, 79, 0.18);
    border: 1px solid rgba(214, 168, 79, 0.6);
    color: #FCD34D;
    font-family: monospace;
    font-size: 11px;
    font-weight: 600;
    padding: 5px 10px;
    border-radius: 6px;
    z-index: 10;
  }}
  .hud-controls-hint {{
    position: absolute;
    bottom: 12px;
    left: 12px;
    background: rgba(11, 18, 32, 0.82);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 11px;
    color: #94A3B8;
    z-index: 10;
    pointer-events: none;
  }}
  #dem-toast {{
    position: absolute;
    bottom: 12px;
    right: 12px;
    background: rgba(17, 28, 46, 0.94);
    border: 1px solid #42C6D9;
    color: #FFFFFF;
    padding: 8px 14px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 500;
    opacity: 0;
    transition: opacity 0.25s ease;
    z-index: 20;
    pointer-events: none;
  }}
</style>
</head>
<body>
<div id="dem-wrapper">
  <div class="hud-top-left">
    <button id="btn-mode-bench" class="hud-btn active" onclick="switchDemMode('bench')">⛏️ Stepped Bench &amp; Runout</button>
    <button id="btn-mode-grid" class="hud-btn" onclick="switchDemMode('grid')">🛰️ Sindri 60×60 Grid ({date_label})</button>
    <button class="hud-btn" onclick="demAction('toggle-wireframe')">🕸️ Wireframe</button>
    <button class="hud-btn" onclick="demAction('toggle-heatmap')">🌡️ Risk Heatmap</button>
    <button class="hud-btn" onclick="demAction('reset-camera')">🎥 Reset Camera</button>
    <button class="hud-btn danger" onclick="demAction('simulate-failure')">🚨 Simulate Failure</button>
  </div>
  <div class="hud-badge">SIMULATED DEMONSTRATION DATA · WebGL</div>
  <div class="hud-controls-hint">Left-drag: Orbit · Right-drag: Pan · Scroll: Zoom</div>
  <div id="dem-toast"></div>
  <div id="dem-three-canvas"></div>
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
const SINDRI_ELEV = {elev_payload};
const SINDRI_DISP = {disp_payload};
const ELEV_MIN = {elev_min:.2f};
const ELEV_MAX = {elev_max:.2f};
const DISP_MAX = {disp_max:.3f};

let demScene, demCamera, demRenderer;
let demMineMesh, demGridMesh, demWireOverlay, demSlidingBlockMesh, demRunoutMesh;
let demDisplacementArrows = [];
let demParticles;
let demFragments = [];
let demImpactRings = [];
let demImpactDust = [];
let isDemInitialized = false;
let isDemSimulatingFailure = false;
let demFailureProgress = 0;
let demWireframeActive = false;
let demHeatmapActive = true;
let activeDemMode = 'bench';
let cameraShakeIntensity = 0;

// Mouse navigation state
let isMouseDown = false;
let mouseButton = 0;
let prevMouseX = 0, prevMouseY = 0;
let spherical = {{ radius: 120, theta: Math.PI / 4, phi: Math.PI / 3 }};
let targetLookAt = new THREE.Vector3(0, 5, 0);
let toastTimer = null;

function showToast(msg, level = 'info') {{
  const el = document.getElementById('dem-toast');
  if (!el) return;
  el.textContent = msg;
  if (level === 'danger') el.style.borderColor = '#D74747';
  else if (level === 'warning') el.style.borderColor = '#E9BB43';
  else el.style.borderColor = '#42C6D9';
  el.style.opacity = '1';
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {{ el.style.opacity = '0'; }}, 3200);
}}

function init3DDEM() {{
  if (typeof THREE === 'undefined') {{
    document.getElementById('dem-three-canvas').innerHTML =
      '<div style="padding:40px;color:#FCA5A5;">Three.js failed to load from CDN. Check internet connectivity.</div>';
    return;
  }}
  const container = document.getElementById('dem-three-canvas');
  if (!container || isDemInitialized) return;

  const width = container.clientWidth || 800;
  const height = container.clientHeight || {height_px};

  // 1. Scene
  demScene = new THREE.Scene();
  demScene.background = new THREE.Color(0x060913);
  demScene.fog = new THREE.FogExp2(0x060913, 0.0045);

  // 2. Camera
  demCamera = new THREE.PerspectiveCamera(45, width / height, 0.5, 1000);
  updateCameraPosition();

  // 3. Renderer
  demRenderer = new THREE.WebGLRenderer({{ antialias: true, powerPreference: 'high-performance' }});
  demRenderer.setSize(width, height);
  demRenderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  demRenderer.shadowMap.enabled = true;
  demRenderer.shadowMap.type = THREE.PCFSoftShadowMap;
  container.innerHTML = '';
  container.appendChild(demRenderer.domElement);

  // 4. Lighting
  const ambientLight = new THREE.AmbientLight(0xffffff, 0.6);
  demScene.add(ambientLight);

  const sunLight = new THREE.DirectionalLight(0xfffaed, 1.2);
  sunLight.position.set(80, 120, 60);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.width = 1024;
  sunLight.shadow.mapSize.height = 1024;
  demScene.add(sunLight);

  const fillLight = new THREE.DirectionalLight(0x38bdf8, 0.45);
  fillLight.position.set(-60, 40, -50);
  demScene.add(fillLight);

  // 5. Generate Opencast Pit Stepped Benches Geometry & Sindri 60x60 Terrain
  createOpencastPitGeometry();
  createSindriGridGeometry();

  // 6. Create Sliding Block for Failure Simulation
  createSlidingFailureBlock();

  // 7. Add Animated Displacement Vector Arrows
  createDisplacementVectors();

  // 8. Add Rockfall Debris Particles
  createDustParticles();

  // 9. Mouse / Touch Orbit Controls
  setupDEMControls(container);

  // 10. Window Resize Handler
  window.addEventListener('resize', onDEMWindowResize);

  isDemInitialized = true;
  animateDEM();
}}

function updateCameraPosition() {{
  demCamera.position.x = targetLookAt.x + spherical.radius * Math.sin(spherical.phi) * Math.sin(spherical.theta);
  demCamera.position.y = targetLookAt.y + spherical.radius * Math.cos(spherical.phi);
  demCamera.position.z = targetLookAt.z + spherical.radius * Math.sin(spherical.phi) * Math.cos(spherical.theta);
  demCamera.lookAt(targetLookAt);
}}

function createOpencastPitGeometry() {{
  const planeSize = 140;
  const segments = 90;
  const geometry = new THREE.PlaneGeometry(planeSize, planeSize, segments, segments);
  geometry.rotateX(-Math.PI / 2);

  const pos = geometry.attributes.position;
  const colors = [];

  for (let i = 0; i < pos.count; i++) {{
    const x = pos.getX(i);
    const z = pos.getZ(i);
    const dist = Math.sqrt(x * x + z * z);
    let y = 0;

    if (dist > 55) {{
      y = 25 + Math.sin(x * 0.1) * Math.cos(z * 0.1) * 1.5;
    }} else if (dist > 15) {{
      const benchStep = Math.floor((55 - dist) / 10);
      const frac = ((55 - dist) % 10) / 10;
      const benchHeight = 6;
      if (frac < 0.35) {{
        y = 25 - (benchStep * benchHeight);
      }} else {{
        const slopeFrac = (frac - 0.35) / 0.65;
        y = 25 - (benchStep * benchHeight) - (slopeFrac * benchHeight);
      }}
    }} else {{
      y = 1 + Math.sin(x * 0.2) * 0.3;
    }}

    if (x > 15 && x < 40 && z > 15 && z < 40) {{
      y -= 1.8 * Math.exp(-((x - 28) ** 2 + (z - 28) ** 2) / 60);
    }}

    pos.setY(i, y);

    const color = new THREE.Color();
    if (x > 12 && x < 42 && z > 12 && z < 42 && y > 8) {{
      color.setRGB(0.95, 0.2, 0.2);
    }} else if (dist > 25 && dist < 50) {{
      color.setRGB(0.85, 0.65, 0.2);
    }} else {{
      const lum = 0.25 + (y / 25) * 0.2;
      color.setRGB(lum * 0.8, lum * 0.85, lum * 0.7);
    }}
    colors.push(color.r, color.g, color.b);
  }}

  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geometry.computeVertexNormals();

  const material = new THREE.MeshStandardMaterial({{
    vertexColors: true,
    roughness: 0.85,
    metalness: 0.1,
    flatShading: true
  }});

  demMineMesh = new THREE.Mesh(geometry, material);
  demMineMesh.receiveShadow = true;
  demMineMesh.castShadow = true;
  demScene.add(demMineMesh);

  const wireMat = new THREE.MeshBasicMaterial({{ color: 0x38bdf8, wireframe: true, transparent: true, opacity: 0.12 }});
  demWireOverlay = new THREE.Mesh(geometry.clone(), wireMat);
  demWireOverlay.position.y += 0.05;
  demMineMesh.add(demWireOverlay);
}}

function createSindriGridGeometry() {{
  const rows = SINDRI_ELEV.length;
  const cols = SINDRI_ELEV[0].length;
  const geometry = new THREE.PlaneGeometry(130, 130, cols - 1, rows - 1);
  geometry.rotateX(-Math.PI / 2);

  const pos = geometry.attributes.position;
  const colors = [];
  const elevSpan = Math.max(ELEV_MAX - ELEV_MIN, 1.0);

  for (let r = 0; r < rows; r++) {{
    for (let c = 0; c < cols; c++) {{
      const idx = r * cols + c;
      const elevNorm = ((SINDRI_ELEV[r][c] - ELEV_MIN) / elevSpan) * 26.0;
      pos.setY(idx, elevNorm);

      const dNorm = Math.max(0, Math.min(1, SINDRI_DISP[r][c] / DISP_MAX));
      const color = new THREE.Color();
      if (dNorm < 0.25) color.setRGB(0.08, 0.32, 0.72);
      else if (dNorm < 0.5) color.setRGB(0.26, 0.78, 0.85);
      else if (dNorm < 0.75) color.setRGB(0.91, 0.73, 0.26);
      else color.setRGB(0.84, 0.28, 0.28);

      colors.push(color.r, color.g, color.b);
    }}
  }}

  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geometry.computeVertexNormals();

  const material = new THREE.MeshStandardMaterial({{
    vertexColors: true,
    roughness: 0.8,
    metalness: 0.08,
    flatShading: true
  }});

  demGridMesh = new THREE.Mesh(geometry, material);
  demGridMesh.visible = false;
  demScene.add(demGridMesh);
}}

function getBenchTerrainY(x, z) {{
  const dist = Math.sqrt(x * x + z * z);
  if (dist > 55) return 25 + Math.sin(x * 0.1) * Math.cos(z * 0.1) * 1.5;
  if (dist > 15) {{
    const benchStep = Math.floor((55 - dist) / 10);
    const frac = ((55 - dist) % 10) / 10;
    const benchHeight = 6;
    if (frac < 0.35) return 25 - (benchStep * benchHeight);
    const slopeFrac = (frac - 0.35) / 0.65;
    return 25 - (benchStep * benchHeight) - (slopeFrac * benchHeight);
  }}
  return 1 + Math.sin(x * 0.2) * 0.3;
}}

function createSlidingFailureBlock() {{
  const blockGeo = new THREE.BoxGeometry(16, 7, 14);
  blockGeo.translate(0, 3.5, 0);

  const blockMat = new THREE.MeshStandardMaterial({{
    color: 0xef4444,
    roughness: 0.9,
    metalness: 0.05,
    flatShading: true
  }});

  // Positioned higher on the upper bench crest
  demSlidingBlockMesh = new THREE.Mesh(blockGeo, blockMat);
  demSlidingBlockMesh.position.set(36, 25, 36);
  demSlidingBlockMesh.rotation.y = -Math.PI / 4;
  demSlidingBlockMesh.castShadow = true;
  demScene.add(demSlidingBlockMesh);

  const runoutGeo = new THREE.RingGeometry(0.1, 24, 36);
  runoutGeo.rotateX(-Math.PI / 2);
  const runoutMat = new THREE.MeshBasicMaterial({{
    color: 0xf59e0b,
    transparent: true,
    opacity: 0.45,
    side: THREE.DoubleSide
  }});
  demRunoutMesh = new THREE.Mesh(runoutGeo, runoutMat);
  demRunoutMesh.position.set(8, 1.25, 8);
  demRunoutMesh.scale.set(0.01, 1, 0.01);
  demScene.add(demRunoutMesh);

  // Pre-create 55 jagged rock fragments for shattering
  const fragGeo = new THREE.DodecahedronGeometry(1.1, 0);
  for (let i = 0; i < 55; i++) {{
    const mat = new THREE.MeshStandardMaterial({{
      color: i % 3 === 0 ? 0xd74747 : (i % 3 === 1 ? 0xef4444 : 0xb45309),
      roughness: 0.92,
      metalness: 0.05,
      flatShading: true
    }});
    const mesh = new THREE.Mesh(fragGeo, mat);
    const s = 0.55 + Math.random() * 1.15;
    mesh.scale.set(s, s * (0.7 + Math.random() * 0.5), s);
    mesh.visible = false;
    mesh.castShadow = true;
    demScene.add(mesh);
    demFragments.push({{
      mesh,
      vel: new THREE.Vector3(),
      rotVel: new THREE.Vector3(),
      bounces: 0,
      settled: false,
      releaseDelay: Math.random() * 0.35
    }});
  }}
}}

function spawnGroundImpact(x, y, z, strength) {{
  // Expanding shockwave ring on impact
  const ringGeo = new THREE.RingGeometry(0.3, 1.4, 24);
  ringGeo.rotateX(-Math.PI / 2);
  const ringMat = new THREE.MeshBasicMaterial({{
    color: 0xfbbf24,
    transparent: true,
    opacity: Math.min(0.85, 0.45 + strength * 0.3),
    side: THREE.DoubleSide
  }});
  const ring = new THREE.Mesh(ringGeo, ringMat);
  ring.position.set(x, y + 0.25, z);
  demScene.add(ring);
  demImpactRings.push({{ mesh: ring, age: 0, maxAge: 1.0 }});

  // Impact dust puff
  const count = 18;
  const geom = new THREE.BufferGeometry();
  const pos = new Float32Array(count * 3);
  const vels = [];
  for (let i = 0; i < count; i++) {{
    pos[i * 3] = x + (Math.random() - 0.5) * 1.5;
    pos[i * 3 + 1] = y + 0.3;
    pos[i * 3 + 2] = z + (Math.random() - 0.5) * 1.5;
    vels.push(new THREE.Vector3(
      (Math.random() - 0.5) * 0.28,
      0.12 + Math.random() * 0.22,
      (Math.random() - 0.5) * 0.28
    ));
  }}
  geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  const mat = new THREE.PointsMaterial({{
    color: 0xd97706,
    size: 1.5,
    transparent: true,
    opacity: 0.85
  }});
  const pts = new THREE.Points(geom, mat);
  demScene.add(pts);
  demImpactDust.push({{ pts, vels, age: 0, maxAge: 1.3 }});

  cameraShakeIntensity = Math.min(0.45, cameraShakeIntensity + 0.06 * strength);
}}

function createDisplacementVectors() {{
  const arrowOrigins = [
    new THREE.Vector3(30, 24, 30),
    new THREE.Vector3(26, 21, 26),
    new THREE.Vector3(22, 17, 22),
    new THREE.Vector3(18, 12, 18)
  ];
  const dir = new THREE.Vector3(-0.7, -0.4, -0.7).normalize();

  arrowOrigins.forEach(origin => {{
    const arrow = new THREE.ArrowHelper(dir, origin, 5.5, 0xff0055, 1.6, 1.0);
    demScene.add(arrow);
    demDisplacementArrows.push(arrow);
  }});
}}

function createDustParticles() {{
  const particleCount = 200;
  const geom = new THREE.BufferGeometry();
  const positions = new Float32Array(particleCount * 3);

  for (let i = 0; i < particleCount * 3; i += 3) {{
    positions[i] = 20 + (Math.random() - 0.5) * 15;
    positions[i + 1] = 5 + Math.random() * 15;
    positions[i + 2] = 20 + (Math.random() - 0.5) * 15;
  }}

  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  const mat = new THREE.PointsMaterial({{
    color: 0xd97706,
    size: 1.2,
    transparent: true,
    opacity: 0.0
  }});

  demParticles = new THREE.Points(geom, mat);
  demScene.add(demParticles);
}}

function setupDEMControls(domElement) {{
  domElement.addEventListener('mousedown', (e) => {{
    isMouseDown = true;
    mouseButton = e.button;
    prevMouseX = e.clientX;
    prevMouseY = e.clientY;
  }});

  window.addEventListener('mouseup', () => {{ isMouseDown = false; }});

  domElement.addEventListener('mousemove', (e) => {{
    if (!isMouseDown) return;
    const deltaX = e.clientX - prevMouseX;
    const deltaY = e.clientY - prevMouseY;
    prevMouseX = e.clientX;
    prevMouseY = e.clientY;

    if (mouseButton === 0) {{
      spherical.theta -= deltaX * 0.008;
      spherical.phi = Math.max(0.1, Math.min(Math.PI / 2 - 0.05, spherical.phi - deltaY * 0.008));
      updateCameraPosition();
    }} else if (mouseButton === 2) {{
      const right = new THREE.Vector3();
      demCamera.getWorldDirection(right);
      right.cross(demCamera.up).normalize();
      targetLookAt.addScaledVector(right, -deltaX * 0.1);
      targetLookAt.y += deltaY * 0.1;
      updateCameraPosition();
    }}
  }});

  domElement.addEventListener('wheel', (e) => {{
    e.preventDefault();
    spherical.radius = Math.max(30, Math.min(260, spherical.radius + e.deltaY * 0.08));
    updateCameraPosition();
  }}, {{ passive: false }});

  domElement.addEventListener('contextmenu', e => e.preventDefault());
}}

function onDEMWindowResize() {{
  const container = document.getElementById('dem-three-canvas');
  if (!container || !demCamera || !demRenderer) return;
  const width = container.clientWidth;
  const height = container.clientHeight;
  demCamera.aspect = width / height;
  demCamera.updateProjectionMatrix();
  demRenderer.setSize(width, height);
}}

function animateDEM() {{
  requestAnimationFrame(animateDEM);

  if (isDemSimulatingFailure) {{
    demFailureProgress += 0.008; // slower, clearer progression from top crest

    // Phase 1 (0 -> 0.25): Initial creep & crack opening at top crest, then shatter
    if (demFailureProgress < 0.25) {{
      const creep = demFailureProgress / 0.25;
      demSlidingBlockMesh.visible = true;
      demSlidingBlockMesh.position.set(36 - creep * 2.5, 25 - creep * 0.8, 36 - creep * 2.5);
      demSlidingBlockMesh.rotation.x = creep * 0.12;
      demSlidingBlockMesh.scale.setScalar(1.0 - creep * 0.15);
    }} else {{
      demSlidingBlockMesh.visible = false;
    }}

    // Phase 2: Release & tumble rock fragments down benches with gravity + ground impacts
    let settledCount = 0;
    demFragments.forEach((frag) => {{
      if (demFailureProgress < 0.12 + frag.releaseDelay) return;

      if (!frag.mesh.visible) {{
        frag.mesh.visible = true;
        frag.mesh.position.set(
          34 + (Math.random() - 0.5) * 11,
          25.5 + Math.random() * 4.5,
          34 + (Math.random() - 0.5) * 11
        );
        frag.vel.set(
          -0.16 - Math.random() * 0.16,
          0.03 + Math.random() * 0.08,
          -0.16 - Math.random() * 0.16
        );
        frag.rotVel.set(
          (Math.random() - 0.5) * 0.18,
          (Math.random() - 0.5) * 0.18,
          (Math.random() - 0.5) * 0.18
        );
        frag.bounces = 0;
        frag.settled = false;
      }}

      if (!frag.settled) {{
        frag.vel.y -= 0.012; // gravity
        frag.mesh.position.add(frag.vel);
        frag.mesh.rotation.x += frag.rotVel.x;
        frag.mesh.rotation.y += frag.rotVel.y;
        frag.mesh.rotation.z += frag.rotVel.z;

        const groundY = getBenchTerrainY(frag.mesh.position.x, frag.mesh.position.z) + 0.7;
        if (frag.mesh.position.y <= groundY) {{
          const impactSpeed = Math.abs(frag.vel.y);
          frag.mesh.position.y = groundY;

          if (impactSpeed > 0.12 && frag.bounces < 4) {{
            spawnGroundImpact(frag.mesh.position.x, groundY - 0.5, frag.mesh.position.z, Math.min(1.5, impactSpeed * 3.0));
          }}

          frag.bounces += 1;
          frag.vel.y = impactSpeed * 0.38;
          frag.vel.x *= 0.78;
          frag.vel.z *= 0.78;
          frag.rotVel.multiplyScalar(0.7);

          if (frag.bounces >= 4 && frag.vel.length() < 0.09) {{
            frag.settled = true;
          }}
        }}
      }} else {{
        settledCount += 1;
      }}
    }});

    const runoutScale = Math.min(1.0, Math.max(0.01, (demFailureProgress - 0.3) * 0.8));
    demRunoutMesh.scale.set(runoutScale, 1, runoutScale);

    if (demParticles) {{
      demParticles.material.opacity = Math.max(0, 0.55 - (demFailureProgress - 0.6) * 0.45);
      const pos = demParticles.geometry.attributes.position.array;
      for (let i = 1; i < pos.length; i += 3) {{
        pos[i] += Math.random() * 0.08;
      }}
      demParticles.geometry.attributes.position.needsUpdate = true;
    }}

    if (demFailureProgress >= 2.2 || (demFailureProgress > 0.8 && settledCount >= demFragments.length)) {{
      isDemSimulatingFailure = false;
      showToast('Rockfall fragmentation & ground impact simulation settled.', 'warning');
    }}
  }}

  // Animate impact shockwave rings
  for (let i = demImpactRings.length - 1; i >= 0; i--) {{
    const r = demImpactRings[i];
    r.age += 0.025;
    const t = r.age / r.maxAge;
    r.mesh.scale.setScalar(1.0 + t * 5.5);
    r.mesh.material.opacity = Math.max(0, (1 - t) * 0.75);
    if (r.age >= r.maxAge) {{
      demScene.remove(r.mesh);
      r.mesh.geometry.dispose();
      r.mesh.material.dispose();
      demImpactRings.splice(i, 1);
    }}
  }}

  // Animate impact dust plumes
  for (let i = demImpactDust.length - 1; i >= 0; i--) {{
    const d = demImpactDust[i];
    d.age += 0.02;
    const pos = d.pts.geometry.attributes.position.array;
    for (let j = 0; j < d.vels.length; j++) {{
      pos[j * 3] += d.vels[j].x;
      pos[j * 3 + 1] += d.vels[j].y;
      pos[j * 3 + 2] += d.vels[j].z;
      d.vels[j].y *= 0.96;
    }}
    d.pts.geometry.attributes.position.needsUpdate = true;
    d.pts.material.opacity = Math.max(0, (1 - d.age / d.maxAge) * 0.8);
    if (d.age >= d.maxAge) {{
      demScene.remove(d.pts);
      d.pts.geometry.dispose();
      d.pts.material.dispose();
      demImpactDust.splice(i, 1);
    }}
  }}

  // Subtle camera shake on impacts
  if (cameraShakeIntensity > 0.005) {{
    demCamera.position.x += (Math.random() - 0.5) * cameraShakeIntensity;
    demCamera.position.y += (Math.random() - 0.5) * cameraShakeIntensity;
    cameraShakeIntensity *= 0.88;
  }} else if (cameraShakeIntensity > 0) {{
    cameraShakeIntensity = 0;
    updateCameraPosition();
  }}

  const time = Date.now() * 0.003;
  demDisplacementArrows.forEach((arr, idx) => {{
    const pulse = 1 + Math.sin(time + idx) * 0.15;
    arr.scale.set(pulse, pulse, pulse);
  }});

  demRenderer.render(demScene, demCamera);
}}

function switchDemMode(mode) {{
  activeDemMode = mode;
  const isBench = mode === 'bench';
  document.getElementById('btn-mode-bench').classList.toggle('active', isBench);
  document.getElementById('btn-mode-grid').classList.toggle('active', !isBench);

  demMineMesh.visible = isBench;
  demSlidingBlockMesh.visible = isBench;
  demRunoutMesh.visible = isBench;
  demDisplacementArrows.forEach(a => a.visible = isBench);
  demGridMesh.visible = !isBench;

  showToast(isBench ? 'Switched to Stepped Opencast Bench & Runout DEM' : 'Switched to Sindri 60×60 Elevation & Displacement Grid');
}}

function demAction(action) {{
  if (!isDemInitialized) init3DDEM();

  if (action === 'toggle-wireframe') {{
    demWireframeActive = !demWireframeActive;
    if (demMineMesh) demMineMesh.material.wireframe = demWireframeActive;
    if (demGridMesh) demGridMesh.material.wireframe = demWireframeActive;
    showToast(`Wireframe: ${{demWireframeActive ? 'ON' : 'OFF'}}`);
  }} else if (action === 'toggle-heatmap') {{
    demHeatmapActive = !demHeatmapActive;
    [demMineMesh, demGridMesh].forEach(mesh => {{
      if (mesh) {{
        mesh.material.vertexColors = demHeatmapActive;
        mesh.material.color.setHex(demHeatmapActive ? 0xffffff : 0x556677);
        mesh.material.needsUpdate = true;
      }}
    }});
    showToast(`Risk Contours Heatmap: ${{demHeatmapActive ? 'ON' : 'OFF'}}`);
  }} else if (action === 'reset-camera') {{
    spherical = {{ radius: 120, theta: Math.PI / 4, phi: Math.PI / 3 }};
    targetLookAt.set(0, 5, 0);
    updateCameraPosition();
    showToast('3D DEM camera reset to default view.');
  }} else if (action === 'simulate-failure') {{
    if (activeDemMode !== 'bench') switchDemMode('bench');
    demFailureProgress = 0;
    isDemSimulatingFailure = true;
    demSlidingBlockMesh.visible = true;
    demSlidingBlockMesh.position.set(36, 25, 36);
    demSlidingBlockMesh.rotation.set(0, -Math.PI / 4, 0);
    demSlidingBlockMesh.scale.setScalar(1.0);
    demRunoutMesh.scale.set(0.01, 1, 0.01);
    demFragments.forEach(f => {{
      f.mesh.visible = false;
      f.bounces = 0;
      f.settled = false;
    }});
    if (demParticles) demParticles.material.opacity = 0.65;
    showToast('🚨 Upper-crest block detaching & shattering into rockfall fragments!', 'danger');
  }}
}}

window.addEventListener('DOMContentLoaded', init3DDEM);
</script>
</body>
</html>
"""
