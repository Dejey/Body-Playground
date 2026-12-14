import * as THREE from "three";
import * as CANNON from "cannon-es";
import { PoseLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

// ---------------------------------------------------------------------------
// DOM
// ---------------------------------------------------------------------------
const loadingEl = document.getElementById("loading");
const loadingText = document.getElementById("loading-text");
const errEl = document.getElementById("err");
const startBtn = document.getElementById("start-btn");
const statusEl = document.getElementById("status");
const scoreBox = document.getElementById("score-box");
const resetBtn = document.getElementById("reset-btn");
const clearBtn = document.getElementById("clear-btn");
const video = document.getElementById("cam-video");
const camOverlay = document.getElementById("cam-overlay");
const camCtx = camOverlay.getContext("2d");
const gameCanvas = document.getElementById("game-canvas");

// ---------------------------------------------------------------------------
// MediaPipe pose landmark topology
// ---------------------------------------------------------------------------
const L = {
  NOSE: 0, L_EYE: 2, R_EYE: 5, L_EAR: 7, R_EAR: 8,
  L_SHOULDER: 11, R_SHOULDER: 12, L_ELBOW: 13, R_ELBOW: 14,
  L_WRIST: 15, R_WRIST: 16, L_HIP: 23, R_HIP: 24,
  L_KNEE: 25, R_KNEE: 26, L_ANKLE: 27, R_ANKLE: 28,
  L_HEEL: 29, R_HEEL: 30, L_FOOT: 31, R_FOOT: 32,
};

const POSE_CONNECTIONS = [
  [L.L_SHOULDER, L.R_SHOULDER], [L.L_SHOULDER, L.L_ELBOW], [L.L_ELBOW, L.L_WRIST],
  [L.R_SHOULDER, L.R_ELBOW], [L.R_ELBOW, L.R_WRIST],
  [L.L_SHOULDER, L.L_HIP], [L.R_SHOULDER, L.R_HIP], [L.L_HIP, L.R_HIP],
  [L.L_HIP, L.L_KNEE], [L.L_KNEE, L.L_ANKLE],
  [L.R_HIP, L.R_KNEE], [L.R_KNEE, L.R_ANKLE],
  [L.NOSE, L.L_EYE], [L.NOSE, L.R_EYE],
];

// Body segments driven directly by the tracked skeleton. Each becomes both a
// kinematic physics collider (so it can shove dynamic objects around) and a
// matching visual mesh.
const SEGMENTS = [
  { name: "torso", a: null, b: null, thickness: 0.34, kind: "torso" },
  { name: "lUpperArm", a: L.L_SHOULDER, b: L.L_ELBOW, thickness: 0.11 },
  { name: "lForearm", a: L.L_ELBOW, b: L.L_WRIST, thickness: 0.09 },
  { name: "rUpperArm", a: L.R_SHOULDER, b: L.R_ELBOW, thickness: 0.11 },
  { name: "rForearm", a: L.R_ELBOW, b: L.R_WRIST, thickness: 0.09 },
  { name: "lThigh", a: L.L_HIP, b: L.L_KNEE, thickness: 0.16 },
  { name: "lShin", a: L.L_KNEE, b: L.L_ANKLE, thickness: 0.12 },
  { name: "rThigh", a: L.R_HIP, b: L.R_KNEE, thickness: 0.16 },
  { name: "rShin", a: L.R_KNEE, b: L.R_ANKLE, thickness: 0.12 },
];

// ---------------------------------------------------------------------------
// Three.js scene
// ---------------------------------------------------------------------------
const renderer = new THREE.WebGLRenderer({ canvas: gameCanvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x121622);
scene.fog = new THREE.Fog(0x121622, 12, 28);

const camera = new THREE.PerspectiveCamera(55, window.innerWidth / window.innerHeight, 0.1, 100);
camera.position.set(0, 2.4, 6.5);
camera.lookAt(0, 1.1, 0);

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});
renderer.setSize(window.innerWidth, window.innerHeight);

scene.add(new THREE.HemisphereLight(0xbcd2ff, 0x1a1a1a, 1.1));
const sun = new THREE.DirectionalLight(0xffffff, 1.4);
sun.position.set(4, 8, 5);
sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
sun.shadow.camera.left = -6; sun.shadow.camera.right = 6;
sun.shadow.camera.top = 6; sun.shadow.camera.bottom = -6;
scene.add(sun);

// Arena floor + walls (visual + physics)
const ARENA = 5.5;
const floorMesh = new THREE.Mesh(
  new THREE.PlaneGeometry(ARENA * 2, ARENA * 2),
  new THREE.MeshStandardMaterial({ color: 0x232a3d, roughness: 0.9 })
);
floorMesh.rotation.x = -Math.PI / 2;
floorMesh.receiveShadow = true;
scene.add(floorMesh);

const gridHelper = new THREE.GridHelper(ARENA * 2, 22, 0x3a4362, 0x2a3049);
gridHelper.position.y = 0.001;
scene.add(gridHelper);

// ---------------------------------------------------------------------------
// cannon-es physics world
// ---------------------------------------------------------------------------
const world = new CANNON.World({ gravity: new CANNON.Vec3(0, -9.82, 0) });
world.broadphase = new CANNON.SAPBroadphase(world);
world.allowSleep = true;

const groundMat = new CANNON.Material("ground");
const propMat = new CANNON.Material("prop");
const limbMat = new CANNON.Material("limb");
world.addContactMaterial(new CANNON.ContactMaterial(groundMat, propMat, { friction: 0.5, restitution: 0.15 }));
world.addContactMaterial(new CANNON.ContactMaterial(limbMat, propMat, { friction: 0.3, restitution: 0.05 }));

const groundBody = new CANNON.Body({ mass: 0, material: groundMat, shape: new CANNON.Plane() });
groundBody.quaternion.setFromEuler(-Math.PI / 2, 0, 0);
world.addBody(groundBody);

// invisible bounding walls so pins/balls don't roll away forever
function addWall(x, z, w, d) {
  const body = new CANNON.Body({ mass: 0, material: groundMat });
  body.addShape(new CANNON.Box(new CANNON.Vec3(w / 2, 1, d / 2)));
  body.position.set(x, 1, z);
  world.addBody(body);
}
addWall(0, -ARENA, ARENA * 2, 0.2);
addWall(0, ARENA, ARENA * 2, 0.2);
addWall(-ARENA, 0, 0.2, ARENA * 2);
addWall(ARENA, 0, 0.2, ARENA * 2);

// ---------------------------------------------------------------------------
// Pins (bowling-style) + a couple of punch balls
// ---------------------------------------------------------------------------
const pins = [];
const PIN_H = 0.55, PIN_R = 0.11;

function makePin(x, z) {
  const shape = new CANNON.Cylinder(PIN_R, PIN_R * 1.3, PIN_H, 12);
  const body = new CANNON.Body({ mass: 0.7, material: propMat, shape, position: new CANNON.Vec3(x, PIN_H / 2, z) });
  body.linearDamping = 0.4;
  body.angularDamping = 0.5;
  world.addBody(body);

  const mesh = new THREE.Mesh(
    new THREE.CylinderGeometry(PIN_R, PIN_R * 1.3, PIN_H, 16),
    new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.35 })
  );
  const stripe = new THREE.Mesh(
    new THREE.CylinderGeometry(PIN_R * 1.02, PIN_R * 1.02, PIN_H * 0.16, 16),
    new THREE.MeshStandardMaterial({ color: 0xe23b3b, roughness: 0.35 })
  );
  stripe.position.y = PIN_H * 0.27;
  mesh.add(stripe);
  mesh.castShadow = true;
  scene.add(mesh);

  return { body, mesh, startPos: new CANNON.Vec3(x, PIN_H / 2, z), knockedCounted: false };
}

function rackPins() {
  // remove old
  for (const p of pins) { world.removeBody(p.body); scene.remove(p.mesh); }
  pins.length = 0;
  // 4-3-2-1 triangle between you and the camera (mirror-style: you face the
  // viewer, and reach toward the camera to hit the front row first)
  const rows = [4, 3, 2, 1];
  const spacing = 0.24;
  const startZ = -0.45;
  rows.forEach((count, row) => {
    const rowWidth = (count - 1) * spacing;
    for (let i = 0; i < count; i++) {
      const x = -rowWidth / 2 + i * spacing;
      const z = startZ + row * spacing;
      pins.push(makePin(x, z));
    }
  });
  updateScore();
}

// punch balls
const balls = [];
function makeBall(x, z, r, color) {
  const body = new CANNON.Body({ mass: 0.5, material: propMat, shape: new CANNON.Sphere(r), position: new CANNON.Vec3(x, r, z) });
  body.linearDamping = 0.3;
  body.angularDamping = 0.3;
  world.addBody(body);
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(r, 20, 16), new THREE.MeshStandardMaterial({ color, roughness: 0.4 }));
  mesh.castShadow = true;
  scene.add(mesh);
  balls.push({ body, mesh });
}
makeBall(-0.8, -0.5, 0.18, 0x4f9dff);
makeBall(0.8, -0.5, 0.18, 0xffb84f);

rackPins();
resetBtn.addEventListener("click", rackPins);

function clearObjects() {
  for (const p of pins) { world.removeBody(p.body); scene.remove(p.mesh); }
  pins.length = 0;
  for (const b of balls) { world.removeBody(b.body); scene.remove(b.mesh); }
  balls.length = 0;
  updateScore();
}
clearBtn.addEventListener("click", clearObjects);

function isPinDown(pin) {
  // "up" local axis (0,1,0) rotated by body orientation; if it tilts far from world-up, it's down
  const up = new CANNON.Vec3(0, 1, 0);
  const worldUp = pin.body.quaternion.vmult(up);
  return worldUp.y < 0.55;
}

function updateScore() {
  const down = pins.filter(isPinDown).length;
  scoreBox.textContent = `Pins: ${down} / ${pins.length}`;
}

// ---------------------------------------------------------------------------
// Tracked avatar: kinematic physics colliders + matching meshes
// ---------------------------------------------------------------------------
const avatarMat = new THREE.MeshStandardMaterial({ color: 0x4f7cff, roughness: 0.5, transparent: true, opacity: 0.9 });
const jointMat = new THREE.MeshStandardMaterial({ color: 0x8fb0ff, roughness: 0.4 });

const headMesh = new THREE.Mesh(new THREE.SphereGeometry(0.13, 20, 16), jointMat);
headMesh.castShadow = true;
scene.add(headMesh);
const headBody = new CANNON.Body({ mass: 0, type: CANNON.Body.KINEMATIC, material: limbMat, shape: new CANNON.Sphere(0.13) });
world.addBody(headBody);

const limbs = SEGMENTS.map((seg) => {
  const mesh = new THREE.Mesh(new THREE.CapsuleGeometry(seg.thickness / 2, 0.3, 4, 8), avatarMat);
  mesh.castShadow = true;
  scene.add(mesh);
  const body = new CANNON.Body({ mass: 0, type: CANNON.Body.KINEMATIC, material: limbMat });
  body.addShape(new CANNON.Box(new CANNON.Vec3(seg.thickness / 2, 0.15, seg.thickness / 2)));
  world.addBody(body);
  return { seg, mesh, body, prevPos: new THREE.Vector3(), hasPrev: false };
});

const YAXIS = new THREE.Vector3(0, 1, 0);
const _posA = new THREE.Vector3();
const _posB = new THREE.Vector3();
const _mid = new THREE.Vector3();
const _dir = new THREE.Vector3();
const _quat = new THREE.Quaternion();

// smoothed landmark buffer (world-space meters, avatar-local before arena placement)
let smoothed = null; // THREE.Vector3[33]
let haveTracking = false;
let lostFrames = 0;

function placeCapsuleLimb(limb, posA, posB, dt) {
  const length = Math.max(posA.distanceTo(posB), 0.05);
  _mid.copy(posA).add(posB).multiplyScalar(0.5);
  _dir.copy(posB).sub(posA).normalize();
  _quat.setFromUnitVectors(YAXIS, _dir);

  limb.mesh.position.copy(_mid);
  limb.mesh.quaternion.copy(_quat);
  limb.mesh.scale.set(1, length / 0.3, 1);

  limb.body.position.set(_mid.x, _mid.y, _mid.z);
  limb.body.quaternion.set(_quat.x, _quat.y, _quat.z, _quat.w);
  // rescale the box shape to match current bone length so long/short limbs collide correctly
  const shape = limb.body.shapes[0];
  shape.halfExtents.set(limb.seg.thickness / 2, length / 2, limb.seg.thickness / 2);
  shape.updateConvexPolyhedronRepresentation();
  shape.updateBoundingSphereRadius();
  limb.body.aabbNeedsUpdate = true;

  if (limb.hasPrev && dt > 0) {
    limb.body.velocity.set(
      (_mid.x - limb.prevPos.x) / dt,
      (_mid.y - limb.prevPos.y) / dt,
      (_mid.z - limb.prevPos.z) / dt
    );
  }
  limb.prevPos.copy(_mid);
  limb.hasPrev = true;
}

function updateAvatarFromLandmarks(lm, dt) {
  // torso: shoulders-midpoint to hips-midpoint
  const shoulderMid = new THREE.Vector3().addVectors(lm[L.L_SHOULDER], lm[L.R_SHOULDER]).multiplyScalar(0.5);
  const hipMid = new THREE.Vector3().addVectors(lm[L.L_HIP], lm[L.R_HIP]).multiplyScalar(0.5);

  for (const limb of limbs) {
    let a, b;
    if (limb.seg.kind === "torso") { a = shoulderMid; b = hipMid; }
    else { a = lm[limb.seg.a]; b = lm[limb.seg.b]; }
    placeCapsuleLimb(limb, a, b, dt);
  }

  // head: place above shoulder midpoint using nose/ear positions
  const headPos = lm[L.NOSE];
  headMesh.position.copy(headPos);
  headBody.position.set(headPos.x, headPos.y, headPos.z);
}

// ---------------------------------------------------------------------------
// Webcam + MediaPipe PoseLandmarker
// ---------------------------------------------------------------------------
let poseLandmarker = null;
let lastVideoTime = -1;

async function initPose() {
  const fileset = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  poseLandmarker = await PoseLandmarker.createFromOptions(fileset, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numPoses: 1,
  });
}

async function initCamera() {
  // requesting a narrow 4:3 frame forces most webcams (native 16:9) to crop
  // their sensor down to that shape, throwing away the sides of what the
  // camera can actually see. Asking for a wide 16:9 frame instead keeps the
  // full native field of view, so tracking holds up further toward the edges.
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 }, aspectRatio: { ideal: 16 / 9 }, facingMode: "user" },
    audio: false,
  });
  video.srcObject = stream;
  await new Promise((resolve) => {
    video.onloadedmetadata = () => { video.play(); resolve(); };
  });
  camOverlay.width = video.videoWidth || 640;
  camOverlay.height = video.videoHeight || 480;
}

function drawCamOverlay(result) {
  camCtx.save();
  camCtx.clearRect(0, 0, camOverlay.width, camOverlay.height);
  if (!result || !result.landmarks || !result.landmarks[0]) { camCtx.restore(); return; }
  const lm = result.landmarks[0];
  const w = camOverlay.width, h = camOverlay.height;
  // overlay canvas is not mirrored (video element is mirrored via CSS), so mirror x here too
  camCtx.strokeStyle = "#4fe0ff";
  camCtx.lineWidth = 3;
  for (const [ia, ib] of POSE_CONNECTIONS) {
    const A = lm[ia], B = lm[ib];
    if (!A || !B) continue;
    camCtx.beginPath();
    camCtx.moveTo((1 - A.x) * w, A.y * h);
    camCtx.lineTo((1 - B.x) * w, B.y * h);
    camCtx.stroke();
  }
  camCtx.fillStyle = "#ffe14f";
  for (const p of lm) {
    camCtx.beginPath();
    camCtx.arc((1 - p.x) * w, p.y * h, 3.5, 0, Math.PI * 2);
    camCtx.fill();
  }
  camCtx.restore();
}

// Convert one frame of MediaPipe world landmarks into our avatar's local
// space: mirrored (so it feels like a mirror), auto-corrected so "up" is up,
// grounded so the lowest point sits on the floor, and smoothed over time.
let verticalSign = 1; // corrected automatically on the first good frame
let signLocked = false;

// Feet/ankles are the jumpiest landmarks MediaPipe tracks, so anchoring the
// whole avatar's height to "wherever the lowest foot is this frame" made the
// entire body bob up and down with that noise. Instead we track a slow,
// heavily-smoothed ground offset that only drifts if you genuinely crouch or
// stand up, and ignores frame-to-frame foot jitter.
let groundOffset = null;
const GROUND_SMOOTH = 0.04; // very slow — this is a stability anchor, not a live signal

// Real arm reach from a single webcam standing at a desk is short in the
// forward/back (z) direction, so we amplify how far hands/feet move in front
// of the torso relative to real life. This only stretches depth, not
// height/width, so proportions stay normal but punches actually reach.
const DEPTH_REACH_SCALE = 1.7;

function landmarksToLocalSpace(worldLandmarks) {
  const pts = worldLandmarks.map((p) => new THREE.Vector3(-p.x, verticalSign * p.y, -p.z));

  if (!signLocked) {
    // head should end up above the hips; if not, the SDK's Y axis runs the
    // other way, so flip our sign once and lock it in for future frames.
    if (pts[L.NOSE].y < pts[L.L_HIP].y) {
      verticalSign *= -1;
      for (const p of pts) p.y = -p.y;
    }
    signLocked = true;
  }

  // amplify forward/back reach around the torso's own depth, so arm swings
  // actually cover enough ground to hit things placed a bit in front of you
  const hipCenterZ = (pts[L.L_HIP].z + pts[L.R_HIP].z) / 2;
  for (const p of pts) p.z = hipCenterZ + (p.z - hipCenterZ) * DEPTH_REACH_SCALE;

  // ground the skeleton: slowly track the lower ankle/heel height instead of
  // snapping to it every frame, then shift everything up so that sits at y=0
  const rawLowestY = Math.min(pts[L.L_ANKLE].y, pts[L.R_ANKLE].y, pts[L.L_HEEL]?.y ?? Infinity, pts[L.R_HEEL]?.y ?? Infinity);
  groundOffset = groundOffset === null ? rawLowestY : groundOffset + (rawLowestY - groundOffset) * GROUND_SMOOTH;
  for (const p of pts) p.y -= groundOffset;

  // place the whole figure a bit into the arena, centered on x, facing the pins (-z)
  for (const p of pts) { p.x += 0; p.z += -0.8; }

  return pts;
}

const SMOOTH = 0.55; // higher = snappier, lower = smoother
function smoothLandmarks(raw) {
  if (!smoothed) {
    smoothed = raw.map((p) => p.clone());
    return smoothed;
  }
  for (let i = 0; i < raw.length; i++) {
    smoothed[i].lerp(raw[i], SMOOTH);
  }
  return smoothed;
}

function detectFrame(nowMs) {
  if (!poseLandmarker || video.readyState < 2) return;
  if (video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;

  const result = poseLandmarker.detectForVideo(video, nowMs);
  drawCamOverlay(result);

  if (result.worldLandmarks && result.worldLandmarks[0]) {
    haveTracking = true;
    lostFrames = 0;
    const local = landmarksToLocalSpace(result.worldLandmarks[0]);
    smoothLandmarks(local);
    statusEl.textContent = "Tracking your body — swing at the pins!";
  } else {
    lostFrames++;
    if (lostFrames > 30) {
      haveTracking = false;
      statusEl.textContent = "Can't see you — step back so your whole body is in frame.";
    }
  }
}

// ---------------------------------------------------------------------------
// Main loop
// ---------------------------------------------------------------------------
const clock = new THREE.Clock();
let scoreTimer = 0;

function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 1 / 30);

  detectFrame(performance.now());

  if (smoothed) {
    updateAvatarFromLandmarks(smoothed, dt);
  }

  world.step(1 / 60, dt, 5);

  for (const pin of pins) {
    pin.mesh.position.copy(pin.body.position);
    pin.mesh.quaternion.copy(pin.body.quaternion);
  }
  for (const ball of balls) {
    ball.mesh.position.copy(ball.body.position);
    ball.mesh.quaternion.copy(ball.body.quaternion);
  }

  scoreTimer += dt;
  if (scoreTimer > 0.25) { scoreTimer = 0; updateScore(); }

  renderer.render(scene, camera);
}

// ---------------------------------------------------------------------------
// Boot sequence
// ---------------------------------------------------------------------------
async function boot() {
  try {
    loadingText.textContent = "Loading pose model...";
    await initPose();
    loadingText.textContent = "Ready.";
    startBtn.style.display = "inline-block";
    await new Promise((resolve) => startBtn.addEventListener("click", resolve, { once: true }));

    loadingText.textContent = "Requesting camera access...";
    await initCamera();

    loadingEl.style.display = "none";
    animate();
  } catch (e) {
    console.error(e);
    loadingText.textContent = "Something went wrong.";
    errEl.textContent = (e && e.message) || String(e);
    startBtn.style.display = "inline-block";
    startBtn.textContent = "Retry";
    startBtn.onclick = () => location.reload();
  }
}

// temporary debug hook to measure the real gap between tracked hands and the pins
window.__debug = () => ({
  haveTracking,
  lWrist: smoothed ? smoothed[L.L_WRIST].toArray().map((n) => +n.toFixed(3)) : null,
  rWrist: smoothed ? smoothed[L.R_WRIST].toArray().map((n) => +n.toFixed(3)) : null,
  hip: smoothed ? new THREE.Vector3().addVectors(smoothed[L.L_HIP], smoothed[L.R_HIP]).multiplyScalar(0.5).toArray().map((n) => +n.toFixed(3)) : null,
  pinPositions: pins.map((p) => [+p.body.position.x.toFixed(3), +p.body.position.y.toFixed(3), +p.body.position.z.toFixed(3)]),
});

boot();
