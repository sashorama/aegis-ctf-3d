import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// --- DOM Elements ---
const canvas = document.getElementById('arena-canvas');
const labelsContainer = document.getElementById('world-labels');
const connBadge = document.getElementById('conn-badge');
const scoreBlueEl = document.getElementById('score-blue');
const scoreAmberEl = document.getElementById('score-amber');
const roundDisplayEl = document.getElementById('round-display');
const clockDisplayEl = document.getElementById('clock-display');
const cameraModeSelect = document.getElementById('camera-mode-select');

const speedBtns = {
  0: document.getElementById('speed-0-btn'),
  1: document.getElementById('speed-1-btn'),
  2: document.getElementById('speed-2-btn'),
  4: document.getElementById('speed-4-btn'),
};
const trainRlBtn = document.getElementById('train-rl-btn');
const resetRlBtn = document.getElementById('reset-rl-btn');
const pilotB1Btn = document.getElementById('pilot-b1-btn');
const toggleWaypointsBtn = document.getElementById('toggle-waypoints-btn');
const togglePanelsBtn = document.getElementById('toggle-panels-btn');
const resetMatchBtn = document.getElementById('reset-match-btn');

const leftDrawer = document.getElementById('left-drawer');
const rightDrawer = document.getElementById('right-drawer');
const modeBlueSelect = document.getElementById('mode-blue-select');
const modeAmberSelect = document.getElementById('mode-amber-select');

const rlStepsVal = document.getElementById('rl-steps-val');
const rlUpdatesVal = document.getElementById('rl-updates-val');
const matchWinsVal = document.getElementById('match-wins-val');
const sparkCanvas = document.getElementById('rl-sparkline');
const sparkCtx = sparkCanvas.getContext('2d');
const commsFeed = document.getElementById('comms-feed');
const providerSummary = document.getElementById('provider-summary');

const rosterStrip = document.getElementById('roster-strip');
const inspTitle = document.getElementById('insp-agent-title');
const inspRole = document.getElementById('insp-role');
const inspWaypoint = document.getElementById('insp-waypoint');
const inspAggression = document.getElementById('insp-aggression');
const inspKda = document.getElementById('insp-kda');
const inspThought = document.getElementById('insp-thought');
const inspAimMode = document.getElementById('insp-aim-mode');
const barMove = document.getElementById('bar-move');
const valMove = document.getElementById('val-move');
const barFire = document.getElementById('bar-fire');
const valFire = document.getElementById('val-fire');
const barDash = document.getElementById('bar-dash');
const valDash = document.getElementById('val-dash');
const inspValue = document.getElementById('insp-value');

const tickerText = document.getElementById('ticker-text');
const pilotHint = document.getElementById('pilot-hint');

// LLM Modal
const llmModal = document.getElementById('llm-modal');
const openLlmModalBtn = document.getElementById('open-llm-modal-btn');
const closeLlmModalBtn = document.getElementById('close-llm-modal-btn');
const saveLlmModalBtn = document.getElementById('save-llm-modal-btn');
const llmTeamSelect = document.getElementById('llm-team-select');
const llmProviderSelect = document.getElementById('llm-provider-select');
const llmModelInput = document.getElementById('llm-model-input');
const llmKeyInput = document.getElementById('llm-key-input');
const llmUrlInput = document.getElementById('llm-url-input');

// --- Palette Constants ---
const COL_COBALT = 0x249cf2;
const COL_AMBER = 0xf47925;
const COL_EMERALD = 0x22c58b;
const COL_BOOST = 0x38bdf8;

const AIM_LABELS = ['Forward Scout', 'Lead Nearest', 'Priority Carrier', 'Peek Left', 'Peek Right'];

// --- App State ---
let ws = null;
let mapBuilt = false;
let latestMapData = null;
let latestFrame = null;
let latestStatus = null;
let selectedAgentId = 'B1';
let showWaypoints = true;
let cameraMode = 'orbit';
let humanPilotActive = false;

// --- Three.js Scene Setup ---
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.1;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d1219);
scene.fog = new THREE.FogExp2(0x0d1219, 0.0095);

const camera = new THREE.PerspectiveCamera(46, window.innerWidth / window.innerHeight, 0.5, 180);
camera.position.set(0, 31, 34);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.maxPolarAngle = Math.PI * 0.47;
controls.minDistance = 10;
controls.maxDistance = 76;
controls.target.set(0, 0.5, 0);

// Lighting
const hemiLight = new THREE.HemisphereLight(0xe2e8f0, 0x243247, 1.3);
scene.add(hemiLight);

const dirLight = new THREE.DirectionalLight(0xfffaf0, 1.9);
dirLight.position.set(16, 34, 18);
dirLight.castShadow = true;
dirLight.shadow.mapSize.set(1024, 1024);
dirLight.shadow.camera.near = 4;
dirLight.shadow.camera.far = 85;
dirLight.shadow.camera.left = -28;
dirLight.shadow.camera.right = 28;
dirLight.shadow.camera.top = 22;
dirLight.shadow.camera.bottom = -22;
dirLight.shadow.bias = -0.0008;
scene.add(dirLight);

const blueBaseLight = new THREE.PointLight(COL_COBALT, 3.2, 18);
blueBaseLight.position.set(-20, 3.2, 0);
scene.add(blueBaseLight);

const amberBaseLight = new THREE.PointLight(COL_AMBER, 3.2, 18);
amberBaseLight.position.set(20, 3.2, 0);
scene.add(amberBaseLight);

// Scene Collections
const arenaGroup = new THREE.Group();
scene.add(arenaGroup);

const agentVisuals = new Map(); // id -> { group, turret, hpRing, selRing, boostRing, wpLine, wpMarker, labelEl, badgeEl, thoughtEl, targetPos, targetAim }
const flagVisuals = new Map();  // team -> { group, cloth, dropRing, baseRing }
const padVisuals = new Map();   // id -> { group, crystal, ring, kind }
const projVisuals = new Map();  // id -> Mesh
const fxList = [];              // transient shockwaves & sparks

// Shared Materials & Geometries for Performance
const boltGeo = new THREE.CapsuleGeometry(0.13, 0.62, 4, 8);
boltGeo.rotateZ(Math.PI * 0.5);
const boltMatBlue = new THREE.MeshBasicMaterial({ color: 0x67e8f9 });
const boltMatAmber = new THREE.MeshBasicMaterial({ color: 0xfdba74 });

const ringFxGeo = new THREE.RingGeometry(0.35, 0.58, 24);
ringFxGeo.rotateX(-Math.PI * 0.5);

function buildArenaGeometry(mapData) {
  if (mapBuilt) return;
  mapBuilt = true;
  latestMapData = mapData;

  const W = mapData.half_w * 2;
  const D = mapData.half_d * 2;
  const camDist = Math.max(34, mapData.half_w * 1.45);
  controls.maxDistance = Math.max(76, camDist * 2.1);
  if (cameraMode === 'orbit') {
    camera.position.set(0, camDist * 0.88, camDist * 0.98);
    controls.target.set(0, 0.5, 0);
  } else if (cameraMode === 'overhead') {
    camera.position.set(0, camDist * 1.32, 4);
    controls.target.set(0, 0, 0);
  }

  // Main Tactical Slate Floor
  const floorGeo = new THREE.BoxGeometry(W, 0.6, D);
  const floorMat = new THREE.MeshStandardMaterial({
    color: 0x1e2836,
    roughness: 0.78,
    metalness: 0.14,
  });
  const floorMesh = new THREE.Mesh(floorGeo, floorMat);
  floorMesh.position.y = -0.3;
  floorMesh.receiveShadow = true;
  arenaGroup.add(floorMesh);

  // Subtle Territory Floor Zones & Center Line
  const zoneWidth = mapData.half_w * 0.48;
  const zoneOffset = mapData.half_w * 0.75;
  const zoneGeo = new THREE.PlaneGeometry(zoneWidth, D - 1.2);
  zoneGeo.rotateX(-Math.PI * 0.5);
  const blueZone = new THREE.Mesh(
    zoneGeo,
    new THREE.MeshStandardMaterial({ color: 0x18324d, roughness: 0.84 })
  );
  blueZone.position.set(-zoneOffset, 0.01, 0);
  blueZone.receiveShadow = true;
  arenaGroup.add(blueZone);

  const amberZone = new THREE.Mesh(
    zoneGeo,
    new THREE.MeshStandardMaterial({ color: 0x38251c, roughness: 0.84 })
  );
  amberZone.position.set(zoneOffset, 0.01, 0);
  amberZone.receiveShadow = true;
  arenaGroup.add(amberZone);

  const midLineGeo = new THREE.PlaneGeometry(0.18, D - 2.0);
  midLineGeo.rotateX(-Math.PI * 0.5);
  const midLine = new THREE.Mesh(
    midLineGeo,
    new THREE.MeshBasicMaterial({ color: 0x475569, transparent: true, opacity: 0.65 })
  );
  midLine.position.set(0, 0.015, 0);
  arenaGroup.add(midLine);

  // Perimeter Stadium Retaining Walls
  const wallMat = new THREE.MeshStandardMaterial({ color: 0x293548, roughness: 0.68, metalness: 0.22 });
  const wallSpecs = [
    { x: 0, z: -mapData.half_d - 0.35, w: W + 1.4, d: 0.7, h: 1.1 },
    { x: 0, z: mapData.half_d + 0.35, w: W + 1.4, d: 0.7, h: 1.1 },
    { x: -mapData.half_w - 0.35, z: 0, w: 0.7, d: D, h: 1.1 },
    { x: mapData.half_w + 0.35, z: 0, w: 0.7, d: D, h: 1.1 },
  ];
  for (const ws of wallSpecs) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(ws.w, ws.h, ws.d), wallMat);
    m.position.set(ws.x, ws.h * 0.5 - 0.15, ws.z);
    m.castShadow = true;
    m.receiveShadow = true;
    arenaGroup.add(m);
  }

  // Architectural Cover Obstacles
  const coverMat = new THREE.MeshStandardMaterial({ color: 0x39485e, roughness: 0.58, metalness: 0.2 });
  const capMat = new THREE.MeshStandardMaterial({ color: 0x4e617d, roughness: 0.46, metalness: 0.26 });

  for (const obs of mapData.obstacles) {
    const grp = new THREE.Group();
    const body = new THREE.Mesh(new THREE.BoxGeometry(obs.w, obs.h, obs.d), coverMat);
    body.position.y = obs.h * 0.5;
    body.castShadow = true;
    body.receiveShadow = true;
    grp.add(body);

    const cap = new THREE.Mesh(new THREE.BoxGeometry(obs.w + 0.14, 0.14, obs.d + 0.14), capMat);
    cap.position.y = obs.h + 0.04;
    cap.castShadow = true;
    grp.add(cap);

    grp.position.set(obs.x, 0, obs.z);
    arenaGroup.add(grp);
  }

  // Team Base Pedestals & 3D Flags
  for (const team of ['blue', 'amber']) {
    const [bx, bz] = mapData.bases[team];
    const col = team === 'blue' ? COL_COBALT : COL_AMBER;

    const ped = new THREE.Mesh(
      new THREE.CylinderGeometry(2.15, 2.4, 0.18, 28),
      new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.5, metalness: 0.35 })
    );
    ped.position.set(bx, 0.09, bz);
    ped.receiveShadow = true;
    arenaGroup.add(ped);

    const baseRingGeo = new THREE.RingGeometry(1.9, 2.15, 32);
    baseRingGeo.rotateX(-Math.PI * 0.5);
    const baseRing = new THREE.Mesh(
      baseRingGeo,
      new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide, transparent: true, opacity: 0.8 })
    );
    baseRing.position.set(bx, 0.19, bz);
    arenaGroup.add(baseRing);

    // Flag Assembly
    const flagGrp = new THREE.Group();
    const pole = new THREE.Mesh(
      new THREE.CylinderGeometry(0.055, 0.055, 2.5, 10),
      new THREE.MeshStandardMaterial({ color: 0xe2e8f0, metalness: 0.7, roughness: 0.25 })
    );
    pole.position.y = 1.25;
    pole.castShadow = true;
    flagGrp.add(pole);

    const clothGeo = new THREE.PlaneGeometry(1.15, 0.68, 6, 2);
    const clothMat = new THREE.MeshStandardMaterial({
      color: col,
      emissive: col,
      emissiveIntensity: 0.35,
      side: THREE.DoubleSide,
      roughness: 0.4,
    });
    const cloth = new THREE.Mesh(clothGeo, clothMat);
    cloth.position.set(0.58, 2.12, 0);
    cloth.castShadow = true;
    flagGrp.add(cloth);

    const dropRingGeo = new THREE.RingGeometry(1.0, 1.25, 24);
    dropRingGeo.rotateX(-Math.PI * 0.5);
    const dropRing = new THREE.Mesh(
      dropRingGeo,
      new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.0, side: THREE.DoubleSide })
    );
    dropRing.position.y = 0.08;
    flagGrp.add(dropRing);

    flagGrp.position.set(bx, 0.18, bz);
    scene.add(flagGrp);
    flagVisuals.set(team, { group: flagGrp, cloth, clothGeo, dropRing, baseRing });
  }

  // Interactive Boost & Repair Pads
  for (const pad of mapData.pads) {
    const isBoost = pad.kind === 'boost';
    const col = isBoost ? COL_BOOST : COL_EMERALD;
    const pGrp = new THREE.Group();

    const plate = new THREE.Mesh(
      new THREE.CylinderGeometry(pad.radius, pad.radius + 0.15, 0.1, 20),
      new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.5, metalness: 0.4 })
    );
    plate.position.y = 0.05;
    pGrp.add(plate);

    const rGeo = new THREE.RingGeometry(pad.radius * 0.62, pad.radius * 0.88, isBoost ? 6 : 20);
    rGeo.rotateX(-Math.PI * 0.5);
    const ring = new THREE.Mesh(
      rGeo,
      new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide, transparent: true, opacity: 0.85 })
    );
    ring.position.y = 0.12;
    pGrp.add(ring);

    const crystal = new THREE.Mesh(
      isBoost ? new THREE.ConeGeometry(0.32, 0.65, 4) : new THREE.OctahedronGeometry(0.36, 0),
      new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.55, roughness: 0.25 })
    );
    crystal.position.y = 0.65;
    if (isBoost) crystal.rotation.x = Math.PI * 0.5;
    pGrp.add(crystal);

    pGrp.position.set(pad.x, 0, pad.z);
    scene.add(pGrp);
    padVisuals.set(pad.id, { group: pGrp, crystal, ring, kind: pad.kind });
  }
}

function getOrCreateAgentVisual(agent) {
  if (agentVisuals.has(agent.id)) return agentVisuals.get(agent.id);

  const isBlue = agent.team === 'blue';
  const col = isBlue ? COL_COBALT : COL_AMBER;

  const group = new THREE.Group();
  group.userData.agentId = agent.id;

  // Selection ring on ground
  const selGeo = new THREE.RingGeometry(1.02, 1.18, 28);
  selGeo.rotateX(-Math.PI * 0.5);
  const selRing = new THREE.Mesh(
    selGeo,
    new THREE.MeshBasicMaterial({ color: 0xf8fafc, side: THREE.DoubleSide, transparent: true, opacity: 0.0 })
  );
  selRing.position.y = 0.05;
  group.add(selRing);

  // Boost aura ring
  const boostGeo = new THREE.RingGeometry(0.82, 0.96, 24);
  boostGeo.rotateX(-Math.PI * 0.5);
  const boostRing = new THREE.Mesh(
    boostGeo,
    new THREE.MeshBasicMaterial({ color: COL_BOOST, side: THREE.DoubleSide, transparent: true, opacity: 0.0 })
  );
  boostRing.position.y = 0.08;
  group.add(boostRing);

  // Lower hover base
  const baseChassis = new THREE.Mesh(
    new THREE.CylinderGeometry(0.58, 0.68, 0.34, 16),
    new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.5, roughness: 0.4 })
  );
  baseChassis.position.y = 0.24;
  baseChassis.castShadow = true;
  baseChassis.userData.agentId = agent.id;
  group.add(baseChassis);

  // Team Armored Torso
  const torso = new THREE.Mesh(
    new THREE.CylinderGeometry(0.46, 0.56, 0.62, 16),
    new THREE.MeshStandardMaterial({ color: col, roughness: 0.38, metalness: 0.22 })
  );
  torso.position.y = 0.72;
  torso.castShadow = true;
  torso.userData.agentId = agent.id;
  group.add(torso);

  // Articulated Upper Turret & Visor
  const turret = new THREE.Group();
  turret.position.y = 1.16;

  const headMesh = new THREE.Mesh(
    new THREE.BoxGeometry(0.62, 0.38, 0.58),
    new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.35, metalness: 0.3 })
  );
  headMesh.castShadow = true;
  headMesh.userData.agentId = agent.id;
  turret.add(headMesh);

  const visor = new THREE.Mesh(
    new THREE.BoxGeometry(0.16, 0.16, 0.44),
    new THREE.MeshBasicMaterial({ color: col })
  );
  visor.position.set(0.27, 0.03, 0);
  turret.add(visor);

  // Pulse Blaster Barrel
  const barrel = new THREE.Mesh(
    new THREE.CylinderGeometry(0.075, 0.095, 0.62, 10),
    new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.65, roughness: 0.3 })
  );
  barrel.rotation.z = Math.PI * 0.5;
  barrel.position.set(0.45, -0.08, 0.22);
  turret.add(barrel);

  group.add(turret);
  group.position.set(agent.x, agent.y, agent.z);
  scene.add(group);

  // 3D Tactical Waypoint Line & Marker (System-2 visualization)
  const wpMat = new THREE.LineBasicMaterial({
    color: col,
    transparent: true,
    opacity: 0.36,
  });
  const wpPoints = [new THREE.Vector3(agent.x, 0.12, agent.z), new THREE.Vector3(agent.waypoint[0], 0.12, agent.waypoint[1])];
  const wpGeo = new THREE.BufferGeometry().setFromPoints(wpPoints);
  const wpLine = new THREE.Line(wpGeo, wpMat);
  scene.add(wpLine);

  const wpMarkerGeo = new THREE.RingGeometry(0.28, 0.42, 16);
  wpMarkerGeo.rotateX(-Math.PI * 0.5);
  const wpMarker = new THREE.Mesh(
    wpMarkerGeo,
    new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.42, side: THREE.DoubleSide })
  );
  wpMarker.position.set(agent.waypoint[0], 0.06, agent.waypoint[1]);
  scene.add(wpMarker);

  // Projected HTML World Label
  const labelEl = document.createElement('div');
  labelEl.className = 'bot-label';
  labelEl.innerHTML = `
    <div class="bot-thought"></div>
    <div class="bot-badge"><span class="bot-dot ${agent.team}"></span><span class="bot-id-role"></span></div>
  `;
  labelsContainer.appendChild(labelEl);
  const badgeTextEl = labelEl.querySelector('.bot-id-role');
  const thoughtEl = labelEl.querySelector('.bot-thought');

  const vis = {
    group,
    torso,
    turret,
    selRing,
    boostRing,
    wpLine,
    wpGeo,
    wpMarker,
    labelEl,
    badgeTextEl,
    thoughtEl,
    targetPos: new THREE.Vector3(agent.x, agent.y, agent.z),
    targetAim: agent.aim,
    currAim: agent.aim,
    data: agent,
  };
  agentVisuals.set(agent.id, vis);
  return vis;
}

function spawnRingFx(x, z, colorHex, maxScale = 2.6, duration = 0.45) {
  const mat = new THREE.MeshBasicMaterial({
    color: colorHex,
    transparent: true,
    opacity: 0.9,
    side: THREE.DoubleSide,
  });
  const mesh = new THREE.Mesh(ringFxGeo, mat);
  mesh.position.set(x, 0.18, z);
  scene.add(mesh);
  fxList.push({ mesh, mat, age: 0, duration, maxScale });
}

function handleArenaEvents(events) {
  if (!events || !events.length) return;
  for (const ev of events) {
    if (ev.type === 'hit') {
      spawnRingFx(ev.x, ev.z, ev.team === 'blue' ? COL_COBALT : COL_AMBER, 1.8, 0.28);
    } else if (ev.type === 'wall_spark') {
      spawnRingFx(ev.x, ev.z, 0x94a3b8, 0.9, 0.2);
    } else if (ev.type === 'elimination') {
      spawnRingFx(ev.x, ev.z, 0xf43f5e, 3.6, 0.55);
      tickerText.textContent = `${ev.killer || 'Hazard'} eliminated ${ev.victim}!`;
    } else if (ev.type === 'flag_taken') {
      tickerText.textContent = `${ev.by_agent} stole the ${ev.team.toUpperCase()} flag!`;
    } else if (ev.type === 'flag_returned') {
      tickerText.textContent = `${ev.agent} returned the ${ev.team.toUpperCase()} flag to base!`;
    } else if (ev.type === 'flag_captured') {
      const col = ev.by_team === 'blue' ? COL_COBALT : COL_AMBER;
      const bx = ev.by_team === 'blue' ? -20 : 20;
      spawnRingFx(bx, 0, col, 6.5, 0.85);
      tickerText.textContent = `SCORE! ${ev.by_agent} captured the flag for ${ev.by_team.toUpperCase()}!`;
    } else if (ev.type === 'pad') {
      spawnRingFx(ev.x, ev.z, ev.kind === 'boost' ? COL_BOOST : COL_EMERALD, 2.5, 0.4);
    }
  }
}

function syncFrame(frame) {
  latestFrame = frame;

  // Scoreboard & Clock
  scoreBlueEl.textContent = frame.scores.blue;
  scoreAmberEl.textContent = frame.scores.amber;
  roundDisplayEl.textContent = `Round ${frame.round}`;
  const mins = Math.floor(frame.time_left / 60);
  const secs = Math.floor(frame.time_left % 60);
  clockDisplayEl.textContent = `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  if (frame.total_wins) {
    matchWinsVal.textContent = `${frame.total_wins.blue}-${frame.total_wins.amber}`;
  }

  // Pads
  for (const p of frame.pads) {
    const pv = padVisuals.get(p.id);
    if (!pv) continue;
    pv.crystal.visible = p.active;
    pv.ring.material.opacity = p.active ? 0.85 : 0.16;
  }

  // Agents (rebuild roster strip if team size/ids change)
  const agentKey = frame.agents.map((a) => a.id).join(',');
  if (rosterStrip.dataset.agentKey !== agentKey) {
    rosterStrip.dataset.agentKey = agentKey;
    rosterStrip.innerHTML = frame.agents
      .map(
        (a) =>
          `<button class="roster-btn ${a.team === 'blue' ? 'blue' : 'amber'}${a.id === selectedAgentId ? ' selected' : ''}" data-agent="${a.id}" id="roster-${a.id}" type="button">${a.id}</button>`
      )
      .join('');
    if (!frame.agents.some((a) => a.id === selectedAgentId) && frame.agents.length > 0) {
      selectedAgentId = frame.agents[0].id;
    }
  }
  for (const ag of frame.agents) {
    const vis = getOrCreateAgentVisual(ag);
    vis.data = ag;
    vis.group.visible = ag.alive;
    vis.labelEl.style.opacity = ag.alive ? '1' : '0';

    if (ag.alive) {
      vis.targetPos.set(ag.x, ag.y, ag.z);
      vis.targetAim = ag.aim;
      vis.selRing.material.opacity = ag.id === selectedAgentId ? 0.85 : 0.0;
      vis.boostRing.material.opacity = ag.boosted || ag.dashing ? 0.85 : 0.0;

      // Hull tint brightness feedback
      const hpRatio = Math.max(0.2, Math.min(1.0, ag.hp / 100));
      vis.torso.scale.setScalar(0.92 + 0.08 * hpRatio);

      const roleShort = ag.role.slice(0, 3);
      const ammoTag = ag.ammo !== undefined ? (ag.ammo === 0 ? ' · DRY' : ` · ${ag.ammo}⚡`) : '';
      vis.badgeTextEl.textContent = `${ag.id} · ${roleShort} · ${Math.round(ag.hp)}${ammoTag}`;
      vis.thoughtEl.textContent = ag.carrying_flag ? 'CARRYING FLAG HOME!' : ag.thought;
    }

    // Waypoint visualization
    const showWp = showWaypoints && ag.alive;
    vis.wpLine.visible = showWp;
    vis.wpMarker.visible = showWp;
    if (showWp) {
      const targetWpX = ag.carrying_flag ? (ag.team === 'blue' ? -20 : 20) : ag.waypoint[0];
      const targetWpZ = ag.carrying_flag ? 0 : ag.waypoint[1];
      const posAttr = vis.wpGeo.attributes.position;
      posAttr.setXYZ(0, vis.group.position.x, 0.12, vis.group.position.z);
      posAttr.setXYZ(1, targetWpX, 0.12, targetWpZ);
      posAttr.needsUpdate = true;
      vis.wpMarker.position.set(targetWpX, 0.06, targetWpZ);
    }
  }

  // Flags (attach to carrier or place on ground)
  for (const team of ['blue', 'amber']) {
    const f = frame.flags[team];
    const fv = flagVisuals.get(team);
    if (!f || !fv) continue;
    if (f.carrier_id && agentVisuals.has(f.carrier_id)) {
      const carrierVis = agentVisuals.get(f.carrier_id);
      fv.group.position.set(
        carrierVis.group.position.x - 0.35,
        carrierVis.group.position.y + 0.75,
        carrierVis.group.position.z
      );
      fv.dropRing.material.opacity = 0.0;
    } else {
      fv.group.position.set(f.x, f.at_base ? 0.18 : 0.0, f.z);
      fv.dropRing.material.opacity = f.at_base ? 0.0 : 0.78;
    }
  }

  // Projectiles
  const activeProjIds = new Set();
  for (const p of frame.projectiles) {
    activeProjIds.add(p.id);
    let mesh = projVisuals.get(p.id);
    if (!mesh) {
      mesh = new THREE.Mesh(boltGeo, p.team === 'blue' ? boltMatBlue : boltMatAmber);
      scene.add(mesh);
      projVisuals.set(p.id, mesh);
    }
    mesh.position.set(p.x, p.y, p.z);
    mesh.rotation.y = -Math.atan2(p.vz, p.vx);
  }
  for (const [pid, mesh] of projVisuals.entries()) {
    if (!activeProjIds.has(pid)) {
      scene.remove(mesh);
      projVisuals.delete(pid);
    }
  }

  handleArenaEvents(frame.events);
  updateSelectedAgentInspector();
}

function updateSelectedAgentInspector() {
  if (!latestFrame) return;
  const ag = latestFrame.agents.find((a) => a.id === selectedAgentId);
  if (!ag) return;

  const isBlue = ag.team === 'blue';
  inspTitle.textContent = `${ag.id} (${isBlue ? 'Cobalt' : 'Amber'})`;
  inspTitle.style.color = isBlue ? 'var(--cobalt)' : 'var(--amber)';
  inspRole.textContent = ag.role;
  inspWaypoint.textContent = `(${ag.waypoint[0].toFixed(1)}, ${ag.waypoint[1].toFixed(1)})`;
  inspAggression.textContent = ag.aggression.toFixed(2);
  inspKda.textContent = `${ag.alive ? Math.round(ag.hp) + ' HP' : 'Respawn ' + ag.respawn + 's'} · ${ag.kills}K / ${ag.deaths}D / ${ag.captures}C`;
  inspThought.textContent = ag.thought;

  const pr = ag.probs || {};
  const movePct = Math.round((pr.move_conf ?? 0.35) * 100);
  const firePct = Math.round((pr.fire_prob ?? 0.2) * 100);
  const dashPct = Math.round((pr.dash_prob ?? 0.08) * 100);
  const aimIdx = pr.aim_mode ?? 1;

  inspAimMode.textContent = `Aim: ${AIM_LABELS[aimIdx] || 'Lead'}`;
  barMove.style.width = `${movePct}%`;
  barFire.style.width = `${firePct}%`;
  barDash.style.width = `${dashPct}%`;
  barMove.className = `prob-fill ${isBlue ? '' : 'amber'}`;
  barFire.className = `prob-fill ${isBlue ? '' : 'amber'}`;
  barDash.className = `prob-fill ${isBlue ? '' : 'amber'}`;

  valMove.textContent = `${movePct}%`;
  valFire.textContent = `${firePct}%`;
  valDash.textContent = `${dashPct}%`;
  inspValue.textContent = (pr.value ?? 0).toFixed(2);
}

// --- RL Sparkline Renderer ---
function drawSparkline(history) {
  const w = sparkCanvas.width;
  const h = sparkCanvas.height;
  sparkCtx.clearRect(0, 0, w, h);

  if (!history || history.length < 2) {
    sparkCtx.fillStyle = 'rgba(148, 163, 184, 0.55)';
    sparkCtx.font = '11px JetBrains Mono, monospace';
    sparkCtx.fillText('Click "Train RL" to plot PPO curve', 16, h * 0.56);
    return;
  }

  const vals = history.map((d) => d.reward_per_100t);
  const minV = Math.min(...vals) - 0.15;
  const maxV = Math.max(...vals) + 0.15;
  const span = Math.max(0.3, maxV - minV);

  sparkCtx.strokeStyle = '#22c58b';
  sparkCtx.lineWidth = 2;
  sparkCtx.beginPath();
  vals.forEach((v, idx) => {
    const x = 6 + (idx / (vals.length - 1)) * (w - 12);
    const y = h - 7 - ((v - minV) / span) * (h - 14);
    if (idx === 0) sparkCtx.moveTo(x, y);
    else sparkCtx.lineTo(x, y);
  });
  sparkCtx.stroke();
}

function appendCommsEntry(entry) {
  const div = document.createElement('div');
  div.className = 'comms-item';
  const teamLabel = entry.team === 'blue' ? 'COBALT' : 'AMBER';
  div.innerHTML = `
    <div class="comms-meta">
      <span class="comms-team ${entry.team}">${teamLabel} · R${entry.round}</span>
      <span>${entry.source} · ${entry.latency_ms}ms</span>
    </div>
    <div class="comms-plan">${entry.team_plan}</div>
    <div class="comms-quote">${entry.comms}</div>
  `;
  commsFeed.prepend(div);
  while (commsFeed.children.length > 20) {
    commsFeed.removeChild(commsFeed.lastChild);
  }
}

function syncStatus(status) {
  latestStatus = status;
  modeBlueSelect.value = status.team_modes.blue;
  modeAmberSelect.value = status.team_modes.amber;

  for (const [spd, btn] of Object.entries(speedBtns)) {
    btn.classList.toggle('active', Math.abs(status.speed - Number(spd)) < 0.1);
  }

  rlStepsVal.textContent = (status.rl_stats.total_steps || 0).toLocaleString();
  rlUpdatesVal.textContent = status.rl_stats.updates || 0;
  drawSparkline(status.rl_stats.history || []);

  const bProv = status.commanders.blue.provider;
  const aProv = status.commanders.amber.provider;
  providerSummary.textContent = bProv === aProv ? bProv : `${bProv} / ${aProv}`;

  humanPilotActive = status.human_pilot_id === 'B1';
  pilotB1Btn.classList.toggle('active', humanPilotActive);
  pilotHint.style.display = humanPilotActive ? 'block' : 'none';

  if (commsFeed.children.length === 0 && status.commander_logs) {
    for (const item of status.commander_logs) {
      appendCommsEntry(item);
    }
  }
}

// --- WebSocket Connection ---
function connectWebSocket() {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  ws = new WebSocket(`${proto}//${window.location.host}/ws`);

  ws.onopen = () => {
    connBadge.textContent = 'LIVE · 25Hz';
  };

  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === 'welcome') {
      buildArenaGeometry(msg.map);
      syncStatus(msg.status);
      syncFrame(msg.frame);
    } else if (msg.type === 'frame') {
      syncFrame(msg.data);
    } else if (msg.type === 'status') {
      syncStatus(msg.status);
    } else if (msg.type === 'commander_update') {
      appendCommsEntry(msg.entry);
    } else if (msg.type === 'training_state') {
      trainRlBtn.disabled = msg.is_training;
      trainRlBtn.textContent = msg.is_training ? 'Training CPU PPO...' : 'Train RL (+18k)';
    } else if (msg.type === 'training_complete') {
      trainRlBtn.disabled = false;
      trainRlBtn.textContent = 'Train RL (+18k)';
      syncStatus(msg.status);
      const m = msg.metrics;
      tickerText.textContent = `PPO Trained +${m.updates_added} updates (${m.steps_per_sec} steps/s on CPU) · Avg Reward ${m.mean_reward_100t}`;
    } else if (msg.type === 'round_end') {
      syncStatus(msg.status);
      const w = msg.summary.winner.toUpperCase();
      tickerText.textContent = `Round ${msg.summary.round} complete — Winner: ${w}! Meta-Coach updated RL focus.`;
    }
  };

  ws.onclose = () => {
    connBadge.textContent = 'Reconnecting...';
    setTimeout(connectWebSocket, 1500);
  };
}

// --- REST Helpers & UI Events ---
async function postJson(url, body = {}) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  return res.json();
}

for (const [spd, btn] of Object.entries(speedBtns)) {
  btn.addEventListener('click', () => postJson('/api/speed', { speed: Number(spd) }));
}

modeBlueSelect.addEventListener('change', () => {
  postJson('/api/config', { team: 'blue', mode: modeBlueSelect.value });
});

modeAmberSelect.addEventListener('change', () => {
  postJson('/api/config', { team: 'amber', mode: modeAmberSelect.value });
});

trainRlBtn.addEventListener('click', () => {
  trainRlBtn.disabled = true;
  trainRlBtn.textContent = 'Training CPU PPO...';
  postJson('/api/train', { updates: 8 });
});

resetRlBtn.addEventListener('click', async () => {
  await postJson('/api/reset_rl');
  tickerText.textContent = 'RL policy wiped to untrained rookie weights — watch agents re-learn via Train RL!';
});

resetMatchBtn.addEventListener('click', async () => {
  await postJson('/api/reset_match');
  tickerText.textContent = 'Match scoreboard and arena reset.';
});

toggleWaypointsBtn.addEventListener('click', () => {
  showWaypoints = !showWaypoints;
  toggleWaypointsBtn.classList.toggle('active', showWaypoints);
});

togglePanelsBtn.addEventListener('click', () => {
  leftDrawer.classList.toggle('collapsed');
  rightDrawer.classList.toggle('collapsed');
});

cameraModeSelect.addEventListener('change', () => {
  cameraMode = cameraModeSelect.value;
  const hw = latestMapData ? latestMapData.half_w : 24;
  const camDist = Math.max(34, hw * 1.45);
  if (cameraMode === 'overhead') {
    camera.position.set(0, camDist * 1.32, 4);
    controls.target.set(0, 0, 0);
  } else if (cameraMode === 'orbit') {
    camera.position.set(0, camDist * 0.88, camDist * 0.98);
    controls.target.set(0, 0.5, 0);
  }
});

function selectAgent(aid) {
  selectedAgentId = aid;
  document.querySelectorAll('.roster-btn').forEach((b) => {
    b.classList.toggle('selected', b.dataset.agent === aid);
  });
  updateSelectedAgentInspector();
}

rosterStrip.addEventListener('click', (e) => {
  const btn = e.target.closest('.roster-btn');
  if (btn) selectAgent(btn.dataset.agent);
});

// 3D Raycast Bot Selection & Mouse Ground Aiming
const raycaster = new THREE.Raycaster();
const pointerNDC = new THREE.Vector2();
const aimPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -0.9);
const mouseWorldPt = new THREE.Vector3();

canvas.addEventListener('pointermove', (e) => {
  pointerNDC.x = (e.clientX / window.innerWidth) * 2 - 1;
  pointerNDC.y = -(e.clientY / window.innerHeight) * 2 + 1;
  raycaster.setFromCamera(pointerNDC, camera);
  raycaster.ray.intersectPlane(aimPlane, mouseWorldPt);
});

canvas.addEventListener('pointerdown', (e) => {
  if (humanPilotActive && e.button === 0) {
    humanKeys.mouseDown = true;
    return;
  }
  pointerNDC.x = (e.clientX / window.innerWidth) * 2 - 1;
  pointerNDC.y = -(e.clientY / window.innerHeight) * 2 + 1;
  raycaster.setFromCamera(pointerNDC, camera);
  const meshes = [];
  agentVisuals.forEach((v) => meshes.push(...v.group.children));
  const hits = raycaster.intersectObjects(meshes, true);
  for (const h of hits) {
    let obj = h.object;
    while (obj && !obj.userData.agentId) obj = obj.parent;
    if (obj && obj.userData.agentId) {
      selectAgent(obj.userData.agentId);
      break;
    }
  }
});

window.addEventListener('pointerup', () => {
  humanKeys.mouseDown = false;
});

// --- Optional Human Pilot Controls for B1 ---
const humanKeys = { w: false, a: false, s: false, d: false, space: false, shift: false, mouseDown: false };

pilotB1Btn.addEventListener('click', () => {
  humanPilotActive = !humanPilotActive;
  if (humanPilotActive) selectAgent('B1');
  controls.enabled = !humanPilotActive;
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: 'human_pilot', enabled: humanPilotActive, agent_id: 'B1' }));
  }
});

window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  const k = e.key.toLowerCase();
  if (k === 'w') humanKeys.w = true;
  if (k === 'a') humanKeys.a = true;
  if (k === 's') humanKeys.s = true;
  if (k === 'd') humanKeys.d = true;
  if (k === ' ') humanKeys.space = true;
  if (k === 'shift') humanKeys.shift = true;
});

window.addEventListener('keyup', (e) => {
  const k = e.key.toLowerCase();
  if (k === 'w') humanKeys.w = false;
  if (k === 'a') humanKeys.a = false;
  if (k === 's') humanKeys.s = false;
  if (k === 'd') humanKeys.d = false;
  if (k === ' ') humanKeys.space = false;
  if (k === 'shift') humanKeys.shift = false;
});

setInterval(() => {
  if (!humanPilotActive || !ws || ws.readyState !== WebSocket.OPEN) return;
  const dx = (humanKeys.d ? 1 : 0) - (humanKeys.a ? 1 : 0);
  const dz = (humanKeys.s ? 1 : 0) - (humanKeys.w ? 1 : 0);
  let moveIdx = 0;
  if (dx === 1 && dz === 0) moveIdx = 1;
  else if (dx === 1 && dz === -1) moveIdx = 2;
  else if (dx === 0 && dz === -1) moveIdx = 3;
  else if (dx === -1 && dz === -1) moveIdx = 4;
  else if (dx === -1 && dz === 0) moveIdx = 5;
  else if (dx === -1 && dz === 1) moveIdx = 6;
  else if (dx === 0 && dz === 1) moveIdx = 7;
  else if (dx === 1 && dz === 1) moveIdx = 8;

  let aimAngle = 0;
  const b1 = agentVisuals.get('B1');
  if (b1) {
    aimAngle = Math.atan2(mouseWorldPt.z - b1.group.position.z, mouseWorldPt.x - b1.group.position.x);
  }
  ws.send(
    JSON.stringify({
      type: 'human_input',
      move_idx: moveIdx,
      aim_angle: aimAngle,
      fire: humanKeys.mouseDown || humanKeys.space,
      dash: humanKeys.shift,
    })
  );
}, 40);

// --- LLM Provider Configuration Modal ---
openLlmModalBtn.addEventListener('click', () => llmModal.classList.remove('hidden'));
closeLlmModalBtn.addEventListener('click', () => llmModal.classList.add('hidden'));

saveLlmModalBtn.addEventListener('click', async () => {
  const target = llmTeamSelect.value;
  const teams = target === 'both' ? ['blue', 'amber'] : [target];
  for (const t of teams) {
    await postJson('/api/config', {
      team: t,
      mode: 'hybrid',
      provider: llmProviderSelect.value,
      model: llmModelInput.value.trim(),
      api_key: llmKeyInput.value.trim(),
      base_url: llmUrlInput.value.trim(),
    });
  }
  llmKeyInput.value = '';
  llmModal.classList.add('hidden');
  tickerText.textContent = `Updated System-2 Commander provider to ${llmProviderSelect.value}.`;
});

// --- 60 FPS Render & Smooth Interpolation Loop ---
const clock = new THREE.Clock();
const projVec = new THREE.Vector3();

function shortestAngleLerp(curr, target, alpha) {
  let diff = ((target - curr + Math.PI) % (Math.PI * 2)) - Math.PI;
  if (diff < -Math.PI) diff += Math.PI * 2;
  return curr + diff * alpha;
}

function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(0.08, clock.getDelta());
  const elapsed = clock.elapsedTime;
  const smoothAlpha = Math.min(1.0, dt * 16.0);

  // Smoothly interpolate agents & project 3D labels
  agentVisuals.forEach((vis) => {
    if (!vis.group.visible) return;
    vis.group.position.lerp(vis.targetPos, smoothAlpha);
    // Subtle hover bob
    vis.torso.position.y = 0.72 + Math.sin(elapsed * 5.0 + vis.group.position.x) * 0.03;
    vis.currAim = shortestAngleLerp(vis.currAim, vis.targetAim, smoothAlpha);
    vis.turret.rotation.y = -vis.currAim;

    // Project 3D head position to 2D screen label
    projVec.set(vis.group.position.x, vis.group.position.y + 1.85, vis.group.position.z);
    projVec.project(camera);
    if (projVec.z < 1.0) {
      const sx = (projVec.x * 0.5 + 0.5) * window.innerWidth;
      const sy = (-projVec.y * 0.5 + 0.5) * window.innerHeight;
      vis.labelEl.style.transform = `translate(-50%, -100%) translate(${sx.toFixed(1)}px, ${sy.toFixed(1)}px)`;
    }
  });

  // Wave 3D flag cloths & spin pedestal/pad crystals
  flagVisuals.forEach((fv, team) => {
    const pos = fv.clothGeo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const u = pos.getX(i) + 0.575;
      pos.setZ(i, Math.sin(elapsed * 7.5 - u * 4.2 + (team === 'blue' ? 0 : 2)) * 0.11 * u);
    }
    pos.needsUpdate = true;
    fv.baseRing.rotation.z = elapsed * 0.6;
  });

  padVisuals.forEach((pv) => {
    pv.crystal.rotation.y = elapsed * 2.2;
    pv.crystal.position.y = 0.65 + Math.sin(elapsed * 3.5) * 0.08;
    pv.ring.rotation.z = -elapsed * 0.9;
  });

  // Update transient shockwave FX
  for (let i = fxList.length - 1; i >= 0; i--) {
    const fx = fxList[i];
    fx.age += dt;
    const t = fx.age / fx.duration;
    if (t >= 1.0) {
      scene.remove(fx.mesh);
      fx.mat.dispose();
      fxList.splice(i, 1);
    } else {
      const s = 1.0 + t * fx.maxScale;
      fx.mesh.scale.set(s, 1, s);
      fx.mat.opacity = 0.9 * (1.0 - t);
    }
  }

  // Camera Tracking Modes
  if (cameraMode === 'chase' || humanPilotActive) {
    const targetVis = agentVisuals.get(humanPilotActive ? 'B1' : selectedAgentId);
    if (targetVis && targetVis.group.visible) {
      const p = targetVis.group.position;
      const desiredTarget = new THREE.Vector3(p.x, 0.9, p.z);
      controls.target.lerp(desiredTarget, dt * 7.0);
      const desiredCam = new THREE.Vector3(p.x, 16.5, p.z + 15.5);
      camera.position.lerp(desiredCam, dt * 4.5);
    }
  } else if (cameraMode === 'action' && latestFrame) {
    const carrier = latestFrame.agents.find((a) => a.carrying_flag && a.alive);
    const focusX = carrier ? carrier.x * 0.65 : 0;
    const focusZ = carrier ? carrier.z * 0.65 : 0;
    controls.target.lerp(new THREE.Vector3(focusX, 0.5, focusZ), dt * 3.5);
  }

  controls.update();
  renderer.render(scene, camera);
}

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

connectWebSocket();
animate();
