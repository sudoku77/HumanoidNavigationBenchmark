// three.js view of the MuJoCo model (z-up, MuJoCo world coordinates), with the overlays the
// C++ simulator draws: height scan points (orange), planned contacts (green), the joystick goal
// (green sphere 0.5 m above the base) with a yellow heading arrow, and the follow camera.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const GEOM = { PLANE: 0, HFIELD: 1, SPHERE: 2, CAPSULE: 3, ELLIPSOID: 4, CYLINDER: 5, BOX: 6, MESH: 7 };

// follow camera: distance, elevation and position smoothing as in simulate.cc UpdateFollowCamera;
// the yaw only changes by dragging or while the align key is held
const CAM = {
  distance: 3.0, elevation: -15 * Math.PI / 180, posTau: 0.15, heightTau: 0.5,
  initYaw: 0.0, alignTau: 0.25, yawMaxRate: 180 * Math.PI / 180,
};
const GOAL = { distPerUnit: 1.0, heightOffset: 0.5, radius: 0.06, arrowLength: 0.3, arrowWidth: 0.02 };

function checkerTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 1024;
  const g = c.getContext('2d');
  const a = 'rgb(51,77,102)', b = 'rgb(26,51,77)';
  for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) {
    g.fillStyle = (i + j) % 2 ? a : b;
    g.fillRect(i * 128, j * 128, 128, 128);
  }
  g.strokeStyle = 'rgba(204,204,204,0.6)';
  g.lineWidth = 2;
  g.strokeRect(0, 0, 256, 256);
  g.beginPath(); g.moveTo(128, 0); g.lineTo(128, 256); g.moveTo(0, 128); g.lineTo(256, 128); g.stroke();
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

export class Renderer {
  constructor(parent) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    parent.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x000000);
    this.scene.fog = new THREE.Fog(0x000000, 25, 90);
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.05, 300);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(-7, -1, 1.5);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.follow = true;

    this.scene.add(new THREE.HemisphereLight(0xdde8ff, 0x334455, 8.4));
    this.sun = new THREE.DirectionalLight(0xffffff, 2.2);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    const sc = this.sun.shadow.camera;
    sc.left = sc.bottom = -6; sc.right = sc.top = 6; sc.near = 0.5; sc.far = 40;
    this.scene.add(this.sun, this.sun.target);

    this.world = new THREE.Group();
    this.scene.add(this.world);
    this.makeOverlays();
    this.resize();
    addEventListener('resize', () => this.resize());
  }

  resize() {
    const el = this.renderer.domElement.parentElement;
    const w = el.clientWidth, h = el.clientHeight;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / Math.max(h, 1);
    this.camera.updateProjectionMatrix();
  }

  makeOverlays() {
    const sphere = new THREE.SphereGeometry(1, 12, 8);
    const mat = (c, o = 1) => new THREE.MeshBasicMaterial({ color: c, transparent: o < 1, opacity: o, depthWrite: o >= 1 });
    this.scanPts = new THREE.InstancedMesh(sphere, mat(new THREE.Color(0.95, 0.45, 0.1), 0.7), 187);
    this.contactPts = new THREE.InstancedMesh(sphere, mat(new THREE.Color(0.1, 0.9, 0.2), 0.85), 16);
    this.goal = new THREE.Mesh(new THREE.SphereGeometry(GOAL.radius, 20, 14), mat(new THREE.Color(0.1, 0.85, 0.1), 0.9));
    const arrow = new THREE.Group();
    const yellow = new THREE.MeshBasicMaterial({ color: new THREE.Color(1.0, 0.9, 0.0) });
    const shaftLen = GOAL.arrowLength * 0.75;
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(GOAL.arrowWidth / 2, GOAL.arrowWidth / 2, shaftLen, 12), yellow);
    shaft.rotation.z = -Math.PI / 2; shaft.position.x = shaftLen / 2;
    const head = new THREE.Mesh(new THREE.ConeGeometry(GOAL.arrowWidth * 1.4, GOAL.arrowLength - shaftLen, 16), yellow);
    head.rotation.z = -Math.PI / 2; head.position.x = shaftLen + (GOAL.arrowLength - shaftLen) / 2;
    arrow.add(shaft, head);
    this.arrow = arrow;
    for (const o of [this.scanPts, this.contactPts, this.goal, this.arrow]) { o.visible = false; o.frustumCulled = false; this.scene.add(o); }
  }

  // Build three.js objects for every visible geom of a freshly loaded model.
  build(mj, model) {
    for (const c of [...this.world.children]) {
      this.world.remove(c);
      c.traverse?.((o) => { o.geometry?.dispose(); o.material?.map?.dispose(); o.material?.dispose(); });
    }
    this.model = model;
    const m = model;
    const pelvis = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY.value, 'pelvis');
    this.pelvisId = pelvis;
    const rootOf = m.body_rootid, gb = m.geom_bodyid, gt = m.geom_type, gs = m.geom_size, grp = m.geom_group;
    const rgbaG = m.geom_rgba, matid = m.geom_matid, rgbaM = m.mat_rgba, meshOf = m.geom_dataid;
    const meshCache = new Map();
    this.dynamic = [];
    // Robot links have a visual geom (group 1) and a collision copy of the same mesh (group 0):
    // draw the visual one. Group-0 mesh geoms with no visual copy on the same body (the sphere
    // hands) are drawn too. A copy is a mesh with the same vertex count, which also catches
    // scaled collision variants of a visual mesh.
    const vertNum = m.mesh_vertnum;
    const visualMesh = new Set();
    for (let g = 0; g < m.ngeom; g++) {
      if (grp[g] === 1 && gt[g] === GEOM.MESH) visualMesh.add(`${gb[g]}:${vertNum[meshOf[g]]}`);
    }
    const drawRobotGeom = (g) => grp[g] === 1
      || (grp[g] === 0 && gt[g] === GEOM.MESH && !visualMesh.has(`${gb[g]}:${vertNum[meshOf[g]]}`));
    for (let g = 0; g < m.ngeom; g++) {
      const body = gb[g];
      const robot = pelvis >= 0 && rootOf[body] === rootOf[pelvis];
      if (robot ? !drawRobotGeom(g) : grp[g] > 2) continue;  // robot visuals + hands / scene geoms
      let rgba = [rgbaG[4 * g], rgbaG[4 * g + 1], rgbaG[4 * g + 2], rgbaG[4 * g + 3]];
      if (matid[g] >= 0) { const k = matid[g] * 4; rgba = [rgbaM[k], rgbaM[k + 1], rgbaM[k + 2], rgbaM[k + 3]]; }
      if (rgba[3] <= 0) continue;
      const s = [gs[3 * g], gs[3 * g + 1], gs[3 * g + 2]];
      let geo;
      const type = gt[g];
      if (type === GEOM.PLANE) geo = new THREE.PlaneGeometry(400, 400);
      else if (type === GEOM.SPHERE) geo = robot ? new THREE.SphereGeometry(s[0], 24, 16) : new THREE.SphereGeometry(s[0], 64, 32);
      else if (type === GEOM.ELLIPSOID) geo = new THREE.SphereGeometry(1, 24, 16).scale(s[0], s[1], s[2]);
      else if (type === GEOM.CAPSULE) geo = new THREE.CapsuleGeometry(s[0], 2 * s[1], 8, 16).rotateX(Math.PI / 2);
      else if (type === GEOM.CYLINDER) geo = new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], robot ? 24 : 64).rotateX(Math.PI / 2);
      else if (type === GEOM.BOX) geo = new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]);
      else if (type === GEOM.MESH) {
        const id = meshOf[g];
        if (!meshCache.has(id)) meshCache.set(id, this.meshGeometry(m, id, !robot));  // terrain prisms: flat faces
        geo = meshCache.get(id);
      } else continue;
      let material;
      if (type === GEOM.PLANE) {
        const tex = checkerTexture();
        tex.repeat.set(200, 200);
        material = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.9, metalness: 0.0 });
      } else {
        material = new THREE.MeshStandardMaterial({
          color: new THREE.Color(rgba[0], rgba[1], rgba[2]), roughness: robot ? 0.45 : 0.85, metalness: robot ? 0.15 : 0.0,
          transparent: rgba[3] < 1, opacity: rgba[3],
        });
      }
      const mesh = new THREE.Mesh(geo, material);
      mesh.matrixAutoUpdate = false;
      mesh.castShadow = type !== GEOM.PLANE && rgba[3] >= 1;
      mesh.receiveShadow = !robot;
      mesh.userData.geom = g;
      this.world.add(mesh);
      if (body !== 0) this.dynamic.push(mesh);
      else this.staticMeshes = true;
    }
    this.camState = null;
  }

  meshGeometry(m, id, flat = false) {
    const va = m.mesh_vertadr[id], vn = m.mesh_vertnum[id], fa = m.mesh_faceadr[id], fn = m.mesh_facenum[id];
    const verts = m.mesh_vert.slice(3 * va, 3 * (va + vn));
    const faces = m.mesh_face.slice(3 * fa, 3 * (fa + fn));
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(verts), 3));
    geo.setIndex(new THREE.BufferAttribute(Uint32Array.from(faces), 1));
    const out = flat ? geo.toNonIndexed() : geo;  // unshared vertices -> one normal per face
    out.computeVertexNormals();
    return out;
  }

  setGeomMatrix(mesh, xpos, xmat) {
    const g = mesh.userData.geom, p = 3 * g, r = 9 * g;
    mesh.matrix.set(
      xmat[r], xmat[r + 1], xmat[r + 2], xpos[p],
      xmat[r + 3], xmat[r + 4], xmat[r + 5], xpos[p + 1],
      xmat[r + 6], xmat[r + 7], xmat[r + 8], xpos[p + 2],
      0, 0, 0, 1);
    mesh.matrixWorldNeedsUpdate = true;
  }

  // Robot heading that stays defined when lying down (same as the C++ follow camera)
  static heading(xmat, b, fallback) {
    const r = 9 * b;
    const fx = xmat[r] - xmat[r + 6] * xmat[r + 2];
    const fy = xmat[r + 3] - xmat[r + 6] * xmat[r + 5];
    return fx * fx + fy * fy > 1e-6 ? Math.atan2(fy, fx) : fallback;
  }

  update(sim, ctrl, opts, dtWall) {
    const d = sim.data;
    const xpos = d.geom_xpos, xmat = d.geom_xmat;
    if (this.staticPending !== this.model) {        // world geoms: place once per model
      for (const c of this.world.children) if (!this.dynamic.includes(c)) this.setGeomMatrix(c, xpos, xmat);
      this.staticPending = this.model;
    }
    for (const mesh of this.dynamic) this.setGeomMatrix(mesh, xpos, xmat);

    const imu = sim.imu();
    const base = imu.pos;
    const yawEuler = Math.atan2(2 * (imu.quat[0] * imu.quat[3] + imu.quat[1] * imu.quat[2]),
      1 - 2 * (imu.quat[2] * imu.quat[2] + imu.quat[3] * imu.quat[3]));
    const m4 = new THREE.Matrix4();

    // height scan points (where the last scan was sampled)
    const showScan = opts.scan && ctrl.state === 'velocity' && sim.scanPose;
    this.scanPts.visible = !!showScan;
    if (showScan) {
      const hs = sim.cfg.height_scan, p = sim.scanPose, c = Math.cos(p.yaw), s = Math.sin(p.yaw), r = hs.resolution * 0.25;
      let k = 0;
      for (let yi = 0; yi < sim.ny; yi++) for (let xi = 0; xi < sim.nx; xi++, k++) {
        const xl = hs.x_min + xi * hs.resolution, yl = hs.y_min + yi * hs.resolution;
        m4.makeScale(r, r, r).setPosition(p.x + c * xl - s * yl, p.y + s * xl + c * yl, sim.scanZ[k]);
        this.scanPts.setMatrixAt(k, m4);
      }
      this.scanPts.count = k;
      this.scanPts.instanceMatrix.needsUpdate = true;
    }

    // planned contacts: base-yaw frame -> world, at the current base pose (as the C++ sim does)
    const cts = ctrl.env.contacts;
    const showContacts = opts.contacts && ctrl.state === 'velocity' && cts;
    this.contactPts.visible = !!showContacts;
    if (showContacts) {
      const c = Math.cos(yawEuler), s = Math.sin(yawEuler), n = Math.min(cts.length / 3, 16);
      for (let i = 0; i < n; i++) {
        const xl = cts[3 * i], yl = cts[3 * i + 1], zl = cts[3 * i + 2];
        m4.makeScale(0.03, 0.03, 0.03).setPosition(base[0] + c * xl - s * yl, base[1] + s * xl + c * yl, base[2] + zl);
        this.contactPts.setMatrixAt(i, m4);
      }
      this.contactPts.count = n;
      this.contactPts.instanceMatrix.needsUpdate = true;
    }

    // joystick goal: sphere at base + offset (0.5 m up) and a heading arrow from it
    const showGoal = opts.goal && ctrl.state === 'velocity';
    this.goal.visible = this.arrow.visible = !!showGoal;
    if (showGoal) {
      const gv = ctrl.env.goalVis;
      const gx = base[0] + GOAL.distPerUnit * gv.x, gy = base[1] + GOAL.distPerUnit * gv.y, gz = base[2] + GOAL.heightOffset;
      this.goal.position.set(gx, gy, gz);
      this.arrow.position.set(gx, gy, gz);
      this.arrow.rotation.set(0, 0, gv.heading);
    }

    // follow camera: position only. The view keeps its own yaw (initially facing the course, +x)
    // and can be orbited by dragging; holding the align key swings it behind the robot's heading.
    const pb = this.pelvisId;
    if (this.follow && pb >= 0) {
      const bx = d.xpos;
      const x = [bx[3 * pb], bx[3 * pb + 1], bx[3 * pb + 2]];
      let st = this.camState;
      const dt = Math.min(Math.max(dtWall, 0), 0.1);
      if (!st) {
        st = this.camState = { look: x.slice() };
        const ce = Math.cos(CAM.elevation), se = Math.sin(CAM.elevation);
        const fwd = [ce * Math.cos(CAM.initYaw), ce * Math.sin(CAM.initYaw), se];
        this.controls.target.set(x[0], x[1], x[2]);
        this.camera.position.set(x[0] - CAM.distance * fwd[0], x[1] - CAM.distance * fwd[1], x[2] - CAM.distance * fwd[2]);
      } else {
        const axy = 1 - Math.exp(-dt / CAM.posTau), az = 1 - Math.exp(-dt / CAM.heightTau);
        st.look[0] += axy * (x[0] - st.look[0]);
        st.look[1] += axy * (x[1] - st.look[1]);
        st.look[2] += az * (x[2] - st.look[2]);
      }
      // carry the camera along with the look-at point (keeps the user's orbit offset)
      const t = this.controls.target;
      this.camera.position.x += st.look[0] - t.x;
      this.camera.position.y += st.look[1] - t.y;
      this.camera.position.z += st.look[2] - t.z;
      t.set(st.look[0], st.look[1], st.look[2]);
      if (opts.alignYaw) {
        const heading = Renderer.heading(d.xmat, pb, 0);
        const ox = this.camera.position.x - t.x, oy = this.camera.position.y - t.y;
        const r = Math.hypot(ox, oy);
        const cur = Math.atan2(-oy, -ox);                         // direction the camera looks
        const err = Math.atan2(Math.sin(heading - cur), Math.cos(heading - cur));
        let step = (1 - Math.exp(-dt / CAM.alignTau)) * err;
        const maxStep = CAM.yawMaxRate * dt;
        step = Math.min(Math.max(step, -maxStep), maxStep);
        const yaw = cur + step;
        this.camera.position.x = t.x - r * Math.cos(yaw);
        this.camera.position.y = t.y - r * Math.sin(yaw);
      }
    }
    this.controls.update();
    this.sun.position.set(base[0] + 3, base[1] - 4, base[2] + 8);
    this.sun.target.position.set(base[0], base[1], base[2]);
  }

  setFollow(on) {
    this.follow = on;
    if (on) this.camState = null;
  }

  // Back to the initial view: behind the robot, facing the course
  resetCamera() {
    this.camState = null;
  }

  render() { this.renderer.render(this.scene, this.camera); }
}
