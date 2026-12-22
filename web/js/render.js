import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const GEOM = { PLANE: 0, SPHERE: 2, CAPSULE: 3, ELLIPSOID: 4, CYLINDER: 5, BOX: 6, MESH: 7 };

export class Renderer {
  constructor(parent) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    parent.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x17212b);
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.05, 200);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(-11, -9, 4);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    // Keep the navigation map fixed on screen: reset changes only robot qpos.
    this.follow = false;
    this.followPosition = null;
    this.scene.add(new THREE.HemisphereLight(0xe8f2ff, 0x27313b, 2.2));
    const sun = new THREE.DirectionalLight(0xffffff, 2.0);
    sun.position.set(-5, -8, 12);
    this.scene.add(sun);
    this.world = new THREE.Group();
    this.scene.add(this.world);
    this.onResize = () => this.resize();
    addEventListener("resize", this.onResize);
    this.resize();
  }

  resize() {
    const parent = this.renderer.domElement.parentElement;
    const width = parent.clientWidth;
    const height = Math.max(parent.clientHeight, 1);
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
  }

  build(model, cfg) {
    this.model = model;
    this.geoms = [];
    this.dynamicGeoms = [];
    this.staticGeoms = [];
    const robotRoot = model.body_rootid[this.freeBody()];
    const visualMesh = new Set();
    for (let id = 0; id < model.ngeom; id++) {
      const body = model.geom_bodyid[id];
      if (model.body_rootid[body] !== robotRoot || model.geom_group[id] !== 1 || model.geom_type[id] !== GEOM.MESH) continue;
      const mesh = model.geom_dataid[id];
      visualMesh.add(`${body}:${model.mesh_vertnum[mesh]}`);
    }
    for (let id = 0; id < model.ngeom; id++) {
      const body = model.geom_bodyid[id];
      const robot = model.body_rootid[body] === robotRoot;
      if (robot) {
        const mesh = model.geom_dataid[id];
        const collisionMesh = model.geom_type[id] === GEOM.MESH && model.geom_group[id] === 0;
        const isHandOnly = collisionMesh && !visualMesh.has(`${body}:${model.mesh_vertnum[mesh]}`);
        if (model.geom_group[id] !== 1 && !isHandOnly) continue;
      }
      const geometry = this.geometry(model, id);
      if (!geometry) continue;
      const rgba = Array.from(model.geom_rgba.slice(4 * id, 4 * id + 4));
      if (rgba[3] <= 0) continue;
      const material = new THREE.MeshStandardMaterial({
        color: new THREE.Color(rgba[0], rgba[1], rgba[2]),
        transparent: rgba[3] < 1,
        opacity: rgba[3],
        roughness: 0.75,
      });
      const mesh = new THREE.Mesh(geometry, material);
      mesh.matrixAutoUpdate = false;
      mesh.frustumCulled = false;
      mesh.userData.geom = id;
      this.world.add(mesh);
      this.geoms.push(mesh);
      if (model.body_rootid[model.geom_bodyid[id]] === robotRoot) this.dynamicGeoms.push(mesh);
      else this.staticGeoms.push(mesh);
    }
    this.goal = new THREE.Mesh(
      new THREE.CylinderGeometry(cfg.goal_radius, cfg.goal_radius, 0.04, 40),
      new THREE.MeshBasicMaterial({ color: 0x49dc72, transparent: true, opacity: 0.75 }),
    );
    this.goal.rotation.x = Math.PI / 2;
    // HNB goal coordinates inherit the robot root's z.  The web marker is a
    // navigation target on the floor, not a floating root-frame object.
    this.goal.position.set(cfg.goal[0], cfg.goal[1], cfg.goal_marker_z ?? 0.03);
    this.scene.add(this.goal);
    this.controls.target.set(cfg.start[0], cfg.start[1], cfg.start[2]);
    this.camera.position.set(cfg.start[0] - 3, cfg.start[1] - 5, cfg.start[2] + 3);
    this.pelvis = this.freeBody();
    this.followPosition = null;
  }

  freeBody() {
    for (let body = 0; body < this.model.nbody; body++) {
      const joint = this.model.body_jntadr[body];
      if (this.model.body_jntnum[body] > 0 && this.model.jnt_type[joint] === 0) return body;
    }
    return 1;
  }

  geometry(model, id) {
    const type = model.geom_type[id];
    const size = model.geom_size.slice(3 * id, 3 * id + 3);
    if (type === GEOM.PLANE) return new THREE.PlaneGeometry(100, 100);
    if (type === GEOM.SPHERE) return new THREE.SphereGeometry(size[0], 20, 12);
    if (type === GEOM.ELLIPSOID) return new THREE.SphereGeometry(1, 20, 12).scale(...size);
    if (type === GEOM.CAPSULE) return new THREE.CapsuleGeometry(size[0], 2 * size[1], 8, 16).rotateX(Math.PI / 2);
    if (type === GEOM.CYLINDER) return new THREE.CylinderGeometry(size[0], size[0], 2 * size[1], 24).rotateX(Math.PI / 2);
    if (type === GEOM.BOX) return new THREE.BoxGeometry(2 * size[0], 2 * size[1], 2 * size[2]);
    if (type !== GEOM.MESH) return null;
    const mesh = model.geom_dataid[id];
    const vertexAddress = model.mesh_vertadr[mesh];
    const vertexCount = model.mesh_vertnum[mesh];
    const faceAddress = model.mesh_faceadr[mesh];
    const faceCount = model.mesh_facenum[mesh];
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(
      Float32Array.from(model.mesh_vert.slice(3 * vertexAddress, 3 * (vertexAddress + vertexCount))), 3,
    ));
    geometry.setIndex(Array.from(model.mesh_face.slice(3 * faceAddress, 3 * (faceAddress + faceCount))));
    geometry.computeVertexNormals();
    return geometry;
  }

  update(data) {
    // The map is fixed in world coordinates.  Its transform is sampled once;
    // only the robot's geoms are updated after reset/physics stepping.
    if (this.staticModel !== this.model) {
      for (const mesh of this.staticGeoms) this.setGeomMatrix(mesh, data);
      this.staticModel = this.model;
    }
    for (const mesh of this.dynamicGeoms) this.setGeomMatrix(mesh, data);
    if (this.follow && this.pelvis >= 0) {
      const p = 3 * this.pelvis;
      const next = new THREE.Vector3(data.xpos[p], data.xpos[p + 1], data.xpos[p + 2]);
      if (this.followPosition) {
        const delta = next.clone().sub(this.followPosition);
        this.camera.position.add(delta);
        this.controls.target.add(delta);
      }
      this.followPosition = next;
    }
    this.controls.update();
  }

  setGeomMatrix(mesh, data) {
    const geom = mesh.userData.geom;
    const p = 3 * geom;
    const r = 9 * geom;
    mesh.matrix.set(
      data.geom_xmat[r], data.geom_xmat[r + 1], data.geom_xmat[r + 2], data.geom_xpos[p],
      data.geom_xmat[r + 3], data.geom_xmat[r + 4], data.geom_xmat[r + 5], data.geom_xpos[p + 1],
      data.geom_xmat[r + 6], data.geom_xmat[r + 7], data.geom_xmat[r + 8], data.geom_xpos[p + 2],
      0, 0, 0, 1,
    );
    mesh.matrixWorldNeedsUpdate = true;
  }

  render() {
    this.renderer.render(this.scene, this.camera);
  }

  dispose() {
    removeEventListener("resize", this.onResize);
    this.controls.dispose();
    this.world.traverse((object) => {
      object.geometry?.dispose();
      object.material?.map?.dispose();
      object.material?.dispose();
    });
    this.renderer.dispose();
  }
}
