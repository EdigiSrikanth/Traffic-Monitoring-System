// 3D traffic landscape of one place (Reports): the street map as a dark ground, a glowing hexagon
// column per cell (height = traffic, colour = density / speed / volume), the traffic routes as
// light tubes with particles streaming along them at their speed, and the drone's flight path at
// its real altitude. Drag to orbit, scroll to zoom, hover a column for its numbers.
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { mapTiles } from "./FlightMap";
import { bandColor, HEAT_HEX, HeatScale, DEFAULT_SCALE } from "../overlay/heatScale";

export interface SceneData {
  centre: [number, number]; hex_m: number;
  columns: [number, number, number, number | null, number | null][];   // lat, lon, vehicles, density, km/h
  flows: { line: [number, number][]; vehicles: number; kmh: number | null }[];
  routes: [number, number, number][][];                                    // lat, lon, height (m)
}
export type ColourBy = "density" | "speed" | "volume";

const VOLUME = ["#1e3a8a", "#2563eb", "#06b6d4", "#a3e635", "#facc15", "#f97316"];

function tileXY(lat: number, lon: number, z: number) {
  const n = 256 * 2 ** z;
  const s = Math.sin((lat * Math.PI) / 180);
  return [((lon + 180) / 360) * n, (0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI)) * n];
}

/** Map tiles of the box into one canvas, darkened and tinted (the "night ops" ground). */
async function groundCanvas(latMin: number, lonMin: number, latMax: number, lonMax: number) {
  const t = await mapTiles();
  const url = t.satellite_url ?? t.url;
  const z = 18;
  const [x0, y1] = tileXY(latMin, lonMin, z);
  const [x1, y0] = tileXY(latMax, lonMax, z);
  const tx0 = Math.floor(x0 / 256), ty0 = Math.floor(y0 / 256), tx1 = Math.floor(x1 / 256), ty1 = Math.floor(y1 / 256);
  if ((tx1 - tx0 + 1) * (ty1 - ty0 + 1) > 64) return null;
  const c = document.createElement("canvas");
  c.width = (tx1 - tx0 + 1) * 256; c.height = (ty1 - ty0 + 1) * 256;
  const g = c.getContext("2d")!;
  g.fillStyle = "#050a14"; g.fillRect(0, 0, c.width, c.height);
  const jobs: Promise<void>[] = [];
  for (let ty = ty0; ty <= ty1; ty++) for (let tx = tx0; tx <= tx1; tx++) {
    jobs.push(new Promise((res) => {
      const im = new Image();
      im.crossOrigin = "anonymous";
      im.onload = () => { g.drawImage(im, (tx - tx0) * 256, (ty - ty0) * 256); res(); };
      im.onerror = () => res();
      im.src = url.replace("{z}", String(z)).replace("{x}", String(tx)).replace("{y}", String(ty)).replace("{s}", "a");
    }));
  }
  await Promise.all(jobs);
  // night-ops look: desaturate, darken, cyan tint
  const id = g.getImageData(0, 0, c.width, c.height);
  const d = id.data;
  for (let i = 0; i < d.length; i += 4) {
    const l = 0.3 * d[i] + 0.59 * d[i + 1] + 0.11 * d[i + 2];
    const v = Math.pow(l / 255, 1.25) * 255 * 0.55;
    d[i] = v * 0.35; d[i + 1] = v * 0.75; d[i + 2] = v * 1.05 + 10;
  }
  g.putImageData(id, 0, 0);
  // the mosaic's corners in lat/lon
  const n = 256 * 2 ** z;
  const lon = (px: number) => (px / n) * 360 - 180;
  const lat = (py: number) => (Math.atan(Math.sinh(Math.PI * (1 - (2 * py) / n))) * 180) / Math.PI;
  return { canvas: c, west: lon(tx0 * 256), east: lon((tx1 + 1) * 256), north: lat(ty0 * 256), south: lat((ty1 + 1) * 256) };
}

export default function Scene3D({ data, colourBy, scale = DEFAULT_SCALE, showFlows = true, showDrone = true, height = 520, autoRotate = true }: {
  data: SceneData; colourBy: ColourBy; scale?: HeatScale; showFlows?: boolean; showDrone?: boolean; height?: number; autoRotate?: boolean;
}) {
  const host = useRef<HTMLDivElement>(null);
  const [tip, setTip] = useState<{ x: number; y: number; text: string } | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    let dead = false;
    const [lat0, lon0] = data.centre;
    const kx = 111320 * Math.cos((lat0 * Math.PI) / 180), ky = 110574;
    const X = (lon: number) => (lon - lon0) * kx;            // east
    const Z = (lat: number) => -(lat - lat0) * ky;           // three: -z = north

    const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, alpha: false });
    renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
    renderer.setSize(el.clientWidth, height);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#030712");
    scene.fog = new THREE.FogExp2("#030712", 0.0026);
    const cam = new THREE.PerspectiveCamera(45, el.clientWidth / height, 1, 5000);

    // extent of everything
    const pts: [number, number][] = [
      ...data.columns.map((c) => [X(c[1]), Z(c[0])] as [number, number]),
      ...data.flows.flatMap((f) => f.line.map(([la, lo]) => [X(lo), Z(la)] as [number, number])),
    ];
    const xs = pts.map((p) => p[0]), zs = pts.map((p) => p[1]);
    const span = Math.max(60, Math.max(...xs) - Math.min(...xs), Math.max(...zs) - Math.min(...zs));
    const cx = (Math.max(...xs) + Math.min(...xs)) / 2 || 0, cz = (Math.max(...zs) + Math.min(...zs)) / 2 || 0;
    cam.position.set(cx + span * 0.65, span * 0.75, cz + span * 0.95);
    const controls = new OrbitControls(cam, renderer.domElement);
    controls.target.set(cx, 0, cz);
    controls.enableDamping = true;
    controls.autoRotate = autoRotate;
    controls.autoRotateSpeed = 0.6;
    controls.maxPolarAngle = Math.PI * 0.47;
    controls.minDistance = span * 0.2;
    controls.maxDistance = span * 4;

    scene.add(new THREE.AmbientLight("#9fb6ff", 0.6));
    const sun = new THREE.DirectionalLight("#ffffff", 1.4);
    sun.position.set(span, span * 2, span * 0.5);
    scene.add(sun);

    // ground: dark grid until the map tiles arrive
    const grid = new THREE.GridHelper(span * 4, 80, "#0e7490", "#0b2533");
    (grid.material as THREE.Material).transparent = true;
    (grid.material as THREE.Material).opacity = 0.35;
    grid.position.set(cx, 0.02, cz);
    scene.add(grid);
    const pad = span * 0.9 / ky;
    const lats = data.columns.map((c) => c[0]), lons = data.columns.map((c) => c[1]);
    groundCanvas(Math.min(...lats) - pad, Math.min(...lons) - pad * ky / kx, Math.max(...lats) + pad, Math.max(...lons) + pad * ky / kx)
      .then((gc) => {
        if (dead || !gc) return;
        const tex = new THREE.CanvasTexture(gc.canvas);
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
        const w = X(gc.east) - X(gc.west), h = Z(gc.south) - Z(gc.north);
        const plane = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ map: tex }));
        plane.rotation.x = -Math.PI / 2;
        plane.position.set((X(gc.east) + X(gc.west)) / 2, 0, (Z(gc.south) + Z(gc.north)) / 2);
        scene.add(plane);
      }).catch(() => undefined);

    // columns
    const colOf = (c: SceneData["columns"][number], vmax: number) => {
      if (colourBy === "volume") return VOLUME[Math.min(VOLUME.length - 1, Math.floor((c[2] / vmax) * VOLUME.length))];
      const v = colourBy === "speed" ? c[4] : c[3];
      const b = v == null ? -1 : bandColor(colourBy === "speed" ? "speed" : "density", v, scale);
      return b < 0 ? "#64748b" : HEAT_HEX[b];
    };
    const vmax = Math.max(1, ...data.columns.map((c) => c[2]));
    const R = (data.hex_m / Math.sqrt(3)) * 0.9;
    const geo = new THREE.CylinderGeometry(R, R, 1, 6);
    geo.rotateY(Math.PI / 6);
    geo.translate(0, 0.5, 0);
    const mat = new THREE.MeshStandardMaterial({ roughness: 0.35, metalness: 0.1, transparent: true, opacity: 0.92,
      emissive: "#ffffff", emissiveIntensity: 0.0 });
    const inst = new THREE.InstancedMesh(geo, mat, data.columns.length);
    const heights = data.columns.map((c) => 1.5 + 38 * Math.sqrt(c[2] / vmax));
    const m4 = new THREE.Matrix4();
    data.columns.forEach((c, i) => {
      m4.compose(new THREE.Vector3(X(c[1]), 0, Z(c[0])), new THREE.Quaternion(), new THREE.Vector3(1, 0.001, 1));
      inst.setMatrixAt(i, m4);
      inst.setColorAt(i, new THREE.Color(colOf(c, vmax)));
    });
    scene.add(inst);
    // glowing caps (bloom picks them up)
    const capGeo = new THREE.CircleGeometry(R * 0.98, 6);
    capGeo.rotateX(-Math.PI / 2);
    capGeo.rotateY(Math.PI / 6);
    const caps = new THREE.InstancedMesh(capGeo, new THREE.MeshBasicMaterial({ toneMapped: false }), data.columns.length);
    data.columns.forEach((c, i) => caps.setColorAt(i, new THREE.Color(colOf(c, vmax)).multiplyScalar(1.6)));
    scene.add(caps);

    // traffic routes: tubes + particles
    const flowsGroup = new THREE.Group();
    const particles: { curve: THREE.CatmullRomCurve3; pts: THREE.Points; n: number; speed: number; off: Float32Array }[] = [];
    if (showFlows) {
      const fmax = Math.max(1, ...data.flows.map((f) => f.vehicles));
      for (const f of data.flows) {
        if (f.line.length < 2) continue;
        const v3 = f.line.map(([la, lo]) => new THREE.Vector3(X(lo), 1.2, Z(la)));
        const curve = new THREE.CatmullRomCurve3(v3);
        const b = f.kmh == null ? -1 : bandColor("speed", f.kmh, scale);
        const col = new THREE.Color(b < 0 ? "#22d3ee" : HEAT_HEX[b]);
        const r = 0.25 + 0.9 * Math.sqrt(f.vehicles / fmax);
        const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, Math.max(16, v3.length * 4), r, 8, false),
          new THREE.MeshBasicMaterial({ color: col.clone().multiplyScalar(0.6), transparent: true, opacity: 0.55, toneMapped: false }));
        flowsGroup.add(tube);
        const n = Math.max(4, Math.min(40, Math.round(f.vehicles / 1.5)));
        const pos = new Float32Array(n * 3);
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
        const pm = new THREE.PointsMaterial({ color: col.clone().multiplyScalar(3), size: 1.6 + r * 1.5, sizeAttenuation: true,
          transparent: true, opacity: 0.95, toneMapped: false, depthWrite: false });
        const p = new THREE.Points(g, pm);
        flowsGroup.add(p);
        const off = new Float32Array(n).map((_, i) => i / n + Math.random() * 0.02);
        particles.push({ curve, pts: p, n, speed: 0.04 + 0.006 * (f.kmh ?? 20) / Math.max(10, curve.getLength() / 20), off });
      }
    }
    scene.add(flowsGroup);

    // drone paths at their altitude + the drone
    const droneGroup = new THREE.Group();
    let drone: THREE.Object3D | null = null;
    if (showDrone) {
      for (const r of data.routes) {
        if (r.length < 2) continue;
        const v = r.map(([la, lo, h]) => new THREE.Vector3(X(lo), Math.max(10, h), Z(la)));
        const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(v),
          new THREE.LineDashedMaterial({ color: "#00e5ff", dashSize: 3, gapSize: 2, toneMapped: false }));
        line.computeLineDistances();
        droneGroup.add(line);
        // tether to the ground under the last position
        const last = v[v.length - 1];
        droneGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([last, new THREE.Vector3(last.x, 0, last.z)]),
          new THREE.LineBasicMaterial({ color: "#00e5ff", transparent: true, opacity: 0.25 })));
      }
      const r0 = data.routes[0];
      if (r0?.length) {
        const [la, lo, h] = r0[r0.length - 1];
        drone = new THREE.Group();
        const body = new THREE.Mesh(new THREE.OctahedronGeometry(2.2), new THREE.MeshBasicMaterial({ color: "#00e5ff", toneMapped: false }));
        const ring = new THREE.Mesh(new THREE.TorusGeometry(4, 0.25, 8, 40), new THREE.MeshBasicMaterial({ color: "#67e8f9", toneMapped: false }));
        ring.rotation.x = Math.PI / 2;
        drone.add(body, ring);
        drone.position.set(X(lo), Math.max(10, h), Z(la));
        droneGroup.add(drone);
      }
    }
    scene.add(droneGroup);

    // post-processing: bloom for the neon look
    const composer = new EffectComposer(renderer);
    composer.addPass(new RenderPass(scene, cam));
    const bloom = new UnrealBloomPass(new THREE.Vector2(el.clientWidth, height), 0.55, 0.45, 0.9);
    composer.addPass(bloom);
    composer.addPass(new OutputPass());

    // hover: column numbers
    const ray = new THREE.Raycaster();
    const mouse = new THREE.Vector2();
    const onMove = (e: PointerEvent) => {
      const r = renderer.domElement.getBoundingClientRect();
      mouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      ray.setFromCamera(mouse, cam);
      const hit = ray.intersectObject(inst)[0];
      if (hit && hit.instanceId != null) {
        const c = data.columns[hit.instanceId];
        setTip({ x: e.clientX - r.left, y: e.clientY - r.top,
          text: `${c[2].toFixed(0)} vehicles · ${c[4] != null ? `${c[4].toFixed(0)} km/h` : "speed —"} · occupied ${c[3] != null ? `${(c[3] * 100).toFixed(0)} %` : "—"}` });
      } else setTip(null);
    };
    renderer.domElement.addEventListener("pointermove", onMove);
    renderer.domElement.addEventListener("pointerleave", () => setTip(null));
    renderer.domElement.addEventListener("pointerdown", () => { controls.autoRotate = false; });

    const ro = new ResizeObserver(() => {
      const w = el.clientWidth, h = el.clientHeight || height;
      renderer.setSize(w, h); composer.setSize(w, h); cam.aspect = w / h; cam.updateProjectionMatrix();
    });
    ro.observe(el);

    const clock = new THREE.Clock();
    let raf = 0;
    const tmp = new THREE.Vector3();
    const tick = () => {
      raf = requestAnimationFrame(tick);
      const t = clock.getElapsedTime();
      const grow = Math.min(1, t / 1.6), ease = 1 - Math.pow(1 - grow, 3);
      if (grow < 1 || t < 1.8) {
        data.columns.forEach((c, i) => {
          const hh = Math.max(0.05, heights[i] * ease);
          m4.compose(new THREE.Vector3(X(c[1]), 0, Z(c[0])), new THREE.Quaternion(), new THREE.Vector3(1, hh, 1));
          inst.setMatrixAt(i, m4);
          m4.compose(new THREE.Vector3(X(c[1]), hh + 0.05, Z(c[0])), new THREE.Quaternion(), new THREE.Vector3(1, 1, 1));
          caps.setMatrixAt(i, m4);
        });
        inst.instanceMatrix.needsUpdate = true;
        caps.instanceMatrix.needsUpdate = true;
      }
      for (const p of particles) {
        const arr = p.pts.geometry.getAttribute("position") as THREE.BufferAttribute;
        for (let i = 0; i < p.n; i++) {
          p.curve.getPointAt((p.off[i] + t * p.speed) % 1, tmp);
          arr.setXYZ(i, tmp.x, tmp.y + 0.3, tmp.z);
        }
        arr.needsUpdate = true;
      }
      if (drone) { drone.position.y += Math.sin(t * 2) * 0.03; drone.rotation.y = t * 0.8; }
      controls.update();
      composer.render();
    };
    tick();
    setReady(true);

    return () => {
      dead = true;
      cancelAnimationFrame(raf);
      ro.disconnect();
      controls.dispose();
      composer.dispose();
      scene.traverse((o) => {
        const m = o as THREE.Mesh;
        m.geometry?.dispose?.();
        const mm = m.material as THREE.Material | THREE.Material[] | undefined;
        (Array.isArray(mm) ? mm : mm ? [mm] : []).forEach((x) => { (x as THREE.MeshBasicMaterial).map?.dispose(); x.dispose(); });
      });
      renderer.dispose();
      el.removeChild(renderer.domElement);
    };
  }, [data, colourBy, scale, showFlows, showDrone, height, autoRotate]);

  return (
    <div className="scene3d" ref={host} style={{ height }}>
      {!ready && <div className="scene3d-msg">Building the 3D view…</div>}
      {tip && <div className="scene3d-tip" style={{ left: tip.x + 14, top: tip.y + 10 }}>{tip.text}</div>}
    </div>
  );
}
