// WebGL 版（K、L）的場景；只被 load.ts 動態 import
import {
	AmbientLight,
	BufferAttribute,
	BufferGeometry,
	CylinderGeometry,
	DirectionalLight,
	ExtrudeGeometry,
	Group,
	LineBasicMaterial,
	LineSegments,
	Mesh,
	MeshBasicMaterial,
	MeshLambertMaterial,
	PerspectiveCamera,
	Scene,
	Shape,
	ShapeGeometry,
	SphereGeometry,
	Vector2,
	Vector3,
	WebGLRenderer
} from 'three';

export type ScenePoint = { no: number; x: number; y: number; label: string };
// el 是視線與地面的夾角；near 0 為整座島、1 為拉近
type Pose = { x: number; z: number; d: number; el: number; near: number };

const DEPTH = 40;
const FAR_ELEVATION = (48 * Math.PI) / 180;
const NEAR_ELEVATION = (37 * Math.PI) / 180;
// 鏡頭略偏西南，西岸的島壁才看得到
const AZIMUTH = (-28 * Math.PI) / 180;

// 只處理輪廓檔用到的 M、l、z
function rings(path: string): Vector2[][] {
	return path
		.split('M')
		.filter(Boolean)
		.map((part) => {
			const n = part.match(/-?\d*\.?\d+/g)!.map(Number);
			const pts = [new Vector2(n[0], n[1])];
			for (let i = 2; i + 1 < n.length; i += 2) {
				const p = pts[pts.length - 1];
				pts.push(new Vector2(p.x + n[i], p.y + n[i + 1]));
			}
			return pts;
		});
}

export function createScene(
	host: HTMLElement,
	labels: HTMLElement,
	outline: { land: string; borders: string; projection: { width: number; height: number } },
	duration: number
) {
	const cx = outline.projection.width / 2;
	const cy = outline.projection.height / 2;
	const renderer = new WebGLRenderer({ antialias: true, alpha: true });
	renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
	const canvas = renderer.domElement;
	canvas.setAttribute('aria-hidden', 'true');
	host.prepend(canvas);

	const scene = new Scene();
	const camera = new PerspectiveCamera(30, 1, 10, 20000);
	scene.add(new AmbientLight(0xffffff, 1.9));
	const sun = new DirectionalLight(0xffffff, 1.6);
	sun.position.set(-1, 2, 0.6);
	scene.add(sun);

	const top = new MeshLambertMaterial();
	const side = new MeshLambertMaterial();
	const borderMat = new LineBasicMaterial();
	const coastMat = new LineBasicMaterial();
	const focusMat = new MeshLambertMaterial();
	const normalMat = new MeshLambertMaterial();
	const dimMat = new MeshLambertMaterial();
	const haloMat = new MeshBasicMaterial({ transparent: true, opacity: 0.35, depthWrite: false });

	const land = rings(outline.land);
	const shapes = land.map((r) => new Shape(r.map((p) => new Vector2(p.x - cx, cy - p.y))));
	const island = new Mesh(new ExtrudeGeometry(shapes, { depth: DEPTH, bevelEnabled: false }), [top, side]);
	island.rotation.x = -Math.PI / 2;
	scene.add(island);

	function lines(list: Vector2[][], closed: boolean, mat: LineBasicMaterial) {
		const v: number[] = [];
		for (const r of list)
			for (let i = 0; i + 1 < r.length + (closed ? 1 : 0); i++) {
				const a = r[i];
				const b = r[(i + 1) % r.length];
				v.push(a.x - cx, DEPTH + 1, a.y - cy, b.x - cx, DEPTH + 1, b.y - cy);
			}
		const geo = new BufferGeometry();
		geo.setAttribute('position', new BufferAttribute(new Float32Array(v), 3));
		scene.add(new LineSegments(geo, mat));
	}
	// 鏡頭從南邊看，西北岸的島壁在背面看不到；拉近時往西北投一道影子，厚度才看得出來
	const shadowMat = new MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false });
	const shadow = new Mesh(new ShapeGeometry(shapes), shadowMat);
	shadow.rotation.x = -Math.PI / 2;
	shadow.position.set(-34, 0, -80);
	scene.add(shadow);

	lines(rings(outline.borders), false, borderMat);
	lines(land, true, coastMat);

	const stem = new CylinderGeometry(6, 6, 66, 12).translate(0, 33, 0);
	const head = new SphereGeometry(20, 24, 16).translate(0, 76, 0);
	const halo = new CylinderGeometry(30, 30, 1, 28).translate(0, 1.5, 0);
	let pins: { point: ScenePoint; group: Group; focus: boolean; base: number; el?: HTMLElement }[] = [];
	let pose: Pose = { x: 0, z: 0, d: 1000, el: FAR_ELEVATION, near: 0 };
	let goal: Pose = pose;
	let overview = 1000;
	let focusNos: number[] | null = null;
	let raf = 0;
	const v = new Vector3();

	function aim(p: Pose) {
		const flat = Math.cos(p.el) * p.d;
		camera.position.set(
			p.x + Math.sin(AZIMUTH) * flat,
			DEPTH + Math.sin(p.el) * p.d,
			p.z + Math.cos(AZIMUTH) * flat
		);
		camera.lookAt(p.x, DEPTH, p.z);
		camera.updateMatrixWorld();
	}

	// 找出讓所有點落在畫面 ±limit 內的最近距離
	function fitDistance(pts: Vector3[], x: number, z: number, el: number, limit: number) {
		let lo = 50;
		let hi = 12000;
		for (let i = 0; i < 24; i++) {
			const d = (lo + hi) / 2;
			aim({ x, z, d, el, near: 0 });
			const inside = pts.every((p) => {
				v.copy(p).project(camera);
				return Math.abs(v.x) <= limit && Math.abs(v.y) <= limit;
			});
			if (inside) hi = d;
			else lo = d;
		}
		return hi;
	}

	function goalFor(nos: number[] | null): Pose {
		const xs = land.flat().map((p) => p.x - cx);
		const zs = land.flat().map((p) => p.y - cy);
		const mid = (a: number[]) => (Math.max(...a) + Math.min(...a)) / 2;
		const coast = land.flat().map((p) => new Vector3(p.x - cx, DEPTH, p.y - cy));
		overview = fitDistance(coast, mid(xs), mid(zs), FAR_ELEVATION, 0.97);
		const whole = { x: mid(xs), z: mid(zs), d: overview, el: FAR_ELEVATION, near: 0 };
		const focus = pins.filter((p) => nos?.includes(p.point.no));
		if (!focus.length) return whole;
		const x = mid(focus.map((p) => p.group.position.x));
		const z = mid(focus.map((p) => p.group.position.z));
		const d = fitDistance(
			focus.map((p) => p.group.position),
			x,
			z,
			NEAR_ELEVATION,
			0.55
		);
		return { x, z, d: Math.min(overview, Math.max(d, overview * 0.66)), el: NEAR_ELEVATION, near: 1 };
	}

	function draw() {
		aim(pose);
		// 標記在畫面上的大小大致固定
		const k = pose.d / overview;
		shadowMat.opacity = 0.55 * pose.near;
		for (const p of pins) p.group.scale.setScalar(p.base * k);
		renderer.render(scene, camera);
		const w = canvas.clientWidth;
		const h = canvas.clientHeight;
		for (const p of pins) {
			if (!p.el) continue;
			v.copy(p.group.position);
			v.y += 100 * p.base * k;
			v.project(camera);
			const half = p.el.offsetWidth / 2;
			const x = Math.min(w - half, Math.max(half, ((v.x + 1) / 2) * w));
			p.el.style.transform = `translate(${x}px, ${((1 - v.y) / 2) * h}px) translate(-50%, -100%)`;
		}
	}

	function colors() {
		const css = getComputedStyle(host);
		const get = (name: string) => css.getPropertyValue(name).trim();
		top.color.set(get('--surface-2'));
		side.color.set(get('--text-muted'));
		borderMat.color.set(get('--line'));
		coastMat.color.set(get('--text-muted'));
		focusMat.color.set(get('--accent'));
		normalMat.color.set(get('--accent'));
		haloMat.color.set(get('--accent'));
		dimMat.color.set(get('--text-muted'));
		shadowMat.color.set(get('--text-muted'));
	}

	function resize() {
		const w = host.clientWidth;
		const h = host.clientHeight;
		if (!w || !h) return;
		renderer.setSize(w, h);
		camera.aspect = w / h;
		camera.updateProjectionMatrix();
		goal = goalFor(focusNos);
		if (!raf) pose = goal;
		draw();
	}

	const scheme = window.matchMedia('(prefers-color-scheme: dark)');
	const onScheme = () => {
		colors();
		draw();
	};
	scheme.addEventListener('change', onScheme);
	colors();

	const observer = new ResizeObserver(resize);

	return {
		canvas,
		observe() {
			observer.observe(host);
		},
		// nos 為 null 代表整季
		setVenues(points: ScenePoint[], nos: number[] | null) {
			for (const p of pins) {
				scene.remove(p.group);
				p.el?.remove();
			}
			pins = points.map((point) => {
				const focus = !!nos?.includes(point.no);
				const dim = !!nos && !focus;
				const mat = focus ? focusMat : dim ? dimMat : normalMat;
				const group = new Group();
				group.add(new Mesh(head, mat));
				if (!dim) group.add(new Mesh(stem, mat));
				if (focus) group.add(new Mesh(halo, haloMat));
				group.position.set(point.x - cx, DEPTH, point.y - cy);
				scene.add(group);
				let el: HTMLElement | undefined;
				if (focus) {
					el = document.createElement('span');
					el.className = 'gl-label';
					el.textContent = point.label;
					labels.append(el);
				}
				// 大圖比小圖寬，標記相對要小一點
				const size = host.clientWidth > 200 ? 0.7 : 1;
				return { point, group, focus, base: (focus ? 1.15 : dim ? 0.35 : 0.5) * size, el };
			});
			focusNos = nos;
		},
		jump() {
			cancelAnimationFrame(raf);
			raf = 0;
			resize();
		},
		// 回報每一格的間隔（ms）；減少動態時直接跳、回報空陣列
		move(reduced: boolean, done: (deltas: number[]) => void) {
			cancelAnimationFrame(raf);
			raf = 0;
			goal = goalFor(focusNos);
			if (reduced) {
				pose = goal;
				draw();
				done([]);
				return;
			}
			const from = pose;
			const start = performance.now();
			let prev = start;
			const deltas: number[] = [];
			raf = requestAnimationFrame(function step(now) {
				const t = Math.min(1, Math.max(0, (now - start) / duration));
				const e = t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2;
				pose = {
					x: from.x + (goal.x - from.x) * e,
					z: from.z + (goal.z - from.z) * e,
					d: from.d + (goal.d - from.d) * e,
					el: from.el + (goal.el - from.el) * e,
					near: from.near + (goal.near - from.near) * e
				};
				draw();
				deltas.push(Math.max(0, now - prev));
				prev = now;
				if (t < 1) raf = requestAnimationFrame(step);
				else {
					raf = 0;
					done(deltas);
				}
			});
		},
		destroy() {
			cancelAnimationFrame(raf);
			observer.disconnect();
			scheme.removeEventListener('change', onScheme);
			for (const p of pins) p.el?.remove();
			scene.traverse((o) => {
				if (o instanceof Mesh || o instanceof LineSegments) o.geometry.dispose();
			});
			stem.dispose();
			head.dispose();
			halo.dispose();
			shadowMat.dispose();
			for (const m of [top, side, borderMat, coastMat, focusMat, normalMat, dimMat, haloMat]) m.dispose();
			renderer.dispose();
			renderer.forceContextLoss();
			canvas.remove();
		}
	};
}
