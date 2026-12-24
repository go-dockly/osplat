package train

// A training step of triangles on the GPU (--recipe triangles): cpu/tri.odin's
// maths, on the splats' machinery. The passes:
//   project    per triangle its corners on the screen, opacity, a cull flag, its
//              tiles and depth key; a scan of the flags and the visible
//              compacted, as train/step.odin does the splats
//   sort, bin  render/sort.odin by the depth of the middle; STEP_BIN_WGSL's
//              (tile, triangle) pairs; sorted by tile
//   forward    per tile, near to far: the image, T and the last fragment kept a
//              pixel; per triangle the most a pixel took of it (weight)
//   resolve    with more than one sample a pixel way (ss), their mean: hard
//              sides need it, and an engine's anti-aliasing does the same
//   loss       train/fit.odin's, on the resolved image
//   backward   far to near: 19 sums a triangle (each corner's x, y, 1 / depth
//              and colour; the opacity), f32 atomicAdd
//   back       each triangle's sums through the projection to its vertices'
//   adam       over the vertices
// and instead of forward, opaque: every triangle solid, the nearest at each
// sample by its depth there. That is what a z-buffer draws, so what is judged
// with it is what the exported mesh looks like in an engine.
//
// The mesh changes size only between steps (tri_upload), after cpu.tri_refine.
// --check tri (train/tri_check.odin) compares all of it with cpu.tri_step.

import "core:fmt"
import "core:math/bits"

import "vendor:wgpu"

import "../cpu"
import "../../owgpu/gpu"
import "../render"

TRI_SCREEN_BYTES :: 96
#assert(cpu.TRI_U_MIN == 0.01) // the shader's U_MIN

@(private)
TRI_COMMON_WGSL :: `
struct U {
	view: mat4x4<f32>,
	f: vec2<f32>,          // the pinhole, in samples
	c: vec2<f32>,
	near: f32,
	far: f32,
	n: u32,                // triangles
	verts: u32,
	w: u32,                // samples
	h: u32,
	tiles_x: u32,
	tiles_y: u32,
	background: vec4<f32>, // and alpha_max
	sigma: f32,
	floor: f32,
	ss: u32,
	cap: u32,              // the triangle buffers' length, the scan's
	photo: u32,            // which, for the record
	seen_over: f32,        // a triangle is seen in a photo that takes this of it
	_a: u32,
	depths: u32,           // 1: opaque gives 1 / depth (0 where there is nothing), & the colour after it
	sky: vec4<f32>,        // the background of the pixels whose dl_dc.w is 1 (--photo-sky)
}

// cpu.Tri_Screen; ia: 1 / twice its area, k: the three P / L of the window
struct Tri {
	q0: vec2<f32>,
	q1: vec2<f32>,
	q2: vec2<f32>,
	opacity: f32,
	least: u32,
	w: vec3<f32>,
	ia: f32,
	c0: vec3<f32>,
	k0: f32,
	c1: vec3<f32>,
	k1: f32,
	c2: vec3<f32>,
	k2: f32,
}

fn cross2(a: vec2<f32>, b: vec2<f32>) -> f32 {
	return a.x * b.y - a.y * b.x;
}
fn linear_id(gid: vec3<u32>, nwg: vec3<u32>, size: u32) -> u32 {
	return gid.x + gid.y * nwg.x * size;
}
`

TRI_SETUP_WGSL :: `
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> verts: array<vec4<f32>>;      // two a vertex: position and logit, colour and reach
@group(0) @binding(2) var<storage, read> index: array<u32>;
@group(0) @binding(3) var<storage, read_write> tris: array<Tri>;
@group(0) @binding(4) var<storage, read_write> flags: array<u32>;      // 1 if visible, then scanned: the slot
@group(0) @binding(5) var<storage, read> flags_total: array<u32>;
@group(0) @binding(6) var<storage, read_write> rects: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> tkeys: array<u32>;      // per triangle; NONE: not visible
@group(0) @binding(8) var<storage, read_write> keys: array<u32>;       // per slot
@group(0) @binding(9) var<storage, read_write> vals: array<u32>;
@group(0) @binding(10) var<storage, read_write> args: array<u32>;
@group(0) @binding(11) var<storage, read_write> dispatch: array<u32>;
@group(0) @binding(12) var<storage, read_write> extent: array<f32>;    // in the photo's pixels; 0: not visible

const NONE: u32 = 0xffffffffu;

@compute @workgroup_size(256)
fn project(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = linear_id(gid, nwg, 256u);
	if (i >= P.cap) { return; }
	flags[i] = 0u;
	rects[i] = vec2<u32>(1u, 0u);
	tkeys[i] = NONE;
	extent[i] = 0.0;
	if (i >= P.n) { return; }
	var q: array<vec2<f32>, 3>;
	var c: array<vec3<f32>, 3>;
	var w: vec3<f32>;
	var depth = 0.0;
	var logit = 1e30;
	var least = 0u;
	var lo = vec2<f32>(1e30);
	var hi = vec2<f32>(-1e30);
	for (var k = 0u; k < 3u; k++) {
		let v = index[3u * i + k];
		let a = verts[2u * v];
		let p = P.view * vec4<f32>(a.xyz, 1.0);
		if (!(-p.z >= P.near && -p.z <= P.far)) { return; }
		w[k] = -1.0 / p.z;
		q[k] = vec2<f32>(P.c.x + P.f.x * p.x * w[k], P.c.y - P.f.y * p.y * w[k]);
		c[k] = verts[2u * v + 1u].rgb;
		depth -= p.z / 3.0;
		if (a.w < logit) { logit = a.w; least = k; }
		lo = min(lo, q[k]);
		hi = max(hi, q[k]);
	}
	if (hi.x <= 0.0 || hi.y <= 0.0 || lo.x >= f32(P.w) || lo.y >= f32(P.h)) { return; }
	let o = P.floor + (1.0 - P.floor) / (1.0 + exp(-logit));
	let a2 = cross2(q[1] - q[0], q[2] - q[0]);
	if (o * 255.0 < 1.0 || !(abs(a2) >= 1e-3)) { return; }
	let l = vec3<f32>(length(q[2] - q[1]), length(q[0] - q[2]), length(q[1] - q[0]));
	let k = (l.x + l.y + l.z) / l;
	tris[i] = Tri(q[0], q[1], q[2], o, least, w, 1.0 / a2, c[0], k.x, c[1], k.y, c[2], k.z);
	let t0 = vec2<u32>(clamp(vec2<i32>(floor(lo / 16.0)), vec2<i32>(0), vec2<i32>(i32(P.tiles_x) - 1, i32(P.tiles_y) - 1)));
	let t1 = vec2<u32>(clamp(vec2<i32>(floor(hi / 16.0)), vec2<i32>(0), vec2<i32>(i32(P.tiles_x) - 1, i32(P.tiles_y) - 1)));
	rects[i] = vec2<u32>(t0.x | (t0.y << 16u), t1.x | (t1.y << 16u));
	// cpu.depth_key
	let dk = clamp(depth, P.near, P.far);
	tkeys[i] = u32((1.0 - log(dk / P.near) / log(P.far / P.near)) * 65535.0 + 0.5);
	flags[i] = 1u;
	let e = (hi - lo) / f32(P.ss);
	extent[i] = max(e.x, e.y);
}

@compute @workgroup_size(256)
fn compact(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = linear_id(gid, nwg, 256u);
	if (i >= P.n || tkeys[i] == NONE) { return; }
	let slot = flags[i];
	keys[slot] = tkeys[i];
	vals[slot] = i;
}

@compute @workgroup_size(1)
fn finish_compact() {
	let v = flags_total[0];
	args[0] = 0u;
	args[1] = v;
	let groups = (v + 255u) / 256u;
	let x = min(groups, 65535u);
	var y = 1u;
	if (x > 0u) { y = (groups + x - 1u) / x; }
	dispatch[0] = x;
	dispatch[1] = y;
	dispatch[2] = 1u;
}
`

TRI_RASTER_WGSL :: `
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> tris: array<Tri>;
@group(0) @binding(2) var<storage, read> pair_vals: array<u32>;           // sorted by tile, far to near in each
@group(0) @binding(3) var<storage, read> ranges: array<u32>;
@group(0) @binding(4) var<storage, read_write> pixels: array<vec2<u32>>;  // a sample's last pair (the range's end: none), T's bits
@group(0) @binding(5) var<storage, read_write> samples: array<vec4<f32>>; // rgb with the background, T
@group(0) @binding(6) var<storage, read_write> took: array<atomic<u32>>; // the bits of the most alpha T of this picture; f32s over 0 are in their bits' order
@group(0) @binding(7) var<storage, read_write> image: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> dl_dc: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> grads: array<atomic<f32>>; // 19 a triangle

const BATCH: u32 = 128u;
const U_MIN: f32 = 0.01; // cpu.TRI_U_MIN
var<workgroup> b_tri: array<Tri, BATCH>;
var<workgroup> b_id: array<u32, BATCH>;
var<workgroup> r_lo: u32;
var<workgroup> r_hi: u32;
var<workgroup> done_count: atomic<u32>;
var<workgroup> done_now: u32;
var<workgroup> first: atomic<u32>;
var<workgroup> first_now: u32;

// cpu.tri_weights
fn weights(t: Tri, p: vec2<f32>) -> vec3<f32> {
	let d = p - t.q0;
	let b1 = cross2(d, t.q2 - t.q0) * t.ia;
	let b2 = cross2(t.q1 - t.q0, d) * t.ia;
	return vec3<f32>(1.0 - b1 - b2, b1, b2);
}

struct Fragment {
	b: vec3<f32>,
	D: f32,
	colour: vec3<f32>,
	alpha: f32,
	free: f32,
	power: f32,
	side: u32,
	ok: bool,
	clamped: bool,
	flat: bool,
}

// cpu.tri_fragment
fn fragment(t: Tri, p: vec2<f32>) -> Fragment {
	var f: Fragment;
	f.b = weights(t, p);
	if (min(f.b.x, min(f.b.y, f.b.z)) <= 0.0) { return f; }
	let x = f.b * vec3<f32>(t.k0, t.k1, t.k2);
	var u = x.x;
	if (x.y < u) { u = x.y; f.side = 1u; }
	if (x.z < u) { u = x.z; f.side = 2u; }
	f.flat = u < U_MIN;
	f.power = pow(max(u, U_MIN), P.sigma);
	f.free = t.opacity * f.power;
	if (f.free < 1.0 / 255.0) { return f; }
	f.ok = true;
	f.alpha = min(f.free, P.background.w);
	f.clamped = f.free > P.background.w;
	let bw = f.b * t.w;
	f.D = bw.x + bw.y + bw.z;
	f.colour = (bw.x * t.c0 + bw.y * t.c1 + bw.z * t.c2) / f.D;
	return f;
}

fn load_batch(t: u32, at: u32) {
	let id = pair_vals[at];
	b_id[t] = id;
	b_tri[t] = tris[id];
}

@compute @workgroup_size(16, 16)
fn forward(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3<u32>) {
	let tile = wid.y * P.tiles_x + wid.x;
	let x = wid.x * 16u + lid.x;
	let y = wid.y * 16u + lid.y;
	let inside = x < P.w && y < P.h;
	if (t == 0u) {
		r_lo = ranges[2u * tile];
		r_hi = ranges[2u * tile + 1u];
		atomicStore(&done_count, 0u);
	}
	let lo = workgroupUniformLoad(&r_lo);
	var hi = workgroupUniformLoad(&r_hi);
	let p = vec2<f32>(f32(x) + 0.5, f32(y) + 0.5);
	var c = vec3<f32>(0.0);
	var T = 1.0;
	var last = hi; // none
	var done = !inside;
	if (done) { atomicAdd(&done_count, 1u); }
	loop {
		if (hi <= lo) { break; }
		var start = lo;
		if (hi - lo > BATCH) { start = hi - BATCH; }
		let cnt = hi - start;
		workgroupBarrier();
		if (t < cnt) { load_batch(t, hi - 1u - t); }
		workgroupBarrier();
		if (!done) {
			for (var k = 0u; k < cnt; k++) {
				let f = fragment(b_tri[k], p);
				if (!f.ok) { continue; }
				let part = T * f.alpha;
				c += part * f.colour;
				let at = b_id[k];
				if (bitcast<u32>(part) > atomicLoad(&took[at])) { atomicMax(&took[at], bitcast<u32>(part)); }
				T *= 1.0 - f.alpha;
				last = hi - 1u - k;
				if (T < 1e-4) {
					done = true;
					atomicAdd(&done_count, 1u);
					break;
				}
			}
		}
		workgroupBarrier();
		if (t == 0u) { done_now = atomicLoad(&done_count); }
		if (workgroupUniformLoad(&done_now) >= 256u) { break; }
		hi = start;
	}
	if (inside) {
		samples[y * P.w + x] = vec4<f32>(c + T * P.background.rgb, T);
		pixels[y * P.w + x] = vec2<u32>(last, bitcast<u32>(T));
	}
}

// cpu.tri_opaque
@compute @workgroup_size(16, 16)
fn opaque(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3<u32>) {
	let tile = wid.y * P.tiles_x + wid.x;
	let x = wid.x * 16u + lid.x;
	let y = wid.y * 16u + lid.y;
	if (t == 0u) {
		r_lo = ranges[2u * tile];
		r_hi = ranges[2u * tile + 1u];
	}
	var at = workgroupUniformLoad(&r_lo);
	let hi = workgroupUniformLoad(&r_hi);
	let p = vec2<f32>(f32(x) + 0.5, f32(y) + 0.5);
	var c = P.background.rgb;
	var nearest = 0.0;
	loop {
		if (at >= hi) { break; }
		let cnt = min(BATCH, hi - at);
		workgroupBarrier();
		if (t < cnt) { load_batch(t, at + t); }
		workgroupBarrier();
		for (var k = 0u; k < cnt; k++) {
			let b = weights(b_tri[k], p);
			if (min(b.x, min(b.y, b.z)) <= 0.0) { continue; }
			let bw = b * b_tri[k].w;
			let D = bw.x + bw.y + bw.z;
			if (D > nearest) {
				nearest = D;
				c = (bw.x * b_tri[k].c0 + bw.y * b_tri[k].c1 + bw.z * b_tri[k].c2) / D;
			}
		}
		at += cnt;
	}
	var out = vec4<f32>(c, select(1.0, 0.0, nearest > 0.0));
	if (P.depths != 0u) { out = vec4<f32>(nearest, c); }
	if (x < P.w && y < P.h) { samples[y * P.w + x] = out; }
}

@compute @workgroup_size(16, 16)
fn resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
	let w = P.w / P.ss;
	if (gid.x >= w || gid.y >= P.h / P.ss) { return; }
	var s = vec4<f32>(0.0);
	for (var y = 0u; y < P.ss; y++) {
		for (var x = 0u; x < P.ss; x++) { s += samples[(gid.y * P.ss + y) * P.w + gid.x * P.ss + x]; }
	}
	image[gid.y * w + gid.x] = s / f32(P.ss * P.ss);
}

fn add2(at: u32, v: vec2<f32>) {
	atomicAdd(&grads[at], v.x);
	atomicAdd(&grads[at + 1u], v.y);
}

@compute @workgroup_size(16, 16)
fn backward(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3<u32>) {
	let tile = wid.y * P.tiles_x + wid.x;
	let x = wid.x * 16u + lid.x;
	let y = wid.y * 16u + lid.y;
	let p = vec2<f32>(f32(x) + 0.5, f32(y) + 0.5);
	var mine = 0xffffffffu; // this sample's last fragment: where it joins the walk
	var T = 0.0;
	var g = vec3<f32>(0.0);
	var acc = P.background.rgb;
	if (x < P.w && y < P.h) {
		let pr = pixels[y * P.w + x];
		mine = pr.x;
		T = bitcast<f32>(pr.y);
		let dl = dl_dc[(y / P.ss) * (P.w / P.ss) + x / P.ss];
		g = dl.rgb / f32(P.ss * P.ss);
		if (dl.w > 0.5) { acc = P.sky.rgb; }
	}
	if (t == 0u) {
		r_lo = ranges[2u * tile];
		r_hi = ranges[2u * tile + 1u];
		atomicStore(&first, 0xffffffffu);
	}
	workgroupBarrier();
	atomicMin(&first, mine);
	workgroupBarrier();
	if (t == 0u) { first_now = atomicLoad(&first); }
	let hi = workgroupUniformLoad(&r_hi);
	var start = max(workgroupUniformLoad(&first_now), workgroupUniformLoad(&r_lo));
	loop {
		if (start >= hi) { break; }
		let cnt = min(BATCH, hi - start);
		workgroupBarrier();
		if (t < cnt) { load_batch(t, start + t); }
		workgroupBarrier();
		for (var n = 0u; n < cnt; n++) {
			if (start + n < mine) { continue; } // farther than this sample's walk went
			let tr = b_tri[n];
			let f = fragment(tr, p);
			if (!f.ok) { continue; }
			T = T / (1.0 - f.alpha);
			let da = T * dot(f.colour - acc, g);
			let dc = f.alpha * T * g;
			acc = f.alpha * f.colour + (1.0 - f.alpha) * acc;
			// cpu.tri_fragment_backward
			let at = b_id[n] * 19u;
			var q = array<vec2<f32>, 3>(tr.q0, tr.q1, tr.q2);
			var c = array<vec3<f32>, 3>(tr.c0, tr.c1, tr.c2);
			var dq = array<vec2<f32>, 3>(vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0));
			var by: vec3<f32>; // of each corner's E: dL/dE, times what dE/dq has
			for (var m = 0u; m < 3u; m++) {
				let hm = dot(dc, c[m] - f.colour) / f.D;
				let o = at + 6u * m;
				atomicAdd(&grads[o + 2u], hm * f.b[m]);
				let k = f.b[m] * tr.w[m] / f.D;
				atomicAdd(&grads[o + 3u], k * dc.x);
				atomicAdd(&grads[o + 4u], k * dc.y);
				atomicAdd(&grads[o + 5u], k * dc.z);
				by[m] = hm * tr.w[m] * tr.ia;
			}
			if (!f.clamped) {
				atomicAdd(&grads[at + 18u], da * f.power);
			}
			if (!f.clamped && !f.flat) {
				let s = da * P.sigma * f.free; // dL/d ln u
				by[f.side] += s / f.b[f.side] * tr.ia;
				var dir: array<vec2<f32>, 3>;
				var l: vec3<f32>;
				for (var m = 0u; m < 3u; m++) {
					let e = q[(m + 2u) % 3u] - q[(m + 1u) % 3u];
					l[m] = length(e);
					dir[m] = e / l[m];
				}
				let around = l.x + l.y + l.z;
				for (var m = 0u; m < 3u; m++) {
					let i = (m + 1u) % 3u;
					let j = (m + 2u) % 3u;
					var k = s / around;
					if (m == f.side) { k -= s / l[m]; }
					dq[j] += k * dir[m];
					dq[i] -= k * dir[m];
					dq[m] -= s * tr.ia * vec2<f32>(q[i].y - q[j].y, q[j].x - q[i].x);
				}
			}
			for (var m = 0u; m < 3u; m++) {
				let i = (m + 1u) % 3u;
				let j = (m + 2u) % 3u;
				dq[i] += by[m] * vec2<f32>(q[j].y - p.y, p.x - q[j].x);
				dq[j] += by[m] * vec2<f32>(p.y - q[i].y, q[i].x - p.x);
			}
			for (var m = 0u; m < 3u; m++) { add2(at + 6u * m, dq[m]); }
		}
		start += cnt;
	}
}
`

TRI_BACK_WGSL :: `
struct Adam {
	lr_position: f32,
	lr_logit: f32,
	lr_colour: f32,
	beta1: f32,
	beta2: f32,
	one_minus_beta1: f32,
	one_minus_beta2: f32,
	eps: f32,
}

@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<uniform> A: Adam;
@group(0) @binding(2) var<storage, read_write> verts: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> index: array<u32>;
@group(0) @binding(4) var<storage, read> tris: array<Tri>;
@group(0) @binding(5) var<storage, read> tkeys: array<u32>;
@group(0) @binding(6) var<storage, read> grads: array<f32>;                // 19 a triangle
@group(0) @binding(7) var<storage, read_write> vgrads: array<atomic<f32>>; // 8 a vertex, as verts
@group(0) @binding(8) var<storage, read_write> m: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> v: array<vec4<f32>>;

// cpu.tri_project_backward
@compute @workgroup_size(256)
fn back(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = linear_id(gid, nwg, 256u);
	if (i >= P.n || tkeys[i] == 0xffffffffu) { return; }
	let t = tris[i];
	for (var k = 0u; k < 3u; k++) {
		let vi = index[3u * i + k];
		let g = i * 19u + 6u * k;
		let p = P.view * vec4<f32>(verts[2u * vi].xyz, 1.0);
		let w = t.w[k];
		let gx = grads[g] * P.f.x;
		let gy = grads[g + 1u] * P.f.y;
		let d = vec3<f32>(gx * w, -gy * w, w * w * (gx * p.x - gy * p.y + grads[g + 2u]));
		let r = vec3<f32>(dot(P.view[0].xyz, d), dot(P.view[1].xyz, d), dot(P.view[2].xyz, d));
		let at = 8u * vi;
		atomicAdd(&vgrads[at], r.x);
		atomicAdd(&vgrads[at + 1u], r.y);
		atomicAdd(&vgrads[at + 2u], r.z);
		atomicAdd(&vgrads[at + 4u], grads[g + 3u]);
		atomicAdd(&vgrads[at + 5u], grads[g + 4u]);
		atomicAdd(&vgrads[at + 6u], grads[g + 5u]);
		if (k == t.least) {
			let l = verts[2u * vi].w;
			let s = 1.0 / (1.0 + exp(-l));
			atomicAdd(&vgrads[at + 3u], grads[i * 19u + 18u] * (1.0 - P.floor) * s * (1.0 - s));
		}
	}
}

// by the bits: Metal compiles with fast maths
fn finite4(x: vec4<f32>) -> bool {
	return all((bitcast<vec4<u32>>(x) & vec4<u32>(0x7f800000u)) != vec4<u32>(0x7f800000u));
}

// cpu.tri_adam
@compute @workgroup_size(256)
fn adam(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = linear_id(gid, nwg, 256u);
	if (i >= P.verts) { return; }
	var g: array<vec4<f32>, 2>;
	for (var k = 0u; k < 2u; k++) {
		let at = 8u * i + 4u * k;
		g[k] = vec4<f32>(atomicLoad(&vgrads[at]), atomicLoad(&vgrads[at + 1u]), atomicLoad(&vgrads[at + 2u]), atomicLoad(&vgrads[at + 3u]));
	}
	if (!finite4(g[0]) || !finite4(g[1])) { return; }
	if (all(g[0] == vec4<f32>(0.0)) && all(g[1] == vec4<f32>(0.0))) { return; } // not in this photo
	let t = v[2u * i + 1u].w + 1.0;
	let bc1 = 1.0 - pow(A.beta1, t);
	let bc2 = 1.0 - pow(A.beta2, t);
	var lr = array<vec4<f32>, 2>(vec4<f32>(vec3<f32>(A.lr_position * verts[2u * i + 1u].w), A.lr_logit), vec4<f32>(vec3<f32>(A.lr_colour), 0.0));
	for (var k = 0u; k < 2u; k++) {
		let j = 2u * i + k;
		let mj = A.beta1 * m[j] + A.one_minus_beta1 * g[k];
		let vj = A.beta2 * v[j] + A.one_minus_beta2 * g[k] * g[k];
		m[j] = mj;
		v[j] = vj;
		verts[j] -= lr[k] * (mj / bc1) / (sqrt(vj / bc2) + A.eps);
	}
	v[2u * i + 1u].w = t;
	let c = 2u * i + 1u;
	verts[c] = vec4<f32>(clamp(verts[c].rgb, vec3<f32>(0.0), vec3<f32>(1.0)), verts[c].w);
}
`

// What the refine goes by, over the pictures since it was cleared.
TRI_RECORD_WGSL :: `
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> took: array<f32>;
@group(0) @binding(2) var<storage, read> extent: array<f32>;
@group(0) @binding(3) var<storage, read_write> weight: array<f32>;
@group(0) @binding(4) var<storage, read_write> sizes: array<f32>;
@group(0) @binding(5) var<storage, read_write> seen: array<u32>; // a bit a photo, by its number mod 32

@compute @workgroup_size(256)
fn record(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = linear_id(gid, nwg, 256u);
	if (i >= P.n) { return; }
	weight[i] = max(weight[i], took[i]);
	sizes[i] = max(sizes[i], extent[i]);
	if (took[i] > P.seen_over) { seen[i] |= 1u << (P.photo & 31u); }
}
`

Tri_Uniform :: struct {
	view:         matrix[4, 4]f32,
	f, c:         [2]f32,
	near, far:    f32,
	n, verts:     u32,
	w, h:         u32,
	tiles_x, tiles_y: u32,
	background:   [4]f32, // and alpha_max
	sigma, floor: f32,
	ss, cap:      u32,
	photo:        u32,
	seen_over:    f32,
	_a, depths:   u32,
	sky:          [4]f32,
}
#assert(size_of(Tri_Uniform) == 176)

Tri_Adam_Uniform :: struct {
	lr_position, lr_logit, lr_colour: f32,
	beta1, beta2, one_minus_beta1, one_minus_beta2, eps: f32,
}
#assert(size_of(Tri_Adam_Uniform) == 32)

// A shader module's entry points over one set of buffers.
@(private = "file")
Kernels :: struct {
	module: wgpu.ShaderModule,
	bgl:    wgpu.BindGroupLayout,
	pl:     wgpu.PipelineLayout,
	group:  wgpu.BindGroup,
}

@(private = "file")
Bound :: struct {
	kind:   wgpu.BufferBindingType,
	buffer: wgpu.Buffer,
	size:   u64,
}

@(private = "file")
kernels_init :: proc(g: ^gpu.Device, label, code: string, bound: []Bound) -> (k: Kernels) {
	le := make([]wgpu.BindGroupLayoutEntry, len(bound), context.temp_allocator)
	for b, i in bound do le[i] = {binding = u32(i), visibility = {.Compute}, buffer = {type = b.kind}}
	k.module = wgpu.DeviceCreateShaderModule(g.device, &{label = label, nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = code}})
	k.bgl = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = label, entryCount = uint(len(le)), entries = raw_data(le)})
	k.pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = label, bindGroupLayoutCount = 1, bindGroupLayouts = &k.bgl})
	k.group = kernels_group(g, label, k.bgl, bound)
	return
}

@(private = "file")
kernels_group :: proc(g: ^gpu.Device, label: string, bgl: wgpu.BindGroupLayout, bound: []Bound) -> wgpu.BindGroup {
	e := make([]wgpu.BindGroupEntry, len(bound), context.temp_allocator)
	for b, i in bound do e[i] = {binding = u32(i), buffer = b.buffer, size = b.size}
	return wgpu.DeviceCreateBindGroup(g.device, &{label = label, layout = bgl, entryCount = uint(len(e)), entries = raw_data(e)})
}

@(private = "file")
kernel :: proc(g: ^gpu.Device, k: Kernels, entry: string) -> wgpu.ComputePipeline {
	return wgpu.DeviceCreateComputePipeline(g.device, &{label = entry, layout = k.pl, compute = {module = k.module, entryPoint = entry}})
}

@(private = "file")
kernels_destroy :: proc(k: ^Kernels) {
	if k.group != nil do wgpu.BindGroupRelease(k.group)
	if k.pl != nil do wgpu.PipelineLayoutRelease(k.pl)
	if k.bgl != nil do wgpu.BindGroupLayoutRelease(k.bgl)
	if k.module != nil do wgpu.ShaderModuleRelease(k.module)
	k^ = {}
}

Tri_Step :: struct {
	w, h:                    u32, // the image, in pixels
	ss:                      u32, // samples a pixel, each way
	cap_tris, cap_verts:     u32,
	capacity:                u32, // tile pairs
	u:                       Tri_Uniform, // the camera and look last set
	fit:                     Fit,  // its loss alone
	uniform, adam_uniform, step_params: wgpu.Buffer,
	verts, index, m, v:      wgpu.Buffer,
	tris, flags, rects, tkeys, keys, vals, args, dispatch, extent: wgpu.Buffer,
	offsets, pair_args, pair_keys, pair_vals, ranges: wgpu.Buffer,
	took, weight, sizes, seen: wgpu.Buffer, // of the picture; the record
	pixels, samples, image, dl_dc, grads, vgrads: wgpu.Buffer,
	flag_scan, offset_scan:  render.Scan,
	depth_sort, tile_sort:   render.Sort,
	setup, bin, raster, back, record: Kernels,
	bin_sorted:              wgpu.BindGroup,
	pipes:                   [Tri_Pipe]wgpu.ComputePipeline,
}

@(private = "file")
Tri_Pipe :: enum {
	Project, Compact, Finish_Compact,
	Count, Finish, Emit, Find_Ranges,
	Forward, Opaque, Resolve, Backward,
	Back, Adam, Record,
}

// The bytes a triangle takes in the largest of its buffers, and a vertex: what
// one binding may hold bounds the mesh.
tri_cap :: proc(g: ^gpu.Device) -> int {
	return int(photo_binding_limit(g) / TRI_SCREEN_BYTES)
}

// Room for cap_tris triangles, cap_verts vertices and `pairs` (tile, triangle)
// pairs; a w x h image of ss x ss samples a pixel.
tri_step_init :: proc(g: ^gpu.Device, cap_tris, cap_verts, w, h, ss, pairs: u32, exposure_slots := 0) -> (st: Tri_Step, ok: bool) {
	if !g.has_float_atomics do return st, false
	st.w, st.h, st.ss, st.cap_tris, st.cap_verts = w, h, ss, cap_tris, cap_verts
	sw, sh := w * ss, h * ss
	tx, ty := (sw + cpu.TILE - 1) / cpu.TILE, (sh + cpu.TILE - 1) / cpu.TILE
	st.capacity = u32(min(u64(pairs), g.limits.maxStorageBufferBindingSize / 4))
	st.u.w, st.u.h, st.u.tiles_x, st.u.tiles_y, st.u.ss, st.u.cap = sw, sh, tx, ty, ss, cap_tris
	nt, nv, np := u64(cap_tris), u64(cap_verts), u64(st.capacity)
	px, sp := u64(w * h), u64(sw * sh)
	storage :: proc(g: ^gpu.Device, label: string, size: u64, extra: wgpu.BufferUsageFlags = {}) -> wgpu.Buffer {
		return wgpu.DeviceCreateBuffer(g.device, &{label = label, usage = {.Storage, .CopySrc, .CopyDst} + extra, size = max(size, 16)})
	}
	uniform :: proc(g: ^gpu.Device, label: string, size: u64) -> wgpu.Buffer {
		return wgpu.DeviceCreateBuffer(g.device, &{label = label, usage = {.Uniform, .CopyDst}, size = size})
	}
	st.uniform = uniform(g, "tri uniform", size_of(Tri_Uniform))
	st.adam_uniform = uniform(g, "tri adam", size_of(Tri_Adam_Uniform))
	st.step_params = uniform(g, "tri step params", size_of(Step_Params))
	sp_ := Step_Params{tiles_x = tx, tiles_y = ty, capacity = st.capacity, n = cap_tris}
	wgpu.QueueWriteBuffer(g.queue, st.step_params, 0, &sp_, size_of(sp_))
	st.verts, st.m, st.v = storage(g, "tri vertices", nv * 32), storage(g, "tri m", nv * 32), storage(g, "tri v", nv * 32)
	st.vgrads = storage(g, "tri vertex gradients", nv * 32)
	st.index = storage(g, "tri index", nt * 12)
	st.tris = storage(g, "tri screen", nt * TRI_SCREEN_BYTES)
	st.flags, st.tkeys = storage(g, "tri flags", nt * 4), storage(g, "tri depth keys", nt * 4)
	st.keys, st.vals = storage(g, "tri keys", nt * 4), storage(g, "tri values", nt * 4)
	st.rects, st.offsets = storage(g, "tri rects", nt * 8), storage(g, "tri offsets", nt * 4)
	st.extent, st.took = storage(g, "tri extents", nt * 4), storage(g, "tri took", nt * 4)
	st.sizes, st.weight, st.seen = storage(g, "tri sizes", nt * 4), storage(g, "tri weights", nt * 4), storage(g, "tri seen", nt * 4)
	st.grads = storage(g, "tri gradients", nt * cpu.TRI_GRADS * 4)
	st.args, st.pair_args = storage(g, "tri args", 16), storage(g, "tri pair args", 16)
	st.dispatch = storage(g, "tri dispatch", 16, {.Indirect})
	st.pair_keys, st.pair_vals = storage(g, "tri pair keys", np * 4), storage(g, "tri pair values", np * 4)
	st.ranges = storage(g, "tri ranges", u64(tx * ty) * 8)
	st.pixels, st.samples = storage(g, "tri pixels", sp * 8), storage(g, "tri samples", sp * 16)
	st.image, st.dl_dc = storage(g, "tri image", px * 16), storage(g, "tri dL/dC", px * 16)

	st.flag_scan = render.scan_init(g, st.flags, cap_tris) or_return
	st.offset_scan = render.scan_init(g, st.offsets, cap_tris) or_return
	st.depth_sort = render.sort_init(g, "tri depth sort", cap_tris, st.keys, st.vals, st.args, cpu.DEPTH_KEY_BITS) or_return
	D :: render.SORT_DIGIT_BITS
	tile_bits := (max(int(32 - bits.count_leading_zeros(tx * ty - 1)), D) + D - 1) / D * D
	st.tile_sort = render.sort_init(g, "tri tile sort", st.capacity, st.pair_keys, st.pair_vals, st.pair_args, tile_bits) or_return

	RO, RW :: wgpu.BufferBindingType.ReadOnlyStorage, wgpu.BufferBindingType.Storage
	common :: proc(code: string) -> string {return fmt.tprintf("%s%s", TRI_COMMON_WGSL, code)}
	u := Bound{.Uniform, st.uniform, size_of(Tri_Uniform)}
	st.setup = kernels_init(g, "tri setup", common(TRI_SETUP_WGSL), {
		u, {RO, st.verts, nv * 32}, {RO, st.index, nt * 12}, {RW, st.tris, nt * TRI_SCREEN_BYTES}, {RW, st.flags, nt * 4}, {RO, st.flag_scan.total, 4},
		{RW, st.rects, nt * 8}, {RW, st.tkeys, nt * 4}, {RW, st.keys, nt * 4}, {RW, st.vals, nt * 4}, {RW, st.args, 16}, {RW, st.dispatch, 16}, {RW, st.extent, nt * 4},
	})
	bin := [10]Bound{
		{.Uniform, st.step_params, size_of(Step_Params)}, {RO, st.args, 16}, {RO, st.depth_sort.out_vals, nt * 4}, {RO, st.rects, nt * 8}, {RW, st.offsets, nt * 4},
		{RO, st.offset_scan.total, 4}, {RW, st.pair_args, 16}, {RW, st.pair_keys, np * 4}, {RW, st.pair_vals, np * 4}, {RW, st.ranges, u64(tx * ty) * 8},
	}
	st.bin = kernels_init(g, "tri bin", STEP_BIN_WGSL, bin[:])
	bin[7].buffer, bin[8].buffer = st.tile_sort.out_keys, st.tile_sort.out_vals
	st.bin_sorted = kernels_group(g, "tri bin sorted", st.bin.bgl, bin[:])
	st.raster = kernels_init(g, "tri raster", common(TRI_RASTER_WGSL), {
		u, {RO, st.tris, nt * TRI_SCREEN_BYTES}, {RO, st.tile_sort.out_vals, np * 4}, {RO, st.ranges, u64(tx * ty) * 8}, {RW, st.pixels, sp * 8},
		{RW, st.samples, sp * 16}, {RW, st.took, nt * 4}, {RW, st.image, px * 16}, {RO, st.dl_dc, px * 16}, {RW, st.grads, nt * cpu.TRI_GRADS * 4},
	})
	st.back = kernels_init(g, "tri back", common(TRI_BACK_WGSL), {
		u, {.Uniform, st.adam_uniform, size_of(Tri_Adam_Uniform)}, {RW, st.verts, nv * 32}, {RO, st.index, nt * 12}, {RO, st.tris, nt * TRI_SCREEN_BYTES},
		{RO, st.tkeys, nt * 4}, {RO, st.grads, nt * cpu.TRI_GRADS * 4}, {RW, st.vgrads, nv * 32}, {RW, st.m, nv * 32}, {RW, st.v, nv * 32},
	})
	st.record = kernels_init(g, "tri record", common(TRI_RECORD_WGSL), {u, {RO, st.took, nt * 4}, {RO, st.extent, nt * 4}, {RW, st.weight, nt * 4}, {RW, st.sizes, nt * 4}, {RW, st.seen, nt * 4}})
	st.pipes = {
		.Project = kernel(g, st.setup, "project"), .Compact = kernel(g, st.setup, "compact"), .Finish_Compact = kernel(g, st.setup, "finish_compact"),
		.Count = kernel(g, st.bin, "count"), .Finish = kernel(g, st.bin, "finish"), .Emit = kernel(g, st.bin, "emit"), .Find_Ranges = kernel(g, st.bin, "find_ranges"),
		.Forward = kernel(g, st.raster, "forward"), .Opaque = kernel(g, st.raster, "opaque"), .Resolve = kernel(g, st.raster, "resolve"), .Backward = kernel(g, st.raster, "backward"),
		.Back = kernel(g, st.back, "back"), .Adam = kernel(g, st.back, "adam"), .Record = kernel(g, st.record, "record"),
	}
	for p in st.pipes do if p == nil {
		fmt.eprintln("triangles: no pipeline (the error is printed above)")
		return st, false
	}
	st.fit = fit_loss_init(g, w, h, st.image, st.dl_dc, exposure_slots) or_return
	return st, true
}

tri_step_destroy :: proc(st: ^Tri_Step) {
	fit_destroy(&st.fit)
	for p in st.pipes do if p != nil do wgpu.ComputePipelineRelease(p)
	if st.bin_sorted != nil do wgpu.BindGroupRelease(st.bin_sorted)
	for k in ([]^Kernels{&st.setup, &st.bin, &st.raster, &st.back, &st.record}) do kernels_destroy(k)
	render.scan_destroy(&st.flag_scan)
	render.scan_destroy(&st.offset_scan)
	render.sort_destroy(&st.depth_sort)
	render.sort_destroy(&st.tile_sort)
	buffers := []wgpu.Buffer{
		st.uniform, st.adam_uniform, st.step_params, st.verts, st.index, st.m, st.v, st.tris, st.flags, st.rects, st.tkeys, st.keys, st.vals, st.args, st.dispatch, st.extent, st.took, st.sizes, st.seen,
		st.offsets, st.pair_args, st.pair_keys, st.pair_vals, st.ranges, st.pixels, st.samples, st.weight, st.image, st.dl_dc, st.grads, st.vgrads,
	}
	for b in buffers do gpu.release_buffer(b)
	st^ = {}
}

// The mesh into the buffers, and what the refine goes by cleared.
tri_upload :: proc(g: ^gpu.Device, st: ^Tri_Step, mesh: cpu.Tri_Mesh) {
	nv, nt := len(mesh.verts), len(mesh.index)
	assert(nv <= int(st.cap_verts) && nt <= int(st.cap_tris), "the mesh fits the buffers")
	st.u.n, st.u.verts = u32(nt), u32(nv)
	if nt > 0 {
		wgpu.QueueWriteBuffer(g.queue, st.verts, 0, raw_data(mesh.verts), uint(nv * 32))
		wgpu.QueueWriteBuffer(g.queue, st.m, 0, raw_data(mesh.m), uint(nv * 32))
		wgpu.QueueWriteBuffer(g.queue, st.v, 0, raw_data(mesh.v), uint(nv * 32))
		wgpu.QueueWriteBuffer(g.queue, st.index, 0, raw_data(mesh.index), uint(nt * 12))
	}
	tri_clear_record(g, st)
}

tri_clear_record :: proc(g: ^gpu.Device, st: ^Tri_Step) {
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	for b in ([]wgpu.Buffer{st.weight, st.sizes, st.seen}) do wgpu.CommandEncoderClearBuffer(enc, b, 0, u64(st.cap_tris) * 4)
	gpu.submit_wait(g, enc)
}

// The vertices and Adam's moments back, and the triangles' record.
tri_download :: proc(g: ^gpu.Device, st: ^Tri_Step, mesh: ^cpu.Tri_Mesh) -> (weight, size: []f32, seen: []u32, ok: bool) {
	gpu.read_rows(g, st.verts, mesh.verts[:]) or_return
	gpu.read_rows(g, st.m, mesh.m[:]) or_return
	gpu.read_rows(g, st.v, mesh.v[:]) or_return
	weight, size = make([]f32, len(mesh.index)), make([]f32, len(mesh.index))
	gpu.read_rows(g, st.weight, weight) or_return
	gpu.read_rows(g, st.sizes, size) or_return
	seen = make([]u32, len(mesh.index))
	gpu.read_rows(g, st.seen, seen) or_return
	return weight, size, seen, true
}

// The camera of a photo at the image's size, and the look; before the submit.
// photo, seen_over: for the record, which photo it is and how much of a pixel a
// triangle must be there to be seen in it. sky: what is behind the sky's pixels
// (fit_set_sky; the image itself has the background there).
tri_set :: proc(g: ^gpu.Device, st: ^Tri_Step, cam: cpu.Project_Camera, look: cpu.Tri_Look, photo := 0, seen_over: f64 = 0, sky := [3]f32{}, depths := false) {
	st.u.depths = u32(depths)
	st.u.sky = {sky.r, sky.g, sky.b, 0}
	st.u.photo, st.u.seen_over = u32(photo), f32(seen_over)
	c := cpu.tri_camera_scaled(cpu.tri_camera(cam), int(st.ss))
	st.u.view = cam.view
	st.u.f, st.u.c = {f32(c.fx), f32(c.fy)}, {f32(c.cx), f32(c.cy)}
	st.u.near, st.u.far = cam.near, cam.far
	st.u.background = {f32(look.background.r), f32(look.background.g), f32(look.background.b), f32(look.alpha_max)}
	st.u.sigma, st.u.floor = f32(look.sigma), f32(look.floor)
	wgpu.QueueWriteBuffer(g.queue, st.uniform, 0, &st.u, size_of(st.u))
}

// Adam's rates; which step it is, each vertex counts for itself (cpu.tri_adam).
tri_set_adam :: proc(g: ^gpu.Device, st: ^Tri_Step, lr_position, lr_logit, lr_colour: f64) {
	B1, B2 :: 0.9, 0.999
	a := Tri_Adam_Uniform{
		lr_position = f32(lr_position), lr_logit = f32(lr_logit), lr_colour = f32(lr_colour),
		beta1 = B1, beta2 = B2, one_minus_beta1 = f32(1 - f64(B1)), one_minus_beta2 = f32(1 - f64(B2)), eps = 1e-15,
	}
	wgpu.QueueWriteBuffer(g.queue, st.adam_uniform, 0, &a, size_of(a))
}

Tri_Encode :: enum {
	Look,     // the image, soft
	Opaque,   // the image, as an engine draws the mesh
	Record,   // the image, and what it shows of each triangle into the record
	Gradient, // both, and dL/d(every vertex) from what st.dl_dc holds
	Train,    // both, the loss against st.fit.target, the gradients, Adam
}

tri_encode :: proc(st: ^Tri_Step, enc: wgpu.CommandEncoder, what: Tri_Encode) {
	begin :: proc(enc: wgpu.CommandEncoder) -> wgpu.ComputePassEncoder {
		return wgpu.CommandEncoderBeginComputePass(enc, &{label = "triangles"})
	}
	end :: proc(p: wgpu.ComputePassEncoder) {
		wgpu.ComputePassEncoderEnd(p)
		wgpu.ComputePassEncoderRelease(p)
	}
	run :: proc(st: ^Tri_Step, p: wgpu.ComputePassEncoder, group: wgpu.BindGroup, which: Tri_Pipe, x, y: u32) {
		wgpu.ComputePassEncoderSetBindGroup(p, 0, group)
		wgpu.ComputePassEncoderSetPipeline(p, st.pipes[which])
		wgpu.ComputePassEncoderDispatchWorkgroups(p, x, y, 1)
	}
	indirect :: proc(st: ^Tri_Step, p: wgpu.ComputePassEncoder, which: Tri_Pipe) {
		wgpu.ComputePassEncoderSetBindGroup(p, 0, st.bin.group)
		wgpu.ComputePassEncoderSetPipeline(p, st.pipes[which])
		wgpu.ComputePassEncoderDispatchWorkgroupsIndirect(p, st.dispatch, 0)
	}
	nx, ny := gpu.dispatch_2d(st.cap_tris, 256)
	tx, ty := st.u.tiles_x, st.u.tiles_y
	wgpu.CommandEncoderClearBuffer(enc, st.ranges, 0, u64(tx * ty) * 8)
	wgpu.CommandEncoderClearBuffer(enc, st.took, 0, u64(max(st.u.n, 1)) * 4)
	p := begin(enc)
	run(st, p, st.setup.group, .Project, nx, ny)
	render.scan_record(&st.flag_scan, p)
	run(st, p, st.setup.group, .Compact, nx, ny)
	run(st, p, st.setup.group, .Finish_Compact, 1, 1)
	render.sort_record(&st.depth_sort, p)
	indirect(st, p, .Count)
	render.scan_record(&st.offset_scan, p)
	run(st, p, st.bin.group, .Finish, 1, 1)
	indirect(st, p, .Emit)
	render.sort_record(&st.tile_sort, p)
	rx, ry := gpu.dispatch_2d(st.capacity, 256)
	run(st, p, st.bin_sorted, .Find_Ranges, rx, ry)
	run(st, p, st.raster.group, .Opaque if what == .Opaque else .Forward, tx, ty)
	run(st, p, st.raster.group, .Resolve, (st.w + 15) / 16, (st.h + 15) / 16)
	bx, by := gpu.dispatch_2d(max(st.u.n, 1), 256)
	if what != .Look && what != .Opaque do run(st, p, st.record.group, .Record, bx, by)
	end(p)
	if what < .Gradient do return
	if what == .Train do loss_encode(&st.fit, enc)
	wgpu.CommandEncoderClearBuffer(enc, st.grads, 0, u64(max(st.u.n, 1)) * cpu.TRI_GRADS * 4)
	wgpu.CommandEncoderClearBuffer(enc, st.vgrads, 0, u64(max(st.u.verts, 1)) * 32)
	p = begin(enc)
	run(st, p, st.raster.group, .Backward, tx, ty)
	run(st, p, st.back.group, .Back, bx, by)
	if what == .Train {
		vx, vy := gpu.dispatch_2d(max(st.u.verts, 1), 256)
		run(st, p, st.back.group, .Adam, vx, vy)
	}
	end(p)
}
