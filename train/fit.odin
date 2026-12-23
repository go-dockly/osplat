package train

// Next step 2, stage 4: the loss and the optimizer on the GPU, and a fit.
//
// Train_Loss: L = (1 − λ) · L1 + λ · (1 − SSIM) of the step's image against
// a target (cpu.loss_l1_ssim, which has the maths), and its gradient into the
// blend's dL/dC, in four passes over the pixels:
//   blur_h   per pixel and channel the window's horizontal sums of x, y, x²,
//            y², x·y (15 numbers)
//   ssim     the vertical sums: the means and moments; SSIM; per pixel the
//            loss's share ((1 − λ)|x − y| + λ (1 − S), over N), summed per
//            workgroup and added to one f32 with atomicAdd; dL/dS times
//            SSIM's partials (9 numbers)
//   dblur_h  the partials' horizontal sums
//   grad     their vertical sums, then dL/dC with L1's sign term
// The window is symmetric with zero padding, so taking the partials back
// through it is the same blur.
//
// Exposure (fit_set_exposure, training on photos with
// --photo-exposure): the loss compares gain · C + offset with the target,
// per channel, and dL/dC is gain times the loss's. The photo's own gain and
// offset are fitted each step to the image, before the loss
// (cpu.exposure_fit: least squares, pulled toward 1 and 0 by
// cpu.EXPOSURE_RIDGE), and the loss uses them relative to the mean over the
// photos fitted so far (cpu.exposure_relative): the average photo is
// identity, so what all photos share (home's are brighter than Brush's base
// colour) stays the splats' to carry; 0049 used them as fitted, and the
// offsets took that brightness while the splats went darker (held out
// −0.91 dB). Two passes:
//   stats    per channel the sums of C, Y, C², C·Y, per workgroup, added with
//            atomicAdd (positive terms)
//   solve    one thread: the 2 x 2 system per channel, into that photo's slot
//            (marked fitted), then the mean over the fitted slots and the
//            relative exposure, into the last slot, which the loss reads
// They are held fixed for the step's gradient. Slot 0 is identity: off.
//
// Sky (fit_set_sky, training with --photo-sky): the target's w says what a
// pixel is. 1: the photo's. 0.5, the sky's edge: nothing, image and target are
// both black there. 0, sky: the image is composited on a colour drawn anew
// every step instead of the background, and that colour is its target, so the
// only way to a small loss is to let it through: splats fade there, which a
// fixed colour would only teach them to take on. The exposure is neither
// fitted nor used in either. dL/dC's w tells the blend's backward pass which
// background a pixel had: 0 the photo's, 1 the sky's, -1 its edge.
//
// Train_Adam: Adam per parameter (cpu.adam_step), one thread per splat over
// its 16 floats (the pads have rate 0), the bias corrections from the CPU.
// A splat whose bit is set in f.frozen (fit_freeze) is skipped: its
// parameters, m and v stay as they are (train/photos_train.odin freezes what is
// outside the cut; it still draws and still gets gradients).
//
// step_encode runs the loss after the forward pass and Adam after the
// projection's backward when given a Fit; each has a timestamp pair.
//
// --check fit (fit_check): targets rendered from the cloud's splats
// for three views, the splats perturbed, then FIT_STEPS steps cycling over
// the views. The first step's loss and dL/dC against cpu.loss_l1_ssim, the
// first two Adam steps against cpu.adam_step, and the loss of each view
// must fall. Then every other splat frozen for a round more: those must keep
// their parameters bit for bit, and some of the rest must move. Then the
// exposure: view 0's target through a known gain and offset, and the GPU's
// fitted exposure, loss and dL/dC against the CPU's.

import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:slice"
import "core:strings"
import "core:time"

import "vendor:wgpu"

import "../cpu"
import "../check"
import "../../owgpu/gpu"
import "../render"

LOSS_WGSL :: `
struct Loss_Params {
	w: u32,
	h: u32,
	inv_n: f32,  // 1 / (3 w h)
	lambda: f32,
	c1: f32,
	c2: f32,
	exp_slot: u32, // 0: no exposure
	n_slots: u32,  // the photos' slots are 1 to n_slots − 1; slot n_slots is the one the loss uses
	masked: u32,   // 1: the target's w says what is sky
	open_most: f32, // the exposure is fitted where no more than this of the background shows; 0: everywhere
	_p1: u32,
	_p2: u32,
	bg: vec4<f32>,  // the image's background
	sky: vec4<f32>, // and the sky's
}

@group(0) @binding(0) var<uniform> P: Loss_Params;
@group(0) @binding(1) var<storage, read> image: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> tgt: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dl_dc: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> sums: array<f32>;   // 15 per pixel, then 9
@group(0) @binding(5) var<storage, read_write> ds: array<f32>;     // 9 per pixel
@group(0) @binding(6) var<storage, read_write> loss_out: array<atomic<f32>>;
@group(0) @binding(7) var<storage, read_write> exposure: array<vec4<f32>>; // per slot: gain, offset
@group(0) @binding(8) var<storage, read_write> stats: array<atomic<f32>>;  // C, Y, C², C·Y (3 each), the pixels

var<private> G: array<f32, 11> = array<f32, 11>(WINDOW);

// 0: the photo's, 1: the sky's edge, 2: sky
fn kind(p: u32) -> u32 {
	if (P.masked == 0u) { return 0u; }
	let w = tgt[p].w;
	if (w > 0.75) { return 0u; }
	if (w > 0.25) { return 1u; }
	return 2u;
}

// the target as the loss sees it
fn want(p: u32) -> vec3<f32> {
	let k = kind(p);
	if (k == 1u) { return vec3<f32>(0.0); }
	if (k == 2u) { return P.sky.rgb; }
	return tgt[p].rgb;
}

// the image as the loss sees it: through the slot's exposure
fn img(p: u32) -> vec3<f32> {
	let x = image[p].rgb;
	let k = kind(p);
	if (k == 1u) { return vec3<f32>(0.0); }
	if (k == 2u) { return x + image[p].w * (P.sky.rgb - P.bg.rgb); }
	if (P.exp_slot == 0u) { return x; }
	return exposure[2u * P.n_slots].xyz * x + exposure[2u * P.n_slots + 1u].xyz;
}

fn rd3(at: u32) -> vec3<f32> {
	return vec3<f32>(sums[at], sums[at + 1u], sums[at + 2u]);
}

fn wr3(at: u32, v: vec3<f32>) {
	sums[at] = v.x;
	sums[at + 1u] = v.y;
	sums[at + 2u] = v.z;
}

@compute @workgroup_size(16, 16)
fn blur_h(@builtin(global_invocation_id) gid: vec3<u32>) {
	if (gid.x >= P.w || gid.y >= P.h) { return; }
	let row = gid.y * P.w;
	var sx = vec3<f32>(0.0);
	var sy = vec3<f32>(0.0);
	var sxx = vec3<f32>(0.0);
	var syy = vec3<f32>(0.0);
	var sxy = vec3<f32>(0.0);
	for (var k = -5; k <= 5; k++) {
		let xx = i32(gid.x) + k;
		if (xx < 0 || xx >= i32(P.w)) { continue; }
		let g = G[k + 5];
		let x = img(row + u32(xx));
		let y = want(row + u32(xx));
		sx += g * x;
		sy += g * y;
		sxx += g * x * x;
		syy += g * y * y;
		sxy += g * x * y;
	}
	let at = (row + gid.x) * 15u;
	wr3(at, sx);
	wr3(at + 3u, sy);
	wr3(at + 6u, sxx);
	wr3(at + 9u, syy);
	wr3(at + 12u, sxy);
}

var<workgroup> part: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn ssim(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
	var contrib = 0.0;
	if (gid.x < P.w && gid.y < P.h) {
		var mx = vec3<f32>(0.0);
		var my = vec3<f32>(0.0);
		var exx = vec3<f32>(0.0);
		var eyy = vec3<f32>(0.0);
		var exy = vec3<f32>(0.0);
		for (var k = -5; k <= 5; k++) {
			let yy = i32(gid.y) + k;
			if (yy < 0 || yy >= i32(P.h)) { continue; }
			let g = G[k + 5];
			let at = (u32(yy) * P.w + gid.x) * 15u;
			mx += g * rd3(at);
			my += g * rd3(at + 3u);
			exx += g * rd3(at + 6u);
			eyy += g * rd3(at + 9u);
			exy += g * rd3(at + 12u);
		}
		let a1 = 2.0 * mx * my + P.c1;
		let a2 = 2.0 * (exy - mx * my) + P.c2;
		let b1 = mx * mx + my * my + P.c1;
		let b2 = exx - mx * mx + eyy - my * my + P.c2;
		// cpu.ssim_partials: nothing divides by a2, which crosses zero (0058)
		let q = 1.0 / (b1 * b2);
		let s = a1 * a2 * q;
		let dS = -P.lambda * P.inv_n;
		let p = gid.y * P.w + gid.x;
		let dm = dS * (2.0 * my * (a2 - a1) * q - 2.0 * mx * s / b1 + 2.0 * mx * s / b2);
		let dxx = dS * (-s / b2);
		let dxy = dS * 2.0 * a1 * q;
		let at = p * 9u;
		ds[at] = dm.x; ds[at + 1u] = dm.y; ds[at + 2u] = dm.z;
		ds[at + 3u] = dxx.x; ds[at + 4u] = dxx.y; ds[at + 5u] = dxx.z;
		ds[at + 6u] = dxy.x; ds[at + 7u] = dxy.y; ds[at + 8u] = dxy.z;
		let d = abs(img(p) - want(p));
		// λ (1 − S), not λ + Σ −λ S: a sum of small positive terms, whose f32
		// error follows the loss, not λ (a loss of 0.003 was 5.5e-7 off that way)
		let one_minus = vec3<f32>(1.0) - s;
		contrib = P.inv_n * ((1.0 - P.lambda) * (d.x + d.y + d.z) + P.lambda * (one_minus.x + one_minus.y + one_minus.z));
	}
	part[li] = contrib;
	workgroupBarrier();
	for (var stride = 128u; stride > 0u; stride = stride / 2u) {
		if (li < stride) { part[li] += part[li + stride]; }
		workgroupBarrier();
	}
	if (li == 0u) { atomicAdd(&loss_out[0], part[0]); }
}

@compute @workgroup_size(16, 16)
fn dblur_h(@builtin(global_invocation_id) gid: vec3<u32>) {
	if (gid.x >= P.w || gid.y >= P.h) { return; }
	let row = gid.y * P.w;
	var bm = vec3<f32>(0.0);
	var bxx = vec3<f32>(0.0);
	var bxy = vec3<f32>(0.0);
	for (var k = -5; k <= 5; k++) {
		let xx = i32(gid.x) + k;
		if (xx < 0 || xx >= i32(P.w)) { continue; }
		let g = G[k + 5];
		let at = (row + u32(xx)) * 9u;
		bm += g * vec3<f32>(ds[at], ds[at + 1u], ds[at + 2u]);
		bxx += g * vec3<f32>(ds[at + 3u], ds[at + 4u], ds[at + 5u]);
		bxy += g * vec3<f32>(ds[at + 6u], ds[at + 7u], ds[at + 8u]);
	}
	let at = (row + gid.x) * 9u;
	wr3(at, bm);
	wr3(at + 3u, bxx);
	wr3(at + 6u, bxy);
}

@compute @workgroup_size(16, 16)
fn grad(@builtin(global_invocation_id) gid: vec3<u32>) {
	if (gid.x >= P.w || gid.y >= P.h) { return; }
	var bm = vec3<f32>(0.0);
	var bxx = vec3<f32>(0.0);
	var bxy = vec3<f32>(0.0);
	for (var k = -5; k <= 5; k++) {
		let yy = i32(gid.y) + k;
		if (yy < 0 || yy >= i32(P.h)) { continue; }
		let g = G[k + 5];
		let at = (u32(yy) * P.w + gid.x) * 9u;
		bm += g * rd3(at);
		bxx += g * rd3(at + 3u);
		bxy += g * rd3(at + 6u);
	}
	let p = gid.y * P.w + gid.x;
	let x = img(p);
	let y = want(p);
	let k = kind(p);
	if (k == 1u) {
		dl_dc[p] = vec4<f32>(0.0, 0.0, 0.0, -1.0); // w: 0 the photo's, 1 sky, -1 its edge
		return;
	}
	var dl = bm + 2.0 * x * bxx + y * bxy + (1.0 - P.lambda) * P.inv_n * sign(x - y);
	if (P.exp_slot != 0u && k == 0u) { dl = exposure[2u * P.n_slots].xyz * dl; } // the exposure held fixed
	dl_dc[p] = vec4<f32>(dl, select(0.0, 1.0, k == 2u));
}

@compute @workgroup_size(16, 16)
fn exp_stats(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
	var x = vec3<f32>(0.0);
	var y = vec3<f32>(0.0);
	var one = 0.0;
	if (gid.x < P.w && gid.y < P.h) {
		let p = gid.y * P.w + gid.x;
		if (kind(p) == 0u && (P.open_most == 0.0 || image[p].w <= P.open_most)) {
			x = image[p].rgb;
			y = tgt[p].rgb;
			one = 1.0;
		}
	}
	var v = array<vec3<f32>, 5>(x, y, x * x, x * y, vec3<f32>(one));
	for (var j = 0u; j < 13u; j++) {
		part[li] = v[j / 3u][j % 3u];
		workgroupBarrier();
		for (var stride = 128u; stride > 0u; stride = stride / 2u) {
			if (li < stride) { part[li] += part[li + stride]; }
			workgroupBarrier();
		}
		if (li == 0u) { atomicAdd(&stats[j], part[0]); }
		workgroupBarrier();
	}
}

@compute @workgroup_size(1)
fn exp_solve() {
	let inv = 1.0 / max(atomicLoad(&stats[12]), 1.0); // the photo's own pixels
	let mu = RIDGE;
	var gain = vec3<f32>(1.0);
	var off = vec3<f32>(0.0);
	for (var c = 0u; c < 3u; c++) {
		let ex = atomicLoad(&stats[c]) * inv;
		let ey = atomicLoad(&stats[3u + c]) * inv;
		let exx = atomicLoad(&stats[6u + c]) * inv;
		let exy = atomicLoad(&stats[9u + c]) * inv;
		let det = (exx + mu) * (1.0 + mu) - ex * ex;
		gain[c] = ((exy + mu) * (1.0 + mu) - ex * ey) / det;
		off[c] = ((exx + mu) * ey - ex * (exy + mu)) / det;
	}
	var fitted = 1.0;
	if (P.open_most > 0.0 && atomicLoad(&stats[12]) * 100.0 < f32(P.w * P.h)) { // too little to go by
		gain = vec3<f32>(1.0);
		off = vec3<f32>(0.0);
		fitted = 0.0;
	}
	exposure[2u * P.exp_slot] = vec4<f32>(gain, fitted); // w: fitted
	exposure[2u * P.exp_slot + 1u] = vec4<f32>(off, 0.0);
	// the mean over the fitted photos, and this photo's relative to it
	var mg = vec3<f32>(0.0);
	var mo = vec3<f32>(0.0);
	var k = 0.0;
	for (var s = 1u; s < P.n_slots; s++) {
		let e = exposure[2u * s];
		if (e.w > 0.5) {
			mg += e.xyz;
			mo += exposure[2u * s + 1u].xyz;
			k += 1.0;
		}
	}
	if (k == 0.0) { // none is yet
		mg = vec3<f32>(1.0);
		k = 1.0;
	}
	mg /= k;
	mo /= k;
	exposure[2u * P.n_slots] = vec4<f32>(gain / mg, k);
	exposure[2u * P.n_slots + 1u] = vec4<f32>(off - gain * mo / mg, 0.0);
}
`

ADAM_WGSL :: `
struct Adam_Params {
	lr: array<vec4<f32>, 4>, // per float of a splat's 16
	beta1: f32,
	beta2: f32,
	eps: f32,
	bc1: f32,  // 1 - beta1^t
	bc2: f32,  // 1 - beta2^t
	n: u32,    // the live splats (cpu/mcmc.odin); the buffers may hold more
	one_minus_beta1: f32, // from the CPU: 1 - f32(0.999) is 1.3e-5 off 0.001
	one_minus_beta2: f32,
	// cpu.Mcmc: all zero for plain Adam
	visible_only: u32, // skip the splats this view culls (culls != 0): m and v unchanged
	opacity_reg: f32,  // already over the live count
	scale_reg: f32,    // cpu.mcmc_scale_reg: over 3 times the live count and the radius
	noise: f32,        // cpu.mcmc_noise_factor: the position's rate times noise_lr over the radius²; 0: none
	step: u32,         // t, the noise's draw
	seed: u32,
	noise_kind: u32,   // 0: MCMC's (cpu.mcmc_noise), 1: Brush's (cpu.brush_noise, 0061)
	noise_clamp: f32,  // Brush's: each axis within +- this
	brush_colour: u32, // 0072, cpu.Adam.brush_colour: the colour by Adam-mini (one v over its channels), unclamped
	free_colour: u32,  // cpu.Adam.free_colour: per channel, not clamped
	_p1: u32,
	_p2: u32,
}

const SH_C0: f32 = 0.28209479177387814;

@group(0) @binding(0) var<uniform> A: Adam_Params;
@group(0) @binding(1) var<storage, read_write> params: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> grads: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> m: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> v: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> frozen: array<u32>; // a bit per splat
@group(0) @binding(6) var<storage, read> culls: array<u32>;  // this step's, per splat
@group(0) @binding(7) var<storage, read> blend_grads: array<f32>; // the blend's 9 per splat
// cpu/nonfinite.odin's record: counts, then the first splat whose gradient was
// not finite (claim A) and the first that the update made not finite (claim B)
@group(0) @binding(8) var<storage, read_write> bad: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read> drawn: array<u32>;  // this step's, per splat: 1 if the forward blended a fragment of it

// cpu.pcg and cpu.noise_uniform
fn pcg(x: u32) -> u32 {
	let s = x * 747796405u + 2891336453u;
	let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
	return (w >> 22u) ^ w;
}
fn uniform01(i: u32, k: u32) -> f32 {
	let h = pcg(i ^ pcg(A.step ^ pcg(k + A.seed)));
	return (f32(h >> 8u) + 0.5) / 16777216.0;
}

fn sigmoid(x: f32) -> f32 {
	return 1.0 / (1.0 + exp(-x));
}

// by the bits: Metal compiles with fast maths, where x != x may fold to false
fn finite4(v: vec4<f32>) -> vec4<bool> {
	return (bitcast<vec4<u32>>(v) & vec4<u32>(0x7f800000u)) != vec4<u32>(0x7f800000u);
}
// 0067: the opacity the projection draws with under the record's floor
// (p1.w; cpu.brush_floored): Π s / sqrt(s² + f²) of it, clamped
fn floored_opacity(p0: vec4<f32>, p1: vec4<f32>) -> f32 {
	let o = sigmoid(p0.w);
	if (!(p1.w > 0.0)) { return o; }
	let sc = exp(p1.xyz);
	let r = sc / sqrt(sc * sc + vec3<f32>(p1.w * p1.w));
	return clamp(o * r.x * r.y * r.z, 1e-6, 1.0 - 1e-6);
}
fn finite_splat(p: array<vec4<f32>, 4>) -> bool {
	return all(finite4(p[0])) && all(finite4(p[1])) && all(finite4(p[2])) && all(finite4(p[3]));
}
fn put_vec(at: u32, v: vec4<f32>) {
	atomicStore(&bad[at], bitcast<u32>(v.x));
	atomicStore(&bad[at + 1u], bitcast<u32>(v.y));
	atomicStore(&bad[at + 2u], bitcast<u32>(v.z));
	atomicStore(&bad[at + 3u], bitcast<u32>(v.w));
}

@compute @workgroup_size(256)
fn adam(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = gid.x + gid.y * nwg.x * 256u;
	if (i >= A.n) { return; }
	if (((frozen[i >> 5u] >> (i & 31u)) & 1u) != 0u) { return; }
	var before: array<vec4<f32>, 4>;
	for (var k = 0u; k < 4u; k++) { before[k] = params[i * 4u + k]; }
	let o_before = floored_opacity(before[0], before[1]); // Brush's noise fades by the forward's opacity (0067: under the floor)
	var gsum: array<vec4<f32>, 4>;
	if (A.visible_only == 0u || culls[i] == 0u) {
		// 0057: a gradient not finite leaves the splat as it is (m, v and the
		// parameters), counted by part; the first one is kept for the replay
		var gr: array<vec4<f32>, 4>;
		for (var k = 0u; k < 4u; k++) { gr[k] = grads[i * 4u + k]; }
		let f0 = finite4(gr[0]);
		let f1 = finite4(gr[1]);
		let f2 = finite4(gr[2]);
		let f3 = finite4(gr[3]);
		let parts = array<bool, 5>(all(f0.xyz), f0.w, all(f1.xyz), all(f2), all(f3.xyz));
		if (!(parts[0] && parts[1] && parts[2] && parts[3] && parts[4])) {
			atomicAdd(&bad[0], 1u);
			for (var k = 0u; k < 5u; k++) { if (!parts[k]) { atomicAdd(&bad[1u + k], 1u); } }
			if (atomicAdd(&bad[6], 1u) == 0u) {
				atomicStore(&bad[16], i);
				atomicStore(&bad[17], A.step);
				atomicStore(&bad[18], culls[i]);
				for (var k = 0u; k < 4u; k++) {
					put_vec(20u + 4u * k, before[k]);
					put_vec(36u + 4u * k, gr[k]);
				}
				for (var k = 0u; k < 9u; k++) { atomicStore(&bad[52u + k], bitcast<u32>(blend_grads[i * 9u + k])); }
			}
			return;
		}
		// the regularisers' gradients: opacity's through the sigmoid, scale's through exp
		let p0 = before[0];
		let p1 = before[1];
		// dσ/dlogit as σ(x) σ(-x): 1 - σ(x) in f32 keeps only ulp(1) / (1 - o)
		// of its bits, 3.7e-6 at o = 0.984, where Adam's step can turn on r's
		// last bits (the image's gradient cancelling it to near eps)
		var add: array<vec4<f32>, 4>;
		add[0] = vec4<f32>(0.0, 0.0, 0.0, A.opacity_reg * sigmoid(p0.w) * sigmoid(-p0.w));
		add[1] = vec4<f32>(A.scale_reg * exp(p1.xyz), 0.0);
		for (var k = 0u; k < 4u; k++) {
			let j = i * 4u + k;
			let g = gr[k] + add[k];
			gsum[k] = g;
			if (k == 3u && A.brush_colour != 0u) { break; }
			let mj = A.beta1 * m[j] + A.one_minus_beta1 * g;
			let vj = A.beta2 * v[j] + A.one_minus_beta2 * g * g;
			m[j] = mj;
			v[j] = vj;
			params[j] -= A.lr[k] * (mj / A.bc1) / (sqrt(vj / A.bc2) + A.eps);
		}
		let c = i * 4u + 3u;
		if (A.brush_colour != 0u) {
			// cpu.adam_colour_mini (0072): one v over the three channels, in SH
			// units, kept in all three slots; m per channel; no clamp
			let g = gr[3].xyz;
			let vs = A.beta2 * v[c].x + A.one_minus_beta2 * SH_C0 * SH_C0 * dot(g, g) / 3.0;
			let mj = A.beta1 * m[c].xyz + A.one_minus_beta1 * g;
			m[c] = vec4<f32>(mj, m[c].w);
			v[c] = vec4<f32>(vs, vs, vs, v[c].w);
			params[c] = vec4<f32>(params[c].xyz - SH_C0 * A.lr[3].xyz * (mj / A.bc1) / (sqrt(vs / A.bc2) + A.eps), params[c].w);
		} else if (A.free_colour == 0u) {
			// the colour in [0, 1], as cpu.adam_step: what 8 bits hold
			params[c] = vec4<f32>(clamp(params[c].xyz, vec3<f32>(0.0), vec3<f32>(1.0)), params[c].w);
		}
	}
	if (A.noise > 0.0 && A.noise_kind == 1u) {
		// cpu.brush_noise: the splats the view drew (Brush's visible), (1 - o)^150 by squaring, isotropic, clamped
		if (drawn[i] != 0u) {
			let u0 = uniform01(i, 0u);
			let u1 = uniform01(i, 1u);
			let u2 = uniform01(i, 2u);
			let u3 = uniform01(i, 3u);
			let r1 = sqrt(-2.0 * log(u0));
			let r2 = sqrt(-2.0 * log(u2));
			let TAU = 6.283185307179586;
			let e = vec3<f32>(r1 * cos(TAU * u1), r1 * sin(TAU * u1), r2 * cos(TAU * u3));
			let x = max(1.0 - o_before, 0.0);
			let x2 = x * x;
			let x4 = x2 * x2;
			let x16 = x4 * x4 * x4 * x4;
			let x128 = x16 * x16 * x16 * x16 * x16 * x16 * x16 * x16;
			let fade = x128 * x16 * x4 * x2;
			let c = vec3<f32>(A.noise_clamp);
			let p0 = params[i * 4u];
			params[i * 4u] = vec4<f32>(p0.xyz + clamp(A.noise * fade * e, -c, c), p0.w);
		}
	} else if (A.noise > 0.0) {
		// cpu.mcmc_noise, from the parameters just updated
		let p0 = params[i * 4u];
		let p1 = params[i * 4u + 1u];
		let q = params[i * 4u + 2u] / length(params[i * 4u + 2u]);
		let x = q.x; let y = q.y; let z = q.z; let w = q.w;
		// rows as cpu.quat_mat; WGSL builds by columns
		let R = transpose(mat3x3<f32>(
			vec3<f32>(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)),
			vec3<f32>(2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)),
			vec3<f32>(2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)),
		));
		let sc = exp(p1.xyz);
		let M = mat3x3<f32>(R[0] * sc.x, R[1] * sc.y, R[2] * sc.z);
		let sigma = M * transpose(M);
		let u0 = uniform01(i, 0u);
		let u1 = uniform01(i, 1u);
		let u2 = uniform01(i, 2u);
		let u3 = uniform01(i, 3u);
		let r1 = sqrt(-2.0 * log(u0));
		let r2 = sqrt(-2.0 * log(u2));
		let TAU = 6.283185307179586;
		let e = vec3<f32>(r1 * cos(TAU * u1), r1 * sin(TAU * u1), r2 * cos(TAU * u3));
		let fade = sigmoid(-100.0 * (sigmoid(p0.w) - 0.005));
		params[i * 4u] = vec4<f32>(p0.xyz + A.noise * fade * (sigma * e), p0.w);
	}
	// 0057: finite gradient in, parameters not finite out (the update or the noise)
	var after: array<vec4<f32>, 4>;
	for (var k = 0u; k < 4u; k++) { after[k] = params[i * 4u + k]; }
	if (finite_splat(before) && !finite_splat(after)) {
		atomicAdd(&bad[7], 1u);
		if (atomicAdd(&bad[8], 1u) == 0u) {
			atomicStore(&bad[64], i);
			atomicStore(&bad[65], A.step);
			for (var k = 0u; k < 4u; k++) {
				put_vec(68u + 4u * k, before[k]);
				put_vec(84u + 4u * k, gsum[k]);
				put_vec(100u + 4u * k, after[k]);
			}
		}
	}
}
`

Loss_Params :: struct {
	w, h:     u32,
	inv_n:    f32,
	lambda:   f32,
	c1, c2:   f32,
	exp_slot: u32,
	n_slots:  u32,
	masked:   u32,
	open_most: f32,
	_pad:     [2]u32,
	bg, sky:  [4]f32,
}
#assert(size_of(Loss_Params) == 80)

Adam_Params :: struct {
	lr:           [4][4]f32,
	beta1, beta2: f32,
	eps:          f32,
	bc1, bc2:     f32,
	n:            u32,
	one_minus_beta1, one_minus_beta2: f32, // in f64, then rounded: 1 - f32(0.999) is 1.3e-5 off
	visible_only:  u32,
	opacity_reg:   f32,
	scale_reg:     f32,
	noise:         f32,
	step, seed:    u32,
	noise_kind:    u32,
	noise_clamp:   f32,
	brush_colour:  u32, // 0072
	free_colour:   u32,
	_pad:          [2]u32,
}
#assert(size_of(Adam_Params) == 144)

Fit_Pass :: enum {
	Loss,
	Adam,
}

Fit :: struct {
	w, h, n:      u32,
	adam_cfg:     cpu.Adam,
	mcmc:         cpu.Mcmc, // all zero: plain Adam
	live:         u32,      // the splats Adam updates: the first live (n unless refining)
	loss_params:  wgpu.Buffer,
	lp:           Loss_Params,
	exposure:     wgpu.Buffer, // per slot two vec4: gain (w: fitted), offset; slot 0 identity, the last the loss's
	exp_stats:    wgpu.Buffer, // 13 f32 sums
	slots:        int,
	target:       wgpu.Buffer, // w h vec4, the loss's target
	sums, ds:     wgpu.Buffer,
	loss_out:     wgpu.Buffer, // one f32: the loss
	adam_params:  wgpu.Buffer,
	m, v:         wgpu.Buffer, // n x 16 f32, Adam's moments
	frozen:       wgpu.Buffer, // a bit per splat: Adam skips it (all clear at init)
	bad:          wgpu.Buffer, // cpu.NONFINITE_BYTES: Adam's non-finite counts and first records (0057)
	loss_module:  wgpu.ShaderModule,
	loss_bgl:     wgpu.BindGroupLayout,
	loss_pl:      wgpu.PipelineLayout,
	loss_group:   wgpu.BindGroup,
	blur_h, ssim, dblur_h, grad, exp_stats_pipe, exp_solve: wgpu.ComputePipeline,
	adam_module:  wgpu.ShaderModule,
	adam_bgl:     wgpu.BindGroupLayout,
	adam_pl:      wgpu.PipelineLayout,
	adam_group:   wgpu.BindGroup,
	adam:         wgpu.ComputePipeline,
	queries:      wgpu.QuerySet, // a begin and end per Fit_Pass; nil without timestamps
	resolve:      wgpu.Buffer,
}

// The loss on the step's image and dL/dC, Adam on its parameters and
// gradients; the step's image size and splat count. exposure_slots: how many
// photos may have an exposure (slots 1 to that; slot 0 is none).
fit_init :: proc(g: ^gpu.Device, st: ^Step, adam: cpu.Adam, exposure_slots := 0) -> (f: Fit, ok: bool) {
	f = fit_loss_init(g, st.w, st.h, st.tb.image, st.tb.dl_dc, exposure_slots) or_return
	f.n = st.n
	f.live = st.n
	f.adam_cfg = adam
	nn := u64(f.n)
	f.adam_params = wgpu.DeviceCreateBuffer(g.device, &{label = "adam params", usage = {.Uniform, .CopyDst}, size = size_of(Adam_Params)})
	f.m = wgpu.DeviceCreateBuffer(g.device, &{label = "adam m", usage = {.Storage, .CopySrc, .CopyDst}, size = nn * 64})
	f.v = wgpu.DeviceCreateBuffer(g.device, &{label = "adam v", usage = {.Storage, .CopySrc, .CopyDst}, size = nn * 64})
	f.frozen = wgpu.DeviceCreateBuffer(g.device, &{label = "adam frozen", usage = {.Storage, .CopyDst}, size = frozen_bytes(f.n)})
	f.bad = wgpu.DeviceCreateBuffer(g.device, &{label = "adam nonfinite", usage = {.Storage, .CopySrc, .CopyDst}, size = cpu.NONFINITE_BYTES})
	{
		zero: [cpu.NONFINITE_BYTES / 4]u32
		wgpu.QueueWriteBuffer(g.queue, f.bad, 0, &zero, cpu.NONFINITE_BYTES)
	}
	f.adam_module = wgpu.DeviceCreateShaderModule(g.device, &{label = "train adam.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = ADAM_WGSL}})
	ae := [10]wgpu.BindGroupLayoutEntry{fit_buf(0, .Uniform), fit_buf(1, .Storage), fit_buf(2, .ReadOnlyStorage), fit_buf(3, .Storage), fit_buf(4, .Storage), fit_buf(5, .ReadOnlyStorage), fit_buf(6, .ReadOnlyStorage), fit_buf(7, .ReadOnlyStorage), fit_buf(8, .Storage), fit_buf(9, .ReadOnlyStorage)}
	f.adam_bgl = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "adam", entryCount = len(ae), entries = &ae[0]})
	f.adam_pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "adam", bindGroupLayoutCount = 1, bindGroupLayouts = &f.adam_bgl})
	f.adam = fit_compute(g, f.adam_pl, f.adam_module, "adam")
	ag := [10]wgpu.BindGroupEntry{
		{binding = 0, buffer = f.adam_params, size = size_of(Adam_Params)},
		{binding = 1, buffer = st.tp.params, size = nn * 64},
		{binding = 2, buffer = st.tp.grads, size = nn * 64},
		{binding = 3, buffer = f.m, size = nn * 64},
		{binding = 4, buffer = f.v, size = nn * 64},
		{binding = 5, buffer = f.frozen, size = frozen_bytes(f.n)},
		{binding = 6, buffer = st.tp.culls, size = nn * 4},
		{binding = 7, buffer = st.tp.blend_grads, size = nn * GRAD_FLOATS * 4},
		{binding = 8, buffer = f.bad, size = cpu.NONFINITE_BYTES},
		{binding = 9, buffer = st.tb.drawn, size = max(nn, 1) * 4},
	}
	f.adam_group = wgpu.DeviceCreateBindGroup(g.device, &{label = "adam", layout = f.adam_bgl, entryCount = len(ag), entries = &ag[0]})
	if f.adam == nil {
		fmt.eprintln("train fit: no pipeline (the error is printed above)")
		return f, false
	}
	if g.has_timestamps {
		f.queries = wgpu.DeviceCreateQuerySet(g.device, &{label = "fit pass times", type = .Timestamp, count = 2 * len(Fit_Pass)})
		f.resolve = wgpu.DeviceCreateBuffer(g.device, &{label = "fit timestamp resolve", usage = {.QueryResolve, .CopySrc}, size = 2 * len(Fit_Pass) * 8})
	}
	return f, true
}

@(private = "file")
fit_buf :: proc(binding: u32, kind: wgpu.BufferBindingType) -> wgpu.BindGroupLayoutEntry {
	return {binding = binding, visibility = {.Compute}, buffer = {type = kind}}
}

@(private = "file")
fit_compute :: proc(g: ^gpu.Device, pl: wgpu.PipelineLayout, module: wgpu.ShaderModule, entry: string) -> wgpu.ComputePipeline {
	return wgpu.DeviceCreateComputePipeline(g.device, &{label = entry, layout = pl, compute = {module = module, entryPoint = entry}})
}

// The loss alone, of a w x h image (vec4 a pixel) into dl_dc: what loss_encode
// needs. The triangles (train/tri.odin) have an Adam of their own.
fit_loss_init :: proc(g: ^gpu.Device, w, h: u32, image, dl_dc: wgpu.Buffer, exposure_slots := 0) -> (f: Fit, ok: bool) {
	f.w, f.h = w, h
	px := u64(f.w * f.h)
	f.loss_params = wgpu.DeviceCreateBuffer(g.device, &{label = "loss params", usage = {.Uniform, .CopyDst}, size = size_of(Loss_Params)})
	f.lp = Loss_Params{w = f.w, h = f.h, inv_n = f32(1 / f64(3 * px)), lambda = cpu.LOSS_LAMBDA, c1 = cpu.SSIM_C1, c2 = cpu.SSIM_C2}
	wgpu.QueueWriteBuffer(g.queue, f.loss_params, 0, &f.lp, size_of(f.lp))
	f.slots = exposure_slots + 1
	f.lp.n_slots = u32(f.slots)
	wgpu.QueueWriteBuffer(g.queue, f.loss_params, 0, &f.lp, size_of(f.lp))
	// the photos' slots, then the one the loss uses
	f.exposure = wgpu.DeviceCreateBuffer(g.device, &{label = "loss exposure", usage = {.Storage, .CopySrc, .CopyDst}, size = u64(f.slots + 1) * 32})
	{
		id := make([][2][4]f32, f.slots + 1)
		defer delete(id)
		for &e in id do e = {{1, 1, 1, 0}, {0, 0, 0, 0}}
		wgpu.QueueWriteBuffer(g.queue, f.exposure, 0, raw_data(id), uint((f.slots + 1) * 32))
	}
	f.exp_stats = wgpu.DeviceCreateBuffer(g.device, &{label = "loss exposure sums", usage = {.Storage, .CopyDst}, size = 64})
	f.target = wgpu.DeviceCreateBuffer(g.device, &{label = "loss target", usage = {.Storage, .CopyDst, .CopySrc}, size = px * 16})
	f.sums = wgpu.DeviceCreateBuffer(g.device, &{label = "loss sums", usage = {.Storage}, size = px * 15 * 4})
	f.ds = wgpu.DeviceCreateBuffer(g.device, &{label = "loss partials", usage = {.Storage}, size = px * 9 * 4})
	f.loss_out = wgpu.DeviceCreateBuffer(g.device, &{label = "loss", usage = {.Storage, .CopySrc, .CopyDst}, size = 16})
	// the window's weights, as the CPU's, into the shader's text
	gw := cpu.ssim_window()
	ws := make([dynamic]string, context.temp_allocator)
	for v in gw do append(&ws, fmt.tprintf("%.9e", v))
	code, _ := strings.replace_all(LOSS_WGSL, "WINDOW", strings.join(ws[:], ", ", context.temp_allocator), context.temp_allocator)
	code, _ = strings.replace_all(code, "RIDGE", fmt.tprintf("%.9e", cpu.EXPOSURE_RIDGE), context.temp_allocator)
	f.loss_module = wgpu.DeviceCreateShaderModule(g.device, &{label = "train loss.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = code}})
	le := [9]wgpu.BindGroupLayoutEntry{
		fit_buf(0, .Uniform), fit_buf(1, .ReadOnlyStorage), fit_buf(2, .ReadOnlyStorage), fit_buf(3, .Storage), fit_buf(4, .Storage), fit_buf(5, .Storage), fit_buf(6, .Storage),
		fit_buf(7, .Storage), fit_buf(8, .Storage),
	}
	f.loss_bgl = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "loss", entryCount = len(le), entries = &le[0]})
	f.loss_pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "loss", bindGroupLayoutCount = 1, bindGroupLayouts = &f.loss_bgl})
	f.blur_h = fit_compute(g, f.loss_pl, f.loss_module, "blur_h")
	f.ssim = fit_compute(g, f.loss_pl, f.loss_module, "ssim")
	f.dblur_h = fit_compute(g, f.loss_pl, f.loss_module, "dblur_h")
	f.grad = fit_compute(g, f.loss_pl, f.loss_module, "grad")
	f.exp_stats_pipe = fit_compute(g, f.loss_pl, f.loss_module, "exp_stats")
	f.exp_solve = fit_compute(g, f.loss_pl, f.loss_module, "exp_solve")
	lg := [9]wgpu.BindGroupEntry{
		{binding = 0, buffer = f.loss_params, size = size_of(Loss_Params)},
		{binding = 1, buffer = image, size = px * 16},
		{binding = 2, buffer = f.target, size = px * 16},
		{binding = 3, buffer = dl_dc, size = px * 16},
		{binding = 4, buffer = f.sums, size = px * 15 * 4},
		{binding = 5, buffer = f.ds, size = px * 9 * 4},
		{binding = 6, buffer = f.loss_out, size = 16},
		{binding = 7, buffer = f.exposure, size = u64(f.slots + 1) * 32},
		{binding = 8, buffer = f.exp_stats, size = 64},
	}
	f.loss_group = wgpu.DeviceCreateBindGroup(g.device, &{label = "loss", layout = f.loss_bgl, entryCount = len(lg), entries = &lg[0]})

	if f.blur_h == nil || f.ssim == nil || f.dblur_h == nil || f.grad == nil || f.exp_stats_pipe == nil || f.exp_solve == nil {
		fmt.eprintln("train loss: no pipeline (the error is printed above)")
		return f, false
	}
	return f, true
}

// Which photo's exposure the next steps fit and use: 1 to exposure_slots, or
// 0 for none. Written before the submit that runs that step.
fit_set_exposure :: proc(g: ^gpu.Device, f: ^Fit, slot: int) {
	assert(slot >= 0 && slot < f.slots)
	f.lp.exp_slot = u32(slot)
	wgpu.QueueWriteBuffer(g.queue, f.loss_params, 0, &f.lp, size_of(f.lp))
}

// Whether the target's w says what is sky, the background the blend has now
// (blend_set's, with the same sky) and the colour behind the sky. Written
// before the submit that runs that step.
fit_set_sky :: proc(g: ^gpu.Device, f: ^Fit, on: bool, bg, sky: [3]f32) {
	f.lp.masked = u32(on)
	f.lp.bg = {bg.r, bg.g, bg.b, 0}
	f.lp.sky = {sky.r, sky.g, sky.b, 0}
	wgpu.QueueWriteBuffer(g.queue, f.loss_params, 0, &f.lp, size_of(f.lp))
}

// The exposure from the pixels alone where at most `most` of the background shows
// (0: from all, as for splats). Behind triangles it is any colour, another every
// step, & they start with much of it showing: fitted to that, a photo's gain was
// noise & the mesh was lost (synthetic scene: 9 dB for 16).
fit_set_open_most :: proc(g: ^gpu.Device, f: ^Fit, most: f32) {
	f.lp.open_most = most
	wgpu.QueueWriteBuffer(g.queue, f.loss_params, 0, &f.lp, size_of(f.lp))
}

// Adam's moments to zero: a new fit
fit_reset :: proc(enc: wgpu.CommandEncoder, f: ^Fit) {
	wgpu.CommandEncoderClearBuffer(enc, f.m, 0, u64(f.n) * 64)
	wgpu.CommandEncoderClearBuffer(enc, f.v, 0, u64(f.n) * 64)
}

@(private = "file")
frozen_bytes :: proc(n: u32) -> u64 {
	return max(16, (u64(n) + 31) / 32 * 4)
}

// Which splats Adam leaves alone (nil: none). Takes effect from the next
// submit.
fit_freeze :: proc(g: ^gpu.Device, f: ^Fit, frozen: []bool) {
	bits := make([]u32, frozen_bytes(f.n) / 4)
	defer delete(bits)
	for fz, i in frozen do if fz && u32(i) < f.n do bits[i >> 5] |= 1 << u32(i & 31)
	wgpu.QueueWriteBuffer(g.queue, f.frozen, 0, raw_data(bits), uint(len(bits) * 4))
}

// Adam's step t (from 1): the bias corrections, the live count and the MCMC
// terms (f.mcmc). Written before the submit that runs that step.
fit_set_step :: proc(g: ^gpu.Device, f: ^Fit, t: int) {
	lr := cpu.adam_rates(f.adam_cfg)
	a := Adam_Params{
		lr = {
			{f32(lr[0]), f32(lr[1]), f32(lr[2]), f32(lr[10])}, // pos, opacity
			{f32(lr[3]), f32(lr[4]), f32(lr[5]), 0}, // log scale, pad
			{f32(lr[6]), f32(lr[7]), f32(lr[8]), f32(lr[9])}, // rotation
			{f32(lr[11]), f32(lr[12]), f32(lr[13]), 0}, // colour, pad
		},
		beta1 = f32(f.adam_cfg.beta1), beta2 = f32(f.adam_cfg.beta2), eps = f32(f.adam_cfg.eps),
		bc1 = f32(1 - math.pow(f.adam_cfg.beta1, f64(t))), bc2 = f32(1 - math.pow(f.adam_cfg.beta2, f64(t))),
		n = f.live,
		one_minus_beta1 = f32(1 - f.adam_cfg.beta1), one_minus_beta2 = f32(1 - f.adam_cfg.beta2),
		visible_only = u32(f.mcmc.visible_only),
		opacity_reg = f32(f.mcmc.opacity_reg / f64(max(f.live, 1))),
		scale_reg = f32(cpu.mcmc_scale_reg(f.mcmc, int(f.live))),
		noise = f32(cpu.mcmc_noise_factor(f.mcmc, f.adam_cfg.lr_position)),
		step = u32(t), seed = f.mcmc.seed,
		noise_kind = 1 if f.mcmc.brush_noise else 0, noise_clamp = f32(f.mcmc.noise_clamp),
		brush_colour = u32(f.adam_cfg.brush_colour), free_colour = u32(f.adam_cfg.free_colour),
	}
	wgpu.QueueWriteBuffer(g.queue, f.adam_params, 0, &a, size_of(a))
}

@(private = "file")
fit_pass :: proc(f: ^Fit, enc: wgpu.CommandEncoder, which: Fit_Pass, writes: ^wgpu.PassTimestampWrites) -> wgpu.ComputePassEncoder {
	desc := wgpu.ComputePassDescriptor{label = "train fit"}
	if f.queries != nil {
		writes^ = {querySet = f.queries, beginningOfPassWriteIndex = u32(2 * int(which)), endOfPassWriteIndex = u32(2 * int(which) + 1)}
		desc.timestampWrites = writes
	}
	return wgpu.CommandEncoderBeginComputePass(enc, &desc)
}

// the loss of the step's image against f.target, into f.loss_out (cleared
// here) and the blend's dL/dC; with an exposure slot, fitted first
loss_encode :: proc(f: ^Fit, enc: wgpu.CommandEncoder) {
	wgpu.CommandEncoderClearBuffer(enc, f.loss_out, 0, 16)
	if f.lp.exp_slot != 0 do wgpu.CommandEncoderClearBuffer(enc, f.exp_stats, 0, 64)
	writes: wgpu.PassTimestampWrites
	pass := fit_pass(f, enc, .Loss, &writes)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, f.loss_group)
	gx, gy := (f.w + 15) / 16, (f.h + 15) / 16
	if f.lp.exp_slot != 0 {
		wgpu.ComputePassEncoderSetPipeline(pass, f.exp_stats_pipe)
		wgpu.ComputePassEncoderDispatchWorkgroups(pass, gx, gy, 1)
		wgpu.ComputePassEncoderSetPipeline(pass, f.exp_solve)
		wgpu.ComputePassEncoderDispatchWorkgroups(pass, 1, 1, 1)
	}
	for p in ([]wgpu.ComputePipeline{f.blur_h, f.ssim, f.dblur_h, f.grad}) {
		wgpu.ComputePassEncoderSetPipeline(pass, p)
		wgpu.ComputePassEncoderDispatchWorkgroups(pass, gx, gy, 1)
	}
	wgpu.ComputePassEncoderEnd(pass)
	wgpu.ComputePassEncoderRelease(pass)
}

adam_encode :: proc(f: ^Fit, enc: wgpu.CommandEncoder) {
	writes: wgpu.PassTimestampWrites
	pass := fit_pass(f, enc, .Adam, &writes)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, f.adam_group)
	wgpu.ComputePassEncoderSetPipeline(pass, f.adam)
	nx, ny := gpu.dispatch_2d(max(f.live, 1), 256)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
	wgpu.ComputePassEncoderEnd(pass)
	wgpu.ComputePassEncoderRelease(pass)
	if f.queries != nil do wgpu.CommandEncoderResolveQuerySet(enc, f.queries, 0, 2 * len(Fit_Pass), f.resolve, 0)
}

fit_destroy :: proc(f: ^Fit) {
	for gr in ([]wgpu.BindGroup{f.loss_group, f.adam_group}) do if gr != nil do wgpu.BindGroupRelease(gr)
	for p in ([]wgpu.ComputePipeline{f.blur_h, f.ssim, f.dblur_h, f.grad, f.exp_stats_pipe, f.exp_solve, f.adam}) do if p != nil do wgpu.ComputePipelineRelease(p)
	for pl in ([]wgpu.PipelineLayout{f.loss_pl, f.adam_pl}) do if pl != nil do wgpu.PipelineLayoutRelease(pl)
	for l in ([]wgpu.BindGroupLayout{f.loss_bgl, f.adam_bgl}) do if l != nil do wgpu.BindGroupLayoutRelease(l)
	for m in ([]wgpu.ShaderModule{f.loss_module, f.adam_module}) do if m != nil do wgpu.ShaderModuleRelease(m)
	for b in ([]wgpu.Buffer{f.loss_params, f.exposure, f.exp_stats, f.target, f.sums, f.ds, f.loss_out, f.adam_params, f.m, f.v, f.frozen, f.bad, f.resolve}) do gpu.release_buffer(b)
	if f.queries != nil do wgpu.QuerySetRelease(f.queries)
	f^ = {}
}

// Adam's non-finite counts since the fit began, and the first records (0057)
fit_nonfinite :: proc(g: ^gpu.Device, f: ^Fit) -> (nf: cpu.Nonfinite, ok: bool) {
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "nonfinite readback", usage = {.MapRead, .CopyDst}, size = cpu.NONFINITE_BYTES})
	defer gpu.release_buffer(rb)
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, f.bad, 0, rb, 0, cpu.NONFINITE_BYTES)
	gpu.submit_wait(g, enc)
	if !gpu.map_wait(g, rb, cpu.NONFINITE_BYTES) do return nf, false
	w := wgpu.BufferGetConstMappedRangeSlice(rb, 0, cpu.NONFINITE_BYTES / 4, u32)
	nf = cpu.nonfinite_parse(w)
	wgpu.BufferUnmap(rb)
	return nf, true
}

// view k's target into the loss's
fit_target :: proc(enc: wgpu.CommandEncoder, targets: wgpu.Buffer, f: ^Fit, k: int) {
	px := u64(f.w * f.h)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, targets, u64(k) * px * 16, f.target, 0, px * 16)
}

FIT_ROUNDS :: 10 // over every view: 30 steps
FIT_ZERO :: 1e-5 // the loss of a view against its own target, at the splats that drew it
FIT_TIMED :: 10
FIT_LOSS_TOLERANCE :: 1e-4 // the loss, relative
FIT_GRAD_TOLERANCE :: 1e-3 // dL/dC, of the largest
FIT_ADAM_TOLERANCE :: 1e-3 // a parameter's change, relative; m and v 1e-5
FIT_NOISE_TOLERANCE :: 1e-3 // a position's MCMC noise, of its size
FIT_DETAILS :: 6 // of a failing comparison, lines printed
FIT_NOISE_SHARE :: 1e-3 // the check's MCMC noise, of training's
FIT_MV_TOLERANCE :: 1e-5 // m and v, relative to their terms

// Train_Splat's parameters by index (cpu.TRAIN_PARAMS), for the details
PARAM_NAMES := [cpu.TRAIN_PARAMS]string{"x", "y", "z", "log scale 0", "log scale 1", "log scale 2", "rot x", "rot y", "rot z", "rot w", "opacity", "red", "green", "blue"}
FIT_LIVE_TOLERANCE :: 1e-6 // the image with half the splats live, against the rest drawn invisible
FIT_FALL :: 0.8 // each view's last loss under this share of its first
FIT_EXPOSURE_TOLERANCE :: 1e-4 // a fitted gain or offset, against the CPU's
FIT_EXPOSURE_KINK :: 1e-5 // |exposed colour − target| under this: L1's sign is f32's rounding

// fit_check's state: the step and fit, the splats and their targets, and
// what one sub-check leaves the next or the summary.
@(private = "file")
Fit_Check :: struct {
	g:            ^gpu.Device,
	cloud:        []cpu.Packed_Splat,
	cams:         []cpu.Project_Camera,
	names:        []string,
	extent:       f32,
	every:        int,
	n:            int,
	w:            u32,
	h:            u32,
	px:           int,
	K:            int,
	st:           Step,
	f:            Fit,
	params:       []Splat_32,
	targets:      wgpu.Buffer,
	zero_worst:   f64,
	zero_ok:      bool,
	start:        []Splat_32,
	nn:           u64,
	steps:        int,
	rb:           wgpu.Buffer,
	brush_colour: bool,
	fit_s:        f64,
	g1:           []f32,
	g2:           []f32,
	gp:           []f32,
	gm:           []f32,
	gv:           []f32,
	gc:           [2][]u32,
	hist:         []f64,
	loss_err:     f64,
	dl_err:       f64,
	loss_ok:      bool,
	adam_worst:   f64,
	adam_ok:      bool,
	fall_ok:      bool,
	line:         string,
	frozen_bad:   int,
	freeze_ok:    bool,
	live_bad:     int,
	live_img:     f64,
	live_ok:      bool,
	nf_ok:        bool,
	exp_ok:       bool,
	exp_err:      f64,
	bn_ok:        bool,
	bn_seen:      f64,
}

@(private = "file")
fit_check_destroy :: proc(fc: ^Fit_Check) {
	delete(fc.hist)
	gpu.release_buffer(fc.rb)
	delete(fc.start)
	gpu.release_buffer(fc.targets)
	delete(fc.params)
	fit_destroy(&fc.f)
	step_destroy(&fc.st)
}

// --check fit: see the top of the file. cams are the views, all at one size.
fit_check :: proc(g: ^gpu.Device, cloud: []cpu.Packed_Splat, cams: []cpu.Project_Camera, names: []string, extent: f32) -> bool {
	fc_state := Fit_Check{g = g, cloud = cloud, cams = cams, names = names, extent = extent}
	fc := &fc_state
	defer fit_check_destroy(fc)
	if len(fc.cloud) == 0 do return true
	if !fc.g.has_float_atomics {
		check.headline("check fit      skipped: no f32 atomics on this adapter")
		return true
	}
	limit := int(fc.g.limits.maxStorageBufferBindingSize / 64)
	fc.every = max(1, (len(fc.cloud) + limit - 1) / limit)
	fc.n = (len(fc.cloud) + fc.every - 1) / fc.every
	fc.w, fc.h = u32(fc.cams[0].screen.x), u32(fc.cams[0].screen.y)
	fc.px = int(fc.w * fc.h)
	fc.K = len(fc.cams)

	ok: bool
	fc.st, ok = step_init(fc.g, u32(fc.n), fc.w, fc.h)
	if !ok do return false
	fc.f, ok = fit_init(fc.g, &fc.st, cpu.adam_default(f64(fc.extent)), 2)
	if !ok do return false
	// Adam as training from points runs it (cpu/mcmc.odin): only the splats a
	// view sees, the regularisers, the noise; the CPU's mcmc_adam_step judges it
	fc.f.mcmc = cpu.mcmc_default(f64(fc.extent), 5)
	// The noise at FIT_NOISE_SHARE of training's: the comparison is linear in
	// it, and at its full size it throws a capture's faint splats (Brush's
	// home cut: many at 1 to 5% opacity) metres in a step, so the loss rose
	// (orbit 9 times on the Mac); training from points starts every splat at
	// 0.5 and moves the dead every 100 steps
	fc.f.mcmc.noise_lr *= FIT_NOISE_SHARE
	bg8 := render.BACKGROUND
	bg := [3]f32{f32(bg8.r), f32(bg8.g), f32(bg8.b)} / 255
	blend_set(fc.g, &fc.st.tb, bg, cpu.ALPHA_MAX_TRAIN)

	fit_check_targets(fc) or_return
	// perturbed: the fit starts here
	rng := rand.create(7)
	context.random_generator = rand.default_random_generator(&rng)
	fit_check_steps(fc) or_return
	fit_check_adam(fc) or_return
	fit_check_fall(fc) or_return
	fit_check_freeze(fc) or_return
	fit_check_live(fc) or_return
	fit_check_nonfinite(fc) or_return
	fit_check_exposure(fc, false) or_return
	fit_check_exposure(fc, true) or_return
	fit_check_exposure(fc, true, 0.3) or_return
	fit_check_brush_noise(fc) or_return
	all_ok := fc.zero_ok && fc.loss_ok && fc.adam_ok && fc.fall_ok && fc.freeze_ok && fc.live_ok && fc.nf_ok && fc.exp_ok && fc.bn_ok
	if !all_ok do fc.line, _ = strings.replace(fc.line, "ok", "MISMATCH", 1, context.temp_allocator)
	check.headline("%s  |  at the targets' splats %.0e  |  step 1 vs CPU: loss %.1e, dL/dC %.1e, adam %.2f of allowed  |  frozen %d changed  |  past the live %d changed, image %.0e  |  exposure %.1e  |  brush noise %.2f of allowed", strings.trim_right(fc.line, ","), fc.zero_worst, fc.loss_err, fc.dl_err, fc.adam_worst, max(fc.frozen_bad, 0), fc.live_bad, fc.live_img, fc.exp_err, fc.bn_seen)
	for s in 0 ..< fc.steps do check.line("check fit      step %2d  %-8s loss %.5f", s + 1, fc.names[s % fc.K], fc.hist[s])

	fit_check_timing(fc) or_return
	return all_ok
}

// targets: the cloud's own splats from each view, and each view's loss
// against its own target at the splats that drew it: zero.
@(private = "file")
fit_check_targets :: proc(fc: ^Fit_Check) -> bool {
	fc.params = make([]Splat_32, fc.n)
	for i in 0 ..< fc.n do fc.params[i] = splat_32(cpu.train_splat_from_packed(fc.cloud[i * fc.every]))
	wgpu.QueueWriteBuffer(fc.g.queue, fc.st.tp.params, 0, raw_data(fc.params), uint(fc.n * 64))
	fc.targets = wgpu.DeviceCreateBuffer(fc.g.device, &{label = "fit targets", usage = {.Storage, .CopySrc, .CopyDst}, size = u64(fc.K * fc.px * 16)})
	for c, k in fc.cams {
		project_set_camera(fc.g, &fc.st.tp, c)
		enc := wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
		step_encode(&fc.st, enc)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tb.image, 0, fc.targets, u64(k * fc.px * 16), u64(fc.px * 16))
		fit_check_submit(fc.g, enc)
	}

	// Each view's loss against its own target at the splats that drew it: zero.
	// The target goes the fit's way (fit_target), so a target taken for the
	// wrong view, or from the wrong place, fails here; the fit itself would
	// still lower a loss against any image.
	zero := wgpu.DeviceCreateBuffer(fc.g.device, &{label = "fit zero losses", usage = {.CopyDst, .MapRead}, size = u64(max(fc.K, 4)) * 4})
	defer gpu.release_buffer(zero)
	for c, k in fc.cams {
		project_set_camera(fc.g, &fc.st.tp, c)
		enc := wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
		fit_target(enc, fc.targets, &fc.f, k)
		step_encode(&fc.st, enc)
		loss_encode(&fc.f, enc)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.f.loss_out, 0, zero, u64(k) * 4, 4)
		fit_check_submit(fc.g, enc)
	}
	if !gpu.map_wait(fc.g, zero, u64(max(fc.K, 4)) * 4) do return false
	{
		zl := wgpu.BufferGetConstMappedRangeSlice(zero, 0, uint(fc.K), f32)
		for k in 0 ..< fc.K do fc.zero_worst = max(fc.zero_worst, abs(f64(zl[k])))
		wgpu.BufferUnmap(zero)
	}
	fc.zero_ok = fc.zero_worst <= FIT_ZERO
	check.line("check fit      targets  each view's loss at the splats that drew it: at most %.1e (limit %.0e)  |  %s", fc.zero_worst, FIT_ZERO, "ok" if fc.zero_ok else "MISMATCH")
	return true
}

// The splats perturbed, then FIT_ROUNDS rounds of steps over the views;
// step 1's loss and dL/dC against the CPU's.
@(private = "file")
fit_check_steps :: proc(fc: ^Fit_Check) -> bool {

	u :: proc(a: f32) -> f32 {return a * f32(rand.float64_range(-1, 1))}
	for &p in fc.params {
		for j in 0 ..< 3 do p.pos[j] += u(0.002 * fc.extent)
		for j in 0 ..< 3 do p.log_scale[j] += u(0.2)
		for j in 0 ..< 4 do p.rot[j] += u(0.05)
		p.opacity_logit += u(0.5)
		for j in 0 ..< 3 do p.colour[j] = clamp(p.colour[j] + u(0.1), 0, 1)
	}
	// every 4th nearly transparent: the noise moves those (opacity 0.0025)
	for &p, i in fc.params do if i % 4 == 3 do p.opacity_logit = -6
	fc.start = make([]Splat_32, fc.n)
	copy(fc.start, fc.params)
	wgpu.QueueWriteBuffer(fc.g.queue, fc.st.tp.params, 0, raw_data(fc.params), uint(fc.n * 64))

	// readbacks of the first two steps
	fc.nn = u64(fc.n)
	fc.steps = fc.K * FIT_ROUNDS
	history := wgpu.DeviceCreateBuffer(fc.g.device, &{label = "fit loss history", usage = {.CopyDst, .CopySrc}, size = u64(fc.steps) * 4})
	defer gpu.release_buffer(history)
	r_img := u64(0)
	r_tgt := r_img + u64(fc.px) * 16
	r_dl := r_tgt + u64(fc.px) * 16
	r_loss := r_dl + u64(fc.px) * 16
	r_g1 := r_loss + 16
	r_g2 := r_g1 + fc.nn * 64
	r_p := r_g2 + fc.nn * 64
	r_m := r_p + fc.nn * 64
	r_v := r_m + fc.nn * 64
	r_c1 := r_v + fc.nn * 64
	r_c2 := r_c1 + fc.nn * 4
	r_hist := r_c2 + fc.nn * 4
	r_size := r_hist + u64(fc.steps) * 4
	fc.rb = wgpu.DeviceCreateBuffer(fc.g.device, &{label = "fit readback", usage = {.MapRead, .CopyDst}, size = r_size})

	t0 := time.tick_now()
	{
		enc := wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
		fit_reset(enc, &fc.f)
		fit_check_submit(fc.g, enc)
	}
	fc.brush_colour = fc.f.adam_cfg.brush_colour
	for s in 0 ..< fc.steps {
		k := s % fc.K
		project_set_camera(fc.g, &fc.st.tp, fc.cams[k])
		// 0072: step 2 takes Brush's colour (Adam-mini, unclamped), step 1
		// the clamped per-channel colour: the replay below checks both
		fc.f.adam_cfg.brush_colour = s == 1 || fc.brush_colour
		fit_set_step(fc.g, &fc.f, s + 1)
		fc.f.adam_cfg.brush_colour = fc.brush_colour
		enc := wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
		fit_target(enc, fc.targets, &fc.f, k)
		step_encode(&fc.st, enc, &fc.f)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.f.loss_out, 0, history, u64(s) * 4, 4)
		switch s {
		case 0:
			wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tb.image, 0, fc.rb, r_img, u64(fc.px) * 16)
			wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.f.target, 0, fc.rb, r_tgt, u64(fc.px) * 16)
			wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tb.dl_dc, 0, fc.rb, r_dl, u64(fc.px) * 16)
			wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.f.loss_out, 0, fc.rb, r_loss, 16)
			wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tp.grads, 0, fc.rb, r_g1, fc.nn * 64)
			wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tp.culls, 0, fc.rb, r_c1, fc.nn * 4)
		case 1:
			wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tp.culls, 0, fc.rb, r_c2, fc.nn * 4)
			wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tp.grads, 0, fc.rb, r_g2, fc.nn * 64)
			wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tp.params, 0, fc.rb, r_p, fc.nn * 64)
			wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.f.m, 0, fc.rb, r_m, fc.nn * 64)
			wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.f.v, 0, fc.rb, r_v, fc.nn * 64)
		}
		if s == fc.steps - 1 do wgpu.CommandEncoderCopyBufferToBuffer(enc, history, 0, fc.rb, r_hist, u64(fc.steps) * 4)
		fit_check_submit(fc.g, enc)
	}
	if !gpu.map_wait(fc.g, fc.rb, r_size) {
		fmt.eprintln("fit check: readback failed")
		return false
	}
	fc.fit_s = time.duration_seconds(time.tick_since(t0))
	bytes := wgpu.BufferGetConstMappedRange(fc.rb, 0, uint(r_size))
	img := ([^][4]f32)(&bytes[r_img])[:fc.px]
	tgt := ([^][4]f32)(&bytes[r_tgt])[:fc.px]
	gdl := ([^][4]f32)(&bytes[r_dl])[:fc.px]
	gloss := f64(([^]f32)(&bytes[r_loss])[0])
	fc.g1 = ([^]f32)(&bytes[r_g1])[:fc.n * 16]
	fc.g2 = ([^]f32)(&bytes[r_g2])[:fc.n * 16]
	fc.gp = ([^]f32)(&bytes[r_p])[:fc.n * 16]
	fc.gm = ([^]f32)(&bytes[r_m])[:fc.n * 16]
	fc.gv = ([^]f32)(&bytes[r_v])[:fc.n * 16]
	fc.gc = [2][]u32{([^]u32)(&bytes[r_c1])[:fc.n], ([^]u32)(&bytes[r_c2])[:fc.n]}
	fc.hist = make([]f64, fc.steps)
	for s in 0 ..< fc.steps do fc.hist[s] = f64(([^]f32)(&bytes[r_hist])[s])

	// the loss of step 1 against the CPU's on the same image and target
	image64 := make([][3]f64, fc.px)
	target64 := make([][3]f64, fc.px)
	dl64 := make([][3]f64, fc.px)
	defer delete(image64)
	defer delete(target64)
	defer delete(dl64)
	for i in 0 ..< fc.px {
		image64[i] = {f64(img[i].r), f64(img[i].g), f64(img[i].b)}
		target64[i] = {f64(tgt[i].r), f64(tgt[i].g), f64(tgt[i].b)}
	}
	cl := cpu.loss_l1_ssim(image64, target64, int(fc.w), int(fc.h), dl64)
	fc.loss_err = abs(gloss - cl.loss) / max(cl.loss, 1e-12)
	dl_big: f64
	for i in 0 ..< fc.px do for c in 0 ..< 3 do dl_big = max(dl_big, abs(dl64[i][c]))
	for i in 0 ..< fc.px do for c in 0 ..< 3 do fc.dl_err = max(fc.dl_err, abs(f64(gdl[i][c]) - dl64[i][c]))
	fc.dl_err /= max(dl_big, 1e-300)
	fc.loss_ok = fc.loss_err <= FIT_LOSS_TOLERANCE && fc.dl_err <= FIT_GRAD_TOLERANCE
	check.line(
		"check fit      %-8s step 1: loss gpu %.6f cpu %.6f (L1 %.4f, SSIM %.4f), %.1e relative  |  dL/dC: worst %.1e of the largest  |  %s",
		fc.names[0], gloss, cl.loss, cl.l1, cl.ssim, fc.loss_err, fc.dl_err, "ok" if fc.loss_ok else "MISMATCH",
	)
	return true
}

// Adam's first two steps against the CPU's.
@(private = "file")
fit_check_adam :: proc(fc: ^Fit_Check) -> bool {
	// Adam's first two steps against the CPU's, on the GPU's gradients (the
	// 14 parameters of each splat; the pads are not trained)
	SLOT := [cpu.TRAIN_PARAMS]int{0, 1, 2, 4, 5, 6, 8, 9, 10, 11, 3, 12, 13, 14} // Train_Splat order to the 16 floats
	cp := make([]f64, fc.n * cpu.TRAIN_PARAMS)
	cp_at := [2][]f64{make([]f64, fc.n * cpu.TRAIN_PARAMS), make([]f64, fc.n * cpu.TRAIN_PARAMS)}
	defer delete(cp_at[0])
	defer delete(cp_at[1])
	cg := make([]f64, fc.n * cpu.TRAIN_PARAMS)
	cm := make([]f64, fc.n * cpu.TRAIN_PARAMS)
	cv := make([]f64, fc.n * cpu.TRAIN_PARAMS)
	defer delete(cp)
	defer delete(cg)
	defer delete(cm)
	defer delete(cv)
	for i in 0 ..< fc.n do for j in 0 ..< cpu.TRAIN_PARAMS {
		s := fc.start[i]
		cp[i * cpu.TRAIN_PARAMS + j] = f64(([^]f32)(&s)[SLOT[j]])
	}
	visible := make([]bool, fc.n)
	defer delete(visible)
	culled := 0
	for gs, t in ([][]f32{fc.g1, fc.g2}) {
		for i in 0 ..< fc.n do for j in 0 ..< cpu.TRAIN_PARAMS do cg[i * cpu.TRAIN_PARAMS + j] = f64(gs[i * 16 + SLOT[j]])
		for i in 0 ..< fc.n {
			visible[i] = fc.gc[t][i] == 0
			if !visible[i] do culled += 1
		}
		// the parameters each step's Adam starts from: the regulariser's
		// gradient comes from them
		copy(cp_at[t], cp)
		cfg := fc.f.adam_cfg
		cfg.brush_colour = t == 1 || fc.brush_colour // 0072: as the GPU's steps above
		cpu.mcmc_adam_step(cfg, fc.f.mcmc, t + 1, fc.n, cp, cg, cm, cv, visible, nil)
	}
	lr := cpu.adam_rates(fc.f.adam_cfg)
	adam_bad, mv_bad := 0, 0
	mv_worst: f64
	for i in 0 ..< fc.n do for j in 0 ..< cpu.TRAIN_PARAMS {
		k := i * cpu.TRAIN_PARAMS + j
		s := fc.start[i]
		before := f64(([^]f32)(&s)[SLOT[j]])
		got := f64(fc.gp[i * 16 + SLOT[j]])
		// allowed: FIT_ADAM_TOLERANCE of the CPU's change, and the f32
		// rounding of the parameter (two of its ulps); e is the error over that
		allowed := FIT_ADAM_TOLERANCE * abs(cp[k] - before) + 2.4e-7 * max(abs(before), abs(cp[k])) + 1e-6 * lr[j]
		// the regulariser's gradient r at each step, from the parameters that
		// step started from (rs), and its size (r, the larger, for m and v)
		rs: [2]f64
		for t in 0 ..< 2 {
			q := cp_at[t][i * cpu.TRAIN_PARAMS:][:cpu.TRAIN_PARAMS]
			if j == 10 {
				o := 1 / (1 + math.exp(-q[10]))
				rs[t] = fc.f.mcmc.opacity_reg / f64(fc.n) * o * (1 - o)
			} else if j >= 3 && j < 6 {
				rs[t] = cpu.mcmc_scale_reg(fc.f.mcmc, fc.n) * math.exp(q[j])
			}
		}
		r := max(rs[0], rs[1])
		for gs, t in ([][]f32{fc.g1, fc.g2}) do if !fc.f.mcmc.visible_only || fc.gc[t][i] == 0 {
			x := abs(f64(gs[i * 16 + SLOT[j]]) + rs[t])
			e2 := (x + fc.f.adam_cfg.eps) * (x + fc.f.adam_cfg.eps)
			// Where the image's gradient cancels r to near eps (1e-15), Adam's
			// step lr x / (|x| + eps) turns on x's last bits, and the GPU's r is
			// f32 (the Mac: opacity 0.10, x about 3e-16, a step of 0.2 of its
			// rate): lr eps δx / (|x| + eps)², δx f32's error in r. (r must be
			// this step's: it cancels to 1e-6, and a step moves it 1%.)
			allowed += lr[j] * fc.f.adam_cfg.eps * 4.8e-7 * rs[t] / e2
			// v under f32's smallest normal, which Metal flushes to 0
			// (the Mac: rotation, g 3e-18, v 7e-39): √v̂ off by up to
			// √(FLT_MIN / bc2), the step by lr |x| that / (|x| + eps)²
			bc2 := 1 - math.pow(fc.f.adam_cfg.beta2, f64(t + 1))
			allowed += lr[j] * x * math.sqrt(1.1754944e-38 / bc2) / e2
		}
		e := abs(got - cp[k]) / allowed
		fc.adam_worst = max(fc.adam_worst, e)
		if e > 1 {
			// a failing check prints its details: the first few off
			if adam_bad < FIT_DETAILS {
				q := cp[i * cpu.TRAIN_PARAMS:][:cpu.TRAIN_PARAMS]
				fmt.printfln(
					"check fit      adam     off: splat %d %s, culled %d %d, opacity %.5f, scales %.2e %.2e %.2e  |  before %.9g gpu %.9g cpu %.9g  |  %.1f of allowed %.2e",
					i, PARAM_NAMES[j], fc.gc[0][i], fc.gc[1][i], 1 / (1 + math.exp(-q[10])), math.exp(q[3]), math.exp(q[4]), math.exp(q[5]), before, got, cp[k], e, allowed,
				)
			}
			adam_bad += 1
		}
		// m against the size of its terms: after two steps it is
		// b1 (1 - b1) g1 + (1 - b1) g2, which cancels where g2 turns against
		// g1; v is a sum of positive terms, judged against them too.
		// The regularisers' gradient r is added to the image's; where the two
		// nearly cancel, the f32 sum keeps few bits, so the terms are |g| + |r|
		// (r from the parameters after the steps: its size is what counts)
		b1 := fc.f.adam_cfg.beta1
		b2 := fc.f.adam_cfg.beta2
		t1 := abs(f64(fc.g1[i * 16 + SLOT[j]])) + r
		t2 := abs(f64(fc.g2[i * 16 + SLOT[j]])) + r
		m_scale := b1 * (1 - b1) * t1 + (1 - b1) * t2
		v_scale := b2 * (1 - b2) * t1 * t1 + (1 - b2) * t2 * t2
		// (values under 1e-30 judged against 1e-30: near f32's smallest
		// normal a value keeps few bits, and eps (1e-15) outweighs its root)
		// (and against m itself: with no gradient from the image, m is the
		// regularisers' alone, all of one sign)
		// Step 2's regulariser comes from step 1's parameter, which may be
		// FIT_ADAM_TOLERANCE of its change (at most its rate) off the CPU's:
		// r inherits that, relatively (opacity's: (1 - 2o) dlogit; scale's:
		// dlog), so its share of the terms widens the limit (v twice: g²).
		// Seen on the lizard: m from the regulariser alone 6e-6 to 9e-6 off.
		share := r / max(t1, t2, 1e-300)
		r_tol := share * FIT_ADAM_TOLERANCE * lr[j]
		em := abs(f64(fc.gm[i * 16 + SLOT[j]]) - cm[k]) / max(m_scale, abs(cm[k]), 1e-30) / (FIT_MV_TOLERANCE + r_tol)
		ev := abs(f64(fc.gv[i * 16 + SLOT[j]]) - cv[k]) / max(abs(cv[k]), v_scale, 1e-30) / (FIT_MV_TOLERANCE + 2 * r_tol)
		mv_worst = max(mv_worst, em, ev)
		if em > 1 || ev > 1 {
			if mv_bad < FIT_DETAILS do fmt.printfln(
				"check fit      adam     m or v off: splat %d %s, culled %d %d  |  g %.3e %.3e r %.3e  |  m gpu %.6e cpu %.6e (%.1e)  v gpu %.6e cpu %.6e (%.1e)",
				i, PARAM_NAMES[j], fc.gc[0][i], fc.gc[1][i], fc.g1[i * 16 + SLOT[j]], fc.g2[i * 16 + SLOT[j]], r, fc.gm[i * 16 + SLOT[j]], cm[k], em, fc.gv[i * 16 + SLOT[j]], cv[k], ev,
			)
			mv_bad += 1
		}
	}
	wgpu.BufferUnmap(fc.rb)
	fc.adam_ok = adam_bad == 0 && mv_bad == 0
	check.line(
		"check fit      adam     2 steps on the GPU's gradients, %d parameters, %d splat-steps culled (left alone), MCMC's regularisers and noise: worst error %.2f of allowed (%.0e of the change and two f32 ulps), m and v %.2f of allowed (%.0e of their terms, more where the regulariser leads)  |  %d off, m or v %d off  |  %s",
		fc.n * cpu.TRAIN_PARAMS, culled, fc.adam_worst, FIT_ADAM_TOLERANCE, mv_worst, FIT_MV_TOLERANCE, adam_bad, mv_bad, "ok" if fc.adam_ok else "MISMATCH",
	)
	return true
}

// Each view's loss: lower in the last round than the first.
@(private = "file")
fit_check_fall :: proc(fc: ^Fit_Check) -> bool {
	// the fit: each view's loss in the first round and the last
	fc.fall_ok = true
	fc.line = fmt.tprintf("check fit      %s  |  %d splats, %d steps over %d views at %d x %d in %.1f s  |  loss first → last round:", "ok", fc.n, fc.steps, fc.K, fc.w, fc.h, fc.fit_s)
	for k in 0 ..< fc.K {
		first, last := fc.hist[k], fc.hist[(FIT_ROUNDS - 1) * fc.K + k]
		if !(last < FIT_FALL * first) do fc.fall_ok = false
		fc.line = fmt.tprintf("%s %s %.4f → %.4f (%.0f%%),", fc.line, fc.names[k], first, last, 100 * last / first)
	}
	return true
}

// The frozen keep their parameters, the others move.
@(private = "file")
fit_check_freeze :: proc(fc: ^Fit_Check) -> bool {
	// frozen: every other splat frozen (fit_freeze), a round of steps
	// more: those keep their parameters bit for bit, and the others move
	fc.frozen_bad = 0
	moved := 0
	free := 0
	{
		fz := make([]bool, fc.n)
		defer delete(fz)
		for i in 0 ..< fc.n do fz[i] = i % 2 == 1
		fit_freeze(fc.g, &fc.f, fz)
		frb := wgpu.DeviceCreateBuffer(fc.g.device, &{label = "fit frozen readback", usage = {.MapRead, .CopyDst}, size = 2 * fc.nn * 64})
		defer gpu.release_buffer(frb)
		enc := wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tp.params, 0, frb, 0, fc.nn * 64)
		fit_check_submit(fc.g, enc)
		for k in 0 ..< fc.K {
			project_set_camera(fc.g, &fc.st.tp, fc.cams[k])
			fit_set_step(fc.g, &fc.f, fc.steps + k + 1)
			enc = wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
			fit_target(enc, fc.targets, &fc.f, k)
			step_encode(&fc.st, enc, &fc.f)
			fit_check_submit(fc.g, enc)
		}
		enc = wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tp.params, 0, frb, fc.nn * 64, fc.nn * 64)
		fit_check_submit(fc.g, enc)
		if gpu.map_wait(fc.g, frb, 2 * fc.nn * 64) {
			before := wgpu.BufferGetConstMappedRangeSlice(frb, 0, uint(fc.n * 16), u32)
			after := wgpu.BufferGetConstMappedRangeSlice(frb, uint(fc.nn * 64), uint(fc.n * 16), u32)
			for i in 0 ..< fc.n {
				same := slice.equal(before[i * 16:][:16], after[i * 16:][:16])
				if fz[i] {
					if !same do fc.frozen_bad += 1
				} else {
					free += 1
					if !same do moved += 1
				}
			}
			wgpu.BufferUnmap(frb)
		} else {
			fc.frozen_bad = -1
		}
		fit_freeze(fc.g, &fc.f, nil)
	}
	fc.freeze_ok = fc.frozen_bad == 0 && moved > 0
	check.line(
		"check fit      frozen   every other splat frozen, %d steps: %d of %d frozen changed (must be 0), %d of %d free moved  |  %s",
		fc.K, max(fc.frozen_bad, 0), fc.n - free, moved, free, "ok" if fc.freeze_ok else "MISMATCH",
	)
	return true
}

// Only the live splats draw and train.
@(private = "file")
fit_check_live :: proc(fc: ^Fit_Check) -> bool {
	// live: only the first half drawn and trained (a refine's cap,
	// cpu/mcmc.odin). The image must be the one where the second half is
	// invisible (opacity logit -30) and every splat live, and a round of
	// steps must leave the second half bit for bit. Run after full steps, so
	// the flags past the live ones are stale: the compaction must not read them.
	fc.live_bad = 0
	live_moved := 0
	fc.live_img = -1
	{
		half := u32(fc.n / 2)
		pb := fc.nn * 64
		lrb := wgpu.DeviceCreateBuffer(fc.g.device, &{label = "fit live readback", usage = {.MapRead, .CopyDst}, size = 2 * pb + 2 * u64(fc.px) * 16})
		defer gpu.release_buffer(lrb)
		enc := wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tp.params, 0, lrb, 0, pb)
		fit_check_submit(fc.g, enc)
		// the image at live = half
		fc.st.tp.live = half
		project_set_camera(fc.g, &fc.st.tp, fc.cams[0])
		enc = wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
		step_encode(&fc.st, enc)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tb.image, 0, lrb, 2 * pb, u64(fc.px) * 16)
		fit_check_submit(fc.g, enc)
		if !gpu.map_wait(fc.g, lrb, 2 * pb + 2 * u64(fc.px) * 16) do return false
		p0 := slice.clone(wgpu.BufferGetConstMappedRangeSlice(lrb, 0, uint(fc.n), Splat_32))
		defer delete(p0)
		wgpu.BufferUnmap(lrb)
		// every splat live, the second half invisible
		inv := slice.clone(p0)
		defer delete(inv)
		for k in int(half) ..< fc.n do inv[k].opacity_logit = -30
		wgpu.QueueWriteBuffer(fc.g.queue, fc.st.tp.params, 0, raw_data(inv), uint(pb))
		fc.st.tp.live = u32(fc.n)
		project_set_camera(fc.g, &fc.st.tp, fc.cams[0])
		enc = wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
		step_encode(&fc.st, enc)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tb.image, 0, lrb, 2 * pb + u64(fc.px) * 16, u64(fc.px) * 16)
		fit_check_submit(fc.g, enc)
		// a round of steps at live = half, from p0
		wgpu.QueueWriteBuffer(fc.g.queue, fc.st.tp.params, 0, raw_data(p0), uint(pb))
		fc.st.tp.live = half
		fc.f.live = half
		for k in 0 ..< fc.K {
			project_set_camera(fc.g, &fc.st.tp, fc.cams[k])
			fit_set_step(fc.g, &fc.f, fc.steps + fc.K + k + 1)
			enc = wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
			fit_target(enc, fc.targets, &fc.f, k)
			step_encode(&fc.st, enc, &fc.f)
			fit_check_submit(fc.g, enc)
		}
		fc.st.tp.live = u32(fc.n)
		fc.f.live = u32(fc.n)
		enc = wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tp.params, 0, lrb, pb, pb)
		fit_check_submit(fc.g, enc)
		if !gpu.map_wait(fc.g, lrb, 2 * pb + 2 * u64(fc.px) * 16) do return false
		after := wgpu.BufferGetConstMappedRangeSlice(lrb, uint(pb), uint(fc.n), Splat_32)
		for k in 0 ..< fc.n {
			same := after[k] == p0[k]
			if k >= int(half) && !same do fc.live_bad += 1
			if k < int(half) && !same do live_moved += 1
		}
		ia := wgpu.BufferGetConstMappedRangeSlice(lrb, uint(2 * pb), uint(fc.px), [4]f32)
		ib := wgpu.BufferGetConstMappedRangeSlice(lrb, uint(2 * pb + u64(fc.px) * 16), uint(fc.px), [4]f32)
		fc.live_img = 0
		for k in 0 ..< fc.px do for c in 0 ..< 4 do fc.live_img = max(fc.live_img, abs(f64(ia[k][c]) - f64(ib[k][c])))
		wgpu.BufferUnmap(lrb)
		// back to where the exposure check expects to start
		wgpu.QueueWriteBuffer(fc.g.queue, fc.st.tp.params, 0, raw_data(p0), uint(pb))
	}
	fc.live_ok = fc.live_bad == 0 && live_moved > 0 && fc.live_img >= 0 && fc.live_img <= FIT_LIVE_TOLERANCE
	check.line(
		"check fit      live     the first %d of %d live: image against the rest invisible, max %.1e (limit %.0e); %d steps: %d of %d past the live changed (must be 0), %d of %d live moved  |  %s",
		fc.n / 2, fc.n, fc.live_img, FIT_LIVE_TOLERANCE, fc.K, fc.live_bad, fc.n - fc.n / 2, live_moved, fc.n / 2, "ok" if fc.live_ok else "MISMATCH",
	)
	return true
}

// Adam skips a non-finite update and records it.
@(private = "file")
fit_check_nonfinite :: proc(fc: ^Fit_Check) -> bool {
	// nonfinite (0057): the fit so far skipped nothing; then one Adam step
	// on view 0's gradients with splat J's rotation gradient NaN, and splat
	// B at log scale 100 (exp overflows f32: the regulariser's gradient and
	// the noise are infinite). J must keep its parameters, m and v bit for
	// bit and be claim A's record, with the parameters it had; B must be
	// claim B's; the other splats move.
	fc.nf_ok = false
	nf_fit_skips: u32
	nf_note: string
	{
		J, B := fc.n / 3, fc.n / 3 + 1
		pb := fc.nn * 64
		nf0, ok0 := fit_nonfinite(fc.g, &fc.f)
		if !ok0 do return false
		nf_fit_skips = nf0.skips + nf0.made
		p0 := make([]Splat_32, fc.n)
		defer delete(p0)
		prb := wgpu.DeviceCreateBuffer(fc.g.device, &{label = "fit nonfinite readback", usage = {.MapRead, .CopyDst}, size = 4 * pb})
		defer gpu.release_buffer(prb)
		enc := wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tp.params, 0, prb, 0, pb)
		fit_check_submit(fc.g, enc)
		if !gpu.map_wait(fc.g, prb, 4 * pb) do return false
		copy(p0, wgpu.BufferGetConstMappedRangeSlice(prb, 0, uint(fc.n), Splat_32))
		wgpu.BufferUnmap(prb)
		// view 0's gradients, without Adam
		project_set_camera(fc.g, &fc.st.tp, fc.cams[0])
		enc = wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
		fit_target(enc, fc.targets, &fc.f, 0)
		step_encode(&fc.st, enc)
		loss_encode(&fc.f, enc)
		fit_check_submit(fc.g, enc)
		// redo the backward with dL/dC from the loss, then poison J and zero B
		enc = wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
		step_encode(&fc.st, enc)
		fit_check_submit(fc.g, enc)
		nan := math.nan_f32()
		wgpu.QueueWriteBuffer(fc.g.queue, fc.st.tp.grads, u64(J) * 64 + 32, &nan, 4)
		blank: Splat_32
		wgpu.QueueWriteBuffer(fc.g.queue, fc.st.tp.grads, u64(B) * 64, &blank, 64)
		// B's scale only now: drawn at log scale 100 it would poison the image
		pB := p0[B]
		pB.log_scale = {100, 100, 100}
		wgpu.QueueWriteBuffer(fc.g.queue, fc.st.tp.params, u64(B) * 64, &pB, 64)
		vis := fc.f.mcmc.visible_only
		fc.f.mcmc.visible_only = false // every splat through Adam, culled or not
		fit_set_step(fc.g, &fc.f, fc.steps + 2 * fc.K + 1)
		enc = wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.f.m, 0, prb, pb, pb)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.f.v, 0, prb, 2 * pb, pb)
		adam_encode(&fc.f, enc)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tp.params, 0, prb, 3 * pb, pb)
		fit_check_submit(fc.g, enc)
		fc.f.mcmc.visible_only = vis
		mv0 := make([]u32, 2 * fc.n * 16)
		defer delete(mv0)
		if !gpu.map_wait(fc.g, prb, 4 * pb) do return false
		copy(mv0, wgpu.BufferGetConstMappedRangeSlice(prb, uint(pb), uint(2 * fc.n * 16), u32))
		after := slice.clone(wgpu.BufferGetConstMappedRangeSlice(prb, uint(3 * pb), uint(fc.n), Splat_32))
		defer delete(after)
		wgpu.BufferUnmap(prb)
		enc = wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.f.m, 0, prb, pb, pb)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.f.v, 0, prb, 2 * pb, pb)
		fit_check_submit(fc.g, enc)
		if !gpu.map_wait(fc.g, prb, 4 * pb) do return false
		mv1 := wgpu.BufferGetConstMappedRangeSlice(prb, uint(pb), uint(2 * fc.n * 16), u32)
		j_mv_same := slice.equal(mv0[J * 16:][:16], mv1[J * 16:][:16]) && slice.equal(mv0[(fc.n + J) * 16:][:16], mv1[(fc.n + J) * 16:][:16])
		wgpu.BufferUnmap(prb)
		nf1, ok1 := fit_nonfinite(fc.g, &fc.f)
		if !ok1 do return false
		pj := transmute(cpu.Record)p0[J]
		moved_n := 0
		for k in 0 ..< fc.n do if k != J && k != B && after[k] != p0[k] do moved_n += 1
		a, has_a := nf1.first.?
		bm, has_b := nf1.first_made.?
		j_same := after[J] == p0[J]
		rec_ok := has_a && int(a.index) == J && a.params == pj && math.is_nan(a.grads[cpu.R_ROT]) && nf1.by_part[3] == nf0.by_part[3] + 1
		made_ok := has_b && int(bm.index) == B && nf1.made > nf0.made
		fc.nf_ok = nf_fit_skips == 0 && j_same && j_mv_same && rec_ok && made_ok && moved_n > 0 && nf1.skips == nf0.skips + 1
		nf_note = fmt.tprintf(
			"the fit skipped %d (must be 0); NaN gradient: splat kept %v, m and v kept %v, recorded %v, skips +%d; overflow: recorded as made %v (splat %d); %d of %d others moved",
			nf_fit_skips, j_same, j_mv_same, rec_ok, nf1.skips - nf0.skips, made_ok, bm.index if has_b else 0, moved_n, fc.n - 2,
		)
		if !fc.nf_ok do fmt.println(cpu.nonfinite_report(nf1, fc.cams[0]))
		wgpu.QueueWriteBuffer(fc.g.queue, fc.st.tp.params, 0, raw_data(p0), uint(pb))
	}
	check.line("check fit      nonfinite  %s  |  %s", nf_note, "ok" if fc.nf_ok else "MISMATCH")
	return true
}

// The per-photo exposure against the CPU's.
@(private = "file")
fit_check_exposure :: proc(fc: ^Fit_Check, masked: bool, open_most: f32 = 0) -> bool {
	// exposure: view 0's target through a known gain and offset, the image as
	// the splats draw it now, exposure slot 1, with slot 2 already fitted to
	// SG, SO. The GPU's fitted gain and offset, and the exposure relative to
	// the two's mean, against cpu.exposure_fit and cpu.exposure_relative; its
	// loss and dL/dC against the CPU's loss on the image through the relative
	// exposure, and that loss's dL/dC times its gain. masked: once more with
	// a third of the target marked sky and a third its edge (fit_set_sky).
	// open_most: fitted where little of the background shows (fit_set_open_most).
	before := fc.exp_ok || !masked
	fc.exp_ok = false
	exp_err: f64
	exp_loss_err, exp_dl_err: f64
	exp_gain: [3]f64
	exp_kinks := 0
	{
		EG := [3]f32{0.8, 0.9, 1.1}
		EO := [3]f32{0.05, 0, -0.03}
		SG := [3]f64{1.2, 1.1, 0.9}
		SO := [3]f64{-0.02, 0.01, 0.03}
		seed := [2][4]f32{{f32(SG[0]), f32(SG[1]), f32(SG[2]), 1}, {f32(SO[0]), f32(SO[1]), f32(SO[2]), 0}}
		wgpu.QueueWriteBuffer(fc.g.queue, fc.f.exposure, 2 * 32, &seed, 32)
		tb := wgpu.DeviceCreateBuffer(fc.g.device, &{label = "fit exposure target", usage = {.MapRead, .CopyDst}, size = u64(fc.px) * 16})
		defer gpu.release_buffer(tb)
		enc := wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.targets, 0, tb, 0, u64(fc.px) * 16)
		fit_check_submit(fc.g, enc)
		if !gpu.map_wait(fc.g, tb, u64(fc.px) * 16) do return false
		et := slice.clone(wgpu.BufferGetConstMappedRangeSlice(tb, 0, uint(fc.px), [4]f32))
		defer delete(et)
		wgpu.BufferUnmap(tb)
		for &v in et do for c in 0 ..< 3 do v[c] = EG[c] * v[c] + EO[c]
		// diagonal bands, 24 px wide: the photo's, edge, sky
		bands := [3]f32{1, 0.5, 0}
		if masked do for &v, i in et do v.a = bands[(i % int(fc.w) + i / int(fc.w)) / 24 % 3]
		else do for &v in et do v.a = 1
		wgpu.QueueWriteBuffer(fc.g.queue, fc.f.target, 0, raw_data(et), uint(fc.px * 16))
		bg8 := render.BACKGROUND
		bg := [3]f32{f32(bg8.r), f32(bg8.g), f32(bg8.b)} / 255
		SKY := [3]f32{0.9, 0.2, 0.6}
		fit_set_sky(fc.g, &fc.f, masked, bg, SKY)
		defer fit_set_sky(fc.g, &fc.f, false, {}, {})
		fit_set_open_most(fc.g, &fc.f, open_most)
		defer fit_set_open_most(fc.g, &fc.f, 0)

		e_img := u64(0)
		e_tgt := e_img + u64(fc.px) * 16
		e_dl := e_tgt + u64(fc.px) * 16
		e_loss := e_dl + u64(fc.px) * 16
		e_exp := e_loss + 16
		e_size := e_exp + 64 // slot 1, then the loss's
		erb := wgpu.DeviceCreateBuffer(fc.g.device, &{label = "fit exposure readback", usage = {.MapRead, .CopyDst}, size = e_size})
		defer gpu.release_buffer(erb)
		fit_set_exposure(fc.g, &fc.f, 1)
		project_set_camera(fc.g, &fc.st.tp, fc.cams[0])
		enc = wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
		step_encode(&fc.st, enc)
		loss_encode(&fc.f, enc)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tb.image, 0, erb, e_img, u64(fc.px) * 16)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.f.target, 0, erb, e_tgt, u64(fc.px) * 16)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tb.dl_dc, 0, erb, e_dl, u64(fc.px) * 16)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.f.loss_out, 0, erb, e_loss, 16)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.f.exposure, 32, erb, e_exp, 32)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.f.exposure, u64(fc.f.slots) * 32, erb, e_exp + 32, 32)
		fit_check_submit(fc.g, enc)
		fit_set_exposure(fc.g, &fc.f, 0)
		if !gpu.map_wait(fc.g, erb, e_size) do return false
		eb := wgpu.BufferGetConstMappedRange(erb, 0, uint(e_size))
		ei := ([^][4]f32)(&eb[e_img])[:fc.px]
		ety := ([^][4]f32)(&eb[e_tgt])[:fc.px]
		edl := ([^][4]f32)(&eb[e_dl])[:fc.px]
		eloss := f64(([^]f32)(&eb[e_loss])[0])
		ee := ([^][4]f32)(&eb[e_exp])[:4]
		x64 := make([][3]f64, fc.px)
		y64 := make([][3]f64, fc.px)
		d64 := make([][3]f64, fc.px)
		defer delete(x64)
		defer delete(y64)
		defer delete(d64)
		for i in 0 ..< fc.px {
			x64[i] = {f64(ei[i].r), f64(ei[i].g), f64(ei[i].b)}
			y64[i] = {f64(ety[i].r), f64(ety[i].g), f64(ety[i].b)}
		}
		// the photo's own pixels alone fit the exposure
		own_x := make([dynamic][3]f64, 0, fc.px, context.temp_allocator)
		own_y := make([dynamic][3]f64, 0, fc.px, context.temp_allocator)
		for i in 0 ..< fc.px do if ety[i].a == 1 && (open_most == 0 || ei[i].a <= open_most) {
			append(&own_x, x64[i])
			append(&own_y, y64[i])
		}
		fg, fo := cpu.exposure_fit(own_x[:], own_y[:])
		rel_g, rel_o := cpu.exposure_relative(fg, fo, (fg + SG) / 2, (fo + SO) / 2)
		exp_gain = fg
		for c in 0 ..< 3 {
			exp_err = max(exp_err, abs(f64(ee[0][c]) - fg[c]), abs(f64(ee[1][c]) - fo[c]))
			exp_err = max(exp_err, abs(f64(ee[2][c]) - rel_g[c]), abs(f64(ee[3][c]) - rel_o[c]))
		}
		for i in 0 ..< fc.px do switch ety[i].a {
		case 1: x64[i] = rel_g * x64[i] + rel_o
		case 0:
			for c in 0 ..< 3 {
				x64[i][c] += f64(ei[i].a) * (f64(SKY[c]) - f64(bg[c]))
				y64[i][c] = f64(SKY[c])
			}
		case: x64[i], y64[i] = {}, {}
		}
		el := cpu.loss_l1_ssim(x64, y64, int(fc.w), int(fc.h), d64)
		exp_loss_err = abs(eloss - el.loss) / max(el.loss, 1e-12)
		big: f64
		for i in 0 ..< fc.px do for c in 0 ..< 3 {
			switch ety[i].a {
			case 1: d64[i][c] *= rel_g[c]
			case 0:
			case: d64[i][c] = 0
			}
			big = max(big, abs(d64[i][c]))
		}
		// where the exposed colour meets the target within f32's rounding, L1's
		// sign may differ between the GPU's f32 and the CPU's f64: left out
		flags := 0
		for i in 0 ..< fc.px do if edl[i].a != (1 if ety[i].a == 0 else -1 if ety[i].a == 0.5 else 0) do flags += 1
		for i in 0 ..< fc.px do for c in 0 ..< 3 {
			if ety[i].a != 0.5 && abs(x64[i][c] - y64[i][c]) < FIT_EXPOSURE_KINK {
				exp_kinks += 1
				continue
			}
			exp_dl_err = max(exp_dl_err, abs(f64(edl[i][c]) - d64[i][c]))
		}
		exp_dl_err /= max(big, 1e-300)
		wgpu.BufferUnmap(erb)
		fc.exp_err = max(fc.exp_err, exp_err)
		fc.exp_ok = before && flags == 0 && exp_err <= FIT_EXPOSURE_TOLERANCE && exp_loss_err <= FIT_LOSS_TOLERANCE && exp_dl_err <= FIT_GRAD_TOLERANCE
	}
	check.line(
		"check fit      %s target through gain 0.8 0.9 1.1, offset 0.05 0 -0.03: fitted gain %.3f %.3f %.3f, it and the relative %.1e off the CPU's  |  loss %.1e relative  |  dL/dC: worst %.1e of the largest (%d of %d channels at L1's kink left out)  |  %s",
		"exposure" if !masked else "sky, edge" if open_most == 0 else "covered",
		exp_gain[0], exp_gain[1], exp_gain[2], exp_err, exp_loss_err, exp_dl_err, exp_kinks, 3 * fc.px, "ok" if fc.exp_ok else "MISMATCH",
	)
	return true
}

// Brush's position noise against the CPU's.
@(private = "file")
fit_check_brush_noise :: proc(fc: ^Fit_Check) -> bool {
	// Brush's noise (0061): one step from view 0 with every rate 0, so only the
	// noise moves a position, against cpu.brush_noise on the splats the GPU's
	// forward drew (tb.drawn, read back; step_check checks it against
	// the CPU's): one not drawn must keep its position bit for bit, a bn_visible

	// one move by the CPU's noise (FIT_NOISE_TOLERANCE of its scale, the rate
	// times the fade, plus two f32 ulps: f32's log of u near 1 keeps few bits
	// in Box-Muller's radius, an error absolute in the normal, not relative to
	// the draw; lavapipe had 1.5% of a draw of 0.002 off). The rate puts the faint splats' noise at about a
	// hundredth of the extent and the clamp at a thirtieth of the rate's, so
	// many axes are bn_clamped: the splats faint enough for a third (opacity
	// under about 0.012) mostly reach 1/255 nowhere, are not drawn and get no
	// noise, as in Brush.
	BN_CLAMP :: 30

	fc.bn_ok = false
	bn_note: string
	{
		pb := fc.nn * 64
		prb := wgpu.DeviceCreateBuffer(fc.g.device, &{label = "fit brush noise readback", usage = {.MapRead, .CopyDst}, size = 2 * pb + fc.nn * 4})
		defer gpu.release_buffer(prb)
		enc := wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tp.params, 0, prb, 0, pb)
		fit_check_submit(fc.g, enc)
		if !gpu.map_wait(fc.g, prb, pb) do return false
		p0 := slice.clone(wgpu.BufferGetConstMappedRangeSlice(prb, 0, uint(fc.n), Splat_32))
		defer delete(p0)
		wgpu.BufferUnmap(prb)
		// 0067: every other splat under a 3D-filter floor of twice its smallest
		// axis: the fade must take the opacity the forward drew with
		pf := slice.clone(p0)
		defer delete(pf)
		for &p, i in pf do if i % 2 == 0 do p.floor = 2 * math.exp(min(p.log_scale.x, p.log_scale.y, p.log_scale.z))
		// every tenth splat faint (opacity 0.02, fade 0.05) but drawable, for
		// noise large enough to clamp: a fainter one would not be drawn
		for &p, i in pf do if i % 10 == 1 do p.opacity_logit = f32(math.ln(0.02 / 0.98))
		wgpu.QueueWriteBuffer(fc.g.queue, fc.st.tp.params, 0, raw_data(pf), uint(pb))
		saved_adam, saved_mcmc := fc.f.adam_cfg, fc.f.mcmc
		fc.f.adam_cfg.lr_position, fc.f.adam_cfg.lr_log_scale, fc.f.adam_cfg.lr_rotation, fc.f.adam_cfg.lr_opacity, fc.f.adam_cfg.lr_colour = 0, 0, 0, 0, 0
		rate := 3e-4 * f64(fc.extent)
		factor := rate * cpu.BRUSH_NOISE_WEIGHT
		fc.f.mcmc = {brush_noise = true, noise_lr = cpu.BRUSH_NOISE_WEIGHT, noise_rate = rate, noise_clamp = factor / BN_CLAMP, seed = 11, radius = 1}
		T := fc.steps + 2 * fc.K + 7
		project_set_camera(fc.g, &fc.st.tp, fc.cams[0])
		fit_set_step(fc.g, &fc.f, T)
		enc = wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
		fit_target(enc, fc.targets, &fc.f, 0)
		step_encode(&fc.st, enc, &fc.f)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tp.params, 0, prb, pb, pb)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.tb.drawn, 0, prb, 2 * pb, fc.nn * 4)
		fit_check_submit(fc.g, enc)
		fc.f.adam_cfg, fc.f.mcmc = saved_adam, saved_mcmc
		if !gpu.map_wait(fc.g, prb, 2 * pb + fc.nn * 4) do return false
		p1 := wgpu.BufferGetConstMappedRangeSlice(prb, uint(pb), uint(fc.n), Splat_32)
		bn_cl := wgpu.BufferGetConstMappedRangeSlice(prb, uint(2 * pb), uint(fc.n), u32)
		bn_culled_moved, bn_bad, bn_visible, bn_moved, bn_clamped := 0, 0, 0, 0, 0
		bn_worst, bn_fade_max: f64
		for i in 0 ..< fc.n {
			a, b := p0[i].pos, p1[i].pos
			if bn_cl[i] == 0 { 	// not drawn: Brush's noise leaves it
				if a != b do bn_culled_moved += 1
				continue
			}
			bn_visible += 1
			ls := pf[i].log_scale
			o, _ := cpu.brush_floored(f64(pf[i].opacity_logit), {f64(ls.x), f64(ls.y), f64(ls.z)}, f64(pf[i].floor))
			e := cpu.noise_normal3(u32(i), u32(T), 11)
			d := cpu.brush_noise(o, factor, factor / BN_CLAMP, u32(i), u32(T), 11)
			raw := factor * cpu.brush_fade(o)
			bn_fade_max = max(bn_fade_max, cpu.brush_fade(o))
			if a != b do bn_moved += 1
			for k in 0 ..< 3 {
				if abs(raw * e[k]) > factor / BN_CLAMP do bn_clamped += 1
				allowed := FIT_NOISE_TOLERANCE * raw + 2.4e-7 * max(abs(f64(a[k])), abs(f64(b[k]))) + 1e-30
				err := abs(f64(b[k]) - (f64(a[k]) + d[k])) / allowed
				bn_worst = max(bn_worst, err)
				if err > 1 {
					if bn_bad < FIT_DETAILS do fmt.printfln(
						"check fit      brush noise off: splat %d axis %d, opacity %.5f  |  before %.9g gpu %.9g cpu %.9g  |  %.1f of allowed",
						i, k, o, a[k], b[k], f64(a[k]) + d[k], err,
					)
					bn_bad += 1
				}
			}
		}
		wgpu.BufferUnmap(prb)
		wgpu.QueueWriteBuffer(fc.g.queue, fc.st.tp.params, 0, raw_data(p0), uint(pb))
		fc.bn_seen = bn_worst
		fc.bn_ok = bn_bad == 0 && bn_culled_moved == 0 && bn_moved > 0 && bn_clamped > 0
		bn_note = fmt.tprintf(
			"one step at rates 0: %d of %d drawn moved (the largest fade %.2e), %d axes clamped; worst %.2f of allowed, %d off; %d of %d not drawn moved (must be 0)",
			bn_moved, bn_visible, bn_fade_max, bn_clamped, bn_worst, bn_bad, bn_culled_moved, fc.n - bn_visible,
		)
	}
	check.line("check fit      brush noise  %s  |  %s", bn_note, "ok" if fc.bn_ok else "MISMATCH")
	return true
}

// --check's timing lines: each pass's GPU time over FIT_TIMED steps.
@(private = "file")
fit_check_timing :: proc(fc: ^Fit_Check) -> bool {
	// timing: FIT_TIMED more steps, each pass on the GPU
	sums: [Step_Pass]f64
	fsums: [Fit_Pass]f64
	timed := 0
	if fc.st.queries != nil && fc.f.queries != nil {
		trb := wgpu.DeviceCreateBuffer(fc.g.device, &{label = "fit timestamp readback", usage = {.MapRead, .CopyDst}, size = (2 * len(Step_Pass) + 2 * len(Fit_Pass)) * 8})
		defer gpu.release_buffer(trb)
		period := f64(wgpu.QueueGetTimestampPeriod(fc.g.queue))
		for r in 0 ..< FIT_TIMED {
			s := fc.steps + r
			project_set_camera(fc.g, &fc.st.tp, fc.cams[s % fc.K])
			fit_set_step(fc.g, &fc.f, s + 1)
			enc := wgpu.DeviceCreateCommandEncoder(fc.g.device, nil)
			fit_target(enc, fc.targets, &fc.f, s % fc.K)
			step_encode(&fc.st, enc, &fc.f)
			wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.st.resolve, 0, trb, 0, 2 * len(Step_Pass) * 8)
			wgpu.CommandEncoderCopyBufferToBuffer(enc, fc.f.resolve, 0, trb, 2 * len(Step_Pass) * 8, 2 * len(Fit_Pass) * 8)
			fit_check_submit(fc.g, enc)
			if !gpu.map_wait(fc.g, trb, (2 * len(Step_Pass) + 2 * len(Fit_Pass)) * 8) do continue
			ticks := wgpu.BufferGetConstMappedRangeSlice(trb, 0, 2 * len(Step_Pass) + 2 * len(Fit_Pass), u64)
			valid := true
			for i in 0 ..< len(ticks) / 2 do if ticks[2 * i + 1] <= ticks[2 * i] do valid = false
			if valid {
				for p in Step_Pass do sums[p] += f64(ticks[2 * int(p) + 1] - ticks[2 * int(p)]) * period / 1e6
				for p in Fit_Pass do fsums[p] += f64(ticks[2 * len(Step_Pass) + 2 * int(p) + 1] - ticks[2 * len(Step_Pass) + 2 * int(p)]) * period / 1e6
				timed += 1
			}
			wgpu.BufferUnmap(trb)
		}
	}
	if timed > 0 {
		total: f64
		tl := fmt.tprintf("check fit      gpu ms (mean of %d):", timed)
		for p in Step_Pass {
			total += sums[p] / f64(timed)
			tl = fmt.tprintf("%s %s %.2f,", tl, STEP_PASS_NAMES[p], sums[p] / f64(timed))
			if p == .Forward {
				total += fsums[.Loss] / f64(timed)
				tl = fmt.tprintf("%s loss %.2f,", tl, fsums[.Loss] / f64(timed))
			}
		}
		total += fsums[.Adam] / f64(timed)
		check.headline("%s adam %.2f, total %.2f", tl, fsums[.Adam] / f64(timed), total)
	}
	return true
}

@(private = "file")
fit_check_submit :: proc(g: ^gpu.Device, enc: wgpu.CommandEncoder) {
	c := wgpu.CommandEncoderFinish(enc, nil)
	wgpu.QueueSubmit(g.queue, {c})
	wgpu.CommandBufferRelease(c)
	wgpu.CommandEncoderRelease(enc)
}
