package train

// 0075: Brush's sensitivity score on the GPU (cpu/lod.odin has the
// definitions and the f64 reference). After each photo's forward, plain-L1
// loss, backward and projection back (step_encode with adam false),
// `accumulate` adds J Jᵀ into each live splat's packed H, J being the
// gradient of its position and log scale (Splat_32's first two vec4).
// After the last photo `log_det` writes log det H per splat by Brush's
// Cholesky, in f32 as Brush's, -inf where H is not positive definite.
//
// H takes 21 floats a splat, in two buffers of 3 vec4 (48 bytes) each, so a
// binding holds less than the parameters' 64 bytes a splat; the scores 4.

import "core:fmt"
import "core:math"

import "vendor:wgpu"

import "../cpu"
import "../check"
import "../../owgpu/gpu"

LOD_WGSL :: `
struct Lod_Params {
	n: u32,
	_a: u32,
	_b: u32,
	_c: u32,
}

@group(0) @binding(0) var<uniform> P: Lod_Params;
@group(0) @binding(1) var<storage, read> grads: array<vec4<f32>>;  // Train_Splat_32: 4 a splat
@group(0) @binding(2) var<storage, read_write> ha: array<vec4<f32>>; // H's packed 0 .. 11, 3 a splat
@group(0) @binding(3) var<storage, read_write> hb: array<vec4<f32>>; // 12 .. 20 and 3 unused, 3 a splat
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;

fn bad(x: f32) -> bool {
	// by the bits: Metal's fast maths may fold x != x
	return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u;
}

fn load(i: u32) -> array<f32, 24> {
	var h: array<f32, 24>;
	for (var k = 0u; k < 3u; k++) {
		let a = ha[3u * i + k];
		let b = hb[3u * i + k];
		h[4u * k] = a.x; h[4u * k + 1u] = a.y; h[4u * k + 2u] = a.z; h[4u * k + 3u] = a.w;
		h[12u + 4u * k] = b.x; h[13u + 4u * k] = b.y; h[14u + 4u * k] = b.z; h[15u + 4u * k] = b.w;
	}
	return h;
}

@compute @workgroup_size(256)
fn accumulate(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = gid.x + gid.y * nwg.x * 256u;
	if (i >= P.n) { return; }
	let gp = grads[4u * i].xyz;
	let gs = grads[4u * i + 1u].xyz;
	var j = array<f32, 6>(gp.x, gp.y, gp.z, gs.x, gs.y, gs.z);
	// a gradient not finite adds nothing (Brush's would make H NaN)
	for (var k = 0u; k < 6u; k++) { if (bad(j[k])) { return; } }
	var h = load(i);
	var k = 0u;
	for (var r = 0u; r < 6u; r++) {
		for (var c = r; c < 6u; c++) {
			h[k] += j[r] * j[c];
			k++;
		}
	}
	for (var q = 0u; q < 3u; q++) {
		ha[3u * i + q] = vec4<f32>(h[4u * q], h[4u * q + 1u], h[4u * q + 2u], h[4u * q + 3u]);
		hb[3u * i + q] = vec4<f32>(h[12u + 4u * q], h[13u + 4u * q], h[14u + 4u * q], h[15u + 4u * q]);
	}
}

// cpu.lod_log_det (Brush's log_det_6x6)
@compute @workgroup_size(256)
fn log_det(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = gid.x + gid.y * nwg.x * 256u;
	if (i >= P.n) { return; }
	let h = load(i);
	var m: array<f32, 36>;
	var k = 0u;
	for (var r = 0u; r < 6u; r++) {
		for (var c = r; c < 6u; c++) {
			m[r * 6u + c] = h[k];
			m[c * 6u + r] = h[k];
			k++;
		}
	}
	var l: array<f32, 36>;
	let ninf = bitcast<f32>(0xff800000u);
	for (var jj = 0u; jj < 6u; jj++) {
		var sum = 0.0;
		for (var q = 0u; q < jj; q++) { sum += l[jj * 6u + q] * l[jj * 6u + q]; }
		let diag = m[jj * 6u + jj] - sum;
		if (bad(diag) || diag <= 0.0) {
			scores[i] = ninf;
			return;
		}
		l[jj * 6u + jj] = sqrt(diag);
		for (var ii = jj + 1u; ii < 6u; ii++) {
			var s = 0.0;
			for (var q = 0u; q < jj; q++) { s += l[ii * 6u + q] * l[jj * 6u + q]; }
			l[ii * 6u + jj] = (m[ii * 6u + jj] - s) / l[jj * 6u + jj];
		}
	}
	var d = 0.0;
	for (var q = 0u; q < 6u; q++) { d += log(l[q * 6u + q]); }
	scores[i] = 2.0 * d;
}
`

Lod :: struct {
	n:              u32, // the live splats it scores
	uniform:        wgpu.Buffer,
	ha, hb, scores: wgpu.Buffer,
	module:         wgpu.ShaderModule,
	bgl:            wgpu.BindGroupLayout,
	pl:             wgpu.PipelineLayout,
	accumulate:     wgpu.ComputePipeline,
	log_det:        wgpu.ComputePipeline,
	group:          wgpu.BindGroup,
}

LOD_H_BYTES :: 48 // a splat, in each of ha and hb

// On the step's gradients, for its first `live` splats; H cleared.
lod_init :: proc(g: ^gpu.Device, st: ^Step, live: u32) -> (l: Lod, ok: bool) {
	l.n = live
	nn := u64(max(live, 1))
	if nn * LOD_H_BYTES > u64(g.limits.maxStorageBufferBindingSize) {
		fmt.eprintfln("lod: %d splats need %d MiB for H in one binding; the adapter binds %d MiB", live, nn * LOD_H_BYTES >> 20, g.limits.maxStorageBufferBindingSize >> 20)
		return l, false
	}
	l.uniform = wgpu.DeviceCreateBuffer(g.device, &{label = "lod params", usage = {.Uniform, .CopyDst}, size = 16})
	u := [4]u32{live, 0, 0, 0}
	wgpu.QueueWriteBuffer(g.queue, l.uniform, 0, &u, 16)
	l.ha = wgpu.DeviceCreateBuffer(g.device, &{label = "lod H a", usage = {.Storage, .CopyDst, .CopySrc}, size = nn * LOD_H_BYTES})
	l.hb = wgpu.DeviceCreateBuffer(g.device, &{label = "lod H b", usage = {.Storage, .CopyDst, .CopySrc}, size = nn * LOD_H_BYTES})
	l.scores = wgpu.DeviceCreateBuffer(g.device, &{label = "lod scores", usage = {.Storage, .CopySrc}, size = nn * 4})
	l.module = wgpu.DeviceCreateShaderModule(g.device, &{label = "train_lod.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = LOD_WGSL}})
	buf :: proc(binding: u32, kind: wgpu.BufferBindingType) -> wgpu.BindGroupLayoutEntry {
		return {binding = binding, visibility = {.Compute}, buffer = {type = kind}}
	}
	entries := [5]wgpu.BindGroupLayoutEntry{buf(0, .Uniform), buf(1, .ReadOnlyStorage), buf(2, .Storage), buf(3, .Storage), buf(4, .Storage)}
	l.bgl = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "lod", entryCount = len(entries), entries = &entries[0]})
	l.pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "lod", bindGroupLayoutCount = 1, bindGroupLayouts = &l.bgl})
	l.accumulate = wgpu.DeviceCreateComputePipeline(g.device, &{label = "lod accumulate", layout = l.pl, compute = {module = l.module, entryPoint = "accumulate"}})
	l.log_det = wgpu.DeviceCreateComputePipeline(g.device, &{label = "lod log det", layout = l.pl, compute = {module = l.module, entryPoint = "log_det"}})
	if l.accumulate == nil || l.log_det == nil {
		fmt.eprintln("lod: no pipeline (the error is printed above)")
		return l, false
	}
	e := [5]wgpu.BindGroupEntry{
		{binding = 0, buffer = l.uniform, size = 16},
		{binding = 1, buffer = st.tp.grads, size = nn * 64},
		{binding = 2, buffer = l.ha, size = nn * LOD_H_BYTES},
		{binding = 3, buffer = l.hb, size = nn * LOD_H_BYTES},
		{binding = 4, buffer = l.scores, size = nn * 4},
	}
	l.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "lod", layout = l.bgl, entryCount = len(e), entries = &e[0]})
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	wgpu.CommandEncoderClearBuffer(enc, l.ha, 0, nn * LOD_H_BYTES)
	wgpu.CommandEncoderClearBuffer(enc, l.hb, 0, nn * LOD_H_BYTES)
	gpu.submit_wait(g, enc)
	return l, true
}

lod_encode :: proc(l: ^Lod, enc: wgpu.CommandEncoder, pipe: wgpu.ComputePipeline) {
	nx, ny := gpu.dispatch_2d(max(l.n, 1), 256)
	pass := wgpu.CommandEncoderBeginComputePass(enc, &{label = "lod"})
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, l.group)
	wgpu.ComputePassEncoderSetPipeline(pass, pipe)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
	wgpu.ComputePassEncoderEnd(pass)
	wgpu.ComputePassEncoderRelease(pass)
}

// After the photo's backward: H += J Jᵀ
lod_encode_accumulate :: proc(l: ^Lod, enc: wgpu.CommandEncoder) {
	lod_encode(l, enc, l.accumulate)
}

// log det H, read back; non-finite as -inf
lod_read_scores :: proc(g: ^gpu.Device, l: ^Lod, allocator := context.allocator) -> (scores: []f32, ok: bool) {
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	lod_encode(l, enc, l.log_det)
	gpu.submit_wait(g, enc)
	scores = make([]f32, l.n, allocator)
	if !gpu.read_rows(g, l.scores, scores) {
		delete(scores, allocator)
		return nil, false
	}
	for &s in scores do if !(s == s) || math.is_inf(s, 0) do s = math.inf_f32(-1)
	return scores, true
}

lod_destroy :: proc(l: ^Lod) {
	if l.group != nil do wgpu.BindGroupRelease(l.group)
	for p in ([]wgpu.ComputePipeline{l.accumulate, l.log_det}) do if p != nil do wgpu.ComputePipelineRelease(p)
	if l.pl != nil do wgpu.PipelineLayoutRelease(l.pl)
	if l.bgl != nil do wgpu.BindGroupLayoutRelease(l.bgl)
	if l.module != nil do wgpu.ShaderModuleRelease(l.module)
	for b in ([]wgpu.Buffer{l.uniform, l.ha, l.hb, l.scores}) do gpu.release_buffer(b)
	l^ = {}
}

// --check lod: the GPU's score against cpu/lod.odin on the same gradients.
// Each view's step (L1 alone, no Adam) runs on the GPU from 16 cameras
// round the cloud, its gradients are read back and the CPU sums J Jᵀ in
// f64. Three comparisons: the GPU's H against the CPU's (relative to the
// splat's largest entry: the f32 sum), the GPU's log det against
// cpu.lod_log_det in f32 on the GPU's own H (the Cholesky), and the cut at
// half from the GPU's scores against the one from the f64 H (end to end,
// where an f32 sum may tip a near-singular H either way). The gradients
// themselves are check step's; the loss at lambda 0 is checked too
// (dL/dC = sign(C − target) / 3wh), and that no parameter moved.
LOD_CHECK_H :: 1e-4      // H, relative to the splat's largest entry
LOD_CHECK_LOG_DET :: 1e-3 // the Cholesky, absolute, where both are finite
LOD_CHECK_CUT :: 0.99    // the share of the cut both make

// lod_check's state: the step, the cameras, H as the GPU and f64 sum it.
@(private = "file")
Lod_Check :: struct {
	g:       ^gpu.Device,
	center:  cpu.Vec3,
	extent:  f32,
	screen:  [2]f32,
	n:       int,
	w:       u32,
	h:       u32,
	px:      int,
	st:      Step,
	f:       Fit,
	params:  []Splat_32,
	l:       Lod,
	near:    f32,
	far:     f32,
	img:     [][4]f32,
	out:     [][4]f32,
	dl:      [][4]f32,
	h64:     [][21]f64,
	gr:      []Splat_32,
	seen:    []u8,
	dl_err:  f64,
	moved:   int,
	scores:  []f32,
	changed: int,
	ha:      [][3][4]f32,
	hb:      [][3][4]f32,
	ref:     []f32,
	all:     bool,
}

@(private = "file")
lod_check_destroy :: proc(lc: ^Lod_Check) {
	delete(lc.ref)
	delete(lc.hb)
	delete(lc.ha)
	delete(lc.scores)
	delete(lc.seen)
	delete(lc.gr)
	delete(lc.h64)
	delete(lc.dl)
	delete(lc.out)
	delete(lc.img)
	lod_destroy(&lc.l)
	delete(lc.params)
	fit_destroy(&lc.f)
	step_destroy(&lc.st)
}

lod_check :: proc(g: ^gpu.Device, cloud: []cpu.Packed_Splat, center: cpu.Vec3, extent: f32, screen: [2]f32) -> bool {
	lc_state := Lod_Check{g = g, center = center, extent = extent, screen = screen}
	lc := &lc_state
	defer lod_check_destroy(lc)
	if len(cloud) == 0 do return true
	if !lc.g.has_float_atomics {
		check.headline("check lod      skipped: no f32 atomics on this adapter")
		return true
	}
	limit := int(lc.g.limits.maxStorageBufferBindingSize / 64)
	every := max(1, (len(cloud) + limit - 1) / limit)
	lc.n = (len(cloud) + every - 1) / every
	lc.w, lc.h = u32(lc.screen.x), u32(lc.screen.y)
	lc.px = int(lc.w * lc.h)

	ok: bool
	lc.st, ok = step_init(lc.g, u32(lc.n), lc.w, lc.h)
	if !ok do return false
	lc.f, ok = fit_init(lc.g, &lc.st, cpu.adam_default(1), 0)
	if !ok do return false
	blend_set(lc.g, &lc.st.tb, {0, 0, 0}, cpu.ALPHA_MAX_TRAIN)
	lc.f.lp.lambda = 0
	wgpu.QueueWriteBuffer(lc.g.queue, lc.f.loss_params, 0, &lc.f.lp, size_of(lc.f.lp))
	// Adam's rates as training's, so a step that ran it would move splats
	fit_set_step(lc.g, &lc.f, 1)

	lc.params = make([]Splat_32, lc.n)
	for i in 0 ..< lc.n do lc.params[i] = splat_32(cpu.train_splat_from_packed(cloud[i * every]))
	wgpu.QueueWriteBuffer(lc.g.queue, lc.st.tp.params, 0, raw_data(lc.params), uint(lc.n * 64))

	lc.l, ok = lod_init(lc.g, &lc.st, u32(lc.n))
	if !ok do return false

	lod_check_cameras(lc) or_return
	lod_check_accumulate(lc) or_return
	lod_check_unchanged(lc) or_return
	lod_check_compare(lc) or_return
	return lc.all
}

// The 16 cameras, as photos round a capture.
@(private = "file")
lod_check_cameras :: proc(lc: ^Lod_Check) -> bool {
	// 16 cameras as photos round a capture: two rings, looking at the middle
	lc.near, lc.far = cpu.clip_planes(lc.extent, false, 0)
	lc.img = make([][4]f32, lc.px)
	lc.out = make([][4]f32, lc.px)
	lc.dl = make([][4]f32, lc.px)
	lc.h64 = make([][cpu.LOD_H]f64, lc.n)
	lc.gr = make([]Splat_32, lc.n)
	return true
}

// Each view's step with no Adam: H accumulated on the GPU and in f64.
@(private = "file")
lod_check_accumulate :: proc(lc: ^Lod_Check) -> bool {
	// the views that gave each splat a gradient: under 6, H is a sum of fewer
	// than 6 rank-one terms and singular, so its log det is -inf exactly and
	// only rounding makes either precision's Cholesky finite
	lc.seen = make([]u8, lc.n)
	lc.moved = 0
	for v in 0 ..< LOD_CHECK_VIEWS {
		yaw := f32(v) * 2 * math.PI / 8 + (0.3 if v >= 8 else 0)
		pitch := math.to_radians(f32(25 if v < 8 else 50))
		dist := lc.extent * 1.4
		eye := lc.center + dist * cpu.Vec3{math.cos(pitch) * math.sin(yaw), math.sin(pitch), math.cos(pitch) * math.cos(yaw)}
		cam := cpu.Project_Camera{view = cpu.look_at(eye, lc.center, {0, 1, 0}), proj = cpu.perspective(55, lc.screen.x / lc.screen.y, lc.near, lc.far), screen = lc.screen, near = lc.near, far = lc.far}
		project_set_camera(lc.g, &lc.st.tp, cam)
		// the target: the cloud seen from here, its colours shifted, so every
		// pixel the splats cover has a loss and a sign
		enc := wgpu.DeviceCreateCommandEncoder(lc.g.device, nil)
		step_encode(&lc.st, enc, nil, true)
		gpu.submit_wait(lc.g, enc)
		if !gpu.read_rows(lc.g, lc.st.tb.image, lc.img) do return false
		for &p, q in lc.img {
			tint := f32((q * 7 + v * 3) % 5) * 0.05
			p = {clamp(p.r + tint - 0.1, 0, 1), clamp(p.g - tint + 0.05, 0, 1), clamp(p.b + 0.5 * tint - 0.05, 0, 1), 0}
		}
		wgpu.QueueWriteBuffer(lc.g.queue, lc.f.target, 0, raw_data(lc.img), uint(lc.px * 16))
		enc = wgpu.DeviceCreateCommandEncoder(lc.g.device, nil)
		step_encode(&lc.st, enc, &lc.f, adam = false)
		lod_encode_accumulate(&lc.l, enc)
		gpu.submit_wait(lc.g, enc)
		if !gpu.read_rows(lc.g, lc.st.tb.image, lc.out) || !gpu.read_rows(lc.g, lc.st.tb.dl_dc, lc.dl) do return false
		for q in 0 ..< lc.px do for ch in 0 ..< 3 {
			d := f64(lc.out[q][ch]) - f64(lc.img[q][ch])
			if abs(d) < 1e-5 do continue // L1's kink
			lc.dl_err = max(lc.dl_err, abs(f64(lc.dl[q][ch]) * f64(3 * lc.px) - math.sign(d)))
		}
		if !gpu.read_rows(lc.g, lc.st.tp.grads, lc.gr) do return false
		for i in 0 ..< lc.n {
			j := [6]f64{f64(lc.gr[i].pos.x), f64(lc.gr[i].pos.y), f64(lc.gr[i].pos.z), f64(lc.gr[i].log_scale.x), f64(lc.gr[i].log_scale.y), f64(lc.gr[i].log_scale.z)}
			if j != {} {
				lc.moved += 1
				lc.seen[i] += 1
			}
			cpu.lod_hessian_add(&lc.h64[i], j)
		}
	}
	sok: bool
	lc.scores, sok = lod_read_scores(lc.g, &lc.l)
	if !sok do return false
	return true
}

// The parameters as they were.
@(private = "file")
lod_check_unchanged :: proc(lc: ^Lod_Check) -> bool {
	// no Adam: the parameters as they were
	after := make([]Splat_32, lc.n)
	defer delete(after)
	if !gpu.read_rows(lc.g, lc.st.tp.params, after) do return false
	lc.changed = 0
	for p, i in after do if p != lc.params[i] do lc.changed += 1
	lc.ha = make([][3][4]f32, lc.n)
	lc.hb = make([][3][4]f32, lc.n)
	if !gpu.read_rows(lc.g, lc.l.ha, lc.ha) || !gpu.read_rows(lc.g, lc.l.hb, lc.hb) do return false

	lc.ref = make([]f32, lc.n)
	return true
}

// H, the log det and the cut at half against the f64 H's.
@(private = "file")
lod_check_compare :: proc(lc: ^Lod_Check) -> bool {
	// the cut compared on exact scores: a singular H's -inf in both, whatever
	// rounding gave the GPU's
	cut_scores := make([]f32, lc.n)
	defer delete(cut_scores)
	h_err, ld_err: f64
	finite, inf_both, inf_one, singular := 0, 0, 0, 0
	for i in 0 ..< lc.n {
		hg: [cpu.LOD_H]f32
		for k in 0 ..< 12 do hg[k] = lc.ha[i][k / 4][k % 4]
		for k in 12 ..< cpu.LOD_H do hg[k] = lc.hb[i][(k - 12) / 4][(k - 12) % 4]
		most: f64
		for x in lc.h64[i] do most = max(most, abs(x))
		if most > 0 do for k in 0 ..< cpu.LOD_H do h_err = max(h_err, abs(f64(hg[k]) - lc.h64[i][k]) / most)
		want := cpu.lod_log_det(cpu.lod_unpack(hg))
		lc.ref[i] = f32(cpu.lod_log_det(cpu.lod_unpack(lc.h64[i])))
		cut_scores[i] = lc.scores[i]
		if lc.seen[i] < 6 {
			singular += 1
			lc.ref[i], cut_scores[i] = math.inf_f32(-1), math.inf_f32(-1)
		}
		gi, wi := math.is_inf(lc.scores[i], -1), math.is_inf(want, -1)
		switch {
		case gi && wi: inf_both += 1
		case gi != wi: inf_one += 1
		case:
			finite += 1
			ld_err = max(ld_err, abs(f64(lc.scores[i]) - f64(want)))
		}
	}
	target := cpu.lod_target(lc.n, 0.5)
	mg := cpu.lod_keep_mask(cut_scores, target)
	defer delete(mg)
	mc := cpu.lod_keep_mask(lc.ref, target)
	defer delete(mc)
	shared := 0
	for x, i in mg do if x && mc[i] do shared += 1
	cut := f64(shared) / f64(max(target, 1))
	lc.all = h_err <= LOD_CHECK_H && ld_err <= LOD_CHECK_LOG_DET && inf_one <= max(2, lc.n / 10000) && cut >= LOD_CHECK_CUT && lc.dl_err <= 1e-4 && finite > 0 && lc.changed == 0
	check.headline(
		"check lod      %s  |  %d splats, %d views at %d x %d, %d splat-views with a gradient  |  H %.1e of its largest  |  log det on the GPU's H: %d finite, worst %.1e; %d -inf both, %d one side  |  the cut at half: %.4f shared with the f64 H's (%d singular, seen by under 6 views)  |  dL/dC at lambda 0 %.1e  |  parameters changed %d",
		"ok" if lc.all else "MISMATCH", lc.n, LOD_CHECK_VIEWS, lc.w, lc.h, lc.moved, h_err, finite, ld_err, inf_both, inf_one, cut, singular, lc.dl_err, lc.changed,
	)
	return true
}

@(private = "file")
LOD_CHECK_VIEWS :: 16
