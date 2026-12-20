package main

// SH trained with the splats (0059, --sh-degree N; cpu/sh_train.odin has the
// maths and the CPU reference). Four kernels beside the training step:
//   sh_forward  after project: a visible splat's colour for this camera, base +
//               sum_k Y_k(d) rest_k, clamped at 0 (the blend reads it there)
//   sh_back     after back: dL/dcolour through the clamp into the base colour
//               (grads) and the coefficients (sh_grads); 0 for the culled
//   sh_adam     with Adam: the coefficients up to the step's degree, at the
//               colour's rate / 20; a gradient not finite is skipped (0057)
//   sh_move     a refine's copies (cpu.Refine_Moves), a phase a dispatch
//   sh_adam_mini  0065, --recipe brush: Brush's Adam-mini (cpu.brush_sh_adam_mini)
//               in place of sh_adam and of the main Adam's colour: a thread a
//               splat, one second moment shared by the base colour (in SH
//               units) and the bands up to the step's degree; under it the
//               45 v slots hold the shared v in 0 and the base colour's m in
//               1 to 3
// rest is 45 floats a splat, coefficient by coefficient (rest[3 k + c]).

import "core:fmt"
import "core:math"
import "core:slice"
import "core:sync"
import "core:thread"
import "core:os"
import "core:time"
import "vendor:wgpu"
import "cpu"

TRAIN_SH_WGSL :: `
struct Train_Splat {
	pos: vec3<f32>,
	opacity_logit: f32,
	log_scale: vec3<f32>,
	_a: f32,
	rot: vec4<f32>,
	colour: vec3<f32>,
	_b: f32,
}
struct Splat {
	centre: vec2<f32>,
	opacity: f32,
	radius: f32,
	conic: vec4<f32>,
	colour: vec4<f32>,
}
struct Camera {
	view: mat4x4<f32>,
	proj: mat4x4<f32>,
	screen: vec2<f32>,
	ortho: u32,
	margin: f32,
	n: u32,
	near: f32,
	far: f32,
	_c: u32,
}
struct Sh_Params {
	n: u32,            // the live splats
	degree: u32,       // this step's, 0 to 3
	visible_only: u32,
	n_moves: u32,
	lr: f32,
	beta1: f32,
	beta2: f32,
	eps: f32,
	bc1: f32,
	bc2: f32,
	one_minus_beta1: f32,
	one_minus_beta2: f32,
	mini: u32,        // 0065: Adam-mini (sh_adam_mini)
	lr_base: f32,     // its rate on the base colour, in RGB: SH_C0² times Brush's DC rate
	_p0: u32,
	_p1: u32,
}

@group(0) @binding(0) var<uniform> U: Sh_Params;

const C1: f32 = 0.4886025119029199;
const C2 = array<f32, 5>(1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396);
const C3 = array<f32, 7>(-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658, 1.445305721320277, -0.5900435899266435);

fn coeffs(degree: u32) -> u32 {
	return select(select(select(15u, 8u, degree == 2u), 3u, degree == 1u), 0u, degree == 0u);
}

// cpu.sh_basis64
fn basis(d: vec3<f32>, degree: u32) -> array<f32, 15> {
	var b: array<f32, 15>;
	let x = d.x; let y = d.y; let z = d.z;
	b[0] = -C1 * y; b[1] = C1 * z; b[2] = -C1 * x;
	if (degree >= 2u) {
		let xx = x * x; let yy = y * y; let zz = z * z;
		b[3] = C2[0] * x * y;
		b[4] = C2[1] * y * z;
		b[5] = C2[2] * (2.0 * zz - xx - yy);
		b[6] = C2[3] * x * z;
		b[7] = C2[4] * (xx - yy);
		if (degree >= 3u) {
			b[8] = C3[0] * y * (3.0 * xx - yy);
			b[9] = C3[1] * x * y * z;
			b[10] = C3[2] * y * (4.0 * zz - xx - yy);
			b[11] = C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy);
			b[12] = C3[4] * x * (4.0 * zz - xx - yy);
			b[13] = C3[5] * z * (xx - yy);
			b[14] = C3[6] * x * (xx - 3.0 * yy);
		}
	}
	return b;
}

fn finite(x: f32) -> bool {
	return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}
`

TRAIN_SH_STEP_WGSL :: `
@group(0) @binding(1) var<uniform> C: Camera;
@group(0) @binding(2) var<storage, read> params: array<Train_Splat>;
@group(0) @binding(3) var<storage, read_write> splats: array<Splat>;
@group(0) @binding(4) var<storage, read> culls: array<u32>;
@group(0) @binding(5) var<storage, read_write> grads: array<Train_Splat>;
@group(0) @binding(6) var<storage, read> sh: array<f32>;
@group(0) @binding(7) var<storage, read_write> sh_grads: array<f32>;
@group(0) @binding(9) var<storage, read> blend_grads: array<f32>; // 0072: the blend's 9 per splat; dL/dcolour drawn at 5..7

// camera to splat; the eye is -Rᵀ t (cpu.camera_eye)
fn dir(p: vec3<f32>) -> vec3<f32> {
	let t = C.view[3].xyz;
	let eye = -vec3<f32>(dot(C.view[0].xyz, t), dot(C.view[1].xyz, t), dot(C.view[2].xyz, t));
	let d = p - eye;
	let l = length(d);
	return select(d, d / l, l > 0.0);
}

fn pre_clamp(i: u32, b: array<f32, 15>, k: u32) -> vec3<f32> {
	var c = params[i].colour;
	for (var j = 0u; j < k; j++) {
		let a = i * 45u + 3u * j;
		c += b[j] * vec3<f32>(sh[a], sh[a + 1u], sh[a + 2u]);
	}
	return c;
}

@compute @workgroup_size(256)
fn sh_forward(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = gid.x + gid.y * nwg.x * 256u;
	if (i >= U.n || U.degree == 0u || culls[i] != 0u) { return; }
	let b = basis(dir(params[i].pos), U.degree);
	let c = pre_clamp(i, b, coeffs(U.degree));
	splats[i].colour = vec4<f32>(max(c, vec3<f32>(0.0)), 0.0);
}

@compute @workgroup_size(256)
fn sh_back(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = gid.x + gid.y * nwg.x * 256u;
	if (i >= U.n) { return; }
	let k = coeffs(U.degree);
	if (culls[i] != 0u || k == 0u) {
		for (var j = 0u; j < 45u; j++) { sh_grads[i * 45u + j] = 0.0; }
		return;
	}
	let b = basis(dir(params[i].pos), U.degree);
	let c = pre_clamp(i, b, k);
	// 0072: from the blend's, not grads: the projection's back masks the
	// colour by the base alone (its draw clamp at 0), the SH's by base + bands
	let gc = vec3<f32>(blend_grads[i * 9u + 5u], blend_grads[i * 9u + 6u], blend_grads[i * 9u + 7u]);
	let g = gc * select(vec3<f32>(0.0), vec3<f32>(1.0), c > vec3<f32>(0.0));
	grads[i].colour = g;
	for (var j = 0u; j < 15u; j++) {
		let w = select(0.0, b[j], j < k);
		let a = i * 45u + 3u * j;
		sh_grads[a] = w * g.x;
		sh_grads[a + 1u] = w * g.y;
		sh_grads[a + 2u] = w * g.z;
	}
}
`

TRAIN_SH_ADAM_WGSL :: `
@group(0) @binding(1) var<storage, read> culls: array<u32>;
@group(0) @binding(2) var<storage, read_write> sh: array<f32>;
@group(0) @binding(3) var<storage, read> sh_grads: array<f32>;
@group(0) @binding(4) var<storage, read_write> sh_m: array<f32>;
@group(0) @binding(5) var<storage, read_write> sh_v: array<f32>;
@group(0) @binding(6) var<storage, read> moves: array<vec2<u32>>;

@compute @workgroup_size(256)
fn sh_adam(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let j = gid.x + gid.y * nwg.x * 256u;
	if (j >= U.n * 45u) { return; }
	let i = j / 45u;
	if ((j % 45u) / 3u >= coeffs(U.degree)) { return; }
	if (U.visible_only != 0u && culls[i] != 0u) { return; }
	let g = sh_grads[j];
	if (!finite(g)) { return; }
	let mj = U.beta1 * sh_m[j] + U.one_minus_beta1 * g;
	let vj = U.beta2 * sh_v[j] + U.one_minus_beta2 * g * g;
	sh_m[j] = mj;
	sh_v[j] = vj;
	sh[j] -= U.lr * (mj / U.bc1) / (sqrt(vj / U.bc2) + U.eps);
}

@group(0) @binding(7) var<storage, read_write> params: array<Train_Splat>;
@group(0) @binding(8) var<storage, read> grads: array<Train_Splat>;

const SH_C0: f32 = 0.28209479177387814;

@compute @workgroup_size(256)
fn sh_adam_mini(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = gid.x + gid.y * nwg.x * 256u;
	if (i >= U.n) { return; }
	if (U.visible_only != 0u && culls[i] != 0u) { return; }
	let r = 3u * coeffs(U.degree);
	let gb = grads[i].colour;
	var ok = finite(gb.x) && finite(gb.y) && finite(gb.z);
	// the mean of g² over the row, the base colour's in SH units (dL/ddc = SH_C0 dL/dbase)
	var sq = SH_C0 * SH_C0 * dot(gb, gb);
	for (var j = 0u; j < r; j++) {
		let g = sh_grads[i * 45u + j];
		ok = ok && finite(g);
		sq += g * g;
	}
	if (!ok) { return; }
	let a = i * 45u;
	let v = U.beta2 * sh_v[a] + U.one_minus_beta2 * sq / f32(3u + r);
	sh_v[a] = v;
	let denom = sqrt(v / U.bc2) + U.eps;
	let mb = U.beta1 * vec3<f32>(sh_v[a + 1u], sh_v[a + 2u], sh_v[a + 3u]) + U.one_minus_beta1 * gb;
	sh_v[a + 1u] = mb.x; sh_v[a + 2u] = mb.y; sh_v[a + 3u] = mb.z;
	var p = params[i];
	p.colour = p.colour - U.lr_base * (mb / U.bc1) / denom; // 0072: unclamped, as Brush's DC (the forward clamps the colour drawn at 0)
	params[i] = p;
	for (var j = 0u; j < r; j++) {
		let g = sh_grads[a + j];
		let m = U.beta1 * sh_m[a + j] + U.one_minus_beta1 * g;
		sh_m[a + j] = m;
		sh[a + j] -= U.lr * (m / U.bc1) / denom;
	}
}

@compute @workgroup_size(256)
fn sh_move(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let m = gid.x + gid.y * nwg.x * 256u;
	if (m >= U.n_moves) { return; }
	let s = moves[m].x * 45u;
	let d = moves[m].y * 45u;
	for (var j = 0u; j < 45u; j++) {
		sh[d + j] = sh[s + j];
		sh_m[d + j] = 0.0; sh_v[d + j] = 0.0;
		sh_m[s + j] = 0.0; sh_v[s + j] = 0.0;
	}
}
`

Sh_Params :: struct {
	n, degree, visible_only, n_moves: u32,
	lr, beta1, beta2, eps:            f32,
	bc1, bc2:                         f32,
	one_minus_beta1, one_minus_beta2: f32,
	mini:                             u32,
	lr_base:                          f32,
	_p:                               [2]u32,
}
#assert(size_of(Sh_Params) == 64)

Train_Sh :: struct {
	n:                       u32,
	degree:                  int, // the asked degree; the step's is in u
	u:                       Sh_Params,
	uniform:                 wgpu.Buffer,
	sh, grads, m, v:         wgpu.Buffer, // 45 floats a splat
	moves:                   wgpu.Buffer,
	moves_cap:               u32,
	step_module, adam_module: wgpu.ShaderModule,
	step_bgl, adam_bgl:      wgpu.BindGroupLayout,
	step_pl, adam_pl:        wgpu.PipelineLayout,
	forward, back, adam, move, adam_mini: wgpu.ComputePipeline,
	mini:                    bool, // 0065: Adam-mini (train_sh_set_mini)
	lr_base:                 f64,
	step_group, adam_group:  wgpu.BindGroup,
	tp:                      ^Train_Project,
}

train_sh_bytes :: proc(n: u32) -> u64 {
	return u64(n) * cpu.SH_TRAIN_FLOATS * 4
}

train_sh_init :: proc(g: ^Gpu, tp: ^Train_Project, degree: int) -> (s: Train_Sh, ok: bool) {
	s.n = tp.n
	s.degree = degree
	s.tp = tp
	size := train_sh_bytes(s.n)
	if size > u64(g.limits.maxStorageBufferBindingSize) {
		fmt.eprintfln("sh: %d splats need %d MiB of SH in one binding; the adapter binds %d MiB", s.n, size >> 20, g.limits.maxStorageBufferBindingSize >> 20)
		return s, false
	}
	s.uniform = wgpu.DeviceCreateBuffer(g.device, &{label = "sh params", usage = {.Uniform, .CopyDst}, size = size_of(Sh_Params)})
	// wgpu buffers start zeroed: no SH, no moments
	s.sh = wgpu.DeviceCreateBuffer(g.device, &{label = "sh", usage = {.Storage, .CopyDst, .CopySrc}, size = size})
	s.grads = wgpu.DeviceCreateBuffer(g.device, &{label = "sh grads", usage = {.Storage, .CopyDst, .CopySrc}, size = size})
	s.m = wgpu.DeviceCreateBuffer(g.device, &{label = "sh m", usage = {.Storage, .CopyDst, .CopySrc}, size = size})
	s.v = wgpu.DeviceCreateBuffer(g.device, &{label = "sh v", usage = {.Storage, .CopyDst, .CopySrc}, size = size})
	train_sh_moves_reserve(g, &s, 1024)
	src_step := fmt.tprintf("%s%s", TRAIN_SH_WGSL, TRAIN_SH_STEP_WGSL)
	src_adam := fmt.tprintf("%s%s", TRAIN_SH_WGSL, TRAIN_SH_ADAM_WGSL)
	s.step_module = wgpu.DeviceCreateShaderModule(g.device, &{label = "train_sh step", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = src_step}})
	s.adam_module = wgpu.DeviceCreateShaderModule(g.device, &{label = "train_sh adam", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = src_adam}})
	buf :: proc(binding: u32, kind: wgpu.BufferBindingType) -> wgpu.BindGroupLayoutEntry {
		return {binding = binding, visibility = {.Compute}, buffer = {type = kind}}
	}
	se := [9]wgpu.BindGroupLayoutEntry{buf(0, .Uniform), buf(1, .Uniform), buf(2, .ReadOnlyStorage), buf(3, .Storage), buf(4, .ReadOnlyStorage), buf(5, .Storage), buf(6, .ReadOnlyStorage), buf(7, .Storage), buf(9, .ReadOnlyStorage)}
	s.step_bgl = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "sh step", entryCount = len(se), entries = &se[0]})
	s.step_pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "sh step", bindGroupLayoutCount = 1, bindGroupLayouts = &s.step_bgl})
	ae := [9]wgpu.BindGroupLayoutEntry{buf(0, .Uniform), buf(1, .ReadOnlyStorage), buf(2, .Storage), buf(3, .ReadOnlyStorage), buf(4, .Storage), buf(5, .Storage), buf(6, .ReadOnlyStorage), buf(7, .Storage), buf(8, .ReadOnlyStorage)}
	s.adam_bgl = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "sh adam", entryCount = len(ae), entries = &ae[0]})
	s.adam_pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "sh adam", bindGroupLayoutCount = 1, bindGroupLayouts = &s.adam_bgl})
	s.forward = wgpu.DeviceCreateComputePipeline(g.device, &{label = "sh forward", layout = s.step_pl, compute = {module = s.step_module, entryPoint = "sh_forward"}})
	s.back = wgpu.DeviceCreateComputePipeline(g.device, &{label = "sh back", layout = s.step_pl, compute = {module = s.step_module, entryPoint = "sh_back"}})
	s.adam = wgpu.DeviceCreateComputePipeline(g.device, &{label = "sh adam", layout = s.adam_pl, compute = {module = s.adam_module, entryPoint = "sh_adam"}})
	s.move = wgpu.DeviceCreateComputePipeline(g.device, &{label = "sh move", layout = s.adam_pl, compute = {module = s.adam_module, entryPoint = "sh_move"}})
	s.adam_mini = wgpu.DeviceCreateComputePipeline(g.device, &{label = "sh adam mini", layout = s.adam_pl, compute = {module = s.adam_module, entryPoint = "sh_adam_mini"}})
	if s.forward == nil || s.back == nil || s.adam == nil || s.move == nil || s.adam_mini == nil {
		fmt.eprintln("sh: a pipeline failed (above)")
		return s, false
	}
	nn := u64(s.n)
	sg := [9]wgpu.BindGroupEntry{
		{binding = 0, buffer = s.uniform, size = size_of(Sh_Params)},
		{binding = 1, buffer = tp.camera, size = size_of(Train_Camera)},
		{binding = 2, buffer = tp.params, size = nn * 64},
		{binding = 3, buffer = tp.splats, size = nn * TRAIN_SPLAT_BYTES},
		{binding = 4, buffer = tp.culls, size = nn * 4},
		{binding = 5, buffer = tp.grads, size = nn * 64},
		{binding = 6, buffer = s.sh, size = size},
		{binding = 7, buffer = s.grads, size = size},
		{binding = 9, buffer = tp.blend_grads, size = nn * GRAD_FLOATS * 4},
	}
	s.step_group = wgpu.DeviceCreateBindGroup(g.device, &{label = "sh step", layout = s.step_bgl, entryCount = len(sg), entries = &sg[0]})
	train_sh_adam_group(g, &s)
	train_sh_set_step(g, &s, tp.live, 0, 0, cpu.adam_default(1), 1, false)
	return s, true
}

@(private = "file")
train_sh_adam_group :: proc(g: ^Gpu, s: ^Train_Sh) {
	if s.adam_group != nil do wgpu.BindGroupRelease(s.adam_group)
	size := train_sh_bytes(s.n)
	nn := u64(s.n)
	ag := [9]wgpu.BindGroupEntry{
		{binding = 0, buffer = s.uniform, size = size_of(Sh_Params)},
		{binding = 1, buffer = s.tp.culls, size = u64(s.n) * 4},
		{binding = 2, buffer = s.sh, size = size},
		{binding = 3, buffer = s.grads, size = size},
		{binding = 4, buffer = s.m, size = size},
		{binding = 5, buffer = s.v, size = size},
		{binding = 6, buffer = s.moves, size = u64(s.moves_cap) * 8},
		{binding = 7, buffer = s.tp.params, size = nn * 64},
		{binding = 8, buffer = s.tp.grads, size = nn * 64},
	}
	s.adam_group = wgpu.DeviceCreateBindGroup(g.device, &{label = "sh adam", layout = s.adam_bgl, entryCount = len(ag), entries = &ag[0]})
}

@(private = "file")
train_sh_moves_reserve :: proc(g: ^Gpu, s: ^Train_Sh, k: u32) -> (grew: bool) {
	if s.moves != nil && k <= s.moves_cap do return false
	if s.moves != nil do release_buffer(s.moves)
	s.moves_cap = max(k, 2 * s.moves_cap)
	s.moves = wgpu.DeviceCreateBuffer(g.device, &{label = "sh moves", usage = {.Storage, .CopyDst}, size = u64(s.moves_cap) * 8})
	return true
}

// Each step: the live count, the step's degree, the rate and Adam's step t (from 1).
train_sh_set_step :: proc(g: ^Gpu, s: ^Train_Sh, live: u32, degree: int, lr: f64, a: cpu.Adam, t: int, visible_only: bool) {
	s.u = {
		n = live, degree = u32(degree), visible_only = 1 if visible_only else 0,
		lr = f32(lr), beta1 = f32(a.beta1), beta2 = f32(a.beta2), eps = f32(a.eps),
		bc1 = f32(1 - math.pow(a.beta1, f64(t))), bc2 = f32(1 - math.pow(a.beta2, f64(t))),
		one_minus_beta1 = f32(1 - a.beta1), one_minus_beta2 = f32(1 - a.beta2),
		mini = 1 if s.mini else 0, lr_base = f32(s.lr_base),
	}
	wgpu.QueueWriteBuffer(g.queue, s.uniform, 0, &s.u, size_of(Sh_Params))
}

// 0065: Brush's Adam-mini from now on: lr in train_sh_set_step is then the
// bands' rate, lr_dc Brush's DC rate (in SH units); the main Adam must leave
// the colour alone (its lr_colour 0)
train_sh_set_mini :: proc(s: ^Train_Sh, lr_dc: f64) {
	s.mini = true
	s.lr_base = f64(cpu.SH_C0) * f64(cpu.SH_C0) * lr_dc
}

train_sh_encode_forward :: proc(s: ^Train_Sh, pass: wgpu.ComputePassEncoder) {
	nx, ny := dispatch_2d(max(s.u.n, 1), 256)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, s.step_group)
	wgpu.ComputePassEncoderSetPipeline(pass, s.forward)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
}

train_sh_encode_back :: proc(s: ^Train_Sh, pass: wgpu.ComputePassEncoder) {
	nx, ny := dispatch_2d(max(s.u.n, 1), 256)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, s.step_group)
	wgpu.ComputePassEncoderSetPipeline(pass, s.back)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
}

train_sh_encode_adam :: proc(s: ^Train_Sh, enc: wgpu.CommandEncoder) {
	if s.mini {
		pass := wgpu.CommandEncoderBeginComputePass(enc, &{label = "sh adam mini"})
		nx, ny := dispatch_2d(max(s.u.n, 1), 256)
		wgpu.ComputePassEncoderSetBindGroup(pass, 0, s.adam_group)
		wgpu.ComputePassEncoderSetPipeline(pass, s.adam_mini)
		wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
		wgpu.ComputePassEncoderEnd(pass)
		wgpu.ComputePassEncoderRelease(pass)
		return
	}
	if s.u.degree == 0 do return
	pass := wgpu.CommandEncoderBeginComputePass(enc, &{label = "sh adam"})
	nx, ny := dispatch_2d(max(s.u.n * cpu.SH_TRAIN_FLOATS, 1), 256)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, s.adam_group)
	wgpu.ComputePassEncoderSetPipeline(pass, s.adam)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
	wgpu.ComputePassEncoderEnd(pass)
	wgpu.ComputePassEncoderRelease(pass)
}

// A refine's copies, phase by phase (each its own submit: the uniform and
// the list are written before it). live: the count after the refine.
train_sh_apply_moves :: proc(g: ^Gpu, s: ^Train_Sh, rm: ^cpu.Refine_Moves, live: u32) {
	keep := s.u
	for ph in rm.phase {
		k := u32(len(ph))
		if k == 0 do continue
		if train_sh_moves_reserve(g, s, k) do train_sh_adam_group(g, s)
		wgpu.QueueWriteBuffer(g.queue, s.moves, 0, raw_data(ph), uint(k * 8))
		u := keep
		u.n_moves = k
		wgpu.QueueWriteBuffer(g.queue, s.uniform, 0, &u, size_of(Sh_Params))
		enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
		pass := wgpu.CommandEncoderBeginComputePass(enc, &{label = "sh move"})
		nx, ny := dispatch_2d(k, 256)
		wgpu.ComputePassEncoderSetBindGroup(pass, 0, s.adam_group)
		wgpu.ComputePassEncoderSetPipeline(pass, s.move)
		wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
		wgpu.ComputePassEncoderEnd(pass)
		wgpu.ComputePassEncoderRelease(pass)
		submit_wait(g, enc)
	}
	keep.n = live
	s.u = keep
	wgpu.QueueWriteBuffer(g.queue, s.uniform, 0, &s.u, size_of(Sh_Params))
}

// A buffer's first n splats' 45 floats, read back.
train_sh_read :: proc(g: ^Gpu, buffer: wgpu.Buffer, n: u32, allocator := context.allocator) -> (out: []f32, ok: bool) {
	size := train_sh_bytes(n)
	if size == 0 do return make([]f32, 0, allocator), true
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "sh readback", usage = {.MapRead, .CopyDst}, size = size})
	defer release_buffer(rb)
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, buffer, 0, rb, 0, size)
	submit_wait(g, enc)
	if !map_wait(g, rb, size) do return nil, false
	out = slice.clone(wgpu.BufferGetConstMappedRangeSlice(rb, 0, uint(n) * cpu.SH_TRAIN_FLOATS, f32), allocator)
	wgpu.BufferUnmap(rb)
	return out, true
}

// The bake at export: each live splat's SH colour averaged over the
// training cameras that see it becomes its base colour (params, in place);
// the SH is then off (degree 0) so the image is what sandtable draws.
train_sh_bake :: proc(g: ^Gpu, s: ^Train_Sh, params: []Train_Splat_32, cams: []cpu.Project_Camera, degree: int) -> bool {
	t0 := time.tick_now()
	n := len(params)
	rest, ok := train_sh_read(g, s.sh, u32(n))
	if !ok do return false
	defer delete(rest)
	pos := make([][3]f32, n)
	base := make([][3]f32, n)
	out := make([][3]f32, n)
	defer delete(pos)
	defer delete(base)
	defer delete(out)
	for p, i in params {
		pos[i] = p.pos
		base[i] = p.colour
	}
	Work :: struct {
		pos, base, out: [][3]f32,
		rest:           []f32,
		cams:           []cpu.Project_Camera,
		degree:         int,
		next, unseen:   int,
	}
	w := Work{pos = pos, base = base, out = out, rest = rest, cams = cams, degree = degree}
	worker :: proc(w: ^Work) {
		CHUNK :: 16384
		for {
			lo := sync.atomic_add(&w.next, CHUNK)
			if lo >= len(w.out) do return
			u := cpu.sh_train_bake_range(w.pos, w.base, w.rest, w.degree, w.cams, lo, min(lo + CHUNK, len(w.out)), w.out)
			free_all(context.temp_allocator)
			sync.atomic_add(&w.unseen, u)
		}
	}
	threads := make([]^thread.Thread, clamp(os.get_processor_core_count(), 1, 16))
	defer delete(threads)
	for &t in threads do t = thread.create_and_start_with_poly_data(&w, worker)
	for t in threads {
		thread.join(t)
		thread.destroy(t)
	}
	moved: [3]f64
	for &p, i in params {
		for c in 0 ..< 3 do moved[c] += f64(out[i][c]) - f64(p.colour[c])
		p.colour = {clamp(out[i].x, 0, 1), clamp(out[i].y, 0, 1), clamp(out[i].z, 0, 1)}
	}
	moved /= f64(max(n, 1))
	fmt.printfln(
		"train: SH (degree %d) baked into base colour over %d training cameras: %d splats in none's view; mean change %+.4f %+.4f %+.4f; %.1f s",
		degree, len(cams), w.unseen, moved[0], moved[1], moved[2], time.duration_seconds(time.tick_since(t0)),
	)
	return true
}

train_sh_destroy :: proc(s: ^Train_Sh) {
	for gr in ([]wgpu.BindGroup{s.step_group, s.adam_group}) do if gr != nil do wgpu.BindGroupRelease(gr)
	for p in ([]wgpu.ComputePipeline{s.forward, s.back, s.adam, s.move, s.adam_mini}) do if p != nil do wgpu.ComputePipelineRelease(p)
	for pl in ([]wgpu.PipelineLayout{s.step_pl, s.adam_pl}) do if pl != nil do wgpu.PipelineLayoutRelease(pl)
	for l in ([]wgpu.BindGroupLayout{s.step_bgl, s.adam_bgl}) do if l != nil do wgpu.BindGroupLayoutRelease(l)
	for m in ([]wgpu.ShaderModule{s.step_module, s.adam_module}) do if m != nil do wgpu.ShaderModuleRelease(m)
	for b in ([]wgpu.Buffer{s.uniform, s.sh, s.grads, s.m, s.v, s.moves}) do if b != nil do release_buffer(b)
}

// check sh (0059): the SH kernels against cpu/sh_train.odin on the capture's
// first splats from cam (perspective): the colour (degree 3) and both
// gradients in f64; Adam at degree 2 (the coefficients above it unchanged,
// the culled unchanged, the rest one step as cpu's); a refine's copies (the
// coefficients copied, the moments cleared at both ends).
train_sh_check :: proc(g: ^Gpu, cloud: []cpu.Packed_Splat, cam: cpu.Project_Camera) -> bool {
	N :: 20000
	n := min(N, len(cloud))
	tp, okp := train_project_init(g, u32(n))
	if !okp do return false
	defer train_project_destroy(&tp)
	params := make([]Train_Splat_32, n)
	defer delete(params)
	for i in 0 ..< n do params[i] = train_splat_32(cpu.train_splat_from_packed(cloud[i]))
	// 0072: Brush's colour is free: every fifth base colour a little under
	// 0, where the projection's draw clamp stops its gradient but base + SH
	// can still be over 0 and pass it
	for i := 0; i < n; i += 5 do params[i].colour = {-0.05, -0.05, -0.05}
	wgpu.QueueWriteBuffer(g.queue, tp.params, 0, raw_data(params), uint(n * 64))
	train_project_set_camera(g, &tp, cam)
	s, oks := train_sh_init(g, &tp, 3)
	if !oks do return false
	defer train_sh_destroy(&s)
	FL :: cpu.SH_TRAIN_FLOATS
	rest := make([]f32, n * FL)
	defer delete(rest)
	state := u64(59)
	rnd :: proc(state: ^u64) -> f32 {
		state^ = state^ * 6364136223846793005 + 1442695040888963407
		return f32(state^ >> 40) / f32(1 << 24) * 2 - 1
	}
	for &r in rest do r = 0.15 * rnd(&state)
	bl := make([]f32, n * GRAD_FLOATS)
	defer delete(bl)
	for &b in bl do b = rnd(&state)
	wgpu.QueueWriteBuffer(g.queue, s.sh, 0, raw_data(rest), uint(len(rest) * 4))
	wgpu.QueueWriteBuffer(g.queue, tp.blend_grads, 0, raw_data(bl), uint(len(bl) * 4))
	adam := cpu.adam_default(1)
	LR :: 1e-3
	train_sh_set_step(g, &s, u32(n), 3, LR, adam, 1, true)

	// project + forward, back + sh back
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	nx, ny := dispatch_2d(u32(n), 256)
	pass := wgpu.CommandEncoderBeginComputePass(enc, &{label = "check sh"})
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, tp.group)
	wgpu.ComputePassEncoderSetPipeline(pass, tp.project)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
	train_sh_encode_forward(&s, pass)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, tp.group)
	wgpu.ComputePassEncoderSetPipeline(pass, tp.back)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
	train_sh_encode_back(&s, pass)
	wgpu.ComputePassEncoderEnd(pass)
	wgpu.ComputePassEncoderRelease(pass)
	submit_wait(g, enc)
	read :: proc(g: ^Gpu, b: wgpu.Buffer, size: u64, $T: typeid, count: int) -> []T {
		rb := wgpu.DeviceCreateBuffer(g.device, &{label = "check sh readback", usage = {.MapRead, .CopyDst}, size = size})
		defer release_buffer(rb)
		e := wgpu.DeviceCreateCommandEncoder(g.device, nil)
		wgpu.CommandEncoderCopyBufferToBuffer(e, b, 0, rb, 0, size)
		submit_wait(g, e)
		if !map_wait(g, rb, size) do return nil
		out := slice.clone(wgpu.BufferGetConstMappedRangeSlice(rb, 0, uint(count), T))
		wgpu.BufferUnmap(rb)
		return out
	}
	Splat_Out :: struct {
		centre:          [2]f32,
		opacity, radius: f32,
		conic, colour:   [4]f32,
	}
	#assert(size_of(Splat_Out) == TRAIN_SPLAT_BYTES)
	splats := read(g, tp.splats, u64(n) * TRAIN_SPLAT_BYTES, Splat_Out, n)
	culls := read(g, tp.culls, u64(n) * 4, u32, n)
	grads := read(g, tp.grads, u64(n) * 64, Train_Splat_32, n)
	sh_grads := read(g, s.grads, train_sh_bytes(u32(n)), f32, n * FL)
	defer {delete(splats); delete(culls); delete(grads); delete(sh_grads)}
	if splats == nil || culls == nil || grads == nil || sh_grads == nil do return false

	eye := cpu.camera_eye(cam.view)
	visible, clamped := 0, 0
	col_err, gb_err, gr_err, gr_most: f64
	culled_bad := 0
	r64: [FL]f64
	for i in 0 ..< n {
		if culls[i] != 0 {
			for j in 0 ..< FL do if sh_grads[i * FL + j] != 0 do culled_bad += 1
			continue
		}
		visible += 1
		p := params[i]
		for j in 0 ..< FL do r64[j] = f64(rest[i * FL + j])
		d := cpu.sh_dir({f64(p.pos.x), f64(p.pos.y), f64(p.pos.z)}, eye)
		rgb, mask := cpu.sh_train_colour({f64(p.colour.x), f64(p.colour.y), f64(p.colour.z)}, r64[:], d, 3)
		if mask != {1, 1, 1} do clamped += 1
		b := i * GRAD_FLOATS
		gcol := [3]f64{f64(bl[b + 5]), f64(bl[b + 6]), f64(bl[b + 7])}
		gbase, grest := cpu.sh_train_backward(gcol, mask, d, 3)
		for c in 0 ..< 3 {
			col_err = max(col_err, abs(f64(splats[i].colour[c]) - rgb[c]))
			gb_err = max(gb_err, abs(f64(grads[i].colour[c]) - gbase[c]))
		}
		for j in 0 ..< FL {
			gr_err = max(gr_err, abs(f64(sh_grads[i * FL + j]) - grest[j]))
			gr_most = max(gr_most, abs(grest[j]))
		}
	}
	fwd_ok := visible > n / 20 && visible < n && col_err < 2e-5 && gb_err < 1e-6 && gr_err < 1e-5 * max(gr_most, 1) && culled_bad == 0

	// Adam at degree 2 (8 coefficients a channel), one step
	train_sh_set_step(g, &s, u32(n), 2, LR, adam, 1, true)
	enc = wgpu.DeviceCreateCommandEncoder(g.device, nil)
	train_sh_encode_adam(&s, enc)
	submit_wait(g, enc)
	after := read(g, s.sh, train_sh_bytes(u32(n)), f32, n * FL)
	defer delete(after)
	if after == nil do return false
	adam_err: f64
	above_moved, culled_moved, moved := 0, 0, 0
	for i in 0 ..< n do for j in 0 ..< FL {
		a, r := after[i * FL + j], rest[i * FL + j]
		if culls[i] != 0 || j >= 3 * 8 {
			if a != r {
				if culls[i] != 0 do culled_moved += 1
				else do above_moved += 1
			}
			continue
		}
		g0 := f64(sh_grads[i * FL + j])
		bc1, bc2 := 1 - adam.beta1, 1 - adam.beta2
		mj, vj := (1 - adam.beta1) * g0, (1 - adam.beta2) * g0 * g0
		want := f64(r) - LR * (mj / bc1) / (math.sqrt(vj / bc2) + adam.eps)
		adam_err = max(adam_err, abs(f64(a) - want))
		if a != r do moved += 1
	}
	adam_ok := adam_err < 2e-6 && above_moved == 0 && culled_moved == 0 && moved > 0

	// moves: 8 copies in phase 1, 4 in phase 2 (from slots phase 1 wrote)
	rm: cpu.Refine_Moves
	defer cpu.refine_moves_destroy(&rm)
	for k in 0 ..< 8 do append(&rm.phase[0], [2]i32{i32(k), i32(n / 2 + k)})
	for k in 0 ..< 4 do append(&rm.phase[1], [2]i32{i32(n / 2 + k), i32(n - 1 - k)})
	train_sh_apply_moves(g, &s, &rm, u32(n))
	sh2 := read(g, s.sh, train_sh_bytes(u32(n)), f32, n * FL)
	m2 := read(g, s.m, train_sh_bytes(u32(n)), f32, n * FL)
	defer {delete(sh2); delete(m2)}
	if sh2 == nil || m2 == nil do return false
	move_bad := 0
	for k in 0 ..< 8 {
		if !slice.equal(sh2[(n / 2 + k) * FL:][:FL], after[k * FL:][:FL]) do move_bad += 1
		for j in 0 ..< FL do if m2[k * FL + j] != 0 || m2[(n / 2 + k) * FL + j] != 0 do move_bad += 1
	}
	for k in 0 ..< 4 do if !slice.equal(sh2[(n - 1 - k) * FL:][:FL], after[k * FL:][:FL]) do move_bad += 1
	moves_ok := move_bad == 0

	// 0065: Adam-mini at degree 2 (a row of 3 + 24), two steps from zero
	// moments with the same gradients, every splat (Brush's dense Adam),
	// against cpu.brush_sh_adam_mini: the base colour, the bands, the shared v
	// and the bands above the degree untouched
	mini_err, mini_v_err: f64
	mini_above, mini_moved := 0, 0
	{
		MLR_DC :: 1e-2
		MLR_REST :: 1e-3
		size := train_sh_bytes(u32(n))
		enc2 := wgpu.DeviceCreateCommandEncoder(g.device, nil)
		wgpu.CommandEncoderClearBuffer(enc2, s.m, 0, size)
		wgpu.CommandEncoderClearBuffer(enc2, s.v, 0, size)
		submit_wait(g, enc2)
		sh0 := read(g, s.sh, size, f32, n * FL)
		p0 := read(g, tp.params, u64(n) * 64, Train_Splat_32, n)
		defer {delete(sh0); delete(p0)}
		if sh0 == nil || p0 == nil do return false
		train_sh_set_mini(&s, MLR_DC)
		for t in 1 ..= 2 {
			train_sh_set_step(g, &s, u32(n), 2, MLR_REST, adam, t, false)
			enc2 = wgpu.DeviceCreateCommandEncoder(g.device, nil)
			train_sh_encode_adam(&s, enc2)
			submit_wait(g, enc2)
		}
		s.mini = false
		sh1 := read(g, s.sh, size, f32, n * FL)
		p1 := read(g, tp.params, u64(n) * 64, Train_Splat_32, n)
		v1 := read(g, s.v, size, f32, n * FL)
		defer {delete(sh1); delete(p1); delete(v1)}
		if sh1 == nil || p1 == nil || v1 == nil do return false
		R :: 3 * 8
		for i in 0 ..< n {
			base := [3]f64{f64(p0[i].colour.x), f64(p0[i].colour.y), f64(p0[i].colour.z)}
			gb := [3]f64{f64(grads[i].colour.x), f64(grads[i].colour.y), f64(grads[i].colour.z)}
			rest, mr, gr: [R]f64
			for j in 0 ..< R {
				rest[j] = f64(sh0[i * FL + j])
				gr[j] = f64(sh_grads[i * FL + j])
			}
			mb: [3]f64
			vr: f64
			for t in 1 ..= 2 do cpu.brush_sh_adam_mini(&base, &mb, gb, rest[:], mr[:], gr[:], &vr, MLR_DC, MLR_REST, adam, t)
			for c in 0 ..< 3 do mini_err = max(mini_err, abs(f64(p1[i].colour[c]) - base[c]))
			for j in 0 ..< R do mini_err = max(mini_err, abs(f64(sh1[i * FL + j]) - rest[j]))
			for j in R ..< FL do if sh1[i * FL + j] != sh0[i * FL + j] do mini_above += 1
			mini_v_err = max(mini_v_err, abs(f64(v1[i * FL]) - vr) / max(vr, 1e-30))
			if p1[i].colour != p0[i].colour do mini_moved += 1
		}
	}
	mini_ok := mini_err < 2e-6 && mini_v_err < 1e-4 && mini_above == 0 && mini_moved > 0

	all := fwd_ok && adam_ok && moves_ok && mini_ok
	check_headline(
		"check sh       %s  |  %d of %d splats visible, %d clamped  |  colour max %.1e, d base %.1e, d SH %.1e (of %.1e), culled with a gradient %d  |  adam (degree 2) %.1e, above the degree moved %d, culled moved %d, moved %d  |  moves %s  |  adam-mini (degree 2, 2 steps) %.1e, v %.1e, above the degree moved %d, base colours moved %d",
		"ok" if all else "MISMATCH", visible, n, clamped, col_err, gb_err, gr_err, gr_most, culled_bad, adam_err, above_moved, culled_moved, moved, "ok" if moves_ok else fmt.tprintf("%d off", move_bad),
		mini_err, mini_v_err, mini_above, mini_moved,
	)
	return all
}
