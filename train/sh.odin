package train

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
import "../cpu"
import "../check"
import "../gpu"

SH_WGSL :: `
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

SH_STEP_WGSL :: `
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

SH_ADAM_WGSL :: `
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

Sh :: struct {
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
	mini:                    bool, // 0065: Adam-mini (sh_set_mini)
	lr_base:                 f64,
	step_group, adam_group:  wgpu.BindGroup,
	tp:                      ^Project,
}

sh_bytes :: proc(n: u32) -> u64 {
	return u64(n) * cpu.SH_TRAIN_FLOATS * 4
}

sh_init :: proc(g: ^gpu.Device, tp: ^Project, degree: int) -> (s: Sh, ok: bool) {
	s.n = tp.n
	s.degree = degree
	s.tp = tp
	size := sh_bytes(s.n)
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
	sh_moves_reserve(g, &s, 1024)
	src_step := fmt.tprintf("%s%s", SH_WGSL, SH_STEP_WGSL)
	src_adam := fmt.tprintf("%s%s", SH_WGSL, SH_ADAM_WGSL)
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
		{binding = 1, buffer = tp.camera, size = size_of(Camera)},
		{binding = 2, buffer = tp.params, size = nn * 64},
		{binding = 3, buffer = tp.splats, size = nn * SPLAT_BYTES},
		{binding = 4, buffer = tp.culls, size = nn * 4},
		{binding = 5, buffer = tp.grads, size = nn * 64},
		{binding = 6, buffer = s.sh, size = size},
		{binding = 7, buffer = s.grads, size = size},
		{binding = 9, buffer = tp.blend_grads, size = nn * GRAD_FLOATS * 4},
	}
	s.step_group = wgpu.DeviceCreateBindGroup(g.device, &{label = "sh step", layout = s.step_bgl, entryCount = len(sg), entries = &sg[0]})
	sh_adam_group(g, &s)
	sh_set_step(g, &s, tp.live, 0, 0, cpu.adam_default(1), 1, false)
	return s, true
}

@(private = "file")
sh_adam_group :: proc(g: ^gpu.Device, s: ^Sh) {
	if s.adam_group != nil do wgpu.BindGroupRelease(s.adam_group)
	size := sh_bytes(s.n)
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
sh_moves_reserve :: proc(g: ^gpu.Device, s: ^Sh, k: u32) -> (grew: bool) {
	if s.moves != nil && k <= s.moves_cap do return false
	if s.moves != nil do gpu.release_buffer(s.moves)
	s.moves_cap = max(k, 2 * s.moves_cap)
	s.moves = wgpu.DeviceCreateBuffer(g.device, &{label = "sh moves", usage = {.Storage, .CopyDst}, size = u64(s.moves_cap) * 8})
	return true
}

// Each step: the live count, the step's degree, the rate and Adam's step t (from 1).
sh_set_step :: proc(g: ^gpu.Device, s: ^Sh, live: u32, degree: int, lr: f64, a: cpu.Adam, t: int, visible_only: bool) {
	s.u = {
		n = live, degree = u32(degree), visible_only = 1 if visible_only else 0,
		lr = f32(lr), beta1 = f32(a.beta1), beta2 = f32(a.beta2), eps = f32(a.eps),
		bc1 = f32(1 - math.pow(a.beta1, f64(t))), bc2 = f32(1 - math.pow(a.beta2, f64(t))),
		one_minus_beta1 = f32(1 - a.beta1), one_minus_beta2 = f32(1 - a.beta2),
		mini = 1 if s.mini else 0, lr_base = f32(s.lr_base),
	}
	wgpu.QueueWriteBuffer(g.queue, s.uniform, 0, &s.u, size_of(Sh_Params))
}

// 0065: Brush's Adam-mini from now on: lr in sh_set_step is then the
// bands' rate, lr_dc Brush's DC rate (in SH units); the main Adam must leave
// the colour alone (its lr_colour 0)
sh_set_mini :: proc(s: ^Sh, lr_dc: f64) {
	s.mini = true
	s.lr_base = f64(cpu.SH_C0) * f64(cpu.SH_C0) * lr_dc
}

sh_encode_forward :: proc(s: ^Sh, pass: wgpu.ComputePassEncoder) {
	nx, ny := gpu.dispatch_2d(max(s.u.n, 1), 256)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, s.step_group)
	wgpu.ComputePassEncoderSetPipeline(pass, s.forward)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
}

sh_encode_back :: proc(s: ^Sh, pass: wgpu.ComputePassEncoder) {
	nx, ny := gpu.dispatch_2d(max(s.u.n, 1), 256)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, s.step_group)
	wgpu.ComputePassEncoderSetPipeline(pass, s.back)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
}

sh_encode_adam :: proc(s: ^Sh, enc: wgpu.CommandEncoder) {
	if s.mini {
		pass := wgpu.CommandEncoderBeginComputePass(enc, &{label = "sh adam mini"})
		nx, ny := gpu.dispatch_2d(max(s.u.n, 1), 256)
		wgpu.ComputePassEncoderSetBindGroup(pass, 0, s.adam_group)
		wgpu.ComputePassEncoderSetPipeline(pass, s.adam_mini)
		wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
		wgpu.ComputePassEncoderEnd(pass)
		wgpu.ComputePassEncoderRelease(pass)
		return
	}
	if s.u.degree == 0 do return
	pass := wgpu.CommandEncoderBeginComputePass(enc, &{label = "sh adam"})
	nx, ny := gpu.dispatch_2d(max(s.u.n * cpu.SH_TRAIN_FLOATS, 1), 256)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, s.adam_group)
	wgpu.ComputePassEncoderSetPipeline(pass, s.adam)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
	wgpu.ComputePassEncoderEnd(pass)
	wgpu.ComputePassEncoderRelease(pass)
}

// A refine's copies, phase by phase (each its own submit: the uniform and
// the list are written before it). live: the count after the refine.
sh_apply_moves :: proc(g: ^gpu.Device, s: ^Sh, rm: ^cpu.Refine_Moves, live: u32) {
	keep := s.u
	for ph in rm.phase {
		k := u32(len(ph))
		if k == 0 do continue
		if sh_moves_reserve(g, s, k) do sh_adam_group(g, s)
		wgpu.QueueWriteBuffer(g.queue, s.moves, 0, raw_data(ph), uint(k * 8))
		u := keep
		u.n_moves = k
		wgpu.QueueWriteBuffer(g.queue, s.uniform, 0, &u, size_of(Sh_Params))
		enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
		pass := wgpu.CommandEncoderBeginComputePass(enc, &{label = "sh move"})
		nx, ny := gpu.dispatch_2d(k, 256)
		wgpu.ComputePassEncoderSetBindGroup(pass, 0, s.adam_group)
		wgpu.ComputePassEncoderSetPipeline(pass, s.move)
		wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
		wgpu.ComputePassEncoderEnd(pass)
		wgpu.ComputePassEncoderRelease(pass)
		gpu.submit_wait(g, enc)
	}
	keep.n = live
	s.u = keep
	wgpu.QueueWriteBuffer(g.queue, s.uniform, 0, &s.u, size_of(Sh_Params))
}

// A buffer's first n splats' 45 floats, read back.
sh_read :: proc(g: ^gpu.Device, buffer: wgpu.Buffer, n: u32, allocator := context.allocator) -> (out: []f32, ok: bool) {
	size := sh_bytes(n)
	if size == 0 do return make([]f32, 0, allocator), true
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "sh readback", usage = {.MapRead, .CopyDst}, size = size})
	defer gpu.release_buffer(rb)
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, buffer, 0, rb, 0, size)
	gpu.submit_wait(g, enc)
	if !gpu.map_wait(g, rb, size) do return nil, false
	out = slice.clone(wgpu.BufferGetConstMappedRangeSlice(rb, 0, uint(n) * cpu.SH_TRAIN_FLOATS, f32), allocator)
	wgpu.BufferUnmap(rb)
	return out, true
}

// The bake at export: each live splat's SH colour averaged over the
// training cameras that see it becomes its base colour (params, in place);
// the SH is then off (degree 0) so the image is what sandtable draws.
sh_bake :: proc(g: ^gpu.Device, s: ^Sh, params: []Splat_32, cams: []cpu.Project_Camera, degree: int) -> bool {
	t0 := time.tick_now()
	n := len(params)
	rest, ok := sh_read(g, s.sh, u32(n))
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

sh_destroy :: proc(s: ^Sh) {
	for gr in ([]wgpu.BindGroup{s.step_group, s.adam_group}) do if gr != nil do wgpu.BindGroupRelease(gr)
	for p in ([]wgpu.ComputePipeline{s.forward, s.back, s.adam, s.move, s.adam_mini}) do if p != nil do wgpu.ComputePipelineRelease(p)
	for pl in ([]wgpu.PipelineLayout{s.step_pl, s.adam_pl}) do if pl != nil do wgpu.PipelineLayoutRelease(pl)
	for l in ([]wgpu.BindGroupLayout{s.step_bgl, s.adam_bgl}) do if l != nil do wgpu.BindGroupLayoutRelease(l)
	for m in ([]wgpu.ShaderModule{s.step_module, s.adam_module}) do if m != nil do wgpu.ShaderModuleRelease(m)
	for b in ([]wgpu.Buffer{s.uniform, s.sh, s.grads, s.m, s.v, s.moves}) do if b != nil do gpu.release_buffer(b)
}

// sh_check's state: the step and SH on the capture's first splats, and
// each comparison's verdict.
@(private = "file")
Sh_Check :: struct {
	g:            ^gpu.Device,
	cam:          cpu.Project_Camera,
	n:            int,
	tp:           Project,
	params:       []Splat_32,
	s:            Sh,
	rest:         []f32,
	bl:           []f32,
	adam:         cpu.Adam,
	enc:          wgpu.CommandEncoder,
	culls:        []u32,
	grads:        []Splat_32,
	sh_grads:     []f32,
	visible:      int,
	clamped:      int,
	col_err:      f64,
	gb_err:       f64,
	gr_err:       f64,
	gr_most:      f64,
	culled_bad:   int,
	fwd_ok:       bool,
	after:        []f32,
	adam_err:     f64,
	above_moved:  int,
	culled_moved: int,
	moved:        int,
	adam_ok:      bool,
	move_bad:     int,
	moves_ok:     bool,
	all:          bool,
	splats:       []Splat_Out,
}

@(private = "file")
sh_check_destroy :: proc(shc: ^Sh_Check) {
	delete(shc.after)
	{delete(shc.splats); delete(shc.culls); delete(shc.grads); delete(shc.sh_grads)}
	delete(shc.bl)
	delete(shc.rest)
	sh_destroy(&shc.s)
	delete(shc.params)
	project_destroy(&shc.tp)
}

// check sh (0059): the SH kernels against cpu/sh_train.odin on the capture's
// first splats from cam (perspective): the colour (degree 3) and both
// gradients in f64; Adam at degree 2 (the coefficients above it unchanged,
// the culled unchanged, the rest one step as cpu's); a refine's copies (the
// coefficients copied, the moments cleared at both ends).
sh_check :: proc(g: ^gpu.Device, cloud: []cpu.Packed_Splat, cam: cpu.Project_Camera) -> bool {
	shc_state := Sh_Check{g = g, cam = cam}
	shc := &shc_state
	defer sh_check_destroy(shc)
	N :: 20000
	shc.n = min(N, len(cloud))
	okp: bool
	shc.tp, okp = project_init(shc.g, u32(shc.n))
	if !okp do return false
	shc.params = make([]Splat_32, shc.n)
	for i in 0 ..< shc.n do shc.params[i] = splat_32(cpu.train_splat_from_packed(cloud[i]))
	// 0072: Brush's colour is free: every fifth base colour a little under
	// 0, where the projection's draw clamp stops its gradient but base + SH
	// can still be over 0 and pass it
	for i := 0; i < shc.n; i += 5 do shc.params[i].colour = {-0.05, -0.05, -0.05}
	wgpu.QueueWriteBuffer(shc.g.queue, shc.tp.params, 0, raw_data(shc.params), uint(shc.n * 64))
	project_set_camera(shc.g, &shc.tp, shc.cam)
	oks: bool
	shc.s, oks = sh_init(shc.g, &shc.tp, 3)
	if !oks do return false
	shc.rest = make([]f32, shc.n * SH_CHECK_FL)
	state := u64(59)
	rnd :: proc(state: ^u64) -> f32 {
		state^ = state^ * 6364136223846793005 + 1442695040888963407
		return f32(state^ >> 40) / f32(1 << 24) * 2 - 1
	}
	for &r in shc.rest do r = 0.15 * rnd(&state)
	shc.bl = make([]f32, shc.n * GRAD_FLOATS)
	for &b in shc.bl do b = rnd(&state)
	wgpu.QueueWriteBuffer(shc.g.queue, shc.s.sh, 0, raw_data(shc.rest), uint(len(shc.rest) * 4))
	wgpu.QueueWriteBuffer(shc.g.queue, shc.tp.blend_grads, 0, raw_data(shc.bl), uint(len(shc.bl) * 4))
	shc.adam = cpu.adam_default(1)
	sh_set_step(shc.g, &shc.s, u32(shc.n), 3, SH_CHECK_LR, shc.adam, 1, true)

	sh_check_gradients(shc) or_return
	sh_check_adam(shc) or_return
	sh_check_moves(shc) or_return
	sh_check_adam_mini(shc) or_return
	return shc.all
}

// The colour at degree 3 and both gradients against cpu/sh_train.odin.
@(private = "file")
sh_check_gradients :: proc(shc: ^Sh_Check) -> bool {
	// project + forward, back + sh back
	shc.enc = wgpu.DeviceCreateCommandEncoder(shc.g.device, nil)
	nx, ny := gpu.dispatch_2d(u32(shc.n), 256)
	pass := wgpu.CommandEncoderBeginComputePass(shc.enc, &{label = "check sh"})
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, shc.tp.group)
	wgpu.ComputePassEncoderSetPipeline(pass, shc.tp.project)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
	sh_encode_forward(&shc.s, pass)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, shc.tp.group)
	wgpu.ComputePassEncoderSetPipeline(pass, shc.tp.back)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
	sh_encode_back(&shc.s, pass)
	wgpu.ComputePassEncoderEnd(pass)
	wgpu.ComputePassEncoderRelease(pass)
	gpu.submit_wait(shc.g, shc.enc)
	#assert(size_of(Splat_Out) == SPLAT_BYTES)
	shc.splats = sh_check_read(shc.g, shc.tp.splats, u64(shc.n) * SPLAT_BYTES, Splat_Out, shc.n)
	shc.culls = sh_check_read(shc.g, shc.tp.culls, u64(shc.n) * 4, u32, shc.n)
	shc.grads = sh_check_read(shc.g, shc.tp.grads, u64(shc.n) * 64, Splat_32, shc.n)
	shc.sh_grads = sh_check_read(shc.g, shc.s.grads, sh_bytes(u32(shc.n)), f32, shc.n * SH_CHECK_FL)
	if shc.splats == nil || shc.culls == nil || shc.grads == nil || shc.sh_grads == nil do return false

	eye := cpu.camera_eye(shc.cam.view)
	shc.visible, shc.clamped = 0, 0
	shc.culled_bad = 0
	r64: [SH_CHECK_FL]f64
	for i in 0 ..< shc.n {
		if shc.culls[i] != 0 {
			for j in 0 ..< SH_CHECK_FL do if shc.sh_grads[i * SH_CHECK_FL + j] != 0 do shc.culled_bad += 1
			continue
		}
		shc.visible += 1
		p := shc.params[i]
		for j in 0 ..< SH_CHECK_FL do r64[j] = f64(shc.rest[i * SH_CHECK_FL + j])
		d := cpu.sh_dir({f64(p.pos.x), f64(p.pos.y), f64(p.pos.z)}, eye)
		rgb, mask := cpu.sh_train_colour({f64(p.colour.x), f64(p.colour.y), f64(p.colour.z)}, r64[:], d, 3)
		if mask != {1, 1, 1} do shc.clamped += 1
		b := i * GRAD_FLOATS
		gcol := [3]f64{f64(shc.bl[b + 5]), f64(shc.bl[b + 6]), f64(shc.bl[b + 7])}
		gbase, grest := cpu.sh_train_backward(gcol, mask, d, 3)
		for c in 0 ..< 3 {
			shc.col_err = max(shc.col_err, abs(f64(shc.splats[i].colour[c]) - rgb[c]))
			shc.gb_err = max(shc.gb_err, abs(f64(shc.grads[i].colour[c]) - gbase[c]))
		}
		for j in 0 ..< SH_CHECK_FL {
			shc.gr_err = max(shc.gr_err, abs(f64(shc.sh_grads[i * SH_CHECK_FL + j]) - grest[j]))
			shc.gr_most = max(shc.gr_most, abs(grest[j]))
		}
	}
	shc.fwd_ok = shc.visible > shc.n / 20 && shc.visible < shc.n && shc.col_err < 2e-5 && shc.gb_err < 1e-6 && shc.gr_err < 1e-5 * max(shc.gr_most, 1) && shc.culled_bad == 0
	return true
}

// One Adam step at degree 2 against the CPU's.
@(private = "file")
sh_check_adam :: proc(shc: ^Sh_Check) -> bool {
	// Adam at degree 2 (8 coefficients a channel), one step
	sh_set_step(shc.g, &shc.s, u32(shc.n), 2, SH_CHECK_LR, shc.adam, 1, true)
	shc.enc = wgpu.DeviceCreateCommandEncoder(shc.g.device, nil)
	sh_encode_adam(&shc.s, shc.enc)
	gpu.submit_wait(shc.g, shc.enc)
	shc.after = sh_check_read(shc.g, shc.s.sh, sh_bytes(u32(shc.n)), f32, shc.n * SH_CHECK_FL)
	if shc.after == nil do return false
	shc.above_moved, shc.culled_moved, shc.moved = 0, 0, 0
	for i in 0 ..< shc.n do for j in 0 ..< SH_CHECK_FL {
		a, r := shc.after[i * SH_CHECK_FL + j], shc.rest[i * SH_CHECK_FL + j]
		if shc.culls[i] != 0 || j >= 3 * 8 {
			if a != r {
				if shc.culls[i] != 0 do shc.culled_moved += 1
				else do shc.above_moved += 1
			}
			continue
		}
		g0 := f64(shc.sh_grads[i * SH_CHECK_FL + j])
		bc1, bc2 := 1 - shc.adam.beta1, 1 - shc.adam.beta2
		mj, vj := (1 - shc.adam.beta1) * g0, (1 - shc.adam.beta2) * g0 * g0
		want := f64(r) - SH_CHECK_LR * (mj / bc1) / (math.sqrt(vj / bc2) + shc.adam.eps)
		shc.adam_err = max(shc.adam_err, abs(f64(a) - want))
		if a != r do shc.moved += 1
	}
	shc.adam_ok = shc.adam_err < 2e-6 && shc.above_moved == 0 && shc.culled_moved == 0 && shc.moved > 0
	return true
}

// A refine's copies of the coefficients, in two phases.
@(private = "file")
sh_check_moves :: proc(shc: ^Sh_Check) -> bool {
	// moves: 8 copies in phase 1, 4 in phase 2 (from slots phase 1 wrote)
	rm: cpu.Refine_Moves
	defer cpu.refine_moves_destroy(&rm)
	for k in 0 ..< 8 do append(&rm.phase[0], [2]i32{i32(k), i32(shc.n / 2 + k)})
	for k in 0 ..< 4 do append(&rm.phase[1], [2]i32{i32(shc.n / 2 + k), i32(shc.n - 1 - k)})
	sh_apply_moves(shc.g, &shc.s, &rm, u32(shc.n))
	sh2 := sh_check_read(shc.g, shc.s.sh, sh_bytes(u32(shc.n)), f32, shc.n * SH_CHECK_FL)
	m2 := sh_check_read(shc.g, shc.s.m, sh_bytes(u32(shc.n)), f32, shc.n * SH_CHECK_FL)
	defer {delete(sh2); delete(m2)}
	if sh2 == nil || m2 == nil do return false
	shc.move_bad = 0
	for k in 0 ..< 8 {
		if !slice.equal(sh2[(shc.n / 2 + k) * SH_CHECK_FL:][:SH_CHECK_FL], shc.after[k * SH_CHECK_FL:][:SH_CHECK_FL]) do shc.move_bad += 1
		for j in 0 ..< SH_CHECK_FL do if m2[k * SH_CHECK_FL + j] != 0 || m2[(shc.n / 2 + k) * SH_CHECK_FL + j] != 0 do shc.move_bad += 1
	}
	for k in 0 ..< 4 do if !slice.equal(sh2[(shc.n - 1 - k) * SH_CHECK_FL:][:SH_CHECK_FL], shc.after[k * SH_CHECK_FL:][:SH_CHECK_FL]) do shc.move_bad += 1
	shc.moves_ok = shc.move_bad == 0
	return true
}

// Brush's Adam-mini at degree 2 against cpu.brush_sh_adam_mini.
@(private = "file")
sh_check_adam_mini :: proc(shc: ^Sh_Check) -> bool {
	// 0065: Adam-mini at degree 2 (a row of 3 + 24), two steps from zero
	// moments with the same gradients, every splat (Brush's dense Adam),
	// against cpu.brush_sh_adam_mini: the base colour, the bands, the shared v
	// and the bands above the degree untouched
	mini_err, mini_v_err: f64
	mini_above, mini_moved := 0, 0
	{
		MLR_DC :: 1e-2
		MLR_REST :: 1e-3
		size := sh_bytes(u32(shc.n))
		enc2 := wgpu.DeviceCreateCommandEncoder(shc.g.device, nil)
		wgpu.CommandEncoderClearBuffer(enc2, shc.s.m, 0, size)
		wgpu.CommandEncoderClearBuffer(enc2, shc.s.v, 0, size)
		gpu.submit_wait(shc.g, enc2)
		sh0 := sh_check_read(shc.g, shc.s.sh, size, f32, shc.n * SH_CHECK_FL)
		p0 := sh_check_read(shc.g, shc.tp.params, u64(shc.n) * 64, Splat_32, shc.n)
		defer {delete(sh0); delete(p0)}
		if sh0 == nil || p0 == nil do return false
		sh_set_mini(&shc.s, MLR_DC)
		for t in 1 ..= 2 {
			sh_set_step(shc.g, &shc.s, u32(shc.n), 2, MLR_REST, shc.adam, t, false)
			enc2 = wgpu.DeviceCreateCommandEncoder(shc.g.device, nil)
			sh_encode_adam(&shc.s, enc2)
			gpu.submit_wait(shc.g, enc2)
		}
		shc.s.mini = false
		sh1 := sh_check_read(shc.g, shc.s.sh, size, f32, shc.n * SH_CHECK_FL)
		p1 := sh_check_read(shc.g, shc.tp.params, u64(shc.n) * 64, Splat_32, shc.n)
		v1 := sh_check_read(shc.g, shc.s.v, size, f32, shc.n * SH_CHECK_FL)
		defer {delete(sh1); delete(p1); delete(v1)}
		if sh1 == nil || p1 == nil || v1 == nil do return false
		R :: 3 * 8
		for i in 0 ..< shc.n {
			base := [3]f64{f64(p0[i].colour.x), f64(p0[i].colour.y), f64(p0[i].colour.z)}
			gb := [3]f64{f64(shc.grads[i].colour.x), f64(shc.grads[i].colour.y), f64(shc.grads[i].colour.z)}
			rest64, mr, gr: [R]f64
			for j in 0 ..< R {
				rest64[j] = f64(sh0[i * SH_CHECK_FL + j])
				gr[j] = f64(shc.sh_grads[i * SH_CHECK_FL + j])
			}
			mb: [3]f64
			vr: f64
			for t in 1 ..= 2 do cpu.brush_sh_adam_mini(&base, &mb, gb, rest64[:], mr[:], gr[:], &vr, MLR_DC, MLR_REST, shc.adam, t)
			for c in 0 ..< 3 do mini_err = max(mini_err, abs(f64(p1[i].colour[c]) - base[c]))
			for j in 0 ..< R do mini_err = max(mini_err, abs(f64(sh1[i * SH_CHECK_FL + j]) - rest64[j]))
			for j in R ..< SH_CHECK_FL do if sh1[i * SH_CHECK_FL + j] != sh0[i * SH_CHECK_FL + j] do mini_above += 1
			mini_v_err = max(mini_v_err, abs(f64(v1[i * SH_CHECK_FL]) - vr) / max(vr, 1e-30))
			if p1[i].colour != p0[i].colour do mini_moved += 1
		}
	}
	mini_ok := mini_err < 2e-6 && mini_v_err < 1e-4 && mini_above == 0 && mini_moved > 0

	shc.all = shc.fwd_ok && shc.adam_ok && shc.moves_ok && mini_ok
	check.headline(
		"check sh       %s  |  %d of %d splats visible, %d clamped  |  colour max %.1e, d base %.1e, d SH %.1e (of %.1e), culled with a gradient %d  |  adam (degree 2) %.1e, above the degree moved %d, culled moved %d, moved %d  |  moves %s  |  adam-mini (degree 2, 2 steps) %.1e, v %.1e, above the degree moved %d, base colours moved %d",
		"ok" if shc.all else "MISMATCH", shc.visible, shc.n, shc.clamped, shc.col_err, shc.gb_err, shc.gr_err, shc.gr_most, shc.culled_bad, shc.adam_err, shc.above_moved, shc.culled_moved, shc.moved, "ok" if shc.moves_ok else fmt.tprintf("%d off", shc.move_bad),
		mini_err, mini_v_err, mini_above, mini_moved,
	)
	return true
}

@(private = "file")
SH_CHECK_FL :: cpu.SH_TRAIN_FLOATS

@(private = "file")
SH_CHECK_LR :: 1e-3

@(private = "file")
sh_check_read :: proc(g: ^gpu.Device, b: wgpu.Buffer, size: u64, $T: typeid, count: int) -> []T {
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "check sh readback", usage = {.MapRead, .CopyDst}, size = size})
	defer gpu.release_buffer(rb)
	e := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	wgpu.CommandEncoderCopyBufferToBuffer(e, b, 0, rb, 0, size)
	gpu.submit_wait(g, e)
	if !gpu.map_wait(g, rb, size) do return nil
	out := slice.clone(wgpu.BufferGetConstMappedRangeSlice(rb, 0, uint(count), T))
	wgpu.BufferUnmap(rb)
	return out
}

@(private = "file")
Splat_Out :: struct {
	centre:          [2]f32,
	opacity, radius: f32,
	conic, colour:   [4]f32,
}
