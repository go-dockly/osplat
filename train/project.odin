package train

// Training's projection on the GPU: next step 2, stage 3b. One thread per
// splat, in f32, cpu/train_project.odin's maths:
//   project   Train_Splat (position, log scale, quaternion of any length,
//             opacity logit, colour) to the float splat the training blend
//             draws (train/blend.odin's Splat), and a cull code per splat
//             (cpu.Cull); a culled splat gets radius and opacity 0
//   back      the blend's nine gradients of each splat (centre, conic,
//             colour, opacity: train/blend.odin's grads) to its fourteen
//             (Train_Grad), recomputing the forward's intermediates
// Indexed by splat, not compacted as the viewer's project pass is: stage 3c
// chains these with the depth sort, the binning and the blend.
//
// --check (project_check) runs both on the loaded cloud for the check
// cameras, with fixed random blend gradients, against cpu.project_train and
// cpu.project_train_backward in f64.

import "core:fmt"
import "core:math"
import "core:math/rand"

import "vendor:wgpu"

import "../cpu"
import "../check"
import "../../owgpu/gpu"

PROJ_WGSL :: `
// cpu.Train_Splat in f32, and Train_Grad in the same layout
struct Train_Splat {
	pos: vec3<f32>,
	opacity_logit: f32,
	log_scale: vec3<f32>,
	floor: f32,           // 0067: Brush's 3D filter, a scale floor (cpu/brush_floor.odin); 0: none
	rot: vec4<f32>,       // x, y, z, w; any length but zero
	colour: vec3<f32>,
	_b: f32,
}

// train/blend.odin's Splat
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
	near: f32, // the depth key's planes (train/step.odin)
	far: f32,
	_c: u32,
}

@group(0) @binding(0) var<uniform> C: Camera;
@group(0) @binding(1) var<storage, read> params: array<Train_Splat>;
@group(0) @binding(2) var<storage, read_write> splats: array<Splat>;
@group(0) @binding(3) var<storage, read_write> culls: array<u32>;
@group(0) @binding(4) var<storage, read> blend_grads: array<f32>; // 9 per splat
@group(0) @binding(5) var<storage, read_write> grads: array<Train_Splat>;

// cpu.quat_mat, rows as there; WGSL builds by columns
fn quat_mat(q: vec4<f32>) -> mat3x3<f32> {
	let x = q.x; let y = q.y; let z = q.z; let w = q.w;
	return transpose(mat3x3<f32>(
		vec3<f32>(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)),
		vec3<f32>(2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)),
		vec3<f32>(2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)),
	));
}

// project_train_full's intermediates
struct Proj {
	cull: u32,
	q: vec4<f32>,
	q_len: f32,
	R: mat3x3<f32>,
	M: mat3x3<f32>,
	W: mat3x3<f32>,
	Sv: mat3x3<f32>,
	s: vec3<f32>,
	t: vec4<f32>,
	clip: vec4<f32>,
	J: mat3x2<f32>, // 2 rows, 3 columns
	fx: f32,
	fy: f32,
	c: vec3<f32>,   // c00, c01, c11
	det: f32,
	det_clamped: bool,
	// 0067: the floor's factor Π s / s', (s / s')², and whether its opacity is unclamped
	coef: f32,
	ratio_sq: vec3<f32>,
	opac_open: bool,
	// 0076: Brush's Jacobian clamp (cpu.jacobian_clamp): u = tx/tz, v = ty/tz as J takes them
	u: f32,
	v: f32,
	u_clamped: bool,
	v_clamped: bool,
	out: Splat,
}

const JACOBIAN_CLAMP_MARGIN: f32 = 0.15;

// cpu.Cull
const VISIBLE: u32 = 0u;
const BEHIND: u32 = 1u;
const NEAR_FAR: u32 = 2u;
const OFF_SCREEN: u32 = 3u;

fn project_full(sp: Train_Splat) -> Proj {
	var k: Proj;
	k.t = C.view * vec4<f32>(sp.pos, 1.0);
	k.clip = C.proj * k.t;
	if (k.t.z >= -1e-4 || k.clip.w <= 0.0) { k.cull = BEHIND; return k; }
	let depth = k.clip.z / k.clip.w;
	if (depth < 0.0 || depth > 1.0) { k.cull = NEAR_FAR; return k; }

	k.q_len = length(sp.rot);
	k.q = sp.rot / k.q_len;
	k.R = quat_mat(k.q);
	k.s = exp(sp.log_scale);
	var opacity = 1.0 / (1.0 + exp(-sp.opacity_logit));
	k.coef = 1.0;
	k.ratio_sq = vec3<f32>(1.0);
	k.opac_open = true;
	if (sp.floor > 0.0) {
		// cpu.project_train's floor: s' = sqrt(s² + f²), opacity Π s / s', clamped
		let sf = sqrt(k.s * k.s + vec3<f32>(sp.floor * sp.floor));
		let r = k.s / sf;
		k.s = sf;
		k.coef = r.x * r.y * r.z;
		k.ratio_sq = r * r;
		let o = opacity * k.coef;
		k.opac_open = o > 1e-6 && o < 1.0 - 1e-6;
		opacity = clamp(o, 1e-6, 1.0 - 1e-6);
	}
	k.M = mat3x3<f32>(k.R[0] * k.s.x, k.R[1] * k.s.y, k.R[2] * k.s.z); // column j times s_j
	let sigma = k.M * transpose(k.M);
	k.W = mat3x3<f32>(C.view[0].xyz, C.view[1].xyz, C.view[2].xyz);
	k.Sv = k.W * sigma * transpose(k.W);

	k.fx = C.proj[0][0] * C.screen.x * 0.5;
	k.fy = C.proj[1][1] * C.screen.y * 0.5;
	if (C.ortho != 0u) {
		k.J = mat3x2<f32>(vec2<f32>(k.fx, 0.0), vec2<f32>(0.0, k.fy), vec2<f32>(0.0, 0.0));
	} else {
		let tz = k.t.z;
		// 0076: cpu.jacobian_clamp; cx and cy from the projection's third column
		let W = C.screen.x; let H = C.screen.y; let m = JACOBIAN_CLAMP_MARGIN;
		let cx = (1.0 - C.proj[2][0]) * W * 0.5;
		let cy = (C.proj[2][1] + 1.0) * H * 0.5;
		let u_lo = (cx - (1.0 + m) * W) / k.fx; let u_hi = (cx + m * W) / k.fx;
		let v_lo = (-m * H - cy) / k.fy;        let v_hi = ((1.0 + m) * H - cy) / k.fy;
		let u = k.t.x / tz; let v = k.t.y / tz;
		k.u_clamped = u < u_lo || u > u_hi;
		k.v_clamped = v < v_lo || v > v_hi;
		k.u = clamp(u, u_lo, u_hi);
		k.v = clamp(v, v_lo, v_hi);
		k.J = mat3x2<f32>(vec2<f32>(k.fx / tz, 0.0), vec2<f32>(0.0, k.fy / tz), vec2<f32>(-k.fx * k.u / tz, -k.fy * k.v / tz));
	}
	let cov = k.J * k.Sv * transpose(k.J);
	k.c = vec3<f32>(cov[0][0] + 0.3, cov[1][0], cov[1][1] + 0.3);
	k.det = k.c.x * k.c.z - k.c.y * k.c.y;
	if (k.det < 1e-6) {
		k.det = 1e-6;
		k.det_clamped = true;
	}
	k.out.conic = vec4<f32>(k.c.z / k.det, -k.c.y / k.det, k.c.x / k.det, 0.0);
	// cpu.footprint_brush (0071): where alpha falls to 1/255, no cap
	k.out.radius = 0.0;
	if (opacity * 255.0 > 1.0) { k.out.radius = sqrt(2.0 * log(255.0 * opacity) * max(k.c.x, k.c.z)); }

	let ndc = k.clip.xy / k.clip.w;
	let half = C.screen * 0.5;
	let px = ndc * half;
	let reach = half * (1.0 + C.margin);
	if (abs(px.x) - k.out.radius > reach.x || abs(px.y) - k.out.radius > reach.y) { k.cull = OFF_SCREEN; return k; }

	k.out.centre = vec2<f32>((ndc.x + 1.0) * half.x, (1.0 - ndc.y) * half.y);
	k.out.opacity = opacity;
	k.out.colour = vec4<f32>(max(sp.colour, vec3<f32>(0.0)), abs(k.t.z)); // 0072: Brush's draw clamp at 0
	k.cull = VISIBLE;
	return k;
}

@compute @workgroup_size(256)
fn project(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = gid.x + gid.y * nwg.x * 256u;
	if (i >= C.n) { return; }
	let k = project_full(params[i]);
	var out = k.out;
	if (k.cull != VISIBLE) {
		out = Splat();
	}
	splats[i] = out;
	culls[i] = k.cull;
}

@compute @workgroup_size(256)
fn back(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = gid.x + gid.y * nwg.x * 256u;
	if (i >= C.n) { return; }
	let sp = params[i];
	let k = project_full(sp);
	var out: Train_Splat;
	if (k.cull != VISIBLE) {
		grads[i] = out;
		return;
	}
	let b = i * 9u;
	let g_centre = vec2<f32>(blend_grads[b], blend_grads[b + 1u]);
	let ga = blend_grads[b + 2u];
	let gb = blend_grads[b + 3u];
	let gc = blend_grads[b + 4u];
	out.colour = select(vec3<f32>(0.0), vec3<f32>(blend_grads[b + 5u], blend_grads[b + 6u], blend_grads[b + 7u]), sp.colour >= vec3<f32>(0.0)); // 0072: through the clamp at 0
	// 0067: through the floor's factor; nothing through its clamp
	let g_opacity = select(0.0, blend_grads[b + 8u], k.opac_open);
	let o_raw = 1.0 / (1.0 + exp(-sp.opacity_logit));
	out.opacity_logit = g_opacity * k.coef * o_raw * (1.0 - o_raw);

	// conic = (c11, -c01, c00) / det
	let D = k.det;
	var gc00 = gc / D;
	var gc01 = -gb / D;
	var gc11 = ga / D;
	if (!k.det_clamped) {
		let gdet = -(ga * k.c.z - gb * k.c.y + gc * k.c.x) / (D * D);
		gc00 += gdet * k.c.z;
		gc11 += gdet * k.c.x;
		gc01 += gdet * -2.0 * k.c.y;
	}
	// cov = J Sv Jᵀ; c01 stands for both off-diagonal entries
	let G2 = mat2x2<f32>(vec2<f32>(gc00, 0.5 * gc01), vec2<f32>(0.5 * gc01, gc11));
	let gSv = transpose(k.J) * G2 * k.J;
	let gJ = 2.0 * G2 * k.J * k.Sv; // gJ[column][row]

	// centre = ((x/w + 1) w_px/2, (1 - y/w) h_px/2), clip = P t
	let hw = 0.5 * C.screen.x;
	let hh = 0.5 * C.screen.y;
	let cw = k.clip.w;
	let gclip = vec4<f32>(g_centre.x * hw / cw, -g_centre.y * hh / cw, 0.0, -(g_centre.x * hw * k.clip.x - g_centre.y * hh * k.clip.y) / (cw * cw));
	var gt = transpose(C.proj) * gclip;
	if (C.ortho == 0u) {
		let tz = k.t.z;
		// 0076: as cpu.project_train_backward, nothing through a clamped u or v
		if (!k.u_clamped) { gt.x += gJ[2][0] * -k.fx / (tz * tz); }
		if (!k.v_clamped) { gt.y += gJ[2][1] * -k.fy / (tz * tz); }
		let du = select(2.0, 1.0, k.u_clamped);
		let dv = select(2.0, 1.0, k.v_clamped);
		gt.z += gJ[0][0] * -k.fx / (tz * tz) + gJ[2][0] * du * k.fx * k.u / (tz * tz);
		gt.z += gJ[1][1] * -k.fy / (tz * tz) + gJ[2][1] * dv * k.fy * k.v / (tz * tz);
	}
	out.pos = (transpose(C.view) * gt).xyz;

	// Σv = W Σ Wᵀ, Σ = M Mᵀ, M = R S
	let gSigma = transpose(k.W) * gSv * k.W;
	let gM = 2.0 * gSigma * k.M;
	let gR = mat3x3<f32>(gM[0] * k.s.x, gM[1] * k.s.y, gM[2] * k.s.z);
	out.log_scale = vec3<f32>(dot(gM[0], k.R[0]) * k.s.x, dot(gM[1], k.R[1]) * k.s.y, dot(gM[2], k.R[2]) * k.s.z);
	if (sp.floor > 0.0) {
		// 0067: through s' = sqrt(s² + f²) and the opacity's Π s / s'
		out.log_scale = out.log_scale * k.ratio_sq + g_opacity * k.out.opacity * (vec3<f32>(1.0) - k.ratio_sq);
	}

	// R = quat_mat(q̂); r(i, j) is row i, column j: gR[j][i]
	let x = k.q.x; let y = k.q.y; let z = k.q.z; let w = k.q.w;
	var gq: vec4<f32>;
	gq.x = 2.0 * (y * gR[1][0] + z * gR[2][0] + y * gR[0][1] - 2.0 * x * gR[1][1] - w * gR[2][1] + z * gR[0][2] + w * gR[1][2] - 2.0 * x * gR[2][2]);
	gq.y = 2.0 * (-2.0 * y * gR[0][0] + x * gR[1][0] + w * gR[2][0] + x * gR[0][1] + z * gR[2][1] - w * gR[0][2] + z * gR[1][2] - 2.0 * y * gR[2][2]);
	gq.z = 2.0 * (-2.0 * z * gR[0][0] - w * gR[1][0] + x * gR[2][0] + w * gR[0][1] - 2.0 * z * gR[1][1] + y * gR[2][1] + x * gR[0][2] + y * gR[1][2]);
	gq.w = 2.0 * (-z * gR[1][0] + y * gR[2][0] + z * gR[0][1] - x * gR[2][1] - y * gR[0][2] + x * gR[1][2]);
	// q̂ = q / |q|
	out.rot = (gq - dot(gq, k.q) * k.q) / k.q_len;
	grads[i] = out;
}
`

// cpu.Train_Splat in f32: position and opacity logit, log scale, rotation,
// colour (64 bytes); Train_Grad the same.
Splat_32 :: struct {
	pos:           [3]f32,
	opacity_logit: f32,
	log_scale:     [3]f32,
	floor:         f32, // 0067: Brush's 3D filter, a scale floor (cpu/brush_floor.odin, cpu.R_FLOOR); 0: none
	rot:           [4]f32,
	colour:        [3]f32,
	_b:            f32,
}
#assert(size_of(Splat_32) == 64)

splat_32 :: proc(s: cpu.Train_Splat) -> Splat_32 {
	return {
		pos           = {f32(s.pos.x), f32(s.pos.y), f32(s.pos.z)},
		opacity_logit = f32(s.opacity_logit),
		log_scale     = {f32(s.log_scale.x), f32(s.log_scale.y), f32(s.log_scale.z)},
		rot           = {f32(s.rot[0]), f32(s.rot[1]), f32(s.rot[2]), f32(s.rot[3])},
		colour        = {f32(s.colour.x), f32(s.colour.y), f32(s.colour.z)},
	}
}

splat_64 :: proc(s: Splat_32) -> cpu.Train_Splat {
	return {
		pos           = {f64(s.pos.x), f64(s.pos.y), f64(s.pos.z)},
		opacity_logit = f64(s.opacity_logit),
		log_scale     = {f64(s.log_scale.x), f64(s.log_scale.y), f64(s.log_scale.z)},
		rot           = {f64(s.rot[0]), f64(s.rot[1]), f64(s.rot[2]), f64(s.rot[3])},
		colour        = {f64(s.colour.x), f64(s.colour.y), f64(s.colour.z)},
	}
}

Camera :: struct {
	view, proj: cpu.Mat4,
	screen:     [2]f32,
	ortho:      u32,
	margin:     f32,
	n:          u32,
	near, far:  f32, // the depth key's planes (train/step.odin)
	_pad:       u32,
}
#assert(size_of(Camera) == 160)

Project :: struct {
	n:           u32,         // the buffers' splats
	live:        u32,         // those drawn and trained: the first live (n unless training refines, cpu/mcmc.odin)
	camera:      wgpu.Buffer,
	params:      wgpu.Buffer, // Splat_32 per splat
	splats:      wgpu.Buffer, // train/blend.odin's Splat per splat
	culls:       wgpu.Buffer,
	blend_grads: wgpu.Buffer, // 9 per splat
	grads:       wgpu.Buffer, // Splat_32 per splat
	module:      wgpu.ShaderModule,
	bgl:         wgpu.BindGroupLayout,
	pl:          wgpu.PipelineLayout,
	project, back: wgpu.ComputePipeline,
	group:       wgpu.BindGroup,
}

project_init :: proc(g: ^gpu.Device, n: u32) -> (tp: Project, ok: bool) {
	tp.n = n
	tp.live = n
	nn := u64(n)
	tp.camera = wgpu.DeviceCreateBuffer(g.device, &{label = "train camera", usage = {.Uniform, .CopyDst}, size = size_of(Camera)})
	tp.params = wgpu.DeviceCreateBuffer(g.device, &{label = "train parameters", usage = {.Storage, .CopyDst, .CopySrc}, size = nn * 64})
	tp.splats = wgpu.DeviceCreateBuffer(g.device, &{label = "train projected", usage = {.Storage, .CopySrc}, size = nn * SPLAT_BYTES})
	tp.culls = wgpu.DeviceCreateBuffer(g.device, &{label = "train culls", usage = {.Storage, .CopySrc}, size = nn * 4})
	tp.blend_grads = wgpu.DeviceCreateBuffer(g.device, &{label = "train blend gradients", usage = {.Storage, .CopyDst, .CopySrc}, size = nn * GRAD_FLOATS * 4})
	tp.grads = wgpu.DeviceCreateBuffer(g.device, &{label = "train parameter gradients", usage = {.Storage, .CopySrc, .CopyDst}, size = nn * 64})  // CopyDst: check fit writes a NaN in (0057)
	tp.module = wgpu.DeviceCreateShaderModule(g.device, &{label = "train_proj.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = PROJ_WGSL}})
	buf :: proc(binding: u32, kind: wgpu.BufferBindingType) -> wgpu.BindGroupLayoutEntry {
		return {binding = binding, visibility = {.Compute}, buffer = {type = kind}}
	}
	entries := [6]wgpu.BindGroupLayoutEntry{buf(0, .Uniform), buf(1, .ReadOnlyStorage), buf(2, .Storage), buf(3, .Storage), buf(4, .ReadOnlyStorage), buf(5, .Storage)}
	tp.bgl = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "train project", entryCount = len(entries), entries = &entries[0]})
	tp.pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "train project", bindGroupLayoutCount = 1, bindGroupLayouts = &tp.bgl})
	tp.project = wgpu.DeviceCreateComputePipeline(g.device, &{label = "train project", layout = tp.pl, compute = {module = tp.module, entryPoint = "project"}})
	tp.back = wgpu.DeviceCreateComputePipeline(g.device, &{label = "train project back", layout = tp.pl, compute = {module = tp.module, entryPoint = "back"}})
	if tp.project == nil || tp.back == nil {
		fmt.eprintln("train project: no pipeline (the error is printed above)")
		return tp, false
	}
	e := [6]wgpu.BindGroupEntry{
		{binding = 0, buffer = tp.camera, size = size_of(Camera)},
		{binding = 1, buffer = tp.params, size = nn * 64},
		{binding = 2, buffer = tp.splats, size = nn * SPLAT_BYTES},
		{binding = 3, buffer = tp.culls, size = nn * 4},
		{binding = 4, buffer = tp.blend_grads, size = nn * GRAD_FLOATS * 4},
		{binding = 5, buffer = tp.grads, size = nn * 64},
	}
	tp.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "train project", layout = tp.bgl, entryCount = len(e), entries = &e[0]})
	return tp, true
}

project_set_camera :: proc(g: ^gpu.Device, tp: ^Project, cam: cpu.Project_Camera) {
	c := Camera{view = cam.view, proj = cam.proj, screen = cam.screen, ortho = u32(cam.ortho), margin = cam.margin, n = tp.live, near = cam.near, far = cam.far}
	wgpu.QueueWriteBuffer(g.queue, tp.camera, 0, &c, size_of(c))
}

// back: also the gradients, from what tp.blend_grads holds.
project_encode :: proc(tp: ^Project, enc: wgpu.CommandEncoder, back: bool) {
	pass := wgpu.CommandEncoderBeginComputePass(enc, &{label = "train project"})
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, tp.group)
	x, y := gpu.dispatch_2d(tp.n, 256)
	wgpu.ComputePassEncoderSetPipeline(pass, tp.project)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, x, y, 1)
	if back {
		wgpu.ComputePassEncoderSetPipeline(pass, tp.back)
		wgpu.ComputePassEncoderDispatchWorkgroups(pass, x, y, 1)
	}
	wgpu.ComputePassEncoderEnd(pass)
	wgpu.ComputePassEncoderRelease(pass)
}

project_destroy :: proc(tp: ^Project) {
	if tp.group != nil do wgpu.BindGroupRelease(tp.group)
	for pp in ([]wgpu.ComputePipeline{tp.project, tp.back}) do if pp != nil do wgpu.ComputePipelineRelease(pp)
	if tp.pl != nil do wgpu.PipelineLayoutRelease(tp.pl)
	if tp.bgl != nil do wgpu.BindGroupLayoutRelease(tp.bgl)
	if tp.module != nil do wgpu.ShaderModuleRelease(tp.module)
	for b in ([]wgpu.Buffer{tp.camera, tp.params, tp.splats, tp.culls, tp.blend_grads, tp.grads}) do gpu.release_buffer(b)
	tp^ = {}
}

// Training's splats for the checks: every step-th of the cloud, as
// cpu.train_splat_from_packed makes them, with quaternions of length 0.5 to
// 1.5 (the normalisation's gradient) and one axis of every other splat 55
// times shorter (the synthetic scene has no thin splats, a real capture many).
check_splats :: proc(cloud: []cpu.Packed_Splat, step: int, allocator := context.allocator) -> []Splat_32 {
	n := (len(cloud) + step - 1) / step
	params := make([]Splat_32, n, allocator)
	for i in 0 ..< n {
		s := cpu.train_splat_from_packed(cloud[i * step])
		s.rot *= 0.5 + 0.5 * f64(i % 3)
		if i % 2 == 0 do s.log_scale[i % 3] -= 4
		// 0072: Brush's colour is free; a channel under 0 draws 0 and passes
		// no gradient
		if i % 7 == 3 do s.colour[i % 3] = -0.1
		params[i] = splat_32(s)
	}
	return params
}

// Splats the check takes from the cloud, every k-th: enough to cover every
// kind of splat, few enough for the CPU's f64.
PROJECT_CHECK_MAX :: 500_000

// Tolerances: f32 on the GPU, f64 on the CPU. A conic is compared through
// the covariance it inverts (a thin splat's conic is ill-conditioned). The
// gradients are judged per splat as vectors: position, shape, opacity,
// colour. Shape is the log scale and the rotation together (the rotation
// times |q|, so both are per unit of relative change): both come from the
// same covariance gradient, and their f32 error follows its size, not each
// component's. A thin splat's long-axis log scale can be a small difference
// of large terms, a few 1e-5 off in f32 next to rotation gradients of 10.
PROJECT_TOLERANCE :: 1e-3  // centre in px, covariance and radius relative
PROJECT_GRAD_TOLERANCE :: 1e-2
PROJECT_BAD_SHARE :: 2e-3
REFINE_TOLERANCE :: 1e-2 // 0062: the refine weight and the extent, relative (f32 projection against f64)
REFINE_MAX_SLACK :: 1e-3 // 0062: the record's max of two equal steps over the second's (the atomics' order)

// What project_check's cameras share: the splats, the pass, the readback.
@(private = "file")
Project_Check :: struct {
	g:          ^gpu.Device,
	names:      []string,
	step:       int,
	params:     []Splat_32,
	n:          int,
	tag:        string,
	blend:      []f32,
	tp:         Project,
	nn:         u64,
	off_splats: u64,
	off_culls:  u64,
	off_grads:  u64,
	size:       u64,
	rb:         wgpu.Buffer,
	all_ok:     bool,
}

// --check: the training projection and its backward on the cloud's splats
// (as cpu.train_splat_from_packed makes them, with quaternions of length
// 0.5 to 1.5 and every other one made thin) for each camera, the blend's gradients random but fixed,
// against the CPU. floors (0067, `check floor`): every splat with a 3D-filter
// floor of a tenth to three times its smallest axis, every tenth with none.
project_check :: proc(g: ^gpu.Device, cloud: []cpu.Packed_Splat, cams: []cpu.Project_Camera, names: []string, floors := false) -> (all_ok: bool) {
	if len(cloud) == 0 do return true
	step := max(1, (len(cloud) + PROJECT_CHECK_MAX - 1) / PROJECT_CHECK_MAX)
	params := check_splats(cloud, step)
	defer delete(params)
	n := len(params)
	rng := rand.create(41)
	context.random_generator = rand.default_random_generator(&rng)
	tag := "floor    " if floors else "trainproj"
	if floors do for &p, i in params do if i % 10 != 0 {
		p.floor = math.exp(min(p.log_scale.x, p.log_scale.y, p.log_scale.z)) * rand.float32_range(0.1, 3)
	}
	blend := make([]f32, n * GRAD_FLOATS)
	defer delete(blend)
	for &v in blend do v = rand.float32_range(-1, 1)

	tp, ok := project_init(g, u32(n))
	defer project_destroy(&tp)
	if !ok do return false
	wgpu.QueueWriteBuffer(g.queue, tp.params, 0, raw_data(params), uint(n * 64))
	wgpu.QueueWriteBuffer(g.queue, tp.blend_grads, 0, raw_data(blend), uint(n * GRAD_FLOATS * 4))

	nn := u64(n)
	off_splats := u64(0)
	off_culls := off_splats + nn * SPLAT_BYTES
	off_grads := off_culls + nn * 4
	size := off_grads + nn * 64
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "train project readback", usage = {.MapRead, .CopyDst}, size = size})
	defer gpu.release_buffer(rb)

	all_ok = true
	pc := Project_Check{g = g, names = names, step = step, params = params, n = n, tag = tag, blend = blend, tp = tp, nn = nn, off_splats = off_splats, off_culls = off_culls, off_grads = off_grads, size = size, rb = rb, all_ok = all_ok}
	for cam, ci in cams do project_check_camera(&pc, cam, ci) or_return
	all_ok = pc.all_ok
	return
}

// One camera's comparison: what the GPU read back, the CPU's gradients, and
// the tallies the two halves leave the verdict.
@(private = "file")
Camera_Check :: struct {
	pc:            ^Project_Check,
	cam:           cpu.Project_Camera,
	gs:            []Gpu_Splat,
	gcull:         []u32,
	ggrad:         []Splat_32,
	visible:       int,
	cull_differ:   int,
	worst_centre:  f64,
	worst_cov:     f64,
	worst_radius:  f64,
	worst_opacity: f64,
	fwd_over:      int,
	cpu_grads:     []cpu.Train_Splat,
	diff2:         [5]f64,
	ref2:          [5]f64,
	bad:           int,
	bad_by:        [4]int,
}

@(private = "file")
camera_check_destroy :: proc(cmp: ^Camera_Check) {

}

// One camera: the projection and its backward on the GPU against the CPU's;
// its verdict into all_ok, false if a readback failed.
@(private = "file")
project_check_camera :: proc(pc: ^Project_Check, cam: cpu.Project_Camera, ci: int) -> bool {
	cmp_state := Camera_Check{pc = pc, cam = cam}
	cmp := &cmp_state
	defer camera_check_destroy(cmp)
	project_set_camera(cmp.pc.g, &cmp.pc.tp, cmp.cam)
	enc := wgpu.DeviceCreateCommandEncoder(cmp.pc.g.device, nil)
	project_encode(&cmp.pc.tp, enc, back = true)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, cmp.pc.tp.splats, 0, cmp.pc.rb, cmp.pc.off_splats, cmp.pc.nn * SPLAT_BYTES)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, cmp.pc.tp.culls, 0, cmp.pc.rb, cmp.pc.off_culls, cmp.pc.nn * 4)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, cmp.pc.tp.grads, 0, cmp.pc.rb, cmp.pc.off_grads, cmp.pc.nn * 64)
	cmd := wgpu.CommandEncoderFinish(enc, nil)
	wgpu.QueueSubmit(cmp.pc.g.queue, {cmd})
	wgpu.CommandBufferRelease(cmd)
	wgpu.CommandEncoderRelease(enc)
	mapped := false
	wgpu.BufferMapAsync(cmp.pc.rb, {.Read}, 0, uint(cmp.pc.size), {mode = .AllowProcessEvents, callback = proc "c" (status: wgpu.MapAsyncStatus, message: string, ud1, ud2: rawptr) {
		(^bool)(ud1)^ = status == .Success
	}, userdata1 = &mapped})
	wgpu.DevicePoll(cmp.pc.g.device, true)
	wgpu.InstanceProcessEvents(cmp.pc.g.instance)
	if !mapped {
		fmt.eprintln("train project check: readback failed")
		return false
	}
	bytes := wgpu.BufferGetConstMappedRange(cmp.pc.rb, 0, uint(cmp.pc.size))
	#assert(size_of(Gpu_Splat) == SPLAT_BYTES)
	cmp.gs = ([^]Gpu_Splat)(&bytes[cmp.pc.off_splats])[:cmp.pc.n]
	cmp.gcull = ([^]u32)(&bytes[cmp.pc.off_culls])[:cmp.pc.n]
	cmp.ggrad = ([^]Splat_32)(&bytes[cmp.pc.off_grads])[:cmp.pc.n]

	project_check_forward(cmp) or_return
	project_check_backward(cmp) or_return
	wgpu.BufferUnmap(cmp.pc.rb)
	l2: [5]f64
	l2_worst: f64
	for gi in 0 ..< 5 {
		l2[gi] = math.sqrt(cmp.diff2[gi] / max(cmp.ref2[gi], 1e-300))
		l2_worst = max(l2_worst, l2[gi])
	}
	share := f64(max(cmp.visible, 1))
	fwd_ok := cmp.cull_differ * 1000 <= cmp.pc.n && f64(cmp.fwd_over) <= PROJECT_BAD_SHARE * share
	back_ok := f64(cmp.bad) <= PROJECT_BAD_SHARE * share && l2_worst <= 1e-3
	cmp.pc.all_ok &&= fwd_ok && back_ok
	check.line(
		"check %s %-7s %d splats (every %d), %d visible, culls differ %d  |  worst centre %.1e px, covariance %.1e, radius %.1e, opacity %.1e; %d over %.0e  |  %s",
		cmp.pc.tag, cmp.pc.names[ci], cmp.pc.n, cmp.pc.step, cmp.visible, cmp.cull_differ, cmp.worst_centre, cmp.worst_cov, cmp.worst_radius, cmp.worst_opacity, cmp.fwd_over, PROJECT_TOLERANCE, "ok" if fwd_ok else "MISMATCH",
	)
	check.line(
		"check %s %-7s gradients vs cpu.project_train_backward: %d splats (%.3f%%) over %.0e relative (%s %d, %s %d, %s %d, %s %d); L2 error %s %.1e, %s %.1e, %s %.1e, %s %.1e, %s %.1e  |  %s",
		cmp.pc.tag, cmp.pc.names[ci], cmp.bad, 100 * f64(cmp.bad) / share, PROJECT_GRAD_TOLERANCE,
		PROJECT_CHECK_CAMERA_JUDGED_NAMES[0], cmp.bad_by[0], PROJECT_CHECK_CAMERA_JUDGED_NAMES[1], cmp.bad_by[1], PROJECT_CHECK_CAMERA_JUDGED_NAMES[2], cmp.bad_by[2], PROJECT_CHECK_CAMERA_JUDGED_NAMES[3], cmp.bad_by[3],
		PROJECT_CHECK_CAMERA_GROUP_NAMES[0], l2[0], PROJECT_CHECK_CAMERA_GROUP_NAMES[1], l2[1], PROJECT_CHECK_CAMERA_GROUP_NAMES[2], l2[2], PROJECT_CHECK_CAMERA_GROUP_NAMES[3], l2[3], PROJECT_CHECK_CAMERA_GROUP_NAMES[4], l2[4], "ok" if back_ok else "MISMATCH",
	)
	return true
}

// The forward: culls, centres, covariances, radii and opacities against
// cpu.project_train; and the CPU's gradients for the backward.
@(private = "file")
project_check_forward :: proc(cmp: ^Camera_Check) -> bool {
	// forward
	cmp.visible, cmp.cull_differ = 0, 0
	cmp.fwd_over = 0
	cmp.cpu_grads = make([]cpu.Train_Grad, cmp.pc.n, context.temp_allocator)
	big: [5]f64
	for i in 0 ..< cmp.pc.n {
		s := splat_64(cmp.pc.params[i])
		b, c := cpu.project_train(s, cmp.cam, f64(cmp.pc.params[i].floor))
		if u32(c) != cmp.gcull[i] {
			cmp.cull_differ += 1
			continue
		}
		if c != .Visible do continue
		cmp.visible += 1
		gb := cmp.gs[i]
		dc := max(abs(f64(gb.centre.x) - b.centre.x), abs(f64(gb.centre.y) - b.centre.y))
		// 0071: with no 1024 px cap a splat by the camera can be visible
		// with its centre many screens away, where f32's NDC keeps fewer
		// bits: the centre is judged per half screen it lies away
		sw, sh := f64(cmp.cam.screen.x), f64(cmp.cam.screen.y)
		dc /= max(1, 2 * abs(b.centre.x - sw / 2) / sw, 2 * abs(b.centre.y - sh / 2) / sh)
		cov :: proc(c: [3]f64) -> [3]f64 {
			det := c[0] * c[2] - c[1] * c[1]
			return {c[2] / det, -c[1] / det, c[0] / det}
		}
		cg := cov({f64(gb.conic[0]), f64(gb.conic[1]), f64(gb.conic[2])})
		cc := cov(b.conic)
		scale := max(cc[0], cc[2])
		dv: f64
		for k in 0 ..< 3 do dv = max(dv, abs(cg[k] - cc[k]) / scale)
		dr := abs(f64(gb.radius) - b.radius) / max(b.radius, 1) // 0071: 0 for a splat under 1/255; relative above a pixel
		do_ := abs(f64(gb.opacity) - b.opacity)
		cmp.worst_centre = max(cmp.worst_centre, dc)
		cmp.worst_cov = max(cmp.worst_cov, dv)
		cmp.worst_radius = max(cmp.worst_radius, dr)
		cmp.worst_opacity = max(cmp.worst_opacity, do_)
		if dc > PROJECT_TOLERANCE || dv > PROJECT_TOLERANCE || dr > PROJECT_TOLERANCE || do_ > 1e-6 do cmp.fwd_over += 1

		bg: cpu.Blend_Grad
		bv := ([^]f64)(&bg)
		for j in 0 ..< GRAD_FLOATS do bv[j] = f64(cmp.pc.blend[i * GRAD_FLOATS + j])
		cmp.cpu_grads[i] = cpu.project_train_backward(s, cmp.cam, bg, f64(cmp.pc.params[i].floor))
		v := ([^]f64)(&cmp.cpu_grads[i])
		for gr, gi in PROJECT_CHECK_CAMERA_GROUPS do for j in gr[0] ..< gr[1] do big[gi] = max(big[gi], abs(v[j]))
	}
	return true
}

// The backward over the splats both call visible: L2 per group, and per
// splat as vectors.
@(private = "file")
project_check_backward :: proc(cmp: ^Camera_Check) -> bool {
	// backward, over the splats both call visible. L2 per group of
	// parameters; per splat as vectors (see PROJECT_GRAD_TOLERANCE)
	JUDGED :: [4][2]int{{0, 3}, {3, 10}, {10, 11}, {11, 14}}
	judged :: proc(g: cpu.Train_Grad, q_len: f64) -> (v: [14]f64) {
		g := g
		for j in 0 ..< 14 do v[j] = ([^]f64)(&g)[j]
		for j in 6 ..< 10 do v[j] *= q_len
		return
	}

	norm :: proc(v: []f64) -> (n: f64) {
		for x in v do n += x * x
		return math.sqrt(n)
	}
	jbig: [4]f64
	for i in 0 ..< cmp.pc.n {
		if cmp.gcull[i] != 0 do continue
		sp := cmp.pc.params[i]
		ql := math.sqrt(f64(sp.rot[0] * sp.rot[0] + sp.rot[1] * sp.rot[1] + sp.rot[2] * sp.rot[2] + sp.rot[3] * sp.rot[3]))
		w := judged(cmp.cpu_grads[i], ql)
		for gr, gi in JUDGED do jbig[gi] = max(jbig[gi], norm(w[gr[0]:gr[1]]))
	}
	cmp.bad = 0
	for i in 0 ..< cmp.pc.n {
		if cmp.gcull[i] != 0 do continue
		if _, c := cpu.project_train(splat_64(cmp.pc.params[i]), cmp.cam, f64(cmp.pc.params[i].floor)); c != .Visible do continue
		gg := splat_64(cmp.ggrad[i])
		got := ([^]f64)(&gg)
		want := ([^]f64)(&cmp.cpu_grads[i])
		for gr, gi in PROJECT_CHECK_CAMERA_GROUPS do for j in gr[0] ..< gr[1] {
			d := abs(got[j] - want[j])
			cmp.diff2[gi] += d * d
			cmp.ref2[gi] += want[j] * want[j]
		}
		sp := cmp.pc.params[i]
		ql := math.sqrt(f64(sp.rot[0] * sp.rot[0] + sp.rot[1] * sp.rot[1] + sp.rot[2] * sp.rot[2] + sp.rot[3] * sp.rot[3]))
		wv, gv := judged(cmp.cpu_grads[i], ql), judged(gg, ql)
		splat_bad := false
		for gr, gi in JUDGED {
			dv: [14]f64
			for j in gr[0] ..< gr[1] do dv[j] = gv[j] - wv[j]
			if norm(dv[gr[0]:gr[1]]) / max(norm(wv[gr[0]:gr[1]]), 1e-3 * jbig[gi], 1e-30) > PROJECT_GRAD_TOLERANCE {
				cmp.bad_by[gi] += 1
				splat_bad = true
			}
		}
		if splat_bad do cmp.bad += 1
	}
	return true
}

// gradients: position, log scale, rotation, opacity logit, colour
@(private = "file")
PROJECT_CHECK_CAMERA_GROUPS :: [5][2]int{{0, 3}, {3, 6}, {6, 10}, {10, 11}, {11, 14}}

@(private = "file")
PROJECT_CHECK_CAMERA_GROUP_NAMES :: [5]string{"position", "log scale", "rotation", "opacity", "colour"}

@(private = "file")
PROJECT_CHECK_CAMERA_JUDGED_NAMES :: [4]string{"position", "shape", "opacity", "colour"}

@(private = "file")
Gpu_Splat :: struct {
	centre:  [2]f32,
	opacity: f32,
	radius:  f32,
	conic:   [4]f32,
	colour:  [4]f32,
}
