package render

// The project pass (plan step 3): one compute thread per splat places it on the
// screen (the CPU reference is cpu/project.odin), culls what cannot be seen, and appends the
// survivors to compact arrays through an atomic counter:
//   projected[slot]  centre, conic, radius, colour, depth (cpu.Projected)
//   keys[slot]       back-to-front 16-bit depth key (cpu.depth_key)
//   values[slot]     slot, the payload the sort will permute
//   src[slot]        the splat's index, with --check and for the game camera
// The sort (step 4) orders keys/values; the draw (render/draw.odin) reads projected
// through them. The count of survivors is the instance count of the draw's
// indirect arguments (`args`), so the CPU never needs to know it.
//
// The game camera (cpu/game.odin) keeps that result between re-sorts, as
// sandtable keeps its sorted order: the project pass runs only on a re-sort,
// with the off-screen cull widened by the margin, and every other frame the
// reproject kernel projects the same splats again for the current camera,
// into the same slots (projected[j] from splats[src[j]], j < the count), so
// the sorted order, the count and the draw arguments stay valid. A splat it
// finds behind the camera or outside the depth range is written with radius
// and opacity 0, which draws and bins nothing. It does not cull by the
// screen: like sandtable, everything sorted is drawn, and the rest of a quad
// off the target is clipped (hardware) or touches no tile (tiles).

import "core:fmt"
import "core:math"

import "vendor:wgpu"

import "../cpu"
import "../check"
import "../../owgpu/gpu"

PROJECT_WGSL :: SPLAT_WGSL + SH_BASIS_WGSL + `
struct Params {
	view: mat4x4<f32>,
	proj: mat4x4<f32>,
	screen: vec2<f32>,
	near: f32,
	far: f32,
	count: u32,
	ortho: u32,
	write_src: u32,
	margin: f32,
	// the cut (cpu/cut.odin): kind 0 none, 1 rectangle, 2 ellipse; its
	// axes on the ground as (x, z), from the CPU so both use the same ones
	cut_centre: vec2<f32>,
	cut_half: vec2<f32>,
	cut_u: vec2<f32>,
	cut_v: vec2<f32>,
	cut_kind: u32,
	cut_heights: u32, // 1: y must lie in cut_y (bottom, top)
	cut_y: vec2<f32>,
	cut_contain: u32, // 1: the splat's visible extent must fit, not just its centre
	footprint: u32,   // cpu.Footprint: 0 sandtable's 3σ, 1 Brush's (0071)
	sh_degree: u32,   // 0: the base colour alone
	min_opacity: f32, // cpu.Clean: fainter or longer than these is dropped; 0: no limit
	max_size: f32,
	below: f32,       // nothing over this y, if capped
	capped: u32,
	marked: u32,      // 1: some splat is selected or deleted by hand
	cut_ghost: u32,   // 1: what is outside the cut is shown faintly, not dropped
	lod: f32,         // splats narrower than this (one sigma, pixels) are thinned out; 0: none
	_a: u32,
	_b: u32,
}

struct Projected {
	ndc: vec2<f32>,
	conic_a: f32,
	conic_b: f32,
	conic_c: f32,
	radius: f32,
	rgba: u32,
	depth: f32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> splats: array<Splat>;
@group(0) @binding(2) var<storage, read_write> projected: array<Projected>;
@group(0) @binding(3) var<storage, read_write> keys: array<u32>;
@group(0) @binding(4) var<storage, read_write> values: array<u32>;
@group(0) @binding(5) var<storage, read_write> src: array<u32>;
// drawIndirect's arguments; the pass counts into instance_count
struct Draw_Args {
	vertex_count: u32,
	instance_count: atomic<u32>,
	first_vertex: u32,
	first_instance: u32,
}
@group(0) @binding(6) var<storage, read_write> args: Draw_Args;
// the reproject kernel's dispatchWorkgroupsIndirect arguments
@group(0) @binding(7) var<storage, read_write> dispatch: array<u32, 4>;
// per slot, the 16 x 16 tiles its box of kept pixels touches, for binning
// (render/tiles.odin, Bin_Variant.Folded): x0 | y0 << 16, x1 | y1 << 16; empty
// when x1 < x0
@group(0) @binding(8) var<storage, read_write> rects: array<vec2<u32>>;
// cpu.Splat_Sh: one a splat, or a single unused one without SH
struct Splat_Sh {
	base_rg: u32,       // unpack2x16float
	base_b_scale: u32,
	rest: array<u32, 12>, // unpack4x8snorm, rest[3 k + c]
}
@group(0) @binding(9) var<storage, read> sh: array<Splat_Sh>;
// cpu.Marks, a byte a splat: 1 selected, 2 deleted
@group(0) @binding(10) var<storage, read> marks: array<u32>;

fn mark_of(i: u32) -> u32 {
	if (P.marked == 0u) { return 0u; }
	return (marks[i >> 2u] >> (8u * (i & 3u))) & 3u;
}

// cpu.lit
fn lit(rgba: u32) -> u32 {
	return pack4x8unorm(mix(unpack4x8unorm(rgba), vec4<f32>(1.0, 0.1, 0.75, 1.0), vec4<f32>(0.75, 0.75, 0.75, 0.3)));
}

// cpu.splat_sh_seen: splat i's colour from this camera, its opacity as it was
fn seen(i: u32, rgba: u32) -> u32 {
	let pos = vec3<f32>(splats[i].pos[0], splats[i].pos[1], splats[i].pos[2]);
	// the eye: -Rᵀ t of the view
	let t = P.view[3].xyz;
	let eye = -vec3<f32>(dot(P.view[0].xyz, t), dot(P.view[1].xyz, t), dot(P.view[2].xyz, t));
	let to = pos - eye;
	let b = basis(to / max(length(to), 1e-12), P.sh_degree);
	let bs = unpack2x16float(sh[i].base_b_scale);
	var add = vec3<f32>(0.0);
	for (var k = 0u; k < coeffs(P.sh_degree); k++) {
		let j = 3u * k;
		let r = unpack4x8snorm(sh[i].rest[j >> 2u])[j & 3u];
		let g = unpack4x8snorm(sh[i].rest[(j + 1u) >> 2u])[(j + 1u) & 3u];
		let bl = unpack4x8snorm(sh[i].rest[(j + 2u) >> 2u])[(j + 2u) & 3u];
		add += b[k] * vec3<f32>(r, g, bl);
	}
	let c = vec3<f32>(unpack2x16float(sh[i].base_rg), bs.x) + bs.y * add;
	return (pack4x8unorm(vec4<f32>(c, 0.0)) & 0x00ffffffu) | (rgba & 0xff000000u);
}

// sandtable's quat_mat, column by column
fn quat_mat(q: vec4<f32>) -> mat3x3<f32> {
	let x = q.x; let y = q.y; let z = q.z; let w = q.w;
	let xx = x*x; let yy = y*y; let zz = z*z;
	let xy = x*y; let xz = x*z; let yz = y*z;
	let wx = w*x; let wy = w*y; let wz = w*z;
	return mat3x3<f32>(
		vec3<f32>(1.0-2.0*(yy+zz), 2.0*(xy+wz), 2.0*(xz-wy)),
		vec3<f32>(2.0*(xy-wz), 1.0-2.0*(xx+zz), 2.0*(yz+wx)),
		vec3<f32>(2.0*(xz+wy), 2.0*(yz-wx), 1.0-2.0*(xx+yy)),
	);
}

const WG: u32 = 256u;

struct Result {
	visible: bool,
	p: Projected,
	tz: f32,
}

// One splat through sandtable's vertex shader. cull_screen: drop it when its
// quad misses the target grown by the margin; the reproject kernel keeps it.
// cpu.cut_measure: 1 on the outline, less inside.
fn cut_measure(p: vec2<f32>) -> f32 {
	let d = p - P.cut_centre;
	let q = vec2<f32>(dot(d, P.cut_u), dot(d, P.cut_v)) / max(P.cut_half, vec2<f32>(1e-6));
	if (P.cut_kind == 1u) { return max(abs(q.x), abs(q.y)); }
	return sqrt(dot(q, q));
}

fn ghost(rgba: u32) -> u32 {
	let c = unpack4x8unorm(rgba);
	let grey = dot(c.rgb, vec3<f32>(0.3, 0.5, 0.2));
	return pack4x8unorm(vec4<f32>(mix(vec3<f32>(grey), vec3<f32>(0.45, 0.38, 0.95), 0.55) * 0.6, c.a * 0.4));
}

// A number of splat i's own in 0 to 1: neighbours in the file get ones far apart.
fn dice(i: u32) -> f32 {
	return f32((i * 2654435769u) >> 8u) / 16777216.0;
}

fn project_one(i: u32, s: Splat, mark: u32, cull_screen: bool) -> Result {
	var r: Result;
	r.visible = false;
	if ((mark & 2u) != 0u) { return r; }
	var rgba = s.rgba;
	if ((mark & 1u) != 0u) { rgba = lit(rgba); }
	var outside = false;
	if (P.cut_kind != 0u) {
		outside = cut_measure(vec2<f32>(s.pos[0], s.pos[2])) > 1.0 || (P.cut_heights != 0u && (s.pos[1] < P.cut_y.x || s.pos[1] > P.cut_y.y));
		if (outside && P.cut_ghost == 0u) { return r; }
	}
	if (P.capped != 0u && s.pos[1] > P.below) { return r; }
	if (P.min_opacity > 0.0 && f32(s.rgba >> 24u) / 255.0 < P.min_opacity) { return r; }
	if (P.max_size > 0.0) {
		let axes = unpack2x16float(s.scale.x);
		if (max(max(axes.x, axes.y), unpack2x16float(s.scale.y).x) > P.max_size) { return r; }
	}
	let tv = P.view * vec4<f32>(s.pos[0], s.pos[1], s.pos[2], 1.0);
	let clip = P.proj * tv;
	if (tv.z >= -1e-4 || clip.w <= 0.0) { return r; }
	let depth = clip.z / clip.w;
	if (depth < 0.0 || depth > 1.0) { return r; }

	let r01 = unpack2x16float(s.rot.x);
	let r23 = unpack2x16float(s.rot.y);
	let s01 = unpack2x16float(s.scale.x);
	let s2 = unpack2x16float(s.scale.y).x;
	let scale = max(vec3<f32>(s01.x, s01.y, s2), vec3<f32>(1e-6));
	let R = quat_mat(vec4<f32>(r01.x, r01.y, r23.x, r23.y));
	let S = mat3x3<f32>(vec3<f32>(scale.x, 0.0, 0.0), vec3<f32>(0.0, scale.y, 0.0), vec3<f32>(0.0, 0.0, scale.z));
	let M = R * S;
	let Sigma = M * transpose(M);

	// cpu.inside_cut_splat with contain: the visible extent along the cut's
	// axes and y (sqrt(2 ln(255 alpha)) sigma, at most 3) must fit too
	if (P.cut_kind != 0u && P.cut_contain != 0u) {
		let alpha = f32(s.rgba >> 24u) / 255.0;
		var k = 0.0;
		if (alpha * 255.0 > 1.0) { k = min(3.0, sqrt(2.0 * log(255.0 * alpha))); }
		let u3 = vec3<f32>(P.cut_u.x, 0.0, P.cut_u.y);
		let v3 = vec3<f32>(P.cut_v.x, 0.0, P.cut_v.y);
		let e = k * vec3<f32>(sqrt(max(dot(u3, Sigma * u3), 0.0)), sqrt(max(dot(v3, Sigma * v3), 0.0)), sqrt(max(Sigma[1][1], 0.0)));
		if (P.cut_heights != 0u && (s.pos[1] - e.z < P.cut_y.x || s.pos[1] + e.z > P.cut_y.y)) { outside = true; }
		let d = vec2<f32>(s.pos[0], s.pos[2]) - P.cut_centre;
		let q = (abs(vec2<f32>(dot(d, P.cut_u), dot(d, P.cut_v))) + e.xy) / max(P.cut_half, vec2<f32>(1e-6));
		var m = max(q.x, q.y);
		if (P.cut_kind == 2u) { m = length(q); }
		if (m > 1.0) { outside = true; }
		if (outside && P.cut_ghost == 0u) { return r; }
	}
	if (outside) { rgba = ghost(rgba); }
	let W = mat3x3<f32>(P.view[0].xyz, P.view[1].xyz, P.view[2].xyz);
	let Sv = W * Sigma * transpose(W);

	let fx = P.proj[0][0] * P.screen.x * 0.5;
	let fy = P.proj[1][1] * P.screen.y * 0.5;
	let tz = tv.z;
	var J00: f32; var J02: f32; var J11: f32; var J12: f32;
	if (P.ortho != 0u) {
		J00 = fx;  J02 = 0.0;
		J11 = fy;  J12 = 0.0;
	} else {
		J00 = fx / tz;  J02 = -fx * tv.x / (tz * tz);
		J11 = fy / tz;  J12 = -fy * tv.y / (tz * tz);
	}

	let a = Sv[0][0]; let b = Sv[0][1]; let c = Sv[0][2];
	let d = Sv[1][0]; let e = Sv[1][1]; let f = Sv[1][2];
	let g = Sv[2][0]; let h = Sv[2][1]; let k = Sv[2][2];
	let r0c0 = J00*a + J02*g;
	let r0c1 = J00*b + J02*h;
	let r0c2 = J00*c + J02*k;
	let r1c1 = J11*e + J12*h;
	let r1c2 = J11*f + J12*k;
	var c00 = r0c0*J00 + r0c2*J02;
	var c01 = r0c1*J11 + r0c2*J12;
	var c11 = r1c1*J11 + r1c2*J12;
	if (P.lod > 0.0) {
		// Many splats in one pixel: some of them, larger by as much, cover it
		// as well as all (Cook et al. 2007, stochastic simplification). Only
		// those narrow all round, so that wires & edges stay; which ones is
		// their own number's doing, so nothing flickers from frame to frame.
		let mid = 0.5 * (c00 + c11);
		let widest = mid + sqrt(max(0.0, mid*mid - (c00*c11 - c01*c01)));
		let share = max(widest / (P.lod * P.lod), 0.02);
		if (share < 1.0) {
			if (dice(i) > share) { return r; }
			c00 /= share; c01 /= share; c11 /= share;
		}
	}
	c00 += 0.3;
	c11 += 0.3;
	var det = c00*c11 - c01*c01;
	if (det < 1e-6) { det = 1e-6; }
	let inv = 1.0 / det;

	var radius: f32;
	if (P.footprint == 0u) {
		let mid = 0.5 * (c00 + c11);
		let disc = max(0.0, mid*mid - det);
		radius = clamp(3.0 * sqrt(mid + sqrt(disc)), 0.5, 1024.0);
	} else {
		// cpu.footprint_brush (--footprint brush, 0071)
		let o = f32(rgba >> 24u) / 255.0;
		radius = 0.0;
		if (o * 255.0 > 1.0) { radius = sqrt(2.0 * log(255.0 * o) * max(c00, c11)); }
	}

	let ndc = clip.xy / clip.w;
	let half = P.screen * 0.5;
	let px = abs(ndc * half);
	let reach = half * (1.0 + P.margin);
	if (cull_screen && (px.x - radius > reach.x || px.y - radius > reach.y)) { return r; }

	r.visible = true;
	r.p = Projected(ndc, c11 * inv, -c01 * inv, c00 * inv, radius, rgba, depth);
	r.tz = tz;
	return r;
}

// cpu.splat_extent and cpu.tile_rect, as render/tiles.odin has them, on this
// pass's screen: the tile grid is the image's, 16 pixels a tile.
fn tile_rect_of(p: Projected) -> vec2<u32> {
	let none = vec2<u32>(1u, 0u);
	let opacity = f32(p.rgba >> 24u) / 255.0;
	if (opacity * 255.0 <= 1.0) { return none; }
	let det = p.conic_a * p.conic_c - p.conic_b * p.conic_b;
	var e = vec2<f32>(p.radius);
	if (det > 0.0) {
		let m = sqrt(2.0 * log(255.0 * opacity));
		e = min(vec2<f32>(m * sqrt(p.conic_c / det), m * sqrt(p.conic_a / det)) * 1.001 + 1e-3, vec2<f32>(p.radius));
	}
	let c = vec2<f32>((p.ndc.x + 1.0) * 0.5 * P.screen.x, (1.0 - p.ndc.y) * 0.5 * P.screen.y);
	let tiles_x = i32((u32(P.screen.x) + 15u) / 16u);
	let tiles_y = i32((u32(P.screen.y) + 15u) / 16u);
	let x0 = max(i32(floor((c.x - e.x) / 16.0)), 0);
	let y0 = max(i32(floor((c.y - e.y) / 16.0)), 0);
	let x1 = min(i32(floor((c.x + e.x) / 16.0)), tiles_x - 1);
	let y1 = min(i32(floor((c.y + e.y) / 16.0)), tiles_y - 1);
	if (x1 < x0 || y1 < y0) { return none; }
	return vec2<u32>(u32(x0) | (u32(y0) << 16u), u32(x1) | (u32(y1) << 16u));
}

@compute @workgroup_size(256)
fn project(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	// 2D dispatch: more than 65,535 groups of 256 would be over 16.7 M splats
	let i = gid.x + gid.y * nwg.x * WG;
	if (i >= P.count) { return; }
	let mark = mark_of(i);
	let r = project_one(i, splats[i], mark, true);
	if (!r.visible) { return; }

	let slot = atomicAdd(&args.instance_count, 1u);
	projected[slot] = r.p;
	if (P.sh_degree != 0u && mark == 0u) { projected[slot].rgba = seen(i, r.p.rgba); }
	// cpu.depth_key: 16 bits, log scale between the planes, far first
	let dk = clamp(-r.tz, P.near, P.far);
	let tk = log(dk / P.near) / log(P.far / P.near);
	keys[slot] = u32((1.0 - tk) * 65535.0 + 0.5);
	values[slot] = slot;
	rects[slot] = tile_rect_of(r.p);
	if (P.write_src != 0u) { src[slot] = i; }
}

// The reproject kernel's workgroups, folded into y past 65,535 as dispatch_2d
// does on the CPU, from the count the last project pass left in args.
@compute @workgroup_size(1)
fn reproject_args() {
	let n = atomicLoad(&args.instance_count);
	let groups = (n + WG - 1u) / WG;
	let x = min(groups, 65535u);
	var y = 1u;
	if (x > 0u) { y = (groups + x - 1u) / x; }
	dispatch[0] = x;
	dispatch[1] = y;
	dispatch[2] = 1u;
}

// Every frame between the game camera's re-sorts: the splats the last
// project pass kept, projected again for this frame's camera into the same
// slots. Keys, values and the count are left as they are.
@compute @workgroup_size(256)
fn reproject(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let j = gid.x + gid.y * nwg.x * WG;
	if (j >= atomicLoad(&args.instance_count)) { return; }
	let mark = mark_of(src[j]);
	let r = project_one(src[j], splats[src[j]], mark, false);
	if (r.visible) {
		projected[j] = r.p;
		if (P.sh_degree != 0u && mark == 0u) { projected[j].rgba = seen(src[j], r.p.rgba); }
		rects[j] = tile_rect_of(r.p);
	} else {
		projected[j] = Projected(vec2<f32>(0.0), 0.0, 0.0, 0.0, 0.0, 0u, 0.0);
		rects[j] = vec2<u32>(1u, 0u);
	}
}
`

Project_Params :: struct {
	view, proj:    cpu.Mat4,
	screen:        [2]f32,
	near, far:     f32,
	count:         u32,
	ortho:         u32,
	write_src:     u32,
	margin:        f32,
	cut_centre:    [2]f32,
	cut_half:      [2]f32,
	cut_u:         [2]f32,
	cut_v:         [2]f32,
	cut_kind:      u32,
	cut_heights:   u32,
	cut_y:         [2]f32,
	cut_contain:   u32,
	footprint:     u32, // cpu.footprint
	sh_degree:     u32,
	min_opacity:   f32,
	max_size:      f32,
	below:         f32,
	capped:        u32,
	marked:        u32,
	cut_ghost:     u32,
	lod:           f32,
	_a, _b:        u32,
}
#assert(size_of(Project_Params) == 256)

PROJECT_WG :: 256

Project :: struct {
	params:    wgpu.Buffer,
	projected: wgpu.Buffer,
	keys:      wgpu.Buffer,
	values:    wgpu.Buffer,
	src:       wgpu.Buffer,
	rects:     wgpu.Buffer, // per slot, the tiles it touches (see the shader)
	marks:     wgpu.Buffer, // cpu.Marks a splat, padded to whole words
	marked:    bool,        // any of them set (project_set_marks)
	args:      wgpu.Buffer, // drawIndirect arguments: 4 vertices, `visible` instances; reset with each project pass
	dispatch:  wgpu.Buffer, // the reproject kernel's indirect workgroup counts
	module:    wgpu.ShaderModule,
	pipeline:  wgpu.ComputePipeline,
	reproject: wgpu.ComputePipeline,
	reproject_args: wgpu.ComputePipeline,
	layout:    wgpu.BindGroupLayout,
	pl:        wgpu.PipelineLayout,
	group:     wgpu.BindGroup,
	args_layout: wgpu.BindGroupLayout, // reproject_args: the count and `dispatch` alone
	args_pl:   wgpu.PipelineLayout,
	args_group: wgpu.BindGroup,
	count:     u32,
	sh_degree: u32,         // what the splats hold
	sh_on:     bool,        // drawn (H); never in the game camera, which draws what sandtable does
}

project_init :: proc(g: ^gpu.Device, s: ^Splats) -> (p: Project, ok: bool) {
	p.count = s.count
	p.sh_degree, p.sh_on = s.sh_degree, s.sh_degree > 0
	n := u64(s.count)
	if n * size_of(cpu.Projected) > g.limits.maxStorageBufferBindingSize {
		fmt.eprintfln("project: %v MiB of projected splats is more than one binding can hold", (n * size_of(cpu.Projected)) >> 20)
		return p, false
	}
	p.params = wgpu.DeviceCreateBuffer(g.device, &{label = "project params", usage = {.Uniform, .CopyDst}, size = size_of(Project_Params)})
	// CopySrc on all of them: --check reads them back
	p.projected = wgpu.DeviceCreateBuffer(g.device, &{label = "projected", usage = {.Storage, .CopySrc}, size = n * size_of(cpu.Projected)})
	p.keys = wgpu.DeviceCreateBuffer(g.device, &{label = "keys", usage = {.Storage, .CopySrc}, size = n * 4})
	p.values = wgpu.DeviceCreateBuffer(g.device, &{label = "values", usage = {.Storage, .CopySrc}, size = n * 4})
	p.src = wgpu.DeviceCreateBuffer(g.device, &{label = "src", usage = {.Storage, .CopySrc}, size = n * 4})
	p.rects = wgpu.DeviceCreateBuffer(g.device, &{label = "tile rects", usage = {.Storage}, size = n * 8})
	p.marks = wgpu.DeviceCreateBuffer(g.device, &{label = "marks", usage = {.Storage, .CopyDst}, size = marks_bytes(p.count)})
	p.args = wgpu.DeviceCreateBuffer(g.device, &{label = "draw args", usage = {.Storage, .Indirect, .CopySrc, .CopyDst}, size = 16})
	p.dispatch = wgpu.DeviceCreateBuffer(g.device, &{label = "reproject dispatch", usage = {.Storage, .Indirect}, size = 16})

	p.module = wgpu.DeviceCreateShaderModule(g.device, &{
		label = "project.wgsl",
		nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = PROJECT_WGSL},
	})
	// Explicit layouts: project and reproject share one bind group (bindings
	// 0-6); reproject_args has its own (6 and 7), so that `dispatch` is never
	// bound while the reproject reads it as indirect arguments.
	storage :: proc(binding: u32, read_only := false) -> wgpu.BindGroupLayoutEntry {
		return {binding = binding, visibility = {.Compute}, buffer = {type = .ReadOnlyStorage if read_only else .Storage}}
	}
	layout_entries := [10]wgpu.BindGroupLayoutEntry{
		{binding = 0, visibility = {.Compute}, buffer = {type = .Uniform}},
		storage(1, true), storage(2), storage(3), storage(4), storage(5), storage(6), storage(8), storage(9, true), storage(10, true),
	}
	p.layout = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "project", entryCount = len(layout_entries), entries = &layout_entries[0]})
	p.pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "project", bindGroupLayoutCount = 1, bindGroupLayouts = &p.layout})
	args_entries := [2]wgpu.BindGroupLayoutEntry{storage(6), storage(7)}
	p.args_layout = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "reproject args", entryCount = len(args_entries), entries = &args_entries[0]})
	p.args_pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "reproject args", bindGroupLayoutCount = 1, bindGroupLayouts = &p.args_layout})
	compute :: proc(g: ^gpu.Device, pl: wgpu.PipelineLayout, module: wgpu.ShaderModule, entry: string) -> wgpu.ComputePipeline {
		return wgpu.DeviceCreateComputePipeline(g.device, &{label = entry, layout = pl, compute = {module = module, entryPoint = entry}})
	}
	p.pipeline = compute(g, p.pl, p.module, "project")
	p.reproject = compute(g, p.pl, p.module, "reproject")
	p.reproject_args = compute(g, p.args_pl, p.module, "reproject_args")
	if p.pipeline == nil || p.reproject == nil || p.reproject_args == nil {
		fmt.eprintln("project: no pipeline (the error is printed above)")
		return p, false
	}
	entries := [10]wgpu.BindGroupEntry{
		{binding = 0, buffer = p.params, size = size_of(Project_Params)},
		{binding = 1, buffer = s.buffer, size = s.bytes},
		{binding = 2, buffer = p.projected, size = n * size_of(cpu.Projected)},
		{binding = 3, buffer = p.keys, size = n * 4},
		{binding = 4, buffer = p.values, size = n * 4},
		{binding = 5, buffer = p.src, size = n * 4},
		{binding = 6, buffer = p.args, size = 16},
		{binding = 8, buffer = p.rects, size = n * 8},
		{binding = 9, buffer = s.sh, size = s.sh_bytes},
		{binding = 10, buffer = p.marks, size = marks_bytes(p.count)},
	}
	p.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "project", layout = p.layout, entryCount = len(entries), entries = &entries[0]})
	args_bind := [2]wgpu.BindGroupEntry{
		{binding = 6, buffer = p.args, size = 16},
		{binding = 7, buffer = p.dispatch, size = 16},
	}
	p.args_group = wgpu.DeviceCreateBindGroup(g.device, &{label = "reproject args", layout = p.args_layout, entryCount = len(args_bind), entries = &args_bind[0]})
	return p, true
}

// The camera for the next pass. reset: zero the count for a project pass;
// a reproject keeps it. write_src: record each slot's splat (--check, and
// the game camera, whose reproject reads it).
project_set_camera :: proc(g: ^gpu.Device, p: ^Project, cam: cpu.Project_Camera, write_src: bool, reset := true) {
	params := Project_Params{
		view      = cam.view,
		proj      = cam.proj,
		screen    = cam.screen,
		near      = cam.near,
		far       = cam.far,
		count     = p.count,
		ortho     = u32(cam.ortho),
		write_src = u32(write_src),
		margin    = cam.margin,
		cut_kind  = u32(cam.cut.kind),
		cut_centre = cam.cut.centre,
		cut_half  = cam.cut.half,
		cut_heights = u32(cam.cut.heights),
		cut_y     = {cam.cut.bottom, cam.cut.top},
		cut_contain = u32(cam.cut.contain),
		footprint = u32(cpu.footprint),
		sh_degree = p.sh_degree if p.sh_on && !cam.ortho else 0,
		min_opacity = cam.clean.min_opacity,
		max_size  = cam.clean.max_size,
		below     = cam.clean.below,
		capped    = u32(cam.clean.capped),
		marked    = u32(p.marked),
		cut_ghost = u32(cam.ghost),
		lod       = cam.lod,
	}
	params.cut_u, params.cut_v = cpu.cut_axes(cam.cut.angle)
	wgpu.QueueWriteBuffer(g.queue, p.params, 0, &params, size_of(params))
	if !reset do return
	// A quad as a 4-vertex strip, no instances yet: the pass counts them.
	// Queue writes land before the next submit, so this resets every frame.
	zero := [4]u32{4, 0, 0, 0}
	wgpu.QueueWriteBuffer(g.queue, p.args, 0, &zero, size_of(zero))
}

@(private = "file")
marks_bytes :: proc(count: u32) -> u64 {
	return (u64(count) + 3) &~ 3
}

// What is selected and deleted by hand, from the next project pass on; nil:
// nothing. One of cpu.Marks a splat.
project_set_marks :: proc(g: ^gpu.Device, p: ^Project, marks: []cpu.Marks) {
	p.marked = marks != nil
	if marks == nil do return
	assert(len(marks) == int(p.count))
	whole := len(marks) &~ 3
	if whole > 0 do wgpu.QueueWriteBuffer(g.queue, p.marks, 0, raw_data(marks), uint(whole))
	if whole < len(marks) { // a write is whole words
		last: [4]cpu.Marks
		copy(last[:], marks[whole:])
		wgpu.QueueWriteBuffer(g.queue, p.marks, u64(whole), &last, 4)
	}
}

// Where the visible count sits in `args`.
VISIBLE_OFFSET :: 4

// Records the pass; project_set_camera has reset the count. `timer` may be nil.
project_encode :: proc(p: ^Project, enc: wgpu.CommandEncoder, timer: ^Gpu_Timer) {
	desc := wgpu.ComputePassDescriptor{label = "project", timestampWrites = timer_writes(timer, .Project)}
	pass := wgpu.CommandEncoderBeginComputePass(enc, &desc)
	wgpu.ComputePassEncoderSetPipeline(pass, p.pipeline)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, p.group)
	x, y := gpu.dispatch_2d(p.count, PROJECT_WG)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, x, y, 1)
	wgpu.ComputePassEncoderEnd(pass)
	wgpu.ComputePassEncoderRelease(pass)
}

// The game camera's frame between re-sorts, timed as "reproject". The count
// stays as the last project pass left it; the workgroups follow it on the GPU.
reproject_encode :: proc(p: ^Project, enc: wgpu.CommandEncoder, timer: ^Gpu_Timer) {
	desc := wgpu.ComputePassDescriptor{label = "reproject", timestampWrites = timer_writes(timer, .Reproject)}
	pass := wgpu.CommandEncoderBeginComputePass(enc, &desc)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, p.args_group)
	wgpu.ComputePassEncoderSetPipeline(pass, p.reproject_args)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, 1, 1, 1)
	// the main group does not hold `dispatch`: a dispatch may not read a
	// buffer as its indirect arguments while it is bound as storage
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, p.group)
	wgpu.ComputePassEncoderSetPipeline(pass, p.reproject)
	wgpu.ComputePassEncoderDispatchWorkgroupsIndirect(pass, p.dispatch, 0)
	wgpu.ComputePassEncoderEnd(pass)
	wgpu.ComputePassEncoderRelease(pass)
}

project_destroy :: proc(p: ^Project) {
	if p.group != nil do wgpu.BindGroupRelease(p.group)
	if p.args_group != nil do wgpu.BindGroupRelease(p.args_group)
	if p.args_pl != nil do wgpu.PipelineLayoutRelease(p.args_pl)
	if p.args_layout != nil do wgpu.BindGroupLayoutRelease(p.args_layout)
	for pp in ([]wgpu.ComputePipeline{p.pipeline, p.reproject, p.reproject_args}) do if pp != nil do wgpu.ComputePipelineRelease(pp)
	if p.pl != nil do wgpu.PipelineLayoutRelease(p.pl)
	if p.layout != nil do wgpu.BindGroupLayoutRelease(p.layout)
	if p.module != nil do wgpu.ShaderModuleRelease(p.module)
	for b in ([]wgpu.Buffer{p.params, p.projected, p.keys, p.values, p.src, p.rects, p.marks, p.args, p.dispatch}) {
		if b != nil {
			wgpu.BufferDestroy(b)
			wgpu.BufferRelease(b)
		}
	}
	p^ = {}
}

// ---------------------------------------------------------------------------
// --check: run the pass for a few cameras, read back what it wrote and
// compare it with cpu.project_splat on the same splats. The shader is a port
// of sandtable's; this is how the port is known to be faithful on the Mac.
// ---------------------------------------------------------------------------

CHECK_SAMPLE :: 65536 // projected splats compared per camera

project_check :: proc(g: ^gpu.Device, p: ^Project, cloud: []cpu.Packed_Splat, cams: []cpu.Project_Camera, names: []string, sh: []cpu.Splat_Sh = nil, marks: []cpu.Marks = nil) -> (all_ok: bool) {
	project_set_marks(g, p, marks)
	defer project_set_marks(g, p, nil)
	mark :: proc(marks: []cpu.Marks, i: int) -> cpu.Marks {return marks[i] if marks != nil else {}}
	// sh: the view-dependent colour too, else the base colour, exactly
	was_on := p.sh_on
	p.sh_on = sh != nil
	defer p.sh_on = was_on
	all_ok = true
	k := u64(min(CHECK_SAMPLE, int(p.count)))
	size := 16 + k * size_of(cpu.Projected) + k * 4 + k * 4
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "check readback", usage = {.MapRead, .CopyDst}, size = size})
	defer {
		wgpu.BufferDestroy(rb)
		wgpu.BufferRelease(rb)
	}
	for cam, ci in cams {
		project_set_camera(g, p, cam, write_src = true)
		enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
		project_encode(p, enc, nil)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, p.args, 0, rb, 0, 16)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, p.projected, 0, rb, 16, k * size_of(cpu.Projected))
		wgpu.CommandEncoderCopyBufferToBuffer(enc, p.src, 0, rb, 16 + k * size_of(cpu.Projected), k * 4)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, p.keys, 0, rb, 16 + k * size_of(cpu.Projected) + k * 4, k * 4)
		cmd := wgpu.CommandEncoderFinish(enc, nil)
		wgpu.QueueSubmit(g.queue, {cmd})
		wgpu.CommandBufferRelease(cmd)
		wgpu.CommandEncoderRelease(enc)

		mapped := false
		wgpu.BufferMapAsync(rb, {.Read}, 0, uint(size), {mode = .AllowProcessEvents, callback = proc "c" (status: wgpu.MapAsyncStatus, message: string, ud1, ud2: rawptr) {
			(^bool)(ud1)^ = status == .Success
		}, userdata1 = &mapped})
		wgpu.DevicePoll(g.device, true)
		wgpu.InstanceProcessEvents(g.instance)
		if !mapped {
			fmt.eprintln("check: readback failed")
			return false
		}
		bytes := wgpu.BufferGetConstMappedRange(rb, 0, uint(size))
		gpu_visible := (^u32)(&bytes[VISIBLE_OFFSET])^
		n := min(u64(gpu_visible), k)
		got := ([^]cpu.Projected)(&bytes[16])[:n]
		src := ([^]u32)(&bytes[16 + k * size_of(cpu.Projected)])[:n]
		keys := ([^]u32)(&bytes[16 + k * size_of(cpu.Projected) + k * 4])[:n]

		cpu_visible := 0
		for s, i in cloud do if _, c := cpu.project_splat(s, cam, marks = mark(marks, i)); c == .Visible do cpu_visible += 1

		e: struct {
			ndc, depth, radius, conic: f64, // max abs (ndc, depth) and relative (radius, conic) errors
			rgba, key, culled, bad_src, over: int,
		}
		for i in 0 ..< int(n) {
			if src[i] >= u32(len(cloud)) {
				e.bad_src += 1
				continue
			}
			s := cloud[src[i]]
			m := mark(marks, int(src[i]))
			want, c := cpu.project_splat(s, cam, marks = m)
			if c == .Deleted do e.rgba += 1
			if c != .Visible {
				e.culled += 1 // on the edge of a cull test: the GPU's rounding kept it
				continue
			}
			w := got[i]
			e.ndc = max(e.ndc, f64(abs(w.ndc.x - want.ndc.x)), f64(abs(w.ndc.y - want.ndc.y)))
			e.depth = max(e.depth, f64(abs(w.depth - want.depth)))
			rr := f64(abs(w.radius - want.radius) / max(want.radius, 1)) // 0071: Brush's footprint can be 0
			e.radius = max(e.radius, rr)
			cn := max(abs(want.conic[0]), abs(want.conic[2]))
			cr: f64
			for j in 0 ..< 3 do cr = max(cr, f64(abs(w.conic[j] - want.conic[j]) / cn))
			e.conic = max(e.conic, cr)
			if .Selected in m {
				// mixed in f32 on both sides: a step apart is the same
				for ch in 0 ..< 4 do if abs(i32(w.rgba >> u32(8 * ch) & 255) - i32(want.rgba >> u32(8 * ch) & 255)) > 1 do e.rgba += 1
			} else if p.sh_on && !cam.ortho {
				c := cpu.splat_sh_seen(sh[src[i]], int(p.sh_degree), s.pos, cpu.camera_eye(cam.view))
				bad := w.rgba >> 24 != want.rgba >> 24
				for ch in 0 ..< 3 do if abs(f64(w.rgba >> u32(8 * ch) & 255) - 255 * min(c[ch], 1)) > 0.6 do bad = true // the rounding's half, and f32's
				if bad do e.rgba += 1
			} else if w.rgba != want.rgba do e.rgba += 1
			tv := cam.view * [4]f32{s.pos.x, s.pos.y, s.pos.z, 1}
			// log() may round differently on the GPU: one step apart is the same key
			if abs(i64(keys[i]) - i64(cpu.depth_key(-tv.z, cam.near, cam.far))) > 1 do e.key += 1
			if rr > 1e-3 || cr > 1e-3 do e.over += 1
		}
		wgpu.BufferUnmap(rb)

		count_diff := abs(int(gpu_visible) - cpu_visible)
		ok := count_diff <= max(10, cpu_visible / 100_000) && e.rgba == 0 && e.bad_src == 0 && e.over <= int(n) / 10_000 && e.key <= int(n) / 10_000 && e.ndc < 1e-4 && e.depth < 1e-4
		all_ok &&= ok
		check.line(
			"check %-8s visible gpu %d cpu %d (%+d)  |  %d compared: ndc %.1e  depth %.1e  radius %.1e  conic %.1e (max errors; radius and conic relative)  over 1e-3: %d  colour %d  key %d  culled on cpu %d  |  %s",
			names[ci], gpu_visible, cpu_visible, int(gpu_visible) - cpu_visible, n,
			e.ndc, e.depth, e.radius, e.conic, e.over, e.rgba, e.key, e.culled, "ok" if ok else "MISMATCH",
		)
	}
	return
}

// The cameras --check uses: the framed orbit view, one from inside the cloud
// (near-plane and behind-camera culls), and an orthographic one from above at
// sandtable's game-camera angle.
check_cameras :: proc(center: cpu.Vec3, extent: f32, screen: [2]f32) -> (cams: [3]cpu.Project_Camera, names: [3]string) {
	aspect := screen.x / screen.y
	o := cpu.orbit_frame(center, extent)
	near, far := cpu.clip_planes(extent, false, 0)
	cams[0] = {view = cpu.orbit_view(o), proj = cpu.perspective(o.fovy_deg, aspect, near, far), screen = screen, near = near, far = far}
	names[0] = "orbit"

	inside := cpu.orbit_from_look(center + {0, 1.6, 0}, center + {extent * 0.3, 1.2, -extent * 0.1}, 60)
	cams[1] = {view = cpu.look_at(center + {0, 1.6, 0}, inside.target, {0, 1, 0}), proj = cpu.perspective(60, aspect, near, far), screen = screen, near = near, far = far}
	names[1] = "inside"

	dist := extent * 2
	pitch := math.to_radians(f32(35))
	eye := center + dist * cpu.Vec3{math.cos(pitch) * math.sin(f32(0.6)), math.sin(pitch), math.cos(pitch) * math.cos(f32(0.6))}
	onear, ofar := cpu.clip_planes(extent, true, dist)
	half_h := extent * 0.25
	cams[2] = {view = cpu.look_at(eye, center, {0, 1, 0}), proj = cpu.ortho(-half_h * aspect, half_h * aspect, -half_h, half_h, onear, ofar), screen = screen, near = onear, far = ofar, ortho = true}
	names[2] = "ortho"
	return
}
