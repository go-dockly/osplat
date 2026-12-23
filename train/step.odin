package train

// A whole training step on the GPU: next step 2, stage 3c. From training's
// parameters (Splat_32 per splat) and dL/dC per pixel to dL/d of every
// parameter, with nothing read back in between. The passes, each with a
// timestamp pair of its own (Step_Pass):
//   project       train/project.odin's kernel: the float splat and a cull code
//                 per splat, indexed by splat
//   compact       per splat a visible flag and its tile rectangle (from its
//                 float extent, cpu.blend_extent with a margin); an exclusive
//                 scan of the flags; each visible splat writes its 16-bit depth
//                 key (cpu.depth_key, the same f32 view depth as the project
//                 kernel) and its index to the scanned slot. The scan keeps
//                 index order, so with the stable sort, equal keys stay in
//                 splat order and the CPU (cpu.train_step) gets the same order
//                 by itself: no atomic append, whose order changes from run to
//                 run. The count goes to args[1], and to the indirect
//                 arguments of the binning
//   depth sort    render/sort.odin on the compacted pairs, far to near; the values
//                 are splat indices, so everything after works by splat
//   bin           per sorted splat its tile count, a scan, one (tile, splat)
//                 pair per tile, as render/tiles.odin's folded binning
//   tile sort     render/sort.odin on the tile number, stable: each tile's list stays
//                 far to near
//   forward       each tile's range, then train/blend.odin's forward
//   backward      train/blend.odin's backward into the nine sums per splat
//                 (option A: f32 atomicAdd per fragment)
//   project back  train/project.odin's back: the 14 gradients per splat; with
//                 st.refine (0062) Brush's refine record after it
//
// --check (step_check) runs it for three views against cpu.train_step,
// the same chain in f64, and times each pass on the GPU: which pass a
// training step spends its time in, and so whether the backward's atomics
// (option A) need a sum per tile first (B).

import "core:fmt"
import "core:math"
import "core:math/bits"
import "core:time"

import "vendor:wgpu"

import "../cpu"
import "../check"
import "../../owgpu/gpu"
import "../render"

STEP_COMPACT_WGSL :: `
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

struct Step_Params {
	tiles_x: u32,
	tiles_y: u32,
	capacity: u32,
	n: u32,
}

@group(0) @binding(0) var<uniform> C: Camera;
@group(0) @binding(1) var<uniform> SP: Step_Params;
@group(0) @binding(2) var<storage, read> params: array<Train_Splat>;
@group(0) @binding(3) var<storage, read> splats: array<Splat>;
@group(0) @binding(4) var<storage, read> culls: array<u32>;
@group(0) @binding(5) var<storage, read_write> flags: array<u32>;     // 1 if visible, then scanned: the slot
@group(0) @binding(6) var<storage, read> flags_total: array<u32>;     // the scan's total: visible splats
@group(0) @binding(7) var<storage, read_write> keys: array<u32>;      // per slot
@group(0) @binding(8) var<storage, read_write> vals: array<u32>;      // per slot: the splat
@group(0) @binding(9) var<storage, read_write> rects: array<vec2<u32>>; // per splat
@group(0) @binding(10) var<storage, read_write> args: array<u32>;     // [1] visible splats
@group(0) @binding(11) var<storage, read_write> dispatch: array<u32>; // the binning's workgroups

fn linear_id(gid: vec3<u32>, nwg: vec3<u32>) -> u32 {
	return gid.x + gid.y * nwg.x * 256u;
}

// cpu.blend_extent with a margin (f32), then render/tiles.odin's tile_rect:
// x0 | y0 << 16, x1 | y1 << 16; empty when x1 < x0
fn rect_of(s: Splat) -> vec2<u32> {
	let none = vec2<u32>(1u, 0u);
	if (s.opacity * 255.0 < 1.0) { return none; }
	let det = s.conic.x * s.conic.z - s.conic.y * s.conic.y;
	var e = vec2<f32>(s.radius);
	if (det > 0.0) {
		let m = sqrt(2.0 * log(255.0 * s.opacity));
		e = min(vec2<f32>(m * sqrt(s.conic.z / det), m * sqrt(s.conic.x / det)) * 1.001 + 1e-3, vec2<f32>(s.radius));
	}
	let x0 = max(i32(floor((s.centre.x - e.x) / 16.0)), 0);
	let y0 = max(i32(floor((s.centre.y - e.y) / 16.0)), 0);
	let x1 = min(i32(floor((s.centre.x + e.x) / 16.0)), i32(SP.tiles_x) - 1);
	let y1 = min(i32(floor((s.centre.y + e.y) / 16.0)), i32(SP.tiles_y) - 1);
	if (x1 < x0 || y1 < y0) { return none; }
	return vec2<u32>(u32(x0) | (u32(y0) << 16u), u32(x1) | (u32(y1) << 16u));
}

@compute @workgroup_size(256)
fn flag(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = linear_id(gid, nwg);
	if (i >= SP.n) { return; }
	// past the live splats (C.n) nothing is drawn: the scan must see 0 there
	let visible = i < C.n && culls[i] == 0u;
	flags[i] = select(0u, 1u, visible);
	var r = vec2<u32>(1u, 0u);
	if (visible) { r = rect_of(splats[i]); }
	rects[i] = r;
}

@compute @workgroup_size(256)
fn compact(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = linear_id(gid, nwg);
	if (i >= C.n) { return; }
	if (culls[i] != 0u) { return; }
	let slot = flags[i];
	// cpu.depth_key of the project kernel's view depth
	let t = C.view * vec4<f32>(params[i].pos, 1.0);
	let dk = clamp(-t.z, C.near, C.far);
	let tk = log(dk / C.near) / log(C.far / C.near);
	keys[slot] = u32((1.0 - tk) * 65535.0 + 0.5);
	vals[slot] = i;
}

@compute @workgroup_size(1)
fn finish_compact() {
	let v = flags_total[0];
	args[0] = 0u;
	args[1] = v;
	// dispatch_2d of the count, as reproject_args
	let groups = (v + 255u) / 256u;
	let x = min(groups, 65535u);
	var y = 1u;
	if (x > 0u) { y = (groups + x - 1u) / x; }
	dispatch[0] = x;
	dispatch[1] = y;
	dispatch[2] = 1u;
}
`

STEP_BIN_WGSL :: `
struct Step_Params {
	tiles_x: u32,
	tiles_y: u32,
	capacity: u32,
	n: u32,
}

@group(0) @binding(0) var<uniform> SP: Step_Params;
@group(0) @binding(1) var<storage, read> args: array<u32>;         // [1] visible splats
@group(0) @binding(2) var<storage, read> order: array<u32>;        // splats, far to near
@group(0) @binding(3) var<storage, read> rects: array<vec2<u32>>;  // per splat
@group(0) @binding(4) var<storage, read_write> offsets: array<u32>; // tiles per sorted splat, then scanned
@group(0) @binding(5) var<storage, read> offsets_total: array<u32>;
@group(0) @binding(6) var<storage, read_write> pair_args: array<u32>; // [1] pairs used, [2] pairs wanted
@group(0) @binding(7) var<storage, read_write> pair_keys: array<u32>;
@group(0) @binding(8) var<storage, read_write> pair_vals: array<u32>;
@group(0) @binding(9) var<storage, read_write> ranges: array<u32>;

fn linear_id(gid: vec3<u32>, nwg: vec3<u32>) -> u32 {
	return gid.x + gid.y * nwg.x * 256u;
}

fn rect_unpack(r: vec2<u32>) -> vec4<i32> {
	return vec4<i32>(i32(r.x & 0xffffu), i32(r.x >> 16u), i32(r.y & 0xffffu), i32(r.y >> 16u));
}

@compute @workgroup_size(256)
fn count(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = linear_id(gid, nwg);
	if (i >= args[1]) { return; }
	var n = 0u;
	let r = rect_unpack(rects[order[i]]);
	if (r.z >= r.x && r.w >= r.y) { n = u32((r.z - r.x + 1) * (r.w - r.y + 1)); }
	offsets[i] = n;
}

// render/tiles.odin's finish_count: past the count, offsets is stale
@compute @workgroup_size(1)
fn finish() {
	let v = args[1];
	var wanted = offsets_total[0];
	if (v < SP.n) { wanted = offsets[v]; }
	pair_args[0] = 0u;
	pair_args[1] = min(wanted, SP.capacity);
	pair_args[2] = wanted;
}

@compute @workgroup_size(256)
fn emit(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = linear_id(gid, nwg);
	if (i >= args[1]) { return; }
	let s = order[i];
	let r = rect_unpack(rects[s]);
	var at = offsets[i];
	for (var y = r.y; y <= r.w; y++) {
		for (var x = r.x; x <= r.z; x++) {
			if (at < SP.capacity) {
				pair_keys[at] = u32(y) * SP.tiles_x + u32(x);
				pair_vals[at] = s;
			}
			at++;
		}
	}
}

// bound to the tile sort's output
@compute @workgroup_size(256)
fn find_ranges(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let j = linear_id(gid, nwg);
	let m = pair_args[1];
	if (j >= m) { return; }
	let tile = pair_keys[j];
	if (j == 0u || pair_keys[j - 1u] != tile) { ranges[2u * tile] = j; }
	if (j + 1u == m || pair_keys[j + 1u] != tile) { ranges[2u * tile + 1u] = j + 1u; }
}
`

Step_Params :: struct {
	tiles_x, tiles_y: u32,
	capacity:         u32,
	n:                u32,
}

Step_Pass :: enum {
	Project,
	Compact,
	Depth_Sort,
	Bin,
	Tile_Sort,
	Forward,
	Backward,
	Project_Back,
}

STEP_PASS_NAMES := [Step_Pass]string {
	.Project      = "project",
	.Compact      = "compact",
	.Depth_Sort   = "depth sort",
	.Bin          = "bin",
	.Tile_Sort    = "tile sort",
	.Forward      = "forward",
	.Backward     = "backward",
	.Project_Back = "project back",
}

Step :: struct {
	w, h, n:            u32,
	tiles_x, tiles_y:   u32,
	capacity:           u32,
	tp:                 Project,
	sh:                 ^Sh, // 0059: SH beside the colour; nil: base colour only
	refine:             ^Refine, // 0062: Brush's refine record; nil: none
	pose:               ^Pose_Sum, // the camera's gradient too; nil: not
	tb:                 Blend,
	step_params:        wgpu.Buffer,
	flags, keys, vals:  wgpu.Buffer,
	rects:              wgpu.Buffer,
	args, dispatch:     wgpu.Buffer,
	offsets:            wgpu.Buffer,
	pair_args:          wgpu.Buffer,
	pair_keys:          wgpu.Buffer,
	pair_vals:          wgpu.Buffer,
	ranges:             wgpu.Buffer,
	flag_scan:          render.Scan,
	offset_scan:        render.Scan,
	depth_sort:         render.Sort,
	tile_sort:          render.Sort,
	compact_module:     wgpu.ShaderModule,
	compact_bgl:        wgpu.BindGroupLayout,
	compact_pl:         wgpu.PipelineLayout,
	compact_group:      wgpu.BindGroup,
	flag, compact, finish_compact: wgpu.ComputePipeline,
	bin_module:         wgpu.ShaderModule,
	bin_bgl:            wgpu.BindGroupLayout,
	bin_pl:             wgpu.PipelineLayout,
	bin_emit_group:     wgpu.BindGroup, // pair buffers as emitted
	bin_sorted_group:   wgpu.BindGroup, // pair buffers as the tile sort leaves them
	count, finish, emit, find_ranges: wgpu.ComputePipeline,
	queries:            wgpu.QuerySet, // a begin and end per Step_Pass; nil without timestamps
	resolve:            wgpu.Buffer,
}

// The pairs the buffers hold per splat, as render/tiles.odin's; an overflow is
// counted (pair_args[2]) and fails the check.
step_capacity :: proc(g: ^gpu.Device, n: u32) -> u32 {
	return u32(min(u64(n) * render.PAIRS_PER_SPLAT, g.limits.maxStorageBufferBindingSize / 4, u64(max(u32))))
}

// n splats, a w x h image. The parameters go to st.tp.params, dL/dC to
// st.tb.dl_dc; the gradients come out in st.tp.grads. pairs: the tile pairs
// to hold, when a view is known to want more than step_capacity gives
// (train/photos.odin grows it); 0: step_capacity.
step_init :: proc(g: ^gpu.Device, n, w, h: u32, pairs: u32 = 0) -> (st: Step, ok: bool) {
	if !g.has_float_atomics do return st, false
	st.n, st.w, st.h = n, w, h
	st.tiles_x = (w + cpu.TILE - 1) / cpu.TILE
	st.tiles_y = (h + cpu.TILE - 1) / cpu.TILE
	st.capacity = step_capacity(g, n)
	if pairs > 0 do st.capacity = u32(min(u64(pairs), g.limits.maxStorageBufferBindingSize / 4))
	nn := u64(n)
	cap_ := u64(st.capacity)
	n_tiles := st.tiles_x * st.tiles_y

	st.tp = project_init(g, n) or_return
	storage :: proc(g: ^gpu.Device, label: string, size: u64, extra: wgpu.BufferUsageFlags = {}) -> wgpu.Buffer {
		return wgpu.DeviceCreateBuffer(g.device, &{label = label, usage = {.Storage, .CopySrc} + extra, size = max(size, 16)})
	}
	st.step_params = wgpu.DeviceCreateBuffer(g.device, &{label = "step params", usage = {.Uniform, .CopyDst}, size = size_of(Step_Params)})
	params := Step_Params{tiles_x = st.tiles_x, tiles_y = st.tiles_y, capacity = st.capacity, n = n}
	wgpu.QueueWriteBuffer(g.queue, st.step_params, 0, &params, size_of(params))
	st.flags = storage(g, "step flags", nn * 4)
	st.keys = storage(g, "step keys", nn * 4)
	st.vals = storage(g, "step values", nn * 4)
	st.rects = storage(g, "step rects", nn * 8)
	st.args = storage(g, "step args", 16)
	st.dispatch = storage(g, "step dispatch", 16, {.Indirect})
	st.offsets = storage(g, "step offsets", nn * 4)
	st.pair_args = storage(g, "step pair args", 16)
	st.pair_keys = storage(g, "step pair keys", cap_ * 4)
	st.pair_vals = storage(g, "step pair values", cap_ * 4)
	st.ranges = storage(g, "step ranges", u64(n_tiles) * 8, {.CopyDst})

	st.flag_scan = render.scan_init(g, st.flags, n) or_return
	st.offset_scan = render.scan_init(g, st.offsets, n) or_return
	st.depth_sort = render.sort_init(g, "train depth sort", n, st.keys, st.vals, st.args, cpu.DEPTH_KEY_BITS) or_return
	// as few bits as the tile count needs, in whole digits (tiles_init)
	tile_bits := max(int(32 - bits.count_leading_zeros(n_tiles - 1)), render.SORT_DIGIT_BITS)
	tile_bits = (tile_bits + render.SORT_DIGIT_BITS - 1) / render.SORT_DIGIT_BITS * render.SORT_DIGIT_BITS
	st.tile_sort = render.sort_init(g, "train tile sort", st.capacity, st.pair_keys, st.pair_vals, st.pair_args, tile_bits) or_return

	buf :: proc(binding: u32, kind: wgpu.BufferBindingType) -> wgpu.BindGroupLayoutEntry {
		return {binding = binding, visibility = {.Compute}, buffer = {type = kind}}
	}
	// compact
	st.compact_module = wgpu.DeviceCreateShaderModule(g.device, &{label = "train_step compact.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = STEP_COMPACT_WGSL}})
	ce := [12]wgpu.BindGroupLayoutEntry{
		buf(0, .Uniform), buf(1, .Uniform), buf(2, .ReadOnlyStorage), buf(3, .ReadOnlyStorage), buf(4, .ReadOnlyStorage),
		buf(5, .Storage), buf(6, .ReadOnlyStorage), buf(7, .Storage), buf(8, .Storage), buf(9, .Storage), buf(10, .Storage), buf(11, .Storage),
	}
	st.compact_bgl = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "step compact", entryCount = len(ce), entries = &ce[0]})
	st.compact_pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "step compact", bindGroupLayoutCount = 1, bindGroupLayouts = &st.compact_bgl})
	compute :: proc(g: ^gpu.Device, pl: wgpu.PipelineLayout, module: wgpu.ShaderModule, entry: string) -> wgpu.ComputePipeline {
		return wgpu.DeviceCreateComputePipeline(g.device, &{label = entry, layout = pl, compute = {module = module, entryPoint = entry}})
	}
	st.flag = compute(g, st.compact_pl, st.compact_module, "flag")
	st.compact = compute(g, st.compact_pl, st.compact_module, "compact")
	st.finish_compact = compute(g, st.compact_pl, st.compact_module, "finish_compact")
	cg := [12]wgpu.BindGroupEntry{
		{binding = 0, buffer = st.tp.camera, size = size_of(Camera)},
		{binding = 1, buffer = st.step_params, size = size_of(Step_Params)},
		{binding = 2, buffer = st.tp.params, size = nn * 64},
		{binding = 3, buffer = st.tp.splats, size = nn * SPLAT_BYTES},
		{binding = 4, buffer = st.tp.culls, size = nn * 4},
		{binding = 5, buffer = st.flags, size = nn * 4},
		{binding = 6, buffer = st.flag_scan.total, size = 4},
		{binding = 7, buffer = st.keys, size = nn * 4},
		{binding = 8, buffer = st.vals, size = nn * 4},
		{binding = 9, buffer = st.rects, size = nn * 8},
		{binding = 10, buffer = st.args, size = 16},
		{binding = 11, buffer = st.dispatch, size = 16},
	}
	st.compact_group = wgpu.DeviceCreateBindGroup(g.device, &{label = "step compact", layout = st.compact_bgl, entryCount = len(cg), entries = &cg[0]})

	// bin
	st.bin_module = wgpu.DeviceCreateShaderModule(g.device, &{label = "train_step bin.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = STEP_BIN_WGSL}})
	be := [10]wgpu.BindGroupLayoutEntry{
		buf(0, .Uniform), buf(1, .ReadOnlyStorage), buf(2, .ReadOnlyStorage), buf(3, .ReadOnlyStorage), buf(4, .Storage),
		buf(5, .ReadOnlyStorage), buf(6, .Storage), buf(7, .Storage), buf(8, .Storage), buf(9, .Storage),
	}
	st.bin_bgl = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "step bin", entryCount = len(be), entries = &be[0]})
	st.bin_pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "step bin", bindGroupLayoutCount = 1, bindGroupLayouts = &st.bin_bgl})
	st.count = compute(g, st.bin_pl, st.bin_module, "count")
	st.finish = compute(g, st.bin_pl, st.bin_module, "finish")
	st.emit = compute(g, st.bin_pl, st.bin_module, "emit")
	st.find_ranges = compute(g, st.bin_pl, st.bin_module, "find_ranges")
	if st.flag == nil || st.compact == nil || st.finish_compact == nil || st.count == nil || st.finish == nil || st.emit == nil || st.find_ranges == nil {
		fmt.eprintln("train step: no pipeline (the error is printed above)")
		return st, false
	}
	bin_group :: proc(g: ^gpu.Device, st: ^Step, keys, vals: wgpu.Buffer) -> wgpu.BindGroup {
		nn := u64(st.n)
		c := u64(st.capacity)
		e := [10]wgpu.BindGroupEntry{
			{binding = 0, buffer = st.step_params, size = size_of(Step_Params)},
			{binding = 1, buffer = st.args, size = 16},
			{binding = 2, buffer = st.depth_sort.out_vals, size = nn * 4},
			{binding = 3, buffer = st.rects, size = nn * 8},
			{binding = 4, buffer = st.offsets, size = nn * 4},
			{binding = 5, buffer = st.offset_scan.total, size = 4},
			{binding = 6, buffer = st.pair_args, size = 16},
			{binding = 7, buffer = keys, size = c * 4},
			{binding = 8, buffer = vals, size = c * 4},
			{binding = 9, buffer = st.ranges, size = u64(st.tiles_x * st.tiles_y) * 8},
		}
		return wgpu.DeviceCreateBindGroup(g.device, &{label = "step bin", layout = st.bin_bgl, entryCount = len(e), entries = &e[0]})
	}
	st.bin_emit_group = bin_group(g, &st, st.pair_keys, st.pair_vals)
	st.bin_sorted_group = bin_group(g, &st, st.tile_sort.out_keys, st.tile_sort.out_vals)

	// the blend on the projected float splats, its gradients into the sums
	// the projection's backward reads; tp.params stands in for the viewer's
	// projected splats, which from_projected (not run here) would read
	st.tb = blend_init_on(g, {
		w = w, h = h, n = n, tiles_x = st.tiles_x, tiles_y = st.tiles_y,
		projected = st.tp.params, splats = st.tp.splats, pair_vals = st.tile_sort.out_vals, capacity = st.capacity,
		ranges = st.ranges, grads = st.tp.blend_grads,
	}) or_return

	if g.has_timestamps {
		st.queries = wgpu.DeviceCreateQuerySet(g.device, &{label = "step pass times", type = .Timestamp, count = 2 * len(Step_Pass)})
		st.resolve = wgpu.DeviceCreateBuffer(g.device, &{label = "step timestamp resolve", usage = {.QueryResolve, .CopySrc}, size = 2 * len(Step_Pass) * 8})
	}
	return st, true
}

step_set :: proc(g: ^gpu.Device, st: ^Step, cam: cpu.Project_Camera, background: [3]f32, alpha_max: f32) {
	assert(u32(cam.screen.x) == st.w && u32(cam.screen.y) == st.h, "the camera's screen is the step's image")
	project_set_camera(g, &st.tp, cam)
	blend_set(g, &st.tb, background, alpha_max)
}

// One step, each pass timed when the adapter has timestamps; then the
// queries resolved into st.resolve.
// With a Fit, the loss (train/fit.odin) writes dL/dC after the
// forward pass, and Adam updates the parameters after the projection's
// backward.
// forward_only: the image alone, up to the forward pass (no times resolved).
// adam false (0075): the loss and the gradients, the parameters left as they
// are (the sensitivity score's pass, train/lod.odin).
step_encode :: proc(st: ^Step, enc: wgpu.CommandEncoder, fit: ^Fit = nil, forward_only := false, adam := true) {
	writes: wgpu.PassTimestampWrites
	begin :: proc(st: ^Step, enc: wgpu.CommandEncoder, which: Step_Pass, writes: ^wgpu.PassTimestampWrites) -> wgpu.ComputePassEncoder {
		desc := wgpu.ComputePassDescriptor{label = "train step"}
		if st.queries != nil {
			writes^ = {querySet = st.queries, beginningOfPassWriteIndex = u32(2 * int(which)), endOfPassWriteIndex = u32(2 * int(which) + 1)}
			desc.timestampWrites = writes
		}
		return wgpu.CommandEncoderBeginComputePass(enc, &desc)
	}
	end :: proc(pass: wgpu.ComputePassEncoder) {
		wgpu.ComputePassEncoderEnd(pass)
		wgpu.ComputePassEncoderRelease(pass)
	}
	nx, ny := gpu.dispatch_2d(st.n, 256)

	pass := begin(st, enc, .Project, &writes)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, st.tp.group)
	wgpu.ComputePassEncoderSetPipeline(pass, st.tp.project)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
	if st.sh != nil do sh_encode_forward(st.sh, pass)
	end(pass)

	pass = begin(st, enc, .Compact, &writes)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, st.compact_group)
	wgpu.ComputePassEncoderSetPipeline(pass, st.flag)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
	render.scan_record(&st.flag_scan, pass)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, st.compact_group)
	wgpu.ComputePassEncoderSetPipeline(pass, st.compact)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
	wgpu.ComputePassEncoderSetPipeline(pass, st.finish_compact)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, 1, 1, 1)
	end(pass)

	pass = begin(st, enc, .Depth_Sort, &writes)
	render.sort_record(&st.depth_sort, pass)
	end(pass)

	pass = begin(st, enc, .Bin, &writes)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, st.bin_emit_group)
	wgpu.ComputePassEncoderSetPipeline(pass, st.count)
	wgpu.ComputePassEncoderDispatchWorkgroupsIndirect(pass, st.dispatch, 0)
	render.scan_record(&st.offset_scan, pass)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, st.bin_emit_group)
	wgpu.ComputePassEncoderSetPipeline(pass, st.finish)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, 1, 1, 1)
	wgpu.ComputePassEncoderSetPipeline(pass, st.emit)
	wgpu.ComputePassEncoderDispatchWorkgroupsIndirect(pass, st.dispatch, 0)
	end(pass)

	pass = begin(st, enc, .Tile_Sort, &writes)
	render.sort_record(&st.tile_sort, pass)
	end(pass)

	wgpu.CommandEncoderClearBuffer(enc, st.ranges, 0, u64(st.tiles_x * st.tiles_y) * 8)
	wgpu.CommandEncoderClearBuffer(enc, st.tb.drawn, 0, max(u64(st.n), 1) * 4)
	pass = begin(st, enc, .Forward, &writes)

	px, py := gpu.dispatch_2d(st.capacity, 256)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, st.bin_sorted_group)
	wgpu.ComputePassEncoderSetPipeline(pass, st.find_ranges)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, px, py, 1)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, st.tb.group)
	wgpu.ComputePassEncoderSetPipeline(pass, st.tb.forward)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, st.tiles_x, st.tiles_y, 1)
	end(pass)

	if forward_only do return
	if fit != nil do loss_encode(fit, enc)

	wgpu.CommandEncoderClearBuffer(enc, st.tp.blend_grads, 0, u64(st.n) * GRAD_FLOATS * 4)
	if st.tb.refine_on do wgpu.CommandEncoderClearBuffer(enc, st.tb.refine_step, 0, u64(st.n) * 4)
	pass = begin(st, enc, .Backward, &writes)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, st.tb.group)
	wgpu.ComputePassEncoderSetPipeline(pass, st.tb.backward)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, st.tiles_x, st.tiles_y, 1)
	end(pass)

	pass = begin(st, enc, .Project_Back, &writes)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, st.tp.group)
	wgpu.ComputePassEncoderSetPipeline(pass, st.tp.back)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
	if st.sh != nil do sh_encode_back(st.sh, pass)
	if st.refine != nil do refine_encode_gather(st.refine, pass)
	end(pass)

	if st.pose != nil do pose_sum_encode(st.pose, enc)
	if fit != nil && adam do adam_encode(fit, enc)
	if fit != nil && adam && st.sh != nil do sh_encode_adam(st.sh, enc)

	if st.queries != nil do wgpu.CommandEncoderResolveQuerySet(enc, st.queries, 0, 2 * len(Step_Pass), st.resolve, 0)
}

step_destroy :: proc(st: ^Step) {
	blend_destroy(&st.tb)
	project_destroy(&st.tp)
	render.scan_destroy(&st.flag_scan)
	render.scan_destroy(&st.offset_scan)
	render.sort_destroy(&st.depth_sort)
	render.sort_destroy(&st.tile_sort)
	for gr in ([]wgpu.BindGroup{st.compact_group, st.bin_emit_group, st.bin_sorted_group}) do if gr != nil do wgpu.BindGroupRelease(gr)
	for pp in ([]wgpu.ComputePipeline{st.flag, st.compact, st.finish_compact, st.count, st.finish, st.emit, st.find_ranges}) do if pp != nil do wgpu.ComputePipelineRelease(pp)
	for pl in ([]wgpu.PipelineLayout{st.compact_pl, st.bin_pl}) do if pl != nil do wgpu.PipelineLayoutRelease(pl)
	for l in ([]wgpu.BindGroupLayout{st.compact_bgl, st.bin_bgl}) do if l != nil do wgpu.BindGroupLayoutRelease(l)
	for m in ([]wgpu.ShaderModule{st.compact_module, st.bin_module}) do if m != nil do wgpu.ShaderModuleRelease(m)
	for b in ([]wgpu.Buffer{st.step_params, st.flags, st.keys, st.vals, st.rects, st.args, st.dispatch, st.offsets, st.pair_args, st.pair_keys, st.pair_vals, st.ranges, st.resolve}) do gpu.release_buffer(b)
	if st.queries != nil do wgpu.QuerySetRelease(st.queries)
	st^ = {}
}

// Steps timed after the warm-up; the pass times are their means.
STEP_WARMUP :: 2
STEP_RUNS :: 10
// Splats whose GPU key may be one step from the CPU's own: the f32 log
// rounds across a step for 0.1 to 0.4% of the synthetic scene's splats.
STEP_KEYS_SHARE :: 1e-2
// Each group's L2 error over all splats is printed but does not fail the
// check, unlike check train's and check trainproj's. Here the blend draws
// the GPU's own f32 projection, not the same splats as the CPU: a fragment
// near a hard edge (the quad's radius, the 1/255 cut, the stop) can be kept
// on one side only, and a few splats then carry a whole fragment's
// difference, which decides the L2 alone: 7e-4 for the position in the
// synthetic scene's orbit view, 1.2e-2 for the rotation in the home
// capture's inside view at --keep 0.5 with 0.055% of splats off. Every
// break tried fails the share of splats instead, the closest at 3%.

// step_check's state: the step on the cloud's splats from cam, what it
// read back, and what each comparison leaves the summary.
@(private = "file")
Step_Check :: struct {
	g:            ^gpu.Device,
	cam:          cpu.Project_Camera,
	name:         string,
	alpha_max:    f32,
	step:         int,
	params:       []Splat_32,
	n:            int,
	w:            int,
	h:            int,
	st:           Step,
	bg:           [3]f32,
	rf:           Refine,
	pose:         Pose_Sum,
	weights:      [][4]f32,
	nn:           u64,
	off_args:     u64,
	off_pairs:    u64,
	off_keys:     u64,
	off_vals:     u64,
	off_culls:    u64,
	off_img:      u64,
	off_grads:    u64,
	off_rstep:    u64,
	off_rec:      u64,
	off_drawn:    u64,
	size:         u64,
	rb:           wgpu.Buffer,
	visible:      int,
	pairs_used:   int,
	pairs_wanted: int,
	gkeys:        []u32,
	gvals:        []u32,
	gculls:       []u32,
	gimg:         [][4]f32,
	ggrad:        []Splat_32,
	grstep:       []f32,
	grec:         [][4]f32,
	gdrawn:       []u32,
	sorted:       bool,
	stable:       bool,
	splats64:     []cpu.Train_Splat,
	keys_differ:  int,
	key_worst:    u32,
	sort_keys:    []u32,
	ref:          cpu.Train_Step,
	cpu_ms:       f64,
	culls_differ: int,
	order_equal:  bool,
	img_max:      f64,
	img_over:     int,
	diff2:        [5]f64,
	ref2:         [5]f64,
	bad:          int,
	huge:         int,
	bad_by:       [4]int,
	refine_ok:    bool,
	drawn_ok:     bool,
	pose_ok:      bool,
	order_ok:     bool,
	pairs_ok:     bool,
	img_ok:       bool,
	grads_ok:     bool,
}

@(private = "file")
STEP_CHECK_SOLID :: 0.5

@(private = "file")
step_check_destroy :: proc(sc: ^Step_Check) {
	cpu.train_step_destroy(&sc.ref)
	delete(sc.sort_keys)
	delete(sc.splats64)
	gpu.release_buffer(sc.rb)
	delete(sc.weights)
	refine_destroy(&sc.rf)
	pose_sum_destroy(&sc.pose)
	step_destroy(&sc.st)
	delete(sc.params)
}

// --check: one training step on the cloud's splats (as project_check
// makes them: quaternions of length 0.5 to 1.5, every other splat thin) for
// one camera, against cpu.train_step with the same alpha_max and dL/dC
// (check_weight):
//   culls and visible count
//   keys     per splat, the GPU's sorted key against cpu.train_depth_key:
//            at most one step off, for at most STEP_KEYS_SHARE
//   order    sorted, stable, and entry for entry what the CPU's stable sort
//            makes of the GPU's keys: the compaction and the sort exactly
//   then cpu.train_step on the GPU's keys, so that a key a step off does
//   not reorder the CPU's blend:
//   image    as check train
//   grads    each splat's 14 gradients judged as vectors (position, shape,
//            opacity, colour) as check trainproj does
//   pairs    an overflow of the pair buffers fails
// then the step timed per pass on the GPU, the mean of STEP_RUNS.
// The whole cloud when its parameters fit one binding, else every k-th.
step_check :: proc(g: ^gpu.Device, cloud: []cpu.Packed_Splat, cam: cpu.Project_Camera, name: string, alpha_max := f32(cpu.ALPHA_MAX_TRAIN)) -> bool {
	sc_state := Step_Check{g = g, cam = cam, name = name, alpha_max = alpha_max}
	sc := &sc_state
	defer step_check_destroy(sc)
	if len(cloud) == 0 do return true
	if !sc.g.has_float_atomics {
		check.headline("check step     %-8s skipped: no f32 atomics on this adapter", sc.name)
		return true
	}
	limit := int(sc.g.limits.maxStorageBufferBindingSize / 64)
	sc.step = max(1, (len(cloud) + limit - 1) / limit)
	sc.params = check_splats(cloud, sc.step)
	sc.n = len(sc.params)
	sc.w, sc.h = int(sc.cam.screen.x), int(sc.cam.screen.y)

	ok: bool
	sc.st, ok = step_init(sc.g, u32(sc.n), u32(sc.w), u32(sc.h))
	if !ok do return false
	bg8 := render.BACKGROUND
	sc.bg = [3]f32{f32(bg8.r), f32(bg8.g), f32(bg8.b)} / 255
	sc.st.tb.solid = STEP_CHECK_SOLID * f32(sc.w * sc.h) // --photo-solid's price as well, as large as the dL/dC
	step_set(sc.g, &sc.st, sc.cam, sc.bg, sc.alpha_max)
	// 0071: with no 1024 px cap the splats by the inside camera want more
	// pairs than step_capacity's share: grow to what a forward wants,
	// as train/photos.odin does for a photo
	{
		wgpu.QueueWriteBuffer(sc.g.queue, sc.st.tp.params, 0, raw_data(sc.params), uint(sc.n * 64))
		prb := wgpu.DeviceCreateBuffer(sc.g.device, &{label = "step check pairs", usage = {.MapRead, .CopyDst}, size = 16})
		defer gpu.release_buffer(prb)
		penc := wgpu.DeviceCreateCommandEncoder(sc.g.device, nil)
		step_encode(&sc.st, penc, nil, true)
		wgpu.CommandEncoderCopyBufferToBuffer(penc, sc.st.pair_args, 0, prb, 0, 16)
		gpu.submit_wait(sc.g, penc, true)
		if !gpu.map_wait(sc.g, prb, 16) do return false
		wanted := wgpu.BufferGetConstMappedRangeSlice(prb, 0, 4, u32)[2]
		wgpu.BufferUnmap(prb)
		if wanted > sc.st.capacity {
			step_destroy(&sc.st)
			sc.st = step_init(sc.g, u32(sc.n), u32(sc.w), u32(sc.h), wanted + wanted / 4) or_return
			sc.st.tb.solid = STEP_CHECK_SOLID * f32(sc.w * sc.h)
			step_set(sc.g, &sc.st, sc.cam, sc.bg, sc.alpha_max)
		}
	}
	// 0062: Brush's refine record, gathered after each of the two steps
	sc.rf = refine_init(sc.g, &sc.st) or_return
	sc.st.refine = &sc.rf
	sc.pose = pose_sum_init(sc.g, &sc.st.tp) or_return
	sc.st.pose = &sc.pose
	sc.weights = make([][4]f32, sc.w * sc.h)
	for y in 0 ..< sc.h do for x in 0 ..< sc.w {
		c := check_weight(x, y)
		sc.weights[y * sc.w + x] = {c.r, c.g, c.b, 0}
	}
	wgpu.QueueWriteBuffer(sc.g.queue, sc.st.tb.dl_dc, 0, raw_data(sc.weights), uint(len(sc.weights) * 16))
	wgpu.QueueWriteBuffer(sc.g.queue, sc.st.tp.params, 0, raw_data(sc.params), uint(sc.n * 64))

	sc.nn = u64(sc.n)
	sc.off_args = u64(0)
	sc.off_pairs = sc.off_args + 16
	sc.off_keys = sc.off_pairs + 16
	sc.off_vals = sc.off_keys + sc.nn * 4
	sc.off_culls = sc.off_vals + sc.nn * 4
	sc.off_img = sc.off_culls + sc.nn * 4
	sc.off_grads = sc.off_img + u64(sc.w * sc.h) * 16
	sc.off_rstep = sc.off_grads + sc.nn * 64
	sc.off_rec = sc.off_rstep + sc.nn * 4
	sc.off_drawn = sc.off_rec + sc.nn * 16
	sc.size = sc.off_drawn + sc.nn * 4
	sc.rb = wgpu.DeviceCreateBuffer(sc.g.device, &{label = "train step readback", usage = {.MapRead, .CopyDst}, size = sc.size})
	step_check_run(sc) or_return
	step_check_keys(sc) or_return
	step_check_cpu(sc) or_return
	step_check_sort(sc) or_return
	step_check_image(sc) or_return
	step_check_gradients(sc) or_return
	step_check_pose(sc) or_return
	step_check_refine(sc) or_return
	step_check_timing(sc) or_return
	return sc.order_ok && sc.pairs_ok && sc.img_ok && sc.grads_ok && sc.refine_ok && sc.drawn_ok && sc.pose_ok

}

// The two steps, the second the one checked, and what they leave read back.
@(private = "file")
step_check_run :: proc(sc: ^Step_Check) -> bool {
	// Two steps: the checked one starts from what a step leaves (the
	// gradient sums full), not from zeroed buffers. (The ranges' clear is
	// not checkable: a stale range points at splats binned to other tiles,
	// which the fragment rule drops at every pixel here; it only costs time.)
	enc := wgpu.DeviceCreateCommandEncoder(sc.g.device, nil)
	step_encode(&sc.st, enc)
	step_encode(&sc.st, enc)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, sc.st.args, 0, sc.rb, sc.off_args, 16)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, sc.st.pair_args, 0, sc.rb, sc.off_pairs, 16)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, sc.st.depth_sort.out_keys, 0, sc.rb, sc.off_keys, sc.nn * 4)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, sc.st.depth_sort.out_vals, 0, sc.rb, sc.off_vals, sc.nn * 4)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, sc.st.tp.culls, 0, sc.rb, sc.off_culls, sc.nn * 4)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, sc.st.tb.image, 0, sc.rb, sc.off_img, u64(sc.w * sc.h) * 16)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, sc.st.tp.grads, 0, sc.rb, sc.off_grads, sc.nn * 64)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, sc.st.tb.refine_step, 0, sc.rb, sc.off_rstep, sc.nn * 4)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, sc.rf.record, 0, sc.rb, sc.off_rec, sc.nn * 16)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, sc.st.tb.drawn, 0, sc.rb, sc.off_drawn, sc.nn * 4)
	cmd := wgpu.CommandEncoderFinish(enc, nil)
	wgpu.QueueSubmit(sc.g.queue, {cmd})
	wgpu.CommandBufferRelease(cmd)
	wgpu.CommandEncoderRelease(enc)
	if !gpu.map_wait(sc.g, sc.rb, sc.size) {
		fmt.eprintln("train step check: readback failed")
		return false
	}
	bytes := wgpu.BufferGetConstMappedRange(sc.rb, 0, uint(sc.size))
	words := ([^]u32)(&bytes[sc.off_args])
	sc.visible = int(words[1])
	sc.pairs_used = int(([^]u32)(&bytes[sc.off_pairs])[1])
	sc.pairs_wanted = int(([^]u32)(&bytes[sc.off_pairs])[2])
	sc.gkeys = ([^]u32)(&bytes[sc.off_keys])[:min(sc.visible, sc.n)]
	sc.gvals = ([^]u32)(&bytes[sc.off_vals])[:min(sc.visible, sc.n)]
	sc.gculls = ([^]u32)(&bytes[sc.off_culls])[:sc.n]
	sc.gimg = ([^][4]f32)(&bytes[sc.off_img])[:sc.w * sc.h]
	sc.ggrad = ([^]Splat_32)(&bytes[sc.off_grads])[:sc.n]
	sc.grstep = ([^]f32)(&bytes[sc.off_rstep])[:sc.n]
	sc.grec = ([^][4]f32)(&bytes[sc.off_rec])[:sc.n]
	sc.gdrawn = ([^]u32)(&bytes[sc.off_drawn])[:sc.n]
	return true
}

// Each splat's depth key: the GPU's where it sorted, the CPU's elsewhere.
@(private = "file")
step_check_keys :: proc(sc: ^Step_Check) -> bool {
	// The GPU's key of each splat it sorted; the CPU's own for any other
	NO_KEY :: max(u32)
	gkey := make([]u32, sc.n)
	defer delete(gkey)
	for &k in gkey do k = NO_KEY
	sc.sorted, sc.stable = true, true
	for v, k in sc.gvals {
		if int(v) >= sc.n {
			sc.sorted = false
			continue
		}
		gkey[v] = sc.gkeys[k]
		if k > 0 {
			if sc.gkeys[k] < sc.gkeys[k - 1] do sc.sorted = false
			if sc.gkeys[k] == sc.gkeys[k - 1] && v <= sc.gvals[k - 1] do sc.stable = false
		}
	}
	sc.splats64 = make([]cpu.Train_Splat, sc.n)
	for p, i in sc.params do sc.splats64[i] = splat_64(p)
	sc.keys_differ, sc.key_worst = 0, u32(0)
	sc.sort_keys = make([]u32, sc.n)
	for s, i in sc.splats64 {
		own := cpu.train_depth_key(s, sc.cam)
		sc.sort_keys[i] = own
		if gkey[i] == NO_KEY do continue
		sc.sort_keys[i] = gkey[i]
		if gkey[i] != own {
			sc.keys_differ += 1
			sc.key_worst = max(sc.key_worst, max(gkey[i], own) - min(gkey[i], own))
		}
	}
	return true
}

// cpu.train_step on the same splats, in the GPU's order.
@(private = "file")
step_check_cpu :: proc(sc: ^Step_Check) -> bool {
	// the CPU's step on the same splats, sorted by the GPU's keys
	dl := make([][3]f64, sc.w * sc.h)
	defer delete(dl)
	for c, i in sc.weights do dl[i] = {f64(c.r), f64(c.g), f64(c.b)}
	bg64 := [3]f64{f64(sc.bg.r), f64(sc.bg.g), f64(sc.bg.b)}
	t0 := time.tick_now()
	sc.ref = cpu.train_step(sc.splats64, sc.cam, bg64, f64(sc.alpha_max), dl, sc.sort_keys, solid = STEP_CHECK_SOLID)
	sc.cpu_ms = time.duration_milliseconds(time.tick_since(t0))

	sc.culls_differ = 0
	for c, i in sc.ref.culls do if u32(c) != sc.gculls[i] do sc.culls_differ += 1
	return true
}

// The compaction and the sort against the CPU's stable sort.
@(private = "file")
step_check_sort :: proc(sc: ^Step_Check) -> bool {
	// the compaction and the sort: entry for entry the CPU's stable sort of
	// the same keys
	sc.order_equal = len(sc.gvals) == len(sc.ref.order)
	if sc.order_equal do for v, k in sc.gvals do if v != sc.ref.order[k] {
		sc.order_equal = false
		break
	}
	return true
}

// The image against the CPU's.
@(private = "file")
step_check_image :: proc(sc: ^Step_Check) -> bool {
	// image
	sc.img_over = 0
	for c, i in sc.ref.image do for k in 0 ..< 3 {
		d := abs(f64(sc.gimg[i][k]) - c[k])
		sc.img_max = max(sc.img_max, d)
		if d > BLEND_IMAGE_TOLERANCE do sc.img_over += 1
	}
	return true
}

// The gradients against the CPU's, splat by splat.
@(private = "file")
step_check_gradients :: proc(sc: ^Step_Check) -> bool {
	// gradients, per splat as vectors (project_check's measure)
	JUDGED :: [4][2]int{{0, 3}, {3, 10}, {10, 11}, {11, 14}}
	GROUPS :: [5][2]int{{0, 3}, {3, 6}, {6, 10}, {10, 11}, {11, 14}}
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

	q_len :: proc(s: cpu.Train_Splat) -> f64 {
		return math.sqrt(s.rot[0] * s.rot[0] + s.rot[1] * s.rot[1] + s.rot[2] * s.rot[2] + s.rot[3] * s.rot[3])
	}
	jbig: [4]f64
	for i in sc.ref.order {
		wv := judged(sc.ref.grads[i], q_len(sc.splats64[i]))
		for gr, gi in JUDGED do jbig[gi] = max(jbig[gi], norm(wv[gr[0]:gr[1]]))
	}
	sc.bad, sc.huge = 0, 0
	// 0071: with no 1024 px cap, a splat right by the camera can be tens of
	// thousands of pixels wide with its centre screens away. Its f32
	// projection keeps too few bits for its gradient to match f64's (Brush's
	// f32 has the same), so a splat over HUGE_SCREENS screens wide is
	// counted and left out of the per-splat judgement (the L2 keeps it)
	for i in sc.ref.order {
		if sc.gculls[i] != 0 do continue
		gg := splat_64(sc.ggrad[i])
		got := ([^]f64)(&gg)
		want := ([^]f64)(&sc.ref.grads[i])
		for gr, gi in GROUPS do for j in gr[0] ..< gr[1] {
			d := got[j] - want[j]
			sc.diff2[gi] += d * d
			sc.ref2[gi] += want[j] * want[j]
		}
		if sc.ref.blend[i].radius > STEP_CHECK_HUGE_SCREENS * f64(max(sc.w, sc.h)) {
			sc.huge += 1
			continue
		}
		ql := q_len(sc.splats64[i])
		wv, gv := judged(sc.ref.grads[i], ql), judged(gg, ql)
		splat_bad := false
		for gr, gi in JUDGED {
			dv: [14]f64
			for j in gr[0] ..< gr[1] do dv[j] = gv[j] - wv[j]
			if norm(dv[gr[0]:gr[1]]) / max(norm(wv[gr[0]:gr[1]]), 1e-3 * jbig[gi], 1e-30) > PROJECT_GRAD_TOLERANCE {
				sc.bad_by[gi] += 1
				splat_bad = true
			}
		}
		if splat_bad do sc.bad += 1
	}
	return true
}

// The camera's gradient (train/pose.odin): the GPU's six sums, after two
// steps, against cpu.pose_gradient on the GPU's own gradients in f64 (those
// are checked above). A sum may be small beside its terms, so it is judged
// against a millionth of their sizes and a thousandth of the largest.
@(private = "file")
step_check_pose :: proc(sc: ^Step_Check) -> bool {
	got := pose_sum_read(sc.g, &sc.pose) or_return
	grads := make([]cpu.Train_Grad, sc.n)
	defer delete(grads)
	for i in 0 ..< sc.n do if sc.gculls[i] == 0 do grads[i] = splat_64(sc.ggrad[i])
	e := cpu.camera_eye(sc.cam.view)
	eye := [3]f64{f64(e.x), f64(e.y), f64(e.z)}
	want := cpu.pose_gradient(sc.splats64, grads, eye)
	terms: [2]f64
	for i in 0 ..< sc.n {
		one := cpu.pose_gradient(sc.splats64[i:i + 1], grads[i:i + 1], eye)
		terms[0] += max(abs(one[0]), abs(one[1]), abs(one[2]))
		terms[1] += max(abs(one[3]), abs(one[4]), abs(one[5]))
	}
	sc.pose_ok = true
	worst: f64
	for k in 0 ..< 6 {
		big := max(abs(want[k / 3 * 3]), abs(want[k / 3 * 3 + 1]), abs(want[k / 3 * 3 + 2]))
		off := abs(got[k] - want[k])
		worst = max(worst, off / max(big, 1e-30))
		if !(off <= 1e-6 * terms[k / 3] + 1e-3 * big) do sc.pose_ok = false
	}
	check.line("check step     %-8s the camera's gradient (turn, shift) vs the sum in f64: %.4g %.4g %.4g, %.4g %.4g %.4g, at most %.1e of the largest off  |  %s", sc.name, got[0], got[1], got[2], got[3], got[4], got[5], worst, "ok" if sc.pose_ok else "MISMATCH")
	return true
}

// Brush's refine weight and record against the CPU's.
@(private = "file")
step_check_refine :: proc(sc: ^Step_Check) -> bool {
	// 0062: the refine weight of the step against the CPU's (a sum of
	// positive terms per splat: judged against itself, and 1e-3 of the
	// largest for the small), and the record after two equal steps: the
	// weight the step's within REFINE_MAX_SLACK (a max, not a sum),
	// seen 2 for those the forward drew (the GPU's tb.drawn, itself checked
	// against cpu.blend_forward's drawn: a splat at the 1/255 edge may go
	// either way in f32) and 0 for the rest, the extent the CPU's of the
	// CPU's projection
	rw_big: f64
	for i in sc.ref.order do rw_big = max(rw_big, sc.ref.refine[i])
	rw_bad, rec_bad, ext_bad := 0, 0, 0
	drawn_differ, drawn_count, drawn_gpu := 0, 0, 0
	for i in 0 ..< sc.n {
		if sc.ref.drawn[i] do drawn_count += 1
		if sc.gdrawn[i] != 0 do drawn_gpu += 1
		if (sc.gdrawn[i] != 0) != sc.ref.drawn[i] do drawn_differ += 1
	}
	rw_worst, ext_worst: f64
	for i in 0 ..< sc.n {
		if sc.gculls[i] != 0 {
			if sc.grec[i] != {} do rec_bad += 1
			continue
		}
		want := sc.ref.refine[i]
		e := abs(f64(sc.grstep[i]) - want) / max(want, 1e-3 * rw_big, 1e-30)
		rw_worst = max(rw_worst, e)
		if e > REFINE_TOLERANCE do rw_bad += 1
		// the max of the two steps' weights: the second's, or the first's a few
		// ulps above it (the atomics' order changes the sum's last bits); a
		// sum would be twice it
		rx, rs := f64(sc.grec[i].x), f64(sc.grstep[i])
		want_seen := f32(2 if sc.gdrawn[i] != 0 else 0)
		if rx < rs || rx > rs * (1 + REFINE_MAX_SLACK) + 1e-30 || sc.grec[i].y != want_seen {
			if rec_bad < 4 do fmt.printfln("check step     %-8s refine record off: splat %d, weight %.9g, step %.9g (x%.6f), seen %v", sc.name, i, rx, rs, rx / max(rs, 1e-300), sc.grec[i].y)
			rec_bad += 1
		}
		ew := sc.ref.extent[i]
		ee := abs(f64(sc.grec[i].z) - ew) / max(ew, 1e-6)
		ext_worst = max(ext_worst, ee)
		if ee > REFINE_TOLERANCE do ext_bad += 1
	}
	sc.refine_ok = f64(rw_bad) <= PROJECT_BAD_SHARE * f64(max(len(sc.ref.order), 1)) && rec_bad == 0 && f64(ext_bad) <= PROJECT_BAD_SHARE * f64(max(len(sc.ref.order), 1)) && rw_big > 0
	sc.drawn_ok = f64(drawn_differ) <= PROJECT_BAD_SHARE * f64(max(len(sc.ref.order), 1)) && drawn_count > 0
	wgpu.BufferUnmap(sc.rb)
	l2: [5]f64
	l2_worst: f64
	for gi in 0 ..< 5 {
		l2[gi] = math.sqrt(sc.diff2[gi] / max(sc.ref2[gi], 1e-300))
		l2_worst = max(l2_worst, l2[gi])
	}

	share := f64(max(len(sc.ref.order), 1))
	channels := sc.w * sc.h * 3
	sc.order_ok = sc.culls_differ * 1000 <= sc.n && sc.visible == len(sc.ref.order) && sc.sorted && sc.stable && sc.order_equal && f64(sc.keys_differ) <= STEP_KEYS_SHARE * share && sc.key_worst <= 1
	sc.pairs_ok = sc.pairs_wanted <= int(sc.st.capacity)
	sc.img_ok = sc.img_over * 1000 <= channels && sc.img_max <= 0.05
	sc.grads_ok = f64(sc.bad) <= PROJECT_BAD_SHARE * share
	check.line(
		"check step     %-8s refine (Brush's record, 0062): the step's weight vs cpu: %d over %.0e (worst %.1e, the largest %.2e)  |  after 2 equal steps: %d records not the step's weight (within %.0e) and seen 2 if drawn, else 0  |  extent: %d over (worst %.1e)  |  %s",
		sc.name, rw_bad, REFINE_TOLERANCE, rw_worst, rw_big, rec_bad, REFINE_MAX_SLACK, ext_bad, ext_worst, "ok" if sc.refine_ok else "MISMATCH",
	)
	check.line(
		"check step     %-8s drawn (Brush's visible): gpu %d, cpu.blend_forward %d of %d visible, %d differ  |  %s",
		sc.name, drawn_gpu, drawn_count, len(sc.ref.order), drawn_differ, "ok" if sc.drawn_ok else "MISMATCH",
	)

	check.line(
		"check step     %-8s %d splats (every %d), visible gpu %d cpu %d, culls differ %d  |  keys vs cpu.train_depth_key: %d differ (%.3f%%, by at most %d)  |  order: sorted %v, stable %v, %s the CPU's sort of the same keys  |  %d pairs (capacity %d)  |  %s",
		sc.name, sc.n, sc.step, sc.visible, len(sc.ref.order), sc.culls_differ, sc.keys_differ, 100 * f64(sc.keys_differ) / f64(max(len(sc.ref.order), 1)), sc.key_worst, sc.sorted, sc.stable, "equal to" if sc.order_equal else "NOT equal to",
		sc.pairs_wanted, sc.st.capacity, "ok" if sc.order_ok && sc.pairs_ok else "MISMATCH",
	)
	check.line(
		"check step     %-8s alpha_max %.2f  |  image vs cpu.train_step on the same keys: max %.1e, %.3f%% of channels over %.0e  |  %s",
		sc.name, sc.alpha_max, sc.img_max, 100 * f64(sc.img_over) / f64(channels), BLEND_IMAGE_TOLERANCE, "ok" if sc.img_ok else "MISMATCH",
	)
	check.line(
		"check step     %-8s gradients vs cpu.train_step on the same keys: %d splats (%.3f%%) over %.0e relative (%s %d, %s %d, %s %d, %s %d), %d over %d screens wide not judged; L2 error (not judged) %s %.1e, %s %.1e, %s %.1e, %s %.1e, %s %.1e  |  %s",
		sc.name, sc.bad, 100 * f64(sc.bad) / share, PROJECT_GRAD_TOLERANCE,
		STEP_CHECK_JUDGED_NAMES[0], sc.bad_by[0], STEP_CHECK_JUDGED_NAMES[1], sc.bad_by[1], STEP_CHECK_JUDGED_NAMES[2], sc.bad_by[2], STEP_CHECK_JUDGED_NAMES[3], sc.bad_by[3], sc.huge, STEP_CHECK_HUGE_SCREENS,
		STEP_CHECK_GROUP_NAMES[0], l2[0], STEP_CHECK_GROUP_NAMES[1], l2[1], STEP_CHECK_GROUP_NAMES[2], l2[2], STEP_CHECK_GROUP_NAMES[3], l2[3], STEP_CHECK_GROUP_NAMES[4], l2[4], "ok" if sc.grads_ok else "MISMATCH",
	)
	_ = sc.pairs_used
	worst_group := 0
	group_names := STEP_CHECK_GROUP_NAMES
	for gi in 0 ..< 5 do if l2[gi] > l2[worst_group] do worst_group = gi
	check.headline(
		"check step     %-8s %s  |  %d splats, %d visible, %d pairs  |  keys %.3f%% a step off, order %s  |  image max %.1e  |  grads %.3f%% of splats off, L2 at most %.1e (%s)  |  refine %.1e, extent %.1e",
		sc.name, "ok" if sc.order_ok && sc.pairs_ok && sc.img_ok && sc.grads_ok && sc.refine_ok && sc.drawn_ok && sc.pose_ok else "MISMATCH", sc.n, sc.visible, sc.pairs_wanted,
		100 * f64(sc.keys_differ) / share, "equal" if sc.order_equal else "NOT equal", sc.img_max, 100 * f64(sc.bad) / share, l2[worst_group], group_names[worst_group], rw_worst, ext_worst,
	)
	return true
}

// --check's timing line: each pass's GPU time, and the wall time a step.
@(private = "file")
step_check_timing :: proc(sc: ^Step_Check) -> bool {
	// Timing: the same step again, each pass's timestamps read back after
	// every run; the means after the warm-up, and the wall time of a run
	// (submit to done). The CPU's f64 step is printed for scale only.
	sums: [Step_Pass]f64
	timed, invalid := 0, 0
	wall: f64
	trb: wgpu.Buffer
	if sc.st.queries != nil do trb = wgpu.DeviceCreateBuffer(sc.g.device, &{label = "step timestamp readback", usage = {.MapRead, .CopyDst}, size = 2 * len(Step_Pass) * 8})
	defer gpu.release_buffer(trb)
	period := f64(wgpu.QueueGetTimestampPeriod(sc.g.queue))
	for run in 0 ..< STEP_WARMUP + STEP_RUNS {
		e := wgpu.DeviceCreateCommandEncoder(sc.g.device, nil)
		step_encode(&sc.st, e)
		if trb != nil do wgpu.CommandEncoderCopyBufferToBuffer(e, sc.st.resolve, 0, trb, 0, 2 * len(Step_Pass) * 8)
		c := wgpu.CommandEncoderFinish(e, nil)
		t := time.tick_now()
		wgpu.QueueSubmit(sc.g.queue, {c})
		wgpu.DevicePoll(sc.g.device, true)
		ms := time.duration_milliseconds(time.tick_since(t))
		wgpu.CommandBufferRelease(c)
		wgpu.CommandEncoderRelease(e)
		if run < STEP_WARMUP do continue
		wall += ms
		if trb == nil || !gpu.map_wait(sc.g, trb, 2 * len(Step_Pass) * 8) do continue
		ticks := wgpu.BufferGetConstMappedRangeSlice(trb, 0, 2 * len(Step_Pass), u64)
		run_ok := true
		run_ms: [Step_Pass]f64
		for p in Step_Pass {
			a, b := ticks[2 * int(p)], ticks[2 * int(p) + 1]
			if b <= a {
				run_ok = false
				break
			}
			run_ms[p] = f64(b - a) * period / 1e6
		}
		wgpu.BufferUnmap(trb)
		if !run_ok {
			invalid += 1
			continue
		}
		for p in Step_Pass do sums[p] += run_ms[p]
		timed += 1
	}
	if timed > 0 {
		total: f64
		for p in Step_Pass do total += sums[p] / f64(timed)
		line := fmt.tprintf("check step     %-8s gpu ms (mean of %d", sc.name, timed)
		if invalid > 0 do line = fmt.tprintf("%s, %d invalid", line, invalid)
		line = fmt.tprintf("%s):", line)
		for p in Step_Pass do line = fmt.tprintf("%s %s %.2f,", line, STEP_PASS_NAMES[p], sums[p] / f64(timed))
		check.headline("%s total %.2f  |  wall %.2f ms a step  |  cpu.train_step %.0f ms (f64, for scale)", line, total, wall / STEP_RUNS, sc.cpu_ms)
	} else {
		check.headline("check step     %-8s no GPU times (%d runs invalid)  |  wall %.2f ms a step  |  cpu.train_step %.0f ms (f64, for scale)", sc.name, invalid, wall / STEP_RUNS, sc.cpu_ms)
	}
	return true
}

@(private = "file")
STEP_CHECK_JUDGED_NAMES :: [4]string{"position", "shape", "opacity", "colour"}

@(private = "file")
STEP_CHECK_GROUP_NAMES :: [5]string{"position", "log scale", "rotation", "opacity", "colour"}

@(private = "file")
STEP_CHECK_HUGE_SCREENS :: 4
