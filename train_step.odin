package main

// A whole training step on the GPU: next step 2, stage 3c. From training's
// parameters (Train_Splat_32 per splat) and dL/dC per pixel to dL/d of every
// parameter, with nothing read back in between. The passes, each with a
// timestamp pair of its own (Step_Pass):
//   project       train_proj.odin's kernel: the float splat and a cull code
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
//   depth sort    sort.odin on the compacted pairs, far to near; the values
//                 are splat indices, so everything after works by splat
//   bin           per sorted splat its tile count, a scan, one (tile, splat)
//                 pair per tile, as tiles.odin's folded binning
//   tile sort     sort.odin on the tile number, stable: each tile's list stays
//                 far to near
//   forward       each tile's range, then train.odin's forward
//   backward      train.odin's backward into the nine sums per splat
//                 (option A: f32 atomicAdd per fragment)
//   project back  train_proj.odin's back: the 14 gradients per splat; with
//                 st.refine (0062) Brush's refine record after it
//
// --check (train_step_check) runs it for three views against cpu.train_step,
// the same chain in f64, and times each pass on the GPU: which pass a
// training step spends its time in, and so whether the backward's atomics
// (option A) need a sum per tile first (B).

import "core:fmt"
import "core:math"
import "core:math/bits"
import "core:time"

import "vendor:wgpu"

import "cpu"

TRAIN_STEP_COMPACT_WGSL :: `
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

// cpu.blend_extent with a margin (f32), then tiles.odin's tile_rect:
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

TRAIN_STEP_BIN_WGSL :: `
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

// tiles.odin's finish_count: past the count, offsets is stale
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

Train_Step_Gpu :: struct {
	w, h, n:            u32,
	tiles_x, tiles_y:   u32,
	capacity:           u32,
	tp:                 Train_Project,
	sh:                 ^Train_Sh, // 0059: SH beside the colour; nil: base colour only
	refine:             ^Train_Refine, // 0062: Brush's refine record; nil: none
	tb:                 Train_Blend,
	step_params:        wgpu.Buffer,
	flags, keys, vals:  wgpu.Buffer,
	rects:              wgpu.Buffer,
	args, dispatch:     wgpu.Buffer,
	offsets:            wgpu.Buffer,
	pair_args:          wgpu.Buffer,
	pair_keys:          wgpu.Buffer,
	pair_vals:          wgpu.Buffer,
	ranges:             wgpu.Buffer,
	flag_scan:          Scan,
	offset_scan:        Scan,
	depth_sort:         Sort,
	tile_sort:          Sort,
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

// The pairs the buffers hold per splat, as tiles.odin's; an overflow is
// counted (pair_args[2]) and fails the check.
train_step_capacity :: proc(g: ^Gpu, n: u32) -> u32 {
	return u32(min(u64(n) * PAIRS_PER_SPLAT, g.limits.maxStorageBufferBindingSize / 4, u64(max(u32))))
}

// n splats, a w x h image. The parameters go to st.tp.params, dL/dC to
// st.tb.dl_dc; the gradients come out in st.tp.grads. pairs: the tile pairs
// to hold, when a view is known to want more than train_step_capacity gives
// (photos.odin grows it); 0: train_step_capacity.
train_step_init :: proc(g: ^Gpu, n, w, h: u32, pairs: u32 = 0) -> (st: Train_Step_Gpu, ok: bool) {
	if !g.has_float_atomics do return st, false
	st.n, st.w, st.h = n, w, h
	st.tiles_x = (w + cpu.TILE - 1) / cpu.TILE
	st.tiles_y = (h + cpu.TILE - 1) / cpu.TILE
	st.capacity = train_step_capacity(g, n)
	if pairs > 0 do st.capacity = u32(min(u64(pairs), g.limits.maxStorageBufferBindingSize / 4))
	nn := u64(n)
	cap_ := u64(st.capacity)
	n_tiles := st.tiles_x * st.tiles_y

	st.tp = train_project_init(g, n) or_return
	storage :: proc(g: ^Gpu, label: string, size: u64, extra: wgpu.BufferUsageFlags = {}) -> wgpu.Buffer {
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

	st.flag_scan = scan_init(g, st.flags, n) or_return
	st.offset_scan = scan_init(g, st.offsets, n) or_return
	st.depth_sort = sort_init(g, "train depth sort", n, st.keys, st.vals, st.args, cpu.DEPTH_KEY_BITS) or_return
	// as few bits as the tile count needs, in whole digits (tiles_init)
	tile_bits := max(int(32 - bits.count_leading_zeros(n_tiles - 1)), SORT_DIGIT_BITS)
	tile_bits = (tile_bits + SORT_DIGIT_BITS - 1) / SORT_DIGIT_BITS * SORT_DIGIT_BITS
	st.tile_sort = sort_init(g, "train tile sort", st.capacity, st.pair_keys, st.pair_vals, st.pair_args, tile_bits) or_return

	buf :: proc(binding: u32, kind: wgpu.BufferBindingType) -> wgpu.BindGroupLayoutEntry {
		return {binding = binding, visibility = {.Compute}, buffer = {type = kind}}
	}
	// compact
	st.compact_module = wgpu.DeviceCreateShaderModule(g.device, &{label = "train_step compact.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = TRAIN_STEP_COMPACT_WGSL}})
	ce := [12]wgpu.BindGroupLayoutEntry{
		buf(0, .Uniform), buf(1, .Uniform), buf(2, .ReadOnlyStorage), buf(3, .ReadOnlyStorage), buf(4, .ReadOnlyStorage),
		buf(5, .Storage), buf(6, .ReadOnlyStorage), buf(7, .Storage), buf(8, .Storage), buf(9, .Storage), buf(10, .Storage), buf(11, .Storage),
	}
	st.compact_bgl = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "step compact", entryCount = len(ce), entries = &ce[0]})
	st.compact_pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "step compact", bindGroupLayoutCount = 1, bindGroupLayouts = &st.compact_bgl})
	compute :: proc(g: ^Gpu, pl: wgpu.PipelineLayout, module: wgpu.ShaderModule, entry: string) -> wgpu.ComputePipeline {
		return wgpu.DeviceCreateComputePipeline(g.device, &{label = entry, layout = pl, compute = {module = module, entryPoint = entry}})
	}
	st.flag = compute(g, st.compact_pl, st.compact_module, "flag")
	st.compact = compute(g, st.compact_pl, st.compact_module, "compact")
	st.finish_compact = compute(g, st.compact_pl, st.compact_module, "finish_compact")
	cg := [12]wgpu.BindGroupEntry{
		{binding = 0, buffer = st.tp.camera, size = size_of(Train_Camera)},
		{binding = 1, buffer = st.step_params, size = size_of(Step_Params)},
		{binding = 2, buffer = st.tp.params, size = nn * 64},
		{binding = 3, buffer = st.tp.splats, size = nn * TRAIN_SPLAT_BYTES},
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
	st.bin_module = wgpu.DeviceCreateShaderModule(g.device, &{label = "train_step bin.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = TRAIN_STEP_BIN_WGSL}})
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
	bin_group :: proc(g: ^Gpu, st: ^Train_Step_Gpu, keys, vals: wgpu.Buffer) -> wgpu.BindGroup {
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
	st.tb = train_blend_init_on(g, {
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

train_step_set :: proc(g: ^Gpu, st: ^Train_Step_Gpu, cam: cpu.Project_Camera, background: [3]f32, alpha_max: f32) {
	assert(u32(cam.screen.x) == st.w && u32(cam.screen.y) == st.h, "the camera's screen is the step's image")
	train_project_set_camera(g, &st.tp, cam)
	train_blend_set(g, &st.tb, background, alpha_max)
}

// One step, each pass timed when the adapter has timestamps; then the
// queries resolved into st.resolve.
// With a Train_Fit, the loss (train_fit.odin) writes dL/dC after the
// forward pass, and Adam updates the parameters after the projection's
// backward.
// forward_only: the image alone, up to the forward pass (no times resolved).
// adam false (0075): the loss and the gradients, the parameters left as they
// are (the sensitivity score's pass, train_lod.odin).
train_step_encode :: proc(st: ^Train_Step_Gpu, enc: wgpu.CommandEncoder, fit: ^Train_Fit = nil, forward_only := false, adam := true) {
	writes: wgpu.PassTimestampWrites
	begin :: proc(st: ^Train_Step_Gpu, enc: wgpu.CommandEncoder, which: Step_Pass, writes: ^wgpu.PassTimestampWrites) -> wgpu.ComputePassEncoder {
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
	nx, ny := dispatch_2d(st.n, 256)

	pass := begin(st, enc, .Project, &writes)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, st.tp.group)
	wgpu.ComputePassEncoderSetPipeline(pass, st.tp.project)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
	if st.sh != nil do train_sh_encode_forward(st.sh, pass)
	end(pass)

	pass = begin(st, enc, .Compact, &writes)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, st.compact_group)
	wgpu.ComputePassEncoderSetPipeline(pass, st.flag)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
	scan_record(&st.flag_scan, pass)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, st.compact_group)
	wgpu.ComputePassEncoderSetPipeline(pass, st.compact)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
	wgpu.ComputePassEncoderSetPipeline(pass, st.finish_compact)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, 1, 1, 1)
	end(pass)

	pass = begin(st, enc, .Depth_Sort, &writes)
	sort_record(&st.depth_sort, pass)
	end(pass)

	pass = begin(st, enc, .Bin, &writes)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, st.bin_emit_group)
	wgpu.ComputePassEncoderSetPipeline(pass, st.count)
	wgpu.ComputePassEncoderDispatchWorkgroupsIndirect(pass, st.dispatch, 0)
	scan_record(&st.offset_scan, pass)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, st.bin_emit_group)
	wgpu.ComputePassEncoderSetPipeline(pass, st.finish)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, 1, 1, 1)
	wgpu.ComputePassEncoderSetPipeline(pass, st.emit)
	wgpu.ComputePassEncoderDispatchWorkgroupsIndirect(pass, st.dispatch, 0)
	end(pass)

	pass = begin(st, enc, .Tile_Sort, &writes)
	sort_record(&st.tile_sort, pass)
	end(pass)

	wgpu.CommandEncoderClearBuffer(enc, st.ranges, 0, u64(st.tiles_x * st.tiles_y) * 8)
	wgpu.CommandEncoderClearBuffer(enc, st.tb.drawn, 0, max(u64(st.n), 1) * 4)
	pass = begin(st, enc, .Forward, &writes)

	px, py := dispatch_2d(st.capacity, 256)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, st.bin_sorted_group)
	wgpu.ComputePassEncoderSetPipeline(pass, st.find_ranges)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, px, py, 1)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, st.tb.group)
	wgpu.ComputePassEncoderSetPipeline(pass, st.tb.forward)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, st.tiles_x, st.tiles_y, 1)
	end(pass)

	if forward_only do return
	if fit != nil do train_loss_encode(fit, enc)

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
	if st.sh != nil do train_sh_encode_back(st.sh, pass)
	if st.refine != nil do train_refine_encode_gather(st.refine, pass)
	end(pass)

	if fit != nil && adam do train_adam_encode(fit, enc)
	if fit != nil && adam && st.sh != nil do train_sh_encode_adam(st.sh, enc)

	if st.queries != nil do wgpu.CommandEncoderResolveQuerySet(enc, st.queries, 0, 2 * len(Step_Pass), st.resolve, 0)
}

train_step_destroy :: proc(st: ^Train_Step_Gpu) {
	train_blend_destroy(&st.tb)
	train_project_destroy(&st.tp)
	scan_destroy(&st.flag_scan)
	scan_destroy(&st.offset_scan)
	sort_destroy(&st.depth_sort)
	sort_destroy(&st.tile_sort)
	for gr in ([]wgpu.BindGroup{st.compact_group, st.bin_emit_group, st.bin_sorted_group}) do if gr != nil do wgpu.BindGroupRelease(gr)
	for pp in ([]wgpu.ComputePipeline{st.flag, st.compact, st.finish_compact, st.count, st.finish, st.emit, st.find_ranges}) do if pp != nil do wgpu.ComputePipelineRelease(pp)
	for pl in ([]wgpu.PipelineLayout{st.compact_pl, st.bin_pl}) do if pl != nil do wgpu.PipelineLayoutRelease(pl)
	for l in ([]wgpu.BindGroupLayout{st.compact_bgl, st.bin_bgl}) do if l != nil do wgpu.BindGroupLayoutRelease(l)
	for m in ([]wgpu.ShaderModule{st.compact_module, st.bin_module}) do if m != nil do wgpu.ShaderModuleRelease(m)
	for b in ([]wgpu.Buffer{st.step_params, st.flags, st.keys, st.vals, st.rects, st.args, st.dispatch, st.offsets, st.pair_args, st.pair_keys, st.pair_vals, st.ranges, st.resolve}) do release_buffer(b)
	if st.queries != nil do wgpu.QuerySetRelease(st.queries)
	st^ = {}
}

// Maps a readback buffer and waits; false if it failed.
map_wait :: proc(g: ^Gpu, rb: wgpu.Buffer, size: u64) -> bool {
	mapped := false
	wgpu.BufferMapAsync(rb, {.Read}, 0, uint(size), {mode = .AllowProcessEvents, callback = proc "c" (status: wgpu.MapAsyncStatus, message: string, ud1, ud2: rawptr) {
		(^bool)(ud1)^ = status == .Success
	}, userdata1 = &mapped})
	wgpu.DevicePoll(g.device, true)
	wgpu.InstanceProcessEvents(g.instance)
	return mapped
}

// Steps timed after the warm-up; the pass times are their means.
TRAIN_STEP_WARMUP :: 2
TRAIN_STEP_RUNS :: 10
// Splats whose GPU key may be one step from the CPU's own: the f32 log
// rounds across a step for 0.1 to 0.4% of the synthetic scene's splats.
TRAIN_STEP_KEYS_SHARE :: 1e-2
// Each group's L2 error over all splats is printed but does not fail the
// check, unlike check train's and check trainproj's. Here the blend draws
// the GPU's own f32 projection, not the same splats as the CPU: a fragment
// near a hard edge (the quad's radius, the 1/255 cut, the stop) can be kept
// on one side only, and a few splats then carry a whole fragment's
// difference, which decides the L2 alone: 7e-4 for the position in the
// synthetic scene's orbit view, 1.2e-2 for the rotation in the home
// capture's inside view at --keep 0.5 with 0.055% of splats off. Every
// break tried fails the share of splats instead, the closest at 3%.

// --check: one training step on the cloud's splats (as train_project_check
// makes them: quaternions of length 0.5 to 1.5, every other splat thin) for
// one camera, against cpu.train_step with the same alpha_max and dL/dC
// (train_check_weight):
//   culls and visible count
//   keys     per splat, the GPU's sorted key against cpu.train_depth_key:
//            at most one step off, for at most TRAIN_STEP_KEYS_SHARE
//   order    sorted, stable, and entry for entry what the CPU's stable sort
//            makes of the GPU's keys: the compaction and the sort exactly
//   then cpu.train_step on the GPU's keys, so that a key a step off does
//   not reorder the CPU's blend:
//   image    as check train
//   grads    each splat's 14 gradients judged as vectors (position, shape,
//            opacity, colour) as check trainproj does
//   pairs    an overflow of the pair buffers fails
// then the step timed per pass on the GPU, the mean of TRAIN_STEP_RUNS.
// The whole cloud when its parameters fit one binding, else every k-th.
train_step_check :: proc(g: ^Gpu, cloud: []cpu.Packed_Splat, cam: cpu.Project_Camera, name: string, alpha_max := f32(cpu.ALPHA_MAX_TRAIN)) -> bool {
	if len(cloud) == 0 do return true
	if !g.has_float_atomics {
		check_headline("check step     %-8s skipped: no f32 atomics on this adapter", name)
		return true
	}
	limit := int(g.limits.maxStorageBufferBindingSize / 64)
	step := max(1, (len(cloud) + limit - 1) / limit)
	params := train_check_splats(cloud, step)
	defer delete(params)
	n := len(params)
	w, h := int(cam.screen.x), int(cam.screen.y)

	st, ok := train_step_init(g, u32(n), u32(w), u32(h))
	defer train_step_destroy(&st)
	if !ok do return false
	bg8 := BACKGROUND
	bg := [3]f32{f32(bg8.r), f32(bg8.g), f32(bg8.b)} / 255
	train_step_set(g, &st, cam, bg, alpha_max)
	// 0071: with no 1024 px cap the splats by the inside camera want more
	// pairs than train_step_capacity's share: grow to what a forward wants,
	// as photos.odin does for a photo
	{
		wgpu.QueueWriteBuffer(g.queue, st.tp.params, 0, raw_data(params), uint(n * 64))
		prb := wgpu.DeviceCreateBuffer(g.device, &{label = "step check pairs", usage = {.MapRead, .CopyDst}, size = 16})
		defer release_buffer(prb)
		enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
		train_step_encode(&st, enc, nil, true)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, st.pair_args, 0, prb, 0, 16)
		submit_wait(g, enc, true)
		if !map_wait(g, prb, 16) do return false
		wanted := wgpu.BufferGetConstMappedRangeSlice(prb, 0, 4, u32)[2]
		wgpu.BufferUnmap(prb)
		if wanted > st.capacity {
			train_step_destroy(&st)
			st = train_step_init(g, u32(n), u32(w), u32(h), wanted + wanted / 4) or_return
			train_step_set(g, &st, cam, bg, alpha_max)
		}
	}
	// 0062: Brush's refine record, gathered after each of the two steps
	rf := train_refine_init(g, &st) or_return
	defer train_refine_destroy(&rf)
	st.refine = &rf
	weights := make([][4]f32, w * h)
	defer delete(weights)
	for y in 0 ..< h do for x in 0 ..< w {
		c := train_check_weight(x, y)
		weights[y * w + x] = {c.r, c.g, c.b, 0}
	}
	wgpu.QueueWriteBuffer(g.queue, st.tb.dl_dc, 0, raw_data(weights), uint(len(weights) * 16))
	wgpu.QueueWriteBuffer(g.queue, st.tp.params, 0, raw_data(params), uint(n * 64))

	nn := u64(n)
	off_args := u64(0)
	off_pairs := off_args + 16
	off_keys := off_pairs + 16
	off_vals := off_keys + nn * 4
	off_culls := off_vals + nn * 4
	off_img := off_culls + nn * 4
	off_grads := off_img + u64(w * h) * 16
	off_rstep := off_grads + nn * 64
	off_rec := off_rstep + nn * 4
	off_drawn := off_rec + nn * 16
	size := off_drawn + nn * 4
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "train step readback", usage = {.MapRead, .CopyDst}, size = size})
	defer release_buffer(rb)
	// Two steps: the checked one starts from what a step leaves (the
	// gradient sums full), not from zeroed buffers. (The ranges' clear is
	// not checkable: a stale range points at splats binned to other tiles,
	// which the fragment rule drops at every pixel here; it only costs time.)
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	train_step_encode(&st, enc)
	train_step_encode(&st, enc)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, st.args, 0, rb, off_args, 16)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, st.pair_args, 0, rb, off_pairs, 16)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, st.depth_sort.out_keys, 0, rb, off_keys, nn * 4)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, st.depth_sort.out_vals, 0, rb, off_vals, nn * 4)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, st.tp.culls, 0, rb, off_culls, nn * 4)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, st.tb.image, 0, rb, off_img, u64(w * h) * 16)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, st.tp.grads, 0, rb, off_grads, nn * 64)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, st.tb.refine_step, 0, rb, off_rstep, nn * 4)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, rf.record, 0, rb, off_rec, nn * 16)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, st.tb.drawn, 0, rb, off_drawn, nn * 4)
	cmd := wgpu.CommandEncoderFinish(enc, nil)
	wgpu.QueueSubmit(g.queue, {cmd})
	wgpu.CommandBufferRelease(cmd)
	wgpu.CommandEncoderRelease(enc)
	if !map_wait(g, rb, size) {
		fmt.eprintln("train step check: readback failed")
		return false
	}
	bytes := wgpu.BufferGetConstMappedRange(rb, 0, uint(size))
	words := ([^]u32)(&bytes[off_args])
	visible := int(words[1])
	pairs_used := int(([^]u32)(&bytes[off_pairs])[1])
	pairs_wanted := int(([^]u32)(&bytes[off_pairs])[2])
	gkeys := ([^]u32)(&bytes[off_keys])[:min(visible, n)]
	gvals := ([^]u32)(&bytes[off_vals])[:min(visible, n)]
	gculls := ([^]u32)(&bytes[off_culls])[:n]
	gimg := ([^][4]f32)(&bytes[off_img])[:w * h]
	ggrad := ([^]Train_Splat_32)(&bytes[off_grads])[:n]
	grstep := ([^]f32)(&bytes[off_rstep])[:n]
	grec := ([^][4]f32)(&bytes[off_rec])[:n]
	gdrawn := ([^]u32)(&bytes[off_drawn])[:n]

	// The GPU's key of each splat it sorted; the CPU's own for any other
	NO_KEY :: max(u32)
	gkey := make([]u32, n)
	defer delete(gkey)
	for &k in gkey do k = NO_KEY
	sorted, stable := true, true
	for v, k in gvals {
		if int(v) >= n {
			sorted = false
			continue
		}
		gkey[v] = gkeys[k]
		if k > 0 {
			if gkeys[k] < gkeys[k - 1] do sorted = false
			if gkeys[k] == gkeys[k - 1] && v <= gvals[k - 1] do stable = false
		}
	}
	splats64 := make([]cpu.Train_Splat, n)
	defer delete(splats64)
	for p, i in params do splats64[i] = train_splat_64(p)
	keys_differ, key_worst := 0, u32(0)
	sort_keys := make([]u32, n)
	defer delete(sort_keys)
	for s, i in splats64 {
		own := cpu.train_depth_key(s, cam)
		sort_keys[i] = own
		if gkey[i] == NO_KEY do continue
		sort_keys[i] = gkey[i]
		if gkey[i] != own {
			keys_differ += 1
			key_worst = max(key_worst, max(gkey[i], own) - min(gkey[i], own))
		}
	}

	// the CPU's step on the same splats, sorted by the GPU's keys
	dl := make([][3]f64, w * h)
	defer delete(dl)
	for c, i in weights do dl[i] = {f64(c.r), f64(c.g), f64(c.b)}
	bg64 := [3]f64{f64(bg.r), f64(bg.g), f64(bg.b)}
	t0 := time.tick_now()
	ref := cpu.train_step(splats64, cam, bg64, f64(alpha_max), dl, sort_keys)
	cpu_ms := time.duration_milliseconds(time.tick_since(t0))
	defer cpu.train_step_destroy(&ref)

	culls_differ := 0
	for c, i in ref.culls do if u32(c) != gculls[i] do culls_differ += 1
	// the compaction and the sort: entry for entry the CPU's stable sort of
	// the same keys
	order_equal := len(gvals) == len(ref.order)
	if order_equal do for v, k in gvals do if v != ref.order[k] {
		order_equal = false
		break
	}

	// image
	img_max: f64
	img_over := 0
	for c, i in ref.image do for k in 0 ..< 3 {
		d := abs(f64(gimg[i][k]) - c[k])
		img_max = max(img_max, d)
		if d > TRAIN_IMAGE_TOLERANCE do img_over += 1
	}

	// gradients, per splat as vectors (train_project_check's measure)
	JUDGED :: [4][2]int{{0, 3}, {3, 10}, {10, 11}, {11, 14}}
	JUDGED_NAMES :: [4]string{"position", "shape", "opacity", "colour"}
	GROUPS :: [5][2]int{{0, 3}, {3, 6}, {6, 10}, {10, 11}, {11, 14}}
	GROUP_NAMES :: [5]string{"position", "log scale", "rotation", "opacity", "colour"}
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
	for i in ref.order {
		wv := judged(ref.grads[i], q_len(splats64[i]))
		for gr, gi in JUDGED do jbig[gi] = max(jbig[gi], norm(wv[gr[0]:gr[1]]))
	}
	diff2, ref2: [5]f64
	bad, huge := 0, 0
	bad_by: [4]int
	// 0071: with no 1024 px cap, a splat right by the camera can be tens of
	// thousands of pixels wide with its centre screens away. Its f32
	// projection keeps too few bits for its gradient to match f64's (Brush's
	// f32 has the same), so a splat over HUGE_SCREENS screens wide is
	// counted and left out of the per-splat judgement (the L2 keeps it)
	HUGE_SCREENS :: 4
	for i in ref.order {
		if gculls[i] != 0 do continue
		gg := train_splat_64(ggrad[i])
		got := ([^]f64)(&gg)
		want := ([^]f64)(&ref.grads[i])
		for gr, gi in GROUPS do for j in gr[0] ..< gr[1] {
			d := got[j] - want[j]
			diff2[gi] += d * d
			ref2[gi] += want[j] * want[j]
		}
		if ref.blend[i].radius > HUGE_SCREENS * f64(max(w, h)) {
			huge += 1
			continue
		}
		ql := q_len(splats64[i])
		wv, gv := judged(ref.grads[i], ql), judged(gg, ql)
		splat_bad := false
		for gr, gi in JUDGED {
			dv: [14]f64
			for j in gr[0] ..< gr[1] do dv[j] = gv[j] - wv[j]
			if norm(dv[gr[0]:gr[1]]) / max(norm(wv[gr[0]:gr[1]]), 1e-3 * jbig[gi], 1e-30) > TRAIN_PROJECT_GRAD_TOLERANCE {
				bad_by[gi] += 1
				splat_bad = true
			}
		}
		if splat_bad do bad += 1
	}
	// 0062: the refine weight of the step against the CPU's (a sum of
	// positive terms per splat: judged against itself, and 1e-3 of the
	// largest for the small), and the record after two equal steps: the
	// weight the step's within TRAIN_REFINE_MAX_SLACK (a max, not a sum),
	// seen 2 for those the forward drew (the GPU's tb.drawn, itself checked
	// against cpu.blend_forward's drawn: a splat at the 1/255 edge may go
	// either way in f32) and 0 for the rest, the extent the CPU's of the
	// CPU's projection
	rw_big: f64
	for i in ref.order do rw_big = max(rw_big, ref.refine[i])
	rw_bad, rec_bad, ext_bad := 0, 0, 0
	drawn_differ, drawn_count, drawn_gpu := 0, 0, 0
	for i in 0 ..< n {
		if ref.drawn[i] do drawn_count += 1
		if gdrawn[i] != 0 do drawn_gpu += 1
		if (gdrawn[i] != 0) != ref.drawn[i] do drawn_differ += 1
	}
	rw_worst, ext_worst: f64
	for i in 0 ..< n {
		if gculls[i] != 0 {
			if grec[i] != {} do rec_bad += 1
			continue
		}
		want := ref.refine[i]
		e := abs(f64(grstep[i]) - want) / max(want, 1e-3 * rw_big, 1e-30)
		rw_worst = max(rw_worst, e)
		if e > TRAIN_REFINE_TOLERANCE do rw_bad += 1
		// the max of the two steps' weights: the second's, or the first's a few
		// ulps above it (the atomics' order changes the sum's last bits); a
		// sum would be twice it
		rx, rs := f64(grec[i].x), f64(grstep[i])
		want_seen := f32(2 if gdrawn[i] != 0 else 0)
		if rx < rs || rx > rs * (1 + TRAIN_REFINE_MAX_SLACK) + 1e-30 || grec[i].y != want_seen {
			if rec_bad < 4 do fmt.printfln("check step     %-8s refine record off: splat %d, weight %.9g, step %.9g (x%.6f), seen %v", name, i, rx, rs, rx / max(rs, 1e-300), grec[i].y)
			rec_bad += 1
		}
		ew := ref.extent[i]
		ee := abs(f64(grec[i].z) - ew) / max(ew, 1e-6)
		ext_worst = max(ext_worst, ee)
		if ee > TRAIN_REFINE_TOLERANCE do ext_bad += 1
	}
	refine_ok := f64(rw_bad) <= TRAIN_PROJECT_BAD_SHARE * f64(max(len(ref.order), 1)) && rec_bad == 0 && f64(ext_bad) <= TRAIN_PROJECT_BAD_SHARE * f64(max(len(ref.order), 1)) && rw_big > 0
	drawn_ok := f64(drawn_differ) <= TRAIN_PROJECT_BAD_SHARE * f64(max(len(ref.order), 1)) && drawn_count > 0
	wgpu.BufferUnmap(rb)
	l2: [5]f64
	l2_worst: f64
	for gi in 0 ..< 5 {
		l2[gi] = math.sqrt(diff2[gi] / max(ref2[gi], 1e-300))
		l2_worst = max(l2_worst, l2[gi])
	}

	share := f64(max(len(ref.order), 1))
	channels := w * h * 3
	order_ok := culls_differ * 1000 <= n && visible == len(ref.order) && sorted && stable && order_equal && f64(keys_differ) <= TRAIN_STEP_KEYS_SHARE * share && key_worst <= 1
	pairs_ok := pairs_wanted <= int(st.capacity)
	img_ok := img_over * 1000 <= channels && img_max <= 0.05
	grads_ok := f64(bad) <= TRAIN_PROJECT_BAD_SHARE * share
	check_line(
		"check step     %-8s refine (Brush's record, 0062): the step's weight vs cpu: %d over %.0e (worst %.1e, the largest %.2e)  |  after 2 equal steps: %d records not the step's weight (within %.0e) and seen 2 if drawn, else 0  |  extent: %d over (worst %.1e)  |  %s",
		name, rw_bad, TRAIN_REFINE_TOLERANCE, rw_worst, rw_big, rec_bad, TRAIN_REFINE_MAX_SLACK, ext_bad, ext_worst, "ok" if refine_ok else "MISMATCH",
	)
	check_line(
		"check step     %-8s drawn (Brush's visible): gpu %d, cpu.blend_forward %d of %d visible, %d differ  |  %s",
		name, drawn_gpu, drawn_count, len(ref.order), drawn_differ, "ok" if drawn_ok else "MISMATCH",
	)

	check_line(
		"check step     %-8s %d splats (every %d), visible gpu %d cpu %d, culls differ %d  |  keys vs cpu.train_depth_key: %d differ (%.3f%%, by at most %d)  |  order: sorted %v, stable %v, %s the CPU's sort of the same keys  |  %d pairs (capacity %d)  |  %s",
		name, n, step, visible, len(ref.order), culls_differ, keys_differ, 100 * f64(keys_differ) / f64(max(len(ref.order), 1)), key_worst, sorted, stable, "equal to" if order_equal else "NOT equal to",
		pairs_wanted, st.capacity, "ok" if order_ok && pairs_ok else "MISMATCH",
	)
	check_line(
		"check step     %-8s alpha_max %.2f  |  image vs cpu.train_step on the same keys: max %.1e, %.3f%% of channels over %.0e  |  %s",
		name, alpha_max, img_max, 100 * f64(img_over) / f64(channels), TRAIN_IMAGE_TOLERANCE, "ok" if img_ok else "MISMATCH",
	)
	check_line(
		"check step     %-8s gradients vs cpu.train_step on the same keys: %d splats (%.3f%%) over %.0e relative (%s %d, %s %d, %s %d, %s %d), %d over %d screens wide not judged; L2 error (not judged) %s %.1e, %s %.1e, %s %.1e, %s %.1e, %s %.1e  |  %s",
		name, bad, 100 * f64(bad) / share, TRAIN_PROJECT_GRAD_TOLERANCE,
		JUDGED_NAMES[0], bad_by[0], JUDGED_NAMES[1], bad_by[1], JUDGED_NAMES[2], bad_by[2], JUDGED_NAMES[3], bad_by[3], huge, HUGE_SCREENS,
		GROUP_NAMES[0], l2[0], GROUP_NAMES[1], l2[1], GROUP_NAMES[2], l2[2], GROUP_NAMES[3], l2[3], GROUP_NAMES[4], l2[4], "ok" if grads_ok else "MISMATCH",
	)
	_ = pairs_used
	worst_group := 0
	group_names := GROUP_NAMES
	for gi in 0 ..< 5 do if l2[gi] > l2[worst_group] do worst_group = gi
	check_headline(
		"check step     %-8s %s  |  %d splats, %d visible, %d pairs  |  keys %.3f%% a step off, order %s  |  image max %.1e  |  grads %.3f%% of splats off, L2 at most %.1e (%s)  |  refine %.1e, extent %.1e",
		name, "ok" if order_ok && pairs_ok && img_ok && grads_ok && refine_ok && drawn_ok else "MISMATCH", n, visible, pairs_wanted,
		100 * f64(keys_differ) / share, "equal" if order_equal else "NOT equal", img_max, 100 * f64(bad) / share, l2[worst_group], group_names[worst_group], rw_worst, ext_worst,
	)

	// Timing: the same step again, each pass's timestamps read back after
	// every run; the means after the warm-up, and the wall time of a run
	// (submit to done). The CPU's f64 step is printed for scale only.
	sums: [Step_Pass]f64
	timed, invalid := 0, 0
	wall: f64
	trb: wgpu.Buffer
	if st.queries != nil do trb = wgpu.DeviceCreateBuffer(g.device, &{label = "step timestamp readback", usage = {.MapRead, .CopyDst}, size = 2 * len(Step_Pass) * 8})
	defer release_buffer(trb)
	period := f64(wgpu.QueueGetTimestampPeriod(g.queue))
	for run in 0 ..< TRAIN_STEP_WARMUP + TRAIN_STEP_RUNS {
		e := wgpu.DeviceCreateCommandEncoder(g.device, nil)
		train_step_encode(&st, e)
		if trb != nil do wgpu.CommandEncoderCopyBufferToBuffer(e, st.resolve, 0, trb, 0, 2 * len(Step_Pass) * 8)
		c := wgpu.CommandEncoderFinish(e, nil)
		t := time.tick_now()
		wgpu.QueueSubmit(g.queue, {c})
		wgpu.DevicePoll(g.device, true)
		ms := time.duration_milliseconds(time.tick_since(t))
		wgpu.CommandBufferRelease(c)
		wgpu.CommandEncoderRelease(e)
		if run < TRAIN_STEP_WARMUP do continue
		wall += ms
		if trb == nil || !map_wait(g, trb, 2 * len(Step_Pass) * 8) do continue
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
		line := fmt.tprintf("check step     %-8s gpu ms (mean of %d", name, timed)
		if invalid > 0 do line = fmt.tprintf("%s, %d invalid", line, invalid)
		line = fmt.tprintf("%s):", line)
		for p in Step_Pass do line = fmt.tprintf("%s %s %.2f,", line, STEP_PASS_NAMES[p], sums[p] / f64(timed))
		check_headline("%s total %.2f  |  wall %.2f ms a step  |  cpu.train_step %.0f ms (f64, for scale)", line, total, wall / TRAIN_STEP_RUNS, cpu_ms)
	} else {
		check_headline("check step     %-8s no GPU times (%d runs invalid)  |  wall %.2f ms a step  |  cpu.train_step %.0f ms (f64, for scale)", name, invalid, wall / TRAIN_STEP_RUNS, cpu_ms)
	}
	return order_ok && pairs_ok && img_ok && grads_ok && refine_ok && drawn_ok

}
