package main

// The project pass (plan step 3): one compute thread per splat does what
// sandtable's vertex shader does per instance (app/splat.odin; the CPU
// reference is cpu/project.odin), culls what cannot be seen, and appends the
// survivors to compact arrays through an atomic counter:
//   projected[slot]  centre, conic, radius, colour, depth (cpu.Projected)
//   keys[slot]       back-to-front 16-bit depth key (cpu.depth_key)
//   values[slot]     slot, the payload the sort will permute
//   src[slot]        the splat's index, only with --check
// The sort (step 4) orders keys/values; the draw (draw.odin) reads projected
// through them. The count of survivors is the instance count of the draw's
// indirect arguments (`args`), so the CPU never needs to know it.

import "core:fmt"
import "core:math"

import "vendor:wgpu"

import "cpu"

PROJECT_WGSL :: SPLAT_WGSL + `
struct Params {
	view: mat4x4<f32>,
	proj: mat4x4<f32>,
	screen: vec2<f32>,
	near: f32,
	far: f32,
	count: u32,
	ortho: u32,
	debug: u32,
	_pad: u32,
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

@compute @workgroup_size(256)
fn project(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	// 2D dispatch: more than 65,535 groups of 256 would be over 16.7 M splats
	let i = gid.x + gid.y * nwg.x * WG;
	if (i >= P.count) { return; }
	let s = splats[i];

	let tv = P.view * vec4<f32>(s.pos[0], s.pos[1], s.pos[2], 1.0);
	let clip = P.proj * tv;
	if (tv.z >= -1e-4 || clip.w <= 0.0) { return; }
	let depth = clip.z / clip.w;
	if (depth < 0.0 || depth > 1.0) { return; }

	let r01 = unpack2x16float(s.rot.x);
	let r23 = unpack2x16float(s.rot.y);
	let s01 = unpack2x16float(s.scale.x);
	let s2 = unpack2x16float(s.scale.y).x;
	let scale = max(vec3<f32>(s01.x, s01.y, s2), vec3<f32>(1e-6));
	let R = quat_mat(vec4<f32>(r01.x, r01.y, r23.x, r23.y));
	let S = mat3x3<f32>(vec3<f32>(scale.x, 0.0, 0.0), vec3<f32>(0.0, scale.y, 0.0), vec3<f32>(0.0, 0.0, scale.z));
	let M = R * S;
	let Sigma = M * transpose(M);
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
	let c01 = r0c1*J11 + r0c2*J12;
	var c11 = r1c1*J11 + r1c2*J12;
	c00 += 0.3;
	c11 += 0.3;
	var det = c00*c11 - c01*c01;
	if (det < 1e-6) { det = 1e-6; }
	let inv = 1.0 / det;

	let mid = 0.5 * (c00 + c11);
	let disc = max(0.0, mid*mid - det);
	let radius = clamp(3.0 * sqrt(mid + sqrt(disc)), 0.5, 1024.0);

	let ndc = clip.xy / clip.w;
	let half = P.screen * 0.5;
	let px = abs(ndc * half);
	if (px.x - radius > half.x || px.y - radius > half.y) { return; }

	let slot = atomicAdd(&args.instance_count, 1u);
	projected[slot] = Projected(ndc, c11 * inv, -c01 * inv, c00 * inv, radius, s.rgba, depth);
	// cpu.depth_key: 16 bits, log scale between the planes, far first
	let dk = clamp(-tz, P.near, P.far);
	let tk = log(dk / P.near) / log(P.far / P.near);
	keys[slot] = u32((1.0 - tk) * 65535.0 + 0.5);
	values[slot] = slot;
	if (P.debug != 0u) { src[slot] = i; }
}
`

Project_Params :: struct {
	view, proj:    cpu.Mat4,
	screen:        [2]f32,
	near, far:     f32,
	count:         u32,
	ortho:         u32,
	debug:         u32,
	_pad:          u32,
}
#assert(size_of(Project_Params) == 160)

PROJECT_WG :: 256

Project :: struct {
	params:    wgpu.Buffer,
	projected: wgpu.Buffer,
	keys:      wgpu.Buffer,
	values:    wgpu.Buffer,
	src:       wgpu.Buffer,
	args:      wgpu.Buffer, // drawIndirect arguments: 4 vertices, `visible` instances; reset every frame
	module:    wgpu.ShaderModule,
	pipeline:  wgpu.ComputePipeline,
	layout:    wgpu.BindGroupLayout,
	group:     wgpu.BindGroup,
	count:     u32,
}

project_init :: proc(g: ^Gpu, s: ^Splats) -> (p: Project, ok: bool) {
	p.count = s.count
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
	p.args = wgpu.DeviceCreateBuffer(g.device, &{label = "draw args", usage = {.Storage, .Indirect, .CopySrc, .CopyDst}, size = 16})

	p.module = wgpu.DeviceCreateShaderModule(g.device, &{
		label = "project.wgsl",
		nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = PROJECT_WGSL},
	})
	p.pipeline = wgpu.DeviceCreateComputePipeline(g.device, &{
		label = "project",
		compute = {module = p.module, entryPoint = "project"},
	})
	if p.pipeline == nil {
		fmt.eprintln("project: no pipeline (the error is printed above)")
		return p, false
	}
	p.layout = wgpu.ComputePipelineGetBindGroupLayout(p.pipeline, 0)
	entries := [7]wgpu.BindGroupEntry{
		{binding = 0, buffer = p.params, size = size_of(Project_Params)},
		{binding = 1, buffer = s.buffer, size = s.bytes},
		{binding = 2, buffer = p.projected, size = n * size_of(cpu.Projected)},
		{binding = 3, buffer = p.keys, size = n * 4},
		{binding = 4, buffer = p.values, size = n * 4},
		{binding = 5, buffer = p.src, size = n * 4},
		{binding = 6, buffer = p.args, size = 16},
	}
	p.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "project", layout = p.layout, entryCount = len(entries), entries = &entries[0]})
	return p, true
}

project_set_camera :: proc(g: ^Gpu, p: ^Project, cam: cpu.Project_Camera, debug: bool) {
	params := Project_Params{
		view   = cam.view,
		proj   = cam.proj,
		screen = cam.screen,
		near   = cam.near,
		far    = cam.far,
		count  = p.count,
		ortho  = u32(cam.ortho),
		debug  = u32(debug),
	}
	wgpu.QueueWriteBuffer(g.queue, p.params, 0, &params, size_of(params))
	// A quad as a 4-vertex strip, no instances yet: the pass counts them.
	// Queue writes land before the next submit, so this resets every frame.
	reset := [4]u32{4, 0, 0, 0}
	wgpu.QueueWriteBuffer(g.queue, p.args, 0, &reset, size_of(reset))
}

// Where the visible count sits in `args`.
VISIBLE_OFFSET :: 4

// Records the pass; project_set_camera has reset the count. `timer` may be nil.
project_encode :: proc(p: ^Project, enc: wgpu.CommandEncoder, timer: ^Gpu_Timer) {
	desc := wgpu.ComputePassDescriptor{label = "project", timestampWrites = timer_writes(timer, .Project)}
	pass := wgpu.CommandEncoderBeginComputePass(enc, &desc)
	wgpu.ComputePassEncoderSetPipeline(pass, p.pipeline)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, p.group)
	x, y := dispatch_2d(p.count, PROJECT_WG)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, x, y, 1)
	wgpu.ComputePassEncoderEnd(pass)
	wgpu.ComputePassEncoderRelease(pass)
}

// Workgroups for n threads, folded into y past the 65,535 a dimension allows.
dispatch_2d :: proc(n: u32, wg: u32) -> (x, y: u32) {
	groups := (n + wg - 1) / wg
	x = min(groups, 65535)
	y = (groups + x - 1) / x if x > 0 else 0
	return
}

project_destroy :: proc(p: ^Project) {
	if p.group != nil do wgpu.BindGroupRelease(p.group)
	if p.layout != nil do wgpu.BindGroupLayoutRelease(p.layout)
	if p.pipeline != nil do wgpu.ComputePipelineRelease(p.pipeline)
	if p.module != nil do wgpu.ShaderModuleRelease(p.module)
	for b in ([]wgpu.Buffer{p.params, p.projected, p.keys, p.values, p.src, p.args}) {
		if b != nil {
			wgpu.BufferDestroy(b)
			wgpu.BufferRelease(b)
		}
	}
	p^ = {}
}

// ---------------------------------------------------------------------------
// GPU timing: a pair of timestamp queries around each pass, resolved and
// copied into one of a few small readback buffers with the visible count and
// the tile pairs wanted, mapped a frame or two later. A frame never waits for
// its own times; when every buffer is still in flight, that frame is simply
// not timed. Only passes that ran in a frame are read from it, so a pass a
// mode skips cannot leave a stale time behind.
// ---------------------------------------------------------------------------

Timed :: enum {
	Project,
	Sort,      // depth sort
	Bin,       // tiles: count, scan, emit
	Tile_Sort, // tiles: the pairs by tile
	Raster,    // tiles: ranges and the per-tile blend
	Draw,      // the render pass (hardware splats or the blit, and the grid)
}

TIMED_NAMES := [Timed]string {
	.Project   = "project",
	.Sort      = "sort",
	.Bin       = "bin",
	.Tile_Sort = "tile sort",
	.Raster    = "raster",
	.Draw      = "draw",
}

TIMER_QUERIES :: 2 * len(Timed)
TIMER_RING :: 4
READBACK_BYTES :: (TIMER_QUERIES * 8 + 8 + 15) / 16 * 16 // ticks, visible count, pairs wanted

Timer_Slot :: struct {
	buffer:  wgpu.Buffer,
	pending: bool,
	ran:     bit_set[Timed],
	timer:   ^Gpu_Timer,
}

Gpu_Timer :: struct {
	queries:   wgpu.QuerySet,
	resolve:   wgpu.Buffer,
	slots:     [TIMER_RING]Timer_Slot,
	period_ns: f32,
	use_slot:  int, // -1: this frame is not timed
	ran:       bit_set[Timed], // passes encoded this frame
	writes:    [Timed]wgpu.PassTimestampWrites,
	record:    bool, // past the warm-up
	ms:        [Timed]f64,
	all:       [Timed][dynamic]f64,
	recent:    [Timed]cpu.Rolling,
	invalid:   [Timed]int, // samples whose end was not after their begin
	visible:   u32,
	pairs:     u32, // tile pairs wanted in the last timed frame
}

timer_init :: proc(g: ^Gpu, t: ^Gpu_Timer) {
	t.use_slot = -1
	if !g.has_timestamps do return
	t.queries = wgpu.DeviceCreateQuerySet(g.device, &{label = "pass times", type = .Timestamp, count = TIMER_QUERIES})
	t.resolve = wgpu.DeviceCreateBuffer(g.device, &{label = "timestamp resolve", usage = {.QueryResolve, .CopySrc}, size = TIMER_QUERIES * 8})
	for &s in t.slots {
		s.buffer = wgpu.DeviceCreateBuffer(g.device, &{label = "timestamp readback", usage = {.MapRead, .CopyDst}, size = READBACK_BYTES})
		s.timer = t
	}
	t.period_ns = wgpu.QueueGetTimestampPeriod(g.queue)
}

// The timestampWrites for a pass about to be encoded, or nil without
// timestamps. Marks the pass as run this frame.
timer_writes :: proc(t: ^Gpu_Timer, which: Timed) -> ^wgpu.PassTimestampWrites {
	if t == nil || t.queries == nil do return nil
	t.ran += {which}
	t.writes[which] = {querySet = t.queries, beginningOfPassWriteIndex = u32(2 * int(which)), endOfPassWriteIndex = u32(2 * int(which) + 1)}
	return &t.writes[which]
}

timer_begin_frame :: proc(t: ^Gpu_Timer) {
	t.ran = {}
}

// After the passes: resolve the queries and copy them, with the counts, to
// a free readback buffer.
timer_encode :: proc(t: ^Gpu_Timer, enc: wgpu.CommandEncoder, args: wgpu.Buffer, pair_args: wgpu.Buffer = nil) {
	t.use_slot = -1
	if t.queries == nil do return
	for s, i in t.slots do if !s.pending {
		t.use_slot = i
		break
	}
	if t.use_slot < 0 do return
	wgpu.CommandEncoderResolveQuerySet(enc, t.queries, 0, TIMER_QUERIES, t.resolve, 0)
	dst := t.slots[t.use_slot].buffer
	wgpu.CommandEncoderCopyBufferToBuffer(enc, t.resolve, 0, dst, 0, TIMER_QUERIES * 8)
	if args != nil do wgpu.CommandEncoderCopyBufferToBuffer(enc, args, VISIBLE_OFFSET, dst, TIMER_QUERIES * 8, 4)
	if pair_args != nil do wgpu.CommandEncoderCopyBufferToBuffer(enc, pair_args, 8, dst, TIMER_QUERIES * 8 + 4, 4)
	t.slots[t.use_slot].ran = t.ran
}

// After the submit: ask for the buffer; the callback fills in the times.
timer_after_submit :: proc(t: ^Gpu_Timer) {
	if t.use_slot < 0 do return
	s := &t.slots[t.use_slot]
	s.pending = true
	wgpu.BufferMapAsync(s.buffer, {.Read}, 0, READBACK_BYTES, {mode = .AllowProcessEvents, callback = on_timer_mapped, userdata1 = s})
}

@(private = "file")
on_timer_mapped :: proc "c" (status: wgpu.MapAsyncStatus, message: string, ud1, ud2: rawptr) {
	s := (^Timer_Slot)(ud1)
	t := s.timer
	defer s.pending = false
	if status != .Success do return
	context = g_main_ctx
	data := wgpu.BufferGetConstMappedRangeSlice(s.buffer, 0, READBACK_BYTES / 4, u32)
	ticks: [TIMER_QUERIES]u64
	for k in 0 ..< TIMER_QUERIES do ticks[k] = u64(data[2 * k]) | u64(data[2 * k + 1]) << 32
	t.visible = data[2 * TIMER_QUERIES]
	if .Bin in s.ran do t.pairs = data[2 * TIMER_QUERIES + 1]
	wgpu.BufferUnmap(s.buffer)

	// On the M4 Pro the render pass's pair came back with end <= begin in
	// most frames; such a pair is not a time. It is counted, not recorded
	// as 0, which is what once made the draw read p50 0.00 ms.
	for which in s.ran {
		a, b := ticks[2 * int(which)], ticks[2 * int(which) + 1]
		if b > a {
			t.ms[which] = f64(b - a) * f64(t.period_ns) / 1e6
			cpu.rolling_push(&t.recent[which], t.ms[which])
			if t.record do append(&t.all[which], t.ms[which])
		} else if t.record {
			t.invalid[which] += 1
		}
	}
}

timer_destroy :: proc(t: ^Gpu_Timer) {
	for &s in t.slots do release_buffer(s.buffer)
	release_buffer(t.resolve)
	if t.queries != nil do wgpu.QuerySetRelease(t.queries)
	for &a in t.all do delete(a)
	t^ = {}
}

// ---------------------------------------------------------------------------
// --check: run the pass for a few cameras, read back what it wrote and
// compare it with cpu.project_splat on the same splats. The shader is a port
// of sandtable's; this is how the port is known to be faithful on the Mac.
// ---------------------------------------------------------------------------

CHECK_SAMPLE :: 65536 // projected splats compared per camera

project_check :: proc(g: ^Gpu, p: ^Project, cloud: []cpu.Packed_Splat, cams: []cpu.Project_Camera, names: []string) -> (all_ok: bool) {
	all_ok = true
	k := u64(min(CHECK_SAMPLE, int(p.count)))
	size := 16 + k * size_of(cpu.Projected) + k * 4 + k * 4
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "check readback", usage = {.MapRead, .CopyDst}, size = size})
	defer {
		wgpu.BufferDestroy(rb)
		wgpu.BufferRelease(rb)
	}
	for cam, ci in cams {
		project_set_camera(g, p, cam, debug = true)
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
		for s in cloud do if _, c := cpu.project_splat(s, cam); c == .Visible do cpu_visible += 1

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
			want, c := cpu.project_splat(s, cam)
			if c != .Visible {
				e.culled += 1 // on the edge of a cull test: the GPU's rounding kept it
				continue
			}
			w := got[i]
			e.ndc = max(e.ndc, f64(abs(w.ndc.x - want.ndc.x)), f64(abs(w.ndc.y - want.ndc.y)))
			e.depth = max(e.depth, f64(abs(w.depth - want.depth)))
			rr := f64(abs(w.radius - want.radius) / want.radius)
			e.radius = max(e.radius, rr)
			cn := max(abs(want.conic[0]), abs(want.conic[2]))
			cr: f64
			for j in 0 ..< 3 do cr = max(cr, f64(abs(w.conic[j] - want.conic[j]) / cn))
			e.conic = max(e.conic, cr)
			if w.rgba != want.rgba do e.rgba += 1
			tv := cam.view * [4]f32{s.pos.x, s.pos.y, s.pos.z, 1}
			// log() may round differently on the GPU: one step apart is the same key
			if abs(i64(keys[i]) - i64(cpu.depth_key(-tv.z, cam.near, cam.far))) > 1 do e.key += 1
			if rr > 1e-3 || cr > 1e-3 do e.over += 1
		}
		wgpu.BufferUnmap(rb)

		count_diff := abs(int(gpu_visible) - cpu_visible)
		ok := count_diff <= max(10, cpu_visible / 100_000) && e.rgba == 0 && e.bad_src == 0 && e.over <= int(n) / 10_000 && e.key <= int(n) / 10_000 && e.ndc < 1e-4 && e.depth < 1e-4
		all_ok &&= ok
		fmt.printfln(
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
