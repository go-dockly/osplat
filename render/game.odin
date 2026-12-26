package render

// The game camera's GPU side (the camera itself is cpu/game.odin):
//   Art_Target  where a game frame is drawn: art pixels times the
//               supersampling (896 x 512 by default), colour in the surface's
//               8-bit format and a depth target, as sandtable's scene pass
//   Upscale     the picture laid over the window to cover it, nearest
//               neighbour, as cpu.cover places it
//   game_check  --check of the cached path: the reproject kernel against
//               the CPU reference, after a project pass and a sort from
//               another camera

import "core:fmt"
import "core:math"

import "vendor:wgpu"

import "../cpu"
import "../check"
import "../../owgpu/gpu"

Art_Target :: struct {
	color:      wgpu.Texture,
	color_view: wgpu.TextureView,
	depth:      Depth,
	w, h:       u32,
}

art_ensure :: proc(g: ^gpu.Device, a: ^Art_Target, w, h: u32) {
	if a.color != nil && a.w == w && a.h == h do return
	art_destroy(a)
	a.w, a.h = w, h
	a.color = wgpu.DeviceCreateTexture(g.device, &{
		label = "art target", usage = {.RenderAttachment, .TextureBinding, .CopySrc}, dimension = ._2D,
		size = {w, h, 1}, format = g.config.format, mipLevelCount = 1, sampleCount = 1,
	})
	a.color_view = wgpu.TextureCreateView(a.color, nil)
	depth_ensure(g, &a.depth, w, h)
}

art_destroy :: proc(a: ^Art_Target) {
	depth_destroy(&a.depth)
	if a.color_view != nil do wgpu.TextureViewRelease(a.color_view)
	if a.color != nil {
		wgpu.TextureDestroy(a.color)
		wgpu.TextureRelease(a.color)
	}
	a^ = {}
}

UPSCALE_WGSL :: `
struct U {
	offset: vec2<f32>, // the picture's top-left corner, window pixels
	scale: f32,        // window pixels per picture pixel
	between: f32,      // not 0: smoothed between the picture's pixels
	background: vec4<f32>,
	// the cut's overlay: the ground point (x, z) under window pixel w is
	// g0 + w.x gx + w.y gy (an orthographic view: affine)
	g0: vec2<f32>,
	gx: vec2<f32>,
	gy: vec2<f32>,
	cut_centre: vec2<f32>,
	cut_half: vec2<f32>,
	cut_u: vec2<f32>,
	cut_v: vec2<f32>,
	cut_kind: u32, // cpu.Cut_Kind
	cut_look: u32, // 0 hidden, 1 outline, 2 fill and outline (selecting)
	// with heights: the same for the top's plane, and the vertical edges
	// as window-pixel segments (a.xy to a.zw)
	t0: vec2<f32>,
	tx: vec2<f32>,
	ty: vec2<f32>,
	seg_count: u32,
	top_on: u32,
	segs: array<vec4<f32>, 4>,
	size: vec2<f32>, // the picture's: it may be a corner of the texture
	_pad: vec2<f32>,
}
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var<uniform> u: U;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
	let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
	return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

// cpu.cut_measure: 1 on the outline, less inside
fn cut_measure(p: vec2<f32>) -> f32 {
	let d = p - u.cut_centre;
	let q = vec2<f32>(dot(d, u.cut_u), dot(d, u.cut_v)) / max(u.cut_half, vec2<f32>(1e-6));
	if (u.cut_kind == 1u) { return max(abs(q.x), abs(q.y)); }
	return sqrt(dot(q, q));
}

const CUT_FILL = vec3<f32>(0.47, 0.67, 1.0);    // light blue, as GIMP's selection
const CUT_OUTLINE = vec3<f32>(0.10, 0.30, 0.80); // a darker blue

fn seg_dist(p: vec2<f32>, s: vec4<f32>) -> f32 {
	let ab = s.zw - s.xy;
	let k = clamp(dot(p - s.xy, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0);
	return length(p - (s.xy + ab * k));
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
	// the derivatives first, in uniform control flow
	let m = cut_measure(u.g0 + pos.x * u.gx + pos.y * u.gy);
	let w = max(fwidth(m), 1e-6);
	let mt = cut_measure(u.t0 + pos.x * u.tx + pos.y * u.ty);
	let wt = max(fwidth(mt), 1e-6);
	let q = floor((pos.xy - u.offset) / u.scale);
	let size = u.size;
	var col = u.background.rgb;
	if (all(q >= vec2<f32>(0.0)) && all(q < size)) { col = textureLoad(image, vec2<i32>(q), 0).rgb; }
	if (u.between != 0.0) {
		let p = clamp((pos.xy - u.offset) / u.scale - 0.5, vec2<f32>(0.0), size - 1.0);
		let a = vec2<i32>(p);
		let b = min(a + 1, vec2<i32>(size) - 1);
		let f = fract(p);
		let above = mix(textureLoad(image, a, 0).rgb, textureLoad(image, vec2<i32>(b.x, a.y), 0).rgb, f.x);
		let below = mix(textureLoad(image, vec2<i32>(a.x, b.y), 0).rgb, textureLoad(image, b, 0).rgb, f.x);
		if (all(q >= vec2<f32>(0.0)) && all(q < size)) { col = mix(above, below, f.y); }
	}
	if (u.cut_kind != 0u && u.cut_look != 0u) {
		if (u.cut_look == 2u && m < 1.0) { col = mix(col, CUT_FILL, 0.3); }
		var edge = abs(m - 1.0) / w; // pixels from the bottom's outline
		if (u.top_on != 0u) { edge = min(edge, abs(mt - 1.0) / wt); }
		for (var i = 0u; i < u.seg_count; i++) { edge = min(edge, seg_dist(pos.xy, u.segs[i])); }
		if (edge < 1.25) { col = CUT_OUTLINE; }
	}
	return vec4<f32>(col, 1.0);
}
`

Upscale_Params :: struct {
	offset:     [2]f32,
	scale:      f32,
	between:    f32,
	background: [4]f32,
	g0, gx, gy: [2]f32,
	cut_centre: [2]f32,
	cut_half:   [2]f32,
	cut_u:      [2]f32,
	cut_v:      [2]f32,
	cut_kind:   u32,
	cut_look:   u32,
	t0, tx, ty: [2]f32,
	seg_count:  u32,
	top_on:     u32,
	segs:       [4][4]f32,
	size:       [2]f32,
	_pad:       [2]f32,
}
#assert(size_of(Upscale_Params) == 208)

// What the upscale draws over the picture: the cut, on the ground plane, or
// with heights as a box: its outline at the bottom and the top and the
// vertical edges between them.
Cut_Overlay :: struct {
	cut:        cpu.Cut,
	look:       u32, // 0 hidden, 1 outline, 2 fill and outline
	g0, gx, gy: [2]f32, // (x, z) on the bottom's plane under surface pixel w: g0 + w.x gx + w.y gy
	t0, tx, ty: [2]f32, // the same on the top's
	top_on:     bool,
	segs:       [4][4]f32, // vertical edges, window pixels
	seg_count:  u32,
}

// The plane the cut is drawn and edited on: its bottom, or the ground.
cut_plane :: proc(c: cpu.Cut, ground_y: f32) -> f32 {
	return c.bottom if c.heights else ground_y
}

// The overlay's mappings and edges, in surface pixels.
cut_overlay :: proc(c: cpu.Cut, look: u32, game: cpu.Game, win, target_px: [2]f32, ground_y: f32) -> Cut_Overlay {
	mapping :: proc(game: cpu.Game, win, target_px: [2]f32, y: f32) -> (o, x, z: [2]f32) {
		at :: proc(game: cpu.Game, w, win, target_px: [2]f32, y: f32) -> [2]f32 {
			p := cpu.game_ground_at(game, w, win, target_px, y)
			return {p.x, p.z}
		}
		o = at(game, {0, 0}, win, target_px, y)
		return o, at(game, {1, 0}, win, target_px, y) - o, at(game, {0, 1}, win, target_px, y) - o
	}
	ov := Cut_Overlay{cut = c, look = look}
	ov.g0, ov.gx, ov.gy = mapping(game, win, target_px, cut_plane(c, ground_y))
	if !c.heights || c.kind == .None do return ov
	ov.top_on = true
	ov.t0, ov.tx, ov.ty = mapping(game, win, target_px, c.top)
	edge :: proc(game: cpu.Game, c: cpu.Cut, l, win, target_px: [2]f32) -> [4]f32 {
		p := cpu.cut_world(c, l)
		a := cpu.game_to_window(game, {p.x, c.bottom, p.y}, win, target_px)
		b := cpu.game_to_window(game, {p.x, c.top, p.y}, win, target_px)
		return {a.x, a.y, b.x, b.y}
	}
	if c.kind == .Rect {
		// the four corners
		for k in 0 ..< 4 {
			l := [2]f32{c.half.x if k & 1 != 0 else -c.half.x, c.half.y if k & 2 != 0 else -c.half.y}
			ov.segs[k] = edge(game, c, l, win, target_px)
		}
		ov.seg_count = 4
	} else {
		// the ellipse's sides as seen: its leftmost and rightmost points on screen
		lo, hi := max(f32), -max(f32)
		left, right: [2]f32
		for k in 0 ..< 256 {
			a := f32(k) / 256 * 2 * math.PI
			l := [2]f32{c.half.x * math.cos(a), c.half.y * math.sin(a)}
			p := cpu.cut_world(c, l)
			x := cpu.game_to_window(game, {p.x, c.bottom, p.y}, win, target_px).x
			if x < lo do lo, left = x, l
			if x > hi do hi, right = x, l
		}
		ov.segs[0] = edge(game, c, left, win, target_px)
		ov.segs[1] = edge(game, c, right, win, target_px)
		ov.seg_count = 2
	}
	return ov
}

Upscale :: struct {
	module:   wgpu.ShaderModule,
	pipeline: wgpu.RenderPipeline,
	bgl:      wgpu.BindGroupLayout,
	params:   wgpu.Buffer,
	group:    wgpu.BindGroup,
	source:   wgpu.TextureView, // what `group` was made for
}

upscale_init :: proc(g: ^gpu.Device) -> (u: Upscale, ok: bool) {
	u.module = wgpu.DeviceCreateShaderModule(g.device, &{label = "upscale.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = UPSCALE_WGSL}})
	u.pipeline = wgpu.DeviceCreateRenderPipeline(g.device, &{
		label = "upscale",
		vertex = {module = u.module, entryPoint = "vs_main"},
		fragment = &{
			module = u.module, entryPoint = "fs_main", targetCount = 1,
			targets = &wgpu.ColorTargetState{format = g.config.format, writeMask = wgpu.ColorWriteMaskFlags_All},
		},
		primitive = {topology = .TriangleList},
		multisample = {count = 1, mask = 0xFFFFFFFF},
	})
	if u.pipeline == nil {
		fmt.eprintln("upscale: no pipeline (the error is printed above)")
		return u, false
	}
	u.bgl = wgpu.RenderPipelineGetBindGroupLayout(u.pipeline, 0)
	u.params = wgpu.DeviceCreateBuffer(g.device, &{label = "upscale params", usage = {.Uniform, .CopyDst}, size = size_of(Upscale_Params)})
	return u, true
}

// Lays w x h pixels of `source`, from its top left corner, over a window of `win` pixels for this frame: its
// pixels as squares, the game's look, or `smooth`. It covers the window, or
// lies where `place` says: its corner & the window pixels per pixel of it.
upscale_set :: proc(g: ^gpu.Device, u: ^Upscale, source: wgpu.TextureView, w, h: u32, win: [2]f32, overlay: Cut_Overlay = {}, smooth := false, place: Maybe([3]f32) = nil) {
	if u.source != source {
		if u.group != nil do wgpu.BindGroupRelease(u.group)
		e := [2]wgpu.BindGroupEntry{
			{binding = 0, textureView = source},
			{binding = 1, buffer = u.params, size = size_of(Upscale_Params)},
		}
		u.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "upscale", layout = u.bgl, entryCount = len(e), entries = &e[0]})
		u.source = source
	}
	offset, scale := cpu.cover(win, {f32(w), f32(h)})
	if p, ok := place.?; ok do offset, scale = p.xy, p.z
	bg := BACKGROUND
	params := Upscale_Params{
		offset = offset, scale = scale, between = 1 if smooth else 0, background = {f32(bg.r) / 255, f32(bg.g) / 255, f32(bg.b) / 255, 1},
		g0 = overlay.g0, gx = overlay.gx, gy = overlay.gy,
		cut_centre = overlay.cut.centre, cut_half = overlay.cut.half,
		cut_kind = u32(overlay.cut.kind), cut_look = overlay.look,
		t0 = overlay.t0, tx = overlay.tx, ty = overlay.ty,
		top_on = u32(overlay.top_on), seg_count = overlay.seg_count, segs = overlay.segs,
		size = {f32(w), f32(h)},
	}
	params.cut_u, params.cut_v = cpu.cut_axes(overlay.cut.angle)
	wgpu.QueueWriteBuffer(g.queue, u.params, 0, &params, size_of(params))
}

upscale_draw :: proc(u: ^Upscale, pass: wgpu.RenderPassEncoder) {
	wgpu.RenderPassEncoderSetPipeline(pass, u.pipeline)
	wgpu.RenderPassEncoderSetBindGroup(pass, 0, u.group)
	wgpu.RenderPassEncoderDraw(pass, 3, 1, 0, 0)
}

upscale_destroy :: proc(u: ^Upscale) {
	if u.group != nil do wgpu.BindGroupRelease(u.group)
	if u.bgl != nil do wgpu.BindGroupLayoutRelease(u.bgl)
	if u.pipeline != nil do wgpu.RenderPipelineRelease(u.pipeline)
	if u.module != nil do wgpu.ShaderModuleRelease(u.module)
	gpu.release_buffer(u.params)
	u^ = {}
}

// ---------------------------------------------------------------------------
// --check of the game camera's cached path. The project pass runs for camera
// `at` with the margin, the sort after it; then the reproject kernel for
// camera `now` (turned and panned, but short of a re-sort). Every slot j is
// compared with cpu.project_splat(cloud[src[j]], now) without the screen cull:
// a splat the CPU finds behind or outside the depth range must come back
// with radius and opacity 0, the rest as the project check compares them.
// The count must be the one the project pass left. The sorted order is not
// touched by the reproject, so the sort's own check covers it; tiles_check
// with reproject = true then draws from this state.
// ---------------------------------------------------------------------------

game_check :: proc(g: ^gpu.Device, p: ^Project, s: ^Sort, cloud: []cpu.Packed_Splat, at, now: cpu.Project_Camera) -> bool {
	k := u64(min(CHECK_SAMPLE, int(p.count)))
	off_proj := u64(32)
	off_src := off_proj + k * size_of(cpu.Projected)
	size := off_src + k * 4
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "game check readback", usage = {.MapRead, .CopyDst}, size = size})
	defer gpu.release_buffer(rb)

	// the re-sort frame: its own submit, so the reproject's params are not
	// written over by the next queue write before it runs
	project_set_camera(g, p, at, write_src = true)
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	project_encode(p, enc, nil)
	if s != nil && s.scatter != nil do sort_encode(s, enc, nil)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, p.args, 0, rb, 0, 16)
	cmd := wgpu.CommandEncoderFinish(enc, nil)
	wgpu.QueueSubmit(g.queue, {cmd})
	wgpu.CommandBufferRelease(cmd)
	wgpu.CommandEncoderRelease(enc)

	project_set_camera(g, p, now, write_src = true, reset = false)
	enc = wgpu.DeviceCreateCommandEncoder(g.device, nil)
	reproject_encode(p, enc, nil)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, p.args, 0, rb, 16, 16)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, p.projected, 0, rb, off_proj, k * size_of(cpu.Projected))
	wgpu.CommandEncoderCopyBufferToBuffer(enc, p.src, 0, rb, off_src, k * 4)
	cmd = wgpu.CommandEncoderFinish(enc, nil)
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
		fmt.eprintln("game check: readback failed")
		return false
	}
	defer wgpu.BufferUnmap(rb)
	bytes := wgpu.BufferGetConstMappedRange(rb, 0, uint(size))
	sorted := (^u32)(&bytes[VISIBLE_OFFSET])^
	after := (^u32)(&bytes[16 + VISIBLE_OFFSET])^
	n := min(u64(sorted), k)
	got := ([^]cpu.Projected)(&bytes[off_proj])[:n]
	src := ([^]u32)(&bytes[off_src])[:n]

	cpu_sorted := 0
	for sp in cloud do if _, c := cpu.project_splat(sp, at); c == .Visible do cpu_sorted += 1
	cpu_in_view := 0
	exact := now
	exact.margin = 0
	for sp in cloud do if _, c := cpu.project_splat(sp, exact); c == .Visible do cpu_in_view += 1

	e: struct {
		ndc, radius, conic: f64,
		rgba, bad_src, not_zeroed, over: int,
	}
	moved := 0 // slots whose centre the new camera moved: the kernel ran
	for i in 0 ..< int(n) {
		if src[i] >= u32(len(cloud)) {
			e.bad_src += 1
			continue
		}
		want, c := cpu.project_splat(cloud[src[i]], now, cull_off_screen = false)
		w := got[i]
		if c != .Visible {
			if w.radius != 0 || w.rgba != 0 do e.not_zeroed += 1
			continue
		}
		old, _ := cpu.project_splat(cloud[src[i]], at, cull_off_screen = false)
		if abs(w.ndc.x - old.ndc.x) > 1e-3 || abs(w.ndc.y - old.ndc.y) > 1e-3 do moved += 1
		e.ndc = max(e.ndc, f64(abs(w.ndc.x - want.ndc.x)), f64(abs(w.ndc.y - want.ndc.y)))
		rr := f64(abs(w.radius - want.radius) / max(want.radius, 1)) // 0071: Brush's footprint can be 0
		e.radius = max(e.radius, rr)
		cn := max(abs(want.conic[0]), abs(want.conic[2]))
		cr: f64
		for j in 0 ..< 3 do cr = max(cr, f64(abs(w.conic[j] - want.conic[j]) / cn))
		e.conic = max(e.conic, cr)
		if w.rgba != want.rgba do e.rgba += 1
		if rr > 1e-3 || cr > 1e-3 do e.over += 1
	}

	count_diff := abs(int(sorted) - cpu_sorted)
	ok := count_diff <= max(10, cpu_sorted / 100_000) && after == sorted && e.bad_src == 0 && e.not_zeroed == 0 &&
	      e.rgba == 0 && e.over <= int(n) / 10_000 && e.ndc < 1e-4 && moved > int(n) / 2
	check.line(
		"check reproject  sorted with the margin gpu %d cpu %d (%+d), %d in the exact view  |  count after %d  |  %d compared, %d moved: ndc %.1e  radius %.1e  conic %.1e  over 1e-3: %d  colour %d  not zeroed %d  |  %s",
		sorted, cpu_sorted, int(sorted) - cpu_sorted, cpu_in_view, after, n, moved, e.ndc, e.radius, e.conic, e.over, e.rgba, e.not_zeroed,
		"ok" if ok else "MISMATCH",
	)
	return ok
}

// sandtable's level.json "view": { "target": [x, y, z], "azimuth": a, "viewHeight": h }
Stored_View :: struct {
	target:      cpu.Vec3,
	azimuth:     f32,
	view_height: f32,
}
