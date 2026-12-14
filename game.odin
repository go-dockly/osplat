package main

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

import "vendor:wgpu"

import "cpu"

Art_Target :: struct {
	color:      wgpu.Texture,
	color_view: wgpu.TextureView,
	depth:      Depth,
	w, h:       u32,
}

art_ensure :: proc(g: ^Gpu, a: ^Art_Target, w, h: u32) {
	if a.color != nil && a.w == w && a.h == h do return
	art_destroy(a)
	a.w, a.h = w, h
	a.color = wgpu.DeviceCreateTexture(g.device, &{
		label = "art target", usage = {.RenderAttachment, .TextureBinding}, dimension = ._2D,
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
	_pad: f32,
	background: vec4<f32>,
}
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var<uniform> u: U;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
	let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
	return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
	let q = floor((pos.xy - u.offset) / u.scale);
	let size = vec2<f32>(textureDimensions(image));
	if (any(q < vec2<f32>(0.0)) || any(q >= size)) { return u.background; }
	return textureLoad(image, vec2<i32>(q), 0);
}
`

Upscale_Params :: struct {
	offset:     [2]f32,
	scale:      f32,
	_pad:       f32,
	background: [4]f32,
}
#assert(size_of(Upscale_Params) == 32)

Upscale :: struct {
	module:   wgpu.ShaderModule,
	pipeline: wgpu.RenderPipeline,
	bgl:      wgpu.BindGroupLayout,
	params:   wgpu.Buffer,
	group:    wgpu.BindGroup,
	source:   wgpu.TextureView, // what `group` was made for
}

upscale_init :: proc(g: ^Gpu) -> (u: Upscale, ok: bool) {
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

// Lays `source` (w x h) over a window of `win` pixels for this frame.
upscale_set :: proc(g: ^Gpu, u: ^Upscale, source: wgpu.TextureView, w, h: u32, win: [2]f32) {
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
	bg := BACKGROUND
	params := Upscale_Params{offset = offset, scale = scale, background = {f32(bg.r) / 255, f32(bg.g) / 255, f32(bg.b) / 255, 1}}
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
	release_buffer(u.params)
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

game_check :: proc(g: ^Gpu, p: ^Project, s: ^Sort, cloud: []cpu.Packed_Splat, at, now: cpu.Project_Camera) -> bool {
	k := u64(min(CHECK_SAMPLE, int(p.count)))
	off_proj := u64(32)
	off_src := off_proj + k * size_of(cpu.Projected)
	size := off_src + k * 4
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "game check readback", usage = {.MapRead, .CopyDst}, size = size})
	defer release_buffer(rb)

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
		rr := f64(abs(w.radius - want.radius) / want.radius)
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
	fmt.printfln(
		"check reproject  sorted with the margin gpu %d cpu %d (%+d), %d in the exact view  |  count after %d  |  %d compared, %d moved: ndc %.1e  radius %.1e  conic %.1e  over 1e-3: %d  colour %d  not zeroed %d  |  %s",
		sorted, cpu_sorted, int(sorted) - cpu_sorted, cpu_in_view, after, n, moved, e.ndc, e.radius, e.conic, e.over, e.rgba, e.not_zeroed,
		"ok" if ok else "MISMATCH",
	)
	return ok
}
