package main

// splatview: the wgpu Gaussian-splat viewer prototype (see README, "Viewer").
//
// Step 1 of the plan: window, device, frame loop, orbit camera and a frame-time
// readout. What it draws is a ground grid and the three axes, there only to
// show the camera and the uniform path work; splats replace them from step 2.

import "core:fmt"
import "core:os"
import "core:strconv"
import "core:strings"
import "core:time"

import "vendor:glfw"
import "vendor:wgpu"

import "cpu"

// sandtable's clear colour (app/main.odin BACKGROUND), so screenshots match.
BACKGROUND :: [4]u8{16, 14, 20, 255}

// How often the window title's readout refreshes, and how long the start is
// left out of the exit summary (shader compiles, first surface acquire).
READOUT_EVERY :: 500 * time.Millisecond
WARM_UP :: time.Second

Options :: struct {
	width, height: i32,
	vsync:         bool,
	hidpi:         bool,
	seconds:       f64, // > 0: quit after this long and print the summary
}

usage :: proc() {
	fmt.eprintln(`usage: splatview [flags]
  --size WxH     window size in points, default 1280x720
  --vsync        cap at the display's refresh (default: uncapped, to measure)
  --hidpi        render at the Retina resolution (default: one pixel per point, as sandtable)
  --seconds S    quit after S seconds and print the frame-time summary`)
}

parse_options :: proc(args: []string) -> (o: Options, ok: bool) {
	o = {width = 1280, height = 720}
	for i := 0; i < len(args); i += 1 {
		a := args[i]
		next :: proc(args: []string, i: ^int) -> (string, bool) {
			if i^ + 1 >= len(args) do return "", false
			i^ += 1
			return args[i^], true
		}
		switch a {
		case "--vsync":
			o.vsync = true
		case "--hidpi":
			o.hidpi = true
		case "--size":
			v := next(args, &i) or_return
			parts := strings.split(v, "x", context.temp_allocator)
			if len(parts) != 2 do return o, false
			w, wok := strconv.parse_int(parts[0])
			h, hok := strconv.parse_int(parts[1])
			if !wok || !hok || w <= 0 || h <= 0 do return o, false
			o.width, o.height = i32(w), i32(h)
		case "--seconds":
			v := next(args, &i) or_return
			o.seconds = strconv.parse_f64(v) or_return
		case "-h", "--help":
			return o, false
		case:
			fmt.eprintfln("unknown flag %q", a)
			return o, false
		}
	}
	return o, true
}

// Input gathered by GLFW callbacks between frames.
Input :: struct {
	scroll_y: f32,
	resized:  bool,
	reset:    bool,
}
input: Input

main :: proc() {
	opts, ok := parse_options(os.args[1:])
	if !ok {
		usage()
		os.exit(2)
	}

	if !glfw.Init() {
		fmt.eprintln("glfw: init failed")
		os.exit(1)
	}
	defer glfw.Terminate()

	glfw.WindowHint(glfw.CLIENT_API, glfw.NO_API) // wgpu owns the surface, no GL context
	// raylib (and so sandtable) turns the Retina framebuffer off unless asked
	// for HIGHDPI: a 1280 x 720 window there is 1280 x 720 pixels. Match it, or
	// the prototype would shade four times the pixels and the comparison would
	// be unfair to it.
	glfw.WindowHint(glfw.COCOA_RETINA_FRAMEBUFFER, b32(opts.hidpi))
	window := glfw.CreateWindow(opts.width, opts.height, "splatview", nil, nil)
	if window == nil {
		fmt.eprintln("glfw: no window")
		os.exit(1)
	}
	defer glfw.DestroyWindow(window)

	glfw.SetFramebufferSizeCallback(window, proc "c" (w: glfw.WindowHandle, width, height: i32) {input.resized = true})
	glfw.SetScrollCallback(window, proc "c" (w: glfw.WindowHandle, dx, dy: f64) {input.scroll_y += f32(dy)})
	glfw.SetKeyCallback(window, proc "c" (w: glfw.WindowHandle, key, scancode, action, mods: i32) {
		if action != glfw.PRESS do return
		switch key {
		case glfw.KEY_ESCAPE, glfw.KEY_Q:
			glfw.SetWindowShouldClose(w, true)
		case glfw.KEY_R:
			input.reset = true
		}
	})

	g, gpu_ok := gpu_init(window, {vsync = opts.vsync})
	if !gpu_ok do os.exit(1)
	defer gpu_destroy(&g)

	scene, scene_ok := grid_init(&g)
	if !scene_ok do os.exit(1)
	defer grid_destroy(&scene)

	// No cloud yet: frame a 10 m scene around the origin, as sandtable frames
	// a capture of that size.
	EXTENT :: f32(10)
	cam := cpu.orbit_frame({0, 0, 0}, EXTENT)

	frames_ms := make([dynamic]f64, 0, 1 << 16)
	defer delete(frames_ms)
	recent: cpu.Rolling

	start := time.tick_now()
	last_frame := start
	last_readout := start
	last_cursor: [2]f64
	last_cursor.x, last_cursor.y = glfw.GetCursorPos(window)

	for !glfw.WindowShouldClose(window) {
		free_all(context.temp_allocator)
		glfw.PollEvents()

		// ---- timing: wall clock between frame starts, as sandtable's bench ----
		now := time.tick_now()
		dt_ms := time.duration_milliseconds(time.tick_diff(last_frame, now))
		last_frame = now
		if time.tick_diff(start, now) > WARM_UP do append(&frames_ms, dt_ms)
		cpu.rolling_push(&recent, dt_ms)

		if opts.seconds > 0 && time.duration_seconds(time.tick_diff(start, now)) >= opts.seconds {
			glfw.SetWindowShouldClose(window, true)
		}

		// ---- input --------------------------------------------------------
		if input.resized {
			input.resized = false
			gpu_resize(&g, glfw.GetFramebufferSize(window))
		}
		cx, cy := glfw.GetCursorPos(window)
		if glfw.GetMouseButton(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS {
			cpu.orbit_drag(&cam, f32(cx - last_cursor.x), f32(cy - last_cursor.y))
		}
		last_cursor = {cx, cy}
		if input.scroll_y != 0 {
			cpu.orbit_zoom(&cam, input.scroll_y)
			input.scroll_y = 0
		}
		if input.reset {
			input.reset = false
			cam = cpu.orbit_frame({0, 0, 0}, EXTENT)
		}

		// ---- readout ------------------------------------------------------
		if time.tick_diff(last_readout, now) >= READOUT_EVERY {
			last_readout = now
			s := cpu.rolling_summary(&recent)
			cpu.rolling_clear(&recent)
			title := fmt.ctprintf(
				"splatview  %.0f fps  %.2f ms  p95 %.2f  |  %dx%d %v  %v  |  %d errors",
				s.mean_fps, s.mean_ms, s.p95_ms, g.config.width, g.config.height, g.config.presentMode, g.backend, gpu_errors,
			)
			glfw.SetWindowTitle(window, title)
		}

		// ---- frame --------------------------------------------------------
		w, h := f32(g.config.width), f32(g.config.height)
		near, far := cpu.clip_planes(EXTENT, false, 0)
		view_proj := cpu.perspective(cam.fovy_deg, w / h, near, far) * cpu.orbit_view(cam)
		render_frame(&g, &scene, view_proj, window)
	}

	s := cpu.summarize(frames_ms[:])
	fmt.printfln(
		"summary: %d frames after %v warm-up  mean %.2f ms (%.0f fps)  p50 %.2f  p95 %.2f  p99 %.2f  max %.2f  |  %dx%d px, %v, %v  |  %d wgpu errors",
		s.frames, WARM_UP, s.mean_ms, s.mean_fps, s.p50_ms, s.p95_ms, s.p99_ms, s.max_ms,
		g.config.width, g.config.height, g.config.presentMode, g.backend, gpu_errors,
	)
	wgpu.DevicePoll(g.device, true) // let in-flight work finish before releasing
}

render_frame :: proc(g: ^Gpu, scene: ^Grid, view_proj: cpu.Mat4, window: glfw.WindowHandle) {
	st := wgpu.SurfaceGetCurrentTexture(g.surface)
	switch st.status {
	case .SuccessOptimal, .SuccessSuboptimal:
	case .Timeout, .Outdated, .Lost:
		// The surface changed under us (resize, display switch): reconfigure,
		// skip this frame.
		if st.texture != nil do wgpu.TextureRelease(st.texture)
		gpu_resize(g, glfw.GetFramebufferSize(window))
		return
	case .Occluded:
		return
	case .Error:
		fmt.panicf("wgpu: could not get the surface texture: %v", st.status)
	}
	defer wgpu.TextureRelease(st.texture)

	target := wgpu.TextureCreateView(st.texture, nil)
	defer wgpu.TextureViewRelease(target)

	vp := view_proj
	wgpu.QueueWriteBuffer(g.queue, scene.uniforms, 0, &vp, size_of(vp))

	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	defer wgpu.CommandEncoderRelease(enc)

	bg := BACKGROUND
	pass := wgpu.CommandEncoderBeginRenderPass(enc, &{
		colorAttachmentCount = 1,
		colorAttachments = &wgpu.RenderPassColorAttachment{
			view       = target,
			loadOp     = .Clear,
			storeOp    = .Store,
			depthSlice = wgpu.DEPTH_SLICE_UNDEFINED,
			clearValue = {f64(bg.r) / 255, f64(bg.g) / 255, f64(bg.b) / 255, 1},
		},
	})
	grid_draw(scene, pass)
	wgpu.RenderPassEncoderEnd(pass)
	wgpu.RenderPassEncoderRelease(pass)

	cmd := wgpu.CommandEncoderFinish(enc, nil)
	defer wgpu.CommandBufferRelease(cmd)
	wgpu.QueueSubmit(g.queue, {cmd})
	wgpu.SurfacePresent(g.surface)
}
