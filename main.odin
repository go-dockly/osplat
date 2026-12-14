package main

// splatview: the wgpu Gaussian-splat viewer prototype (see README.md).
//
// Steps 1-2 of the plan: window, device, frame loop, orbit camera, a
// frame-time readout, and a .ply loaded, packed and uploaded to one storage
// buffer. Splats are drawn as points at their centres until the project and
// draw passes exist; the grid and axes stay to show the camera.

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

// What the render pass draws of the splats. Comparing frame times between
// the modes measures the draw when the GPU's own render-pass timestamps
// cannot be trusted (see project.odin, on_timer_mapped).
Draw_Mode :: enum {
	Tiles,     // the compute tile rasteriser (tiles.odin), soft only
	Gaussians, // the hardware draw: one quad per visible splat
	Points,    // one point per splat, all of them (the step 2 stand-in)
	None,      // project only
}

Options :: struct {
	width, height: i32,
	vsync:         bool,
	hidpi:         bool,
	seconds:       f64, // > 0: quit after this long and print the summary
	path:          string, // the .ply; none: the grid alone
	check:         bool,   // compare the project pass with the CPU reference at start
	draw:          Draw_Mode,
	crisp:         bool,
	no_sort:       bool,   // draw in the project pass's order, to measure the sort
}

usage :: proc() {
	fmt.eprintln(`usage: splatview [flags] [cloud.ply]
  --size WxH     window size in points, default 1280x720
  --vsync        cap at the display's refresh (default: uncapped, to measure)
  --hidpi        render at the Retina resolution (default: one pixel per point, as sandtable)
  --seconds S    quit after S seconds and print the frame-time summary
  --check        compare the GPU project pass with the CPU reference for three cameras, then run
  --draw MODE    tiles (default), gaussians, points or none: what is drawn of the splats
  --crisp        start in sandtable's crisp mode (opaque ellipses, depth tested)
  --no-sort      skip the sort: soft splats blend in the wrong order, but the sort's cost shows by difference`)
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
		case "--check":
			o.check = true
		case "--crisp":
			o.crisp = true
		case "--no-sort":
			o.no_sort = true
		case "--draw":
			v := next(args, &i) or_return
			switch v {
			case "tiles":     o.draw = .Tiles
			case "gaussians": o.draw = .Gaussians
			case "points":    o.draw = .Points
			case "none":      o.draw = .None
			case:             return o, false
			}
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
			if len(a) > 0 && a[0] == '-' || o.path != "" {
				fmt.eprintfln("unknown flag or second file %q", a)
				return o, false
			}
			o.path = a
		}
	}
	return o, true
}

// Input gathered by GLFW callbacks between frames.
Input :: struct {
	scroll_y: f32,
	resized:  bool,
	reset:    bool,
	grid:     bool, // G toggles it
	cycle:    bool, // P: next draw mode
	crisp:    bool, // C toggles it
}
input := Input{grid = true}

main :: proc() {
	opts, ok := parse_options(os.args[1:])
	if !ok {
		usage()
		os.exit(2)
	}

	// Load first: a bad file should fail before a window opens, and the
	// window should not sit frozen for the seconds a big file takes.
	cloud: []cpu.Packed_Splat
	info: cpu.Load_Info
	if opts.path != "" {
		err: cpu.Ply_Error
		detail: string
		cloud, info, err, detail = cpu.load_ply(opts.path)
		if err != .None {
			fmt.eprintfln("%s: %v %s", opts.path, err, detail)
			os.exit(1)
		}
		h := info.header
		fmt.printfln(
			"load: %d splats in the file, %d properties (%d bytes each), %d kept; dropped %d transparent, %d not finite; %.2f s (%.0f MB/s)",
			h.count, h.properties, h.stride, info.kept, info.dropped[.Transparent], info.dropped[.Not_Finite],
			info.seconds, f64(info.file_bytes) / 1e6 / max(info.seconds, 1e-9),
		)
		fmt.printfln("bounds: centre %.2f, extent %.2f m (2nd-98th percentile, RUB)", info.center, info.extent)
	}

	if !glfw.Init() {
		fmt.eprintln("glfw: init failed")
		os.exit(1)
	}
	defer glfw.Terminate()

	glfw.WindowHint(glfw.CLIENT_API, glfw.NO_API) // wgpu owns the surface, no GL context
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
		case glfw.KEY_G:
			input.grid = !input.grid
		case glfw.KEY_P:
			input.cycle = true
		case glfw.KEY_C:
			input.crisp = !input.crisp
		}
	})

	g, gpu_ok := gpu_init(window, {vsync = opts.vsync}, surface_size(window, opts.hidpi))
	if !gpu_ok do os.exit(1)
	defer gpu_destroy(&g)

	scene, scene_ok := grid_init(&g)
	if !scene_ok do os.exit(1)
	defer grid_destroy(&scene)

	splats: Splats
	if len(cloud) > 0 {
		splats_ok: bool
		splats, splats_ok = splats_init(&g, cloud, scene.uniforms)
		if !splats_ok do os.exit(1)
	}
	defer splats_destroy(&splats)

	project: Project
	if splats.count > 0 {
		project_ok: bool
		project, project_ok = project_init(&g, &splats)
		if !project_ok do os.exit(1)
	}
	defer project_destroy(&project)

	sorter: Sort
	if project.pipeline != nil && !opts.no_sort {
		sort_ok: bool
		sorter, sort_ok = sort_init(&g, "depth sort", project.count, project.keys, project.values, project.args, cpu.DEPTH_KEY_BITS)
		if !sort_ok do os.exit(1)
	}
	defer sort_destroy(&sorter)

	draw: Draw
	if project.pipeline != nil {
		draw_ok: bool
		draw, draw_ok = draw_init(&g, &project)
		if !draw_ok do os.exit(1)
	}
	defer draw_destroy(&draw)
	depth: Depth
	defer depth_destroy(&depth)
	tiles: Tiles
	defer tiles_destroy(&tiles)
	mode := opts.draw
	input.crisp = opts.crisp
	// with a cloud the grid starts hidden: in tiles mode it is drawn over the image
	input.grid = splats.count == 0

	timer: Gpu_Timer
	timer_init(&g, &timer)
	defer timer_destroy(&timer)

	if opts.check && splats.count > 0 {
		cams, names := check_cameras(info.center, info.extent, {f32(g.config.width), f32(g.config.height)})
		if !project_check(&g, &project, cloud, cams[:], names[:]) {
			fmt.eprintln("check: the project pass does not match the CPU reference")
		}
		// orbit: every splat visible; inside: a fraction, so blocks past the count are exercised
		for c in cams[:2] do if sorter.scatter != nil && !sort_check(&g, &project, &sorter, c) {
			fmt.eprintln("check: the GPU sort does not match the CPU reference")
		}
		if sorter.scatter != nil {
			// the tiles at the window's size, for the orbit and the inside view
			if !tiles_ensure(&g, &tiles, &project, sorter.out_vals) do os.exit(1)
			for c in cams[:2] {
				cc := c
				cc.screen = {f32(g.config.width), f32(g.config.height)}
				if !tiles_check(&g, &project, &sorter, &tiles, cc) {
					fmt.eprintln("check: the tile rasteriser does not match the CPU reference")
				}
			}
		}
	}
	delete(cloud) // the GPU has its copy

	// Frame the cloud as sandtable's frame_camera does; with no cloud, a
	// 10 m scene around the origin.
	center, extent := cpu.Vec3{}, f32(10)
	if splats.count > 0 do center, extent = info.center, info.extent
	cam := cpu.orbit_frame(center, extent)

	frames_ms := make([dynamic]f64, 0, 1 << 16)
	defer delete(frames_ms)
	recent: cpu.Rolling

	start := time.tick_now()
	// Frame time is the interval between presents. A frame the surface did
	// not give a texture for (window hidden, minimised, mid-resize) is not a
	// frame: counting it once made an idle loop read as 51,000 fps.
	last_present: time.Tick
	skipped: Skipped
	last_readout := start
	last_cursor: [2]f64
	last_cursor.x, last_cursor.y = glfw.GetCursorPos(window)

	for !glfw.WindowShouldClose(window) {
		free_all(context.temp_allocator)
		glfw.PollEvents()

		// ---- timing: wall clock between frame starts, as sandtable's bench ----
		now := time.tick_now()
		if opts.seconds > 0 && time.duration_seconds(time.tick_diff(start, now)) >= opts.seconds {
			glfw.SetWindowShouldClose(window, true)
		}

		// ---- input --------------------------------------------------------
		if input.resized {
			input.resized = false
			gpu_resize(&g, surface_size(window, opts.hidpi))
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
		if input.cycle {
			input.cycle = false
			mode = Draw_Mode((int(mode) + 1) % len(Draw_Mode))
			// the readout's half-second window would mix two modes
			cpu.rolling_clear(&recent)
			for &r in timer.recent do cpu.rolling_clear(&r)
		}
		if input.reset {
			input.reset = false
			cam = cpu.orbit_frame(center, extent)
		}

		// ---- readout ------------------------------------------------------
		if time.tick_diff(last_readout, now) >= READOUT_EVERY {
			last_readout = now
			s := cpu.rolling_summary(&recent)
			cpu.rolling_clear(&recent)
			// GPU time of each pass that ran in the last half second
			gpu_parts := make([dynamic]string, context.temp_allocator)
			for which in Timed {
				r := cpu.rolling_summary(&timer.recent[which])
				if r.frames > 0 do append(&gpu_parts, fmt.tprintf("%s %.2f", TIMED_NAMES[which], r.mean_ms))
				cpu.rolling_clear(&timer.recent[which])
			}
			title := fmt.ctprintf(
				"splatview  %.0f fps  %.2f ms  p95 %.2f  |  %v%s  |  gpu ms: %s  |  %.1f M pairs  |  %.2f of %.2f M visible  |  %dx%d %v  %v  |  %d errors",
				s.mean_fps, s.mean_ms, s.p95_ms, mode, " crisp" if input.crisp && mode == .Gaussians else "", strings.join(gpu_parts[:], "  ", context.temp_allocator),
				f64(timer.pairs) / 1e6, f64(timer.visible) / 1e6, f64(splats.count) / 1e6, g.config.width, g.config.height, g.config.presentMode, g.backend, gpu_errors,
			)
			glfw.SetWindowTitle(window, title)
		}

		// ---- frame --------------------------------------------------------
		w, h := f32(g.config.width), f32(g.config.height)
		near, far := cpu.clip_planes(extent, false, 0)
		pcam := cpu.Project_Camera{
			view   = cpu.orbit_view(cam),
			proj   = cpu.perspective(cam.fovy_deg, w / h, near, far),
			screen = {w, h},
			near   = near,
			far    = far,
		}
		if project.pipeline != nil do project_set_camera(&g, &project, pcam, debug = false)
		if draw.soft != nil do draw_set_frame(&g, &draw, pcam.screen)
		depth_ensure(&g, &depth)
		if mode == .Tiles && sorter.scatter != nil && !tiles_ensure(&g, &tiles, &project, sorter.out_vals) do os.exit(1)
		timer.record = time.tick_diff(start, now) > WARM_UP
		timer_begin_frame(&timer)
		wgpu.InstanceProcessEvents(g.instance) // fires the timing readbacks' callbacks
		switch render_frame(&g, &scene, &splats, &project, &sorter, &tiles, &draw, &depth, &timer, mode, input.crisp, pcam.proj * pcam.view, window, opts.hidpi) {
		case .Presented:
			t := time.tick_now()
			if last_present != {} {
				dt_ms := time.duration_milliseconds(time.tick_diff(last_present, t))
				if time.tick_diff(start, t) > WARM_UP do append(&frames_ms, dt_ms)
				cpu.rolling_push(&recent, dt_ms)
			}
			last_present = t
		case .Occluded:
			skipped.occluded += 1
			last_present = {} // the gap is not a frame time
			time.sleep(10 * time.Millisecond) // nothing to draw: do not spin
		case .Reconfigured:
			skipped.reconfigured += 1
			last_present = {}
		}
	}

	s := cpu.summarize(frames_ms[:])
	fmt.printfln(
		"summary: %d frames after %v warm-up  mean %.2f ms (%.0f fps)  p50 %.2f  p95 %.2f  p99 %.2f  max %.2f  |  %dx%d px, %v, %v  |  %d wgpu errors  |  skipped: %d hidden, %d surface reconfigured",
		s.frames, WARM_UP, s.mean_ms, s.mean_fps, s.p50_ms, s.p95_ms, s.p99_ms, s.max_ms,
		g.config.width, g.config.height, g.config.presentMode, g.backend, gpu_errors,
		skipped.occluded, skipped.reconfigured,
	)
	if timer.queries != nil {
		fmt.printfln("gpu: %v%s at the end, %.2f M visible, %.2f M tile pairs", mode, " crisp" if input.crisp && mode == .Gaussians else "", f64(timer.visible) / 1e6, f64(timer.pairs) / 1e6)
		for which in Timed {
			a := cpu.summarize(timer.all[which][:])
			if a.frames == 0 && timer.invalid[which] == 0 do continue
			fmt.printfln(
				"gpu %-10s %5d timed (%d invalid)  mean %6.2f ms  p50 %6.2f  p95 %6.2f  max %6.2f",
				TIMED_NAMES[which], a.frames, timer.invalid[which], a.mean_ms, a.p50_ms, a.p95_ms, a.max_ms,
			)
		}
	}
	if skipped.occluded > 0 {
		fmt.println("note: the window was hidden or covered for part of the run; macOS gives no frames then, and those times are not in the summary")
	}
	wgpu.DevicePoll(g.device, true) // let in-flight work finish before releasing
}

// The size the surface renders at. sandtable is raylib on OpenGL without
// HIGHDPI, so a 1280 x 720 window there is 1280 x 720 pixels, scaled up by the
// compositor on a Retina screen. GLFW's COCOA_RETINA_FRAMEBUFFER hint cannot
// give the same here: it only applies to OpenGL views, and GetFramebufferSize
// reports the backing pixels (2560 x 1440) whatever it says. With Metal the
// drawable is the size the surface is configured to, and Core Animation
// stretches it over the window, so configuring it at the window's size in
// points gives raylib's behaviour. Resizes and moves to another display both
// arrive through the framebuffer-size callback and come back here.
surface_size :: proc(window: glfw.WindowHandle, hidpi: bool) -> (w, h: i32) {
	if hidpi do return glfw.GetFramebufferSize(window)
	return glfw.GetWindowSize(window)
}

Skipped :: struct {
	occluded:     int, // the window was hidden, minimised or fully covered
	reconfigured: int, // the surface was out of date (resize, display change)
}

Frame_Result :: enum {
	Presented,
	Occluded,
	Reconfigured,
}

render_frame :: proc(g: ^Gpu, scene: ^Grid, splats: ^Splats, project: ^Project, sorter: ^Sort, tiles: ^Tiles, draw: ^Draw, depth: ^Depth, timer: ^Gpu_Timer, mode: Draw_Mode, crisp: bool, view_proj: cpu.Mat4, window: glfw.WindowHandle, hidpi: bool) -> Frame_Result {
	st := wgpu.SurfaceGetCurrentTexture(g.surface)
	switch st.status {
	case .SuccessOptimal, .SuccessSuboptimal:
	case .Timeout, .Outdated, .Lost:
		// The surface changed under us (resize, display switch): reconfigure,
		// skip this frame.
		if st.texture != nil do wgpu.TextureRelease(st.texture)
		gpu_resize(g, surface_size(window, hidpi))
		return .Reconfigured
	case .Occluded:
		return .Occluded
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

	if project.pipeline != nil do project_encode(project, enc, timer)
	// back to front for the blend; points draw every splat and need no order
	if sorter.scatter != nil && (mode == .Gaussians || mode == .Tiles) do sort_encode(sorter, enc, timer)
	if mode == .Tiles && tiles.raster != nil do tiles_encode(tiles, enc, timer)

	bg := BACKGROUND
	pass := wgpu.CommandEncoderBeginRenderPass(enc, &{
		timestampWrites = timer_writes(timer, .Draw),
		depthStencilAttachment = &wgpu.RenderPassDepthStencilAttachment{
			view = depth.view,
			depthLoadOp = .Clear,
			depthStoreOp = .Discard,
			depthClearValue = 1,
		},
		colorAttachmentCount = 1,
		colorAttachments = &wgpu.RenderPassColorAttachment{
			view       = target,
			loadOp     = .Clear,
			storeOp    = .Store,
			depthSlice = wgpu.DEPTH_SLICE_UNDEFINED,
			clearValue = {f64(bg.r) / 255, f64(bg.g) / 255, f64(bg.b) / 255, 1},
		},
	})
	// the tiles' image first, then the grid over it
	if mode == .Tiles && tiles.blit != nil do tiles_blit(tiles, pass)
	if input.grid do grid_draw(scene, pass)
	switch mode {
	case .Tiles:
	case .Gaussians: draw_encode(draw, pass, crisp)
	case .Points:    splats_draw(splats, pass)
	case .None:
	}
	wgpu.RenderPassEncoderEnd(pass)
	wgpu.RenderPassEncoderRelease(pass)
	timer_encode(timer, enc, project.args, tiles.pair_args if mode == .Tiles else nil)

	cmd := wgpu.CommandEncoderFinish(enc, nil)
	defer wgpu.CommandBufferRelease(cmd)
	wgpu.QueueSubmit(g.queue, {cmd})
	timer_after_submit(timer)
	wgpu.SurfacePresent(g.surface)
	return .Presented
}
