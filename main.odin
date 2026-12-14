package main

// splatview: the wgpu Gaussian-splat viewer prototype (see README.md).
//
// Window, device, frame loop, a frame-time readout, a .ply loaded, packed
// and uploaded to one storage buffer, and two cameras: sandtable's free
// orbit camera, drawn at the window's size, and its orthographic game
// camera, drawn into the art target and scaled up over the window, with the
// projected and sorted splats kept between re-sorts as sandtable keeps its
// order (game.odin, cpu/game.odin).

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

Camera_Kind :: enum {
	Orbit, // sandtable's free camera, perspective, at the window's size
	Game,  // sandtable's game camera, orthographic, at the art target's size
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
	camera:        Camera_Kind,
	art:           [2]i32, // the game camera's art target, art pixels
	ss:            i32,    // and its supersampling
	view:          Maybe(Stored_View), // a sandtable level's "view"
	turn:          f32,    // game camera: degrees a second it turns by itself
	crop:          [][2]f32, // footprint (x, z) to keep, at least 3 points; nil: all
	keep:          f32,      // share of the most important splats kept, 0 < keep <= 1
	raster:        Raster_Variant, // the tile raster's batch and sub-tiles
	bin:           Bin_Variant,    // where binning gets each splat's tiles
	sweep:         f64,            // > 0: time every raster variant and binning for this long each, then quit
}

// How long each sweep phase settles (pipeline switch, readbacks of the
// phase before) before it is recorded.
SWEEP_SETTLE :: 0.5

Sweep_Phase :: struct {
	variant: Raster_Variant,
	bin:     Bin_Variant,
}

// sandtable's level.json "view": { "target": [x, y, z], "azimuth": a, "viewHeight": h }
Stored_View :: struct {
	target:      cpu.Vec3,
	azimuth:     f32,
	view_height: f32,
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
  --no-sort      skip the sort: soft splats blend in the wrong order, but the sort's cost shows by difference
  --camera KIND  orbit (default) or game: sandtable's orthographic game camera (V switches)
  --art WxH      the game camera's art target in art pixels, default 448x256
  --ss N         and its supersampling, default 2: the splats are drawn at 896x512
  --view X,Y,Z,AZ,H  the game camera's start: a sandtable level's "view" (target, azimuth, viewHeight)
  --turn DEG     the game camera turns DEG degrees a second by itself (sandtable's bench turns 6)
  --crop "X,Z;X,Z;X,Z..."  keep the splats whose footprint is inside this polygon (K in the game camera picks points)
  --keep F       then keep the share F (0..1] that shows most: opacity times footprint
  --raster NAME  the tile raster: b256s4 (default), b128s4, b64s4, b256s8, b128s8, b64s8, b256all, b128all, b64all
  --bin MODE     count (default: binning works out each splat's tiles) or folded (the project pass stored them)
  --sweep S      tiles mode: time every raster variant, then the other binning, S seconds each, print a table and quit`)
}

parse_options :: proc(args: []string) -> (o: Options, ok: bool) {
	o = {width = 1280, height = 720, art = cpu.DEFAULT_ART, ss = cpu.DEFAULT_SS, keep = 1}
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
		case "--camera":
			v := next(args, &i) or_return
			switch v {
			case "orbit": o.camera = .Orbit
			case "game":  o.camera = .Game
			case:         return o, false
			}
		case "--art":
			v := next(args, &i) or_return
			parts := strings.split(v, "x", context.temp_allocator)
			if len(parts) != 2 do return o, false
			w, wok := strconv.parse_int(parts[0])
			h, hok := strconv.parse_int(parts[1])
			if !wok || !hok || w <= 0 || h <= 0 || w > 4096 || h > 4096 do return o, false
			o.art = {i32(w), i32(h)}
		case "--ss":
			v := next(args, &i) or_return
			n, nok := strconv.parse_int(v)
			if !nok || n < 1 || n > 4 do return o, false
			o.ss = i32(n)
		case "--view":
			v := next(args, &i) or_return
			parts := strings.split(v, ",", context.temp_allocator)
			if len(parts) != 5 do return o, false
			f: [5]f32
			for part, k in parts {
				x, xok := strconv.parse_f32(strings.trim_space(part))
				if !xok do return o, false
				f[k] = x
			}
			if f[4] <= 0 do return o, false
			o.view = Stored_View{target = {f[0], f[1], f[2]}, azimuth = f[3], view_height = f[4]}
		case "--turn":
			v := next(args, &i) or_return
			o.turn = strconv.parse_f32(v) or_return
		case "--raster":
			v := next(args, &i) or_return
			o.raster = raster_variant_by_name(v) or_return
		case "--bin":
			v := next(args, &i) or_return
			switch v {
			case "count":  o.bin = .Count
			case "folded": o.bin = .Folded
			case:          return o, false
			}
		case "--sweep":
			v := next(args, &i) or_return
			o.sweep = strconv.parse_f64(v) or_return
			if o.sweep <= SWEEP_SETTLE do return o, false
		case "--crop":
			v := next(args, &i) or_return
			o.crop = cpu.parse_footprint(v) or_return
		case "--keep":
			v := next(args, &i) or_return
			o.keep = strconv.parse_f32(v) or_return
			if !(o.keep > 0 && o.keep <= 1) do return o, false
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
	scroll_x: f32, // a sideways two-finger swipe: turns the game camera
	scroll_y: f32,
	switch_camera: bool, // V
	turn_steps: int,     // Left / Right: the game camera turns 90° a step
	pick:       bool,    // K: the ground point under the cursor, for --crop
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
	cloud_alloc: []cpu.Packed_Splat // what to free, when pruning took a part of it
	info: cpu.Load_Info
	ground_y: f32 // where K picks: the 5th percentile of height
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

		// Pruning, in place: the crop, then the share kept. The framing
		// follows what is left.
		if opts.crop != nil || opts.keep < 1 {
			before := len(cloud)
			full := cloud // the allocation, to free
			kept := cloud
			if opts.crop != nil do kept = cpu.crop(kept, opts.crop)
			cropped := len(kept)
			threshold: f32
			if opts.keep < 1 do kept, threshold = cpu.keep_most(kept, opts.keep)
			cloud = kept
			cloud_alloc = full
			info.center, info.extent = cpu.robust_bounds(cloud, 0.02, 0.98)
			fmt.printf("prune: %d splats", before)
			if opts.crop != nil do fmt.printf(", %d inside the %d-point crop (%.1f%%)", cropped, len(opts.crop), 100 * f64(cropped) / f64(max(before, 1)))
			if opts.keep < 1 do fmt.printf(", %d kept of those at --keep %.3g (importance >= %.3g)", len(cloud), opts.keep, threshold)
			fmt.printfln("  |  %.2f M left (%.1f%%)", f64(len(cloud)) / 1e6, 100 * f64(len(cloud)) / f64(max(before, 1)))
			fmt.printfln("bounds: centre %.2f, extent %.2f m after pruning", info.center, info.extent)
			if len(cloud) == 0 {
				fmt.eprintln("prune: nothing left")
				os.exit(1)
			}
		}
		ground_y = cpu.height_quantile(cloud, 0.05)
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
	glfw.SetScrollCallback(window, proc "c" (w: glfw.WindowHandle, dx, dy: f64) {
		input.scroll_x += f32(dx)
		input.scroll_y += f32(dy)
	})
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
		case glfw.KEY_V:
			input.switch_camera = true
		case glfw.KEY_K:
			input.pick = true
		case glfw.KEY_LEFT:
			input.turn_steps -= 1
		case glfw.KEY_RIGHT:
			input.turn_steps += 1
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
	art: Art_Target
	defer art_destroy(&art)
	upscale, upscale_ok := upscale_init(&g)
	if !upscale_ok do os.exit(1)
	defer upscale_destroy(&upscale)
	art_px := [2]f32{f32(opts.art.x * opts.ss), f32(opts.art.y * opts.ss)}
	// the raster variants to compile: all of them to check or sweep them
	want_variants := bit_set[Raster_Variant]{opts.raster}
	if opts.check || opts.sweep > 0 do want_variants = ~bit_set[Raster_Variant]{}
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
			if !tiles_ensure(&g, &tiles, &project, sorter.out_vals, g.config.width, g.config.height, want_variants) do os.exit(1)
			tiles_choose(&tiles, opts.raster, opts.bin)
			for c in cams[:2] {
				cc := c
				cc.screen = {f32(g.config.width), f32(g.config.height)}
				if !tiles_check(&g, &project, &sorter, &tiles, cc) {
					fmt.eprintln("check: the tile rasteriser does not match the CPU reference")
				}
			}
		}
		// The game camera, zoomed in to about sandtable's zoom-in end so the
		// margin has splats to keep: its project pass (the margin cull), then
		// a frame between re-sorts (turned 2°, panned) through the reproject
		// kernel, and the tiles drawn from what that left, at the art size.
		gc := cpu.game_frame(info.center, info.extent)
		gc.view_height *= 0.3
		win := [2]f32{f32(g.config.width), f32(g.config.height)}
		at := cpu.game_camera(gc, art_px, win, info.extent)
		if !project_check(&g, &project, cloud, {at}, {"game"}) {
			fmt.eprintln("check: the project pass with the game camera's margin does not match the CPU reference")
		}
		moved := gc
		cpu.game_turn(&moved, 2)
		cpu.game_pan(&moved, 30, -15, win.y)
		half := cpu.game_half_size(gc, art_px, win)
		assert(!cpu.game_needs_sort(cpu.game_sorted_now(gc, half), moved, half), "the check's second camera must not need a re-sort")
		now := cpu.game_camera(moved, art_px, win, info.extent)
		if !game_check(&g, &project, &sorter, cloud, at, now) {
			fmt.eprintln("check: the reproject kernel does not match the CPU reference")
		}
		if sorter.scatter != nil {
			if !tiles_ensure(&g, &tiles, &project, sorter.out_vals, u32(art_px.x), u32(art_px.y), want_variants) do os.exit(1)
			tiles_choose(&tiles, opts.raster, opts.bin)
			if !tiles_check(&g, &project, &sorter, &tiles, now, "game", reproject = true) {
				fmt.eprintln("check: the tiles drawn from the reprojected splats do not match the CPU reference")
			}
		}
	}
	delete(cloud_alloc if cloud_alloc != nil else cloud) // the GPU has its copy

	// Frame the cloud as sandtable's frame_camera does; with no cloud, a
	// 10 m scene around the origin.
	center, extent := cpu.Vec3{}, f32(10)
	if splats.count > 0 do center, extent = info.center, info.extent
	cam := cpu.orbit_frame(center, extent)
	// The game camera's start: framed as sandtable's iso_frame, or a level's view.
	game_start :: proc(center: cpu.Vec3, extent: f32, view: Maybe(Stored_View)) -> cpu.Game {
		c := cpu.game_frame(center, extent)
		if v, ok := view.?; ok do c = cpu.game_with_view(c, v.target, v.azimuth, v.view_height)
		return c
	}
	game := game_start(center, extent, opts.view)
	camera := opts.camera
	sorted_view: cpu.Game_Sorted // the view the cached splats were sorted for
	game_frames, game_resorts := 0, 0 // after the warm-up
	picks: [dynamic][2]f32 // K: footprint points for --crop
	defer delete(picks)
	// --sweep: every raster variant with the binning asked for, then the
	// variant asked for with the other binning
	sweep_phases := make([dynamic]Sweep_Phase)
	defer delete(sweep_phases)
	if opts.sweep > 0 {
		for v in Raster_Variant do append(&sweep_phases, Sweep_Phase{v, opts.bin})
		append(&sweep_phases, Sweep_Phase{opts.raster, .Folded if opts.bin == .Count else .Count})
	}
	sweep_frames := make([][dynamic]f64, len(sweep_phases))
	defer {
		for &f in sweep_frames do delete(f)
		delete(sweep_frames)
	}
	sweep_phase := -1 // this frame's phase, or -1
	sweep_settled := false
	last_loop := time.tick_now()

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
		// --sweep: which phase this frame is in, after the warm-up
		sweep_phase, sweep_settled = -1, false
		if len(sweep_phases) > 0 && mode == .Tiles {
			since := time.duration_seconds(time.tick_diff(start, now)) - time.duration_seconds(WARM_UP)
			if since >= 0 {
				ph := int(since / opts.sweep)
				if ph >= len(sweep_phases) {
					glfw.SetWindowShouldClose(window, true)
				} else {
					sweep_phase = ph
					sweep_settled = since - f64(ph) * opts.sweep >= SWEEP_SETTLE
				}
			}
		}

		// ---- input --------------------------------------------------------
		if input.resized {
			input.resized = false
			gpu_resize(&g, surface_size(window, opts.hidpi))
		}
		dt := f32(time.duration_seconds(time.tick_diff(last_loop, now)))
		last_loop = now
		cx, cy := glfw.GetCursorPos(window)
		dx, dy := f32(cx - last_cursor.x), f32(cy - last_cursor.y)
		last_cursor = {cx, cy}
		left := glfw.GetMouseButton(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
		switch camera {
		case .Orbit:
			if left do cpu.orbit_drag(&cam, dx, dy)
			if input.scroll_y != 0 do cpu.orbit_zoom(&cam, input.scroll_y)
		case .Game:
			// sandtable's iso_update: shift + left, right or middle drag pans,
			// left drag turns; cursor moves are in window points, as is the
			// height the pan scales by
			shift := glfw.GetKey(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS || glfw.GetKey(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
			pan := (shift && left) || glfw.GetMouseButton(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS || glfw.GetMouseButton(window, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS
			_, win_h := glfw.GetWindowSize(window)
			if pan {
				cpu.game_pan(&game, dx, dy, f32(win_h))
			} else if left {
				cpu.game_drag_turn(&game, dx)
			}
			cpu.game_wheel(&game, input.scroll_x, input.scroll_y)
			if input.turn_steps != 0 do cpu.game_turn(&game, 90 * f32(input.turn_steps))
			if input.pick {
				// cursor and window both in points, so this holds with --hidpi
				win_w, _ := glfw.GetWindowSize(window)
				p := cpu.game_ground_at(game, {f32(cx), f32(cy)}, {f32(win_w), f32(win_h)}, art_px, ground_y)
				append(&picks, [2]f32{p.x, p.z})
				b := strings.builder_make(context.temp_allocator)
				for q, k in picks do fmt.sbprintf(&b, "%s%.3f,%.3f", ";" if k > 0 else "", q.x, q.y)
				fmt.printfln("pick %d: x %.3f z %.3f (on y = %.2f)  |  --crop \"%s\"", len(picks), p.x, p.z, ground_y, strings.to_string(b))
			}
			if opts.turn != 0 do cpu.game_turn(&game, opts.turn * dt)
		}
		if input.pick && camera != .Game do fmt.println("pick: K picks in the game camera (V)")
		input.scroll_x, input.scroll_y, input.turn_steps, input.pick = 0, 0, 0, false
		if input.cycle || input.switch_camera {
			if input.cycle do mode = Draw_Mode((int(mode) + 1) % len(Draw_Mode))
			if input.switch_camera do camera = .Game if camera == .Orbit else .Orbit
			input.cycle, input.switch_camera = false, false
			// a mode that skipped the sort, or the other camera, left no order to keep
			sorted_view = {}
			// the readout's half-second window would mix two modes
			cpu.rolling_clear(&recent)
			for &r in timer.recent do cpu.rolling_clear(&r)
		}
		if input.reset {
			input.reset = false
			cam = cpu.orbit_frame(center, extent)
			game = game_start(center, extent, opts.view)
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
			cam_part := "orbit"
			if camera == .Game do cam_part = fmt.tprintf("game az %.0f h %.3g, %dx%d px", game.azimuth, game.view_height, i32(art_px.x), i32(art_px.y))
			title := fmt.ctprintf(
				"splatview  %.0f fps  %.2f ms  p95 %.2f  |  %s  %v%s  |  gpu ms: %s  |  %.1f M pairs  |  %.2f of %.2f M %s  |  %dx%d %v  %v  |  %d errors",
				s.mean_fps, s.mean_ms, s.p95_ms, cam_part, mode, " crisp" if input.crisp && mode == .Gaussians else "", strings.join(gpu_parts[:], "  ", context.temp_allocator),
				f64(timer.pairs) / 1e6, f64(timer.visible) / 1e6, f64(splats.count) / 1e6, "sorted" if camera == .Game else "visible",
				g.config.width, g.config.height, g.config.presentMode, g.backend, gpu_errors,
			)
			glfw.SetWindowTitle(window, title)
		}

		// ---- frame --------------------------------------------------------
		w, h := f32(g.config.width), f32(g.config.height)
		pcam: cpu.Project_Camera
		resort := true // game camera: project and sort; otherwise reproject what was sorted
		switch camera {
		case .Orbit:
			near, far := cpu.clip_planes(extent, false, 0)
			pcam = {
				view   = cpu.orbit_view(cam),
				proj   = cpu.perspective(cam.fovy_deg, w / h, near, far),
				screen = {w, h},
				near   = near,
				far    = far,
			}
			depth_ensure(&g, &depth, g.config.width, g.config.height)
		case .Game:
			pcam = cpu.game_camera(game, art_px, {w, h}, extent)
			half := cpu.game_half_size(game, art_px, {w, h})
			resort = cpu.game_needs_sort(sorted_view, game, half)
			if resort do sorted_view = cpu.game_sorted_now(game, half)
			art_ensure(&g, &art, u32(art_px.x), u32(art_px.y))
		}
		timer.record = time.tick_diff(start, now) > WARM_UP
		if camera == .Game && timer.record {
			game_frames += 1
			if resort do game_resorts += 1
		}
		if project.pipeline != nil do project_set_camera(&g, &project, pcam, write_src = camera == .Game, reset = resort)
		if draw.soft != nil do draw_set_frame(&g, &draw, pcam.screen)
		if mode == .Tiles && sorter.scatter != nil {
			if !tiles_ensure(&g, &tiles, &project, sorter.out_vals, u32(pcam.screen.x), u32(pcam.screen.y), want_variants) do os.exit(1)
			if sweep_phase >= 0 {
				tiles_choose(&tiles, sweep_phases[sweep_phase].variant, sweep_phases[sweep_phase].bin)
			} else {
				tiles_choose(&tiles, opts.raster, opts.bin)
			}
		}
		timer.tag = sweep_phase if sweep_settled else -1
		// the tiles' image is copied into the art target like the hardware's
		// draws, so the art target is always what goes over the window
		if camera == .Game do upscale_set(&g, &upscale, art.color_view, art.w, art.h, {w, h})
		timer_begin_frame(&timer)
		wgpu.InstanceProcessEvents(g.instance) // fires the timing readbacks' callbacks
		frame := Frame{mode = mode, crisp = input.crisp, view_proj = pcam.proj * pcam.view, game = camera == .Game, resort = resort}
		switch render_frame(&g, &scene, &splats, &project, &sorter, &tiles, &draw, &depth, &art, &upscale, &timer, frame, window, opts.hidpi) {
		case .Presented:
			t := time.tick_now()
			if last_present != {} {
				dt_ms := time.duration_milliseconds(time.tick_diff(last_present, t))
				if time.tick_diff(start, t) > WARM_UP do append(&frames_ms, dt_ms)
				if sweep_phase >= 0 && sweep_settled do append(&sweep_frames[sweep_phase], dt_ms)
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
		variant_part := ""
		if mode == .Tiles do variant_part = fmt.tprintf(" (%s, %s binning)", RASTER_SHAPES[tiles.variant].name, "folded" if tiles.bin == .Folded else "count")
		fmt.printfln("gpu: %v%s%s at the end, %.2f M visible, %.2f M tile pairs", mode, " crisp" if input.crisp && mode == .Gaussians else "", variant_part, f64(timer.visible) / 1e6, f64(timer.pairs) / 1e6)
		for which in Timed {
			a := cpu.summarize(timer.all[which][:])
			if a.frames == 0 && timer.invalid[which] == 0 do continue
			fmt.printfln(
				"gpu %-10s %5d timed (%d invalid)  mean %6.2f ms  p50 %6.2f  p95 %6.2f  max %6.2f",
				TIMED_NAMES[which], a.frames, timer.invalid[which], a.mean_ms, a.p50_ms, a.p95_ms, a.max_ms,
			)
		}
	}
	if len(sweep_phases) > 0 {
		fmt.printfln(
			"sweep: %d phases of %.3g s, the first %.1f s of each left out  |  %v camera, %dx%d px",
			len(sweep_phases), opts.sweep, SWEEP_SETTLE, camera, u32(art_px.x) if camera == .Game else g.config.width, u32(art_px.y) if camera == .Game else g.config.height,
		)
		fmt.println("sweep raster    bin      wg mem   frames  frame ms   p95  raster ms  bin ms")
		for ph, k in sweep_phases {
			f := cpu.summarize(sweep_frames[k][:])
			sums: [Timed]f64
			counts: [Timed]int
			for tt in timer.tagged do if tt.tag == k {
				sums[tt.which] += tt.ms
				counts[tt.which] += 1
			}
			mean :: proc(sum: f64, n: int) -> f64 {return sum / f64(n) if n > 0 else 0}
			fmt.printfln(
				"sweep %-9s %-7s %5.1f kB  %6d  %8.2f  %5.1f  %9.2f  %6.2f",
				RASTER_SHAPES[ph.variant].name, "folded" if ph.bin == .Folded else "count", f64(raster_shared_bytes(ph.variant)) / 1024,
				f.frames, f.mean_ms, f.p95_ms, mean(sums[.Raster], counts[.Raster]), mean(sums[.Bin], counts[.Bin]),
			)
		}
	}
	if game_frames > 0 {
		_, scale := cpu.cover({f32(g.config.width), f32(g.config.height)}, art_px)
		fmt.printfln(
			"game: art %dx%d at ss %d (%dx%d px, x%.2f over the window)  |  %d re-sorts in %d frames (one every %.1f)  |  at the end: --view %.4g,%.4g,%.4g,%.4g,%.4g",
			opts.art.x, opts.art.y, opts.ss, i32(art_px.x), i32(art_px.y), scale, game_resorts, game_frames, f64(game_frames) / f64(max(game_resorts, 1)),
			game.target.x, game.target.y, game.target.z, game.azimuth, game.view_height,
		)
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

// What a frame draws and how.
Frame :: struct {
	mode:      Draw_Mode,
	crisp:     bool,
	view_proj: cpu.Mat4,
	game:      bool, // into the art target, then scaled up over the window
	resort:    bool, // game camera: project and sort; otherwise reproject the cached splats
}

render_frame :: proc(g: ^Gpu, scene: ^Grid, splats: ^Splats, project: ^Project, sorter: ^Sort, tiles: ^Tiles, draw: ^Draw, depth: ^Depth, art: ^Art_Target, upscale: ^Upscale, timer: ^Gpu_Timer, f: Frame, window: glfw.WindowHandle, hidpi: bool) -> Frame_Result {
	mode, crisp := f.mode, f.crisp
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

	vp := f.view_proj
	wgpu.QueueWriteBuffer(g.queue, scene.uniforms, 0, &vp, size_of(vp))

	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	defer wgpu.CommandEncoderRelease(enc)

	project_all := !f.game || f.resort
	if project.pipeline != nil {
		if project_all do project_encode(project, enc, timer)
		else do reproject_encode(project, enc, timer)
	}
	// back to front for the blend; points draw every splat and need no order
	if project_all && sorter.scatter != nil && (mode == .Gaussians || mode == .Tiles) do sort_encode(sorter, enc, timer)
	if mode == .Tiles && tiles.raster != nil do tiles_encode(tiles, enc, timer)

	// the orbit camera draws on the surface; the game camera into the art
	// target, which a second pass lays over the window
	color_view, depth_view := target, depth.view
	if f.game do color_view, depth_view = art.color_view, art.depth.view
	bg := BACKGROUND
	pass := wgpu.CommandEncoderBeginRenderPass(enc, &{
		timestampWrites = timer_writes(timer, .Draw),
		depthStencilAttachment = &wgpu.RenderPassDepthStencilAttachment{
			view = depth_view,
			depthLoadOp = .Clear,
			depthStoreOp = .Discard,
			depthClearValue = 1,
		},
		colorAttachmentCount = 1,
		colorAttachments = &wgpu.RenderPassColorAttachment{
			view       = color_view,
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
	if f.game {
		up := wgpu.CommandEncoderBeginRenderPass(enc, &{
			colorAttachmentCount = 1,
			colorAttachments = &wgpu.RenderPassColorAttachment{
				view       = target,
				loadOp     = .Clear,
				storeOp    = .Store,
				depthSlice = wgpu.DEPTH_SLICE_UNDEFINED,
				clearValue = {f64(bg.r) / 255, f64(bg.g) / 255, f64(bg.b) / 255, 1},
			},
		})
		upscale_draw(upscale, up)
		wgpu.RenderPassEncoderEnd(up)
		wgpu.RenderPassEncoderRelease(up)
	}
	timer_encode(timer, enc, project.args, tiles.pair_args if mode == .Tiles else nil)

	cmd := wgpu.CommandEncoderFinish(enc, nil)
	defer wgpu.CommandBufferRelease(cmd)
	wgpu.QueueSubmit(g.queue, {cmd})
	timer_after_submit(timer)
	wgpu.SurfacePresent(g.surface)
	return .Presented
}
