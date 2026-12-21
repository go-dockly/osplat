package main

// The viewer's loop: input, the title's readout, a frame, until the window
// closes or --seconds is up; then the run's summary.

import "core:fmt"
import "core:os"
import "core:strings"
import "core:time"

import "vendor:glfw"
import "vendor:wgpu"

import "cpu"
import "gpu"
import "render"

// How long each sweep phase settles (pipeline switch, readbacks of the
// phase before) before it is recorded.
SWEEP_SETTLE :: 0.5

Sweep_Phase :: struct {
	variant: render.Raster_Variant,
	bin:     render.Bin_Variant,
}

run_viewer :: proc(g: ^gpu.Device, vw: ^Viewer, window: glfw.WindowHandle, src: Source, opts: Options) {
	mode := opts.draw
	art_px := viewer_art_px(opts)

	// Frame the cloud as sandtable's frame_camera does; with no cloud, a
	// 10 m scene around the origin.
	center, extent := cpu.Vec3{}, f32(10)
	if vw.splats.count > 0 do center, extent = src.info.center, src.info.extent
	cam := cpu.orbit_frame(center, extent)
	// The game camera's start: framed as sandtable's iso_frame, or a level's view.
	game_start :: proc(center: cpu.Vec3, extent: f32, view: Maybe(render.Stored_View)) -> cpu.Game {
		c := cpu.game_frame(center, extent)
		if v, ok := view.?; ok do c = cpu.game_with_view(c, v.target, v.azimuth, v.view_height)
		return c
	}
	game := game_start(center, extent, opts.view)
	camera := opts.camera
	sorted_view: cpu.Game_Sorted // the view the cached splats were sorted for
	game_frames, game_resorts := 0, 0 // after the warm-up
	// The cut (cpu/cut.odin): `sel` is being drawn (B), `applied` is dropped
	// live by the project pass (Enter). A --cut was applied at load and is
	// shown as an outline.
	selecting := false
	sel := opts.cut
	shape := cpu.Cut_Kind.Rect if opts.cut.kind != .Ellipse else .Ellipse
	applied: cpu.Cut
	// the bottom and top a new cut gets: the last ones set
	heights := src.default_heights
	if opts.cut.heights do heights = {opts.cut.bottom, opts.cut.top}
	drag: cpu.Cut_Drag
	dragging, was_left := false, false
	// --sweep: every raster variant with the binning asked for, then the
	// variant asked for with the other binning
	sweep_phases := make([dynamic]Sweep_Phase)
	defer delete(sweep_phases)
	if opts.sweep > 0 {
		for v in render.Raster_Variant do append(&sweep_phases, Sweep_Phase{v, opts.bin})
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
			gpu.resize(g, surface_size(window, opts.hidpi))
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
			win_w, win_h := glfw.GetWindowSize(window)
			win_pts := [2]f32{f32(win_w), f32(win_h)}
			ground :: proc(game: cpu.Game, cursor, win, art_px: [2]f32, ground_y: f32) -> [2]f32 {
				p := cpu.game_ground_at(game, cursor, win, art_px, ground_y)
				return {p.x, p.z}
			}
			cursor := [2]f32{f32(cx), f32(cy)}
			if pan {
				cpu.game_pan(&game, dx, dy, f32(win_h))
			} else if selecting && left {
				// B: a press starts drawing, moving or resizing the cut (6
				// points from the outline count as on it), a drag carries it.
				// All on the bottom's plane, where its outline is drawn.
				plane := heights.x
				if sel.kind != .None do plane = render.cut_plane(sel, src.ground_y)
				p := ground(game, cursor, win_pts, art_px, plane)
				if !was_left {
					tol := 6 * game.view_height / f32(win_h)
					drag = cpu.cut_drag_begin(&sel, p, tol, shape, game.azimuth)
					if drag.edit == .New {
						// a new cut is a box between the heights set last;
						// begin again on its own plane
						sel.heights, sel.bottom, sel.top = true, heights.x, heights.y
						if plane != heights.x {
							sel = {}
							drag = cpu.cut_drag_begin(&sel, ground(game, cursor, win_pts, art_px, heights.x), tol, shape, game.azimuth)
							sel.heights, sel.bottom, sel.top = true, heights.x, heights.y
						}
						drag.before = sel
					}
					dragging = true
				} else if dragging {
					cpu.cut_drag_update(&sel, drag, p)
				}
			} else if left {
				cpu.game_drag_turn(&game, dx)
			}
			if !left do dragging = false
			cpu.game_wheel(&game, input.scroll_x, input.scroll_y)
			if input.turn_steps != 0 do cpu.game_turn(&game, 90 * f32(input.turn_steps))
			if input.select {
				selecting = !selecting
				fmt.println("select: on. Left drag draws a cut on the ground (along the view), inside moves it, its outline resizes it; Up/Down its top, Shift+Up/Down its bottom; I whole splats only; O rectangle/ellipse, Enter applies, X exports the applied cut, Backspace clears, B leaves" if selecting else "select: off")
			}
			if input.shape {
				shape = .Ellipse if shape == .Rect else .Rect
				if sel.kind != .None do sel.kind = shape
			}
			if input.clear do sel = {}
			if input.contain && sel.kind != .None {
				sel.contain = !sel.contain
				fmt.printfln("cut: %s (Enter applies)", "whole splats only: a splat's visible extent must fit inside" if sel.contain else "by the splat's centre")
			}
			if input.export {
				// X: what is on screen: the cut applied live, and --cut,
				// --crop and --keep if the file was pruned at load
				if applied.kind == .None && opts.cut.kind == .None && opts.crop == nil && opts.keep >= 1 {
					fmt.println("export: nothing cut or pruned (B, draw, Enter; or --cut, --crop, --keep)")
				} else {
					// <source>_cut.ply and .spz from a .ply, _cut.spz from a .spz
					base := cpu.export_path(opts.path)
					spz_out := fmt.tprintf("%s.spz", strings.trim_suffix(base, ".ply"))
					if !src.is_ply {
						trimmed := strings.trim_suffix(strings.trim_suffix(opts.path, ".spz"), ".SPZ")
						spz_out = fmt.tprintf("%s_cut.spz", trimmed)
					}
					export_cut(opts.path, spz_out, {cut = opts.cut, crop = opts.crop, keep = opts.keep, live = applied})
				}
			}
			if selecting && sel.kind != .None && (input.top_steps != 0 || input.bottom_steps != 0) {
				if !sel.heights do sel.heights, sel.bottom, sel.top = true, heights.x, heights.y
				cpu.cut_move_height(&sel, true, 0.25 * f32(input.top_steps))
				cpu.cut_move_height(&sel, false, 0.25 * f32(input.bottom_steps))
				heights = {sel.bottom, sel.top}
			}
			if input.apply {
				// Enter: apply the cut drawn, or, if it is the one applied, stop
				if sel.kind != .None && sel != applied {
					applied = sel
					fmt.printfln("cut: applied live (the project pass drops what is outside)  |  to load only this: --cut \"%s\"", cpu.format_cut(applied))
				} else if applied.kind != .None {
					applied = {}
					fmt.println("cut: off")
				}
				sorted_view = {} // the sorted splats were chosen with the other cut
			}
			if opts.turn != 0 do cpu.game_turn(&game, opts.turn * dt)
		}
		if (input.select || input.apply) && camera != .Game do fmt.println("cut: B and Enter work in the game camera (V)")
		was_left = left
		input.scroll_x, input.scroll_y, input.turn_steps = 0, 0, 0
		input.select, input.shape, input.apply, input.clear = false, false, false, false
		input.contain, input.export = false, false
		input.top_steps, input.bottom_steps = 0, 0
		if input.cycle || input.switch_camera {
			if input.cycle do mode = Draw_Mode((int(mode) + 1) % len(Draw_Mode))
			if input.switch_camera do camera = .Game if camera == .Orbit else .Orbit
			input.cycle, input.switch_camera = false, false
			// a mode that skipped the sort, or the other camera, left no order to keep
			sorted_view = {}
			// the readout's half-second window would mix two modes
			cpu.rolling_clear(&recent)
			for &r in vw.timer.recent do cpu.rolling_clear(&r)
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
			for which in render.Timed {
				r := cpu.rolling_summary(&vw.timer.recent[which])
				if r.frames > 0 do append(&gpu_parts, fmt.tprintf("%s %.2f", render.TIMED_NAMES[which], r.mean_ms))
				cpu.rolling_clear(&vw.timer.recent[which])
			}
			cam_part := "orbit"
			if camera == .Game do cam_part = fmt.tprintf("game az %.0f h %.3g, %dx%d px", game.azimuth, game.view_height, i32(art_px.x), i32(art_px.y))
			if camera == .Game && selecting {
				if sel.kind == .None {
					cam_part = fmt.tprintf("%s  |  SELECT %v: drag on the ground", cam_part, shape)
				} else {
					cam_part = fmt.tprintf(
						"%s  |  SELECT %v %.1f x %.1f m, y %.2f to %.2f%s: Up/Down top, Shift bottom, I whole splats, Enter applies, X exports, B done",
						cam_part, sel.kind, 2 * sel.half.x, 2 * sel.half.y, sel.bottom, sel.top, ", whole splats" if sel.contain else "",
					)
				}
			}
			if camera == .Game && applied.kind != .None do cam_part = fmt.tprintf("%s  |  CUT", cam_part)
			title := fmt.ctprintf(
				"osplat  %.0f fps  %.2f ms  p95 %.2f  |  %s  %v%s  |  gpu ms: %s  |  %.1f M pairs  |  %.2f of %.2f M %s  |  %dx%d %v  %v  |  %d errors",
				s.mean_fps, s.mean_ms, s.p95_ms, cam_part, mode, " crisp" if input.crisp && mode == .Gaussians else "", strings.join(gpu_parts[:], "  ", context.temp_allocator),
				f64(vw.timer.pairs) / 1e6, f64(vw.timer.visible) / 1e6, f64(vw.splats.count) / 1e6, "sorted" if camera == .Game else "visible",
				g.config.width, g.config.height, g.config.presentMode, g.backend, gpu.errors,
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
			render.depth_ensure(g, &vw.depth, g.config.width, g.config.height)
		case .Game:
			pcam = cpu.game_camera(game, art_px, {w, h}, extent)
			pcam.cut = applied
			half := cpu.game_half_size(game, art_px, {w, h})
			resort = cpu.game_needs_sort(sorted_view, game, half)
			if resort do sorted_view = cpu.game_sorted_now(game, half)
			render.art_ensure(g, &vw.art, u32(art_px.x), u32(art_px.y))
		}
		vw.timer.record = time.tick_diff(start, now) > WARM_UP
		if camera == .Game && vw.timer.record {
			game_frames += 1
			if resort do game_resorts += 1
		}
		if vw.project.pipeline != nil do render.project_set_camera(g, &vw.project, pcam, write_src = camera == .Game, reset = resort)
		if vw.draw.soft != nil do render.draw_set_frame(g, &vw.draw, pcam.screen)
		if mode == .Tiles && vw.sorter.scatter != nil {
			if !render.tiles_ensure(g, &vw.tiles, &vw.project, vw.sorter.out_vals, u32(pcam.screen.x), u32(pcam.screen.y), vw.want_variants, vw.want_stats) do os.exit(1)
			if sweep_phase >= 0 {
				render.tiles_choose(&vw.tiles, sweep_phases[sweep_phase].variant, sweep_phases[sweep_phase].bin)
			} else {
				render.tiles_choose(&vw.tiles, opts.raster, opts.bin)
			}
		}
		vw.timer.tag = sweep_phase if sweep_settled else -1
		// the tiles' image is copied into the art target like the hardware's
		// draws, so the art target is always what goes over the window
		if camera == .Game {
			// the cut over the picture: filled while drawing, else its outline
			shown, look := sel, u32(0)
			if selecting {
				look = 2
			} else if applied.kind != .None {
				shown, look = applied, 1
			} else if opts.cut.kind != .None {
				shown, look = opts.cut, 1
			}
			overlay := render.cut_overlay(shown, look, game, {w, h}, art_px, src.ground_y)
			render.upscale_set(g, &vw.upscale, vw.art.color_view, vw.art.w, vw.art.h, {w, h}, overlay)
		}
		render.timer_begin_frame(&vw.timer)
		wgpu.InstanceProcessEvents(g.instance) // fires the timing readbacks' callbacks
		frame := Frame{mode = mode, crisp = input.crisp, view_proj = pcam.proj * pcam.view, game = camera == .Game, resort = resort}
		switch render_frame(g, vw, frame, window, opts.hidpi) {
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
		g.config.width, g.config.height, g.config.presentMode, g.backend, gpu.errors,
		skipped.occluded, skipped.reconfigured,
	)
	if vw.timer.queries != nil {
		variant_part := ""
		if mode == .Tiles do variant_part = fmt.tprintf(" (%s, %s binning)", render.RASTER_SHAPES[vw.tiles.variant].name, "folded" if vw.tiles.bin == .Folded else "count")
		fmt.printfln("gpu: %v%s%s at the end, %.2f M visible, %.2f M tile pairs", mode, " crisp" if input.crisp && mode == .Gaussians else "", variant_part, f64(vw.timer.visible) / 1e6, f64(vw.timer.pairs) / 1e6)
		for which in render.Timed {
			a := cpu.summarize(vw.timer.all[which][:])
			if a.frames == 0 && vw.timer.invalid[which] == 0 do continue
			fmt.printfln(
				"gpu %-10s %5d timed (%d invalid)  mean %6.2f ms  p50 %6.2f  p95 %6.2f  max %6.2f",
				render.TIMED_NAMES[which], a.frames, vw.timer.invalid[which], a.mean_ms, a.p50_ms, a.p95_ms, a.max_ms,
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
			sums: [render.Timed]f64
			counts: [render.Timed]int
			for tt in vw.timer.tagged do if tt.tag == k {
				sums[tt.which] += tt.ms
				counts[tt.which] += 1
			}
			mean :: proc(sum: f64, n: int) -> f64 {return sum / f64(n) if n > 0 else 0}
			fmt.printfln(
				"sweep %-9s %-7s %5.1f kB  %6d  %8.2f  %5.1f  %9.2f  %6.2f",
				render.RASTER_SHAPES[ph.variant].name, "folded" if ph.bin == .Folded else "count", f64(render.raster_shared_bytes(ph.variant)) / 1024,
				f.frames, f.mean_ms, f.p95_ms, mean(sums[.Raster], counts[.Raster]), mean(sums[.Bin], counts[.Bin]),
			)
		}
	}
	if opts.stats do print_stats(g, &vw.tiles, mode, sweep_phases[:], &vw.timer)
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

// --stats: what the raster did in the last frame (tiles_count), and the
// run's mean raster time divided by it. The counts are of one frame, the
// time is the mean of every frame timed: the same thing for a still camera,
// an approximation with --turn. The raster time includes find_ranges, a
// small share. With --sweep, one row per phase, each with its own variant's
// counts and that phase's raster time.
print_stats :: proc(g: ^gpu.Device, tl: ^render.Tiles, mode: Draw_Mode, phases: []Sweep_Phase, timer: ^render.Gpu_Timer) {
	if mode != .Tiles || tl.raster == nil || !tl.stats {
		fmt.println("stats: only the tiles mode is counted, and the run ended in another (P)")
		return
	}
	// how the pairs spread over the tiles: a long list runs its batches one
	// after another in one workgroup, perhaps while the rest of the GPU idles
	if lengths, ok := render.tiles_lengths(g, tl, context.temp_allocator); ok {
		d := cpu.tile_spread(lengths)
		fmt.printfln(
			"stats tiles: %d tiles, %d with pairs  |  pairs a tile: mean %.0f, p50 %d, p90 %d, p99 %d, max %d (%.1f x the mean, %d batches of 256)  |  the heaviest 1%% (%d tiles) hold %.1f%% of the pairs",
			d.tiles, d.used, d.mean, d.p50, d.p90, d.p99, d.max, f64(d.max) / max(d.mean, 1), (d.max + 255) / 256, d.top_n, 100 * d.top_share,
		)
	}
	px := f64(tl.w * tl.h)
	ns :: proc(ms: f64, n: u64) -> f64 {return ms * 1e6 / f64(n) if n > 0 && ms > 0 else 0}
	if len(phases) == 0 {
		n, pairs, ok := render.tiles_count(g, tl, tl.variant)
		if !ok do return
		fmt.printfln(
			"stats: %s (%s binning), %dx%d px, the last frame: %.2f M pairs  |  loaded %.2f M (%.2f a pair)  |  walked %.2f M (%.1f a px, %.1f a loaded)  |  blended %.2f M (%.1f a px, %.0f%% of walked)  |  opaque %.1f%% of px",
			render.RASTER_SHAPES[tl.variant].name, "folded" if tl.bin == .Folded else "count", tl.w, tl.h, f64(pairs) / 1e6,
			f64(n.loaded) / 1e6, f64(n.loaded) / max(f64(pairs), 1),
			f64(n.walked) / 1e6, f64(n.walked) / px, f64(n.walked) / max(f64(n.loaded), 1),
			f64(n.blended) / 1e6, f64(n.blended) / px, 100 * f64(n.blended) / max(f64(n.walked), 1),
			100 * f64(n.opaque) / px,
		)
		if timer.queries == nil {
			fmt.println("stats: no timestamp queries, so no time per entry")
			return
		}
		r := cpu.summarize(timer.all[.Raster][:])
		fmt.printfln(
			"stats: raster %.2f ms (mean of %d frames): %.2f ns a loaded entry, %.3f ns a walked, %.3f ns a blended",
			r.mean_ms, r.frames, ns(r.mean_ms, n.loaded), ns(r.mean_ms, n.walked), ns(r.mean_ms, n.blended),
		)
		return
	}
	// --sweep: counts per variant (binning does not change them), times per phase
	counted: [render.Raster_Variant]Maybe(cpu.Raster_Counts)
	pairs: u32
	fmt.printfln("stats: %dx%d px, the last frame's pairs; counts per variant, the raster time of each sweep phase", tl.w, tl.h)
	fmt.println("stats raster    bin      loaded M  walked/px  blended/px  raster ms  ns/loaded  ns/walked  ns/blended")
	for ph, k in phases {
		if counted[ph.variant] == nil {
			n, p, ok := render.tiles_count(g, tl, ph.variant)
			if !ok do return
			counted[ph.variant], pairs = n, p
		}
		n := counted[ph.variant].?
		sum, cnt := 0.0, 0
		for tt in timer.tagged do if tt.tag == k && tt.which == .Raster {
			sum += tt.ms
			cnt += 1
		}
		ms := sum / f64(cnt) if cnt > 0 else 0
		fmt.printfln(
			"stats %-9s %-7s %9.2f  %9.1f  %10.1f  %9.2f  %9.2f  %9.3f  %10.3f",
			render.RASTER_SHAPES[ph.variant].name, "folded" if ph.bin == .Folded else "count",
			f64(n.loaded) / 1e6, f64(n.walked) / px, f64(n.blended) / px, ms, ns(ms, n.loaded), ns(ms, n.walked), ns(ms, n.blended),
		)
	}
	fmt.printfln("stats: %.2f M pairs in the last frame", f64(pairs) / 1e6)
}
