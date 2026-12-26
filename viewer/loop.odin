package viewer

// The viewer's loop, until the window closes or --seconds is up: input
// moves the camera and the cut (cut_editor.odin), the title's readout
// refreshes, a frame is drawn; then the run's summary (report.odin).

import "core:fmt"
import "core:math"
import "core:os"
import "core:strings"
import "core:time"

import "vendor:glfw"
import "vendor:wgpu"

import "../cpu"
import "../../owgpu/gpu"
import "../progress"
import "../render"

// cloud: the splats shown, for click to remove; nil if they are not opts.path's.
// false: a film that was asked for (--film, --video) could not be had.
run :: proc(g: ^gpu.Device, vw: ^Viewer, window: glfw.WindowHandle, cloud: []cpu.Packed_Splat, scene: Scene, opts: Options) -> bool {
	mode := opts.draw
	before := Draw_Mode.Tiles // what M goes back to
	art_px := art_px_of(opts)

	// Frame the cloud as sandtable's frame_camera does; with no cloud, a
	// 10 m scene around the origin.
	center, extent := cpu.Vec3{}, f32(10)
	if vw.splats.count > 0 || vw.mesh.tris > 0 do center, extent = scene.info.center, scene.info.extent
	cam := cpu.orbit_frame(center, extent)
	// --tour, T: round the cut (or the bounds), from where the camera is
	tour := cpu.Tour_State{tour = cpu.tour_init(opts.cut, center, extent, scene.ground_y, scene.default_heights[1] - 1, opts.tour_lap, opts.tour_radius)}
	if opts.tour {
		cpu.tour_start(&tour, cam)
		tour_line(tour.tour, opts.cut.kind != .None)
	}
	// The game camera's start: framed as sandtable's iso_frame, or a level's view.
	game_start :: proc(center: cpu.Vec3, extent: f32, view: Maybe(render.Stored_View)) -> cpu.Game {
		c := cpu.game_frame(center, extent)
		if v, ok := view.?; ok do c = cpu.game_with_view(c, v.target, v.azimuth, v.view_height)
		return c
	}
	game := game_start(center, extent, opts.view)
	camera := opts.camera
	sorted_view: cpu.Game_Sorted // the view the cached splats were sorted for
	ed := cut_editor_init(opts, scene)
	er := eraser_init(cloud, extent, opts.floating)
	if len(opts.floating) > 0 do input.sky = true
	if opts.gui && opts.cut.kind == .None do ed.shape = .Ellipse // what a flight circles
	defer eraser_destroy(&er)
	spotter := Spotter{dir = opts.photos}
	defer spotter_destroy(&spotter)
	film, film_ok := film_init(opts, extent, tour.tour, cam)
	defer film_destroy(&film)
	if !film_ok do return false
	if opts.gui && opts.film != "" do app.tool = .Film
	sw := sweep_init(opts)
	defer sweep_destroy(&sw)
	fs := frame_stats_init()
	defer frame_stats_destroy(&fs)

	// the interface wants the surface sharp; the splats stay at the window's size
	sharp := opts.hidpi || opts.gui
	// & its picture is kept until something in it changes (Picture below)
	steady: cpu.Steady
	steady_fps := opts.steady_fps if opts.gui && opts.seconds == 0 && opts.sweep == 0 else 0
	had: Seen           // what the picture that is there shows
	had_level: cpu.Steady_Level
	drew := false       // the last frame drew the scene
	ghosting := false   // the sorted splats have those outside the cut with them
	shown := false

	was_left := false
	last_loop := time.tick_now()
	start := time.tick_now()
	last_readout := start
	last_cursor: [2]f64
	last_cursor.x, last_cursor.y = glfw.GetCursorPos(window)

	if film.quit do film_start(&film, opts.video)
	for !glfw.WindowShouldClose(window) {
		free_all(context.temp_allocator)
		if app_idle(vw) do glfw.WaitEventsTimeout(app_wait())
		else do glfw.PollEvents()
		app_update(window, camera, &cam, &ed, &er, &film, tour.tour)
		if er.unsaved && !er.warned && glfw.WindowShouldClose(window) {
			glfw.SetWindowShouldClose(window, false)
			er.warned = true
			LOSE :: "What you removed is not saved. Save it, or close again to lose it."
			if app.on {
				// where it is seen whatever tool is in hand
				delete(ed.said)
				ed.said = strings.clone(LOSE)
			} else {
				eraser_say(&er, LOSE)
			}
		}

		// ---- timing: wall clock between frame starts, as sandtable's bench ----
		now := time.tick_now()
		since := time.duration_seconds(time.tick_diff(start, now))
		if opts.seconds > 0 && since >= opts.seconds do glfw.SetWindowShouldClose(window, true)
		if sweep_update(&sw, since, mode, opts) do glfw.SetWindowShouldClose(window, true)

		// ---- input --------------------------------------------------------
		if input.resized {
			input.resized = false
			gpu.resize(g, surface_size(window, sharp))
		}
		dt := f32(time.duration_seconds(time.tick_diff(last_loop, now)))
		last_loop = now
		cx, cy := glfw.GetCursorPos(window)
		dx, dy := f32(cx - last_cursor.x), f32(cy - last_cursor.y)
		last_cursor = {cx, cy}
		if opts.gui && opts.art == cpu.DEFAULT_ART {
			// from above, too, as sharp as from the side: the small picture is
			// for measuring against sandtable
			pw, ph := glfw.GetWindowSize(window)
			if to := ([2]f32{f32(max(pw, 1)), f32(max(ph, 1))}); to != art_px do art_px, sorted_view = to, {}
		}
		// on a panel the mouse is the interface's
		scene_mouse := !app_has_mouse()
		left := scene_mouse && glfw.GetMouseButton(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
		input_moved({f32(cx), f32(cy)})
		if input.erase {
			input.erase = false
			if camera != .Orbit do input.switch_camera = true
			eraser_switch(&er, !er.on)
			tour.on &&= !er.on
			if er.on do spotter_switch(&spotter, false, true)
		}
		if input.spot {
			input.spot = false
			spotter_switch(&spotter, !spotter.on, len(cloud) > 0)
			if spotter.on {
				if camera != .Orbit do input.switch_camera = true
				eraser_switch(&er, false)
				tour.on = false
			}
		}
		if input.sky {
			input.sky = false
			if eraser_sky(&er, ed.applied, ed.clean) {
				if camera != .Orbit do input.switch_camera = true
				tour.on = false
				spotter_switch(&spotter, false, true)
			}
		}
		if film.on {
			// its camera is the orbit's, & it flies it
			if camera != .Orbit do input.switch_camera = true
			else do input.switch_camera = false
			input.tour, tour.on = false, false
		}
		if er.on && (input.tour || input.switch_camera && camera == .Orbit) do eraser_switch(&er, false)
		if spotter.on && (input.tour || input.switch_camera && camera == .Orbit) do spotter_switch(&spotter, false, true)
		if input.escape {
			input.escape = false
			if er.on && er.selected > 0 do eraser_clear(&er)
			else if er.on do eraser_switch(&er, false)
			else if spotter.on do spotter_switch(&spotter, false, true)
			else if !app.making.running do glfw.SetWindowShouldClose(window, true) // a slip of the finger does not stop hours of work: that has a button
		}
		if er.on && camera == .Orbit do eraser_keys(&er, ed.applied, ed.clean)
		input.undo = false
		switch camera {
		case .Orbit:
			// where a click means something, what may still be one does not turn the camera
			turning := left && (!er.on && !spotter.on || input.dragged)
			// the other buttons, or Shift, take the scene along
			shift := glfw.GetKey(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS || glfw.GetKey(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
			panning := shift && turning && !er.on || scene_mouse && (glfw.GetMouseButton(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS || glfw.GetMouseButton(window, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS)
			turning &&= !panning
			if film_busy(film) do turning, panning, input.scroll_y = false, false, 0
			if film.run.on {
				// it flies: the mouse only steers
				film_run_steer(&film, dx if left else 0, dy if left else 0, input.scroll_y)
				turning, panning, input.scroll_y = false, false, 0
			}
			user_moved := ((turning || panning) && (dx != 0 || dy != 0)) || input.scroll_y != 0
			if turning do cpu.orbit_drag(&cam, dx, dy)
			if panning {
				_, win_h := glfw.GetWindowSize(window)
				through := cam
				if film.on do through.fovy_deg = film_window_angle(film, {0, f32(win_h)}, film_frame(film, {f32(g.config.width), f32(win_h)}, app_panels()))
				cpu.orbit_pan(&through, dx, dy, f32(win_h))
				cam.target = through.target
			}
			if input.scroll_y != 0 do cpu.orbit_zoom(&cam, input.scroll_y)
			if input.tour {
				if tour.on {
					tour.on = false
					fmt.println("tour: stopped (T goes on)")
				} else {
					cpu.tour_start(&tour, cam)
					tour_line(tour.tour, opts.cut.kind != .None)
				}
			}
			cam = cpu.tour_update(&tour, cam, dt, user_moved)
			cam = film_drive(&film, cam, dt, user_moved)
			film.wide += ((1 if film_moving(film) || film.phase != .Editing else 0) - film.wide) * (1 - math.exp(-9 * min(dt, 0.1)))
		case .Game:
			// sandtable's iso_update: shift + left, right or middle drag pans,
			// left drag turns (or, selecting, draws the cut); cursor moves are
			// in window points, as is the height the pan scales by
			shift := glfw.GetKey(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS || glfw.GetKey(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
			pan := (shift && left) || scene_mouse && (glfw.GetMouseButton(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS || glfw.GetMouseButton(window, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS)
			win_w, win_h := glfw.GetWindowSize(window)
			if pan {
				cpu.game_pan(&game, dx, dy, f32(win_h))
			} else if left && opts.gui && (!ed.selecting || app_tilting(window)) {
				// a look from the side shows how high the cut is
				cpu.game_drag_turn(&game, dx)
				cpu.game_drag_tilt(&game, dy)
				ed.dragging = false
			} else if ed.selecting && left && (ed.dragging || !was_left) {
				cut_editor_drag(&ed, game, {f32(cx), f32(cy)}, {f32(win_w), f32(win_h)}, art_px, scene.ground_y, pressed = !was_left)
			} else if left {
				cpu.game_drag_turn(&game, dx)
			}
			if !left do ed.dragging = false
			cpu.game_wheel(&game, input.scroll_x, input.scroll_y)
			if input.turn_steps != 0 do cpu.game_turn(&game, 90 * f32(input.turn_steps))
			if cut_editor_keys(&ed, opts, scene) do sorted_view = {} // the sorted splats were chosen with the other cut
			if opts.turn != 0 do cpu.game_turn(&game, opts.turn * dt)
		}
		// while a cut is drawn, what it would take is shown faintly, not hidden
		ghost := opts.gui && ed.selecting && ed.sel.kind != .None
		if ghost != ghosting do ghosting, sorted_view = ghost, {}
		if ed.changed {
			ed.changed = false
			sorted_view = {}
		}
		if input.export {
			delete(ed.said)
			saved: bool
			ed.said, saved = cut_editor_export(ed, opts, scene, er, app.keep if app.on else 1)
			if saved {
				er.unsaved = false
				eraser_say(&er, "")
			}
		}
		if input.tour && camera != .Orbit do fmt.println("tour: T flies the orbit camera (V)")
		input.tour = false
		remode := false
		if input.sh {
			input.sh = false
			if vw.project.sh_degree == 0 {
				fmt.println("sh: this file has base colour only")
			} else {
				vw.project.sh_on = !vw.project.sh_on
				fmt.println("sh: on, the colour each angle sees" if vw.project.sh_on else "sh: off, the base colour (H puts it back)")
			}
		}
		if (input.select || input.apply) && camera != .Game do fmt.println("cut: B and Enter work in the game camera (V)")
		was_left = left
		input.scroll_x, input.scroll_y, input.turn_steps = 0, 0, 0
		input.select, input.shape, input.apply, input.clear = false, false, false, false
		input.contain, input.export = false, false
		input.top_steps, input.bottom_steps = 0, 0
		if input.mesh {
			input.mesh = false
			switch {
			case vw.mesh.tris == 0:   fmt.println("mesh: none loaded (--mesh OUT.glb)")
			case vw.splats.count == 0: fmt.println("mesh: no splats loaded to go back to")
			case:
				if mode == .Mesh do mode = before
				else do mode, before = .Mesh, mode
				remode = true
			}
		}
		if m, asked := input.show.?; asked {
			input.show = nil
			if m != mode && (vw.mesh.tris > 0 if m == .Mesh else vw.splats.count > 0) {
				if m == .Mesh do before = mode
				mode = m
				remode = true
			}
		}
		if input.cycle || input.switch_camera || remode {
			if input.cycle && vw.splats.count > 0 { // a mesh alone has one way to be drawn
				mode = Draw_Mode((int(mode) + 1) % len(Draw_Mode))
				if mode == .Mesh && vw.mesh.tris == 0 do mode = .Tiles
			}
			if input.switch_camera do camera = .Game if camera == .Orbit else .Orbit
			input.cycle, input.switch_camera, remode = false, false, false
			// a mode that skipped the sort, or the other camera, left no order to keep
			sorted_view = {}
			// the readout's half-second window would mix two modes
			cpu.rolling_clear(&fs.recent)
			for &r in vw.timer.recent do cpu.rolling_clear(&r)
		}
		if input.reset {
			input.reset = false
			cam = cpu.orbit_frame(center, extent)
			game = game_start(center, extent, opts.view)
			if tour.on do cpu.tour_start(&tour, cam) // glide from the framing onto the rail
		}

		// ---- readout ------------------------------------------------------
		if time.tick_diff(last_readout, now) >= READOUT_EVERY {
			last_readout = now
			if app.on do app.fps = int(cpu.rolling_summary(&fs.recent).mean_fps + 0.5) if fs.recent.n > 0 else 0
			else do glfw.SetWindowTitle(window, window_title(g, vw, &fs, mode, camera, game, art_px, ed, er, spotter))
		}

		// ---- a film being written ------------------------------------------
		look := Film_Look{mode, ed.applied, ed.clean, er.deleted, vw.project.sh_on}
		if film_busy(film) {
			if vw.project.pipeline != nil do eraser_sync(g, &vw.project, &er)
			film_shoot(g, vw, &film, look, opts, extent)
			wgpu.InstanceProcessEvents(g.instance)
		}
		if film.quit {
			if !film_busy(film) do break // over, or it could not be
			continue // no one looks
		}
		film_keep(&film)

		// ---- frame --------------------------------------------------------
		w, h := f32(g.config.width), f32(g.config.height)
		pcam: cpu.Project_Camera
		win_w, win_h := glfw.GetWindowSize(window)
		points := [2]f32{f32(max(win_w, 1)), f32(max(win_h, 1))}
		scaled := camera == .Orbit && opts.gui // the picture is kept, & text sharper than it
		resort := true // game camera: project and sort; otherwise reproject what was sorted
		switch camera {
		case .Orbit:
			if scaled && !opts.hidpi do w, h = points.x, points.y
			near, far := cpu.clip_planes(extent, false, 0)
			proj := cpu.perspective(cam.fovy_deg, w / h, near, far)
			if film.on {
				at := film_frame(film, points, app_panels())
				proj = cpu.perspective(film_window_angle(film, points, at), w / h, near, far)
				cpu.film_shift(&proj, points, at)
			}
			pcam = {
				view   = cpu.orbit_view(cam),
				proj   = proj,
				screen = {w, h},
				near   = near,
				far    = far,
			}
			if scaled {
				if vw.points.w != u32(w) || vw.points.h != u32(h) do vw.upscale.source = nil // a new texture may get the old one's address
				render.art_ensure(g, &vw.points, u32(w), u32(h))
			} else {
				render.depth_ensure(g, &vw.depth, g.config.width, g.config.height)
			}
		case .Game:
			pcam = cpu.game_camera(game, art_px, {w, h}, extent)
			half := cpu.game_half_size(game, art_px, {w, h})
			resort = cpu.game_needs_sort(sorted_view, game, half)
			if resort do sorted_view = cpu.game_sorted_now(game, half)
			if vw.art.w != u32(art_px.x) || vw.art.h != u32(art_px.y) do vw.upscale.source = nil
			render.art_ensure(g, &vw.art, u32(art_px.x), u32(art_px.y))
		}
		// what is hidden live is hidden from both cameras
		pcam.cut, pcam.clean = ed.applied, ed.clean
		if ghost do pcam.cut, pcam.ghost = ed.sel, true
		if click, clicked := input.click.?; clicked {
			input.click = nil
			if er.on && camera == .Orbit do eraser_click(&er, pcam, click.at * pcam.screen / points, click.shift, click.alt)
			if spotter.on && camera == .Orbit do spotter_click(&spotter, cloud, er.marks, pcam, click.at * pcam.screen / points)
		}
		if vw.project.pipeline != nil && eraser_sync(g, &vw.project, &er) {
			had = {}
			if camera == .Game do sorted_view, resort = {}, true // what is deleted leaves the sorted splats
		}
		// ---- how much of it there is time for ------------------------------
		// & whether anything is to be drawn at all: a picture that stands still
		// is kept, so the interface over it answers at once, however large the
		// scene
		seen := Seen{pcam, mode, input.crisp, input.grid, vw.project.sh_on, camera, {g.config.width, g.config.height}, true}
		level := cpu.STEADY[0]
		held := false
		if opts.gui {
			changed := seen != had
			level = cpu.steady_next(&steady, dt, drew, changed && had.valid, steady_fps)
			if mode != .Tiles do level.scale = 1 // the hardware's draws take a whole target
			if camera == .Game do level.lod = 0 // its sorted splats are kept for the next frames
			held = !changed && level == had_level && opts.seconds == 0 && opts.sweep == 0
		}
		whole := pcam.screen
		if level.scale < 1 do pcam.screen = {math.round(whole.x * level.scale), math.round(whole.y * level.scale)}
		pcam.lod = level.lod
		view := [2]u32{u32(pcam.screen.x), u32(pcam.screen.y)}
		apart := film_busy(film)
		if film.on && camera == .Orbit && !apart {
			film_trace(&film, pcam, points, cam, tour.tour)
			if app.on && !film_moving(film) && steady.still > 0 do film_pictures(g, vw, &film, look, opts, extent, {u32(w), u32(h)})
		}
		if apart {
			// the last frame of it, where the film's frame is
			at := film_frame(film, points, app_panels())
			k := f32(g.config.width) / points.x
			size := film_px(film)
			if film.target.color_view != nil && vw.upscale.source != film.target.color_view do vw.upscale.source = nil
			render.upscale_set(g, &vw.upscale, film.target.color_view, u32(size.x), u32(size.y), {f32(g.config.width), f32(g.config.height)}, smooth = true, place = [3]f32{at.x * k, at.y * k, at.z * k / f32(size.x)})
			sorted_view = {}
			had = {}
		} else if camera == .Orbit && scaled {
			render.upscale_set(g, &vw.upscale, vw.points.color_view, view.x, view.y, {f32(g.config.width), f32(g.config.height)}, smooth = true) // as macOS stretches it
		}
		vw.timer.record = time.tick_diff(start, now) > WARM_UP
		if camera == .Game && vw.timer.record {
			fs.game_frames += 1
			if resort do fs.game_resorts += 1
		}
		if !apart && !held {
			if !look_through(g, vw, pcam, mode, opts, write_src = camera == .Game, reset = resort, room = {u32(whole.x), u32(whole.y)}) do os.exit(1)
			had, had_level = seen, level
			if mode == .Tiles && vw.sorter.scatter != nil && sw.phase >= 0 do render.tiles_choose(&vw.tiles, sw.phases[sw.phase].variant, sw.phases[sw.phase].bin)
		}
		vw.timer.tag = sw.phase if sw.settled else -1
		// the tiles' image is copied into the art target like the hardware's
		// draws, so the art target is always what goes over the window
		if camera == .Game {
			shown, look := cut_editor_overlay(ed, opts)
			if ghost do look = 1 // what is pale says it
			overlay := render.cut_overlay(shown, look, game, {w, h}, art_px, scene.ground_y)
			render.upscale_set(g, &vw.upscale, vw.art.color_view, view.x, view.y, {w, h}, overlay, smooth = opts.gui && opts.art == cpu.DEFAULT_ART)
		}
		render.timer_begin_frame(&vw.timer)
		wgpu.InstanceProcessEvents(g.instance) // fires the timing readbacks' callbacks
		app_frame(g, vw, window, scene, opts, mode, camera, tour.on, ed, er, spotter, &film, cam, dt)
		frame := Frame{mode = mode, crisp = input.crisp, view_proj = pcam.proj * pcam.view, game = camera == .Game, scaled = scaled, points = points, resort = resort, apart = apart || held, view = view if level.scale < 1 else {}}
		result := render_frame(g, vw, frame, window, sharp)
		if result != .Presented do had = {}
		drew = !frame.apart
		frame_stats_record(&fs, result, start, &sw)
		if result == .Presented && !shown {
			shown = true
			progress.say({stage = "viewing"})
		}
	}

	if !film.quit do print_summary(g, vw, &fs, &sw, mode, camera, game, art_px, opts)
	wgpu.DevicePoll(g.device, true) // let in-flight work finish before releasing
	return !(film.quit && film.phase != .Done)
}

// Everything a picture of the scene depends on.
@(private = "file")
Seen :: struct {
	pcam:    cpu.Project_Camera,
	mode:    Draw_Mode,
	crisp, grid, sh: bool,
	camera:  Camera_Kind,
	surface: [2]u32,
	valid:   bool,
}

// What the tour flies round, said once when it starts.
tour_line :: proc(t: cpu.Tour, round_cut: bool) {
	fmt.printfln(
		"tour: round the %s on an oval of %.1f x %.1f m, a lap every %.0f s; a drag or the wheel takes over, it goes on after %.0f s untouched; T stops it",
		"cut" if round_cut else "scene", 2 * t.rail.x, 2 * t.rail.y, t.lap, cpu.TOUR_IDLE,
	)
}
