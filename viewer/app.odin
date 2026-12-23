package viewer

// The window as an application, for people who would rather not type: a
// ui.View filled from what the viewer and a running `osplat make` are doing,
// and the ui.Actions that come back carried out. It does nothing a command
// cannot: buttons press the same inputs as the keys, making is `osplat make`
// as a process of its own, and another file is another osplat, whose window
// takes this one's place once it shows something.
//
// It knows no toolkit: the calls into it are in toolkit.odin.

import "base:runtime"
import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:strings"
import "core:time"

import "vendor:glfw"

import "../../owgpu/draw"
import "../../owgpu/gpu"
import "../ui"
import "../workflow"

QUICK_STEPS :: 7000

@(private = "file")
Opening :: struct {
	job:   workflow.Job,
	name:  string,
	leave: bool, // this window closes when the other shows
}

App :: struct {
	on:      bool, // there is an interface (--no-gui, checks and timed runs have none)
	hidden:  bool, // F1
	mesh:    draw.Mesh,
	actions: [dynamic]ui.Action,
	later:   [dynamic]ui.Command, // for the next frame: they need the other camera first, or a word said before
	haze:    ui.Haze,
	ground:  f32, // y; ui.Haze's heights are over it

	screen:  ui.Screen,
	notice:  string,
	start:   ui.Start,
	work:    ui.Work,
	making:  workflow.Job,
	began:   time.Tick,
	stage:   string,    // the progress events' last, and since when and which count
	stage_began: time.Tick,
	stage_first: int,
	out:     string,    // where the result goes
	view:    []string,  // the flags that show it
	preview: string,    // the last checkpoint
	opening: Opening,
	dialog:  workflow.Job,
}
app: App

app_init :: proc(g: ^gpu.Device, window: glfw.WindowHandle, scene: Scene, opts: Options) -> bool {
	if !opts.gui do return true
	mesh_ok: bool
	app.mesh, mesh_ok = draw.mesh_init(g)
	if !mesh_ok || !toolkit_init() do return false
	app.on = true
	app.screen = .Start if opts.path == "" else .Scene
	app.start.quality = .Full
	// make's limits (workflow); 2 m only fits a scene in metres that is not
	// a room, so never more than a twentieth of what there is
	app.haze = {faintest = workflow.MIN_OPACITY, largest = min(workflow.MAX_SIZE, 0.05 * scene.info.extent)}
	app.haze.largest_max = 4 * app.haze.largest
	// heights from the ground to over all but the highest twentieth: past
	// the end of the slider there is no limit, and that is where it starts
	app.ground = scene.ground_y
	app.haze.highest_max = 1.25 * max(scene.default_heights[1] - scene.ground_y, 0.1)
	app.haze.highest = app.haze.highest_max
	if opts.path != "" do glfw.SetWindowTitle(window, fmt.ctprintf("%s - osplat", filepath.base(opts.path)))
	if app.screen == .Start do input.grid = false // nothing to measure yet
	glfw.SetDropCallback(window, proc "c" (w: glfw.WindowHandle, count: i32, paths: [^]cstring) {
		context = runtime.default_context()
		if count > 0 do app_chosen(string(paths[0]))
	})
	return true
}

app_destroy :: proc() {
	if !app.on do return
	if app.making.running {
		fmt.println("gui: stopping the making; the same folder goes on from its last save")
		workflow.job_stop_wait(&app.making)
	}
	workflow.job_destroy(&app.making)
	workflow.job_destroy(&app.opening.job)
	workflow.job_destroy(&app.dialog)
	toolkit_destroy(&app.mesh)
	draw.mesh_destroy(&app.mesh)
}

// Nothing moves on screen but the interface: wait for events, and leave the
// GPU to the training.
app_idle :: proc(vw: ^Viewer) -> bool {
	return app.on && vw.splats.count == 0 && vw.mesh.tris == 0
}

app_has_mouse :: proc() -> bool {
	return app.on && !app.hidden && toolkit_wants_mouse()
}

app_has_keyboard :: proc() -> bool {
	return app.on && !app.hidden && toolkit_wants_keyboard()
}

// Before the frame's input is used: what was asked for last frame, and what
// the processes said since.
app_update :: proc(window: glfw.WindowHandle, camera: Camera_Kind, ed: ^Cut_Editor, er: ^Eraser) {
	if !app.on do return
	later := len(app.later) // app_do may add to it
	for i in 0 ..< later do app_do(app.later[i], window, camera, ed, er, again = true)
	remove_range(&app.later, 0, later)
	for a in app.actions do app_do(a, window, camera, ed, er)
	clear(&app.actions)
	if ed.said != "" {
		app_say(ed.said)
		delete(ed.said)
		ed.said = ""
	}
	app_making()
	app_opening(window)
	app_dialog()
}

@(private = "file")
app_say :: proc(s: string) {
	delete(app.notice)
	app.notice = strings.clone(s)
}

@(private = "file")
app_do :: proc(a: ui.Action, window: glfw.WindowHandle, camera: Camera_Kind, ed: ^Cut_Editor, er: ^Eraser, again := false) {
	switch v in a {
	case ui.Set_Quality:
		app.start.quality = ui.Quality(v)
	case ui.Set_Clips:
		app.start.clips = bool(v)
	case ui.Set_Cut_Heights:
		if ed.sel.kind == .None do return
		cut_editor_heights(ed, v.bottom, v.top)
	case ui.Set_Haze:
		h := &app.haze
		h.hidden, h.faintest, h.largest, h.highest = v.hidden, v.faintest, v.largest, v.highest
		ed.clean = {min_opacity = h.faintest, max_size = h.largest, below = app.ground + h.highest, capped = h.highest < h.highest_max} if h.hidden else {}
		ed.changed = true
	case ui.Set_Erase:
		eraser_set(er, v.alike, v.far, ed.applied, ed.clean)
	case ui.Command:
		// a cut is drawn from above, the tour flies the other camera: go
		// there first, and ask again next frame
		needs := camera
		#partial switch v {
		case .Cut_Draw, .Cut_Shape, .Cut_Whole, .Cut_Apply: needs = .Game
		case .Tour:                                         needs = .Orbit
		}
		if needs != camera {
			input.switch_camera = true
			append(&app.later, v)
			return
		}
		app_say("")
		switch v {
		case .Choose_Folder:  app_ask("folder")
		case .Choose_Video:   app_ask("video")
		case .Choose_Splat:   app_ask("splat")
		case .Make:           app_make()
		case .Stop:           workflow.job_stop(&app.making)
		case .Look_Meanwhile: app_open(app.preview, {"--tour"}, leave = false)
		case .Open_Result:    app_open(app.out, app.view, leave = true)
		case .Open_Report:    app_open_report()
		case .Start_Over:
			if app.screen == .Scene {
				app_open("", {}, leave = true)
			} else {
				app.screen = .Start
			}
		case .Tour:       input.tour = true
		case .Colour:     input.sh = true
		case .Camera:     input.switch_camera = true
		case .Grid:       input.grid = !input.grid
		case .Reset_View: input.reset = true
		case .Cut_Draw:   input.select = true
		case .Cut_Shape:  input.shape = true
		case .Cut_Whole:  input.contain = true
		case .Cut_Apply:
			input.apply = true
			if ed.selecting do input.select = true // drawn and hidden: done drawing
		case .Cut_Clear:  ed.sel, ed.applied, ed.selecting, ed.changed = {}, {}, false, true
		case .Erase:        input.erase = true
		case .Erase_Sky:    input.sky = true
		case .Spot:         input.spot = true
		case .Erase_Delete: eraser_delete(er, ed.applied, ed.clean)
		case .Erase_Undo:   eraser_undo(er)
		case .Erase_Clear:  eraser_clear(er)
		case .Save:
			// the window stands still while it writes, so say so a frame before
			if again {
				input.export = true
			} else {
				app_say("Saving, a moment...")
				append(&app.later, v)
			}
		}
	}
}

// ---- choosing

// The system's own file dialog, through what every Mac has, or zenity on
// Linux; dropping on the window always works.
@(private = "file")
app_ask :: proc(what: string) {
	if app.dialog.running do return
	cmd: []string
	when ODIN_OS == .Darwin {
		script: string
		switch what {
		case "folder": script = `POSIX path of (choose folder with prompt "The folder with the videos of one place")`
		case "video":  script = `POSIX path of (choose file with prompt "A drone video" of type {"public.movie"})`
		case:          script = `POSIX path of (choose file with prompt "A splat: .ply or .spz")`
		}
		cmd = {"/usr/bin/osascript", "-e", script}
	} else {
		switch what {
		case "folder": cmd = {"zenity", "--file-selection", "--directory", "--title=The folder with the videos of one place"}
		case "video":  cmd = {"zenity", "--file-selection", "--title=A drone video"}
		case:          cmd = {"zenity", "--file-selection", "--title=A splat", "--file-filter=Splats | *.ply *.spz"}
		}
	}
	workflow.job_destroy(&app.dialog)
	err: string
	app.dialog, err = workflow.job_start(cmd)
	if err != "" do app_say("No file dialog here: drop the file or folder on the window instead.")
}

@(private = "file")
app_dialog :: proc() {
	if !app.dialog.running do return
	workflow.job_poll(&app.dialog)
	if app.dialog.running || !app.dialog.ok || len(app.dialog.lines) == 0 do return // open, or cancelled
	app_chosen(app.dialog.lines[len(app.dialog.lines) - 1])
}

// A path from the dialog or dropped: a splat is opened, videos are what to
// make next.
@(private = "file")
app_chosen :: proc(path: string) {
	path := strings.trim_right(path, "/") if len(path) > 1 else path
	app_say("")
	switch strings.to_lower(filepath.ext(path), context.temp_allocator) {
	case ".ply", ".spz", ".glb":
		app_open(path, {}, leave = !app.making.running)
		return
	}
	switch app.screen {
	case .Scene:
		app_say("To make a splat of a video, go to the start screen first.")
		return
	case .Working:
		if app.making.running {
			app_say("One at a time: stop this one first.")
			return
		}
		app.screen = .Start
	case .Start:
	}
	n := workflow.count_videos(path)
	if n == 0 {
		app_say(fmt.tprintf("No videos in %s.", filepath.base(path)))
		return
	}
	delete(app.start.input)
	delete(app.start.name)
	app.start.input = strings.clone(path)
	app.start.name = strings.clone(filepath.base(path))
	app.start.videos = n
	app.start.clips = n > 1 // as the guide says: from the start
}

// ---- making

@(private = "file")
app_make :: proc() {
	if app.making.running || app.start.input == "" do return
	self, serr := os.get_executable_path(context.temp_allocator)
	if serr != nil {
		app_say(fmt.tprintf("Where is osplat? %v", serr))
		return
	}
	delete(app.out)
	app.out = workflow.result_path(app.start.input)
	cmd := make([dynamic]string, context.temp_allocator)
	append(&cmd, self, "make", app.start.input, "--out", app.out, "--no-view")
	if app.start.quality == .Quick do append(&cmd, "--steps", fmt.tprint(QUICK_STEPS))
	if app.start.clips do append(&cmd, "--matcher", "loops")
	workflow.job_destroy(&app.making)
	err: string
	app.making, err = workflow.job_start(cmd[:])
	if err != "" {
		app_say(err)
		return
	}
	delete(app.preview)
	app.preview = ""
	app.began = time.tick_now()
	app.stage = ""
	app.work = {name = app.start.name, state = .Running, share = -1, left = -1}
	app.screen = .Working
}

@(private = "file")
app_making :: proc() {
	if !app.making.started do return
	was := app.making.running
	for e in workflow.job_poll(&app.making) {
		switch e.stage {
		case "checkpoint":
			delete(app.preview)
			app.preview = strings.clone(e.path)
		case "done":
			for f in app.view do delete(f)
			delete(app.view)
			app.view = make([]string, len(e.view))
			for f, i in e.view do app.view[i] = strings.clone(f)
		}
		phase, ok := ui.phase_of(e.stage)
		if !ok do continue
		now := time.tick_now()
		if e.stage != app.stage {
			delete(app.stage)
			app.stage = strings.clone(e.stage)
			app.stage_began, app.stage_first = now, e.done
		}
		app.work.phase = phase
		app.work.share, app.work.left = -1, -1
		if e.total > 0 {
			app.work.share = f32(e.done) / f32(e.total)
			// a first guess after ten seconds; before, the start's own cost is most of it
			if t := time.duration_seconds(time.tick_diff(app.stage_began, now)); t > 10 && e.done > app.stage_first {
				app.work.left = t * f64(e.total - e.done) / f64(e.done - app.stage_first)
			}
		}
	}
	if was do app.work.elapsed = time.duration_seconds(time.tick_since(app.began))
	switch {
	case app.making.running: app.work.state = .Stopping if app.making.stopping else .Running
	case app.making.stopping: app.work.state = .Stopped
	case: app.work.state = .Done if app.making.ok else .Failed
	}
	app.work.preview = app.preview != ""
	app.work.report = app.work.state == .Done && os.exists(app_report())
	app.work.lines = app.making.lines[:]
}

@(private = "file")
app_report :: proc() -> string {
	context.allocator = context.temp_allocator
	return workflow.beside(app.out, "_report.md")
}

@(private = "file")
app_open_report :: proc() {
	opener := "/usr/bin/open" when ODIN_OS == .Darwin else "xdg-open"
	if _, err := os.process_start({command = {opener, app_report()}}); err != nil do app_say(fmt.tprintf("It is in %s.", app_report()))
}

// ---- opening

// Another osplat on path ("": its start screen). leave: this window closes
// once the other shows, so a file that does not open is said here.
@(private = "file")
app_open :: proc(path: string, flags: []string, leave: bool) {
	if app.opening.job.running do return
	self, serr := os.get_executable_path(context.temp_allocator)
	if serr != nil {
		app_say(fmt.tprintf("Where is osplat? %v", serr))
		return
	}
	cmd := make([dynamic]string, context.temp_allocator)
	append(&cmd, self)
	append(&cmd, ..flags)
	if path != "" do append(&cmd, path)
	workflow.job_destroy(&app.opening.job)
	delete(app.opening.name)
	app.opening.name = strings.clone(filepath.base(path) if path != "" else "the start screen")
	app.opening.leave = leave
	err: string
	app.opening.job, err = workflow.job_start(cmd[:])
	app_say(err if err != "" else fmt.tprintf("Opening %s...", app.opening.name))
}

@(private = "file")
app_opening :: proc(window: glfw.WindowHandle) {
	o := &app.opening
	if !o.job.running do return
	for e in workflow.job_poll(&o.job) do if e.stage == "viewing" {
		app_say("")
		if o.leave do glfw.SetWindowShouldClose(window, true)
		workflow.job_destroy(&o.job) // it goes on by itself
		return
	}
	if !o.job.running {
		why := o.job.lines[len(o.job.lines) - 1] if len(o.job.lines) > 0 else "it said nothing"
		app_say(fmt.tprintf("Could not open %s: %s", o.name, why))
	}
}

// ---- the frame

// The interface for this frame, into app.mesh.
app_frame :: proc(g: ^gpu.Device, vw: ^Viewer, window: glfw.WindowHandle, scene: Scene, opts: Options, camera: Camera_Kind, touring: bool, ed: Cut_Editor, er: Eraser, spotter: Spotter, dt: f32) {
	if !app.on do return
	draw.mesh_clear(&app.mesh)
	if app.hidden do return
	app.start.busy = app.dialog.running || app.opening.job.running
	v := ui.View{screen = app.screen, notice = app.notice, start = app.start, work = app.work}
	if app.screen == .Scene {
		v.scene = {
			name = filepath.base(opts.path), splats = int(vw.splats.count) - er.deleted, touring = touring,
			has_colour = vw.project.sh_degree > 0, colour = vw.project.sh_on, above = camera == .Game, grid = input.grid,
			haze = app.haze, savable = ed.applied.kind != .None || app.haze.hidden || er.deleted > 0,
			erase = {
				on = er.on, possible = er.cloud != nil, sky = len(er.floating) > 0, selected = er.selected, deleted = er.deleted, undo = len(er.undo) > 0,
				alike = eraser_alike(er), alike_min = 100 * (1 - ERASE_UNLIKE_MAX), far = er.far, far_max = er.far_max, note = er.note,
			},
			spot = {on = spotter.on, possible = er.cloud != nil && spotter.dir != "", note = spotter.note},
			cut = {
				drawing = ed.selecting, ellipse = ed.shape == .Ellipse, drawn = ed.sel.kind != .None && (ed.selecting || ed.sel != opts.cut), // a --cut is in the file shown already
				applied = ed.applied.kind != .None, current = ed.sel == ed.applied, whole = ed.sel.contain,
				size = 2 * ed.sel.half, bottom = ed.sel.bottom, top = ed.sel.top,
			},
		}
	}
	cx, cy := glfw.GetCursorPos(window)
	w, h := glfw.GetWindowSize(window)
	if w <= 0 || h <= 0 do return
	size := [2]f32{f32(w), f32(h)}
	toolkit_frame(g, &app.mesh, &v, &app.actions, {f32(cx), f32(cy)}, size, {f32(g.config.width), f32(g.config.height)} / size, dt)
}
