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

import "../cpu"
import "../../owgpu/draw"
import "../../owgpu/gpu"
import "../ui"
import "../workflow"

// GLFW's own, for the C string: vendor:glfw makes an Odin one of it, whose
// end ImGui would not find.
@(default_calling_convention = "c")
foreign {
	glfwGetClipboardString :: proc(window: glfw.WindowHandle) -> cstring ---
}

@(private = "file")
Opening :: struct {
	job:   workflow.Job,
	name:  string,
	leave: bool, // this window closes when the other shows
	path:  string,
	words: string, // instead of that it is being opened; a literal
	extra: bool, // with the photos & mesh found beside it: if they will not load, it is tried without
}

App :: struct {
	on:      bool, // there is an interface (--no-gui, checks and timed runs have none)
	hidden:  bool, // F1
	mesh:    draw.Mesh,
	actions: [dynamic]ui.Action,
	later:   [dynamic]ui.Command, // for the next frame: they need the other camera first, or a word said before
	haze:    ui.Haze,
	ground:  f32, // y; ui.Haze's heights are over it
	window:  glfw.WindowHandle,
	palette: bool,
	tool:    ui.Tool,
	keep:    f32,  // the share that Save keeps
	from_orbit: bool, // the camera went above for the cut, & goes back after it
	spot_on: bool, // the loop's spotter, last frame
	show:    ui.Show, // and what it draws
	photos:  string,  // --photos
	source:  string,  // the file on screen
	filming: bool,
	sheet:   string,  // the photos of the spot last clicked
	fps:     int,
	cursors: [Pointer]glfw.CursorHandle,
	pointer: Pointer,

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
	scores:  [dynamic]ui.Score,
	facts:   [dynamic]string, // the report's
	again:   [dynamic]string,
	recent:  [dynamic]Recent,
	seen:    [dynamic]ui.Recent, // the same, to show
	view:    []string,  // the flags that show it
	preview: string,    // the last checkpoint
	opening: Opening,
	dialog:  workflow.Job,
	asked:   string, // what the dialog is for
}
app: App

Pointer :: enum {
	Arrow,
	Hand,
	Text,
	Cross, // a click means something to the scene
}

app_init :: proc(g: ^gpu.Device, window: glfw.WindowHandle, scene: Scene, opts: Options) -> bool {
	if !opts.gui do return true
	mesh_ok: bool
	app.mesh, mesh_ok = draw.mesh_init(g)
	if !mesh_ok || !toolkit_init(g, &app.mesh, proc "c" () -> cstring {return cstring(glfwGetClipboardString(app.window))}, proc "c" (text: cstring) {glfw.SetClipboardString(app.window, text)}) do return false
	app.on = true
	app.window = window
	app.source = opts.path if opts.path != "" else opts.mesh
	app.screen = .Start if app.source == "" else .Scene
	app.start.setup = ui.setup_default()
	app.keep = 1
	app.cursors = {.Arrow = nil, .Hand = glfw.CreateStandardCursor(glfw.HAND_CURSOR), .Text = glfw.CreateStandardCursor(glfw.IBEAM_CURSOR), .Cross = glfw.CreateStandardCursor(glfw.CROSSHAIR_CURSOR)}
	glfw.SetWindowSizeLimits(window, 960, 600, glfw.DONT_CARE, glfw.DONT_CARE) // the screens' least
	recent_load(&app.recent)
	// make's limits (workflow); 2 m only fits a scene in metres that is not
	// a room, so never more than a twentieth of what there is
	app.haze = {faintest = workflow.MIN_OPACITY, largest = min(workflow.MAX_SIZE, 0.05 * scene.info.extent)}
	app.haze.largest_max = 4 * app.haze.largest
	// heights from the ground to over all but the highest twentieth: past
	// the end of the slider there is no limit, and that is where it starts
	app.ground = scene.ground_y
	app.haze.highest_max = 1.25 * max(scene.default_heights[1] - scene.ground_y, 0.1)
	app.haze.highest = app.haze.highest_max
	if app.screen == .Scene {
		path := opts.path if opts.path != "" else opts.mesh
		glfw.SetWindowTitle(window, fmt.ctprintf("%s - Splatterhorn", filepath.base(path)))
		// what training wrote on the way is no one's result
		if !os.exists(fmt.tprintf("%s/made_with.txt", filepath.dir(path))) do recent_add(&app.recent, path, opts.photos, opts.mesh if opts.path != "" else "")
	} else {
		glfw.SetWindowTitle(window, "Splatterhorn")
	}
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
	for c in app.cursors do if c != nil do glfw.DestroyCursor(c)
}

// A key: true if it is the interface's and nothing of the scene's. Its keys
// are the scene's own, but that one that opens a tool opens its card.
app_key :: proc(key, scancode, action, mods: i32) -> bool {
	if !app.on do return false
	name := glfw.GetKeyName(key, scancode) // by what is printed on the key
	k: ui.Key
	known := true
	switch key {
	case glfw.KEY_LEFT:                      k = .Left
	case glfw.KEY_RIGHT:                     k = .Right
	case glfw.KEY_UP:                        k = .Up
	case glfw.KEY_DOWN:                      k = .Down
	case glfw.KEY_HOME:                      k = .Home
	case glfw.KEY_END:                       k = .End
	case glfw.KEY_BACKSPACE:                 k = .Backspace
	case glfw.KEY_DELETE:                    k = .Delete
	case glfw.KEY_ENTER, glfw.KEY_KP_ENTER:  k = .Enter
	case glfw.KEY_ESCAPE:                    k = .Escape
	case glfw.KEY_TAB:                       k = .Tab
	case:
		switch name {
		case "a": k = .A
		case "c": k = .C
		case "v": k = .V
		case "x": k = .X
		case "z": k = .Z
		case:     known = false
		}
	}
	toolkit_modifiers(mods & glfw.MOD_CONTROL != 0, mods & glfw.MOD_SHIFT != 0, mods & glfw.MOD_ALT != 0, mods & glfw.MOD_SUPER != 0)
	if known do toolkit_key(k, action != glfw.RELEASE)
	if action == glfw.PRESS && name == "k" && mods & (glfw.MOD_SUPER | glfw.MOD_CONTROL) != 0 {
		app.hidden = false
		append(&app.actions, ui.Command.Palette)
		return true
	}
	if app.palette || app_has_keyboard() do return true
	if app.screen != .Scene do return key != glfw.KEY_Q
	if app.filming do return key != glfw.KEY_Q || mods == 0 // only its Stop button ends it
	if action == glfw.PRESS && app.tool == .Film && mods & (glfw.MOD_SUPER | glfw.MOD_CONTROL) != 0 && (name == "z" || name == "" && key == glfw.KEY_Z) {
		if !app.filming do append(&app.actions, ui.Command.Film_Undo)
		return true
	}
	if action != glfw.PRESS || mods & (glfw.MOD_SUPER | glfw.MOD_CONTROL) != 0 do return false
	tool: ui.Tool
	switch key {
	case glfw.KEY_F: tool = .Haze
	case glfw.KEY_E: tool = .Remove
	case glfw.KEY_B: tool = .Trim
	case glfw.KEY_W: tool = .Coverage
	case glfw.KEY_X: tool = .Save
	case glfw.KEY_K: tool = .Film
	case glfw.KEY_SPACE, glfw.KEY_N, glfw.KEY_BACKSPACE, glfw.KEY_DELETE:
		if app.tool != .Film do return false
		if app.filming do return true
		append(&app.actions, ui.Command.Film_Play if key == glfw.KEY_SPACE else ui.Command.Film_Add if key == glfw.KEY_N else ui.Command.Film_Remove)
		return true
	case glfw.KEY_ESCAPE:
		// back a step, never out: that is the window's own button, & Q
		if app.tool == .Look do return true
		if app.tool == .Remove do return false // the selection first (loop.odin)
		append(&app.actions, ui.Set_Tool.Look)
		return true
	case: return false
	}
	append(&app.actions, ui.Set_Tool.Look if app.tool == tool else ui.Set_Tool(tool))
	return true
}

app_character :: proc(c: rune) {
	if app.on do toolkit_character(c)
}

// How long the loop may wait for something to happen, seconds.
app_wait :: proc() -> f64 {
	if !toolkit_animating() do return 0.1
	return 1.0 / 30 if app.making.running else 1.0 / 60
}

// One tool in hand: what the others had going is put down, & the camera goes
// where it is used from.
@(private = "file")
app_tool :: proc(t: ui.Tool, camera: Camera_Kind, ed: ^Cut_Editor, er: ^Eraser) {
	if t != .Trim {
		ed.selecting = false
		if app.from_orbit && camera == .Game do input.switch_camera = true
		app.from_orbit = false
	}
	if app.show == .Mesh && t != .Look && t != .Save && t != .Film do input.show = .Tiles // they are about splats
	// turning one of these on turns the other off (loop.odin)
	switch {
	case t == .Remove:
		if !er.on do input.erase = true
	case t == .Coverage:
		if !app.spot_on do input.spot = true
	case:
		if er.on do input.erase = true
		if app.spot_on do input.spot = true
	}
	if t == .Trim && !ed.selecting && ed.applied.kind == .None do append(&app.later, ui.Command.Cut_Draw)
	app.tool = t
}

// Nothing moves on screen but the interface: wait for events, and leave the
// GPU to the training.
app_idle :: proc(vw: ^Viewer) -> bool {
	return app.on && vw.splats.count == 0 && vw.mesh.tris == 0
}

// Its panels are on the scene.
app_panels :: proc() -> bool {
	return app.on && !app.hidden
}

// Cmd or Ctrl is held: the mouse has the camera, whatever tool is in hand.
app_tilting :: proc(window: glfw.WindowHandle) -> bool {
	for k in ([]i32{glfw.KEY_LEFT_SUPER, glfw.KEY_RIGHT_SUPER, glfw.KEY_LEFT_CONTROL, glfw.KEY_RIGHT_CONTROL}) do if glfw.GetKey(window, k) == glfw.PRESS do return true
	return false
}

app_has_mouse :: proc() -> bool {
	return app.on && !app.hidden && toolkit_wants_mouse()
}

app_has_keyboard :: proc() -> bool {
	return app.on && !app.hidden && toolkit_wants_keyboard()
}

// Before the frame's input is used: what was asked for last frame, and what
// the processes said since.
app_update :: proc(window: glfw.WindowHandle, camera: Camera_Kind, cam: ^cpu.Orbit, ed: ^Cut_Editor, er: ^Eraser, fm: ^Film_Maker, tour: cpu.Tour) {
	if !app.on do return
	later := len(app.later) // app_do may add to it
	for i in 0 ..< later do app_do(app.later[i], window, camera, cam, ed, er, fm, tour, again = true)
	remove_range(&app.later, 0, later)
	for a in app.actions do app_do(a, window, camera, cam, ed, er, fm, tour)
	clear(&app.actions)
	if ed.said != "" {
		app_say(ed.said)
		delete(ed.said)
		ed.said = ""
	}
	if fm.said != "" {
		app_say(fm.said)
		delete(fm.said)
		fm.said = ""
	}
	fm.on = app.tool == .Film
	if !fm.on {
		film_run_end(fm)
		fm.playing = false
	}
	if fm.on && fm.kept {
		// a film from another day shows itself
		film_choose_view(fm, 0, cam^)
		fm.kept = false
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
app_do :: proc(a: ui.Action, window: glfw.WindowHandle, camera: Camera_Kind, cam: ^cpu.Orbit, ed: ^Cut_Editor, er: ^Eraser, fm: ^Film_Maker, tour: cpu.Tour, again := false) {
	if film_busy(fm^) {
		// what is on screen is what is filmed: nothing changes it now
		c, is_command := a.(ui.Command)
		if !is_command || c != .Film_Stop && c != .Palette {
			app_say("Filming. Stop it first, or wait until it is done.")
			return
		}
	}
	switch v in a {
	case ui.Setup:
		app.start.setup = v
	case ui.Flip:
		app.start.setup.on ~= {ui.Option(v)}
	case ui.Set_More:
		delete(app.start.more)
		app.start.more = strings.clone(string(v))
	case ui.Set_Tool:
		app_say("")
		app_tool(ui.Tool(v), camera, ed, er)
	case ui.Use_Move:
		app_say("")
		if app.tool != .Film do app_tool(.Film, camera, ed, er)
		if fm.phase == .Done do fm.phase = .Editing
		film_use_move(fm, cpu.Film_Move(v), cam^, tour)
	case ui.Film_Seek:
		if len(fm.views) > 0 do cam^ = film_seek(fm, f32(v))
	case ui.Film_Choose:
		film_choose_view(fm, int(v), cam^)
	case ui.Film_Hint:
		fm.hint = cpu.Film_Move(v)
	case ui.Film_Pick:
		film_pick(fm, v.view, v.to)
	case ui.Film_Pull:
		film_pull(fm, v)
	case ui.Film_Smooth:
		film_smooth_by(fm, f32(v))
	case ui.Film_Retime:
		film_retime_view(fm, v.view, v.time)
	case ui.Set_Film:
		film_restyle(fm, {fov = clamp(v.fov, 10, 100), soft = v.soft, shape = cpu.Film_Shape(v.shape), lines = 2160 if v.large else 1080, fps = 60 if v.fast else 30}, v.length)
	case ui.Set_Show:
		switch ui.Show(v) {
		case .Splats: input.show = .Tiles
		case .Points: input.show = .Points
		case .Mesh:   input.show = .Mesh
		}
	case ui.Set_Keep:
		app.keep = clamp(f32(v), 0.01, 1)
	case ui.Open_Recent:
		if int(v) < len(app.recent) {
			q := app.recent[int(v)]
			app_open_file(q.path, q.photos, q.mesh, leave = !app.making.running)
		}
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
		if v == .Palette {
			app.palette = !app.palette
			return
		}
		if needs != camera {
			app.from_orbit = needs == .Game
			input.switch_camera = true
			append(&app.later, v)
			return
		}
		app_say("")
		switch v {
		case .Choose_Folder:  app_ask("folder")
		case .Choose_Video:   app_ask("video")
		case .Choose_Splat:   app_ask("splat")
		case .Choose_Capture: app_ask("capture")
		case .Clear_Capture:
			delete(app.start.capture)
			app.start.capture = ""
		case .Clear_Input:
			delete(app.start.input)
			app.start.input = ""
		case .Copy_Command:
			glfw.SetClipboardString(window, fmt.ctprintf("./osplat %s", app_command()))
			app_say("Copied. It does the same in a terminal, from osplat's folder.")
		case .Palette:
		case .Make:           app_make()
		case .Stop:           workflow.job_stop(&app.making)
		case .Look_Meanwhile: app_open(app.preview, {"--tour", "--photos", os.dir(os.dir(app.preview))}, leave = false) // WORK/train/scene_5000.ply
		case .Open_Result:    app_open(app.out, app.view, leave = true)
		case .Open_Report:    app_open_outside(app_report())
		case .Start_Over:
			if app.screen == .Scene && er.unsaved && !er.warned {
				er.warned = true
				app_say("What you removed is not saved. Save it, or go again to lose it.")
			} else if app.screen == .Scene {
				app_open("", {}, leave = true)
			} else {
				app.screen = .Start
			}
		case .Tour:       input.tour = true
		case .Colour:     input.sh = true
		case .Camera:
			input.switch_camera = true
			if !again && app.tool == .Trim do app_tool(.Look, camera, ed, er)
		case .Grid:       input.grid = !input.grid
		case .Reset_View: input.reset = true
		case .Cut_Draw:   input.select = true
		case .Cut_Shape:  input.shape = true
		case .Cut_Whole:  input.contain = true
		case .Cut_Apply:
			input.apply = true
			if ed.selecting do input.select = true // drawn and hidden: done drawing
			if app.from_orbit do append(&app.later, ui.Command.Camera) // and seen from where one was
			app.from_orbit = false
		case .Cut_Clear:  ed.sel, ed.applied, ed.selecting, ed.changed = {}, {}, false, true
		case .Erase_Sky:    input.sky = true
		case .Open_Photos:
			if app.sheet != "" do app_open_outside(app.sheet)
		case .Find_Sky:
			if er.unsaved {
				app_say("Save what you removed first: the file is opened anew for this.")
			} else {
				app_open_sky()
			}
		case .Erase_Delete: eraser_delete(er, ed.applied, ed.clean)
		case .Erase_Undo:   eraser_undo(er)
		case .Erase_Clear:  eraser_clear(er)
		case .Film_Add:     film_add_view(fm, cam^)
		case .Film_Replace: film_replace_view(fm, cam^)
		case .Film_Remove:  film_remove_view(fm)
		case .Film_Undo:    film_undo(fm)
		case .Film_New:     film_new(fm)
		case .Film_From:    film_from_here(fm)
		case .Film_All:     film_pick_all(fm)
		case .Film_Let_Go:  film_let_go(fm)
		case .Film_Even:    film_even_out(fm)
		case .Film_Play:    film_play(fm)
		case .Film_Save:    film_start(fm, film_free_name(app.source))
		case .Film_Stop:    film_stop(fm)
		case .Film_Show:    app_open_outside(fm.name)
		case .Film_Back:    fm.phase = .Editing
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
		case "capture": script = `POSIX path of (choose file with prompt "A splat of these videos to train further: .ply")`
		case:          script = `POSIX path of (choose file with prompt "A splat (.ply or .spz) or a mesh of osplat's (.glb)")`
		}
		cmd = {"/usr/bin/osascript", "-e", script}
	} else {
		switch what {
		case "folder": cmd = {"zenity", "--file-selection", "--directory", "--title=The folder with the videos of one place"}
		case "video":  cmd = {"zenity", "--file-selection", "--title=A drone video"}
		case "capture": cmd = {"zenity", "--file-selection", "--title=A splat of these videos to train further", "--file-filter=Splats | *.ply"}
		case:          cmd = {"zenity", "--file-selection", "--title=A splat or a mesh", "--file-filter=Splats and meshes | *.ply *.spz *.glb"}
		}
	}
	workflow.job_destroy(&app.dialog)
	app.asked = what
	err: string
	app.dialog, err = workflow.job_start(cmd)
	if err != "" do app_say("No file dialog here: drop the file or folder on the window instead.")
}

@(private = "file")
app_dialog :: proc() {
	if !app.dialog.running do return
	workflow.job_poll(&app.dialog)
	if app.dialog.running || !app.dialog.ok || len(app.dialog.lines) == 0 do return // open, or cancelled
	path := app.dialog.lines[len(app.dialog.lines) - 1]
	if app.asked != "capture" {
		app_chosen(path)
	} else if strings.to_lower(filepath.ext(path), context.temp_allocator) != ".ply" {
		app_say("Training goes on from a .ply only.")
	} else {
		delete(app.start.capture)
		app.start.capture = strings.clone(path)
	}
}

// A path from the dialog or dropped: a splat is opened, videos are what to
// make next.
@(private = "file")
app_chosen :: proc(path: string) {
	path := strings.trim_right(path, "/") if len(path) > 1 else path
	app_say("")
	switch strings.to_lower(filepath.ext(path), context.temp_allocator) {
	case ".ply", ".spz", ".glb":
		photos, mesh := workflow.beside_result(path)
		app_open_file(path, photos, mesh, leave = !app.making.running)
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
	delete(app.out)
	app.out = workflow.result_path(app.start.input)
	app.start.setup.clips = .Loops if n > 1 else .One_Pass // as the guide says: from the start
}

// The same make, as it is typed.
@(private = "file")
app_command :: proc() -> string {
	return ui.command_line(ui.make_command(app.start, app.out))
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
	if app.start.capture != "" && !os.exists(app.start.capture) {
		app_say(fmt.tprintf("%s is not there any more.", app.start.capture))
		return
	}
	cmd := make([dynamic]string, context.temp_allocator)
	append(&cmd, self)
	args := ui.make_command(app.start, app.out)
	append(&cmd, ..args[:4]) // make INPUT --out OUT; what follows may end in -- and training flags
	append(&cmd, "--no-view")
	append(&cmd, ..args[4:])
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
	app.work = {name = app.start.name, state = .Running, share = -1, left = -1, mesh = .Mesh in app.start.setup.on}
	clear(&app.scores)
	for l in app.facts do delete(l)
	for l in app.again do delete(l)
	clear(&app.facts)
	clear(&app.again)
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
			app_score(e.done, e.total, e.score)
		case "score":
			app_score(e.done, e.total, e.score)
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
		app.work.done, app.work.total = e.done, e.total
		app.work.polish = e.stage == "repair" || e.stage == "holes" || e.stage == "report"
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
	if was && !app.making.running && app.work.state == .Done do app_read_report()
	app.work.scores, app.work.facts, app.work.again = app.scores[:], app.facts[:], app.again[:]
	app.work.preview = app.preview != ""
	app.work.report = app.work.state == .Done && os.exists(app_report())
	app.work.lines = app.making.lines[:]
}

@(private = "file")
app_score :: proc(step, steps: int, db: f64) {
	app.work.steps = steps
	if db == 0 || len(app.scores) > 0 && app.scores[len(app.scores) - 1].step >= step do return
	append(&app.scores, ui.Score{step, db})
}

// The report's points: what the footage gave, then what to make better.
@(private = "file")
app_read_report :: proc() {
	data, err := os.read_entire_file(app_report(), context.temp_allocator)
	if err != nil do return
	rest := string(data)
	better := false
	for l in strings.split_lines_iterator(&rest) {
		switch {
		case strings.has_prefix(l, "## "): better = true
		case strings.has_prefix(l, "- "):  append(&app.again if better else &app.facts, strings.clone(l[2:]))
		case better && l != "":            append(&app.facts, strings.clone(l)) // that nothing stands out
		}
	}
}

@(private = "file")
app_report :: proc() -> string {
	context.allocator = context.temp_allocator
	return workflow.beside(app.out, "_report.md")
}

@(private = "file")
app_open_outside :: proc(path: string) {
	opener := "/usr/bin/open" when ODIN_OS == .Darwin else "xdg-open"
	if _, err := os.process_start({command = {opener, path}}); err != nil do app_say(fmt.tprintf("It is in %s.", path))
}

// ---- opening

// A file, with the photos it came from & its mesh, "" for those not known.
@(private = "file")
app_open_file :: proc(path, photos, mesh: string, leave: bool) {
	flags := make([dynamic]string, context.temp_allocator)
	if photos != "" && os.is_dir(photos) do append(&flags, "--photos", photos)
	if mesh != "" && os.exists(mesh) do append(&flags, "--mesh", mesh)
	app_open(path, flags[:], leave)
	app.opening.extra = len(flags) > 0
}

// This very file again, with its photos searched for open sky: what floats
// before it is lit up when the other window shows.
@(private = "file")
app_open_sky :: proc() {
	flags := make([dynamic]string, context.temp_allocator)
	append(&flags, ..os.args[1:])
	append(&flags, "--sky", app.photos)
	app_open("", flags[:], leave = true)
	app_say("")
	app.opening.words = "Looking for sky in the photos. Minutes, the first time."
}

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
	if w, h := glfw.GetWindowSize(app.window); w > 0 && h > 0 do append(&cmd, "--size", fmt.tprintf("%dx%d", w, h)) // it takes this one's place
	if path != "" do append(&cmd, path)
	workflow.job_destroy(&app.opening.job)
	delete(app.opening.name)
	delete(app.opening.path)
	app.opening.path = strings.clone(path)
	app.opening.extra = false
	app.opening.name = strings.clone(filepath.base(path) if path != "" else "the start screen")
	app.opening.leave = leave
	err: string
	app.opening.job, err = workflow.job_start(cmd[:])
	app.opening.words = ""
	app_say(err)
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
		if o.extra {
			// a .glb of another program's beside it, say: the splat itself may be fine
			path := strings.clone(o.path, context.temp_allocator)
			app_open(path, {}, o.leave)
			return
		}
		why := o.job.lines[len(o.job.lines) - 1] if len(o.job.lines) > 0 else "it said nothing"
		app_say(fmt.tprintf("Could not open %s: %s", o.name, why))
	}
}

// ---- the frame

// The interface for this frame, into app.mesh.
app_frame :: proc(g: ^gpu.Device, vw: ^Viewer, window: glfw.WindowHandle, scene: Scene, opts: Options, mode: Draw_Mode, camera: Camera_Kind, touring: bool, ed: Cut_Editor, er: Eraser, spotter: Spotter, fm: ^Film_Maker, cam: cpu.Orbit, dt: f32) {
	if !app.on do return
	draw.mesh_clear(&app.mesh)
	app.show = .Mesh if mode == .Mesh else .Points if mode == .Points else .Splats
	app.spot_on, app.sheet = spotter.on, spotter.sheet
	app.photos = opts.photos
	app.filming = film_busy(fm^)
	// a key may have changed what is in hand
	switch {
	case er.on:                                     app.tool = .Remove
	case spotter.on:                                app.tool = .Coverage
	case ed.selecting:                              app.tool = .Trim
	case app.tool == .Remove && !input.erase, app.tool == .Coverage && !input.spot: app.tool = .Look
	}
	if app.hidden {
		app_point(window, .Cross if er.on || spotter.on || ed.selecting else .Arrow)
		return
	}
	app.start.busy = app.dialog.running || app.opening.job.running
	said := app.notice
	// said as long as it lasts, whatever else is done meanwhile
	if app.notice == "" && app.opening.job.running {
		said = app.opening.words if app.opening.words != "" else fmt.tprintf("Opening %s...", app.opening.name)
	}
	v := ui.View{screen = app.screen, notice = said, palette = app.palette, mac = ODIN_OS == .Darwin, start = app.start, work = app.work}
	if app.screen == .Start {
		if app.start.input != "" do v.start.command = app_command()
		v.start.recent = recent_view(app.recent[:], &app.seen)
	}
	if app.screen == .Scene {
		v.scene = {
			name = filepath.base(opts.path if opts.path != "" else opts.mesh), splats = int(vw.splats.count) - er.deleted, touring = touring,
			triangles = int(vw.mesh.tris), fps = app.fps, tool = app.tool, show = app.show, keep = app.keep,
			has_colour = vw.project.sh_degree > 0, colour = vw.project.sh_on, above = camera == .Game, grid = input.grid, grid_step = vw.grid_step,
			haze = app.haze, savable = ed.applied.kind != .None || app.haze.hidden || er.deleted > 0 || app.keep < 1,
			erase = {
				on = er.on, possible = er.cloud != nil, sky = len(er.floating) > 0, photos = opts.photos != "" && !opts.sky_looked, selected = er.selected, deleted = er.deleted, undo = len(er.undo) > 0,
				alike = eraser_alike(er), alike_min = 100 * (1 - ERASE_UNLIKE_MAX), far = er.far, far_max = er.far_max, note = er.note,
			},
			spot = {on = spotter.on, possible = er.cloud != nil && spotter.dir != "", note = spotter.note, photos = spotter.tiles},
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
	if app.tool == .Film do v.scene.film = film_shown(fm^, cam, size)
	pressed :: proc(w: glfw.WindowHandle, a, b: i32) -> bool {return glfw.GetKey(w, a) == glfw.PRESS || glfw.GetKey(w, b) == glfw.PRESS}
	toolkit_modifiers(pressed(window, glfw.KEY_LEFT_CONTROL, glfw.KEY_RIGHT_CONTROL), pressed(window, glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT), pressed(window, glfw.KEY_LEFT_ALT, glfw.KEY_RIGHT_ALT), pressed(window, glfw.KEY_LEFT_SUPER, glfw.KEY_RIGHT_SUPER))
	toolkit_frame(g, &app.mesh, &v, &app.actions, {f32(cx), f32(cy)}, size, {f32(g.config.width), f32(g.config.height)} / size, dt)
	switch {
	case toolkit_wants_mouse():
		switch toolkit_cursor() {
		case .Arrow: app_point(window, .Arrow)
		case .Hand:  app_point(window, .Hand)
		case .Text:  app_point(window, .Text)
		}
	case er.on || spotter.on || ed.selecting && !app_tilting(window): app_point(window, .Cross)
	case:                                     app_point(window, .Arrow)
	}
}

@(private = "file")
app_point :: proc(window: glfw.WindowHandle, p: Pointer) {
	if p == app.pointer do return
	app.pointer = p
	glfw.SetCursor(window, app.cursors[p])
}
