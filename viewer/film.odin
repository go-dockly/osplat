package viewer

// Camera paths to video: views framed one after the other, the camera's way
// through them (cpu/film.odin) played in the window & then drawn frame by
// frame at the film's own size & sent to ffmpeg (film_out.odin). What is
// hidden, deleted or cut in the window is so in the film: it is drawn by the
// same passes, of the same splats.
//
//   --film FILE.json   a film to go on with; the window keeps its own beside
//                      the splat, NAME_film.json
//   --video OUT.mp4    writes it & quits, without a window

import "core:fmt"
import "core:math"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"
import "core:time"

import "vendor:wgpu"

import "../cpu"
import "../../owgpu/gpu"
import "../render"
import "../ui"

Film_Phase :: enum {
	Editing,
	Filming, // a frame after the other
	Ending,  // ffmpeg finishes the file
	Done,    // & it can be looked at
}

@(private = "file")
Edit :: enum {
	None,
	Views,
	Time,  // a drag: one step back for all of it
	Style, // likewise
	Smooth,
}

@(private = "file")
Before :: struct {
	views: []cpu.Film_View,
	style: cpu.Film_Style,
	at:    f32,
	chosen, join: int,
}

// What a picture of a view shows, beside the view.
@(private)
Film_Look :: struct {
	mode:    Draw_Mode,
	cut:     cpu.Cut,
	clean:   cpu.Clean,
	deleted: int,
	sh:      bool,
}

@(private = "file")
Picture :: struct {
	view:  cpu.Film_View, // at time 0
	fov:   f32,
	shape: cpu.Film_Shape,
	look:  Film_Look,
	px:    [][4]u8,
	used:  bool,
}

PICTURE_H :: 96 // pixels

Film_Maker :: struct {
	on:      bool, // the camera is the film's
	ours:    bool, // of --film or --video: on without the interface
	views:   [dynamic]cpu.Film_View,
	style:   cpu.Film_Style,
	size:    [2]int, // --video-size; 0: the style's
	at:      f32,    // seconds: the playhead
	playing: bool,
	chosen:  int,    // the view last gone to; -1: none
	glide:   f32,    // to it, 0 to 1
	from:    cpu.Orbit,
	wide:    f32,    // the frame in the window: 0 with room for the card, 1 large
	join:    int,    // the view a move goes on from; -1: it makes a new film
	run:     cpu.Film_Ahead, // straight on, steered, until it is paused

	// the way taken hold of in the picture
	picked: bool,             // the chosen view was
	parts:  [2]int,           // the views it is smoothed between; -1: none
	rough:  []cpu.Film_View,  // the film before it was smoothed; nil: it is not being
	smooth: f32,
	grip:   ui.Film_Grip,     // what is dragged
	held:   int,              // the view it belongs to
	pcam:   cpu.Project_Camera, // of the last frame, & its window, points
	win:    [2]f32,
	hint:   Maybe(cpu.Film_Move), // a move the mouse is on

	steps:     [dynamic]Before, // to undo
	last:      Edit,
	last_edit: time.Tick,
	file:      string, // where it is kept; "": nowhere
	unsaved:   bool,
	kept:      bool, // read from there & not looked at yet

	pictures: [dynamic]Picture,
	tiles:    ui.Tiles,
	still:    render.Art_Target, // a picture is drawn into, at the window's size

	phase:         Film_Phase,
	frame, frames: int,
	began:         time.Tick,
	out:           Film_Out,
	name:          string, // the film written or being written, a path
	said:          string, // for the notice
	target:        render.Art_Target,
	quit:          bool, // --video: when it is written
	failed:        bool,

	path:  [][2]f32, // the camera's way in the window, points; NaN: a gap. This frame's
	marks: [][2]f32, // the views on it
	ghost: [][2]f32, // the way of `hint`
	handles: [2][2]f32, // of the view picked
}

film_init :: proc(opts: Options, extent: f32, tour: cpu.Tour, cam: cpu.Orbit) -> (fm: Film_Maker, ok: bool) {
	fm.style = cpu.film_style()
	fm.chosen, fm.glide, fm.join, fm.parts = -1, 1, -1, -1
	source := opts.path if opts.path != "" else opts.mesh
	if source != "" do fm.file = fmt.aprintf("%s_film.json", film_stem(source))
	if opts.film != "" {
		delete(fm.file)
		fm.file = strings.clone(opts.film)
	}
	// without the interface nothing but the flags starts a film
	if file := fm.file; file != "" && (opts.film != "" || opts.gui) {
		data, err := os.read_entire_file(file, context.temp_allocator)
		if err == nil {
			style: cpu.Film_Style
			read: bool
			if fm.views, style, read = cpu.film_read(data); read {
				fm.style, fm.kept = style, len(fm.views) > 0
			} else if opts.film != "" {
				fmt.eprintfln("film: %s is no film of osplat's", file)
				return fm, false
			} else {
				// not ours to write over
				delete(fm.file)
				fm.file = ""
			}
		} else if opts.film != "" && !opts.gui {
			fmt.eprintfln("film: cannot read %s: %v", file, err)
			return fm, false
		}
	}
	if opts.film != "" || opts.video != "" do fm.ours = true
	if opts.video != "" {
		if opts.film == "" {
			delete(fm.views)
			fm.views, fm.style.soft = cpu.film_move(.Wander, cam, tour)
		}
		if opts.video_fps > 0 do fm.style.fps = opts.video_fps
		fm.size = opts.video_size
		fm.quit = true
		if len(fm.views) < 2 {
			fmt.eprintln("film: it has fewer than two views")
			return fm, false
		}
	}
	fm.on = fm.ours
	fm.playing = fm.ours && !opts.gui && len(fm.views) > 1
	return fm, true
}

film_destroy :: proc(fm: ^Film_Maker) {
	if fm.phase == .Filming || fm.phase == .Ending do fmt.println("film: stopped, nothing of it is kept")
	film_out_drop(&fm.out)
	film_keep(fm, now = true)
	for b in fm.steps do delete(b.views)
	for p in fm.pictures do delete(p.px)
	delete(fm.steps)
	delete(fm.pictures)
	delete(fm.tiles.pixels)
	delete(fm.views)
	delete(fm.rough)
	delete(fm.file)
	delete(fm.name)
	delete(fm.said)
	render.art_destroy(&fm.still)
	render.art_destroy(&fm.target)
	fm^ = {}
}

// "home/home" of "home/home.ply"
@(private = "file")
film_stem :: proc(path: string) -> string {
	return strings.trim_suffix(path, filepath.ext(path))
}

// NAME.mp4 beside the splat, or the first NAME_2.mp4... there is not yet.
film_free_name :: proc(source: string, allocator := context.temp_allocator) -> string {
	path := fmt.aprintf("%s.mp4", film_stem(source), allocator = allocator)
	for n := 2; os.exists(path); n += 1 do path = fmt.aprintf("%s_%d.mp4", film_stem(source), n, allocator = allocator)
	return path
}

@(private)
film_say :: proc(fm: ^Film_Maker, s: string) {
	delete(fm.said)
	fm.said = strings.clone(s)
}

film_busy :: proc(fm: Film_Maker) -> bool {
	return fm.phase == .Filming || fm.phase == .Ending
}

// Written a moment after the last change: a drag is not a hundred files.
film_keep :: proc(fm: ^Film_Maker, now := false) {
	if !fm.unsaved || fm.file == "" || !now && time.tick_since(fm.last_edit) < time.Second do return
	fm.unsaved = false
	if data := cpu.film_write(fm.views[:], fm.style); data != nil {
		if err := os.write_entire_file(fm.file, data); err != nil do film_say(fm, fmt.tprintf("The film cannot be kept in %s: %v", fm.file, err))
	}
}

// ---- editing

@(private = "file")
film_remember :: proc(fm: ^Film_Maker, e: Edit) {
	if e != .Smooth do film_let_rough_go(fm)
	go_on := e == fm.last && e != .Views && time.tick_since(fm.last_edit) < 700 * time.Millisecond
	fm.last, fm.last_edit, fm.unsaved = e, time.tick_now(), true
	if go_on do return
	if len(fm.steps) >= 100 {
		delete(fm.steps[0].views)
		ordered_remove(&fm.steps, 0)
	}
	b := Before{make([]cpu.Film_View, len(fm.views)), fm.style, fm.at, fm.chosen, fm.join}
	copy(b.views, fm.views[:])
	append(&fm.steps, b)
}

film_undo :: proc(fm: ^Film_Maker) {
	film_run_end(fm)
	b, ok := pop_safe(&fm.steps)
	if !ok do return
	clear(&fm.views)
	append(&fm.views, ..b.views)
	delete(b.views)
	fm.style, fm.at = b.style, b.at
	fm.chosen, fm.playing, fm.last, fm.join, fm.parts, fm.picked = b.chosen, false, .None, b.join, -1, false
	fm.glide = 1
	film_let_rough_go(fm)
	fm.last_edit, fm.unsaved = time.tick_now(), true
}

// Smoothing starts over from what is there now.
@(private = "file")
film_let_rough_go :: proc(fm: ^Film_Maker) {
	delete(fm.rough)
	fm.rough, fm.smooth = nil, 0
}

// A film of its own, or, from the view `join` on, in the place of what came
// after it.
film_use_move :: proc(fm: ^Film_Maker, m: cpu.Film_Move, cam: cpu.Orbit, tour: cpu.Tour) {
	film_run_end(fm)
	go_on := fm.join >= 0 && fm.join < len(fm.views)
	if go_on && len(fm.views) >= cpu.FILM_MOST - 1 && fm.join >= cpu.FILM_MOST - 4 || go_on && fm.views[fm.join].time > cpu.FILM_MAX - 10 {
		film_say(fm, "The film is as long as it can be.")
		return
	}
	film_remember(fm, .Views)
	fm.parts, fm.picked, fm.chosen, fm.glide = -1, false, -1, 1
	if m == .Advance {
		if go_on {
			fm.at = fm.views[fm.join].time
			resize(&fm.views, fm.join + 1)
		} else {
			clear(&fm.views)
			append(&fm.views, cpu.film_view(cam, 0))
			fm.at, fm.style.soft = 0, true
		}
		fm.run = cpu.film_ahead(fm.views[len(fm.views) - 1], moving = fm.at > 0)
		fm.playing = false
		return
	}
	if go_on {
		if !cpu.film_go_on(&fm.views, fm.join, m, tour) {
			film_say(fm, fmt.tprintf("%d views are the most.", cpu.FILM_MOST))
			return
		}
		fm.at = max(fm.views[fm.join].time - 1, 0) // to see how it goes over
	} else {
		delete(fm.views)
		fm.views, fm.style.soft = cpu.film_move(m, cam, tour)
		fm.at, fm.join = 0, -1
	}
	fm.playing = true
}

// Paused: the way flown is kept to here, & the next move goes on from here.
film_run_end :: proc(fm: ^Film_Maker) {
	if !fm.run.on do return
	fm.run.on = false
	n := len(fm.views)
	if fm.at - fm.views[n - 1].time < cpu.FILM_MIN_GAP {
		if n > 1 && n - 1 > max(fm.join, 0) {
			pop(&fm.views)
			append(&fm.views, fm.run.before)
		}
	} else {
		append(&fm.views, fm.run.before)
	}
	n = len(fm.views)
	fm.at = fm.views[n - 1].time
	fm.chosen, fm.join, fm.glide = n - 1, n - 1, 1
	fm.last_edit, fm.unsaved = time.tick_now(), true
}

// The mouse while it flies: a drag steers it, the wheel is for its speed.
film_run_steer :: proc(fm: ^Film_Maker, dx, dy, wheel: f32) {
	cpu.film_steer(&fm.run, dx, dy, wheel)
}

film_moving :: proc(fm: Film_Maker) -> bool {
	return fm.playing || fm.run.on
}

film_new :: proc(fm: ^Film_Maker) {
	fm.join, fm.chosen, fm.picked = -1, -1, false
}

// Moves go on from the chosen view, or from the playhead: a view is made there.
film_from_here :: proc(fm: ^Film_Maker) {
	if len(fm.views) == 0 do return
	if fm.chosen < 0 {
		for v, i in fm.views do if abs(v.time - fm.at) < cpu.FILM_MIN_GAP do fm.chosen = i
	}
	if fm.chosen < 0 {
		film_remember(fm, .Views)
		fm.chosen = cpu.film_insert(&fm.views, fm.at, fm.style.soft)
		if fm.chosen < 0 do fm.chosen = len(fm.views) - 1
	}
	fm.join, fm.at = fm.chosen, fm.views[fm.chosen].time
}

// ---- the way itself, in the picture

// A view, without going there; or all from the one chosen to this one.
film_pick :: proc(fm: ^Film_Maker, i: int, to: bool) {
	if i < 0 || i >= len(fm.views) do return
	film_let_rough_go(fm)
	fm.playing, fm.glide = false, 1
	if to && fm.chosen >= 0 && fm.chosen != i {
		fm.parts = {min(fm.chosen, i), max(fm.chosen, i)}
		fm.picked = true
		return
	}
	fm.chosen, fm.join, fm.picked, fm.parts = i, i, true, -1
	fm.at = fm.views[i].time
}

film_pick_all :: proc(fm: ^Film_Maker) {
	if len(fm.views) < 2 do return
	film_let_rough_go(fm)
	fm.parts, fm.picked = {0, len(fm.views) - 1}, true
}

film_let_go :: proc(fm: ^Film_Maker) {
	film_let_rough_go(fm)
	fm.parts, fm.picked = -1, false
}

// The part of it taken hold of, or all, laid on one curve by `amount`.
film_smooth_by :: proc(fm: ^Film_Maker, amount: f32) {
	a, b := fm.parts[0], fm.parts[1]
	if a < 0 || b >= len(fm.views) || b - a < 2 do return
	if fm.rough == nil {
		film_remember(fm, .Views)
		fm.rough = slice.clone(fm.views[:])
	}
	copy(fm.views[:], fm.rough)
	fm.smooth = clamp(amount, 0, 1)
	cpu.film_smooth(fm.views[:], a, b, fm.smooth, fm.style.soft)
	fm.last_edit, fm.unsaved = time.tick_now(), true
}

film_even_out :: proc(fm: ^Film_Maker) {
	if fm.parts[0] < 0 do film_pick_all(fm)
	if fm.parts[1] - fm.parts[0] < 2 do return
	film_remember(fm, .Views)
	cpu.film_even(fm.views[:], fm.parts[0], fm.parts[1], fm.style.soft)
	if fm.chosen >= 0 do fm.at = fm.views[fm.chosen].time
}

// The way dragged by a view, by its curve's handles, or anywhere: then a view
// is made there. What is held stays under the mouse, as far off as it was, &
// the camera there goes on looking at the same thing.
film_pull :: proc(fm: ^Film_Maker, p: ui.Film_Pull) {
	if p.begin {
		if p.view >= len(fm.views) || len(fm.views) < 1 do return
		film_remember(fm, .Views)
		fm.playing, fm.glide, fm.parts, fm.picked = false, 1, -1, true
		fm.grip, fm.held = p.grip, p.view
		if p.grip == .Way {
			fm.held = cpu.film_insert(&fm.views, p.time, fm.style.soft)
			if fm.held < 0 { // hard by a view: that one
				best := f32(1e9)
				for v, i in fm.views do if d := abs(v.time - p.time); d < best do best, fm.held = d, i
			}
			fm.grip = .View
		}
		fm.chosen, fm.join, fm.at = fm.held, fm.held, fm.views[fm.held].time
	}
	k := fm.held
	if k < 0 || k >= len(fm.views) || fm.win.x <= 0 do return
	v := fm.views[k]
	behind := fm.grip == .Behind
	if fm.grip != .View {
		ok: bool
		if v, ok = cpu.film_handle(fm.views[:], k, behind, fm.style.soft); !ok do return
	}
	ndc := [2]f32{2 * p.at.x / fm.win.x - 1, 1 - 2 * p.at.y / fm.win.y}
	eye := cpu.unproject_beside(fm.pcam.view, fm.pcam.proj, ndc, cpu.orbit_position(cpu.film_orbit(v, 0)))
	if fm.grip == .View do fm.views[k] = cpu.film_from(v, eye)
	else do cpu.film_bend(fm.views[:], k, behind, fm.style.soft, eye)
	fm.last_edit, fm.unsaved = time.tick_now(), true
}

film_add_view :: proc(fm: ^Film_Maker, cam: cpu.Orbit) {
	film_run_end(fm)
	if len(fm.views) >= cpu.FILM_MOST {
		film_say(fm, fmt.tprintf("%d views are the most.", cpu.FILM_MOST))
		return
	}
	film_remember(fm, .Views)
	fm.chosen = cpu.film_add(&fm.views, cam, fm.at)
	fm.at, fm.playing = fm.views[fm.chosen].time, false
	fm.join, fm.picked, fm.parts = fm.chosen, false, -1
}

film_replace_view :: proc(fm: ^Film_Maker, cam: cpu.Orbit) {
	if fm.chosen < 0 || fm.chosen >= len(fm.views) do return
	film_remember(fm, .Views)
	old := fm.views[fm.chosen]
	new := cpu.film_view(cam, old.time)
	new.yaw -= math.TAU * math.round((new.yaw - old.yaw) / math.TAU)
	fm.views[fm.chosen] = new
}

film_remove_view :: proc(fm: ^Film_Maker) {
	if fm.chosen < 0 || fm.chosen >= len(fm.views) do return
	film_remember(fm, .Views)
	cpu.film_remove(&fm.views, fm.chosen)
	fm.chosen, fm.playing, fm.join, fm.picked, fm.parts = -1, false, -1, false, -1
	fm.at = min(fm.at, cpu.film_length(fm.views[:]))
}

film_retime_view :: proc(fm: ^Film_Maker, i: int, t: f32) {
	if i <= 0 || i >= len(fm.views) do return
	film_remember(fm, .Time)
	cpu.film_retime(fm.views[:], i, t)
	fm.chosen, fm.playing, fm.join = i, false, i
	fm.at = fm.views[i].time
}

film_restyle :: proc(fm: ^Film_Maker, s: cpu.Film_Style, length: f32) {
	was := cpu.film_length(fm.views[:])
	if s == fm.style && abs(length - was) < 1e-3 do return
	film_remember(fm, .Style)
	fm.style = s
	if was > 0 && abs(length - was) >= 1e-3 {
		cpu.film_stretch(fm.views[:], length)
		fm.at *= cpu.film_length(fm.views[:]) / was
	}
}

film_choose_view :: proc(fm: ^Film_Maker, i: int, cam: cpu.Orbit) {
	if i < 0 || i >= len(fm.views) do return
	fm.chosen, fm.at, fm.playing, fm.join = i, fm.views[i].time, false, i
	fm.from, fm.glide = cam, 0
	fm.picked, fm.parts = false, -1
}

film_play :: proc(fm: ^Film_Maker) {
	if fm.run.on {
		film_run_end(fm)
		return
	}
	if len(fm.views) < 2 do return
	fm.playing = !fm.playing
	fm.glide = 1
	if fm.playing && fm.at >= cpu.film_length(fm.views[:]) - 0.05 do fm.at = 0
}

@(private = "file")
film_pose :: proc(fm: Film_Maker, t: f32) -> cpu.Orbit {
	return cpu.film_orbit(cpu.film_at(fm.views[:], t, fm.style.soft), cpu.DEFAULT_FOVY)
}

// To a moment of the film, by the timeline.
film_seek :: proc(fm: ^Film_Maker, t: f32) -> cpu.Orbit {
	fm.at = clamp(t, 0, cpu.film_length(fm.views[:]))
	fm.playing, fm.glide, fm.chosen = false, 1, -1
	return film_pose(fm^, fm.at)
}

// The camera this frame: the film's while it plays, or glides to a view; the
// user's own as soon as they touch it.
film_drive :: proc(fm: ^Film_Maker, cam: cpu.Orbit, dt: f32, moved: bool) -> cpu.Orbit {
	if !fm.on do film_run_end(fm)
	if !fm.on || len(fm.views) == 0 do return cam
	if fm.run.on {
		step := min(dt, 0.1) // a frame that hung is no leap
		fm.at += step
		now, keep := cpu.film_advance(&fm.run, step, fm.at)
		if keep do append(&fm.views, now)
		if len(fm.views) >= cpu.FILM_MOST - 1 || fm.at >= cpu.FILM_MAX {
			film_run_end(fm)
			film_say(fm, "The film is as long as it can be.")
		}
		return cpu.film_orbit(now, cpu.DEFAULT_FOVY)
	}
	if moved {
		fm.playing, fm.glide = false, 1
		return cam
	}
	if fm.playing {
		fm.at += dt
		if length := cpu.film_length(fm.views[:]); fm.at >= length {
			// one that ends as it begins runs on, as does --film without the interface
			if cpu.film_loops(fm.views[:]) || fm.ours do fm.at = math.mod(fm.at, max(length, 0.01))
			else do fm.at, fm.playing = length, false
		}
		return film_pose(fm^, fm.at)
	}
	if fm.glide < 1 && fm.chosen >= 0 && fm.chosen < len(fm.views) {
		fm.glide = min(fm.glide + dt / 0.6, 1)
		to := cpu.film_orbit(fm.views[fm.chosen], cam.fovy_deg)
		return to if fm.glide >= 1 else cpu.orbit_mix(fm.from, to, cpu.smootherstep(fm.glide))
	}
	return cam
}

// ---- the frame in the window

film_px :: proc(fm: Film_Maker) -> [2]int {
	return fm.size if fm.size != {} else cpu.film_size(fm.style)
}

// The film's frame in a window of `win` points, in its middle: clear of the
// panels, larger while it plays. x, y, width, height.
film_frame :: proc(fm: Film_Maker, win: [2]f32, panels: bool) -> [4]f32 {
	px := film_px(fm)
	aspect := f32(px.x) / f32(px.y)
	off: [4]f32
	if panels do off = math.lerp(ui.FILM_ROOM, ui.FILM_ROOM_WIDE, fm.wide)
	room := [2]f32{max(win.x - off.x - off.z, 200), max(win.y - off.y - off.w, 150)}
	h := min(room.y, room.x / aspect)
	w := h * aspect
	return {off.x + (room.x - w) / 2, off.y + (room.y - h) / 2, w, h}
}

// The angle of the whole window when the frame in it shows the film's.
film_window_angle :: proc(fm: Film_Maker, win: [2]f32, frame: [4]f32) -> f32 {
	px := film_px(fm)
	return cpu.film_window_fovy(cpu.film_fovy(fm.style.fov, f32(px.x), f32(px.y)), win.y, frame.w)
}

// The way & the views as the window shows them, into the frame's memory. cam
// & tour: for the way a move under the mouse would take.
film_trace :: proc(fm: ^Film_Maker, pcam: cpu.Project_Camera, win: [2]f32, cam: cpu.Orbit, tour: cpu.Tour) {
	fm.path, fm.marks, fm.ghost, fm.handles = nil, nil, nil, math.nan_f32()
	fm.pcam, fm.win = pcam, win
	to_window :: proc(p: cpu.Project_Camera, win: [2]f32, v: cpu.Film_View) -> [2]f32 {
		at := cpu.orbit_position(cpu.film_orbit(v, 0))
		c := p.proj * p.view * [4]f32{at.x, at.y, at.z, 1}
		if c.w < 4 * p.near do return math.nan_f32() // behind, or where the camera itself is
		return {(0.5 + 0.5 * c.x / c.w) * win.x, (0.5 - 0.5 * c.y / c.w) * win.y}
	}
	way :: proc(p: cpu.Project_Camera, win: [2]f32, v: []cpu.Film_View, from: f32, soft: bool) -> [][2]f32 {
		if len(v) < 2 do return nil
		length := cpu.film_length(v)
		n := clamp(24 * (len(v) - 1), 160, 1200)
		path := make([][2]f32, n + 1, context.temp_allocator)
		for &q, i in path do q = to_window(p, win, cpu.film_at(v, math.lerp(from, length, f32(i) / f32(n)), soft))
		return path
	}
	if move, ok := fm.hint.?; ok {
		context.allocator = context.temp_allocator
		v: [dynamic]cpu.Film_View
		soft := fm.style.soft
		from := f32(0)
		if fm.join >= 0 && fm.join < len(fm.views) {
			append(&v, ..fm.views[:])
			from = v[fm.join].time
			if !cpu.film_go_on(&v, fm.join, move, tour) do clear(&v)
		} else {
			v, soft = cpu.film_move(move, cam, tour)
		}
		fm.ghost = way(pcam, win, v[:], from, soft)
	}
	fm.hint = nil
	if len(fm.views) == 0 do return
	fm.path = way(pcam, win, fm.views[:], 0, fm.style.soft)
	marks := make([][2]f32, len(fm.views), context.temp_allocator)
	for &p, i in marks do p = to_window(pcam, win, fm.views[i])
	fm.marks = marks
	if fm.picked && fm.parts[0] < 0 do for behind, i in ([2]bool{false, true}) {
		if h, ok := cpu.film_handle(fm.views[:], fm.chosen, behind, fm.style.soft); ok do fm.handles[i] = to_window(pcam, win, h)
	}
}

@(private = "file")
film_camera :: proc(cam: cpu.Orbit, fovy: f32, w, h: int, extent: f32) -> cpu.Project_Camera {
	near, far := cpu.clip_planes(extent, false, 0)
	return {view = cpu.orbit_view(cam), proj = cpu.perspective(fovy, f32(w) / f32(h), near, far), screen = {f32(w), f32(h)}, near = near, far = far}
}

// ---- a picture of every view, for the timeline

// Draws at most one that is missing, at `screen`'s size, so that nothing of the
// window's own has to be made anew. true: it did, & the camera on the GPU is
// not the window's any more.
film_pictures :: proc(g: ^gpu.Device, vw: ^Viewer, fm: ^Film_Maker, look: Film_Look, opts: Options, extent: f32, screen: [2]u32) -> bool {
	for &p in fm.pictures do p.used = false
	missing := -1
	for v, i in fm.views {
		if at := picture_of(fm^, v, look); at >= 0 do fm.pictures[at].used = true
		else if missing < 0 do missing = i
	}
	changed := false
	#reverse for p, i in fm.pictures do if !p.used && missing < 0 {
		delete(p.px)
		ordered_remove(&fm.pictures, i)
	}
	if missing >= 0 {
		px := film_px(fm^)
		aspect := f32(px.x) / f32(px.y)
		w, h := f32(screen.x), f32(screen.y)
		fh := min(h, w / aspect)
		fw := fh * aspect
		fovy := cpu.film_window_fovy(cpu.film_fovy(fm.style.fov, aspect, 1), h, fh)
		view := fm.views[missing]
		view.time, view.bent, view.slope = 0, false, {}
		pcam := film_camera(cpu.film_orbit(view, fovy), fovy, int(screen.x), int(screen.y), extent)
		pcam.cut, pcam.clean = look.cut, look.clean
		if draw_apart(g, vw, &fm.still, pcam, look.mode, opts) {
			if all, ok := gpu.read_texture(g, fm.still.color, screen.x, screen.y, context.temp_allocator); ok {
				tw := max(int(PICTURE_H * aspect + 0.5), 8)
				append(&fm.pictures, Picture{view, fm.style.fov, fm.style.shape, look, shrink(all, int(screen.x), {(w - fw) / 2, (h - fh) / 2, fw, fh}, tw, PICTURE_H), true})
				changed = true
			}
		}
	}
	// all side by side, in the views' order
	wanted := make([dynamic]int, context.temp_allocator)
	for v in fm.views do append(&wanted, picture_of(fm^, v, look))
	@(static) shown: [dynamic]int
	same := len(shown) == len(wanted)
	if same do for a, i in wanted do same &&= shown[i] == a
	if same && !changed do return missing >= 0
	clear(&shown)
	append(&shown, ..wanted[:])
	delete(fm.tiles.pixels)
	@(static) serial: int
	serial += 1
	n := len(fm.views)
	if n == 0 {
		fm.tiles = {serial = serial}
		return missing >= 0
	}
	COLS :: 10
	px := film_px(fm^)
	tw := max(int(PICTURE_H * f32(px.x) / f32(px.y) + 0.5), 8)
	cols, rows := min(n, COLS), (n + COLS - 1) / COLS
	all := make([][4]u8, cols * tw * rows * PICTURE_H)
	for &p in all do p = {0x2D, 0x2A, 0x72, 255} // not drawn yet
	for at, i in wanted {
		if at < 0 || len(fm.pictures[at].px) != tw * PICTURE_H do continue
		for y in 0 ..< PICTURE_H do copy(all[(i / COLS * PICTURE_H + y) * cols * tw + i % COLS * tw:][:tw], fm.pictures[at].px[y * tw:][:tw])
	}
	fm.tiles = {pixels = to_bytes(all), w = cols * tw, h = rows * PICTURE_H, cols = cols, count = n, serial = serial}
	return missing >= 0
}

@(private = "file")
to_bytes :: proc(p: [][4]u8) -> []u8 {
	return ([^]u8)(raw_data(p))[:4 * len(p)]
}

@(private = "file")
picture_of :: proc(fm: Film_Maker, v: cpu.Film_View, look: Film_Look) -> int {
	v := v
	v.time, v.bent, v.slope = 0, false, {}
	for p, i in fm.pictures do if p.view == v && p.fov == fm.style.fov && p.shape == fm.style.shape && p.look == look do return i
	return -1
}

// The part `from` of a picture `stride` wide as one w x h, each pixel the mean
// of what it covers.
@(private = "file")
shrink :: proc(all: [][4]u8, stride: int, from: [4]f32, w, h: int) -> [][4]u8 {
	out := make([][4]u8, w * h)
	rows := len(all) / stride
	for y in 0 ..< h do for x in 0 ..< w {
		x0 := clamp(int(from.x + from.z * f32(x) / f32(w)), 0, stride - 1)
		x1 := clamp(int(from.x + from.z * f32(x + 1) / f32(w)), x0 + 1, stride)
		y0 := clamp(int(from.y + from.w * f32(y) / f32(h)), 0, rows - 1)
		y1 := clamp(int(from.y + from.w * f32(y + 1) / f32(h)), y0 + 1, rows)
		sum: [3]int
		for j in y0 ..< y1 do for p in all[j * stride + x0:j * stride + x1] do sum += {int(p.r), int(p.g), int(p.b)}
		n := (x1 - x0) * (y1 - y0)
		out[y * w + x] = {u8(sum.r / n), u8(sum.g / n), u8(sum.b / n), 255}
	}
	return out
}

// The scene as `pcam` sees it into a target of its own, pcam.screen in size.
@(private = "file")
draw_apart :: proc(g: ^gpu.Device, vw: ^Viewer, t: ^render.Art_Target, pcam: cpu.Project_Camera, mode: Draw_Mode, opts: Options) -> bool {
	w, h := u32(pcam.screen.x), u32(pcam.screen.y)
	render.art_ensure(g, t, w, h)
	if !look_through(g, vw, pcam, mode, opts) do return false
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	defer wgpu.CommandEncoderRelease(enc)
	encode_scene(g, vw, enc, {mode = mode, crisp = input.crisp, view_proj = pcam.proj * pcam.view}, t.color_view, t.depth.view, w, h, nil)
	cmd := wgpu.CommandEncoderFinish(enc, nil)
	defer wgpu.CommandBufferRelease(cmd)
	wgpu.QueueSubmit(g.queue, {cmd})
	return true
}

// ---- filming

film_start :: proc(fm: ^Film_Maker, path: string) {
	film_run_end(fm)
	if film_busy(fm^) || len(fm.views) < 2 do return
	fm.playing, fm.glide = false, 1
	size := film_px(fm^)
	if why := film_out_start(&fm.out, path, size, fm.style.fps); why != "" {
		film_fail(fm, why)
		return
	}
	delete(fm.name)
	fm.name = strings.clone(path)
	fm.frame, fm.frames = 0, max(int(math.round(cpu.film_length(fm.views[:]) * f32(fm.style.fps))), 1)
	fm.began = time.tick_now()
	fm.phase = .Filming
	fmt.printfln("film: %s, %d x %d, %d frames, %d a second", path, size.x, size.y, fm.frames, fm.style.fps)
}

@(private = "file")
film_fail :: proc(fm: ^Film_Maker, why: string) {
	fmt.eprintfln("film: %s", why)
	film_say(fm, why)
	fm.phase, fm.failed = .Editing, true
}

film_stop :: proc(fm: ^Film_Maker) {
	if !film_busy(fm^) do return
	film_out_drop(&fm.out)
	fm.phase = .Editing
	film_say(fm, "Stopped. Nothing of it is kept.")
}

// Some of the film: as many frames as fit into what the window can wait, at
// least one. A closed circle's last frame is its first, & left out by the
// count: frame k is at k / fps.
film_shoot :: proc(g: ^gpu.Device, vw: ^Viewer, fm: ^Film_Maker, look: Film_Look, opts: Options, extent: f32) {
	#partial switch fm.phase {
	case .Ending:
		over, why := film_out_end(&fm.out)
		if !over do return
		if why != "" {
			film_fail(fm, why)
			return
		}
		fm.phase = .Done
		took := time.duration_seconds(time.tick_since(fm.began))
		fmt.printfln("film: written in %.1f s, %.1f frames a second", took, f64(fm.frames) / max(took, 1e-3))
		return
	case .Editing, .Done: return
	}
	size := film_px(fm^)
	t0 := time.tick_now()
	for {
		pcam := film_camera(film_pose(fm^, f32(fm.frame) / f32(fm.style.fps)), cpu.film_fovy(fm.style.fov, f32(size.x), f32(size.y)), size.x, size.y, extent)
		pcam.cut, pcam.clean = look.cut, look.clean
		errors := gpu.errors
		drawn := draw_apart(g, vw, &fm.target, pcam, look.mode, opts)
		pixels: [][4]u8
		if drawn do pixels, drawn = gpu.read_texture(g, fm.target.color, u32(size.x), u32(size.y))
		defer delete(pixels)
		if !drawn || gpu.errors != errors {
			film_out_drop(&fm.out)
			film_fail(fm, fmt.tprintf("This graphics card cannot draw %d x %d of this scene. Try a smaller film.", size.x, size.y))
			return
		}
		if !film_out_frame(&fm.out, pixels) {
			// it says why when it is asked
			fm.phase = .Ending
			film_out_close(&fm.out)
			return
		}
		fm.frame += 1
		if fm.quit && fm.frame * 10 / fm.frames != (fm.frame - 1) * 10 / fm.frames do fmt.printfln("film: %d of %d frames", fm.frame, fm.frames)
		if fm.frame >= fm.frames {
			fm.phase = .Ending
			film_out_close(&fm.out)
			return
		}
		if time.tick_since(t0) > 20 * time.Millisecond do return
	}
}

// ---- for the interface

film_shown :: proc(fm: Film_Maker, cam: cpu.Orbit, win: [2]f32) -> ui.Film {
	left := -1.0
	if fm.phase == .Filming && fm.frame > 5 {
		t := time.duration_seconds(time.tick_since(fm.began))
		if t > 2 do left = t * f64(fm.frames - fm.frame) / f64(fm.frame)
	}
	times := make([]f32, len(fm.views), context.temp_allocator)
	for v, i in fm.views do times[i] = v.time
	moved := false
	if fm.chosen >= 0 && fm.chosen < len(fm.views) && fm.glide >= 1 {
		a, b := cpu.film_view(cam, 0), fm.views[fm.chosen]
		turn := a.yaw - b.yaw
		turn -= math.TAU * math.round(turn / math.TAU)
		d := a.target - b.target
		moved = abs(turn) + abs(a.pitch - b.pitch) + abs(math.ln(a.dist / b.dist)) + (abs(d.x) + abs(d.y) + abs(d.z)) / b.dist > 2e-3
	}
	px := film_px(fm)
	return {
		times = times, at = fm.at, length = max(cpu.film_length(fm.views[:]), fm.at if fm.run.on else 0), playing = film_moving(fm), chosen = fm.chosen, moved = moved,
		from = fm.join if fm.join < len(fm.views) else -1, flying = fm.run.on, parts = fm.parts, picked = fm.picked, smooth = fm.smooth, handles = fm.handles, hint = fm.ghost,
		style = {
			length = cpu.film_length(fm.views[:]), fov = fm.style.fov, soft = fm.style.soft, shape = ui.Film_Shape(fm.style.shape), large = fm.style.lines > 1080, fast = fm.style.fps > 30,
		},
		size = px, fps = fm.style.fps, undo = len(fm.steps) > 0, frame = film_frame(fm, win, panels = true), path = fm.path, marks = fm.marks, pictures = fm.tiles,
		state = .Filming if film_busy(fm) else .Done if fm.phase == .Done else .Editing, done = fm.frame, total = fm.frames, left = left, name = filepath.base(fm.name) if fm.name != "" else "",
	}
}
