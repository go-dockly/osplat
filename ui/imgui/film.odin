package imgui_ui

// Making a film. The frame in the window's middle is just what will be in the
// picture; the card beside it has ready-made moves & what the video is to be
// like, the bar under it the views as pictures on a timeline. While it plays or
// is written, only the picture & a slim bar are left.

import "core:fmt"
import "core:math"

import "../../ui"
import im "lib"

// A move acted out by the mountain, over & over.
@(private)
film_scenery :: proc(m: ui.Film_Move) -> Scenery {
	s := STILL
	s.way = 1
	t := math.mod(f32(im.GetTime()), 4) / 3
	s.way_at = t
	switch m {
	case .Circle:
		s.way_turn = math.TAU
		s.way_from, s.way_to = {0.02, 0.72}, {0.02, 0.72}
		s.way_at = math.mod(f32(im.GetTime()), 5) / 5
	case .Rise:   s.way_turn, s.way_from, s.way_to = 1.5, {-0.42, 0.55}, {0.62, 0.66}
	case .Fly_In: s.way_turn, s.way_from, s.way_to = 1.2, {0.50, 0.98}, {-0.18, 0.40}
	case .Wander:
		s.way_turn = math.TAU * 0.92
		s.way_from, s.way_to = {-0.25, 0.80}, {0.38, 0.52}
		s.way_at = math.mod(f32(im.GetTime()), 6) / 6
	}
	return s
}

// What is not in the picture goes dark, & the camera's way lies over it.
@(private)
film_frame :: proc(f: ui.Film) {
	d := im.GetBackgroundDrawList()
	size := im.GetIO().DisplaySize
	x, y, w, h := f.frame.x, f.frame.y, f.frame.z, f.frame.w
	dark := col(0x0B0A1E, 0.62)
	im.DrawList_AddRectFilled(d, {0, 0}, {size.x, y}, dark)
	im.DrawList_AddRectFilled(d, {0, y + h}, {size.x, size.y}, dark)
	im.DrawList_AddRectFilled(d, {0, y}, {x, y + h}, dark)
	im.DrawList_AddRectFilled(d, {x + w, y}, {size.x, y + h}, dark)
	im.DrawList_AddRect(d, {x - 1, y - 1}, {x + w + 1, y + h + 1}, col(LILAC, 0.55), 2, 1)
	if f.playing || f.state != .Editing do return
	im.DrawList_PushClipRect(d, {x, y}, {x + w, y + h})
	defer im.DrawList_PopClipRect(d)
	is_gap :: proc(p: [2]f32) -> bool {return p.x != p.x || p.y != p.y || abs(p.x) > 1e5 || abs(p.y) > 1e5}
	for pass in 0 ..< 2 {
		for p, i in f.path {
			if i == 0 || is_gap(p) || is_gap(f.path[i - 1]) do continue
			q := f.path[i - 1]
			im.DrawList_AddLine(d, {q.x, q.y}, {p.x, p.y}, col(NIGHT, 0.7) if pass == 0 else col(APRICOT, 0.95), 4.5 if pass == 0 else 2)
		}
	}
	for p, i in f.marks {
		if is_gap(p) do continue
		c := im.Vec2{p.x, p.y}
		chosen := i == f.chosen
		im.DrawList_AddCircleFilled(d, c, 10, col(NIGHT, 0.85))
		im.DrawList_AddCircleFilled(d, c, 8.5, col(CORAL if chosen else VIOLET))
		n := fmt.tprint(i + 1)
		m := measure(n, strong, 12)
		im.DrawList_AddTextFontPtr(d, strong, 12, {math.round(c.x - m.x / 2), math.round(c.y - m.y / 2)}, col(INDIGO if chosen else WHITE), cstring(raw_data(n)), cstring(raw_data(n)[len(n):]))
	}
}

// ---- the card

@(private)
film_card :: proc(s: ^ui.Scene, out: ^Actions, f: ^Flow) {
	film := &s.film
	names := [ui.Film_Move]string{.Circle = "Circle", .Rise = "Rise", .Fly_In = "Fly in", .Wander = "Wander"}
	about := [ui.Film_Move]string{.Circle = "Once round what you look at", .Rise = "From low and near up to over it all", .Fly_In = "From afar and high to close by", .Wander = "Round the place like a drone"}
	a := row(f, 76, 14)
	for name, m in names {
		r := split(a, len(names), int(m), 6)
		h := hit(name, r)
		fill(r, mix(NIGHT, RAISED, h.warm), 12)
		// the one under the mouse moves, the others wait
		p := film_scenery(m)
		if !h.over do p.way_at = 0.35
		peak({r.x - 4, r.y + 4, r.w + 8, r.h - 24}, p)
		t := measure(name, body, 13.5)
		text(r.x + (r.w - t.x) / 2, r.y + r.h - 20, name, body, 13.5, mix(LILAC, WHITE, h.warm))
		if h.clicked do append(out, ui.Use_Move(m))
		explain_feature(h.over, {f.x, r.y, f.w, r.h}, .Left, ui.Use_Move(m), false, film_scenery(m), "" if len(film.times) == 0 else fmt.tprintf("%s. It takes the place of the views you have; undo brings them back.", about[m]))
	}
	p := film.style
	changed := false
	im.BeginDisabled(len(film.times) < 2)
	c, o := measured(f, "length", "Length", fmt.tprintf("%.1f s", p.length), &p.length, ui.FILM_MIN_LENGTH, max(ui.FILM_MAX_LENGTH, film.length), 1.8)
	changed |= c
	im.EndDisabled()
	c, o = measured(f, "lens", "Lens", fmt.tprintf("%.0f degrees", p.fov), &p.fov, 15, 90)
	changed |= c
	explain(o.over, {f.x, f.y - 50, f.w, 40}, .Left, "Lens", "How much fits in. To the left like a tele lens, calm and flat; to the right wide, and faster to look at.", "")
	k, over := choice("shape", row(f, 36), {"Wide 16:9", "Tall 9:16", "Square"}, int(p.shape))
	if k >= 0 do p.shape, changed = ui.Film_Shape(k), true
	b := row(f, 36)
	k, over = choice("lines", split(b, 2, 0), {"1080p", "4K"}, 1 if p.large else 0)
	if k >= 0 do p.large, changed = k == 1, true
	k, over = choice("fps", split(b, 2, 1), {"30 fps", "60 fps"}, 1 if p.fast else 0)
	if k >= 0 do p.fast, changed = k == 1, true
	t := tile("soft", row(f, 38, 12), .Clock, "Soft start and end", p.soft)
	if t.clicked do p.soft, changed = !p.soft, true
	explain(t.over, {f.x, f.y - 50, f.w, 38}, .Left, "Soft start and end", "The camera starts from a standstill and comes to rest. Off for a circle that is to run on.", "")
	if changed do append(out, p)
	im.BeginDisabled(len(film.times) < 2)
	r := row(f, 46, 2)
	if button("save", r, "Save the film", .Go, .Film) do append(out, ui.Command.Film_Save)
	explain(im.IsItemHovered(), r, .Left, "Save the film", fmt.tprintf("%d x %d, %d frames a second, as an .mp4 beside the splat. What you hid or removed is not in it.", film.size.x, film.size.y, film.fps), "")
	im.EndDisabled()
}

// ---- the bar under the picture

@(private = "file")
drag: struct {
	on:         bool,
	view:       int,
	from_x:     f32, // the mouse's
	from_time:  f32,
	per_second: f32, // points, as it was when it began
	length:     f32,
	moved:      bool,
}

@(private)
film_bar :: proc(v: ^ui.View, out: ^Actions, size: [2]f32) {
	film := &v.scene.film
	slim := film.playing || film.state != .Editing
	h := f32(64) if slim else 132 // ui.FILM_ROOM & ui.FILM_ROOM_WIDE count on them
	r := Rect{EDGE, size.y - EDGE - h, size.x - 2 * EDGE, h}
	if pane("film slim" if slim else "film", {r.x, r.y}, {r.w, r.h}, 0) {
		switch {
		case film.state == .Filming: filming(film, out, r)
		case film.state == .Done:    filmed(film, out, r)
		case slim:                   running(film, out, r)
		case:                        timeline(v, film, out, r)
		}
	}
	im.End()
}

@(private = "file")
play_button :: proc(film: ^ui.Film, out: ^Actions, cx, cy, radius: f32) {
	h := hit("play", {cx - radius, cy - radius, 2 * radius, 2 * radius})
	im.DrawList_AddCircleFilled(im.GetWindowDrawList(), {cx, cy}, radius, col(mix(VIOLET, HOVER, h.warm)))
	icon(.Pause if film.playing else .Play, cx + (0 if film.playing else 1.5), cy, radius * 0.95)
	if h.clicked do append(out, ui.Command.Film_Play)
	explain_feature(h.over, {cx - radius, cy - radius, 2 * radius, 2 * radius}, .Above, ui.Command.Film_Play, false)
}

// The line time runs along, & the playhead on it; dragged anywhere.
@(private = "file")
time_line :: proc(film: ^ui.Film, out: ^Actions, x0, x1, y, length: f32) {
	h := hit("time", {x0 - 12, y - 12, x1 - x0 + 24, 24})
	d := im.GetWindowDrawList()
	fill({x0, y - 2, x1 - x0, 4}, VIOLET, 2)
	k := (x1 - x0) / max(length, 1e-3)
	if h.held && film.length > 0 do append(out, ui.Film_Seek(clamp((im.GetMousePos().x - x0) / k, 0, film.length)))
	at := x0 + film.at * k
	fill({x0, y - 2, max(at - x0, 0), 4}, CORAL, 2)
	for t in film.times do im.DrawList_AddCircleFilled(d, {x0 + t * k, y}, 4, col(LILAC))
	if len(film.times) > 1 {
		if h.warm > 0.01 do im.DrawList_AddCircleFilled(d, {at, y}, 8 + 6 * h.warm, col(CORAL, 0.22 * h.warm))
		im.DrawList_AddCircleFilled(d, {at, y}, 8, col(CORAL))
	}
}

@(private = "file")
seconds :: proc(f: ^ui.Film) -> string {
	return fmt.tprintf("%.1f of %.1f s", f.at, f.length)
}

@(private = "file")
running :: proc(film: ^ui.Film, out: ^Actions, r: Rect) {
	play_button(film, out, r.x + 36, r.y + r.h / 2, 21)
	s := seconds(film)
	m := measure(fmt.tprintf("%.1f of %.1f s", film.length, film.length), strong, 16)
	text(r.x + r.w - 20 - m.x, r.y + r.h / 2 - 8, s, strong, 16)
	time_line(film, out, r.x + 82, r.x + r.w - 44 - m.x, r.y + r.h / 2, film.length)
}

@(private = "file")
filming :: proc(film: ^ui.Film, out: ^Actions, r: Rect) {
	icon(.Film, r.x + 34, r.y + r.h / 2, 24, APRICOT)
	x := r.x + 64
	w := r.w - 64 - 130
	share := f32(film.done) / f32(max(film.total, 1))
	text(x, r.y + 14, fit(fmt.tprintf("Filming %s", film.name), strong, 16, w * 0.5), strong, 16)
	s := fmt.tprintf("%s of %s frames", ui.thousands(film.done), ui.thousands(film.total))
	if film.left >= 0 do s = fmt.tprintf("%s, about %s left", s, ui.duration(film.left))
	if film.done >= film.total do s = "Finishing the file"
	text(x + w - measure(s, body, 16).x, r.y + 14, s, body, 16, LILAC)
	b := Rect{x, r.y + 41, w, 8}
	fill(b, NIGHT, 4)
	fill({b.x, b.y, max(b.w * share, 8), b.h}, CORAL, 4)
	if button("stop", {r.x + r.w - 110, r.y + 12, 96, 40}, "Stop", .Plain, .Square) do append(out, ui.Command.Film_Stop)
	moving = true
}

@(private = "file")
filmed :: proc(film: ^ui.Film, out: ^Actions, r: Rect) {
	im.DrawList_AddCircleFilled(im.GetWindowDrawList(), {r.x + 36, r.y + r.h / 2}, 18, col(VIOLET))
	icon(.Check, r.x + 36, r.y + r.h / 2, 20)
	w := r.w - 68 - 340
	text(r.x + 68, r.y + 11, fit(fmt.tprintf("%s is ready", film.name), display, 22, w), display, 22)
	text(r.x + 68, r.y + 37, fit(fmt.tprintf("Beside the scene's file: %d x %d, %.1f s", film.size.x, film.size.y, film.length), body, 15, w), body, 15, LILAC)
	if button("back", {r.x + r.w - 322, r.y + 11, 150, 42}, "Back to the views", .Quiet) do append(out, ui.Command.Film_Back)
	if button("watch", {r.x + r.w - 164, r.y + 11, 150, 42}, "Watch it", .Go, .Play) do append(out, ui.Command.Film_Show)
}

@(private = "file")
timeline :: proc(v: ^ui.View, film: ^ui.Film, out: ^Actions, r: Rect) {
	n := len(film.times)
	im.BeginDisabled(n < 2)
	play_button(film, out, r.x + 50, r.y + 50, 25)
	s := seconds(film)
	m := measure(s, body, 14)
	text(r.x + 50 - m.x / 2, r.y + 88, s, body, 14, LILAC)
	im.EndDisabled()

	// ---- what is done with views
	SIDE :: 178
	b := Rect{r.x + r.w - SIDE - 14, r.y + 16, SIDE, 44}
	if button("add", b, "Add this view", .Go if n < 2 else .Plain, .Plus) do append(out, ui.Command.Film_Add)
	explain_feature(im.IsItemHovered(), b, .Above, ui.Command.Film_Add, v.mac)
	Small :: struct {
		id, name, what, key: string,
		ic:                  Icon,
		a:                   ui.Command,
		possible:            bool,
	}
	few := [?]Small{
		{"replace", "Use this view instead", "The chosen view becomes what you see now.", "", .Focus, .Film_Replace, film.chosen >= 0 && film.moved},
		{"remove", "Take the chosen view out", "", "Backspace", .Trash, .Film_Remove, film.chosen >= 0},
		{"undo", "Undo", "The last change to the film.", ui.key_name("Cmd+Z", v.mac), .Undo, .Film_Undo, film.undo},
	}
	for q, i in few {
		c := split({b.x, b.y + 52, b.w, 40}, len(few), i, 6)
		im.BeginDisabled(!q.possible)
		if button(q.id, c, "", .Plain, q.ic) do append(out, q.a)
		im.EndDisabled()
		explain(im.IsItemHovered({.AllowWhenDisabled}), c, .Above, q.name, q.what, q.key)
	}

	// ---- the views as pictures, where they are in time
	PIC :: 66
	x0, x1 := r.x + 104, b.x - 18
	if n == 0 {
		w := x1 - x0
		c := Rect{x0, r.y + 16, w, r.h - 32}
		dashed(c)
		for words, i in ([]string{"Pick a move on the right for a film at once,", "or turn the scene and add the views you like: two make a film."}) {
			s = fit(words, body, 16.5, w - 24)
			text(x0 + (w - measure(s, body, 16.5).x) / 2, c.y + c.h / 2 - 22 + 25 * f32(i), s, body, 16.5, LILAC)
		}
		return
	}
	aspect := f32(film.size.x) / f32(film.size.y)
	pw := PIC * aspect
	lo, hi := x0 + pw / 2, max(x1 - pw / 2, x0 + pw / 2 + 1)
	length := max(film.length, drag.length if drag.on else 0, 0.01)
	k := (hi - lo) / length
	place :: proc(film: ^ui.Film, i: int, lo, k: f32) -> f32 {return lo + film.times[i] * k}
	released := drag.on
	for pass in 0 ..< 2 do for i in 0 ..< n {
		// the chosen one last, over its neighbours
		if (i == film.chosen) != (pass == 1) do continue
		x := place(film, i, lo, k)
		room := pw
		if i > 0 do room = min(room, 2 * (x - place(film, i - 1, lo, k)) - pw)
		if i < n - 1 do room = min(room, 2 * (place(film, i + 1, lo, k) - x) - pw)
		w := pw if i == film.chosen else clamp(room - 4, min(22, pw), pw)
		c := Rect{x - w / 2, r.y + 14, w, PIC}
		h := hit(fmt.tprintf("view %d", i), c)
		if h.held {
			released = false
			if !drag.on do drag = {true, i, im.GetMousePos().x, film.times[i], k, film.length, false}
			dx := im.GetMousePos().x - drag.from_x
			drag.moved ||= abs(dx) > 4
			if drag.moved && i > 0 {
				append(out, ui.Film_Retime{i, drag.from_time + dx / drag.per_second})
				im.SetMouseCursor(.ResizeEW)
			}
		}
		if h.clicked && !drag.moved do append(out, ui.Film_Choose(i))
		d := im.GetWindowDrawList()
		lit := i == film.chosen
		if t := film.pictures; strip.texture != 0 && i < t.count {
			across, down := f32(t.cols), f32((t.count + t.cols - 1) / t.cols)
			u, y := f32(i % t.cols) / across, f32(i / t.cols) / down
			cut := 0.5 * (1 - w / pw) / across
			im.ImDrawList_AddImageRounded(d, {_TexID = im.TextureID(strip.texture)}, {c.x, c.y}, {c.x + c.w, c.y + c.h}, {u + cut, y}, {u + 1 / across - cut, y + 1 / down}, col(WHITE, 0.86 + 0.14 * max(h.warm, 1 if lit else 0)), 7)
		} else {
			fill(c, RAISED, 7)
		}
		frame_line(c, CORAL if lit else mix(HOVER, LILAC, h.warm), 7, 1, 2.5 if lit else 1)
		// its number, as on the way in the picture
		im.DrawList_AddCircleFilled(d, {c.x + 11, c.y + 11}, 8.5, col(CORAL if lit else VIOLET))
		s = fmt.tprint(i + 1)
		m = measure(s, strong, 12)
		text(c.x + 11 - m.x / 2, c.y + 11 - m.y / 2, s, strong, 12, INDIGO if lit else WHITE)
		explain(h.over && !drag.on, c, .Above, fmt.tprintf("View %d", i + 1), fmt.tprintf("At %.1f s. Click to go there%s", film.times[i], "." if i == 0 else ", drag to change when."), "")
	}
	if released do drag = {}

	y := r.y + 98
	time_line(film, out, lo, hi, y, length)
	// a mark every second, or as many as have room
	step := f32(1)
	for q in ([]f32{1, 2, 5, 10, 20, 30, 60, 120}) {
		step = q
		if q * k > 46 do break
	}
	for t := f32(0); t <= length + 0.01; t += step {
		s = fmt.tprintf("%.0f s", t)
		m = measure(s, body, 12.5)
		text(lo + t * k - m.x / 2, y + 11, s, body, 12.5, MUTED)
	}
}

@(private = "file")
dashed :: proc(r: Rect) {
	d := im.GetWindowDrawList()
	ink := col(HOVER)
	for x := r.x; x < r.x + r.w; x += 12 do for y in ([]f32{r.y, r.y + r.h}) do im.DrawList_AddLine(d, {x, y}, {min(x + 7, r.x + r.w), y}, ink, 1.5)
	for y := r.y; y < r.y + r.h; y += 12 do for x in ([]f32{r.x, r.x + r.w}) do im.DrawList_AddLine(d, {x, y}, {x, min(y + 7, r.y + r.h)}, ink, 1.5)
}
