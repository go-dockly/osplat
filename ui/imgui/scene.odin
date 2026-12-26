package imgui_ui

// The splat on screen, and round it: on the left the tools, on the bottom how
// it is looked at, on the right saving. One tool is in hand at a time and has
// one card; there is nothing under a card. Pointing at a button says what it
// does, its key, and shows it on the mountain.

import "core:fmt"

import "../../ui"
import im "lib"

@(private)
BAR :: im.WindowFlags{.NoTitleBar, .NoResize, .NoMove, .NoCollapse, .NoSavedSettings, .NoScrollbar, .NoScrollWithMouse, .AlwaysAutoResize}

@(private)
EDGE :: 16

// A panel of ours at a corner of the screen; its padding is `pad`.
@(private)
pane :: proc(name: cstring, at: im.Vec2, size: im.Vec2, pad: f32, pivot: im.Vec2 = {}) -> bool {
	im.SetNextWindowPos(at, .Always, pivot)
	im.SetNextWindowSize(size)
	im.PushStyleVarVec2(.WindowPadding, {pad, pad})
	defer im.PopStyleVar()
	flags := BAR
	if size.x > 0 && size.y > 0 do flags -= {.AlwaysAutoResize}
	return im.Begin(name, nil, flags)
}

@(private)
scene :: proc(v: ^ui.View, out: ^Actions, size: [2]f32) {
	s := &v.scene
	// while a film runs the picture is what counts: nothing else is in the way
	running := s.tool == .Film && (s.film.playing || s.film.state != .Editing)
	if s.tool == .Film do film_frame(&s.film, out)
	if !running {
		title(v, out)
		rail(v, out)
		if s.tool != .Look do card(v, out, size)
		corner(v, out, size)
	}
	if s.tool == .Film do film_bar(v, out, size)
	else do dock(v, out, size)
	toast(v, size)
}

// ---- which scene

@(private = "file")
title :: proc(v: ^ui.View, out: ^Actions) {
	s := &v.scene
	name := fit(s.name, display, 22, 300)
	counts := ""
	if s.splats > 0 && s.show != .Mesh do counts = fmt.tprintf("%s splats", ui.splat_count(s.splats))
	else do counts = fmt.tprintf("%s triangles", ui.splat_count(s.triangles))
	if s.fps > 0 do counts = fmt.tprintf("%s, %d fps", counts, s.fps)
	w := 56 + max(measure(name, display, 22).x, measure(counts, body, 14.5).x) + 18
	if pane("title", {EDGE, EDGE}, {w, 54}, 0) {
		r := Rect{EDGE, EDGE, w, 54}
		h := hit("home", r)
		if h.warm > 0.01 do fill(r, RAISED, 16, h.warm)
		peak({r.x + 6, r.y + 5, 44, 44}, STILL)
		text(r.x + 54, r.y + 7, name, display, 22)
		text(r.x + 54, r.y + 31, counts, body, 14.5, MUTED)
		if h.clicked do append(out, ui.Command.Start_Over)
		explain(h.over, r, .Below, "Start screen", "Make another splat or open one. This one stays as it is.", "")
	}
	im.End()
}

// ---- the tools

@(private = "file")
RAIL_W :: 84

@(private = "file")
rail :: proc(v: ^ui.View, out: ^Actions) {
	s := &v.scene
	Entry :: struct {
		tool:  ui.Tool,
		name:  string,
		ic:    Icon,
		shown: Scenery,
	}
	haze, remove, trim, coverage := STILL, STILL, STILL, STILL
	film := film_scenery(.Rise)
	haze.dropped = 1
	remove.floaters, remove.pick = 0.8, 1
	trim.crop = 0.85
	coverage.paths, coverage.shots, coverage.hole = 1, 20, 1
	all := [?]Entry{
		{.Haze, "Haze", .Cloud_Fog, haze}, {.Remove, "Remove", .Eraser, remove}, {.Trim, "Trim", .Crop, trim}, {.Coverage, "Coverage", .Scan_Eye, coverage}, {.Film, "Film", .Film, film},
	}
	entries := all[:]
	if s.splats == 0 do entries = all[len(all) - 1:] // a mesh alone can only be filmed
	H :: 66
	if pane("rail", {EDGE, 86}, {RAIL_W, f32(12 + len(entries) * H)}, 0) {
		for e, i in entries {
			r := Rect{EDGE + 6, 86 + 6 + f32(i) * H, RAIL_W - 12, H}
			possible := e.tool != .Remove && e.tool != .Coverage || e.tool == .Remove && s.erase.possible || e.tool == .Coverage && s.spot.possible
			chosen := s.tool == e.tool
			im.BeginDisabled(!possible)
			h := hit(e.name, r)
			lit := ease(cat(e.name, "lit"), 1 if chosen else 0, 16)
			fill({r.x, r.y + 2, r.w, r.h - 4}, mix(RAISED, VIOLET, lit), 11, max(h.warm, lit))
			icon(e.ic, r.x + r.w / 2, r.y + 24, 23, mix(LILAC, WHITE, max(h.warm, lit)))
			m := measure(e.name, body, 14)
			text(r.x + (r.w - m.x) / 2, r.y + 41, e.name, body, 14, mix(LILAC, WHITE, max(h.warm, lit)))
			// what is hidden already
			busy := e.tool == .Haze && s.haze.hidden || e.tool == .Trim && s.cut.applied || e.tool == .Remove && s.erase.deleted > 0
			if busy do im.DrawList_AddCircleFilled(im.GetWindowDrawList(), {r.x + r.w - 13, r.y + 14}, 4, col(CORAL))
			im.EndDisabled()
			if h.clicked do append(out, ui.Set_Tool.Look if chosen else ui.Set_Tool(e.tool))
			why := ""
			if !possible {
				why = "Not for splats just trained: save them and open the file." if e.tool == .Remove else "Needs the photos: open the splat that lies in its folder of videos."
			}
			explain_feature(im.IsItemHovered({.AllowWhenDisabled}) && !chosen, r, .Right, ui.Set_Tool(e.tool), v.mac, e.shown, why)
		}
	}
	im.End()
}

// ---- the tool in hand

@(private = "file")
card :: proc(v: ^ui.View, out: ^Actions, size: [2]f32) {
	s := &v.scene
	film := s.tool == .Film
	W := f32(300) if film else 316 // ui.FILM_ROOM counts on it
	right := s.tool == .Save || film
	at := im.Vec2{size.x - EDGE - W, 86} if right else im.Vec2{EDGE + RAIL_W + 10, 86}
	im.SetNextWindowSizeConstraints({W, 0}, {W, max(size.y - 86 - (ui.FILM_ROOM.w if film else 100), 160)})
	im.SetNextWindowPos(at)
	// as wide as it is: a slider's ends reach over the column, & ImGui would
	// let the whole card be pushed sideways for them
	im.SetNextWindowContentSize({W - 40, 0})
	flags := BAR - {.NoScrollbar, .NoScrollWithMouse}
	im.PushStyleVarVec2(.WindowPadding, {20, 18})
	// a card of its own for each tool, or one would open at another's height
	open := im.Begin(cid(fmt.tprintf("card %v", s.tool)), nil, flags)
	im.PopStyleVar()
	if open {
		f := flow_here()
		f.w = W - 40
		g, _ := ui.feature_of(ui.Set_Tool(s.tool))
		text(f.x, f.y, g.name, display, 25)
		x := Rect{f.x + f.w - 26, f.y - 2, 32, 32}
		h := hit("close", x)
		fill(x, RAISED, 16, h.warm)
		icon(.X, x.x + 16, x.y + 16, 18, mix(LILAC, WHITE, h.warm))
		if h.clicked do append(out, ui.Set_Tool.Look)
		f.y += 40
		#partial switch s.tool {
		case .Haze:     haze(s.haze, out, &f)
		case .Remove:   remove(s.erase, out, &f)
		case .Trim:     trim(s, v.mac, out, &f)
		case .Coverage: coverage(s.spot, out, &f)
		case .Film:     film_card(s, out, &f)
		case .Save:     saving(s, out, &f)
		}
		flow_end(f, -6)
	}
	im.End()
}

@(private = "file")
haze :: proc(h: ui.Haze, out: ^Actions, f: ^Flow) {
	h := h
	t := tile("hide", row(f, 46, 14), .Cloud_Fog, "Hide haze and sky", h.hidden)
	changed := t.clicked
	if t.clicked do h.hidden = !h.hidden
	im.BeginDisabled(!h.hidden)
	c, o := measured(f, "largest", "Biggest splat", fmt.tprintf("%.2f m", h.largest), &h.largest, h.largest_max / 40, h.largest_max, 2.5)
	changed |= c
	explain(o.over, {f.x, f.y - 50, f.w, 40}, .Right, "Biggest splat", "The blobs that stand in for sky are far larger than anything real. To the left hides more; too far and the lawn goes too.", "")
	c, o = measured(f, "highest", "Highest", fmt.tprintf("%.1f m", h.highest) if h.highest < h.highest_max else "Any height", &h.highest, 0, h.highest_max)
	changed |= c
	explain(o.over, {f.x, f.y - 50, f.w, 40}, .Right, "Highest", "Hides whatever is higher over the ground. Stop just above the roof and the trees.", "")
	faint := 100 * h.faintest
	c, o = measured(f, "faintest", "Faintest", fmt.tprintf("%.0f%%", faint), &faint, 0, 60)
	if c do h.faintest, changed = faint / 100, true
	explain(o.over, {f.x, f.y - 50, f.w, 40}, .Right, "Faintest", "Hides splats that are more see-through than this. To the right hides more.", "")
	im.EndDisabled()
	if changed do append(out, ui.Set_Haze{h.hidden, h.faintest, h.largest, h.highest})
	say(f, "Nothing is deleted: move the sliders and watch the scene.", body, 15, MUTED, 4)
}

@(private = "file")
remove :: proc(e: ui.Erase, out: ^Actions, f: ^Flow) {
	if e.selected == 0 {
		say(f, "Click on what should go. If the wall behind it lights up instead, click again on the same spot.", body, 16, LILAC, 12)
	} else {
		say(f, fmt.tprintf("%s splats lit up", ui.splat_count(e.selected)), strong, 17, WHITE, 4)
		say(f, "Shift adds, Alt takes away.", body, 15, LILAC, 12)
	}
	notice(f, e.note, 12)
	alike, far := e.alike, e.far
	changed, o := measured(f, "alike", "How alike in colour", fmt.tprintf("%.0f%%", alike), &alike, e.alike_min, 99)
	explain(o.over, {f.x, f.y - 50, f.w, 40}, .Right, "How alike in colour", "A click takes what hangs together and looks alike. To the left takes more.", "")
	c, p := measured(f, "far", "How far it reaches", fmt.tprintf("%.2f m", far), &far, e.far_max / 500, e.far_max, 2.5)
	explain(p.over, {f.x, f.y - 50, f.w, 40}, .Right, "How far it reaches", "From where you clicked. To the right takes more.", "")
	if changed || c do append(out, ui.Set_Erase{alike, far})
	if e.sky {
		if button("sky", row(f, 42), "Select all before the sky", .Plain, .Sun) do append(out, ui.Command.Erase_Sky)
	} else if e.photos {
		if button("find", row(f, 42), "Find what hangs in the sky", .Plain, .Sun) do append(out, ui.Command.Find_Sky)
		r := Rect{f.x, f.y - 50, f.w, 42}
		explain_feature(im.IsItemHovered(), r, .Right, ui.Command.Find_Sky, false, Scenery{progress = 1, splats = 1, share = 1, floaters = 0.9})
	}
	b := row(f, 46, 4)
	im.BeginDisabled(!e.undo)
	if button("undo", {b.x, b.y, 104, b.h}, "Undo", .Plain, .Undo) do append(out, ui.Command.Erase_Undo)
	im.EndDisabled()
	im.BeginDisabled(e.selected == 0)
	if button("delete", {b.x + 112, b.y, b.w - 112, b.h}, "Delete", .Go, .Trash) do append(out, ui.Command.Erase_Delete)
	im.EndDisabled()
}

@(private = "file")
trim :: proc(s: ^ui.Scene, mac: bool, out: ^Actions, f: ^Flow) {
	c := s.cut
	if c.applied && !c.drawing {
		say(f, "What was outside is hidden, from every side.", body, 16, LILAC, 14)
		b := row(f, 44, 4)
		if button("change", split(b, 2, 0), "Change it", .Plain) do append(out, ui.Command.Cut_Draw)
		if button("clear", split(b, 2, 1), "Undo it", .Plain, .Undo) do append(out, ui.Command.Cut_Clear)
		return
	}
	k, _ := choice("shape", row(f, 38, 12), {"Ellipse", "Rectangle"}, 0 if c.ellipse else 1)
	if k >= 0 do append(out, ui.Command.Cut_Shape)
	if !c.drawn {
		say(f, "Drag on the ground, round what to keep. Then drag inside to move it, or its outline to resize it.", body, 16, LILAC, 4)
		return
	}
	say(f, fmt.tprintf("%.1f x %.1f m", c.size.x, c.size.y), strong, 17, WHITE, 4)
	say(f, "What goes is pale. Hold Cmd and drag for a look from the side." if mac else "What goes is pale. Hold Ctrl and drag for a look from the side.", body, 15, LILAC, 10)
	bottom, top := c.bottom, c.top
	reach := max(c.size.x, c.size.y, 4)
	a, _ := measured(f, "top", "Top", fmt.tprintf("%.2f m", top), &top, min(bottom, top), max(top, bottom + reach))
	b, _ := measured(f, "bottom", "Bottom", fmt.tprintf("%.2f m", bottom), &bottom, min(bottom, top - reach), max(top, bottom))
	if a || b do append(out, ui.Set_Cut_Heights{bottom, top})
	if t := tile("whole", row(f, 44, 12), .Circle_Dot, "Only whole splats", c.whole); true {
		if t.clicked do append(out, ui.Command.Cut_Whole)
		explain(t.over, {f.x, f.y - 56, f.w, 44}, .Right, "Only whole splats", "Also hides the splats that reach out over the edge, for a clean rim.", "")
	}
	d := row(f, 46, 4)
	if button("clear", {d.x, d.y, 96, d.h}, "Clear", .Plain) do append(out, ui.Command.Cut_Clear)
	im.BeginDisabled(c.current)
	if button("apply", {d.x + 104, d.y, d.w - 104, d.h}, "Hide the outside", .Go) do append(out, ui.Command.Cut_Apply)
	im.EndDisabled()
}

@(private = "file")
coverage :: proc(s: ui.Spot, out: ^Actions, f: ^Flow) {
	if s.note == "" {
		say(f, "Click on a hole or a hazy spot. You will hear how many photos show it, and whether filming it again would help.", body, 16, LILAC, 4)
		return
	}
	say(f, s.note, body, 17, WHITE, 12)
	if t := s.photos; t.count > 0 && photos.texture != 0 {
		// green: it shows the spot; red: something is in the way
		COLS :: 3
		rows := (t.count + COLS - 1) / COLS
		side := (f.w - 2 * 6) / COLS
		all := row(f, f32(rows) * (side + 6) - 6, 12)
		h := hit("photos", all)
		across, down := t.cols, (t.count + t.cols - 1) / t.cols
		for i in 0 ..< t.count {
			x, y := all.x + f32(i % COLS) * (side + 6), all.y + f32(i / COLS) * (side + 6)
			u, v := f32(i % across) / f32(across), f32(i / across) / f32(down)
			im.ImDrawList_AddImageRounded(im.GetWindowDrawList(), {_TexID = im.TextureID(photos.texture)}, {x, y}, {x + side, y + side}, {u, v}, {u + 1 / f32(across), v + 1 / f32(down)}, col(WHITE, 0.88 + 0.12 * h.warm), 8)
		}
		if h.clicked do append(out, ui.Command.Open_Photos)
		explain(h.over, all, .Right, "The spot in the photos", "Green shows it, red has something in the way. Click to see them large.", "")
	}
	say(f, "Click a good wall as well, to compare.", body, 15, MUTED, 4)
}

@(private = "file")
saving :: proc(s: ^ui.Scene, out: ^Actions, f: ^Flow) {
	line :: proc(f: ^Flow, on: bool, name, value: string) {
		icon(.Check if on else .Circle, f.x + 9, f.y + 9, 16, APRICOT if on else MUTED, 1 if on else 0.6)
		text(f.x + 28, f.y, name, body, 16, WHITE if on else MUTED)
		m := measure(value, body, 15)
		text(f.x + f.w - m.x, f.y + 1, value, body, 15, LILAC if on else MUTED)
		f.y += 26
	}
	line(f, s.haze.hidden, "Without the haze", "" if s.haze.hidden else "not hidden")
	line(f, s.erase.deleted > 0, "Without what you removed", ui.splat_count(s.erase.deleted) if s.erase.deleted > 0 else "none")
	line(f, s.cut.applied, "Trimmed", "" if s.cut.applied else "not trimmed")
	f.y += 10
	percent := 100 * s.keep
	c, o := measured(f, "keep", "Keep the most important", fmt.tprintf("%.0f%%", percent), &percent, 5, 100)
	if c do append(out, ui.Set_Keep(percent / 100))
	thin := STILL
	thin.share = s.keep
	explain(o.over && !o.held, {f.x, f.y - 50, f.w, 40}, .Left, "Keep the most important", "Drops the faint and tiny splats first. Fewer draw faster and make a smaller file, but detail goes too: look at the copy before you use it.", "", thin)
	im.BeginDisabled(!s.savable)
	if button("save", row(f, 48, 12), "Save a copy", .Go, .Download) do append(out, ui.Command.Save)
	im.EndDisabled()
	say(f, "Beside the original, which stays as it is. It is thinned as it is saved: the screen still shows all." if s.keep < 1 else "Beside the original, which stays as it is." if s.savable else "Nothing is hidden or thinned yet, so a copy would be the same file.", body, 15, MUTED, 4)
}

// ---- how it is looked at

@(private = "file")
dock :: proc(v: ^ui.View, out: ^Actions, size: [2]f32) {
	s := &v.scene
	Entry :: struct {
		command: ui.Command,
		name:    string,
		ic:      Icon,
		on, off: bool, // off: it cannot be had now
		shown:   Scenery,
	}
	fly, above, sheen, grid, reset := STILL, STILL, STILL, STILL, STILL
	fly.paths, fly.shots = 1, 1
	fly.yaw = f32(im.GetTime()) * 0.6
	above.pitch = 1
	sheen.sheen = 1
	grid.grid = 1
	entries := [?]Entry{
		{.Tour, "Pause" if s.touring else "Fly", .Pause if s.touring else .Play, s.touring, false, fly},
		{.Camera, "Above", .Map, s.above, false, above},
		{.Colour, "Sheen", .Sparkles, s.colour && s.has_colour && s.show == .Splats && !s.above, !s.has_colour || s.above || s.show != .Splats, sheen},
		{.Grid, fmt.tprintf("%v m", s.grid_step) if s.grid else "Grid", .Grid, s.grid, false, grid},
		{.Reset_View, "Reset", .Focus, false, false, reset},
	}
	VIEW_W :: 80
	views := [ui.Show]bool{.Splats = s.splats > 0, .Points = s.splats > 0, .Mesh = s.triangles > 0}
	names := [ui.Show]string{.Splats = "Splat", .Points = "Points", .Mesh = "Mesh"}
	W :: 62
	n := 0
	for has in views do if has do n += 1
	wide := f32(n * VIEW_W + 6) if n > 1 else 0
	w := 8 + wide + (12 if wide > 0 else 0) + f32(len(entries) * W) + 8
	r := Rect{(size.x - w) / 2, size.y - EDGE - 62, w, 62}
	if pane("dock", {r.x, r.y}, {w, 62}, 0) {
		x := r.x + 8
		if n > 1 {
			labels := make([dynamic]string, context.temp_allocator)
			which := make([dynamic]ui.Show, context.temp_allocator)
			now := 0
			for has, k in views do if has {
				if k == s.show do now = len(labels)
				append(&labels, names[k])
				append(&which, k)
			}
			k, over := choice("show", {x, r.y + 12, wide, 38}, labels[:], now)
			if k >= 0 do append(out, ui.Set_Show(which[k]))
			if over >= 0 {
				p := STILL
				#partial switch which[over] {
				case .Points: p.splats, p.dots = 0, 1
				case .Mesh:   p.splats, p.mesh = 0, 1
				}
				explain_feature(true, {x + 3 + f32(over) * VIEW_W, r.y, VIEW_W, 62}, .Above, ui.Set_Show(which[over]), v.mac, p)
			}
			x += wide + 12
		}
		for e in entries {
			b := Rect{x, r.y + 5, W, 52}
			im.BeginDisabled(e.off)
			h := hit(fmt.tprint(e.command), b)
			lit := ease(cat("lit", fmt.tprint(e.command)), 1 if e.on else 0, 16)
			fill({b.x + 2, b.y, b.w - 4, b.h}, mix(RAISED, VIOLET, lit), 11, max(h.warm, lit))
			icon(e.ic, b.x + b.w / 2, b.y + 19, 20, mix(LILAC, WHITE, max(h.warm, lit)))
			m := measure(e.name, body, 13.5)
			text(b.x + (b.w - m.x) / 2, b.y + 33, e.name, body, 13.5, mix(LILAC, WHITE, max(h.warm, lit)))
			im.EndDisabled()
			if h.clicked do append(out, e.command)
			why := ""
			if e.off do why = "This file has plain colours only." if !s.has_colour else "Only in the splat, and not from above: elsewhere the colours are plain."
			explain_feature(im.IsItemHovered({.AllowWhenDisabled}), b, .Above, e.command, v.mac, e.shown, why)
			x += W
		}
	}
	im.End()
}

// ---- the rest: anything by name, and saving

@(private = "file")
corner :: proc(v: ^ui.View, out: ^Actions, size: [2]f32) {
	s := &v.scene
	saves := s.splats > 0
	w := f32(10 + 214) + (118 if saves else 0) + 10
	r := Rect{size.x - EDGE - w, EDGE, w, 54}
	if pane("corner", {r.x, r.y}, {w, 54}, 0) {
		search_pill({r.x + 8, r.y + 8, 214, 38}, v, out)
		if saves {
			b := Rect{r.x + 230, r.y + 8, 106, 38}
			if button("save", b, "Save", .Go if s.savable else .Plain, .Download) do append(out, ui.Set_Tool.Look if s.tool == .Save else ui.Set_Tool.Save)
			explain_feature(im.IsItemHovered() && s.tool != .Save, b, .Below, ui.Set_Tool.Save, v.mac)
		}
	}
	im.End()
}

// What just happened, or what a click will do now.
@(private = "file")
toast :: proc(v: ^ui.View, size: [2]f32) {
	s := &v.scene
	words := v.notice
	hint := words == ""
	if hint do #partial switch s.tool {
	case .Remove:   words = "Click a floater. Dragging still turns the scene."
	case .Coverage: words = "Click the spot in question. Dragging still turns the scene."
	case .Film:     if len(s.film.times) == 0 do words = "Turn the scene to a view you like. The right button moves it."
	case .Trim:     if s.cut.drawing do words = "Drag on the ground to draw. Hold Cmd and drag to tilt and turn." if v.mac else "Drag on the ground to draw. Hold Ctrl and drag to tilt and turn."
	}
	if words == "" do return
	room := size.x - 2 * (EDGE + 360)
	words = fit(words, body, 16, max(room, 260) - 36)
	m := measure(words, body, 16)
	w := m.x + 36
	im.SetNextWindowPos({size.x / 2, EDGE + 27}, .Always, {0.5, 0.5})
	im.SetNextWindowSize({w, 40})
	im.PushStyleVarVec2(.WindowPadding, {0, 0})
	im.PushStyleVar(.WindowRounding, 20)
	if im.Begin("toast", nil, BAR - {.AlwaysAutoResize} + {.NoMouseInputs, .NoFocusOnAppearing}) {
		if !hint do fill({size.x / 2 - w / 2, EDGE + 7, w, 40}, APRICOT, 20)
		text(size.x / 2 - m.x / 2, EDGE + 18, words, body if hint else strong, 16, LILAC if hint else INDIGO)
	}
	im.End()
	im.PopStyleVar(2)
}
