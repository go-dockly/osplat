package imgui_ui

// Before there is anything: drop a flight, set how it is made, go. Every
// setting `make` has is on this one page, and whichever is under the mouse is
// acted out by the mountain and said in words under it.

import "core:fmt"
import "core:math"

import "../../ui"
import im "lib"

@(private)
WHOLE :: im.WindowFlags{.NoTitleBar, .NoResize, .NoMove, .NoCollapse, .NoSavedSettings, .NoScrollbar, .NoScrollWithMouse, .NoBringToFrontOnFocus, .NoBackground}

// What the mountain is about.
@(private = "file")
Topic :: enum {
	Plan, Steps, Clips, Rate, Exposure, Poses, Sky, All_Photos, Mesh, Crop, Splats, Sharp, Capture, Redo, More,
}

@(private = "file")
stage: struct {
	now:   Scenery,
	begun: bool,
	birth: f64,
	turn:  f32, // by hand
	topic: Topic,
	typed: [512]u8, // more flags
}

@(private = "file")
SHOTS := [ui.Rate]f32{.Two = 16, .Four = 32, .Eight = 64}

@(private)
screens :: proc(v: ^ui.View, out: ^Actions, size: [2]f32) {
	switch v.screen {
	case .Start:   start(v, out, size)
	case .Working: work(v, out, size)
	case .Scene:   scene(v, out, size)
	}
	if v.palette do palette(v, out, size)
	else do palette_closed()
}

// A window over all of ours, for the screens without a scene.
@(private)
whole :: proc(name: cstring, size: [2]f32) -> bool {
	im.SetNextWindowPos({0, 0})
	im.SetNextWindowSize({size.x, size.y})
	im.PushStyleVarVec2(.WindowPadding, {0, 0})
	im.PushStyleVar(.WindowBorderSize, 0)
	defer im.PopStyleVar(2)
	open := im.Begin(name, nil, WHOLE)
	fill({0, 0, size.x, size.y}, INDIGO, 0)
	return open
}

// The name and the way to everything, the same on every screen.
@(private)
masthead :: proc(v: ^ui.View, out: ^Actions, size: [2]f32) {
	peak({MARGIN - 6, 14, 44, 44}, STILL)
	text(MARGIN + 44, 22, "Splatterhorn", display, 26)
	search_pill({size.x - MARGIN - 236, 18, 236, 38}, v, out)
}

@(private)
search_pill :: proc(r: Rect, v: ^ui.View, out: ^Actions) {
	h := hit("search", r)
	fill(r, mix(NIGHT, RAISED, h.warm), r.h / 2)
	icon(.Search, r.x + 21, r.y + r.h / 2, 16, LILAC)
	text(r.x + 38, r.y + (r.h - 15.5) / 2, "Find anything", body, 15.5, LILAC)
	key_cap(r.x + r.w - 10, r.y + r.h / 2, "Cmd K" if v.mac else "Ctrl K")
	if h.clicked do append(out, ui.Command.Palette)
}

@(private)
MARGIN :: 48

@(private = "file")
start :: proc(v: ^ui.View, out: ^Actions, size: [2]f32) {
	defer im.End()
	if !whole("start", size) do return
	s := &v.start
	if !stage.begun {
		stage.begun, stage.birth = true, im.GetTime()
		stage.now = STILL
		stage.now.progress = 0
		stage.now.yaw = -0.7
	}
	masthead(v, out, size)

	left := clamp(size.x * 0.48, 500, 640)
	if s.input == "" {
		stage.topic = .Plan
		welcome(v, out, {MARGIN, 72, left - MARGIN, size.y - 72})
	} else {
		settings(v, out, {MARGIN, 76, left, size.y - 76 - 20})
		left += MARGIN * 1.2
	}

	// the mountain: trains once when the window opens, turns under the mouse
	right := Rect{left, 72, size.x - left - 12, size.y - 72}
	words := f32(0) if s.input == "" else 118
	held := hit("mountain", {right.x, right.y, right.w, right.h - words})
	if held.held do stage.turn += im.GetIO().MouseDelta.x / max(right.w, 1) * math.PI * 1.4
	to, title, line := acted(s)
	to.yaw += stage.turn
	if t := im.GetTime() - stage.birth; t < 2.6 && s.input == "" {
		k := f32(t / 2.6)
		stage.now.progress = 1 - math.pow(1 - k, 1.6)
		stage.now.yaw = to.yaw - 0.7 * math.pow(1 - k, 3)
		moving = true
	} else {
		scenery_ease(&stage.now, to, 7 if !held.held else 30)
	}
	if to.sheen > 0 do moving = true
	peak({right.x, right.y, right.w, right.h - words}, stage.now)
	if words > 0 {
		w := min(right.w - 40, 440)
		x := right.x + (right.w - w) / 2
		y := right.y + right.h - words - 8
		m := measure(title, display, 25)
		text(x + (w - m.x) / 2, y, title, display, 25)
		centred(x, y + 36, w, line, 16.5, LILAC)
	}
}

// Wrapped by hand, for ImGui sets everything flush left.
@(private)
centred :: proc(x, y, w: f32, s: string, size: f32, rgb: u32) {
	rest, y := s, y
	for rest != "" {
		end := len(rest)
		if measure(rest, body, size).x > w {
			end = 0
			for c, i in rest do if c == ' ' {
				if measure(rest[:i], body, size).x > w do break
				end = i
			}
			if end == 0 do end = len(rest)
		}
		m := measure(rest[:end], body, size)
		text(x + (w - m.x) / 2, y, rest[:end], body, size, rgb)
		y += size * 1.4
		rest = rest[end:]
		for rest != "" && rest[0] == ' ' do rest = rest[1:]
	}
}

@(private = "file")
welcome :: proc(v: ^ui.View, out: ^Actions, r: Rect) {
	s := &v.start
	recent := min(len(s.recent), 4)
	big := f32(58) if r.w > 540 else 46 // on one line
	if measure("Drop a drone video here", display, big).x > r.w do big *= (r.w - 2) / measure("Drop a drone video here", display, big).x
	words := measure("Drop a drone video here", display, big, r.w).y
	about := "Or a folder with every video of the place. It becomes a scene to fly through and a mesh for games, on this computer."
	need := words + 18 + measure(about, body, 19, r.w - 30).y + 28 + 50 + (56 + f32(recent) * 46 if recent > 0 else 66)
	f := Flow{r.x, r.y + max((r.h - need) / 2 - 24, 8), r.w}
	say(&f, "Drop a drone video here", display, big, WHITE, 18)
	f.w = r.w - 30
	say(&f, about, body, 19, LILAC, 28)
	f.w = r.w
	im.BeginDisabled(s.busy)
	b := row(&f, 50, 20)
	if button("folder", {b.x, b.y, 206, 50}, "Choose a folder", .Go, .Folder_Open) do append(out, ui.Command.Choose_Folder)
	if button("video", {b.x + 218, b.y, 186, 50}, "Choose a video", .Plain, .Film) do append(out, ui.Command.Choose_Video)
	im.EndDisabled()
	notice(&f, v.notice)
	im.BeginDisabled(s.busy)
	defer im.EndDisabled()
	if recent == 0 {
		if button("splat", {f.x - 16, f.y, 224, 40}, "Open a finished splat", .Quiet, .Box) do append(out, ui.Command.Choose_Splat)
		return
	}
	f.y += 14
	text(f.x, f.y + 8, "Opened before", strong, 16, LILAC)
	if button("splat", {f.x + f.w - 210, f.y - 3, 210, 38}, "Open another splat", .Quiet, .Box) do append(out, ui.Command.Choose_Splat)
	f.y += 42
	for q, i in s.recent[:recent] {
		c := Rect{f.x - 12, f.y, f.w + 12, 44}
		h := hit(fmt.tprintf("recent %d", i), c)
		fill(c, RAISED, 12, 0.35 + 0.65 * h.warm)
		icon(.Mountain, c.x + 24, c.y + 22, 19, APRICOT)
		when_ := measure(q.when_, body, 14.5)
		name := fit(q.name, strong, 16, c.w * 0.5)
		text(c.x + 46, c.y + 14, name, strong, 16)
		at := c.x + 46 + measure(name, strong, 16).x + 12
		text(at, c.y + 15, fit(q.place, body, 14.5, c.x + c.w - when_.x - 26 - at), body, 14.5, MUTED)
		text(c.x + c.w - when_.x - 14, c.y + 15, q.when_, body, 14.5, LILAC)
		if h.clicked do append(out, ui.Open_Recent(i))
		f.y += 46
	}
}

// ---- how it is made

@(private = "file")
LABEL :: 132

@(private = "file")
settings :: proc(v: ^ui.View, out: ^Actions, r: Rect) {
	s := &v.start
	GO :: 52 + 14 + 22 + 8
	im.BeginDisabled(s.busy)
	defer im.EndDisabled()

	im.SetCursorScreenPos({r.x, r.y})
	if im.BeginChild("settings", {r.w + 14, r.h - GO - 8}, {}, {}) {
		f := flow_here()
		f.w = r.w
		name := fit(s.name, display, 36, f.w - 210)
		text(f.x, f.y, name, display, 36)
		text(f.x + measure(name, display, 36).x + 14, f.y + 16, "1 video" if s.videos == 1 else fmt.tprintf("%d videos", s.videos), body, 16, MUTED)
		if button("other", {f.x + f.w - 92, f.y + 4, 92, 34}, "Change", .Quiet) do append(out, ui.Command.Clear_Input)
		f.y += 48
		notice(&f, v.notice, 12)

		p := s.setup
		topic := Maybe(Topic){}
		see :: proc(topic: ^Maybe(Topic), over: bool, t: Topic) {if over do topic^ = t}
		label :: proc(r: Rect, s: string) {text(r.x, r.y + (r.h - 15.5) / 2, s, strong, 15.5, LILAC)}
		rest :: proc(r: Rect) -> Rect {return {r.x + LABEL, r.y, r.w - LABEL, r.h}}
		changed := false

		// ---- how long
		im.BeginDisabled(s.capture != "") // a capture trained on has steps of its own
		a := row(&f, 35, 0)
		label(a, "Training")
		quick := p.steps == ui.QUICK_STEPS
		if k, over := choice("quality", rest(a), {"Quick look", "Full quality"}, 0 if quick else (1 if p.steps == ui.FULL_STEPS else -1)); true {
			if k >= 0 do p.steps, changed = ui.QUICK_STEPS if k == 0 else ui.FULL_STEPS, true
			see(&topic, over >= 0, .Steps)
		}
		a = rest(row(&f, 30, 4))
		reads := fmt.tprintf("%s steps", ui.thousands(p.steps) if s.capture == "" else "5,000")
		m := measure(ui.thousands(ui.MAX_STEPS), strong, 15.5).x + measure(" steps", strong, 15.5).x
		steps := f32(p.steps)
		moved, h := slider("steps", {a.x - 6, a.y, a.w - m - 8, a.h}, &steps, ui.MIN_STEPS, ui.MAX_STEPS)
		if moved do p.steps, changed = int(math.round(steps / 500)) * 500, true
		see(&topic, h.over || h.held, .Steps)
		text(a.x + a.w - measure(reads, strong, 15.5).x, a.y + 7, reads, strong, 15.5)
		im.EndDisabled()

		// ---- the footage
		a = row(&f, 35, 6)
		label(a, "The videos")
		k, over := choice("clips", rest(a), {"One pass", "Places come back", "Hard to join"}, int(p.clips))
		if k >= 0 do p.clips, changed = ui.Clips(k), true
		see(&topic, over >= 0, .Clips)
		a = row(&f, 35, 12)
		label(a, "Frames a second")
		k, over = choice("rate", rest(a), {"2", "4", "8"}, int(p.rate))
		if k >= 0 do p.rate, changed = ui.Rate(k), true
		see(&topic, over >= 0, .Rate)

		// ---- what mends the footage
		flip :: proc(r: Rect, id: string, ic: Icon, o: ui.Option, p: ui.Setup, out: ^Actions, topic: ^Maybe(Topic), t: Topic) {
			g, _ := ui.feature_of(ui.Flip(o))
			h := tile(id, r, ic, g.name, o in p.on)
			if h.clicked do append(out, ui.Flip(o))
			see(topic, h.over, t)
		}
		a = row(&f, 38, 6)
		flip(split(a, 2, 0), "exposure", .Cloud_Sun, .Exposure, p, out, &topic, .Exposure)
		flip(split(a, 2, 1), "poses", .Focus, .Poses, p, out, &topic, .Poses)
		a = row(&f, 38, 6)
		flip(split(a, 2, 0), "sky", .Sun, .Sky, p, out, &topic, .Sky)
		flip(split(a, 2, 1), "all", .Images, .All_Photos, p, out, &topic, .All_Photos)
		a = row(&f, 38, 12)
		flip(split(a, 2, 0), "mesh", .Triangle, .Mesh, p, out, &topic, .Mesh)
		if t := tile("sharp", split(a, 2, 1), .Scan_Eye, "Larger photos", p.sharp); true {
			if t.clicked do p.sharp, changed = !p.sharp, true
			see(&topic, t.over, .Sharp)
		}

		// ---- what is kept
		a = row(&f, 35, 0 if p.crop == .Radius else 4)
		label(a, "Keep")
		k, over = choice("crop", rest(a), {"What was circled", "A radius", "Everything"}, int(p.crop))
		if k >= 0 do p.crop, changed = ui.Crop(k), true
		see(&topic, over >= 0, .Crop)
		if p.crop == .Radius {
			a = rest(row(&f, 30, 0))
			moved, h = slider("radius", {a.x - 6, a.y, a.w - m - 8, a.h}, &p.radius, 2, 300, 2.2)
			p.radius = math.round(p.radius)
			changed |= moved
			see(&topic, h.over || h.held, .Crop)
			reads = fmt.tprintf("%.0f m", p.radius)
			text(a.x + a.w - measure(reads, strong, 15.5).x, a.y + 7, reads, strong, 15.5)
		}
		im.BeginDisabled(s.capture != "")
		a = row(&f, 30, 8)
		label(a, "At most")
		a = rest(a)
		most := f32(p.max_splats)
		moved, h = slider("most", {a.x - 6, a.y, a.w - m - 8, a.h}, &most, ui.MIN_SPLATS, ui.MAX_SPLATS)
		if moved do p.max_splats, changed = int(math.round(most / 500_000)) * 500_000, true
		see(&topic, h.over || h.held, .Splats)
		reads = fmt.tprintf("%.1f million", f32(p.max_splats) / 1e6)
		text(a.x + a.w - measure(reads, strong, 15.5).x, a.y + 7, reads, strong, 15.5)
		im.EndDisabled()

		// ---- where it starts
		a = row(&f, 38, 6)
		b := split(a, 2, 0)
		if s.capture == "" {
			if button("capture", b, "Start from a splat", .Plain, .Layers) do append(out, ui.Command.Choose_Capture)
			see(&topic, im.IsMouseHoveringRect({b.x, b.y}, {b.x + b.w, b.y + b.h}), .Capture)
		} else {
			t := tile("capture", b, .Layers, s.capture, true)
			if t.clicked do append(out, ui.Command.Clear_Capture)
			see(&topic, t.over, .Capture)
		}
		flip(split(a, 2, 1), "redo", .Rotate_Ccw, .Redo, p, out, &topic, .Redo)
		if field(row(&f, 36, 0), "more", "More training flags, such as --photo-lr 0.5", stage.typed[:], .Terminal) {
			append(out, ui.Set_More(cstring(raw_data(stage.typed[:]))))
		}
		see(&topic, im.IsItemHovered() || im.IsItemActive(), .More)
		flow_end(f)

		if changed do append(out, p)
		if t, ok := topic.?; ok do stage.topic = t
	}
	im.EndChild()

	// ---- go
	f := Flow{r.x, r.y + r.h - GO, r.w}
	c := row(&f, 22, 14)
	h := hit("command", c)
	text(c.x, c.y + 2, fit(fmt.tprintf("./osplat %s", s.command), body, 14.5, c.w - 74), body, 14.5, mix(MUTED, WHITE, h.warm))
	copy := "Copy"
	icon(.Copy, c.x + c.w - measure(copy, strong, 14.5).x - 14, c.y + 10, 15, mix(MUTED, WHITE, h.warm))
	text(c.x + c.w - measure(copy, strong, 14.5).x, c.y + 2, copy, strong, 14.5, mix(MUTED, WHITE, h.warm))
	if h.clicked do append(out, ui.Command.Copy_Command)
	if button("make", row(&f, 52), "Make the splat", .Go) do append(out, ui.Command.Make)
}

@(private)
field :: proc(r: Rect, id, hint: string, buf: []u8, ic: Icon, size: f32 = 15.5) -> bool {
	fill(r, NIGHT, 12)
	icon(ic, r.x + 22, r.y + r.h / 2, size + 1.5, MUTED)
	im.PushFontFloat(body, size)
	defer im.PopFont()
	im.SetCursorScreenPos({r.x + 42, r.y + (r.h - size - 12) / 2})
	im.SetNextItemWidth(r.w - 52)
	return im.InputTextWithHint(cid(fmt.tprintf("##%s", id)), cid(hint), cstring(raw_data(buf)), uint(len(buf)))
}

// The mountain for what is under the mouse, its name and what it is good for.
@(private = "file")
acted :: proc(s: ^ui.Start) -> (to: Scenery, title, line: string) {
	to = STILL
	if s.input == "" do return
	p := s.setup
	to.progress = clamp(math.pow(f32(p.steps) / ui.FULL_STEPS, 0.8), 0.12, 1)
	on :: proc(p: ui.Setup, o: ui.Option) -> f32 {return 1 if o in p.on else 0}
	switch stage.topic {
	case .Plan:
		title = "Quick look" if p.steps == ui.QUICK_STEPS else "Ready when you are"
		line = "Point at a setting to see what it does. Stopped or crashed? The same folder goes on from its last save."
	case .Steps:
		title = fmt.tprintf("%s steps", ui.thousands(p.steps))
		switch {
		case p.steps <= 10_000: line = "Enough to see whether the footage is any good, long before the full length would be done."
		case p.steps <= ui.FULL_STEPS: line = "The longer it trains, the sharper it gets. The full length takes hours: leave it for the night."
		case: line = "Beyond the usual 30,000. It takes longer in proportion, and gains less and less."
		}
	case .Clips:
		to.paths, to.shots = f32(int(p.clips) + 1), 20
		to.joined = 1 if p.clips != .One_Pass else 0
		switch p.clips {
		case .One_Pass:   title, line = "One pass", "Each frame is matched with its neighbours in the video. Fast, and enough for a single circle."
		case .Loops:      title, line = "Places come back", "Also looks for the same place later on and in the other clips, so they join into one scene."
		case .Every_Pair: title, line = "Hard to join", "Compares every photo with every other. Slow, for clips that would not join otherwise."
		}
	case .Rate:
		to.paths, to.shots = 1, SHOTS[p.rate]
		title = fmt.tprintf("%d frames a second", 2 << uint(p.rate))
		line = "How densely the video is looked at. Only the sharp frames that show something new are kept."
	case .Exposure:
		to.uneven = 1 - on(p, .Exposure)
		title = "Even out the brightness"
		line = "For a drone on automatic exposure, where the same wall is bright in one photo and dark in the next. Still being tried out on real flights."
		if .Exposure in p.on do line = "Each photo's brightness is worked out while training, so the splat has one light and not a patchwork."
	case .Poses:
		to.shake = 1 - on(p, .Poses)
		title = "Fine-tune the cameras"
		line = "The cameras found are about a pixel off, which blurs tiles and bricks. This corrects each one while training. Still being tried out."
	case .Sky:
		to.floaters = 1 - on(p, .Sky)
		to.dropped = on(p, .Sky)
		title = "Keep the sky empty"
		line = "Training likes to build the pale sky out of haze. This leaves the air empty wherever the photos show open sky. Still being tried out."
	case .All_Photos:
		to.paths, to.shots = 1, 32
		to.held = 1 - on(p, .All_Photos)
		title = "Train on every photo"
		line = "One photo in eight is normally kept back to judge the result. Use them all for the final file; its score then means nothing."
	case .Mesh:
		to.mesh = on(p, .Mesh)
		to.splats = 1 - to.mesh
		title = "Make a mesh too"
		line = "The same place in solid triangles, as a .glb. Blender and any game engine open it without a plugin."
	case .Crop:
		to.crop = 0
		switch p.crop {
		case .Flight: to.crop, title, line = 0.8, "Keep what was circled", "The rim is only seen from afar and always comes out hazy. It is cut off just outside your flight."
		case .Radius: to.crop, title, line = 1.05 - 0.75 * math.pow(clamp(p.radius / 300, 0, 1), 0.45), fmt.tprintf("Keep %.0f m", p.radius), "So many metres round the middle of the flight, whatever was circled."
		case .None:   title, line = "Keep everything", "The hazy surroundings too. You can still trim them later."
		}
	case .Splats:
		to.share = clamp(math.pow(f32(p.max_splats) / ui.MAX_SPLATS, 0.6), 0.1, 1)
		title = fmt.tprintf("At most %.1f million splats", f32(p.max_splats) / 1e6)
		line = "Fewer draw faster and make smaller files. More hold finer detail, if the footage has it."
	case .Sharp:
		to.shake = 0 if p.sharp else 0.35
		title = "Larger photos"
		line = "Trains at 2,560 pixels instead of 1,920. Worth it for sharp 4K footage; slower, and it takes more memory."
	case .Capture:
		to.progress = 0.7
		to.floaters = 0.7
		title = "Start from a splat"
		line = "Trains a finished one further, a Brush export of these videos say, and moves its floaters to where they are needed."
	case .Redo:
		to.dots, to.splats = 1, 0
		to.paths, to.shots = 1, 24
		title = "Prepare from scratch"
		line = "Finished frames and cameras are normally kept. Switch this on after changing how the videos are read."
	case .More:
		title = "Everything else"
		line = "Any training flag osplat knows, passed on as you type it. ./osplat --help lists them all."
	}
	return
}
