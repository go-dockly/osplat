package imgui_ui

// While it is made: the mountain goes through what the footage goes through,
// beside it the steps, how long still, and how well it matches the photos.
// Afterwards: open it, and what to film again.

import "core:fmt"

import "../../ui"
import im "lib"

@(private = "file")
stage: struct {
	now:  Scenery,
	said: bool, // the log is open
	was:  ui.Work_State,
}

@(private = "file")
PHASE_ICONS := [ui.Phase]Icon{.Frames = .Images, .Cameras = .Waypoints, .Training = .Mountain, .Finishing = .Sparkles, .Mesh = .Triangle}

@(private)
work :: proc(v: ^ui.View, out: ^Actions, size: [2]f32) {
	defer im.End()
	if !whole("work", size) do return
	w := &v.work
	busy := w.state == .Running || w.state == .Stopping
	masthead(v, out, size)
	if w.state != stage.was {
		stage.said = w.state == .Failed // what went wrong is in its last words
		stage.was = w.state
	}

	left := clamp(size.x * 0.44, 460, 600)
	f := Flow{MARGIN, 88, left - MARGIN}
	bottom := size.y - 28

	head: string
	switch w.state {
	case .Running:  head = fmt.tprintf("Making %s", w.name)
	case .Stopping: head = "Stopping..."
	case .Stopped:  head = "Stopped"
	case .Failed:   head = "That did not work"
	case .Done:     head = fmt.tprintf("%s is ready", w.name)
	}
	say(&f, fit(head, display, 40, f.w), display, 40, WHITE, 6)
	switch w.state {
	case .Running, .Stopping: say(&f, fmt.tprintf("%s so far. You can stop and go on later.", ui.duration(w.elapsed)), body, 16.5, LILAC, 18)
	case .Stopped:            say(&f, "Finished steps are kept. Training saves itself every 5,000 steps.", body, 16.5, LILAC, 18)
	case .Failed:             say(&f, "What was finished is kept. The last lines it said are on the right.", body, 16.5, LILAC, 18)
	case .Done:               say(&f, fmt.tprintf("It took %s.", ui.duration(w.elapsed)), body, 16.5, LILAC, 18)
	}
	notice(&f, v.notice, 16)

	if w.state == .Done {
		done(w, out, &f, bottom)
	} else {
		steps(w, &f, busy)
		// ---- what can be done about it
		f.y += 10
		b := row(&f, 48, 14)
		im.BeginDisabled(w.state == .Stopping)
		if busy {
			if w.preview {
				if button("look", split(b, 2, 0, 12), "See it so far", .Go, .Eye) do append(out, ui.Command.Look_Meanwhile)
				if button("stop", split(b, 2, 1, 12), "Stop", .Plain, .Square) do append(out, ui.Command.Stop)
			} else if button("stop", split(b, 2, 0, 12), "Stop", .Plain, .Square) {
				append(out, ui.Command.Stop)
			}
		} else {
			if button("again", split(b, 2, 0, 12), "Go on from here" if w.state == .Stopped else "Try again", .Go) do append(out, ui.Command.Make)
			if button("back", split(b, 2, 1, 12), "Back", .Plain) do append(out, ui.Command.Start_Over)
		}
		im.EndDisabled()
		if button("said", {f.x - 14, bottom - 36, 150, 36}, "Hide the log" if stage.said else "Show the log", .Quiet, .Terminal) do stage.said = !stage.said
	}

	// ---- the mountain, or what it says
	x := f.x + f.w + 36
	right := Rect{x, 76, size.x - x - MARGIN * 0.6, size.y - 76 - 20}
	if stage.said && w.state != .Done {
		log(w, right)
		return
	}
	scored := len(w.scores) >= 2 && w.phase >= .Training
	low := f32(170) if scored else 0
	scenery_ease(&stage.now, acted(w), 5)
	peak({right.x, right.y, right.w, right.h - low * 1.12}, stage.now)
	if scored do scores(w, {right.x + right.w * 0.08, right.y + right.h - low, right.w * 0.84, low - 8})
}

@(private = "file")
acted :: proc(w: ^ui.Work) -> (to: Scenery) {
	to = STILL
	t := 1 if w.polish else clamp(w.share, 0, 1)
	if w.state == .Done {
		to.mesh = 0
		return
	}
	switch w.phase {
	case .Frames:
		to.splats = 0
		to.paths, to.shots = 1, 8 + 40 * t
	case .Cameras:
		to.splats, to.dots = 0, 0.25 + 0.75 * t
		to.paths, to.shots, to.joined = 2, 32, 1
	case .Training:
		to.progress = 0.05 + 0.95 * t
		to.floaters = 0.5 * t
	case .Finishing:
		to.dropped, to.crop = 1, 0.8
	case .Mesh:
		to.crop = 0.8
		to.mesh = t
		to.splats = 1 - t
		if !w.mesh do to.mesh, to.splats = 0, 1
	}
	return
}

@(private = "file")
steps :: proc(w: ^ui.Work, f: ^Flow, busy: bool) {
	last := ui.Phase.Mesh if w.mesh else .Finishing
	for p in ui.Phase {
		if p > last do break
		now, past := p == w.phase, p < w.phase
		h := f32(104) if now else 40 // as high when stopped: the buttons stay where they are
		r := row(f, h, 2)
		c := im.Vec2{r.x + 17, r.y + 20}
		d := im.GetWindowDrawList()
		if p < last do fill({c.x - 1, c.y + 17, 2, h - 32 + 2 + 6}, VIOLET if past else RAISED, 0)
		im.DrawList_AddCircleFilled(d, c, 16, col(VIOLET if past else CORAL if now && busy else APRICOT if now else RAISED))
		icon(.Check if past else PHASE_ICONS[p], c.x, c.y, 17, WHITE if past else INDIGO if now else MUTED)
		text(r.x + 48, r.y + 11, ui.PHASE_NAMES[p], strong if now else body, 18, WHITE if now else LILAC if past else MUTED)
		if !now do continue
		b := Rect{r.x + 48, r.y + 44, r.w - 48, 10}
		fill(b, NIGHT, 5)
		if w.share >= 0 || !busy {
			t := ease("share", max(w.share, 0), 6)
			fill({b.x, b.y, max(b.w * t, 10), b.h}, CORAL if busy else APRICOT, 5)
		} else {
			// how long is not known: something that moves
			t := f32(im.GetTime() * 0.5)
			t -= f32(int(t))
			at := t * (b.w + 90) - 90
			fill({b.x + max(at, 0), b.y, min(at + 90, b.w) - max(at, 0), b.h}, CORAL, 5)
		}
		words := ""
		if w.total > 0 do words = fmt.tprintf("%s of %s", ui.thousands(w.done), ui.thousands(w.total))
		if w.polish do words = "Settling the colours" if p == .Training else "Closing the holes"
		text(b.x, b.y + 20, words, body, 16, LILAC)
		if w.share >= 0 {
			s := fmt.tprintf("%.0f%%", 100 * w.share)
			if busy && w.left >= 0 do s = fmt.tprintf("%s, about %s left", s, ui.duration(w.left))
			text(b.x + b.w - measure(s, strong, 16).x, b.y + 20, s, strong, 16)
		}
	}
}

// How well it matches the photos, as training goes on.
@(private = "file")
scores :: proc(w: ^ui.Work, r: Rect) {
	d := im.GetWindowDrawList()
	last := w.scores[len(w.scores) - 1]
	text(r.x, r.y, "Match with the photos", strong, 16, LILAC)
	s := fmt.tprintf("%.1f dB", last.db)
	text(r.x + r.w - measure(s, strong, 16).x, r.y, s, strong, 16)
	lo, hi := max(f64), min(f64)
	for q in w.scores do lo, hi = min(lo, q.db), max(hi, q.db)
	pad := max((hi - lo) * 0.15, 0.25)
	lo -= pad
	hi += pad
	g := Rect{r.x, r.y + 30, r.w, r.h - 54}
	fill({g.x, g.y + g.h, g.w, 1}, VIOLET, 0)
	end := f32(max(w.steps, last.step, 1))
	at :: proc(q: ui.Score, g: Rect, end: f32, lo, hi: f64) -> im.Vec2 {
		return {g.x + g.w * f32(q.step) / end, g.y + g.h * f32(1 - (q.db - lo) / (hi - lo))}
	}
	for q, i in w.scores {
		p := at(q, g, end, lo, hi)
		if i > 0 do im.DrawList_AddLine(d, at(w.scores[i - 1], g, end, lo, hi), p, col(APRICOT), 2)
	}
	near := -1
	mouse := im.GetMousePos()
	for q, i in w.scores {
		p := at(q, g, end, lo, hi)
		im.DrawList_AddCircleFilled(d, p, 4.5, col(APRICOT))
		if abs(mouse.x - p.x) < 14 && mouse.y > g.y - 10 && mouse.y < g.y + g.h + 10 do near = i
	}
	text(g.x, g.y + g.h + 6, "0", body, 14, MUTED)
	s = fmt.tprintf("%s steps", ui.thousands(int(end)))
	text(g.x + g.w - measure(s, body, 14).x, g.y + g.h + 6, s, body, 14, MUTED)
	if near >= 0 {
		q := w.scores[near]
		p := at(q, g, end, lo, hi)
		s = fmt.tprintf("%.1f dB after %s", q.db, ui.thousands(q.step))
		m := measure(s, strong, 15)
		b := Rect{clamp(p.x - m.x / 2 - 10, r.x, r.x + r.w - m.x - 20), p.y - 40, m.x + 20, 28}
		fill(b, NIGHT, 8)
		text(b.x + 10, b.y + 6, s, strong, 15)
	}
}

@(private = "file")
done :: proc(w: ^ui.Work, out: ^Actions, f: ^Flow, bottom: f32) {
	b := row(f, 52, 20)
	if button("open", split(b, 2, 0, 12), "Open it", .Go, .Eye) do append(out, ui.Command.Open_Result)
	if button("another", split(b, 2, 1, 12), "Make another", .Plain, .Plus) do append(out, ui.Command.Start_Over)
	if len(w.again) == 0 && len(w.facts) == 0 do return
	im.SetCursorScreenPos({f.x, f.y})
	if im.BeginChild("report", {f.w + 12, max(bottom - f.y - 44, 60)}) {
		g := flow_here()
		g.w = f.w
		if len(w.again) > 0 {
			say(&g, "What to film again", display, 25, WHITE, 10)
			for s in w.again do bullet(&g, s, .Film, WHITE)
			g.y += 10
		}
		say(&g, "What the footage gave", display, 25, WHITE, 10)
		for s in w.facts do bullet(&g, s, .Check, LILAC)
		flow_end(g)
	}
	im.EndChild()
	if w.report && button("report", {f.x - 14, bottom - 36, 186, 36}, "Open the report", .Quiet, .File_Text) do append(out, ui.Command.Open_Report)
}

@(private = "file")
bullet :: proc(f: ^Flow, s: string, ic: Icon, rgb: u32) {
	icon(ic, f.x + 9, f.y + 9, 16, APRICOT)
	s := s
	if s != "" && s[0] >= 'a' && s[0] <= 'z' do s = fmt.tprintf("%c%s", s[0] - 32, s[1:])
	f.y += text(f.x + 30, f.y, s, body, 16, rgb, wrap = f.w - 30) + 8
}

@(private = "file")
log :: proc(w: ^ui.Work, r: Rect) {
	fill(r, NIGHT, 16)
	im.SetCursorScreenPos({r.x + 18, r.y + 16})
	if im.BeginChild("lines", {r.w - 28, r.h - 32}) {
		at_end := im.GetScrollY() >= im.GetScrollMaxY() - 4
		g := flow_here()
		for l, i in w.lines do say(&g, l, body, 14.5, WHITE if i == len(w.lines) - 1 else LILAC, 5)
		flow_end(g)
		if at_end do im.SetScrollHereY(1)
	}
	im.EndChild()
}
