package imgui_ui

// What the screens are made of. ImGui keeps track of the mouse and of what is
// held; the drawing is ours, on its draw lists. Everything takes the
// rectangle it goes into, so a screen's layout is plain arithmetic.

import "core:fmt"
import "core:hash"
import "core:math"
import "core:strings"

import "../../ui"
import im "lib"

@(private)
Rect :: struct {
	x, y, w, h: f32,
}

@(private)
Actions :: [dynamic]ui.Action

// A screen's column: things go under each other, y is where the next goes.
@(private)
Flow :: struct {
	x, y, w: f32,
}

@(private)
row :: proc(f: ^Flow, h: f32, gap: f32 = 8) -> Rect {
	r := Rect{f.x, f.y, f.w, h}
	f.y += h + gap
	return r
}

@(private)
split :: proc(r: Rect, n, i: int, gap: f32 = 8) -> Rect {
	w := (r.w - gap * f32(n - 1)) / f32(n)
	return {r.x + (w + gap) * f32(i), r.y, w, r.h}
}

@(private)
flow_here :: proc() -> Flow {
	p := im.GetCursorScreenPos()
	return {p.x, p.y, im.GetContentRegionAvail().x}
}

// Tells ImGui how high the column became: it sizes and scrolls by that.
@(private)
flow_end :: proc(f: Flow, tail: f32 = 0) {
	im.SetCursorScreenPos({f.x, f.y + tail - 1})
	im.Dummy({max(f.w, 1), 1})
}

// ---- words

@(private)
measure :: proc(s: string, font: ^im.Font, size: f32, wrap: f32 = 0) -> im.Vec2 {
	if s == "" do return {0, size}
	return im.Font_CalcTextSizeA(font, size, max(f32), wrap, cstring(raw_data(s)), cstring(raw_data(s)[len(s):]))
}

// Any string, "%" included; not nil-terminated. Returns its height.
@(private)
text :: proc(x, y: f32, s: string, font: ^im.Font = nil, size: f32 = TEXT_SIZE, rgb: u32 = WHITE, alpha: f32 = 1, wrap: f32 = 0) -> f32 {
	if s == "" do return size
	font := font if font != nil else body
	im.DrawList_AddTextFontPtr(im.GetWindowDrawList(), font, size, {math.round(x), math.round(y)}, col(rgb, alpha), cstring(raw_data(s)), cstring(raw_data(s)[len(s):]), wrap)
	return measure(s, font, size, wrap).y
}

// In the column, wrapped to it.
@(private)
say :: proc(f: ^Flow, s: string, font: ^im.Font = nil, size: f32 = TEXT_SIZE, rgb: u32 = LILAC, gap: f32 = 8) {
	if s == "" do return
	f.y += text(f.x, f.y, s, font, size, rgb, wrap = f.w) + gap
}

// Cut short with an ellipsis if it is wider than w.
@(private)
fit :: proc(s: string, font: ^im.Font, size, w: f32) -> string {
	if measure(s, font, size).x <= w do return s
	end := len(s)
	for end > 0 {
		end -= 1
		for end > 0 && s[end] & 0xC0 == 0x80 do end -= 1 // whole letters
		t := fmt.tprintf("%s...", s[:end])
		if measure(t, font, size).x <= w do return t
	}
	return ""
}

@(private)
icon :: proc(i: Icon, cx, cy, size: f32, rgb: u32 = WHITE, alpha: f32 = 1) {
	s := fmt.tprint(rune(i))
	m := measure(s, icons, size)
	im.DrawList_AddTextFontPtr(im.GetWindowDrawList(), icons, size, {math.round(cx - m.x / 2), math.round(cy - m.y / 2)}, col(rgb, alpha), cstring(raw_data(s)), cstring(raw_data(s)[len(s):]))
}

@(private)
fill :: proc(r: Rect, rgb: u32, rounding: f32 = 10, alpha: f32 = 1) {
	im.DrawList_AddRectFilled(im.GetWindowDrawList(), {r.x, r.y}, {r.x + r.w, r.y + r.h}, col(rgb, alpha), rounding)
}

@(private)
frame_line :: proc(r: Rect, rgb: u32, rounding: f32 = 10, alpha: f32 = 1, thick: f32 = 1) {
	im.DrawList_AddRect(im.GetWindowDrawList(), {r.x + 0.5, r.y + 0.5}, {r.x + r.w - 0.5, r.y + r.h - 0.5}, col(rgb, alpha), rounding, thick)
}

// ---- the mouse

@(private)
Hit :: struct {
	clicked, over, held: bool,
	warm: f32, // 0 to 1: how long the mouse has been on it, for a soft change
}

@(private)
cid :: proc(s: string) -> cstring {
	return strings.clone_to_cstring(s, context.temp_allocator)
}

@(private)
hit :: proc(id: string, r: Rect) -> (h: Hit) {
	im.SetCursorScreenPos({r.x, r.y})
	h.clicked = im.InvisibleButton(cid(id), {max(r.w, 1), max(r.h, 1)})
	h.over = im.IsItemHovered()
	h.held = im.IsItemActive()
	if h.over do im.SetMouseCursor(.Hand)
	h.warm = ease(id, 1 if h.over || h.held else 0, 14)
	return
}

@(private)
moving: bool // something is on its way: the next frame should not wait

// A value that follows `to`, kept by ImGui under id.
@(private)
ease :: proc(id: string, to: f32, speed: f32 = 10) -> f32 {
	v := im.Storage_GetFloatRef(im.GetStateStorage(), im.GetID(cid(id)), to)
	d := to - v^
	if abs(d) < 0.004 do v^ = to
	else {
		v^ += d * (1 - math.exp(-speed * im.GetIO().DeltaTime))
		moving = true
	}
	return v^
}

// ---- what is pressed

@(private)
Kind :: enum {
	Go,    // the one button of a screen that goes on
	Plain,
	Quiet, // words only, until the mouse is on it
}

@(private)
button :: proc(id: string, r: Rect, label: string, kind: Kind = .Plain, ic: Maybe(Icon) = nil) -> bool {
	h := hit(id, r)
	round := r.h / 2
	ink := u32(WHITE)
	switch kind {
	case .Go:
		fill(r, mix(CORAL, CORAL_HOVER, h.warm), round)
		ink = INDIGO
	case .Plain: fill(r, mix(RAISED, HOVER, h.warm), round)
	case .Quiet:
		fill(r, RAISED, round, h.warm)
		ink = mix(LILAC, WHITE, h.warm)
	}
	if h.held do fill(r, NIGHT, round, 0.18)
	size := f32(18) if r.h > 46 else 16
	s := fit(label, strong, size, r.w - 20 - (24 if ic != nil else 0))
	m := measure(s, strong, size)
	x := r.x + (r.w - m.x) / 2
	if i, ok := ic.?; ok {
		gap := f32(8) if s != "" else 0
		if s == "" do m.x = 0
		x = r.x + (r.w - m.x - 18 - gap) / 2 + 18 + gap
		icon(i, x - 9 - gap, r.y + r.h / 2, 18, ink)
	}
	if s != "" do text(x, r.y + (r.h - m.y) / 2, s, strong, size, ink)
	return h.clicked
}

// One of a few. picked is -1 while none was pressed, over likewise.
@(private)
choice :: proc(id: string, r: Rect, labels: []string, now: int) -> (picked, over: int) {
	picked, over = -1, -1
	im.PushID(cid(id))
	defer im.PopID()
	round := min(r.h / 2, 18)
	fill(r, NIGHT, round)
	at := split({r.x + 3, r.y + 3, r.w - 6, r.h - 6}, len(labels), 0, 0)
	slide := ease("slide", f32(max(now, 0)), 18)
	if now >= 0 do fill({at.x + at.w * slide, at.y, at.w, at.h}, VIOLET, round - 3)
	for l, i in labels {
		c := split({r.x + 3, r.y + 3, r.w - 6, r.h - 6}, len(labels), i, 0)
		h := hit(l, c)
		if h.clicked && i != now do picked = i
		if h.over do over = i
		s := fit(l, strong if i == now else body, 15, c.w - 8)
		m := measure(s, strong if i == now else body, 15)
		text(c.x + (c.w - m.x) / 2, c.y + (c.h - m.y) / 2, s, strong if i == now else body, 15, WHITE if i == now else mix(LILAC, WHITE, h.warm))
	}
	return
}

// On or off, with its picture and name.
@(private)
tile :: proc(id: string, r: Rect, ic: Icon, name: string, on: bool) -> Hit {
	h := hit(id, r)
	lit := ease(cat(id, "lit"), 1 if on else 0, 16)
	fill(r, mix(mix(NIGHT, RAISED, h.warm), VIOLET, lit * 0.8), 12)
	if lit > 0.01 do frame_line(r, APRICOT, 12, 0.7 * lit)
	icon(ic, r.x + 24, r.y + r.h / 2, 19, mix(MUTED, APRICOT, lit))
	s := fit(name, body, 15.5, r.w - 44 - 40)
	text(r.x + 44, r.y + (r.h - 15.5) / 2, s, body, 15.5, mix(LILAC, WHITE, max(lit, h.warm)))
	// the switch says that it is one
	w := Rect{r.x + r.w - 40, r.y + r.h / 2 - 8, 28, 16}
	fill(w, mix(HOVER, CORAL, lit), 8)
	im.DrawList_AddCircleFilled(im.GetWindowDrawList(), {w.x + 8 + 12 * lit, w.y + 8}, 5.5, col(WHITE))
	return h
}

// Dragged anywhere on its row; as the site's. curve 1: even; above it the low
// end gets more room.
@(private)
slider :: proc(id: string, r: Rect, value: ^f32, lo, hi: f32, curve: f32 = 1) -> (changed: bool, h: Hit) {
	h = hit(id, r)
	pad := f32(10)
	w := r.w - 2 * pad
	if h.held && w > 0 {
		t := clamp((im.GetMousePos().x - r.x - pad) / w, 0, 1)
		v := lo + (hi - lo) * math.pow(t, curve)
		if v != value^ do value^, changed = v, true
	}
	t := math.pow(clamp((value^ - lo) / max(hi - lo, 1e-9), 0, 1), 1 / curve)
	y := r.y + r.h / 2
	fill({r.x + pad - 2, y - 2, w + 4, 4}, VIOLET, 2)
	fill({r.x + pad - 2, y - 2, w * t + 2, 4}, CORAL, 2)
	d := im.GetWindowDrawList()
	if h.warm > 0.01 do im.DrawList_AddCircleFilled(d, {r.x + pad + w * t, y}, 9 + 6 * h.warm, col(CORAL, 0.22 * h.warm))
	im.DrawList_AddCircleFilled(d, {r.x + pad + w * t, y}, 9, col(CORAL))
	return
}

// A slider's row in a card: its name, what it stands at, the slider under both.
@(private)
measured :: proc(f: ^Flow, id, name, reads: string, value: ^f32, lo, hi: f32, curve: f32 = 1) -> (changed: bool, h: Hit) {
	text(f.x, f.y, name, body, 15.5, LILAC)
	m := measure(reads, strong, 15.5)
	text(f.x + f.w - m.x, f.y, reads, strong, 15.5)
	f.y += 19
	changed, h = slider(id, {f.x - 8, f.y, f.w + 16, 26}, value, lo, hi, curve)
	f.y += 26 + 8
	return
}

@(private)
key_cap :: proc(right, cy: f32, key: string) -> f32 {
	if key == "" do return 0
	m := measure(key, strong, 13)
	w := max(m.x + 12, 22)
	r := Rect{right - w, cy - 11, w, 22}
	fill(r, NIGHT, 6)
	frame_line(r, HOVER, 6)
	text(r.x + (w - m.x) / 2, cy - m.y / 2, key, strong, 13, LILAC)
	return w
}

@(private)
rule :: proc(f: ^Flow, gap: f32 = 14) {
	f.y += gap - 8
	fill({f.x, f.y, f.w, 1}, HOVER, 0, 0.7)
	f.y += 1 + gap
}

@(private)
notice :: proc(f: ^Flow, s: string, gap: f32 = 10) {
	if s == "" do return
	m := measure(s, body, 16, f.w - 46)
	h := max(m.y, 18) + 20
	fill({f.x, f.y, f.w, h}, mix(PANEL, CORAL, 0.16), 12)
	icon(.Triangle_Alert, f.x + 20, f.y + h / 2, 18, APRICOT)
	text(f.x + 38, f.y + 10, s, body, 16, 0xFFE3CB, wrap = f.w - 46)
	f.y += h + gap
}

// ---- what is told of a thing under the mouse

@(private = "file")
told: struct {
	id:    u64, // of the name: the name itself may be this frame's only
	since: f64,
	used:  int, // the last frame it was asked for
}

// For whatever was drawn last: after a moment a card with a picture of what
// it does, its name, a line, its key. side: which way it opens.
@(private)
Side :: enum {Right, Left, Above, Below}
@(private)
explain :: proc(over: bool, at: Rect, side: Side, name, what, key: string, picture: Maybe(Scenery) = nil) {
	if !over || im.IsMouseDown(.Left) do return
	now := im.GetTime()
	n := int(im.GetFrameCount())
	id := hash.fnv64a(transmute([]u8)name)
	if told.id != id || told.used < n - 1 {
		// from one to the next at once; the first one after a moment
		told.since = now if told.used < n - 12 else now - 0.35
		told.id = id
	}
	told.used = n
	moving = true
	t := f32(clamp((now - told.since - 0.35) / 0.12, 0, 1))
	if t <= 0 do return
	W :: 236
	pic := f32(120) if picture != nil else 0
	head := measure(name, strong, 16.5, W - 28 - (34 if key != "" else 0)).y
	h := 12 + pic + head + (4 + measure(what, body, 15, W - 28).y if what != "" else 0) + 14
	p: im.Vec2
	switch side {
	case .Right: p = {at.x + at.w + 12, at.y}
	case .Left:  p = {at.x - W - 34, at.y}
	case .Above: p = {at.x + at.w / 2 - W / 2, at.y - h - 12}
	case .Below: p = {at.x + at.w / 2 - W / 2, at.y + at.h + 10}
	}
	screen := im.GetIO().DisplaySize
	p.x = clamp(p.x, 10, max(screen.x - W - 10, 10))
	p.y = clamp(p.y, 10, max(screen.y - h - 10, 10))
	im.SetNextWindowPos(p)
	im.SetNextWindowSize({W, h})
	im.PushStyleVar(.Alpha, t)
	im.PushStyleVarVec2(.WindowPadding, {0, 0})
	defer im.PopStyleVar(2)
	if im.BeginTooltip() {
		if s, ok := picture.?; ok {
			fill({p.x + 1, p.y + 1, W - 2, pic + 6}, INDIGO, 14)
			im.PushClipRect({p.x, p.y}, {p.x + W, p.y + pic + 6}, true)
			peak({p.x, p.y + 6, W, pic - 4}, s, 1)
			im.PopClipRect()
		}
		y := p.y + 12 + pic
		text(p.x + 14, y, name, strong, 16.5, wrap = W - 28 - (34 if key != "" else 0))
		key_cap(p.x + W - 12, y + 9, key)
		if what != "" do text(p.x + 14, y + head + 4, what, body, 15, LILAC, wrap = W - 28)
		im.Dummy({W, h})
		im.EndTooltip()
	}

}

// The same for what the table of features knows.
@(private)
explain_feature :: proc(over: bool, at: Rect, side: Side, a: ui.Action, mac: bool, picture: Maybe(Scenery) = nil, otherwise := "") {
	if f, ok := ui.feature_of(a); ok do explain(over, at, side, f.name, otherwise if otherwise != "" else f.what, ui.key_name(f.key, mac), picture)
}

@(private)
cat :: proc(a, b: string) -> string {
	return strings.concatenate({a, "/", b}, context.temp_allocator)
}
