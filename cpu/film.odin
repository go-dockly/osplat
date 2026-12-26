package cpu

// A film: the orbit camera from view to view, at times of one's own. The
// viewer plays it & writes it as a video (viewer/film.odin).
//
// Between two views every part of the camera (where it looks, its angles, the
// logarithm of its distance) follows a cubic of its own, so that a circle
// stays a circle & a flight in slows down as it comes near. The slopes are
// Fritsch & Butland's: smooth through every view, & never past one, so what
// was framed is what is filmed, & two equal views are a rest that stands
// still.

import "core:encoding/json"
import "core:math"

FILM_FOV :: DEFAULT_FOVY  // degrees over the picture's short side
FILM_MIN_GAP :: f32(0.25) // seconds between two views, at least
FILM_MAX :: f32(600)      // seconds, a film
FILM_MOST :: 60           // views

Film_View :: struct {
	time:   f32, // seconds from the film's start; the first: 0
	target: Vec3,
	yaw:    f32, // radians, unwrapped: a whole turn is 2 pi more
	pitch:  f32,
	dist:   f32,
}

Film_Shape :: enum {
	Wide,   // 16:9
	Tall,   // 9:16
	Square,
}

Film_Style :: struct {
	fov:   f32, // degrees over the short side
	soft:  bool, // starts & ends standing still
	shape: Film_Shape,
	lines: int, // of the short side: 1080, 2160
	fps:   int,
}

film_style :: proc() -> Film_Style {
	return {fov = FILM_FOV, soft = true, lines = 1080, fps = 30}
}

// Pixels, both even: video codecs halve the colour's.
film_size :: proc(s: Film_Style) -> [2]int {
	short := max(s.lines, 2) / 2 * 2
	long := (short * 16 / 9 + 1) / 2 * 2
	switch s.shape {
	case .Wide:   return {long, short}
	case .Tall:   return {short, long}
	case .Square: return {short, short}
	}
	return {long, short}
}

// The vertical angle of a picture w wide & h high whose short side is `fov`:
// what fits a wide film fits a tall one.
film_fovy :: proc(fov, w, h: f32) -> f32 {
	if h <= w do return fov
	return 2 * math.to_degrees(math.atan(math.tan(math.to_radians(fov) / 2) * h / w))
}

// The vertical angle of a window `win` high in which a picture `frame` high
// shows what the film's own angle fovy does.
film_window_fovy :: proc(fovy, win, frame: f32) -> f32 {
	return 2 * math.to_degrees(math.atan(math.tan(math.to_radians(fovy) / 2) * win / max(frame, 1)))
}

// Has a projection look at the middle of `frame` (x, y, width, height), not of
// the window: the picture moves, nothing in it turns.
film_shift :: proc(proj: ^Mat4, win: [2]f32, frame: [4]f32) {
	proj[0, 2] -= 2 * (frame.x + frame.z / 2) / win.x - 1
	proj[1, 2] -= 1 - 2 * (frame.y + frame.w / 2) / win.y
}

film_length :: proc(v: []Film_View) -> f32 {
	return v[len(v) - 1].time if len(v) > 0 else 0
}

film_view :: proc(cam: Orbit, time: f32) -> Film_View {
	return {time, cam.target, cam.yaw, cam.pitch, max(cam.dist, MIN_DIST)}
}

film_orbit :: proc(v: Film_View, fovy: f32) -> Orbit {
	return {v.target, v.yaw, v.pitch, v.dist, fovy}
}

@(private = "file")
Parts :: [6]f32 // target, yaw, pitch, ln dist

@(private = "file")
parts :: proc(v: Film_View) -> Parts {
	return {v.target.x, v.target.y, v.target.z, v.yaw, v.pitch, math.ln(max(v.dist, MIN_DIST))}
}

// Ends where it begins, turns aside: it can run round & round.
film_loops :: proc(v: []Film_View) -> bool {
	if len(v) < 3 do return false
	a, b := parts(v[0]), parts(v[len(v) - 1])
	b[3] -= math.TAU * math.round((b[3] - a[3]) / math.TAU)
	for x, i in a do if abs(x - b[i]) > 1e-3 do return false
	return true
}

// The slope at a view between one before (d0 a second, over h0 seconds) & one
// after: none where the part turns back, else a mean that never overshoots.
@(private = "file")
slope :: proc(d0, h0, d1, h1: f32) -> f32 {
	if d0 * d1 <= 0 do return 0
	w0, w1 := 2 * h1 + h0, h1 + 2 * h0
	return (w0 + w1) / (w0 / d0 + w1 / d1)
}

// The camera at time t, held at both ends. soft: from & to a standstill.
film_at :: proc(v: []Film_View, t: f32, soft: bool) -> Film_View {
	n := len(v)
	if n == 0 do return {dist = 1}
	if t <= v[0].time || n == 1 do return v[0]
	if t >= v[n - 1].time do return v[n - 1]
	i := 0
	for i < n - 2 && t >= v[i + 1].time do i += 1
	loops := !soft && film_loops(v)

	// how fast the parts go over the stretch from view k to the next
	rate :: proc(v: []Film_View, k: int) -> (d: Parts, h: f32) {
		h = max(v[k + 1].time - v[k].time, 1e-6)
		return (parts(v[k + 1]) - parts(v[k])) / h, h
	}
	at_view :: proc(v: []Film_View, k: int, soft, loops: bool) -> (m: Parts) {
		n := len(v)
		if k > 0 && k < n - 1 || loops {
			d0, h0 := rate(v, (k + n - 2) % (n - 1))
			d1, h1 := rate(v, k % (n - 1))
			for &x, c in m do x = slope(d0[c], h0, d1[c], h1)
			return
		}
		if soft do return {}
		m, _ = rate(v, 0 if k == 0 else n - 2)
		return
	}
	a, b := parts(v[i]), parts(v[i + 1])
	ma, mb := at_view(v, i, soft, loops), at_view(v, i + 1, soft, loops)
	h := max(v[i + 1].time - v[i].time, 1e-6)
	s := (t - v[i].time) / h
	s2, s3 := s * s, s * s * s
	p := (2 * s3 - 3 * s2 + 1) * a + (s3 - 2 * s2 + s) * h * ma + (3 * s2 - 2 * s3) * b + (s3 - s2) * h * mb
	return {t, {p[0], p[1], p[2]}, p[3], clamp(p[4], -PITCH_LIMIT, PITCH_LIMIT), math.exp(p[5])}
}

// Seconds from one view to the next that look unhurried: a turn of 15 degrees
// a second, a third of the distance a second.
film_pace :: proc(a, b: Film_View) -> f32 {
	turned := math.to_degrees(max(abs(b.yaw - a.yaw) * math.cos(0.5 * (a.pitch + b.pitch)), abs(b.pitch - a.pitch))) / 15
	moved := orbit_position(film_orbit(b, 0)) - orbit_position(film_orbit(a, 0))
	went := math.sqrt(moved.x * moved.x + moved.y * moved.y + moved.z * moved.z) / (0.33 * max(min(a.dist, b.dist), MIN_DIST))
	return clamp(max(turned, went), 1.5, 12)
}

// The view added: between two if `at` stands between them, else behind the
// last. Where it is now; -1: there are FILM_MOST.
film_add :: proc(v: ^[dynamic]Film_View, cam: Orbit, at: f32) -> int {
	if len(v) >= FILM_MOST do return -1
	new := film_view(cam, 0)
	i := len(v)
	for q, k in v do if k > 0 && at > v[k - 1].time + FILM_MIN_GAP && at < q.time - FILM_MIN_GAP {
		i = k
		break
	}
	if i == 0 {
		// the first: as it is
	} else if i < len(v) {
		new.time = at
		// the same turn as the camera is in there, so a full circle stays one
		new.yaw -= math.TAU * math.round((new.yaw - film_at(v[:], at, false).yaw) / math.TAU)
	} else {
		new.yaw -= math.TAU * math.round((new.yaw - v[i - 1].yaw) / math.TAU) // the short way
		new.time = min(v[i - 1].time + film_pace(v[i - 1], new), FILM_MAX)
	}
	inject_at(v, i, new)
	return i
}

film_remove :: proc(v: ^[dynamic]Film_View, i: int) {
	if i < 0 || i >= len(v) do return
	ordered_remove(v, i)
	if len(v) == 0 do return
	t0 := v[0].time
	for &q in v do q.time -= t0
}

// View i at another time: it stays between its neighbours, & the first at 0.
film_retime :: proc(v: []Film_View, i: int, time: f32) {
	if i <= 0 || i >= len(v) do return
	hi := v[i + 1].time - FILM_MIN_GAP if i < len(v) - 1 else FILM_MAX
	lo := v[i - 1].time + FILM_MIN_GAP
	v[i].time = clamp(time, lo, max(lo, hi))
}

// All of it in `seconds`.
film_stretch :: proc(v: []Film_View, seconds: f32) {
	was := film_length(v)
	if was <= 0 do return
	k := clamp(seconds, FILM_MIN_GAP * f32(len(v) - 1), FILM_MAX) / was
	for &q in v do q.time *= k
}

// ---- moves for those who do not want to frame anything

Film_Move :: enum {
	Circle, // once round
	Rise,   // from low & near to over it all
	Fly_In, // from afar to near
	Wander, // the tour's flight (cpu/tour.odin)
}

// Round what `cam` looks at; the tour's from its own middle.
film_move :: proc(move: Film_Move, cam: Orbit, tour: Tour) -> (v: [dynamic]Film_View, soft: bool) {
	at :: proc(cam: Orbit, time, turn, pitch, far: f32) -> Film_View {
		return {time, cam.target, cam.yaw + math.to_radians(turn), math.to_radians(pitch), max(cam.dist * far, MIN_DIST)}
	}
	seen := math.to_degrees(cam.pitch)
	switch move {
	case .Circle:
		for k in 0 ..= 8 do append(&v, at(cam, 2.5 * f32(k), 45 * f32(k), clamp(seen, 8, 60), 1))
		return v, false // it can run on
	case .Rise:
		append(&v, at(cam, 0, -70, 5, 0.55))
		append(&v, at(cam, 4, -35, 14, 0.7))
		append(&v, at(cam, 10, 0, clamp(seen, 30, 60), 1.15))
	case .Fly_In:
		append(&v, at(cam, 0, -75, clamp(seen + 15, 25, 65), 1.6))
		append(&v, at(cam, 8, 0, clamp(seen, 8, 40), 0.5))
	case .Wander:
		// the views at even times; the tour's own waves are far slower than that
		N :: 16
		length := min(tour.lap, 60)
		for k in 0 ..= N {
			t := length * f32(k) / N
			q := film_view(tour_orbit(tour, t), t)
			if k > 0 do q.yaw -= math.TAU * math.round((q.yaw - v[k - 1].yaw) / math.TAU)
			append(&v, q)
		}
	}
	return v, true
}

// ---- its file

@(private = "file")
Film_File :: struct {
	version: int,
	fov:     f32,
	soft:    bool,
	shape:   string,
	lines:   int,
	fps:     int,
	views:   []Film_View,
}

@(private = "file")
SHAPES := [Film_Shape]string{.Wide = "wide", .Tall = "tall", .Square = "square"}

film_write :: proc(v: []Film_View, s: Film_Style, allocator := context.temp_allocator) -> []u8 {
	data, err := json.marshal(Film_File{1, s.fov, s.soft, SHAPES[s.shape], s.lines, s.fps, v}, {pretty = true}, allocator)
	return data if err == nil else nil
}

// ok is false for what is no film, or one that cannot be flown.
film_read :: proc(data: []u8) -> (v: [dynamic]Film_View, s: Film_Style, ok: bool) {
	f: Film_File
	if json.unmarshal(data, &f, allocator = context.temp_allocator) != nil || f.version != 1 || len(f.views) > FILM_MOST do return
	s = {f.fov, f.soft, .Wide, f.lines, f.fps}
	known := false
	for name, shape in SHAPES do if name == f.shape do s.shape, known = shape, true
	if !known || !(s.fov >= 5 && s.fov <= 120) || s.lines < 16 || s.lines > 4320 || s.fps < 1 || s.fps > 240 do return
	for q, i in f.views {
		sum := q.time + q.target.x + q.target.y + q.target.z + q.yaw + q.pitch
		if sum - sum != 0 || !(q.dist > 0) || q.dist - q.dist != 0 || abs(q.pitch) > PITCH_LIMIT + 1e-3 do return
		if i == 0 && q.time != 0 || i > 0 && !(q.time > f.views[i - 1].time) || q.time > FILM_MAX do return
	}
	append(&v, ..f.views)
	return v, s, true
}
