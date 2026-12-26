package cpu

// A film: the orbit camera from view to view, at times of one's own. The
// viewer plays it & writes it as a video (viewer/film.odin).
//
// Between two views every part of the camera (where it looks, its angles, the
// logarithm of its distance) follows a cubic of its own, so that a circle
// stays a circle & a flight in slows down as it comes near. The slopes are
// Fritsch & Butland's: smooth through every view, & never past one, so what
// was framed is what is filmed, & two equal views are a rest that stands
// still. A view that was bent by hand or smoothed has slopes of its own
// instead: then the stretch between two such views is one Bezier curve.

import "core:encoding/json"
import "core:math"

FILM_FOV :: DEFAULT_FOVY  // degrees over the picture's short side
FILM_MIN_GAP :: f32(0.25) // seconds between two views, at least
FILM_MAX :: f32(600)      // seconds, a film
FILM_MOST :: 100          // views

Film_View :: struct {
	time:   f32, // seconds from the film's start; the first: 0
	target: Vec3,
	yaw:    f32, // radians, unwrapped: a whole turn is 2 pi more
	pitch:  f32,
	dist:   f32,
	bent:   bool,     // the way through it is `slope`, not found from its neighbours
	slope:  [6]f32,   // of target, yaw, pitch, ln dist, a second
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
	return {time = time, target = cam.target, yaw = cam.yaw, pitch = cam.pitch, dist = max(cam.dist, MIN_DIST)}
}

film_orbit :: proc(v: Film_View, fovy: f32) -> Orbit {
	return {v.target, v.yaw, v.pitch, v.dist, fovy}
}

@(private = "file")
Parts :: [6]f32 // target, yaw, pitch, ln dist

@(private = "file")
of_parts :: proc(time: f32, p: Parts) -> Film_View {
	return {time = time, target = {p[0], p[1], p[2]}, yaw = p[3], pitch = clamp(p[4], -PITCH_LIMIT, PITCH_LIMIT), dist = math.exp(p[5])}
}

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

// How fast the parts go over the stretch from view k to the next.
@(private = "file")
rate :: proc(v: []Film_View, k: int) -> (d: Parts, h: f32) {
	h = max(v[k + 1].time - v[k].time, 1e-6)
	return (parts(v[k + 1]) - parts(v[k])) / h, h
}

// How fast they go as the camera passes view k.
film_slope :: proc(v: []Film_View, k: int, soft: bool) -> (m: Parts) {
	n := len(v)
	if n < 2 do return
	end := k == 0 || k == n - 1
	if soft && end do return
	if v[k].bent do return v[k].slope
	if !end || film_loops(v) {
		d0, h0 := rate(v, (k + n - 2) % (n - 1))
		d1, h1 := rate(v, k % (n - 1))
		for &x, c in m do x = slope(d0[c], h0, d1[c], h1)
		return
	}
	m, _ = rate(v, 0 if k == 0 else n - 2)
	return
}

// The curve from a, passed with slope ma, to b with mb, h seconds long: at s,
// 0 to 1, & its slope there.
@(private = "file")
curve :: proc(a, ma, b, mb: Parts, h, s: f32) -> (p, m: Parts) {
	s2, s3 := s * s, s * s * s
	p = (2 * s3 - 3 * s2 + 1) * a + (s3 - 2 * s2 + s) * h * ma + (3 * s2 - 2 * s3) * b + (s3 - s2) * h * mb
	m = (6 * s2 - 6 * s) / h * (a - b) + (3 * s2 - 4 * s + 1) * ma + (3 * s2 - 2 * s) * mb
	return
}

// The camera at time t, held at both ends. soft: from & to a standstill.
film_at :: proc(v: []Film_View, t: f32, soft: bool) -> Film_View {
	n := len(v)
	if n == 0 do return {dist = 1}
	if t <= v[0].time || n == 1 do return v[0]
	if t >= v[n - 1].time do return v[n - 1]
	i := stretch_at(v, t)
	h := max(v[i + 1].time - v[i].time, 1e-6)
	p, _ := curve(parts(v[i]), film_slope(v, i, soft), parts(v[i + 1]), film_slope(v, i + 1, soft), h, (t - v[i].time) / h)
	return of_parts(t, p)
}

// The view before time t, & not the last.
@(private = "file")
stretch_at :: proc(v: []Film_View, t: f32) -> (i: int) {
	for i < len(v) - 2 && t >= v[i + 1].time do i += 1
	return
}

// Seconds from one view to the next that look unhurried: a turn of 15 degrees
// a second, a third of the distance a second.
film_pace :: proc(a, b: Film_View) -> f32 {
	return clamp(effort(a, b), 1.5, 12)
}

@(private = "file")
effort :: proc(a, b: Film_View) -> f32 {
	turned := math.to_degrees(max(abs(b.yaw - a.yaw) * math.cos(0.5 * (a.pitch + b.pitch)), abs(b.pitch - a.pitch))) / 15
	moved := orbit_position(film_orbit(b, 0)) - orbit_position(film_orbit(a, 0))
	went := math.sqrt(moved.x * moved.x + moved.y * moved.y + moved.z * moved.z) / (0.33 * max(min(a.dist, b.dist), MIN_DIST))
	return max(turned, went)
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
	for &q in v {
		q.time *= k
		q.slope /= k
	}
}

// ---- bending the way

// A view on the way at time t that changes nothing of it: something to hold
// it by. Its index; -1: there is no room for one there.
film_insert :: proc(v: ^[dynamic]Film_View, t: f32, soft: bool) -> int {
	n := len(v)
	if n < 2 || n >= FILM_MOST do return -1
	i := stretch_at(v[:], t)
	if t < v[i].time + FILM_MIN_GAP || t > v[i + 1].time - FILM_MIN_GAP do return -1
	h := v[i + 1].time - v[i].time
	ma, mb := film_slope(v[:], i, soft), film_slope(v[:], i + 1, soft)
	p, m := curve(parts(v[i]), ma, parts(v[i + 1]), mb, h, (t - v[i].time) / h)
	// its neighbours would find another slope with it there
	if i > 0 || !soft do v[i].bent, v[i].slope = true, ma
	if i + 1 < n - 1 || !soft do v[i + 1].bent, v[i + 1].slope = true, mb
	new := of_parts(t, p)
	new.bent, new.slope = true, m
	inject_at(v, i + 1, new)
	return i + 1
}

// The view from `eye`, at what it looked at.
film_from :: proc(v: Film_View, eye: Vec3) -> Film_View {
	o := orbit_from_look(eye, v.target, DEFAULT_FOVY)
	q := v
	q.pitch = clamp(o.pitch, -PITCH_LIMIT, PITCH_LIMIT)
	q.dist = max(o.dist, MIN_DIST)
	q.yaw = o.yaw - math.TAU * math.round((o.yaw - v.yaw) / math.TAU)
	return q
}

// Where the curve is pulled to before & behind view k: the handles of a Bezier
// curve. ok is false where there is none.
film_handle :: proc(v: []Film_View, k: int, behind, soft: bool) -> (at: Film_View, ok: bool) {
	n := len(v)
	if k < 0 || k >= n || n < 2 || k == (n - 1 if behind else 0) || soft && (k == 0 || k == n - 1) do return
	third := (v[k + 1].time - v[k].time if behind else v[k - 1].time - v[k].time) / 3
	return of_parts(v[k].time + third, parts(v[k]) + film_slope(v, k, soft) * third), true
}

// That handle's eye taken to `eye`; the other one goes the other way.
film_bend :: proc(v: []Film_View, k: int, behind, soft: bool, eye: Vec3) {
	was, ok := film_handle(v, k, behind, soft)
	if !ok do return
	third := was.time - v[k].time
	m := film_slope(v, k, soft) + (parts(film_from(was, eye)) - parts(was)) / third
	v[k].bent, v[k].slope = true, m
}

// Views a to b laid on one curve, the one that comes nearest to where they
// are; the ends stay, & so does how the camera comes in & goes on. amount: 0 as
// it was, 1 all the way.
film_smooth :: proc(v: []Film_View, a, b: int, amount: f32, soft: bool) {
	n := len(v)
	if a < 0 || b >= n || b - a < 2 do return
	h := v[b].time - v[a].time
	pa, pb := parts(v[a]), parts(v[b])
	chord := (pb - pa) / h
	slopes := make([]Parts, n, context.temp_allocator)
	for &m, k in slopes do m = film_slope(v, k, soft)

	// the slopes at the ends: what lies outside has a say in them, a
	// standstill too, else they are free
	whole := a == 0 && b == n - 1
	round := whole && !soft && film_loops(v)
	fixed_a, fixed_b := a > 0 || soft, b < n - 1 || soft
	ma, mb := slopes[a], slopes[b]
	base :: proc(s, h: f32) -> (alpha, beta: f32) {
		return h * (s * s * s - 2 * s * s + s), h * (s * s * s - s * s)
	}
	if !fixed_a || !fixed_b do for c in 0 ..< len(Parts) {
		// least squares, leaning a little to the straight way where the views do not say
		lean := 1e-3 * h * h
		aa, ab, bb, ya, yb := lean, f32(0), lean, lean * chord[c], lean * chord[c]
		if fixed_a do ya = lean * ma[c]
		if fixed_b do yb = lean * mb[c]
		for k in a + 1 ..< b {
			s := (v[k].time - v[a].time) / h
			al, be := base(s, h)
			y := parts(v[k])[c] - ((2 * s * s * s - 3 * s * s + 1) * pa[c] + (3 * s * s - 2 * s * s * s) * pb[c])
			aa, ab, bb = aa + al * al, ab + al * be, bb + be * be
			ya, yb = ya + al * y, yb + be * y
		}
		switch {
		case round:
			ma[c] = (ya + yb) / (aa + 2 * ab + bb)
			mb[c] = ma[c]
		case fixed_a: mb[c] = (yb - ab * ma[c]) / bb
		case fixed_b: ma[c] = (ya - ab * mb[c]) / aa
		case:
			det := aa * bb - ab * ab
			ma[c], mb[c] = (ya * bb - yb * ab) / det, (yb * aa - ya * ab) / det
		}
	}
	for k in a ..= b {
		p, m := curve(pa, ma, pb, mb, h, (v[k].time - v[a].time) / h)
		was := parts(v[k])
		t := v[k].time
		if k > a && k < b do v[k] = of_parts(t, was + (p - was) * amount)
		v[k].bent, v[k].slope = true, slopes[k] + (m - slopes[k]) * amount
	}
}

// Views a to b at times that have the camera go at one pace; when it passes
// the first & the last of them stays.
film_even :: proc(v: []Film_View, a, b: int, soft: bool) {
	if a < 0 || b >= len(v) || b - a < 2 do return
	far := make([]f32, b - a + 1, context.temp_allocator) // up to each view
	STEPS :: 24
	for k in a ..< b {
		sum: f32
		last := v[k]
		for i in 1 ..= STEPS {
			q := film_at(v, math.lerp(v[k].time, v[k + 1].time, f32(i) / STEPS), soft)
			sum += effort(last, q)
			last = q
		}
		far[k - a + 1] = far[k - a] + sum
	}
	all, from, h := far[b - a], v[a].time, v[b].time - v[a].time
	if all <= 1e-6 do return
	was := make([]f32, len(v), context.temp_allocator)
	for q, k in v do was[k] = q.time
	// a rest keeps the least there may be between two views
	spare := h - FILM_MIN_GAP * f32(b - a)
	if spare <= 0 do return
	for k in a + 1 ..< b do v[k].time = from + FILM_MIN_GAP * f32(k - a) + spare * far[k - a] / all
	for k in a ..= b do if v[k].bent {
		lo, hi := max(k - 1, a), min(k + 1, b)
		v[k].slope *= (was[hi] - was[lo]) / max(v[hi].time - v[lo].time, 1e-6)
	}
}

// ---- moves for those who do not want to frame anything

Film_Move :: enum {
	Circle,    // once round
	Rise,      // from low & near to over it all
	Fly_In,    // from afar to near
	Advance,   // straight on, until it is stopped: the viewer flies it, film_ahead
	Hook,      // low & in, then up a slope until it looks down
	Pull_Back, // from a detail to all of it
	Spiral,    // round & round, higher & wider
	Fly_Over,  // straight across it
	Slide,     // sideways past it
	Wander,    // the tour's flight (cpu/tour.odin)
}

// A view of a move, seen from where it starts.
@(private = "file")
Leg :: struct {
	time:  f32, // seconds from the start
	turn:  f32, // degrees
	pitch: f32, // degrees, what it comes to
	far:   f32, // times the distance
	along: f32, // what is looked at goes on by so many distances
	aside: f32, // & to the right
}

@(private = "file")
fly :: proc(v: ^[dynamic]Film_View, from: Film_View, legs: ..Leg) {
	ahead, right := headings(from.yaw)
	for l in legs do append(v, Film_View{
		time = from.time + l.time, target = from.target + (ahead * l.along + right * l.aside) * from.dist,
		yaw = from.yaw + math.to_radians(l.turn), pitch = math.to_radians(l.pitch), dist = max(from.dist * l.far, MIN_DIST),
	})
}

// Level: where a camera at this yaw looks, & its right.
@(private = "file")
headings :: proc(yaw: f32) -> (ahead, right: Vec3) {
	return {-math.sin(yaw), 0, -math.cos(yaw)}, {math.cos(yaw), 0, -math.sin(yaw)}
}

// A film of its own, round what `cam` looks at; the tour's from its own middle.
film_move :: proc(move: Film_Move, cam: Orbit, tour: Tour) -> (v: [dynamic]Film_View, soft: bool) {
	o := film_view(cam, 0)
	seen := math.to_degrees(cam.pitch)
	switch move {
	case .Circle:
		for k in 0 ..= 8 do fly(&v, o, {2.5 * f32(k), 45 * f32(k), clamp(seen, 8, 60), 1, 0, 0})
		return v, false // it can run on
	case .Rise:      fly(&v, o, {0, -70, 5, 0.55, 0, 0}, {4, -35, 14, 0.7, 0, 0}, {10, 0, clamp(seen, 30, 60), 1.15, 0, 0})
	case .Fly_In:    fly(&v, o, {0, -75, clamp(seen + 15, 25, 65), 1.6, 0, 0}, {8, 0, clamp(seen, 8, 40), 0.5, 0, 0})
	case .Advance:
		append(&v, o)
		fly(&v, o, {8, 0, seen, 1, 8 * FILM_AHEAD, 0})
	case .Hook:      fly(&v, o, {0, -40, 14, 1.5, 0, 0}, {4.5, -25, 9, 0.75, 0, 0}, {8, 10, 42, 0.7, 0, 0}, {12, 60, 80, 1.1, 0, 0})
	case .Pull_Back: fly(&v, o, {0, 25, clamp(seen - 15, 6, 40), 0.45, 0, 0}, {9, 0, clamp(seen, 15, 60), 1.15, 0, 0})
	case .Spiral:    for k in 0 ..= 12 do fly(&v, o, {1.7 * f32(k), 45 * f32(k), 8 + 47 * f32(k) / 12, 0.6 + 0.6 * f32(k) / 12, 0, 0})
	case .Fly_Over:  fly(&v, o, {0, 0, clamp(seen, 28, 60), 0.8, -1.1, 0}, {5, 0, clamp(seen, 28, 60), 0.8, 0, 0}, {10, 0, clamp(seen, 28, 60), 0.8, 1.1, 0})
	case .Slide:     fly(&v, o, {0, 0, clamp(seen, 4, 60), 0.8, 0, -0.55}, {9, 0, clamp(seen, 4, 60), 0.8, 0, 0.55})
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

// The film up to view k & the move from there on, in the place of what came
// after. It starts just where view k is & as fast as the camera comes in, so
// nothing shows where the one ends & the other begins. false: too many views.
film_go_on :: proc(v: ^[dynamic]Film_View, k: int, move: Film_Move, tour: Tour) -> bool {
	if k < 0 || k >= len(v) do return false
	o := v[k]
	seen := math.to_degrees(o.pitch)
	next := make([dynamic]Film_View, context.temp_allocator)
	switch move {
	case .Circle:    for i in 1 ..= 8 do fly(&next, o, {2.5 * f32(i), 45 * f32(i), seen, 1, 0, 0})
	case .Rise:      fly(&next, o, {4, 25, math.lerp(seen, clamp(seen + 30, 45, 72), f32(0.4)), 1.15, 0, 0}, {10, 65, clamp(seen + 30, 45, 72), 1.6, 0, 0})
	case .Fly_In:    fly(&next, o, {8, 60, clamp(seen - 10, 8, 40), 0.4, 0, 0})
	case .Advance:   fly(&next, o, {8, 0, seen, 1, 8 * FILM_AHEAD, 0})
	case .Hook:      fly(&next, o, {4, 12, max(min(seen, 9), 0.4 * seen), 0.6, 0, 0}, {7.5, 45, 42, 0.6, 0, 0}, {11.5, 95, 80, 0.95, 0, 0})
	case .Pull_Back: fly(&next, o, {9, -35, clamp(seen + 12, 15, 60), 3, 0, 0})
	case .Spiral:    for i in 1 ..= 12 do fly(&next, o, {1.7 * f32(i), 45 * f32(i), math.lerp(seen, max(seen, 55), f32(i) / 12), 1 + 0.7 * f32(i) / 12, 0, 0})
	case .Fly_Over:  fly(&next, o, {5, 0, clamp(seen, 25, 60), 1, 1.1, 0}, {10, 0, clamp(seen, 25, 60), 1, 2.2, 0})
	case .Slide:     fly(&next, o, {9, 0, seen, 1, 0, 1.1})
	case .Wander:
		N :: 16
		length := min(tour.lap, 60)
		t0 := tour_time_near(tour, 0, orbit_position(film_orbit(o, 0))) + 0.08 * length
		last, start := o, o.time
		for i in 0 ..= N {
			q := film_view(tour_orbit(tour, t0 + length * f32(i) / N), 0)
			q.yaw -= math.TAU * math.round((q.yaw - last.yaw) / math.TAU)
			if i == 0 do start += film_pace(o, q)
			q.time = start + length * f32(i) / N
			append(&next, q)
			last = q
		}
	}
	if k + 1 + len(next) > FILM_MOST || next[len(next) - 1].time > FILM_MAX do return false
	resize(v, k + 1)
	append(v, ..next[:])
	// a way given by hand goes on through it, unless the move turns against it
	if q := &v[k]; q.bent {
		d, _ := rate(v[:], k)
		for &m, c in q.slope do m = 0 if m * d[c] <= 0 else math.sign(m) * min(abs(m), 3 * abs(d[c]))
	}
	return true
}

// ---- a flight straight on, steered as it goes

FILM_AHEAD :: f32(0.1) // distances a second

Film_Ahead :: struct {
	on:         bool,
	eye:        Vec3,
	yaw, pitch: f32, // where the camera looks
	to:         [2]f32, // yaw & pitch it is steered to
	dist:       f32,
	speed:      f32, // metres a second, now
	wanted:     f32, // & what it comes to
	last:       Film_View, // the last one kept
	before:     Film_View, // a moment ago
	turning:    bool,
}

film_ahead :: proc(from: Film_View, moving: bool) -> Film_Ahead {
	speed := FILM_AHEAD * from.dist
	return {true, orbit_position(film_orbit(from, 0)), from.yaw, from.pitch, {from.yaw, from.pitch}, from.dist, speed if moving else 0, speed, from, from, false}
}

// A drag of dx, dy points turns it, softly; the wheel has it go faster.
film_steer :: proc(a: ^Film_Ahead, dx, dy, wheel: f32) {
	a.to.x -= dx * 0.004
	a.to.y = clamp(a.to.y + dy * 0.003, -0.35, PITCH_LIMIT)
	a.wanted = clamp(a.wanted * (1 + 0.12 * wheel), 0.1 * FILM_AHEAD * a.dist, 12 * FILM_AHEAD * a.dist)
}

// dt seconds on, at time t of the film. keep: a view belongs here, for the way
// to be flown again as it was.
film_advance :: proc(a: ^Film_Ahead, dt, t: f32) -> (now: Film_View, keep: bool) {
	k := 1 - math.exp(-1.8 * dt)
	a.yaw += (a.to.x - a.yaw) * k
	a.pitch += (a.to.y - a.pitch) * k
	a.speed += (a.wanted - a.speed) * k
	ahead, _ := headings(a.yaw)
	a.eye += ahead * a.speed * dt
	cp := math.cos(a.pitch)
	now = {time = t, target = a.eye - a.dist * Vec3{cp * math.sin(a.yaw), math.sin(a.pitch), cp * math.cos(a.yaw)}, yaw = a.yaw, pitch = a.pitch, dist = a.dist}
	// with how fast it goes, so that it is flown again just as it was
	now.bent, now.slope = true, (parts(now) - parts(a.before)) / max(dt, 1e-6)
	a.before = now
	since := t - a.last.time
	turned := abs(a.yaw - a.last.yaw) + abs(a.pitch - a.last.pitch)
	// where it begins to turn, too, or the turn would show before it
	was := a.turning
	a.turning = abs(a.to.x - a.yaw) + abs(a.to.y - a.pitch) > 0.01
	keep = since >= (1.5 if a.turning || was else 4) || since >= 0.75 && turned > math.to_radians(f32(10)) || since >= FILM_MIN_GAP && a.turning && !was
	if keep do a.last = now
	return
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
		for m in q.slope do sum += m
		if sum - sum != 0 || !(q.dist > 0) || q.dist - q.dist != 0 || abs(q.pitch) > PITCH_LIMIT + 1e-3 do return
		if i == 0 && q.time != 0 || i > 0 && !(q.time > f.views[i - 1].time) || q.time > FILM_MAX do return
	}
	append(&v, ..f.views)
	return v, s, true
}
