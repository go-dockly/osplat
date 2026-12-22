package cpu

// --tour: the orbit camera flies round the scene by itself, a screen saver
// to sit back and watch. With --cut the rail is an oval round the cut's
// footprint, along its axes; without one a circle round the scene's bounds.
//
// The path is a function of the tour's clock alone (tour_pose), smooth in
// every term: the angle round the rail goes at a lap every `lap` seconds,
// a little faster and slower in turn; the rail breathes in and out, the
// camera rises and sinks between about 18 and 32 degrees above the scene,
// and the point it looks at drifts round the middle. Each of these is a
// sine whose period is a different, unrelated share of the lap, so no two
// laps are the same and none repeats for a long while.

import "core:math"
import "core:math/linalg"

TOUR_LAP :: f32(36)        // seconds a lap at the mean speed (--tour-lap)
TOUR_IDLE :: f32(12)       // seconds without a drag or wheel before the tour goes on
TOUR_GLIDE :: f32(5)       // seconds to glide from where the camera is onto the rail
TOUR_SPEED_SWING :: f32(0.35) // radians the angle leads and lags by: ±17% of the speed
TOUR_ELEVATION :: f32(25)  // degrees above the scene's middle, on average
TOUR_MIN_SIDE :: f32(0.45) // the rail's short axis at least this share of its long one

Tour :: struct {
	centre:  [2]f32, // x, z of the middle
	angle:   f32,    // degrees: the rail's axes, as a cut's (cut_axes)
	rail:    [2]f32, // its half-axes along u and v
	drift:   [2]f32, // how far the point looked at wanders, along u and v
	ground:  f32,    // the scene's floor (y)
	look_y:  f32,    // the height looked at
	lap:     f32,    // seconds
}

// The rail round a cut, past its outline and far enough to keep the whole
// cut in view; or, with no cut, round the bounds. radius > 0: a circle that
// wide instead (--tour-radius).
tour_init :: proc(cut: Cut, center: Vec3, extent: f32, ground, top: f32, lap := TOUR_LAP, radius: f32 = 0) -> Tour {
	t := Tour{ground = ground, lap = lap if lap > 0 else TOUR_LAP}
	if cut.kind != .None {
		t.centre = cut.centre
		t.angle = cut.angle
		// half an oval that follows the cut's shape, half a circle that frames
		// all of it: a long cut still gets a long rail, but the camera never
		// comes so close on the short side that the near edge fills the view
		size := max(cut.half.x, cut.half.y, 0.5)
		out := f32(1.75) if cut.kind == .Rect else f32(1.5)
		follow := cut.half * out + 0.25 * size
		frame := 1.9 * size * (f32(1.2) if cut.kind == .Rect else 1)
		t.rail = 0.5 * (follow + frame)
		t.drift = 0.1 * cut.half // inside a long, narrow cut too
	} else {
		t.centre = {center.x, center.z}
		r := max(extent * 1.3, 2)
		t.rail = {r, r}
		t.drift = 0.05 * t.rail
	}
	if radius > 0 {
		// where the drone flew: round the cut's middle, or the origin, which
		// the collector puts where the cameras looked
		t.centre = cut.centre if cut.kind != .None else {0, 0}
		t.rail = {radius, radius}
		t.drift = 0.05 * t.rail
	}
	long := max(t.rail.x, t.rail.y)
	t.rail = {max(t.rail.x, TOUR_MIN_SIDE * long), max(t.rail.y, TOUR_MIN_SIDE * long)}
	height := max(top - ground, 1)
	t.look_y = ground + 0.3 * height
	return t
}

@(private = "file")
wave :: proc(t, period_laps, phase: f32, lap: f32) -> f32 {
	return math.sin(2 * math.PI * t / (period_laps * lap) + phase)
}

// The angle round the rail at time t: always forward (its rate swings by
// ±TOUR_SPEED_SWING / 2 of the mean, never to 0).
tour_angle :: proc(tr: Tour, t: f32) -> f32 {
	w := 2 * math.PI / tr.lap
	return w * t + TOUR_SPEED_SWING * math.sin(0.5 * w * t + 0.7)
}

@(private = "file")
tour_angle_rate :: proc(tr: Tour, t: f32) -> f32 {
	w := 2 * math.PI / tr.lap
	return w * (1 + 0.5 * TOUR_SPEED_SWING * math.cos(0.5 * w * t + 0.7))
}

// Where the camera is and what it looks at, t seconds into the tour.
tour_pose :: proc(tr: Tour, t: f32) -> (eye, target: Vec3) {
	a := tour_angle(tr, t)
	breathe := 1 + 0.10 * wave(t, 0.61, 1.3, tr.lap) + 0.05 * wave(t, 0.27, 0, tr.lap)
	l := tr.rail * breathe * [2]f32{math.cos(a), math.sin(a)}
	look := Cut{centre = tr.centre, angle = tr.angle}
	drift := tr.drift * [2]f32{wave(t, 0.83, 0.2, tr.lap), wave(t, 1.13, 2.1, tr.lap)}
	tc := cut_world(look, drift)
	target = {tc.x, tr.look_y, tc.y}
	p := cut_world(look, l)
	elev := TOUR_ELEVATION + 5 * wave(t, 0.73, 0.4, tr.lap) + 2 * wave(t, 0.31, 2, tr.lap)
	r := linalg.length(p - tc)
	y := max(tr.look_y + r * math.tan(math.to_radians(elev)), tr.ground + 0.5)
	eye = {p.x, y, p.y}
	return
}

tour_orbit :: proc(tr: Tour, t: f32, fovy_deg := DEFAULT_FOVY) -> Orbit {
	eye, target := tour_pose(tr, t)
	return orbit_from_look(eye, target, fovy_deg)
}

// The tour's clock near t at which the rail passes where `eye` is (round
// the middle): to pick up again from the user's view, not swing round to
// where the clock had got to.
tour_time_near :: proc(tr: Tour, t: f32, eye: Vec3) -> f32 {
	look := Cut{centre = tr.centre, angle = tr.angle}
	l := cut_local(look, {eye.x, eye.z})
	want := math.atan2(l.y / tr.rail.y, l.x / tr.rail.x)
	s := t
	for _ in 0 ..< 6 {
		d := want - tour_angle(tr, s)
		d -= 2 * math.PI * math.round(d / (2 * math.PI)) // the nearest turn
		s += d / tour_angle_rate(tr, s)
	}
	return s
}

// From a to b by k in [0, 1]: yaw the short way, distance by ratio.
orbit_mix :: proc(a, b: Orbit, k: f32) -> Orbit {
	dy := b.yaw - a.yaw
	dy -= 2 * math.PI * math.round(dy / (2 * math.PI))
	return {
		target   = linalg.lerp(a.target, b.target, k),
		yaw      = a.yaw + dy * k,
		pitch    = math.lerp(a.pitch, b.pitch, k),
		dist     = math.exp(math.lerp(math.ln(max(a.dist, MIN_DIST)), math.ln(max(b.dist, MIN_DIST)), k)),
		fovy_deg = b.fovy_deg,
	}
}

// 0 to 1 with no jolt at either end
smootherstep :: proc(k: f32) -> f32 {
	x := clamp(k, 0, 1)
	return x * x * x * (x * (6 * x - 15) + 10)
}

// The viewer's side: on or off (T), paused while the user drives, the
// clock, and the glide onto the rail.
Tour_State :: struct {
	tour:   Tour,
	on:     bool,
	paused: bool, // the user has the camera
	idle:   f32,  // seconds since their last drag or wheel
	t:      f32,
	glide:  f32,  // 0 to 1 onto the rail; 1: on it
	from:   Orbit,
}

// Starts (or picks up) the tour from the camera as it is now.
tour_start :: proc(s: ^Tour_State, cam: Orbit) {
	s.on, s.paused, s.idle = true, false, 0
	s.t = tour_time_near(s.tour, s.t, orbit_position(cam))
	s.glide = 0
	s.from = cam
}

// One frame: dt seconds, whether the user moved the camera themselves. The
// camera to draw with.
tour_update :: proc(s: ^Tour_State, cam: Orbit, dt: f32, user_moved: bool) -> Orbit {
	if !s.on do return cam
	if user_moved {
		s.paused, s.idle = true, 0
		return cam
	}
	if s.paused {
		s.idle += dt
		if s.idle < TOUR_IDLE do return cam
		tour_start(s, cam)
	}
	s.t += dt
	on_rail := tour_orbit(s.tour, s.t, cam.fovy_deg)
	if s.glide >= 1 do return on_rail
	s.glide = min(s.glide + dt / TOUR_GLIDE, 1)
	return orbit_mix(s.from, on_rail, smootherstep(s.glide))
}
