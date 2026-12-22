package cpu

import "core:math"
import "core:math/linalg"
import "core:testing"

@(private = "file")
CUTS := [?]Cut {
	{kind = .Rect, centre = {3, -2}, half = {6, 4}, angle = 30},
	{kind = .Ellipse, centre = {0, 0}, half = {5, 5}, angle = 0},
	{kind = .Rect, centre = {-10, 4}, half = {20, 1.5}, angle = 120}, // a long strip
	{kind = .Ellipse, centre = {1, 1}, half = {0.6, 0.4}, angle = 250}, // a small one
}

// Two laps at 60 fps: the camera stays out past the cut's outline and above
// the ground, looks down at 15 to 35 degrees at a point inside the cut, and
// goes round one way only.
@(test)
tour_stays_round_the_cut :: proc(t: ^testing.T) {
	for c in CUTS {
		tr := tour_init(c, {}, 0, 1, 7)
		prev := tour_angle(tr, 0)
		for k in 0 ..< int(2 * tr.lap * 60) {
			s := f32(k) / 60
			eye, target := tour_pose(tr, s)
			testing.expectf(t, cut_measure(c, {eye.x, eye.z}) > 1.15, "%v at %.2f s: eye inside the cut (%.2f)", c.kind, s, cut_measure(c, {eye.x, eye.z}))
			testing.expectf(t, cut_measure(c, {target.x, target.z}) < 0.5, "%v at %.2f s: looks outside the cut's middle", c.kind, s)
			testing.expect(t, eye.y > tr.ground + 0.5, "under the ground")
			d := eye - target
			elev := math.to_degrees(math.asin(d.y / linalg.length(d)))
			testing.expectf(t, elev > 15 && elev < 35, "elevation %.1f", elev)
			a := tour_angle(tr, s)
			testing.expect(t, a > prev || k == 0, "went backwards")
			prev = a
		}
	}
}

// At 60 fps no frame jumps: the step stays near the mean speed (the swing
// and the breathing, ±40%), and changes little from frame to frame.
@(test)
tour_is_smooth :: proc(t: ^testing.T) {
	tr := tour_init(CUTS[0], {}, 0, 1, 7)
	perimeter := 2 * math.PI * math.sqrt(0.5 * (tr.rail.x * tr.rail.x + tr.rail.y * tr.rail.y))
	mean := perimeter / tr.lap / 60
	e0, _ := tour_pose(tr, 0)
	e1, _ := tour_pose(tr, 1.0 / 60)
	last := linalg.length(e1 - e0)
	for k in 2 ..< int(3 * tr.lap * 60) {
		e2, _ := tour_pose(tr, f32(k) / 60)
		step := linalg.length(e2 - e1)
		testing.expectf(t, step > 0.5 * mean && step < 1.6 * mean, "frame %d: step %.4f, mean %.4f", k, step, mean)
		testing.expectf(t, abs(step - last) < 0.01 * mean, "frame %d: the speed jumps %.5f", k, step - last)
		last = step
		e1 = e2
	}
}

// A lap later the camera is somewhere else: the path does not repeat.
@(test)
tour_laps_differ :: proc(t: ^testing.T) {
	tr := tour_init(CUTS[1], {}, 0, 0, 5)
	for k in 0 ..< 10 {
		s := f32(k) * 7.3
		a, _ := tour_pose(tr, s)
		b, _ := tour_pose(tr, s + tr.lap)
		testing.expectf(t, linalg.length(a - b) > 0.05, "t %.1f: a lap later within %.3f", s, linalg.length(a - b))
	}
}

// Picking up from the user's view: the clock moves to where the rail
// passes the camera's side of the scene, not more than half a lap away.
@(test)
tour_picks_up_where_the_user_is :: proc(t: ^testing.T) {
	tr := tour_init(CUTS[0], {}, 0, 1, 7)
	look := Cut{centre = tr.centre, angle = tr.angle}
	for user in ([]f32{0, 1, 2.5, -2, 3.1}) {
		p := cut_world(look, tr.rail * 2 * [2]f32{math.cos(user), math.sin(user)})
		s := tour_time_near(tr, 40, {p.x, 9, p.y})
		d := tour_angle(tr, s) - user
		d -= 2 * math.PI * math.round(d / (2 * math.PI))
		testing.expectf(t, abs(d) < 1e-3, "user at %.2f rad: the rail at %.4f off", user, d)
		testing.expect(t, abs(s - 40) <= 0.6 * tr.lap, "too far round")
	}
}

// The viewer's side: a drag pauses it; after TOUR_IDLE it glides back from
// the user's camera with no jump, and is on the rail TOUR_GLIDE later.
@(test)
tour_hands_back :: proc(t: ^testing.T) {
	s := Tour_State{tour = tour_init(CUTS[0], {}, 0, 1, 7)}
	cam := orbit_frame({}, 10)
	tour_start(&s, cam)
	DT :: f32(1.0 / 60)
	for _ in 0 ..< 600 do cam = tour_update(&s, cam, DT, false)
	testing.expect(t, s.glide == 1, "not on the rail after 10 s")
	cam.yaw += 1 // the user turns it
	held := tour_update(&s, cam, DT, true)
	testing.expect(t, held == cam && s.paused, "the user's move not kept")
	for _ in 0 ..< int(TOUR_IDLE * 60) - 2 do testing.expect(t, tour_update(&s, cam, DT, false) == cam, "moved while paused")
	before := orbit_position(cam)
	first := orbit_position(tour_update(&s, cam, DT, false))
	for _ in 0 ..< 3 do first = orbit_position(tour_update(&s, cam, DT, false))
	testing.expectf(t, linalg.length(first - before) < 0.01, "jumped %.3f picking up", linalg.length(first - before))
	for _ in 0 ..< int(TOUR_GLIDE * 60) + 2 do cam = tour_update(&s, cam, DT, false)
	testing.expect(t, s.glide == 1 && !s.paused, "not back on the rail")
}

// --tour-radius: the camera keeps to the circle asked for (the breathing's
// 15%, and the slant of the look), round the cut's middle.
@(test)
tour_flies_the_radius :: proc(t: ^testing.T) {
	c := CUTS[0]
	tr := tour_init(c, {}, 0, 1, 7, TOUR_LAP, 12)
	for k in 0 ..< 500 {
		eye, _ := tour_pose(tr, f32(k) * 0.37)
		d := linalg.length([2]f32{eye.x, eye.z} - c.centre)
		testing.expectf(t, d > 12 * 0.84 && d < 12 * 1.16, "%.2f m from the middle", d)
	}
}
