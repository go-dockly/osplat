package cpu

import "core:math"
import "core:testing"

@(private = "file")
near_eq :: proc(a, b: f32, eps: f32 = 1e-4) -> bool {
	return abs(a - b) <= eps * max(1, abs(a), abs(b))
}

@(private = "file")
project :: proc(m: Mat4, p: Vec3) -> [4]f32 {
	return m * [4]f32{p.x, p.y, p.z, 1}
}

// The target sits straight ahead at -dist, the eye at the origin: the
// convention the splat shader's Jacobian (tv.z < 0 in front) is written for.
@(test)
look_at_puts_target_ahead :: proc(t: ^testing.T) {
	o := orbit_from_look({3, 2, 5}, {1, 0, -1}, 40)
	v := orbit_view(o)
	eye := project(v, orbit_position(o))
	tgt := project(v, o.target)
	testing.expect(t, near_eq(eye.x, 0) && near_eq(eye.y, 0) && near_eq(eye.z, 0), "eye at origin")
	testing.expect(t, near_eq(tgt.x, 0) && near_eq(tgt.y, 0), "target on the axis")
	testing.expect(t, near_eq(tgt.z, -o.dist), "target at -dist")
	// world up stays up on screen
	above := project(v, o.target + {0, 1, 0})
	testing.expect(t, above.y > 0, "up is up")
}

// orbit_from_look then orbit_position gives back the position: a sandtable
// camera typed in lands where it was.
@(test)
orbit_round_trip :: proc(t: ^testing.T) {
	cases := [][2]Vec3{{{10, 4.5, 10}, {0, 0, 0}}, {{-3, 1, 2}, {1, 1, 1}}, {{0.5, -2, -7}, {0, 0, 0}}}
	for c in cases {
		o := orbit_from_look(c[0], c[1], 40)
		p := orbit_position(o)
		for k in 0 ..< 3 do testing.expectf(t, near_eq(p[k], c[0][k]), "axis %d: %v vs %v", k, p, c[0])
	}
}

// Same formula as sandtable's frame_camera.
@(test)
frame_matches_sandtable :: proc(t: ^testing.T) {
	o := orbit_frame({1, 2, 3}, 10)
	p := orbit_position(o)
	want := Vec3{1 + 16, 2 + 16 * 0.45, 3 + 16}
	for k in 0 ..< 3 do testing.expect(t, near_eq(p[k], want[k]))
	testing.expect(t, orbit_frame({}, 0.1).dist > 1.99, "tiny clouds get a 2 unit distance")
}

@(test)
drag_and_zoom :: proc(t: ^testing.T) {
	o := Orbit{dist = 10, fovy_deg = 40}
	orbit_drag(&o, 100, 0)
	testing.expect(t, near_eq(o.yaw, -0.5), "100 px = -0.5 rad yaw")
	orbit_drag(&o, 0, 10000)
	testing.expect(t, o.pitch == PITCH_LIMIT, "pitch clamps")
	orbit_zoom(&o, 1)
	testing.expect(t, near_eq(o.dist, 9), "one wheel notch = 10% closer")
	orbit_zoom(&o, 100)
	testing.expect(t, o.dist == MIN_DIST, "never through the target")
}

// WebGPU depth: near -> 0, far -> 1, and x/y the same as an OpenGL projection
// (the splat shader takes its focal lengths from proj[0][0] and proj[1][1]).
@(test)
perspective_zero_to_one :: proc(t: ^testing.T) {
	near, far := f32(0.1), f32(100)
	p := perspective(40, 16.0 / 9.0, near, far)
	a := project(p, {0, 0, -near})
	b := project(p, {0, 0, -far})
	testing.expect(t, near_eq(a.z / a.w, 0), "near at 0")
	testing.expect(t, near_eq(b.z / b.w, 1), "far at 1")
	f := 1 / math.tan(math.to_radians(f32(20)))
	testing.expect(t, near_eq(p[1, 1], f), "fy as raylib")
	testing.expect(t, near_eq(p[0, 0], f * 9.0 / 16.0), "fx as raylib")
	// a point on the top edge of the frustum lands on y = 1
	z := f32(-5)
	top := project(p, {0, -z * math.tan(math.to_radians(f32(20))), z})
	testing.expect(t, near_eq(top.y / top.w, 1), "top edge")
	// Odin indexes [row, col]: row 3 is w, and w = -z_view
	testing.expect(t, p[3, 2] == -1 && p[3, 3] == 0, "w = -z")
}

@(test)
ortho_zero_to_one :: proc(t: ^testing.T) {
	m := ortho(-4, 4, -2, 2, 1, 21)
	a := project(m, {4, 2, -1})
	b := project(m, {-4, -2, -21})
	testing.expect(t, near_eq(a.x, 1) && near_eq(a.y, 1) && near_eq(a.z, 0))
	testing.expect(t, near_eq(b.x, -1) && near_eq(b.y, -1) && near_eq(b.z, 1))
}

@(test)
clip_planes_as_sandtable :: proc(t: ^testing.T) {
	n, f := clip_planes(10, false, 0)
	testing.expect(t, near_eq(n, 0.05) && near_eq(f, 400))
	n, f = clip_planes(1, false, 0)
	testing.expect(t, near_eq(n, 0.01) && near_eq(f, 100), "floors")
	n, f = clip_planes(10, true, 100)
	testing.expect(t, near_eq(n, 60) && near_eq(f, 140))
}

// Same answers as sandtable's bench on a known list.
@(test)
summary_quantiles :: proc(t: ^testing.T) {
	ms: [100]f64
	for i in 0 ..< 100 do ms[i] = f64(100 - i) // 100 .. 1, unsorted
	s := summarize(ms[:])
	testing.expect_value(t, s.frames, 100)
	testing.expect_value(t, s.mean_ms, 50.5)
	testing.expect_value(t, s.p50_ms, 51) // round(0.5 * 99) = 50 -> 51
	testing.expect_value(t, s.p95_ms, 95) // round(0.95 * 99) = 94 -> 95
	testing.expect_value(t, s.p99_ms, 99)
	testing.expect_value(t, s.max_ms, 100)
	testing.expect_value(t, summarize(nil).frames, 0)
}

@(test)
rolling_window :: proc(t: ^testing.T) {
	r: Rolling
	for i in 0 ..< 300 do rolling_push(&r, f64(i))
	s := rolling_summary(&r)
	testing.expect_value(t, s.frames, 256)
	testing.expect_value(t, s.max_ms, 299)
	testing.expect_value(t, quantile([]f64{44}, 0.95), 44)
	rolling_clear(&r)
	testing.expect_value(t, rolling_summary(&r).frames, 0)
}
