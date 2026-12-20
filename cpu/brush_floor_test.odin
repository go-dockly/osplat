package cpu

import "core:log"
import "core:math"
import "core:math/rand"
import "core:testing"

// 0067: the floor's k-d tree is the pass over every camera, with two focals
// (two camera models); one worked by hand.
@(test)
brush_floor_nearest_camera :: proc(t: ^testing.T) {
	rng := rand.create(670)
	context.random_generator = rand.default_random_generator(&rng)
	n := 300
	centres := make([][3]f64, n)
	defer delete(centres)
	focals := make([]f64, n)
	defer delete(focals)
	for i in 0 ..< n {
		centres[i] = {rand.float64_range(-40, 40), rand.float64_range(5, 30), rand.float64_range(-40, 40)}
		focals[i] = 2811.74 if i % 3 != 0 else 1200
	}
	fc := brush_floor_cameras(centres, focals)
	defer brush_floor_cameras_destroy(&fc)
	testing.expect_value(t, len(fc.groups), 2)
	off := 0
	for _ in 0 ..< 3000 {
		p := [3]f64{rand.float64_range(-50, 50), rand.float64_range(-5, 35), rand.float64_range(-50, 50)}
		if brush_floor(&fc, p) != brush_floor_brute(centres, focals, p) do off += 1
	}
	testing.expectf(t, off == 0, "%d of 3000 floors differ from the pass over every camera", off)

	one := brush_floor_cameras({{0, 0, 0}}, {1000})
	defer brush_floor_cameras_destroy(&one)
	testing.expect(t, abs(brush_floor(&one, {3, 4, 0}) - math.sqrt(0.1) * 5 / 1000) < 1e-15)
	testing.expect_value(t, brush_floor(&one, {3, 4, 0}, 0), 0)
	none: Floor_Cameras
	testing.expect_value(t, brush_floor(&none, {3, 4, 0}), 0)
}

// The record's fold: the floored scales and opacity (to f32), the floor
// cleared; no floor leaves it alone; a tiny scale stays finite.
@(test)
brush_floor_fold_record :: proc(t: ^testing.T) {
	p: Record
	p[R_POS] = 1
	p[R_OPACITY] = 0.4
	p[R_LOG_SCALE], p[R_LOG_SCALE + 1], p[R_LOG_SCALE + 2] = -5, -3, -1
	p[R_ROT + 3] = 1
	p[R_FLOOR] = 0.02
	q := p
	brush_floor_fold(&q)
	o, ls := brush_floored(0.4, {-5, -3, -1}, f64(f32(0.02)))
	testing.expect_value(t, q[R_FLOOR], 0)
	for j in 0 ..< 3 do testing.expectf(t, abs(f64(q[R_LOG_SCALE + j]) - ls[j]) < 1e-6, "axis %d: %v against %v", j, q[R_LOG_SCALE + j], ls[j])
	testing.expect(t, abs(sigmoid64(f64(q[R_OPACITY])) - o) < 1e-6)
	// s = e^-5 = 6.7 mm under a 2 cm floor: about 2.1 cm, thinned by about 0.32
	testing.expect(t, abs(math.exp(f64(q[R_LOG_SCALE])) - math.sqrt(math.exp(-10.0) + 0.0004)) < 1e-6)
	testing.expect(t, q[R_POS] == p[R_POS] && q[R_ROT + 3] == 1)

	r := p
	r[R_FLOOR] = 0
	s := r
	brush_floor_fold(&s)
	testing.expect(t, s == r)

	tiny := p
	tiny[R_LOG_SCALE] = -100
	brush_floor_fold(&tiny)
	for x in tiny do testing.expect(t, is_finite_f32(x))
	testing.expect(t, abs(f64(tiny[R_LOG_SCALE]) - math.ln(f64(f32(0.02)))) < 1e-5)
	testing.expect(t, sigmoid64(f64(tiny[R_OPACITY])) >= BRUSH_FLOOR_OPACITY_EPS * 0.99)
}

// Taken again at every refine while iter / steps is under 0.9.
@(test)
brush_floor_schedule :: proc(t: ^testing.T) {
	testing.expect(t, brush_floor_due(200, 30000))
	testing.expect(t, brush_floor_due(26800, 30000))
	testing.expect(t, !brush_floor_due(27000, 30000))
	testing.expect(t, !brush_floor_due(28400, 30000))
	taken := 0
	for s in 0 ..< 30000 do if brush_refine_due(s, 30000) && brush_floor_due(s, 30000) do taken += 1
	log.infof("floor: taken at %d refines of 30,000 steps", taken)
	testing.expect_value(t, taken, 134)
}
