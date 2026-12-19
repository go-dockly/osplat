package cpu

import "core:math"
import "core:math/rand"
import "core:slice"
import "core:testing"

// the percentile box against a sort, with Brush's indices worked by hand
@(test)
brush_bounds_sort :: proc(t: ^testing.T) {
	// 0..99 shuffled on x, 10 times that on y, and a NaN splat left out
	// (the f32 arithmetic matters at a few sizes only; 100 is not one).
	// Brush's 80% box in f32: (1 - 0.8) / 2 = 0.099999994, times 100 is
	// 9.9999994, truncated to 9; (1 + 0.8) / 2 times 100 is 90: the values 9
	// and 90
	n := 100
	pos := make([][3]f32, n + 1, context.temp_allocator)
	rng := rand.create(3)
	gen := rand.default_random_generator(&rng)
	perm := make([]int, n, context.temp_allocator)
	for i in 0 ..< n do perm[i] = i
	rand.shuffle(perm, gen)
	for i in 0 ..< n do pos[i] = {f32(perm[i]), 10 * f32(perm[i]), f32(i)}
	pos[n] = {math.nan_f32(), math.nan_f32(), math.nan_f32()}
	c, e := brush_bounds(pos, BRUSH_BOUND_PERCENTILE)
	lo := int((1 - f32(0.8)) / 2 * f32(n))
	hi := min(n - 1, int((1 + f32(0.8)) / 2 * f32(n)))
	testing.expectf(t, lo == 9 && hi == 90, "Brush's indices for n 100 at 0.8: %d and %d, worked by hand 9 and 90", lo, hi)
	testing.expectf(t, c.x == (9 + 90) / 2.0 && e.x == (90 - 9) / 2.0, "x: centre %v, half side %v; want 49.5 and 40.5", c.x, e.x)
	testing.expectf(t, c.y == 10 * c.x && e.y == 10 * e.x, "y: centre %v, half side %v", c.y, e.y)
	testing.expectf(t, brush_median_size(e) == 2 * e.z && e.z == e.x, "median size %v of half sides %v", brush_median_size(e), e)

	// random sizes against a full sort
	for trial in 0 ..< 20 {
		m := 1 + int(rand.uint32(gen) % 5000)
		p := make([][3]f32, m, context.temp_allocator)
		for &q in p do q = {rand.float32(gen) * 100 - 50, rand.float32(gen), rand.float32(gen) * rand.float32(gen)}
		cc, ee := brush_bounds(p, BRUSH_INIT_PERCENTILE)
		for a in 0 ..< 3 {
			v := make([]f32, m, context.temp_allocator)
			for q, i in p do v[i] = q[a]
			slice.sort(v)
			pc := f32(BRUSH_INIT_PERCENTILE)
			vl := v[int((1 - pc) / 2 * f32(m))]
			vh := v[min(m - 1, int((1 + pc) / 2 * f32(m)))]
			if cc[a] != (f64(vl) + f64(vh)) / 2 || ee[a] != (f64(vh) - f64(vl)) / 2 {
				testing.expectf(t, false, "trial %d (n %d), axis %d: box %v %v, sorted %v %v", trial, m, a, cc[a], ee[a], vl, vh)
			}
		}
	}
}

// the position's schedule: 2e-5 of the size at step 1, 2e-7 one step past the
// last, exponential between
@(test)
brush_position_schedule :: proc(t: ^testing.T) {
	size := 37.0
	steps := 30000
	l1 := brush_lr_position(1, steps, size)
	lend := brush_lr_position(steps + 1, steps, size)
	lmid := brush_lr_position(steps / 2 + 1, steps, size)
	testing.expectf(t, abs(l1 - 2e-5 * size) < 1e-15, "step 1: %v, want %v", l1, 2e-5 * size)
	testing.expectf(t, abs(lend - 2e-7 * size) < 1e-12 * size, "past the last: %v, want %v", lend, 2e-7 * size)
	testing.expectf(t, abs(lmid - 2e-6 * size) < 1e-12 * size, "half way: %v, want the geometric mean %v", lmid, 2e-6 * size)
	one := brush_lr_position(5, 1, size)
	testing.expectf(t, one == 2e-5 * size, "a one-step run holds the rate: %v", one)
}

// the rates: the colour's in RGB, the rest as Brush's config
@(test)
brush_rates :: proc(t: ^testing.T) {
	a := brush_adam(10)
	testing.expectf(t, abs(a.lr_colour - 5.641895835e-4) < 1e-12, "colour %v, want 2e-3 SH_C0", a.lr_colour)
	testing.expect(t, a.lr_log_scale == 5e-3 && a.lr_rotation == 2e-3 && a.lr_opacity == 0.012 && a.eps == 1e-15)
	testing.expect(t, abs(a.lr_position - 2e-4) < 1e-18)
	testing.expect(t, brush_lr_sh_rest() == 2e-4)
}

// Brush's start: a lattice of spacing 1 gives spheres of 0.5, clamped to a
// tenth of the box; the frame, colour and opacity as MCMC's
@(test)
brush_start :: proc(t: ^testing.T) {
	pts: [dynamic]Colmap_Point
	defer delete(pts)
	for x in 0 ..< 10 do for y in 0 ..< 10 do for z in 0 ..< 3 do append(&pts, Colmap_Point{xyz = {f64(x), f64(y), 2 * f64(z)}, rgb = {u8(x), u8(y), 200}})
	append(&pts, Colmap_Point{xyz = {4.5, 4.5, 30}, rgb = {1, 2, 3}}) // far above: its 2 nearest are ~26 away
	s := brush_points_to_splats(pts[:], 0)
	defer delete(s)
	testing.expect_value(t, len(s), len(pts))
	for k in 0 ..< len(pts) - 1 {
		sc := f64(s[k].scale.x)
		if abs(sc - 0.5) > 1e-3 {
			testing.expectf(t, false, "lattice point %d: scale %v, want (1 + 1) / 4", k, sc)
			break
		}
	}
	// the box of the middle 75%: x and y span 1..8 (indices 37 and 263 of 301),
	// the median side 7, so at most 0.7
	far := f64(s[len(pts) - 1].scale.x)
	testing.expectf(t, abs(far - 0.7) < 1e-3, "the far point: scale %v, want the clamp 0.1 x 7", far)
	p0 := s[1] // xyz (0, 0, 2) in COLMAP's RDF -> (0, 0, -2) in RUB
	testing.expectf(t, p0.pos == {0, 0, -2}, "frame: %v", p0.pos)
	testing.expect_value(t, p0.rgba >> 24, u32(128))
	testing.expect_value(t, p0.rgba & 0xffffff, u32(0) | u32(0) << 8 | u32(200) << 16)
	testing.expect(t, p0.rot == {0, 0, 0, 1})
}
