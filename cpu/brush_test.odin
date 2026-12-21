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

// Brush's noise: the fade, the clamp, the draw, and in mcmc_adam_step only
// the view's splats, by the opacity before the update
@(test)
brush_noise_terms :: proc(t: ^testing.T) {
	testing.expect(t, brush_fade(0) == 1)
	f1 := brush_fade(0.01)
	testing.expectf(t, abs(f1 - math.pow(0.99, 150)) < 1e-14, "fade at 0.01: %v, want 0.99^150 = %v", f1, math.pow(0.99, 150))
	testing.expectf(t, abs(brush_fade(0.05) - math.pow(0.95, 150)) < 1e-16, "fade at 0.05: %v", brush_fade(0.05))
	testing.expect(t, brush_fade(1) == 0 && brush_fade(1.5) == 0)
	e := noise_normal3(7, 3, 11)
	d := brush_noise(0, 2, 1e9, 7, 3, 11)
	testing.expectf(t, d == 2 * e, "unclamped at opacity 0: %v, want 2 x %v", d, e)
	c := brush_noise_shaped(0, 1, 0.5, {2, -3, 0.25})
	testing.expectf(t, c == {0.5, -0.5, 0.25}, "clamped: %v", c)

	// three splats, rates 0: only the noise moves; splat 1 culled
	P :: TRAIN_PARAMS
	n := 3
	params := make([]f64, n * P, context.temp_allocator)
	grads := make([]f64, n * P, context.temp_allocator)
	m := make([]f64, n * P, context.temp_allocator)
	v := make([]f64, n * P, context.temp_allocator)
	for i in 0 ..< n {
		params[i * P + 6] = 1 // rotation
		params[i * P + 10] = -4.0 + f64(i) // opacity logit
		grads[i * P + 10] = 5 // the update would move the opacity: the fade must not see it
	}
	start := make([]f64, n * P, context.temp_allocator)
	copy(start, params)
	a := Adam{beta1 = 0.9, beta2 = 0.999, eps = 1e-15, lr_opacity = 0.5}
	mc := Mcmc{brush_noise = true, noise_lr = BRUSH_NOISE_WEIGHT, noise_rate = 0.01, noise_clamp = 1e9}
	vis := []bool{true, false, true}
	mcmc_adam_step(a, mc, 4, n, params, grads, m, v, vis, nil)
	for i in 0 ..< n {
		o := 1 / (1 + math.exp(-start[i * P + 10]))
		want: [3]f64
		if vis[i] do want = brush_noise(o, 0.01 * BRUSH_NOISE_WEIGHT, 1e9, u32(i), 4, 0)
		for k in 0 ..< 3 do testing.expectf(t, abs(params[i * P + k] - want[k]) < 1e-15, "splat %d axis %d: moved %v, want %v (culled %v)", i, k, params[i * P + k], want[k], !vis[i])
	}
}

// the refine weight: on a 1 x 1 image with one splat it is the splat's
// centre gradient (tested against finite differences in blend_test) times
// (w, h), over the pixel's alpha
@(test)
brush_refine_weight_one_pixel :: proc(t: ^testing.T) {
	s := []Blend_Splat{{centre = {0.8, 0.3}, conic = {0.9, 0.2, 0.5}, colour = {0.9, 0.2, 0.1}, opacity = 0.7, radius = 3}}
	order := []u32{0}
	img, px := blend_forward(s, order, 1, 1, {0.1, 0.1, 0.1}, 0.99, context.temp_allocator)
	_ = img
	dl := [][3]f64{{0.3, -0.2, 0.5}}
	grads := make([]Blend_Grad, 1, context.temp_allocator)
	refine := make([]f64, 1, context.temp_allocator)
	blend_backward(s, order, 1, 1, {0.1, 0.1, 0.1}, 0.99, px, dl, grads, refine)
	a := 1 - px[0].T
	want := math.sqrt(grads[0].centre.x * grads[0].centre.x + grads[0].centre.y * grads[0].centre.y) / a
	testing.expectf(t, want > 0 && abs(refine[0] - want) < 1e-12 * want, "refine %v, want |dL/dcentre| / alpha %v", refine[0], want)
}

// the extent: where the splat's alpha falls to 1/255, found by scanning
@(test)
brush_extent_scan :: proc(t: ^testing.T) {
	s := Blend_Splat{conic = {0.08, 0.03, 0.02}, opacity = 0.6}
	w, h := 200, 100
	// the half width on x of the ellipse o exp(power) = 1/255, power = -0.5 (a x² + c y²) - b x y
	half_x, half_y: f64
	for k in 0 ..< 400000 {
		th := f64(k) / 400000 * 2 * math.PI
		ux, uy := math.cos(th), math.sin(th)
		q := s.conic[0] * ux * ux + s.conic[2] * uy * uy + 2 * s.conic[1] * ux * uy
		r := math.sqrt(2 * math.ln(255 * s.opacity) / q)
		half_x = max(half_x, abs(r * ux))
		half_y = max(half_y, abs(r * uy))
	}
	want := max(half_x / f64(w), half_y / f64(h))
	got := brush_screen_extent(s, w, h)
	testing.expectf(t, abs(got - want) < 1e-6 * want, "extent %v, scanned %v", got, want)
	testing.expect(t, brush_screen_extent({conic = {1, 0, 1}, opacity = 0.5 / 255}, w, h) == 0)
	testing.expect(t, brush_screen_extent({conic = {1, 1, 1}, opacity = 0.5}, w, h) == 0)
}

// the record: a max of the weights, a count of the steps seen, the most
// extent; not finite to 0, huge held at 1e32; the culled untouched
@(test)
brush_record_steps :: proc(t: ^testing.T) {
	r := brush_record_make(5, context.temp_allocator)
	vis := []bool{true, true, false, true, true}
	brush_record_gather(&r, {3, 1, 9, math.nan_f64(), 1e40}, {0.1, 0.5, 0.9, 0.2, 0.2}, vis)
	brush_record_gather(&r, {2, 4, 9, math.inf_f64(1), 5}, {0.3, 0.2, 0.9, 0.1, 0.1}, vis)
	testing.expectf(t, r.weight[0] == 3 && r.weight[1] == 4, "weights %v: a max", r.weight)
	testing.expectf(t, r.weight[3] == 0 && r.weight[4] == 1e32, "not finite and huge: %v", r.weight)
	testing.expectf(t, r.seen[0] == 2 && r.seen[2] == 0 && r.weight[2] == 0 && r.extent[2] == 0, "culled: %v %v %v", r.seen, r.weight, r.extent)
	testing.expectf(t, r.extent[0] == 0.3 && r.extent[1] == 0.5, "extent %v: a max", r.extent)
	// not culled but never drawn (hidden, or too faint): its extent counts,
	// it is not seen (Brush's vis_weight is the rasteriser's visible)
	q := brush_record_make(2, context.temp_allocator)
	drawn := []bool{true, false}
	brush_record_gather(&q, {1, 0}, {0.2, 0.4}, {true, true}, drawn)
	brush_record_gather(&q, {1, 0}, {0.2, 0.4}, {true, true}, drawn)
	testing.expectf(t, q.seen[0] == 2 && q.seen[1] == 0 && q.extent[1] == 0.4, "drawn: seen %v, extent %v", q.seen, q.extent)

}

@(private = "file")
rec_splat :: proc(pos: [3]f32, ls: [3]f32, o: f64) -> (p: Record) {
	for k in 0 ..< 3 {
		p[R_POS + k] = pos[k]
		p[R_LOG_SCALE + k] = ls[k]
	}
	p[R_OPACITY] = f32(math.ln(o / (1 - o)))
	p[R_ROT + 3] = 1
	p[R_COLOUR] = 0.5
	return
}

// the split: a long x axis shrinks by 1/√2, the short ones hardly; the two
// sit ± 1/√2 of it along x round the old centre; opacity 1 - (1 - o)^(1/√2);
// a splat wider than half the image shrinks to half the image; turned
@(test)
brush_split_geometry :: proc(t: ^testing.T) {
	p := rec_splat({1, 2, 3}, {0, f32(math.ln(0.1)), f32(math.ln(0.1))}, 0.6)
	a, b := brush_split(p, 0.1)
	k_short := 1 - 0.01 * (1 - 1 / math.SQRT_TWO)
	testing.expectf(t, abs(f64(a[R_POS]) - (1 - 1 / math.SQRT_TWO)) < 1e-6 && abs(f64(b[R_POS]) - (1 + 1 / math.SQRT_TWO)) < 1e-6, "x: %v %v", a[R_POS], b[R_POS])
	short := 0.1 * math.sqrt(1 - k_short * k_short) // the short axes move too, a little
	testing.expectf(t, abs(f64(a[R_POS + 1]) - (2 - short)) < 1e-6 && abs(f64(b[R_POS + 2]) - (3 + short)) < 1e-6, "y, z: %v %v, want -+ %v", a[R_POS + 1], b[R_POS + 2], short)
	testing.expectf(t, abs(math.exp(f64(a[R_LOG_SCALE])) - 1 / math.SQRT_TWO) < 1e-6, "long scale %v", math.exp(f64(a[R_LOG_SCALE])))
	testing.expectf(t, abs(math.exp(f64(b[R_LOG_SCALE + 1])) - 0.1 * k_short) < 1e-7, "short scale %v, want %v", math.exp(f64(b[R_LOG_SCALE + 1])), 0.1 * k_short)
	o := sigmoid64(f64(a[R_OPACITY]))
	testing.expectf(t, abs(o - (1 - math.pow(0.4, 1 / math.SQRT_TWO))) < 1e-6 && a[R_OPACITY] == b[R_OPACITY], "opacity %v", o)
	// wider than half the image (2.0 of it): the long axis to 0.25
	c, _ := brush_split(p, 2.0)
	testing.expectf(t, abs(math.exp(f64(c[R_LOG_SCALE])) - 0.25) < 1e-6, "oversized long scale %v, want 0.5 / 2", math.exp(f64(c[R_LOG_SCALE])))
	// turned 90° about z (x y z w = 0 0 sin45 cos45, unnormalised x2): the long axis along y
	q := p
	h := f32(math.SQRT_TWO)
	q[R_ROT], q[R_ROT + 1], q[R_ROT + 2], q[R_ROT + 3] = 0, 0, h, h
	d, e := brush_split(q, 0.1)
	testing.expectf(t, abs(f64(e[R_POS + 1]) - (2 + 1 / math.SQRT_TWO)) < 1e-5 && abs(f64(d[R_POS + 1]) - (2 - 1 / math.SQRT_TWO)) < 1e-5, "turned: y %v %v", d[R_POS + 1], e[R_POS + 1])
	testing.expectf(t, d[R_ROT + 2] == h && abs(f64(e[R_ROT + 2]) - 1 / math.SQRT_TWO) < 1e-6, "rotations: parent as it was %v, child normalised %v", d[R_ROT + 2], e[R_ROT + 2])
}

// sampling without replacement: distinct, never a zero weight, all when too
// few, and weighted (the heavy half picked far more often)
@(test)
brush_sample_weighted :: proc(t: ^testing.T) {
	rng := rand.create(9)
	gen := rand.default_random_generator(&rng)
	w := make([]f64, 1000, context.temp_allocator)
	for &x, i in w do x = 0 if i % 10 == 0 else (10 if i < 500 else 1)
	heavy, light := 0, 0
	for _ in 0 ..< 50 {
		s := brush_sample(w, 100, gen)
		defer delete(s)
		testing.expect_value(t, len(s), 100)
		for j in 1 ..< len(s) do testing.expect(t, s[j] > s[j - 1])
		for i in s {
			testing.expect(t, w[i] > 0)
			if i < 500 do heavy += 1
			else do light += 1
		}
	}
	testing.expectf(t, heavy > 5 * light, "heavy %d, light %d", heavy, light)
	few := []f64{0, 2, 0, math.nan_f64(), 1}
	s := brush_sample(few, 4, gen)
	defer delete(s)
	testing.expectf(t, len(s) == 2 && s[0] == 1 && s[1] == 4, "too few: %v", s)
}

// a refine: each prune reason, the replacements into the pruned slots, the
// oversized, growth's count (a quarter of those over less the pruned), the
// cap, moments cleared, the decay, the SH copies
@(test)
brush_refine_counts :: proc(t: ^testing.T) {
	rng := rand.create(4)
	gen := rand.default_random_generator(&rng)
	live := 40
	room := 80
	params := make([]Record, room, context.temp_allocator)
	m := make([]Record, room, context.temp_allocator)
	v := make([]Record, room, context.temp_allocator)
	rec := make([][4]f32, live, context.temp_allocator)
	for i in 0 ..< live {
		params[i] = rec_splat({f32(i % 7), 0, 0}, {-2, -2, -2}, 0.5)
		m[i][0], v[i][0] = 1, 1
		rec[i] = {0.001, 3, 0.01, 0} // seen, under the threshold, small
	}
	params[0][R_OPACITY] = -6       // 0.0025 < 1/255
	params[1][R_LOG_SCALE + 1] = 10 // e^10 > 100 x 10
	params[2][R_POS + 2] = 5000     // far
	params[3][R_COLOUR + 1] = math.nan_f32()
	for i in 10 ..< 30 do rec[i].x = 0.01 // 20 over: a quarter is 5, less 4 pruned: 1
	rec[35].z = 0.9                       // oversized
	rec[36] = {}                          // never seen: not a candidate
	r: Brush_Refine
	defer brush_refine_destroy(&r)
	mv: Refine_Moves
	defer refine_moves_destroy(&mv)
	st := brush_refine(&r, params, m, v, rec, live, 1000, 1000, 30000, {0, 0, 0}, {10, 10, 10}, gen, &mv)
	testing.expectf(t, st.pruned == 4 && st.pruned_by == {1, 1, 1, 1}, "pruned %d by %v", st.pruned, st.pruned_by)
	testing.expectf(t, st.replaced == 4 && st.oversized == 1 && st.over_threshold == 20 && st.grown == 1, "replaced %d, oversized %d, over %d, grown %d", st.replaced, st.oversized, st.over_threshold, st.grown)
	testing.expectf(t, st.live == 42 && st.splats == 42 && st.free == 0, "live %d, splats %d, free %d", st.live, st.splats, st.free)
	testing.expect_value(t, len(mv.phase[0]), 6)
	dests: [dynamic]i32
	defer delete(dests)
	for mo in mv.phase[0] {
		append(&dests, mo[1])
		testing.expectf(t, m[mo[0]] == {} && m[mo[1]] == {} && v[mo[0]] == {}, "moments of %v not cleared", mo)
		testing.expect(t, mo[0] != 36 && mo[0] >= 4)
	}
	slice.sort(dests[:])
	testing.expectf(t, slice.equal(dests[:], []i32{0, 1, 2, 3, 40, 41}), "children into the pruned slots, then past the live: %v", dests[:])
	// the decay at iter 1000 of 30000 on an untouched splat: 0.5 - 0.004 x 29/30
	untouched := -1
	for i in 4 ..< live {
		hit := false
		for mo in mv.phase[0] do if int(mo[0]) == i || int(mo[1]) == i do hit = true
		if !hit {
			untouched = i
			break
		}
	}
	testing.expect(t, untouched >= 0)
	o := sigmoid64(f64(params[untouched][R_OPACITY]))
	testing.expectf(t, abs(o - (0.5 - 0.004 * (1 - 1000.0 / 30000))) < 1e-6, "decayed %v", o)
	testing.expectf(t, m[untouched][0] == 1, "an unpicked splat's moments kept: %v", m[untouched][0])

	// the cap: 41 splats at a cap of 41 grows nothing and splits no oversized
	r2: Brush_Refine
	defer brush_refine_destroy(&r2)
	for i in 0 ..< live do params[i] = rec_splat({0, 0, 0}, {-2, -2, -2}, 0.5)
	for i in 0 ..< live do rec[i] = {0.01, 1, 0.9, 0}
	st2 := brush_refine(&r2, params, m, v, rec, live, live, 1000, 30000, {0, 0, 0}, {10, 10, 10}, gen, nil)
	testing.expectf(t, st2.grown == 0 && st2.oversized == 0 && st2.live == live, "at the cap: grown %d, oversized %d, live %d", st2.grown, st2.oversized, st2.live)
	// past growth's stop: no growth
	st3 := brush_refine(&r2, params, m, v, rec, live, 1000, 15000, 30000, {0, 0, 0}, {10, 10, 10}, gen, nil)
	testing.expectf(t, st3.grown == 0 && st3.oversized == live, "after 15,000: grown %d, oversized %d", st3.grown, st3.oversized)
	testing.expect(t, brush_refine_due(200, 30000) && !brush_refine_due(0, 30000) && !brush_refine_due(300, 30000) && brush_refine_due(28400, 30000) && !brush_refine_due(28600, 30000))
}

// Brush's background: in [0, 0.1), half the draws clamped to 0, mean 0.025,
// the channels drawn apart
@(test)
brush_background_draws :: proc(t: ^testing.T) {
	rng := rand.create(2)
	gen := rand.default_random_generator(&rng)
	n := 20000
	zeros, apart := 0, 0
	sum: f64
	for _ in 0 ..< n {
		b := brush_background(gen)
		for c in 0 ..< 3 {
			testing.expect(t, b[c] >= 0 && b[c] < 0.1)
			if b[c] == 0 do zeros += 1
			sum += f64(b[c])
		}
		if b[0] != b[1] do apart += 1
	}
	testing.expectf(t, abs(f64(zeros) / f64(3 * n) - 0.5) < 0.02, "zeros %d of %d", zeros, 3 * n)
	testing.expectf(t, abs(sum / f64(3 * n) - 0.025) < 0.001, "mean %v", sum / f64(3 * n))
	testing.expect(t, apart > n / 2)
}

// Adam-mini against Brush's own form: a row of 16 x 3 coefficients in SH
// units, the DC first, one v a row, five steps; osplat's base colour in RGB
// must follow SH_C0 dc + 0.5, and the bands match
@(test)
brush_adam_mini_matches_brush :: proc(t: ^testing.T) {
	a := Adam{beta1 = 0.9, beta2 = 0.999, eps = 1e-15}
	lr_dc, lr_rest := 2e-3, 2e-4
	// Brush's row
	row: [48]f64
	m: [48]f64
	v_brush: f64
	// osplat's
	base := [3]f64{0.4, 0.5, 0.6}
	for c in 0 ..< 3 do row[c] = (base[c] - 0.5) / SH_C0_64
	rest: [45]f64
	for j in 0 ..< 45 {
		rest[j] = 0.01 * f64(j % 7) - 0.02
		row[3 + j] = rest[j]
	}
	m_base: [3]f64
	m_rest: [45]f64
	v_row: f64
	for step in 1 ..< 6 {
		gbase := [3]f64{0.03 * f64(step), -0.02, 0.01}
		grest: [45]f64
		for j in 0 ..< 45 do grest[j] = 0.001 * f64((j * step) % 5) - 0.002
		// Brush: g in SH units
		g: [48]f64
		for c in 0 ..< 3 do g[c] = SH_C0_64 * gbase[c]
		for j in 0 ..< 45 do g[3 + j] = grest[j]
		sq: f64
		for x in g do sq += x * x
		v_brush = a.beta2 * v_brush + (1 - a.beta2) * sq / 48
		bc1 := 1 - math.pow(a.beta1, f64(step))
		bc2 := 1 - math.pow(a.beta2, f64(step))
		for k in 0 ..< 48 {
			m[k] = a.beta1 * m[k] + (1 - a.beta1) * g[k]
			lr := lr_dc if k < 3 else lr_rest
			row[k] -= lr * (m[k] / bc1) / (math.sqrt(v_brush / bc2) + a.eps)
		}
		testing.expect(t, brush_sh_adam_mini(&base, &m_base, gbase, rest[:], m_rest[:], grest[:], &v_row, lr_dc, lr_rest, a, step))
	}
	for c in 0 ..< 3 do testing.expectf(t, abs(base[c] - (SH_C0_64 * row[c] + 0.5)) < 1e-12, "base %d: %v, Brush's %v", c, base[c], SH_C0_64 * row[c] + 0.5)
	for j in 0 ..< 45 do if abs(rest[j] - row[3 + j]) > 1e-12 {
		testing.expectf(t, false, "band coefficient %d: %v, Brush's %v", j, rest[j], row[3 + j])
		break
	}
	// a NaN anywhere skips the step
	b2 := base
	g2 := [45]f64{}
	g2[7] = math.nan_f64()
	testing.expect(t, !brush_sh_adam_mini(&b2, &m_base, {1, 1, 1}, rest[:], m_rest[:], g2[:], &v_row, lr_dc, lr_rest, a, 6))
	testing.expect(t, b2 == base)
}
