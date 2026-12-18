package cpu

import "core:math"
import "core:math/rand"
import "core:testing"

// the k-d tree's 3 nearest against brute force, duplicates included
@(test)
mcmc_knn_brute :: proc(t: ^testing.T) {
	rng := rand.create(5)
	context.random_generator = rand.default_random_generator(&rng)
	n := 3000
	pts := make([][3]f64, n, context.temp_allocator)
	for &p, i in pts {
		if i % 97 == 1 do p = pts[i - 1] // a duplicate
		else do p = {rand.float64_range(-5, 5), rand.float64_range(-1, 1) * rand.float64(), rand.float64_range(0, 20)}
	}
	got := mean_sq_dist_3nn(pts, context.temp_allocator)
	bad := 0
	for i in 0 ..< n {
		best := [3]f64{math.F64_MAX, math.F64_MAX, math.F64_MAX}
		for j in 0 ..< n do if j != i {
			d := pts[j] - pts[i]
			d2 := d.x * d.x + d.y * d.y + d.z * d.z
			if d2 < best[0] do best = {d2, best[0], best[1]}
			else if d2 < best[1] do best = {best[0], d2, best[1]}
			else if d2 < best[2] do best[2] = d2
		}
		want := max((best[0] + best[1] + best[2]) / 3, 1e-7)
		if abs(got[i] - want) > 1e-12 * max(want, 1) do bad += 1
	}
	testing.expectf(t, bad == 0, "%d of %d points' 3 nearest differ from brute force", bad, n)
}

// COLMAP's frame to the viewer's, the colour, the sphere's size, the cap
@(test)
mcmc_points_to_splats :: proc(t: ^testing.T) {
	pts := []Colmap_Point{
		{xyz = {0, 0, 0}, rgb = {10, 20, 30}},
		{xyz = {1, 0, 0}, rgb = {255, 0, 0}},
		{xyz = {0, 1, 0}},
		{xyz = {0, 0, 1}},
	}
	s := points_to_splats(pts, 0, allocator = context.temp_allocator)
	testing.expect(t, len(s) == 4)
	testing.expectf(t, s[2].pos == {0, -1, 0} && s[3].pos == {0, 0, -1}, "RDF to RUB: %v %v", s[2].pos, s[3].pos)
	c := unpack_color(s[0])
	testing.expectf(t, abs(c[0] - 10.0 / 255) < 1e-6 && abs(c[2] - 30.0 / 255) < 1e-6 && abs(c[3] - 0.5) < 0.003, "colour %v", c)
	// the origin's three nearest are all 1 away; the others' are 1, √2, √2
	testing.expectf(t, abs(f64(s[0].scale[0]) - MCMC_INIT_SCALE) < 1e-4, "scale %v", s[0].scale)
	testing.expectf(t, abs(f64(s[1].scale[1]) - MCMC_INIT_SCALE * math.sqrt(5.0 / 3)) < 1e-4, "scale %v", s[1].scale)
	testing.expect(t, s[0].rot == {0, 0, 0, 1})
	testing.expect(t, len(points_to_splats(pts, 3, allocator = context.temp_allocator)) == 3)
}

// N copies draw what the one did: their opacities composite to the
// original's, and the 1-D integral of the composited profile is the
// original's (numerically)
@(test)
mcmc_relocation_keeps_the_splat :: proc(t: ^testing.T) {
	one_o, one_c := mcmc_relocation(0.37, 1)
	testing.expectf(t, abs(one_o - 0.37) < 1e-15 && abs(one_c - 1) < 1e-12, "one copy: %v %v", one_o, one_c)
	for o in ([]f64{0.02, 0.3, 0.9, 0.999}) {
		for n in ([]int{2, 3, 7, 20, 51}) {
			no, coeff := mcmc_relocation(o, n)
			testing.expectf(t, abs(1 - math.pow(1 - no, f64(n)) - o) < 1e-9, "o %v n %d: composited %v", o, n, 1 - math.pow(1 - no, f64(n)))
			// ∫ 1 - (1 - o' g(x / coeff))^n dx against ∫ o g(x) dx = o √(2π)
			sum: f64
			dx := 1e-3 * coeff
			for k in -12000 ..= 12000 {
				x := f64(k) * dx
				sum += (1 - math.pow(1 - no * math.exp(-0.5 * (x / coeff) * (x / coeff)), f64(n))) * dx
			}
			want := o * math.sqrt(2 * math.PI)
			testing.expectf(t, abs(sum - want) < 1e-6 * want, "o %v n %d: integral %v want %v", o, n, sum, want)
		}
	}
}

// a refine: no dead left, the live grown by MCMC_GROW and capped, every new
// slot a copy, each split splat and its copies compositing to its old
// opacity, m and v of what moved cleared
@(test)
mcmc_refine_moves_and_grows :: proc(t: ^testing.T) {
	rng := rand.create(8)
	context.random_generator = rand.default_random_generator(&rng)
	cap := 1200
	live := 1000
	params := make([]Record, cap, context.temp_allocator)
	m := make([]Record, cap, context.temp_allocator)
	v := make([]Record, cap, context.temp_allocator)
	for i in 0 ..< live {
		for k in 0 ..< 16 do params[i][k] = f32(rand.float64_range(-1, 1))
		params[i][R_OPACITY] = f32(rand.float64_range(-3, 4))
		params[i][R_POS] = f32(i) // which splat a record is
		if i % 10 == 0 do params[i][R_OPACITY] = -8 // dead
		m[i] = 1
		v[i] = 1
	}
	before := make([]Record, cap, context.temp_allocator)
	copy(before, params)
	st := mcmc_refine(params, m, v, live, cap, context.random_generator)
	testing.expectf(t, st.dead == 100 && st.live == 1050 && st.added == 50, "%v", st)
	// each source's slots by the records' first float: a splat split twice
	// (moving the dead, then adding) has copies of two opacities, which still
	// composite to its old one
	copies := make([]int, live, context.temp_allocator)
	through := make([]f64, live, context.temp_allocator) // Π (1 - o) over its slots
	for &x in through do x = 1
	for i in 0 ..< st.live {
		o := 1 / (1 + math.exp(-f64(params[i][R_OPACITY])))
		testing.expectf(t, o > MCMC_MIN_OPACITY, "slot %d still dead", i)
		s := int(params[i][R_POS])
		copies[s] += 1
		through[s] *= 1 - o
	}
	bad := 0
	for s in 0 ..< live do if copies[s] > 1 {
		o := 1 / (1 + math.exp(-f64(before[s][R_OPACITY])))
		if abs(1 - through[s] - o) > 1e-5 do bad += 1
		if m[s] != {} || v[s] != {} do bad += 1
	}
	testing.expectf(t, bad == 0, "%d split splats do not composite to their opacity or kept their moments", bad)
	full := mcmc_refine(params, m, v, 1190, cap, context.random_generator)
	testing.expectf(t, full.live == cap, "the cap: %v", full)
}

// with no regulariser and no noise, every splat visible: adam_step's numbers
// exactly; a culled splat keeps its parameters and moments
@(test)
mcmc_adam_matches_adam :: proc(t: ^testing.T) {
	rng := rand.create(2)
	context.random_generator = rand.default_random_generator(&rng)
	n := 20
	P :: TRAIN_PARAMS
	mk :: proc(n: int) -> []f64 {
		s := make([]f64, n * P, context.temp_allocator)
		for &x in s do x = rand.float64_range(-1, 1)
		return s
	}
	p1, g := mk(n), mk(n)
	p2 := make([]f64, n * P, context.temp_allocator)
	copy(p2, p1)
	m1 := make([]f64, n * P, context.temp_allocator)
	v1 := make([]f64, n * P, context.temp_allocator)
	m2 := make([]f64, n * P, context.temp_allocator)
	v2 := make([]f64, n * P, context.temp_allocator)
	a := adam_default(3)
	adam_step(a, 1, p1, g, m1, v1)
	mcmc_adam_step(a, {}, 1, n, p2, g, m2, v2, nil, nil)
	same := true
	for k in 0 ..< n * P do if p1[k] != p2[k] || m1[k] != m2[k] || v1[k] != v2[k] do same = false
	testing.expect(t, same, "mcmc_adam_step with nothing added differs from adam_step")

	vis := make([]bool, n, context.temp_allocator)
	for i in 0 ..< n do vis[i] = i % 3 != 0
	p3 := make([]f64, n * P, context.temp_allocator)
	copy(p3, p2)
	mcmc_adam_step(a, {visible_only = true, opacity_reg = 0.01, scale_reg = 0.01, radius = 3}, 2, n, p3, g, m2, v2, vis, nil)
	for i in 0 ..< n do if !vis[i] {
		for j in 0 ..< P {
			k := i * P + j
			if p3[k] != p2[k] || m2[k] != m1[k] do same = false
		}
	}
	testing.expect(t, same, "a culled splat changed")
}

// the noise: standard normals; an opaque splat stays put, a transparent one
// moves by its covariance
@(test)
mcmc_noise_sizes :: proc(t: ^testing.T) {
	sum, sq: [3]f64
	N :: 20000
	for i in 0 ..< N {
		e := noise_normal3(u32(i), 7, 1)
		sum += e
		sq += e * e
	}
	for k in 0 ..< 3 {
		testing.expectf(t, abs(sum[k] / N) < 0.03 && abs(sq[k] / N - 1) < 0.05, "normal %d: mean %v var %v", k, sum[k] / N, sq[k] / N)
	}
	p := [TRAIN_PARAMS]f64{}
	p[3], p[4], p[5] = math.ln(0.1), math.ln(0.1), math.ln(0.1)
	p[9] = 1
	p[10] = 6 // opacity 0.998
	f := mcmc_noise_factor(mcmc_default(1), 1e-4)
	opaque := mcmc_noise(p[:], f, 3, 4, 1)
	p[10] = -8 // 0.0003
	clear := mcmc_noise(p[:], f, 3, 4, 1)
	e := noise_normal3(3, 4, 1)
	want := 1e-4 * MCMC_NOISE_LR * 0.01 * e * (1 / (1 + math.exp(-100 * (MCMC_MIN_OPACITY - 1 / (1 + math.exp(8.0))))))
	testing.expectf(t, abs(opaque.x) < 1e-30, "opaque moved %v", opaque)
	testing.expectf(t, abs(clear.x - want.x) < 1e-12 && abs(clear.z - want.z) < 1e-12, "transparent %v want %v", clear, want)
}

// the colour stays in [0, 1] whatever its gradient: what 8 bits hold
@(test)
adam_keeps_colour :: proc(t: ^testing.T) {
	P :: TRAIN_PARAMS
	p := make([]f64, 2 * P, context.temp_allocator)
	g := make([]f64, 2 * P, context.temp_allocator)
	m := make([]f64, 2 * P, context.temp_allocator)
	v := make([]f64, 2 * P, context.temp_allocator)
	for j in 11 ..< 14 {
		p[j], p[P + j] = 0.999, 0.001
		g[j], g[P + j] = -1, 1 // up past 1, down past 0
	}
	a := adam_default(1)
	a.lr_colour = 0.5
	for k in 1 ..= 3 do adam_step(a, k, p, g, m, v)
	ok := true
	for j in 11 ..< 14 do if p[j] != 1 || p[P + j] != 0 do ok = false
	testing.expectf(t, ok, "colour left [0, 1]: %v %v", p[11:14], p[P + 11:][:3])
}

// the noise and the scale regulariser do not care what unit the scene is in:
// the same scene k times larger moves its splats k times as far, and the
// same Adam step on log scale (the gradient relative to the photometric is
// what Adam sees: here the regulariser's against a scale-free stand-in)
@(test)
mcmc_scale_free :: proc(t: ^testing.T) {
	p := [TRAIN_PARAMS]f64{}
	for k in 3 ..< 6 do p[k] = math.ln(0.05)
	p[9] = 1
	p[10] = -8
	q := p
	K :: 37.0
	q[0], q[1], q[2] = K * p[0], K * p[1], K * p[2]
	for k in 3 ..< 6 do q[k] = p[k] + math.ln(K)
	a := mcmc_noise(p[:], mcmc_noise_factor(mcmc_default(1), 1.6e-4 * 1), 3, 4, 1)
	b := mcmc_noise(q[:], mcmc_noise_factor(mcmc_default(K), 1.6e-4 * K), 3, 4, 1)
	testing.expectf(t, abs(b.x - K * a.x) < 1e-9 * abs(K * a.x) && abs(b.z - K * a.z) < 1e-9 * abs(K * a.z), "noise %v, %v times %v", b, K, a)
	ra := mcmc_scale_reg(mcmc_default(1), 10) * math.exp(p[3])
	rb := mcmc_scale_reg(mcmc_default(K), 10) * math.exp(q[3])
	testing.expectf(t, abs(rb - ra) < 1e-12 * ra, "scale regulariser %v against %v", rb, ra)
}

// a splat with a NaN: moved like the dead, never a source, and the picks still
// spread by opacity (one NaN weight sent every pick to the last candidate)
@(test)
mcmc_refine_nan :: proc(t: ^testing.T) {
	rng := rand.create(9)
	context.random_generator = rand.default_random_generator(&rng)
	live := 1000
	params := make([]Record, live, context.temp_allocator)
	m := make([]Record, live, context.temp_allocator)
	v := make([]Record, live, context.temp_allocator)
	for i in 0 ..< live {
		params[i][R_ROT + 3] = 1
		params[i][R_OPACITY] = f32(rand.float64_range(-2, 2))
		if i % 5 == 0 do params[i][R_OPACITY] = -8
	}
	params[37][R_LOG_SCALE + 1] = math.nan_f32()
	params[38][R_OPACITY] = math.nan_f32()
	m[39][2] = math.inf_f32(1)
	st := mcmc_refine(params, m, v, live, live, context.random_generator)
	testing.expectf(t, st.broken == 3 && st.broken_by[2] == 1 && st.broken_by[1] == 1 && st.broken_by[5] == 1, "broken %d by %v", st.broken, st.broken_by)
	testing.expectf(t, st.dead == 203, "dead %d", st.dead)
	testing.expectf(t, st.max_picks < 10, "one source picked %d times of %d", st.max_picks, st.dead)
	for i in 37 ..< 40 {
		for k in 0 ..< 16 do testing.expectf(t, !math.is_nan(params[i][k]) && !math.is_inf(params[i][k]) && !math.is_nan(m[i][k]) && !math.is_inf(m[i][k]), "slot %d still broken", i)
	}
}
