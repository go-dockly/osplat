package cpu

import "core:math"
import "core:math/rand"
import "core:testing"

// log det of a diagonal: the sum of the logs; of L Lᵀ: 2 Σ ln L_ii
@(test)
lod_log_det_known :: proc(t: ^testing.T) {
	d: [36]f64
	for i in 0 ..< 6 do d[i * 6 + i] = f64(i + 1)
	testing.expect(t, abs(lod_log_det(d) - math.ln(f64(720))) < 1e-12)

	r := rand.create(5)
	gen := rand.default_random_generator(&r)
	L: [36]f64
	want: f64
	for i in 0 ..< 6 {
		for j in 0 ..< i do L[i * 6 + j] = rand.float64_range(-1, 1, gen)
		L[i * 6 + i] = rand.float64_range(0.2, 2, gen)
		want += 2 * math.ln(L[i * 6 + i])
	}
	m: [36]f64
	for i in 0 ..< 6 do for j in 0 ..< 6 do for k in 0 ..< 6 do m[i * 6 + j] += L[i * 6 + k] * L[j * 6 + k]
	testing.expect(t, abs(lod_log_det(m) - want) < 1e-10)
	// f32, as Brush and the GPU take it
	m32: [36]f32
	for v, i in m do m32[i] = f32(v)
	testing.expect(t, abs(f64(lod_log_det(m32)) - want) < 1e-4)
}

// Fewer than six photos, or a J that never moves one axis: not positive
// definite, -inf, cut first
@(test)
lod_rank_deficient :: proc(t: ^testing.T) {
	h: [LOD_H]f64
	for k in 0 ..< 5 {
		j: [6]f64
		j[k] = 1
		j[(k + 1) % 5] = 0.5
		lod_hessian_add(&h, j)
	}
	testing.expect(t, lod_log_det(lod_unpack(h)) == math.inf_f64(-1), "five photos")
	h = {}
	for k in 0 ..< 20 do lod_hessian_add(&h, {f64(k), 1, -2, f64(k * k), 0.5, 0}) // never the last axis
	testing.expect(t, lod_log_det(lod_unpack(h)) == math.inf_f64(-1), "an axis never moved")
	nan: [36]f64
	for i in 0 ..< 6 do nan[i * 6 + i] = 1
	nan[0] = math.nan_f64()
	testing.expect(t, lod_log_det(nan) == math.inf_f64(-1), "NaN")
}

// The packed Σ J Jᵀ unpacks to the full outer products' sum; the score is
// the same in RUB as in RDF, and a loss scaled by c moves every score by
// 12 ln c (so the order of the cut does not depend on mean or sum)
@(test)
lod_hessian_frames :: proc(t: ^testing.T) {
	r := rand.create(9)
	gen := rand.default_random_generator(&r)
	h, hf, hs: [LOD_H]f64
	full: [36]f64
	c := 37.0
	for _ in 0 ..< 12 {
		j: [6]f64
		for &x in j do x = rand.float64_range(-1, 1, gen)
		lod_hessian_add(&h, j)
		for a in 0 ..< 6 do for b in 0 ..< 6 do full[a * 6 + b] += j[a] * j[b]
		lod_hessian_add(&hf, {j[0], -j[1], -j[2], j[3], j[4], j[5]})
		lod_hessian_add(&hs, j * c)
	}
	m := lod_unpack(h)
	for v, i in m do testing.expect(t, abs(v - full[i]) < 1e-12)
	ld := lod_log_det(m)
	testing.expect(t, abs(lod_log_det(lod_unpack(hf)) - ld) < 1e-9, "RDF to RUB")
	testing.expect(t, abs(lod_log_det(lod_unpack(hs)) - ld - 12 * math.ln(c)) < 1e-9, "scaled")
}

@(test)
lod_cut :: proc(t: ^testing.T) {
	testing.expect_value(t, lod_target(7, 0.5), 3) // Brush truncates
	testing.expect_value(t, lod_target(1000, 0.5), 500)
	testing.expect_value(t, lod_target(3, 0.01), 1)
	testing.expect_value(t, lod_target(10, 1), 10)

	inf := math.inf_f32(-1)
	nan := math.nan_f32()
	s := []f32{1, 5, inf, 5, nan, 3, 5, -2}
	m := lod_keep_mask(s, 3)
	defer delete(m)
	testing.expect(t, m[1] && m[3] && m[6], "the three 5s")
	count :: proc(m: []bool) -> (k: int) {
		for x in m do if x do k += 1
		return
	}
	testing.expect_value(t, count(m), 3)
	m2 := lod_keep_mask(s, 2)
	defer delete(m2)
	testing.expect(t, m2[1] && m2[3] && !m2[6], "ties to the earlier splat")
	m3 := lod_keep_mask(s, 7)
	defer delete(m3)
	testing.expect(t, !m3[4] && m3[2], "NaN after -inf, -inf by order")
	m4 := lod_keep_mask(s, 6)
	defer delete(m4)
	testing.expect(t, !m4[2] && !m4[4] && m4[7], "-inf and NaN last")
	m5 := lod_keep_mask(s, 20)
	defer delete(m5)
	testing.expect_value(t, count(m5), len(s))
	a := []bool{true, true, false, false}
	b := []bool{true, false, true, false}
	testing.expect(t, abs(lod_overlap(a, b) - 1.0 / 3) < 1e-12)
}

// the footprint score is --keep's importance on the same splat
@(test)
lod_footprint_is_keeps :: proc(t: ^testing.T) {
	r: Record
	r[R_OPACITY] = 0.4
	r[R_LOG_SCALE], r[R_LOG_SCALE + 1], r[R_LOG_SCALE + 2] = -2, -1, -3
	o := 1 / (1 + math.exp(-0.4))
	want := o * math.exp(-2.0) * math.exp(-1.0)
	testing.expect(t, abs(f64(lod_footprint(r)) - want) < 1e-6 * want)
}
