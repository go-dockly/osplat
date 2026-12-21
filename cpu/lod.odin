package cpu

// 0075: Brush's splat-count reduction (brush-train/src/lod.rs, its
// --lod-levels), after PUP 3D-GS (Hanson et al., CVPR 2025): a trained
// scene cut to fewer splats by how much the photos pin each one down, then
// trained on to repair the cut.
//
//   score   one forward and backward per training photo, plain L1 (Brush's
//           image_loss with l1 1, SSIM 0: the mean over the RGB of every
//           pixel), the background black, no Adam. Per splat J is the
//           gradient of its position and log scale, a 6-vector; over the
//           photos H = Σ J Jᵀ; the score is log det H by Cholesky
//           (log_det_6x6), -inf where H is not positive definite: a splat
//           no photo moves, or one seen from fewer than 6 photos.
//   cut     the target count of the highest scores (decimate_to_count: a
//           stable sort, so ties keep the earlier splat; Brush's target is
//           max(1, n x keep) truncated)
//   repair  the trainer made again (Adam's moments, its step and the
//           position's schedule from step 1, the box from the kept),
//           refined as in training: owgpu's cpu.brush_refine with the
//           global step, past the run, does what Brush's does there (no
//           growth, no opacity decay, the 3D filter's floor not taken)
//
// The score does not care about the frame or the loss's scale: RDF to RUB
// flips the sign of y and z in J, D H D with det D² = 1, and a loss summed
// instead of averaged scales J by c, log det by 12 ln c, the same for
// every splat. owgpu's training uses the mean, as Brush's.

import "core:math"
import "core:slice"

LOD_H :: 21 // H's upper triangle, row by row: (0,0) (0,1) .. (0,5) (1,1) .. (5,5)

// h += J Jᵀ, in the packed layout
lod_hessian_add :: proc(h: ^[LOD_H]$T, j: [6]T) {
	k := 0
	for r in 0 ..< 6 do for c in r ..< 6 {
		h[k] += j[r] * j[c]
		k += 1
	}
}

lod_unpack :: proc(h: [LOD_H]$T) -> (m: [36]T) {
	k := 0
	for r in 0 ..< 6 do for c in r ..< 6 {
		m[r * 6 + c] = h[k]
		m[c * 6 + r] = h[k]
		k += 1
	}
	return
}

// Brush's log_det_6x6, step for step: Cholesky, a diagonal at or under 0
// is not positive definite and gives -inf; 2 Σ ln L_ii.
lod_log_det :: proc(m: [36]$T) -> T {
	l: [36]T
	for j in 0 ..< 6 {
		sum: T
		for k in 0 ..< j do sum += l[j * 6 + k] * l[j * 6 + k]
		diag := m[j * 6 + j] - sum
		if !(diag > 0) do return T(math.inf_f64(-1)) // NaN too: Brush's diag <= 0 lets NaN through, but its sort then has no order
		l[j * 6 + j] = math.sqrt(diag)
		for i in j + 1 ..< 6 {
			s: T
			for k in 0 ..< j do s += l[i * 6 + k] * l[j * 6 + k]
			l[i * 6 + j] = (m[i * 6 + j] - s) / l[j * 6 + j]
		}
	}
	d: T
	for i in 0 ..< 6 do d += math.ln(l[i * 6 + i])
	return 2 * d
}

// Brush's target: n x keep, truncated (its f32 product), at least 1
lod_target :: proc(n: int, keep: f64) -> int {
	if n <= 0 do return 0
	return clamp(int(f64(n) * keep + 1e-9), 1, n)
}

// decimate_to_count's choice as a mask: exactly min(target, n) true, the
// highest scores, ties to the earlier splat. NaN counts as -inf (Brush's
// partial_cmp falls back to Equal, which leaves its order to the sort).
lod_keep_mask :: proc(scores: []f32, target: int, allocator := context.allocator) -> []bool {
	n := len(scores)
	mask := make([]bool, n, allocator)
	if target >= n {
		for &m in mask do m = true
		return mask
	}
	if target <= 0 do return mask
	Ranked :: struct {
		score: f32,
		i:     i32,
	}
	idx := make([]Ranked, n)
	defer delete(idx)
	for &v, i in idx do v = {scores[i] if scores[i] == scores[i] else math.inf_f32(-1), i32(i)}
	slice.sort_by(idx, proc(a, b: Ranked) -> bool {
		if a.score != b.score do return a.score > b.score
		return a.i < b.i
	})
	for k in 0 ..< target do mask[idx[k].i] = true
	return mask
}

// The score of each splat from its J in each photo: js[photo][splat]. The
// reference for the GPU's (train_lod.odin), in f64.
lod_scores :: proc(js: [][][6]f64, n: int, allocator := context.allocator) -> []f64 {
	out := make([]f64, n, allocator)
	for i in 0 ..< n {
		h: [LOD_H]f64
		for view in js do lod_hessian_add(&h, view[i])
		out[i] = lod_log_det(lod_unpack(h))
	}
	return out
}

// What two choices of the same count share: |a ∩ b| / |a ∪ b|
lod_overlap :: proc(a, b: []bool) -> f64 {
	both, either := 0, 0
	for x, i in a {
		if x && b[i] do both += 1
		if x || b[i] do either += 1
	}
	return f64(both) / f64(max(either, 1))
}

// --keep's score (cpu.importance) on a training record, for --lod-score
// footprint and for the overlap the log prints: opacity times the product
// of the two largest scales
lod_footprint :: proc(r: Record) -> f32 {
	o := sigmoid64(f64(r[R_OPACITY]))
	a, b, c := math.exp(f64(r[R_LOG_SCALE])), math.exp(f64(r[R_LOG_SCALE + 1])), math.exp(f64(r[R_LOG_SCALE + 2]))
	smallest := min(a, b, c)
	two := a * b * c / smallest if smallest > 0 else max(a * b, b * c, a * c)
	return f32(o * two)
}
