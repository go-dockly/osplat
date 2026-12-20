package cpu

// 0067: Brush's Mip-Splatting 3D filter (Yu et al. 2024, "Mip-Splatting"),
// as ArthurBrussee/brush `main` at 28ee6ee has it (brush-train train.rs
// compute_min_scale and refine; brush-render gaussian_splats.rs
// fold_min_scale, kernels/helpers.rs apply_scale_floor).
//
// Each splat gets a scale floor in world units, the size of 0.32 of a pixel
// at the nearest training camera:
//   f = sqrt(0.1) min over the training cameras of |pos - centre| / focal
// with the focal in pixels at the photos' native size (COLMAP's fx), over
// every training camera, seen or not. At render the floor widens each axis
// and keeps the splat's energy by thinning it:
//   s' = sqrt(s² + f²) per axis, opacity' = opacity Π s / s', clamped to
//   [1e-6, 1 - 1e-6] (project_train, BRUSH_FLOOR_OPACITY_EPS)
// A splat smaller than a pixel from every camera becomes a faint pixel-sized
// one instead of a bright needle that only aliases.
//
// The floor is a constant to training, not a parameter. It lives in the
// record's pad after the log scale (R_FLOOR; 0 = none), which Adam's rate 0
// never moves. There is none before the first refine. Each refine first
// folds the floor into the log scale and opacity (brush_floor_fold), refines
// on those, then takes the floor again from the new positions, up to 90% of
// the run (brush_floor_due); from there the last one stays folded in and
// none is applied. Folding and taking it again adds f² to s² each refine, so
// the floor compounds (Brush's behaviour; training pulls back what it does
// not want). Export folds it in: the file holds plain splats that draw the
// same (a fold is exact up to the clamp).

import "core:math"

BRUSH_MIN_SCALE_FACTOR :: 0.1 // min_scale_factor, the paper's s: the floor is sqrt of it in pixels
BRUSH_FLOOR_UNTIL :: 0.9      // MIN_SCALE_FREEZE_FRAC: taken again while iter / steps is under this
R_FLOOR :: 7                  // the pad after the log scale (Train_Splat_32's floor)

// whether the refine at Brush's iter takes a new floor (it always folds the old one)
brush_floor_due :: proc(iter, steps: int) -> bool {
	return f64(iter) / f64(max(steps, 1)) < BRUSH_FLOOR_UNTIL
}

// The training cameras, grouped by focal, each group a k-d tree of centres,
// so a splat's floor is a nearest-centre query a group (most models have one
// camera, so one group), not a pass over every camera.
Floor_Cameras :: struct {
	groups: [dynamic]Floor_Group,
}

Floor_Group :: struct {
	focal: f64,
	pts:   [dynamic][3]f64, // in tree order: a range's node is its middle slot
	axis:  [dynamic]u8,     // the split axis of the node at each slot
}

brush_floor_cameras :: proc(centres: [][3]f64, focals: []f64) -> (fc: Floor_Cameras) {
	assert(len(centres) == len(focals))
	for c, i in centres {
		f := max(focals[i], 1e-6)
		k := -1
		for g, j in fc.groups do if g.focal == f do k = j
		if k < 0 {
			append(&fc.groups, Floor_Group{focal = f})
			k = len(fc.groups) - 1
		}
		append(&fc.groups[k].pts, c)
	}
	for &g in fc.groups {
		resize(&g.axis, len(g.pts))
		floor_build(g.pts[:], g.axis[:])
	}
	return
}

brush_floor_cameras_destroy :: proc(fc: ^Floor_Cameras) {
	for &g in fc.groups {
		delete(g.pts)
		delete(g.axis)
	}
	delete(fc.groups)
	fc^ = {}
}

// sqrt(factor) times the least |pos - centre| / focal; 0 without cameras or factor
brush_floor :: proc(fc: ^Floor_Cameras, pos: [3]f64, factor: f64 = BRUSH_MIN_SCALE_FACTOR) -> f64 {
	if factor <= 0 || len(fc.groups) == 0 do return 0
	ratio := math.F64_MAX
	for &g in fc.groups {
		best := math.F64_MAX
		floor_nearest(g.pts[:], g.axis[:], pos, &best)
		ratio = min(ratio, math.sqrt(best) / g.focal)
	}
	return math.sqrt(factor) * ratio
}

// The same by a pass over every camera: the tree's reference in the tests.
brush_floor_brute :: proc(centres: [][3]f64, focals: []f64, pos: [3]f64, factor: f64 = BRUSH_MIN_SCALE_FACTOR) -> f64 {
	if factor <= 0 || len(centres) == 0 do return 0
	ratio := math.F64_MAX
	for c, i in centres {
		d := pos - c
		ratio = min(ratio, math.sqrt(d.x * d.x + d.y * d.y + d.z * d.z) / max(focals[i], 1e-6))
	}
	return math.sqrt(factor) * ratio
}

// The floor folded into the log scale and the opacity logit, and cleared:
// the record then draws as it did with it (fold_min_scale). The factor is
// exp(Σ (log s - log s')), stable for tiny scales.
brush_floor_fold :: proc(p: ^Record) {
	f := f64(p[R_FLOOR])
	p[R_FLOOR] = 0
	if !(f > 0) do return
	ls: [3]f64
	for j in 0 ..< 3 do ls[j] = f64(p[R_LOG_SCALE + j])
	o, nl := brush_floored(f64(p[R_OPACITY]), ls, f)
	for j in 0 ..< 3 do p[R_LOG_SCALE + j] = f32(nl[j])
	p[R_OPACITY] = f32(math.ln(o / (1 - o)))
}

// The opacity a splat draws with under floor f (the clamped Π s / s' of its
// sigmoid), and its floored log scales; f <= 0: as it is.
brush_floored :: proc(logit: f64, log_scale: [3]f64, f: f64) -> (opacity: f64, floored: [3]f64) {
	opacity = sigmoid64(logit)
	floored = log_scale
	if !(f > 0) do return
	sum: f64
	for j in 0 ..< 3 {
		floored[j] = 0.5 * math.ln(math.exp(2 * log_scale[j]) + f * f)
		sum += log_scale[j] - floored[j]
	}
	opacity = clamp(opacity * math.exp(sum), BRUSH_FLOOR_OPACITY_EPS, 1 - BRUSH_FLOOR_OPACITY_EPS)
	return
}

// ---------------------------------------------------------------------------
// the k-d tree: nearest centre to a point

@(private = "file")
floor_build :: proc(pts: [][3]f64, axis: []u8) {
	n := len(pts)
	if n <= 1 do return
	mn := [3]f64{math.F64_MAX, math.F64_MAX, math.F64_MAX}
	mx := -mn
	for p in pts do for a in 0 ..< 3 {
		mn[a] = min(mn[a], p[a])
		mx[a] = max(mx[a], p[a])
	}
	d := mx - mn
	ax := 0
	if d[1] > d[ax] do ax = 1
	if d[2] > d[ax] do ax = 2
	mid := n / 2
	// quickselect on ax: pts[mid] the median, smaller before it
	lo, hi := 0, n - 1
	for hi > lo {
		pivot := pts[(lo + hi) / 2][ax]
		i, j := lo, hi
		for i <= j {
			for pts[i][ax] < pivot do i += 1
			for pts[j][ax] > pivot do j -= 1
			if i <= j {
				pts[i], pts[j] = pts[j], pts[i]
				i += 1
				j -= 1
			}
		}
		if mid <= j do hi = j
		else if mid >= i do lo = i
		else do break
	}
	axis[mid] = u8(ax)
	floor_build(pts[:mid], axis[:mid])
	floor_build(pts[mid + 1:], axis[mid + 1:])
}

@(private = "file")
floor_nearest :: proc(pts: [][3]f64, axis: []u8, q: [3]f64, best: ^f64) {
	n := len(pts)
	if n == 0 do return
	mid := n / 2
	p := pts[mid]
	d := p - q
	best^ = min(best^, d.x * d.x + d.y * d.y + d.z * d.z)
	if n == 1 do return
	ax := int(axis[mid])
	diff := q[ax] - p[ax]
	near, far := pts[:mid], pts[mid + 1:]
	near_ax, far_ax := axis[:mid], axis[mid + 1:]
	if diff > 0 {
		near, far = far, near
		near_ax, far_ax = far_ax, near_ax
	}
	floor_nearest(near, near_ax, q, best)
	if diff * diff < best^ do floor_nearest(far, far_ax, q, best)
}
