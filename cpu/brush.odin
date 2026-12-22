package cpu

// Brush's training recipe (0060 onwards, --recipe brush with --from-points),
// as ArthurBrussee/brush `main` at 28ee6ee (16 Dec 2026) has it:
// crates/brush-train/src/{config,train,splat_init}.rs. This patch brings its
// rates, their schedule and its start; its noise, refine and filters follow
// in later patches (docs/training.md lists which are in).
//
// Rates (config.rs). Brush's position rate is a fraction of the scene's size,
// as 3DGS's, but the size is the splats' own: the middle side of the box
// holding the middle 80% of their positions on each axis (bounds_from_pos at
// BOUND_PERCENTILE, median_size), taken at the start and again after every
// refine. It falls exponentially from 2e-5 to 2e-7 of that size over the run:
// lr(n) = 2e-5 decay^(n - 1) size, decay = (2e-7 / 2e-5)^(1 / steps).
// The colour's 2e-3 is on the SH coefficient's DC term, and a step of it
// moves the colour by SH_C0 of that: osplat trains the colour itself, so its
// rate is 2e-3 SH_C0. The higher SH bands (0059's rest, in SH units) take
// 2e-3 / 10, from step 1 (Brush has no degree ramp).
//
// Start (splat_init.rs, to_init_splats): each point a sphere of half the
// mean of the distances to its 2 nearest others, clamped to [1e-3, 0.1 of
// the median size of the points' 75% box]; opacity 0.5, rotation identity,
// the point's colour.
//
// Noise (train.rs, step; 0061): after Adam, every splat the view drew (a
// fragment of it blended: Brush's visible, from its rasteriser) moves by N(0, I) (1 - o)^150 times the position's rate times 50, each axis
// within +- the box's median size; o is the opacity the forward drew with
// (before the update). Isotropic, not shaped by the splat as MCMC's: a faint
// small splat moves as far as a faint large one. Brush has no opacity or
// scale regulariser (its opacity decay comes with the refine).
//
// Refine record (stats.rs, RefineRecord, and the renderer's backward and
// forward; 0062): per splat, over the steps since the last refine,
//   weight  the most one step gave: the sum over the splat's fragments of
//           |dL/dcentre (pixels) * (w, h)| / the pixel's final alpha (at
//           least 1e-5), Brush's v_refine_weight; Brush leaves out fragments
//           at its alpha cap, osplat those its alpha_max clamps
//   seen    the steps whose forward drew it (blended a fragment of it), not
//           merely did not cull it: Brush's vis_weight sums its rasteriser's
//           visible. A splat hidden behind a surface, or too faint to reach
//           1/255 anywhere, is not seen, so the refine cannot pick it to
//           replace into or grow
//   extent  the most of its on-screen half size over the image's, max(ex / w,
//           ey / h), ex and ey where its alpha falls to 1/255: sqrt(2 ln(255
//           o) cov_xx) and sqrt(2 ln(255 o) cov_yy) of the 2D covariance
//           (with its 0.3 px² blur; Brush's compute_bbox_extent)
// The loss is the same mean over 3 w h channels as Brush's, so the weight's
// scale, and the growth threshold 0.0025 on it, carry over.
//
// Adam (train.rs, AdamScaled): beta 0.9 and 0.999, eps 1e-15, every splat
// stepped every step, the culled with a zero gradient (their m and v decay
// and the momentum carries them): Brush's renderer hands culled splats a zero
// row, and its Adam steps the whole tensor.

import "core:math"
import "core:math/rand"
import "core:slice"

Recipe :: enum {
	Mcmc,  // gsplat's 3DGS-MCMC (cpu/mcmc.odin), 0052
	Brush, // Brush's (this file), 0060 onwards
	Triangles, // no splats: a mesh that ends opaque (cpu/tri.odin, cpu/tri_mesh.odin)
}

BRUSH_LR_MEAN :: 2e-5       // times the median size, at step 1
BRUSH_LR_MEAN_END :: 2e-7   // at the last step
BRUSH_LR_SCALE :: 5e-3      // log scale
BRUSH_LR_ROTATION :: 2e-3
BRUSH_LR_OPACITY :: 0.012   // opacity logit
BRUSH_LR_COEFFS_DC :: 2e-3  // on SH's DC term
BRUSH_LR_SH_SCALE :: 10.0   // the higher bands: the DC's rate over this
BRUSH_BOUND_PERCENTILE :: 0.8 // the box the position's rate is scaled by
BRUSH_INIT_PERCENTILE :: 0.75 // the box the start's scales are clamped by
BRUSH_NOISE_WEIGHT :: 50.0 // mean_noise_weight
BRUSH_NOISE_POWER :: 150   // the fade (1 - o)^this
BRUSH_GROWTH_THRESHOLD :: 0.0025 // growth_grad_threshold, on the record's weight (0063)
BRUSH_GROWTH_FRACTION :: 0.25    // growth_select_fraction
BRUSH_SPLIT_SCREEN :: 0.5        // split_at_screen_size, on the record's extent
BRUSH_INIT_OPACITY :: 0.5
BRUSH_INIT_SCALE_MIN :: 1e-3
BRUSH_INIT_SCALE_BOX :: 0.1 // of the median size, at most
SH_C0_64 :: 0.28209479177387814 // SH_C0 in f64

// The box holding the middle `percentile` of the values on each axis, as
// Brush's bounds_from_pos: sorted, from index (1 - p) / 2 n to
// min(n - 1, (1 + p) / 2 n), both truncated. Not-finite values are left out.
// Returns its centre and half sides (Brush's BoundingBox extent).
brush_bounds :: proc(pos: [][3]f32, percentile: f64) -> (centre, extent: [3]f64) {
	vals := make([]f32, len(pos))
	defer delete(vals)
	for a in 0 ..< 3 {
		n := 0
		for p in pos do if is_finite_f32(p[a]) {
			vals[n] = p[a]
			n += 1
		}
		if n == 0 {
			centre[a], extent[a] = 0, 1 // Brush's unit box
			continue
		}
		v := vals[:n]
		pc := f32(percentile) // in f32 as Brush's, so the indices are its
		lo := int((1 - pc) / 2 * f32(n))
		hi := min(n - 1, int((1 + pc) / 2 * f32(n)))
		vlo := select_nth(v, lo)
		vhi := select_nth(v, hi)
		centre[a] = (f64(vlo) + f64(vhi)) / 2
		extent[a] = (f64(vhi) - f64(vlo)) / 2
	}
	return
}

// Brush's median_size: the middle of the box's three sides (twice the middle
// half side)
brush_median_size :: proc(extent: [3]f64) -> f64 {
	e := extent
	slice.sort(e[:])
	return 2 * e[1]
}

// the position's rate at step n (from 1) of `steps`
brush_lr_position :: proc(n, steps: int, median_size: f64) -> f64 {
	decay := 1.0
	if steps > 1 do decay = math.pow(BRUSH_LR_MEAN_END / BRUSH_LR_MEAN, 1 / f64(steps))
	return BRUSH_LR_MEAN * math.pow(decay, f64(n - 1)) * median_size
}

// Brush's rates in osplat's parameters (the colour in RGB, see above); the
// position's is set each step by brush_lr_position
brush_adam :: proc(median_size: f64) -> Adam {
	return {
		lr_position = brush_lr_position(1, 1, median_size),
		lr_log_scale = BRUSH_LR_SCALE, lr_rotation = BRUSH_LR_ROTATION, lr_opacity = BRUSH_LR_OPACITY,
		lr_colour = BRUSH_LR_COEFFS_DC * SH_C0_64,
		beta1 = 0.9, beta2 = 0.999, eps = 1e-15,
		brush_colour = true, // 0072: Adam-mini at degree 0 too, the colour unclamped
	}
}

// the higher SH bands' rate (0059's rest coefficients are in SH units)
brush_lr_sh_rest :: proc() -> f64 {
	return BRUSH_LR_COEFFS_DC / BRUSH_LR_SH_SCALE
}

// Brush's position noise for splat i at step t (noise_normal3's draw, as the
// GPU's): factor = the position's rate times BRUSH_NOISE_WEIGHT, o the opacity
// before the update. (1 - o)^150 by squaring, as the shader does.
brush_noise :: proc(o, factor, clamp_to: f64, i, t, seed: u32) -> [3]f64 {
	return brush_noise_shaped(o, factor, clamp_to, noise_normal3(i, t, seed))
}

brush_noise_shaped :: proc(o, factor, clamp_to: f64, e: [3]f64) -> (d: [3]f64) {
	fade := brush_fade(o)
	for k in 0 ..< 3 do d[k] = clamp(factor * fade * e[k], -clamp_to, clamp_to)
	return
}

// (1 - o)^150 = x^128 x^16 x^4 x^2
brush_fade :: proc(o: f64) -> f64 {
	x := max(1 - o, 0)
	x2 := x * x
	x4 := x2 * x2
	x16 := x4 * x4 * x4 * x4
	x128 := x16 * x16 * x16 * x16 * x16 * x16 * x16 * x16
	return x128 * x16 * x4 * x2
}

// one fragment's share of the refine weight: dc is dL/dcentre in pixels
brush_refine_weight :: proc(dc: [2]f64, w, h: int, a_final: f64) -> f64 {
	x, y := dc.x * f64(w), dc.y * f64(h)
	return math.sqrt(x * x + y * y) / max(a_final, 1e-5)
}

// Brush's on-screen extent of a projected splat, as a share of the image;
// 0 where it never reaches alpha 1/255 or its conic is degenerate
brush_screen_extent :: proc(s: Blend_Splat, w, h: int) -> f64 {
	a, b, c := s.conic[0], s.conic[1], s.conic[2]
	det := a * c - b * b
	if det <= 0 || !(s.opacity * 255 >= 1) do return 0
	p := 2 * math.ln(255 * s.opacity) / det
	return max(math.sqrt(p * c) / f64(w), math.sqrt(p * a) / f64(h))
}

// The record over the live splats (Brush's RefineRecord)
Brush_Record :: struct {
	weight, seen, extent: []f64,
}

brush_record_make :: proc(n: int, allocator := context.allocator) -> Brush_Record {
	return {make([]f64, n, allocator), make([]f64, n, allocator), make([]f64, n, allocator)}
}

brush_record_destroy :: proc(r: ^Brush_Record, allocator := context.allocator) {
	delete(r.weight, allocator)
	delete(r.seen, allocator)
	delete(r.extent, allocator)
	r^ = {}
}

// one step into the record; a weight not finite counts as 0, a large one is
// held at 1e32 (Brush's project_backwards, in f32 there: its sum of an f32
// overflow is inf, so 0). visible: not culled by the projection; drawn: a
// fragment of it blended (blend_forward's drawn; nil: as visible), what
// counts it seen.
brush_record_gather :: proc(r: ^Brush_Record, weight, extent: []f64, visible: []bool, drawn: []bool = nil) {
	for i in 0 ..< len(r.weight) {
		if !visible[i] do continue
		wv := weight[i]
		wv = min(wv, 1e32) if wv >= 0 && wv <= math.F64_MAX else 0 // NaN, inf and negatives to 0
		r.weight[i] = max(r.weight[i], wv)
		if drawn == nil || drawn[i] do r.seen[i] += 1

		r.extent[i] = max(r.extent[i], extent[i])
	}
}

// Brush's start from COLMAP's points, in the viewer's frame (as
// points_to_splats; over max_n points, a random max_n of them, the
// distances taken over all)
brush_points_to_splats :: proc(points: []Colmap_Point, max_n: int, seed: u64 = 1, allocator := context.allocator) -> []Packed_Splat {
	n := len(points)
	pts := make([][3]f64, n)
	defer delete(pts)
	for p, i in points do pts[i] = colmap_point_rub(p.xyz)
	near := nearest3_sq(pts)
	defer delete(near)
	pos32 := make([][3]f32, n)
	defer delete(pos32)
	for p, i in pts do pos32[i] = {f32(p.x), f32(p.y), f32(p.z)}
	_, ext := brush_bounds(pos32, BRUSH_INIT_PERCENTILE)
	smax := max(BRUSH_INIT_SCALE_BOX * brush_median_size(ext), BRUSH_INIT_SCALE_MIN)
	order := points_subset(n, max_n, seed)
	defer delete(order)
	out := make([]Packed_Splat, len(order), allocator)
	a := u32(to_u8(BRUSH_INIT_OPACITY))
	for i, k in order {
		s := f64(1) // fewer than 3 points: Brush gives log scale 0
		if n >= 3 do s = clamp((math.sqrt(near[i][0]) + math.sqrt(near[i][1])) / 4, BRUSH_INIT_SCALE_MIN, smax)
		c := points[i].rgb
		h := f16(s)
		out[k] = {
			pos   = pos32[i],
			rgba  = u32(c[0]) | u32(c[1]) << 8 | u32(c[2]) << 16 | a << 24,
			rot   = {0, 0, 0, 1},
			scale = {h, h, h, 0},
		}
	}
	return out
}

// the k-th smallest of v (reorders v), by quickselect
@(private = "file")
select_nth :: proc(v: []f32, k: int) -> f32 {
	lo, hi := 0, len(v) - 1
	for hi > lo {
		pivot := v[(lo + hi) / 2]
		i, j := lo, hi
		for i <= j {
			for v[i] < pivot do i += 1
			for v[j] > pivot do j -= 1
			if i <= j {
				v[i], v[j] = v[j], v[i]
				i += 1
				j -= 1
			}
		}
		if k <= j do hi = j
		else if k >= i do lo = i
		else do break
	}
	return v[k]
}

@(private = "package") // also brush_floor_test
is_finite_f32 :: #force_inline proc(x: f32) -> bool {
	return transmute(u32)x & 0x7f80_0000 != 0x7f80_0000 // bits: Metal's fast maths aside, as 0057
}

// ---------------------------------------------------------------------------
// Brush's refine (0063; train.rs refine and refine_splats), on the records
// read back as MCMC's are. Every BRUSH_REFINE_EVERY steps (Brush's iter, the
// 0-based step just done, a multiple of it and not 0) while the run is at
// most BRUSH_REFINE_UNTIL of the way:
//   prune    opacity under 1/255, a scale or the centre's distance from the
//            box's centre (on any axis) past 100 times the box's largest half
//            side, any parameter not finite
//   replace  as many as were pruned, sampled without replacement by opacity
//            among the splats seen since the last refine
//   oversize every seen splat wider than half the image (the record's
//            extent), up to the cap, in index order
//   grow     while iter is under the growth stop (15,000, at most the run):
//            of the seen splats whose record weight passes 0.0025, a quarter
//            (rounded) less the pruned, up to the cap, sampled without
//            replacement by weight; a splat picked twice splits once
//   split    every picked splat into itself and a child: each axis's scale
//            times k = 1 - (s² / max s²) (1 - k_max), k_max = min(1/√2, 0.5 /
//            its extent), so the long axis shrinks by k_max and the short ones
//            hardly; parent and child offset by -+ R (sqrt(1 - k²) s) along
//            the axes, the centroid kept; both opacity 1 - (1 - o)^(1/√2)
//            clamped to [1/255, 1 - 1/255]; the child's rotation normalised,
//            the parent's left as it is; both their Adam moments cleared
//   decay    every splat's opacity less 0.004 (1 - iter / steps), clamped to
//            [1e-12, 1 - 1e-12]
// Brush removes the pruned and appends the children; osplat puts the children
// into the pruned slots first, then past the live, so no live splat moves
// (the SH's copies stay a plain copy, cpu.Refine_Moves phase 0). Slots left
// empty (fewer children than pruned, which Brush's sampling only allows when
// there are fewer candidates) wait in Brush_Refine.free at opacity logit
// BRUSH_FREE_LOGIT, drawn as nothing and counted as no splat. The box
// (centre and half sides) for the prune is the one from the last refine;
// the caller takes the new one after (brush_bounds over the live).

BRUSH_REFINE_EVERY :: 200
BRUSH_REFINE_UNTIL :: 0.95
BRUSH_GROWTH_STOP :: 15000
BRUSH_MIN_OPACITY :: 1.0 / 255
BRUSH_BOUND_FACTOR :: 100.0
BRUSH_OPACITY_DECAY :: 0.004
BRUSH_FREE_LOGIT :: -30
BRUSH_MAX_SPLATS :: 10_000_000
BRUSH_BACKGROUND_NOISE :: 0.1 // background_noise_strength

// Brush's training background (0064; train.rs sample_background_color): its
// base, black, plus a uniform draw in [-0.1, 0.1) a channel, clamped to
// [0, 1], new every step. Where the splats leave a pixel's alpha short of 1
// the background shows, so a hole costs loss whatever its colour: coverage
// is pushed to opaque. Scores stay on the viewer's fixed background.
brush_background :: proc(gen: rand.Generator) -> (bg: [3]f32) {
	for c in 0 ..< 3 do bg[c] = clamp(f32(rand.float64_range(-BRUSH_BACKGROUND_NOISE, BRUSH_BACKGROUND_NOISE, gen)), 0, 1)
	return
}

Brush_Refine :: struct {
	free: [dynamic]int, // empty slots under the live count, ascending
}

Brush_Refine_Stats :: struct {
	live_before, live, splats: int, // slots in use before and after; splats: those not free
	pruned:      int,
	pruned_by:   [4]int, // opacity, scale, bounds, not finite
	replaced, oversized, grown: int,
	over_threshold: int,
	free:        int,
}

BRUSH_PRUNE_NAMES :: [4]string{"opacity", "scale", "bounds", "not finite"}

brush_refine_due :: proc(iter, steps: int) -> bool {
	return iter > 0 && iter % BRUSH_REFINE_EVERY == 0 && f64(iter) / f64(max(steps, 1)) <= BRUSH_REFINE_UNTIL
}

brush_growth_stop :: proc(steps: int) -> int {
	return min(BRUSH_GROWTH_STOP, steps)
}

brush_refine_destroy :: proc(r: ^Brush_Refine) {
	delete(r.free)
	r^ = {}
}

// params, m and v hold the live (live rows) and room past them, up to the
// cap or twice the live, whichever is less; rec is the record of the live.
brush_refine :: proc(r: ^Brush_Refine, params, m, v: []Record, rec: [][4]f32, live, cap, iter, steps: int, box_centre, box_extent: [3]f64, gen: rand.Generator, moves: ^Refine_Moves = nil) -> (st: Brush_Refine_Stats) {
	st.live_before = live
	is_free := make([]bool, live)
	defer delete(is_free)
	for f in r.free do is_free[f] = true
	maxb := BRUSH_BOUND_FACTOR * max(box_extent.x, box_extent.y, box_extent.z)

	// prune
	pruned := make([dynamic]int)
	defer delete(pruned)
	for i in 0 ..< live {
		if is_free[i] do continue
		p := params[i]
		why := -1
		for x in p[:15] do if !is_finite_f32(x) do why = 3
		if why < 0 {
			if sigmoid64(f64(p[R_OPACITY])) < BRUSH_MIN_OPACITY do why = 0
			else {
				for k in 0 ..< 3 do if math.exp(f64(p[R_LOG_SCALE + k])) > maxb do why = 1
				if why < 0 do for k in 0 ..< 3 do if abs(f64(p[R_POS + k]) - box_centre[k]) > maxb do why = 2
			}
		}
		if why >= 0 {
			st.pruned_by[why] += 1
			append(&pruned, i)
			is_free[i] = true
			params[i] = brush_free_record()
			m[i], v[i] = {}, {}
		}
	}
	st.pruned = len(pruned)
	splats := 0
	for i in 0 ..< live do if !is_free[i] do splats += 1

	picked := make([]bool, live)
	defer delete(picked)
	n_picked := 0
	weights := make([]f64, live)
	defer delete(weights)
	seen :: proc(rec: [][4]f32, i: int) -> bool {return rec[i].y > 0}

	// replace the pruned
	if st.pruned > 0 {
		for i in 0 ..< live do weights[i] = 0 if is_free[i] || !seen(rec, i) else sigmoid64(f64(params[i][R_OPACITY]))
		picks := brush_sample(weights, st.pruned, gen)
		defer delete(picks)
		for s in picks do if !picked[s] {
			picked[s] = true
			n_picked += 1
		}
		st.replaced = n_picked
	}
	// oversized
	budget := max(cap - (splats + n_picked), 0)
	for i in 0 ..< live {
		if budget == 0 do break
		if is_free[i] || !seen(rec, i) || !(f64(rec[i].z) > BRUSH_SPLIT_SCREEN) do continue
		if !picked[i] {
			picked[i] = true
			n_picked += 1
			st.oversized += 1
			budget -= 1
		}
	}
	// grow
	if iter < brush_growth_stop(steps) {
		for i in 0 ..< live {
			over := !is_free[i] && seen(rec, i) && f64(rec[i].x) > BRUSH_GROWTH_THRESHOLD
			weights[i] = f64(rec[i].x) if over else 0
			if over do st.over_threshold += 1
		}
		grow := int(math.round(f64(st.over_threshold) * BRUSH_GROWTH_FRACTION))
		grow = max(grow - st.pruned, 0)
		grow = min(grow, max(cap - (splats + n_picked), 0))
		if grow > 0 {
			picks := brush_sample(weights, grow, gen)
			defer delete(picks)
			for s in picks do if !picked[s] {
				picked[s] = true
				n_picked += 1
				st.grown += 1
			}
		}
	}

	// split, children into the free slots, then past the live
	free_all := make([dynamic]int)
	defer delete(free_all)
	for i in 0 ..< live do if is_free[i] do append(&free_all, i)
	used := 0
	new_live := live
	for s in 0 ..< live do if picked[s] {
		d: int
		if used < len(free_all) {
			d = free_all[used]
			used += 1
		} else {
			d = new_live
			new_live += 1
		}
		assert(d < len(params), "brush_refine: no room for a child")
		parent, child := brush_split(params[s], f64(rec[s].z))
		params[s], params[d] = parent, child
		m[s], v[s], m[d], v[d] = {}, {}, {}, {}
		if moves != nil do append(&moves.phase[0], [2]i32{i32(s), i32(d)})
	}
	clear(&r.free)
	for k in used ..< len(free_all) do append(&r.free, free_all[k])

	// decay
	t := clamp(f64(iter) / f64(max(steps, 1)), 0, 1)
	minus := BRUSH_OPACITY_DECAY * (1 - t)
	still_free := make([]bool, new_live)
	defer delete(still_free)
	for f in r.free do still_free[f] = true
	for i in 0 ..< new_live do if !still_free[i] {
		o := clamp(sigmoid64(f64(params[i][R_OPACITY])) - minus, 1e-12, 1 - 1e-12)
		params[i][R_OPACITY] = f32(math.ln(o / (1 - o)))
	}
	st.live = new_live
	st.free = len(r.free)
	st.splats = new_live - st.free
	return
}

// a free slot: drawn as nothing
brush_free_record :: proc() -> (p: Record) {
	p[R_OPACITY] = BRUSH_FREE_LOGIT
	p[R_ROT + 3] = 1
	return
}

// One splat into parent and child (see above); extent is its record's.
brush_split :: proc(p: Record, extent: f64) -> (parent, child: Record) {
	q := [4]f64{f64(p[R_ROT]), f64(p[R_ROT + 1]), f64(p[R_ROT + 2]), f64(p[R_ROT + 3])} // x y z w
	ql := max(math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w), 1e-32)
	q /= ql
	x, y, z, w := q.x, q.y, q.z, q.w
	R := matrix[3, 3]f64{
		1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
		2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
		2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
	}
	ls := [3]f64{f64(p[R_LOG_SCALE]), f64(p[R_LOG_SCALE + 1]), f64(p[R_LOG_SCALE + 2])}
	s := [3]f64{math.exp(ls.x), math.exp(ls.y), math.exp(ls.z)}
	s2 := s * s
	mx := max(max(s2.x, s2.y, s2.z), 1e-30)
	k_max := min(1 / math.SQRT_TWO, BRUSH_SPLIT_SCREEN / max(extent, 1e-6))
	off: [3]f64
	new_ls: [3]f64
	for a in 0 ..< 3 {
		k := 1 - s2[a] / mx * (1 - k_max)
		off[a] = math.sqrt(max(1 - k * k, 0)) * s[a]
		new_ls[a] = ls[a] + math.ln(k)
	}
	world := R * off
	o := sigmoid64(f64(p[R_OPACITY]))
	no := clamp(1 - math.pow(1 - o, 1 / math.SQRT_TWO), BRUSH_MIN_OPACITY, 1 - BRUSH_MIN_OPACITY)
	logit := f32(math.ln(no / (1 - no)))
	parent, child = p, p
	for a in 0 ..< 3 {
		parent[R_POS + a] = f32(f64(p[R_POS + a]) - world[a])
		child[R_POS + a] = f32(f64(p[R_POS + a]) + world[a])
		parent[R_LOG_SCALE + a] = f32(new_ls[a])
		child[R_LOG_SCALE + a] = f32(new_ls[a])
	}
	parent[R_OPACITY], child[R_OPACITY] = logit, logit
	for k in 0 ..< 4 do child[R_ROT + k] = f32(q[k])
	return
}

// k distinct indices sampled without replacement by weight (Efraimidis and
// Spirakis' keys u^(1/w), as Brush's rand sample_weighted): the k largest
// ln(u) / w; weights not finite or not positive are never picked; all of
// them if there are k or fewer. Ascending.
brush_sample :: proc(weights: []f64, k: int, gen: rand.Generator) -> []int {
	Key :: struct {
		key: f64,
		i:   i32,
	}
	keys := make([dynamic]Key, 0, len(weights))
	defer delete(keys)
	for wv, i in weights do if wv > 0 && wv <= math.F64_MAX {
		u := 1 - rand.float64(gen) // in (0, 1]
		append(&keys, Key{math.ln(u) / wv, i32(i)})
	}
	out := make([dynamic]int, 0, min(k, len(keys)))
	if k <= 0 do return out[:]
	if len(keys) > k {
		// quickselect: the k largest keys first
		ks := keys[:]
		lo, hi := 0, len(ks) - 1
		target := k - 1
		for hi > lo {
			pivot := ks[(lo + hi) / 2].key
			i, j := lo, hi
			for i <= j {
				for ks[i].key > pivot do i += 1
				for ks[j].key < pivot do j -= 1
				if i <= j {
					ks[i], ks[j] = ks[j], ks[i]
					i += 1
					j -= 1
				}
			}
			if target <= j do hi = j
			else if target >= i do lo = i
			else do break
		}
		resize(&keys, k)
	}
	for kk in keys do append(&out, int(kk.i))
	slice.sort(out[:])
	return out[:]
}

// ---------------------------------------------------------------------------
// Brush's Adam-mini for the colour and SH (0065; adam_scaled.rs with
// reduce_moment_2 on sh_coeffs, train.rs). Brush keeps a splat's colour as
// one tensor row of (degree + 1)² coefficients by 3 channels, the DC first,
// and its second moment as one number a row: the mean of g² over the row.
// The DC steps at 2e-3, the bands at 2e-3 / 10, each m / (sqrt(v) + eps)
// with that shared v. osplat keeps the DC as the base colour in RGB, base =
// SH_C0 dc + 0.5, so dL/ddc = SH_C0 dL/dbase and a step of dc moves the base
// by SH_C0 of it: here the base's m is in RGB, the row's v takes SH_C0² g²
// for it, and the base moves by SH_C0² lr_dc m / (sqrt(v) + eps). Not
// clamped (0072): Brush clamps only the colour it draws, at 0, as the SH
// forward does here; the export clamps to [0, 1]. A gradient not finite
// anywhere in the row skips the splat's step (0057's rule).
brush_sh_adam_mini :: proc(base: ^[3]f64, m_base: ^[3]f64, gb: [3]f64, rest, m_rest, grest: []f64, v_row: ^f64, lr_dc, lr_rest: f64, a: Adam, t: int) -> bool {
	sq := f64(SH_C0_64 * SH_C0_64) * (gb.x * gb.x + gb.y * gb.y + gb.z * gb.z)
	for g in gb do if !(abs(g) <= math.F64_MAX) do return false
	for g in grest {
		if !(abs(g) <= math.F64_MAX) do return false
		sq += g * g
	}
	bc1 := 1 - math.pow(a.beta1, f64(t))
	bc2 := 1 - math.pow(a.beta2, f64(t))
	v_row^ = a.beta2 * v_row^ + (1 - a.beta2) * sq / f64(3 + len(grest))
	denom := math.sqrt(v_row^ / bc2) + a.eps
	for c in 0 ..< 3 {
		m_base[c] = a.beta1 * m_base[c] + (1 - a.beta1) * gb[c]
		base[c] -= SH_C0_64 * SH_C0_64 * lr_dc * (m_base[c] / bc1) / denom
	}
	for j in 0 ..< len(grest) {
		m_rest[j] = a.beta1 * m_rest[j] + (1 - a.beta1) * grest[j]
		rest[j] -= lr_rest * (m_rest[j] / bc1) / denom
	}
	return true
}
