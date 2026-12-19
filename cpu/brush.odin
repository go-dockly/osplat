package cpu

// Brush's training recipe (0060 onwards, --recipe brush with --from-points),
// as ArthurBrussee/brush `main` at 28ee6ee (16 Dec 2026) has it:
// crates/brush-train/src/{config,train,splat_init}.rs. This patch brings its
// rates, their schedule and its start; its noise, refine and filters follow
// in later patches (the README's "Brush's recipe" lists which are in).
//
// Rates (config.rs). Brush's position rate is a fraction of the scene's size,
// as 3DGS's, but the size is the splats' own: the middle side of the box
// holding the middle 80% of their positions on each axis (bounds_from_pos at
// BOUND_PERCENTILE, median_size), taken at the start and again after every
// refine. It falls exponentially from 2e-5 to 2e-7 of that size over the run:
// lr(n) = 2e-5 decay^(n - 1) size, decay = (2e-7 / 2e-5)^(1 / steps).
// The colour's 2e-3 is on the SH coefficient's DC term, and a step of it
// moves the colour by SH_C0 of that: owgpu trains the colour itself, so its
// rate is 2e-3 SH_C0. The higher SH bands (0059's rest, in SH units) take
// 2e-3 / 10, from step 1 (Brush has no degree ramp).
//
// Start (splat_init.rs, to_init_splats): each point a sphere of half the
// mean of the distances to its 2 nearest others, clamped to [1e-3, 0.1 of
// the median size of the points' 75% box]; opacity 0.5, rotation identity,
// the point's colour.
//
// Noise (train.rs, step; 0061): after Adam, every splat the view does not cull
// moves by N(0, I) (1 - o)^150 times the position's rate times 50, each axis
// within +- the box's median size; o is the opacity the forward drew with
// (before the update). Isotropic, not shaped by the splat as MCMC's: a faint
// small splat moves as far as a faint large one. Brush has no opacity or
// scale regulariser (its opacity decay comes with the refine).
//
// Adam (train.rs, AdamScaled): beta 0.9 and 0.999, eps 1e-15, every splat
// stepped every step, the culled with a zero gradient (their m and v decay
// and the momentum carries them): Brush's renderer hands culled splats a zero
// row, and its Adam steps the whole tensor.

import "core:math"
import "core:slice"

Recipe :: enum {
	Mcmc,  // gsplat's 3DGS-MCMC (cpu/mcmc.odin), 0052
	Brush, // Brush's (this file), 0060 onwards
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

// Brush's rates in owgpu's parameters (the colour in RGB, see above); the
// position's is set each step by brush_lr_position
brush_adam :: proc(median_size: f64) -> Adam {
	return {
		lr_position = brush_lr_position(1, 1, median_size),
		lr_log_scale = BRUSH_LR_SCALE, lr_rotation = BRUSH_LR_ROTATION, lr_opacity = BRUSH_LR_OPACITY,
		lr_colour = BRUSH_LR_COEFFS_DC * SH_C0_64,
		beta1 = 0.9, beta2 = 0.999, eps = 1e-15,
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

@(private = "file")
is_finite_f32 :: #force_inline proc(x: f32) -> bool {
	return transmute(u32)x & 0x7f80_0000 != 0x7f80_0000 // bits: Metal's fast maths aside, as 0057
}
