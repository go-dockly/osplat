package cpu

// Adam per parameter, as torch.optim.Adam (no weight decay): the reference
// for the GPU's (train/fit.odin). Parameters, gradients and both moments are
// flat, TRAIN_PARAMS per splat in Train_Splat's order; the learning rate is
// per parameter group.

import "core:math"

Adam :: struct {
	lr_position:  f64,
	lr_log_scale: f64,
	lr_rotation:  f64,
	lr_opacity:   f64,
	lr_colour:    f64,
	beta1, beta2: f64,
	eps:          f64,
	// 0072, Brush's colour (brush_adam): Adam-mini over the three channels,
	// one second moment a splat (adam_colour_mini, the degree-0 case of
	// brush_sh_adam_mini), and the parameter left free: Brush clamps only
	// the colour it draws, at 0 (the projection's max(colour, 0)), and
	// osplat clamps to [0, 1] at export. Otherwise per channel, and
	// clamped to [0, 1] after each step.
	brush_colour: bool,
	// SH trained beside a capture's colour: per channel as 3DGS, but not
	// clamped. The colour drawn is base + bands (clamped at 0 there), so a
	// base outside [0, 1] is right for a capture that has SH.
	free_colour:  bool,
}

// 3DGS's rates, the position's scaled by the scene's extent as its spatial
// learning-rate scale does, the colour's as its DC term's (here the colour
// itself is trained, not SH)
adam_default :: proc(extent: f64) -> Adam {
	return {
		lr_position = 1.6e-4 * extent, lr_log_scale = 5e-3, lr_rotation = 1e-3, lr_opacity = 5e-2, lr_colour = 2.5e-3,
		beta1 = 0.9, beta2 = 0.999, eps = 1e-15,
	}
}

// the rate of each of a splat's TRAIN_PARAMS
adam_rates :: proc(a: Adam) -> (lr: [TRAIN_PARAMS]f64) {
	for j in 0 ..< 3 do lr[j] = a.lr_position
	for j in 3 ..< 6 do lr[j] = a.lr_log_scale
	for j in 6 ..< 10 do lr[j] = a.lr_rotation
	lr[10] = a.lr_opacity
	for j in 11 ..< 14 do lr[j] = a.lr_colour
	return
}

// step t counts from 1. The colour is kept in [0, 1] after its update: the
// viewer, sandtable and the exported file hold it in 8 bits, so a colour
// trained past 1 (to make up for a low opacity) is clipped there. With
// a.brush_colour, the colour goes through adam_colour_mini instead.
adam_step :: proc(a: Adam, t: int, params, grads, m, v: []f64) {
	assert(len(params) == len(grads) && len(m) == len(params) && len(v) == len(params))
	lr := adam_rates(a)
	bc1 := 1 - math.pow(a.beta1, f64(t))
	bc2 := 1 - math.pow(a.beta2, f64(t))
	for i in 0 ..< len(params) {
		if a.brush_colour && i % TRAIN_PARAMS >= 11 {
			if i % TRAIN_PARAMS == 11 do adam_colour_mini(a, t, params[i:][:3], grads[i:][:3], m[i:][:3], v[i:][:3])
			continue
		}
		g := grads[i]
		m[i] = a.beta1 * m[i] + (1 - a.beta1) * g
		v[i] = a.beta2 * v[i] + (1 - a.beta2) * g * g
		params[i] -= lr[i % TRAIN_PARAMS] * (m[i] / bc1) / (math.sqrt(v[i] / bc2) + a.eps)
		if i % TRAIN_PARAMS >= 11 && !a.free_colour do params[i] = clamp(params[i], 0, 1)
	}
}

// 0072: Brush's Adam-mini on one splat's colour at SH degree 0 (adam_scaled.rs
// with reduce_moment_2; brush_sh_adam_mini with no bands, unclamped): one
// second moment over the three channels, the mean of (SH_C0 g)² (Brush's DC
// is in SH units, osplat's colour in RGB), kept in all three v slots; m per
// channel in RGB; each channel moves by SH_C0² lr_dc m / (sqrt(v) + eps),
// lr_dc = a.lr_colour / SH_C0. No clamp.
adam_colour_mini :: proc(a: Adam, t: int, colour, g, m, v: []f64) {
	bc1 := 1 - math.pow(a.beta1, f64(t))
	bc2 := 1 - math.pow(a.beta2, f64(t))
	sq := SH_C0_64 * SH_C0_64 * (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]) / 3
	vs := a.beta2 * v[0] + (1 - a.beta2) * sq
	denom := math.sqrt(vs / bc2) + a.eps
	for c in 0 ..< 3 {
		v[c] = vs
		m[c] = a.beta1 * m[c] + (1 - a.beta1) * g[c]
		colour[c] -= SH_C0_64 * a.lr_colour * (m[c] / bc1) / denom
	}
}
