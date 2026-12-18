package cpu

// Adam per parameter, as torch.optim.Adam (no weight decay): the reference
// for the GPU's (train_fit.odin). Parameters, gradients and both moments are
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
// trained past 1 (to make up for a low opacity) is clipped there.
adam_step :: proc(a: Adam, t: int, params, grads, m, v: []f64) {
	assert(len(params) == len(grads) && len(m) == len(params) && len(v) == len(params))
	lr := adam_rates(a)
	bc1 := 1 - math.pow(a.beta1, f64(t))
	bc2 := 1 - math.pow(a.beta2, f64(t))
	for i in 0 ..< len(params) {
		g := grads[i]
		m[i] = a.beta1 * m[i] + (1 - a.beta1) * g
		v[i] = a.beta2 * v[i] + (1 - a.beta2) * g * g
		params[i] -= lr[i % TRAIN_PARAMS] * (m[i] / bc1) / (math.sqrt(v[i] / bc2) + a.eps)
		if i % TRAIN_PARAMS >= 11 do params[i] = clamp(params[i], 0, 1)
	}
}
