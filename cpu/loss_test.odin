package cpu

import "core:log"
import "core:math"
import "core:math/rand"
import "core:testing"

@(test)
loss_same_image :: proc(t: ^testing.T) {
	rng := rand.create(3)
	context.random_generator = rand.default_random_generator(&rng)
	w, h := 13, 9
	img := make([][3]f64, w * h, context.temp_allocator)
	for &c in img do c = {rand.float64(), rand.float64(), rand.float64()}
	l := loss_l1_ssim(img, img, w, h)
	testing.expectf(t, abs(l.loss) < 1e-12 && abs(l.ssim - 1) < 1e-12 && l.l1 == 0, "%v", l)
}

// Exposure: with no pull, the exact gain and offset a target was made with;
// the pull moves them toward 1 and 0, and an image already right stays.
@(test)
exposure_fit_recovers :: proc(t: ^testing.T) {
	rng := rand.create(9)
	context.random_generator = rand.default_random_generator(&rng)
	n := 4000
	img := make([][3]f64, n, context.temp_allocator)
	tgt := make([][3]f64, n, context.temp_allocator)
	G := [3]f64{1.3, 0.8, 1.05}
	O := [3]f64{-0.04, 0.06, 0.01}
	for i in 0 ..< n {
		img[i] = {rand.float64(), rand.float64(), rand.float64()}
		tgt[i] = G * img[i] + O
	}
	g, o := exposure_fit(img, tgt, 0)
	for c in 0 ..< 3 do testing.expectf(t, abs(g[c] - G[c]) < 1e-9 && abs(o[c] - O[c]) < 1e-9, "no pull: %v %v", g, o)
	gr, orr := exposure_fit(img, tgt)
	for c in 0 ..< 3 do testing.expectf(t, abs(gr[c] - 1) < abs(G[c] - 1) && abs(gr[c] - 1) > 0.5 * abs(G[c] - 1), "pulled: %v", gr)
	_ = orr
	// relative to a mean: the mean itself is identity, and it composes back
	rg, ro := exposure_relative(G, O, G, O)
	for c in 0 ..< 3 do testing.expectf(t, abs(rg[c] - 1) < 1e-12 && abs(ro[c]) < 1e-12, "the mean relative to itself: %v %v", rg, ro)
	MG := [3]f64{1.1, 0.9, 1}
	MO := [3]f64{0.05, -0.02, 0}
	rg, ro = exposure_relative(G, O, MG, MO)
	for c in 0 ..< 3 {
		x := 0.37
		back := rg[c] * (MG[c] * x + MO[c]) + ro[c]
		testing.expectf(t, abs(back - (G[c] * x + O[c])) < 1e-12, "relative after the mean is the photo's own: %v", back)
	}
	gs, os_ := exposure_fit(img, img)
	for c in 0 ..< 3 do testing.expectf(t, abs(gs[c] - 1) < 1e-12 && abs(os_[c]) < 1e-12, "already right: %v %v", gs, os_)
}

// The loss frees its planes: a temp allocation after it lands where one
// would have without it (photo after photo of scoring kept them all, 0045).
@(test)
loss_frees_its_planes :: proc(t: ^testing.T) {
	w, h := 64, 48
	img := make([][3]f64, w * h, context.temp_allocator)
	tgt := make([][3]f64, w * h, context.temp_allocator)
	for i in 0 ..< w * h do img[i], tgt[i] = {0.2, 0.4, 0.6}, {0.3, 0.4, 0.5}
	before := new(u64, context.temp_allocator)
	for _ in 0 ..< 3 do _ = loss_l1_ssim(img, tgt, w, h)
	after := new(u64, context.temp_allocator)
	gap := int(uintptr(after)) - int(uintptr(before))
	// 17 planes of 3072 f64 each a call: 418 KB if kept
	testing.expectf(t, gap > 0 && gap <= 64, "two temp allocations around three losses are %d bytes apart", gap)
}

// Every pixel's gradient against central differences of the loss, on images
// with smooth parts, edges and noise, and a target close to the image (as in
// training) and far from it. No pixel is equal to its target, so L1 is
// differentiable everywhere.
@(test)
loss_gradient :: proc(t: ^testing.T) {
	w, h := 17, 12
	worst: f64
	checked := 0
	for seed in 0 ..< 4 {
		rng := rand.create(u64(40 + seed))
		context.random_generator = rand.default_random_generator(&rng)
		img := make([][3]f64, w * h, context.temp_allocator)
		tgt := make([][3]f64, w * h, context.temp_allocator)
		near := seed % 2 == 0
		for y in 0 ..< h do for x in 0 ..< w {
			i := y * w + x
			for c in 0 ..< 3 {
				base := 0.5 + 0.3 * math.sin(f64(x) * 0.4 + f64(c)) * math.cos(f64(y) * 0.3)
				if x > w / 2 do base = 0.2 + 0.1 * f64(c) // an edge
				img[i][c] = base + 0.05 * rand.float64_range(-1, 1)
				tgt[i][c] = img[i][c] + (0.03 if near else 0.4) * rand.float64_range(-1, 1)
				if abs(tgt[i][c] - img[i][c]) < 1e-3 do tgt[i][c] += 2e-3
			}
		}
		grad := make([][3]f64, w * h, context.temp_allocator)
		l0 := loss_l1_ssim(img, tgt, w, h, grad)
		scale: f64
		for g in grad do for c in 0 ..< 3 do scale = max(scale, abs(g[c]))
		for i in 0 ..< w * h do for c in 0 ..< 3 {
			v := img[i][c]
			step := 1e-6
			img[i][c] = v + step
			lp := loss_l1_ssim(img, tgt, w, h).loss
			img[i][c] = v - step
			lm := loss_l1_ssim(img, tgt, w, h).loss
			img[i][c] = v
			num := (lp - lm) / (2 * step)
			err := abs(grad[i][c] - num) / max(abs(num), 1e-3 * scale)
			worst = max(worst, err)
			checked += 1
			testing.expectf(t, err < 1e-5, "seed %d pixel %d channel %d: %.9g, finite difference %.9g", seed, i, c, grad[i][c], num)
		}
		testing.expect(t, l0.loss > 0)
	}
	log.infof("loss: %d gradients checked, worst relative error %.2g", checked, worst)
}

// Adam takes a quadratic to its minimum, every parameter group at its own
// rate, and its first step is the rate times the sign of the gradient.
@(test)
adam_quadratic :: proc(t: ^testing.T) {
	a := adam_default(10)
	n := 3 * TRAIN_PARAMS
	p := make([]f64, n, context.temp_allocator)
	g := make([]f64, n, context.temp_allocator)
	m := make([]f64, n, context.temp_allocator)
	v := make([]f64, n, context.temp_allocator)
	target := make([]f64, n, context.temp_allocator)
	lr := adam_rates(a)
	for i in 0 ..< n do target[i] = 0.3 * f64(i % 7) - 0.8
	for i in 0 ..< n do g[i] = 2 * (p[i] - target[i])
	adam_step(a, 1, p, g, m, v)
	for i in 0 ..< n do testing.expectf(t, abs(p[i] - lr[i % TRAIN_PARAMS] * math.sign(target[i])) < 1e-9 * lr[i % TRAIN_PARAMS] + 1e-15, "first step %d: %g", i, p[i])
	for k in 2 ..= 20000 {
		for i in 0 ..< n do g[i] = 2 * (p[i] - target[i])
		adam_step(a, k, p, g, m, v)
	}
	for i in 0 ..< n do testing.expectf(t, abs(p[i] - target[i]) < 1e-2, "param %d: %g, want %g", i, p[i], target[i])
}

// At a2 = 0 (render and photo anticorrelated by -C2/2 at a pixel) the
// partials are finite and continuous: the old form S (2 my / a2) was 0 x inf,
// a NaN in dL/dC (0058). Elsewhere they equal the old form.
@(test)
ssim_partials_finite_where_a2_is_zero :: proc(t: ^testing.T) {
	old :: proc(a1, a2, b1, b2, ux, uy: f64) -> Ssim_Partials {
		s := a1 * a2 / (b1 * b2)
		return {s, s * (2 * uy / a1 - 2 * uy / a2 - 2 * ux / b1 + 2 * ux / b2), -s / b2, 2 * s / a2}
	}
	ux, uy := 0.31, 0.27
	a1 := 2 * ux * uy + SSIM_C1
	b1 := ux * ux + uy * uy + SSIM_C1
	b2 := 0.004 + SSIM_C2
	for uy0 in ([]f64{uy, 0}) {
		z := ssim_partials(a1, 0, b1, b2, ux, uy0)
		for v in ([]f64{z.s, z.dm, z.dxx, z.dxy}) do testing.expectf(t, !math.is_nan(v) && !math.is_inf(v), "not finite at a2 = 0 (my %v): %v", uy0, z)
		near := ssim_partials(a1, 1e-12, b1, b2, ux, uy0)
		testing.expectf(t, abs(near.dm - z.dm) <= 1e-6 * max(abs(z.dm), 1) && abs(near.dxy - z.dxy) <= 1e-6 * abs(z.dxy), "jumps at a2 = 0: %v against %v", z, near)
	}
	for a2 in ([]f64{-3e-4, 2e-5, 0.01, 0.5}) {
		n, o := ssim_partials(a1, a2, b1, b2, ux, uy), old(a1, a2, b1, b2, ux, uy)
		for k in 0 ..< 4 {
			a, b := (transmute([4]f64)n)[k], (transmute([4]f64)o)[k]
			testing.expectf(t, abs(a - b) <= 1e-12 * max(abs(b), 1e-9), "a2 %v: term %d %v against the old %v", a2, k, a, b)
		}
	}
}

// The same picture taken darker scores as if it were not; another picture
// does not gain by it.
@(test)
a_darker_photo_scores_the_same :: proc(t: ^testing.T) {
	img, same, other: [64][3]f64
	for i in 0 ..< 64 {
		v := f64(i) / 63
		img[i] = {v, 0.5 * v, 1 - v}
		same[i] = img[i] * 0.7 + 0.05
		other[i] = {f64(i % 2), f64(i % 2), f64(i % 2)}
	}
	testing.expect(t, psnr_fitted(img[:], same[:]) > 60)
	testing.expect(t, psnr_fitted(img[:], other[:]) < 7)
	flat: [64][3]f64
	testing.expect(t, psnr_fitted(flat[:], flat[:]) > 100) // no 0/0
}
