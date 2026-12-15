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
