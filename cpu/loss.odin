package cpu

// Training's loss, as 3DGS: L = (1 - λ) · L1 + λ · (1 - SSIM), λ = 0.2, both
// means over every pixel and channel. SSIM per channel with an 11-tap
// Gaussian window (σ 1.5), zero padding at the borders (the window's sums
// see zeros outside the image, as 3DGS's conv2d does), C1 = 0.01²,
// C2 = 0.03² for values in 0..1.
//
// The gradient: with μx = G*x, exx = G*x², exy = G*(x·y) (and the same for
// y) per pixel p, S_p = A1·A2 / (B1·B2) where A1 = 2μxμy + C1,
// A2 = 2(exy − μxμy) + C2, B1 = μx² + μy² + C1, B2 = exx − μx² + eyy − μy² + C2.
// d ln S / dμx = 2μy/A1 − 2μy/A2 − 2μx/B1 + 2μx/B2, dS/dexx = −S/B2,
// dS/dexy = 2S/A2. A pixel q of x takes these back through the window:
// dL/dx_q = (G*Dμ)_q + 2·x_q·(G*Dxx)_q + y_q·(G*Dxy)_q, D the dL/dS_p times
// each partial; G is symmetric, so taking back is the same zero-padded blur.
// L1's part is (1 − λ) · sign(x − y) / N, zero where they are equal.

import "core:math"

LOSS_LAMBDA :: 0.2
SSIM_C1 :: 0.01 * 0.01
SSIM_C2 :: 0.03 * 0.03
SSIM_RADIUS :: 5
SSIM_SIGMA :: 1.5

ssim_window :: proc() -> (g: [2 * SSIM_RADIUS + 1]f64) {
	sum: f64
	for k in -SSIM_RADIUS ..= SSIM_RADIUS {
		g[k + SSIM_RADIUS] = math.exp(-f64(k * k) / (2 * SSIM_SIGMA * SSIM_SIGMA))
		sum += g[k + SSIM_RADIUS]
	}
	for &v in g do v /= sum
	return
}

// zero-padded separable blur of one plane
@(private = "file")
blur :: proc(src, dst, tmp: []f64, w, h: int) {
	g := ssim_window()
	for y in 0 ..< h do for x in 0 ..< w {
		s: f64
		for k in -SSIM_RADIUS ..= SSIM_RADIUS {
			xx := x + k
			if xx >= 0 && xx < w do s += g[k + SSIM_RADIUS] * src[y * w + xx]
		}
		tmp[y * w + x] = s
	}
	for y in 0 ..< h do for x in 0 ..< w {
		s: f64
		for k in -SSIM_RADIUS ..= SSIM_RADIUS {
			yy := y + k
			if yy >= 0 && yy < h do s += g[k + SSIM_RADIUS] * tmp[yy * w + x]
		}
		dst[y * w + x] = s
	}
}

Loss :: struct {
	loss: f64, // (1 − λ) · l1 + λ · (1 − ssim)
	l1:   f64, // mean |x − y|
	ssim: f64, // mean S
}

// image against target, w x h; the gradient into dL_dC when it is not nil
loss_l1_ssim :: proc(image, target: [][3]f64, w, h: int, dL_dC: [][3]f64 = nil) -> (l: Loss) {
	n := w * h
	N := f64(3 * n)
	plane :: proc(n: int) -> []f64 {return make([]f64, n, context.temp_allocator)}
	x, y, tmp := plane(n), plane(n), plane(n)
	xx, yy, xy := plane(n), plane(n), plane(n)
	mx, my, exx, eyy, exy := plane(n), plane(n), plane(n), plane(n), plane(n)
	dm, dxx, dxy := plane(n), plane(n), plane(n)
	bm, bxx, bxy := plane(n), plane(n), plane(n)
	dS := -LOSS_LAMBDA / N
	for c in 0 ..< 3 {
		for i in 0 ..< n {
			x[i], y[i] = image[i][c], target[i][c]
			xx[i], yy[i], xy[i] = x[i] * x[i], y[i] * y[i], x[i] * y[i]
			l.l1 += abs(x[i] - y[i])
		}
		blur(x, mx, tmp, w, h)
		blur(y, my, tmp, w, h)
		blur(xx, exx, tmp, w, h)
		blur(yy, eyy, tmp, w, h)
		blur(xy, exy, tmp, w, h)
		for i in 0 ..< n {
			ux, uy := mx[i], my[i]
			a1 := 2 * ux * uy + SSIM_C1
			a2 := 2 * (exy[i] - ux * uy) + SSIM_C2
			b1 := ux * ux + uy * uy + SSIM_C1
			b2 := exx[i] - ux * ux + eyy[i] - uy * uy + SSIM_C2
			s := a1 * a2 / (b1 * b2)
			l.ssim += s
			dm[i] = dS * s * (2 * uy / a1 - 2 * uy / a2 - 2 * ux / b1 + 2 * ux / b2)
			dxx[i] = dS * -s / b2
			dxy[i] = dS * 2 * s / a2
		}
		if dL_dC == nil do continue
		blur(dm, bm, tmp, w, h)
		blur(dxx, bxx, tmp, w, h)
		blur(dxy, bxy, tmp, w, h)
		for i in 0 ..< n {
			d := x[i] - y[i]
			sgn := f64(0) if d == 0 else (1 if d > 0 else -1)
			dL_dC[i][c] = bm[i] + 2 * x[i] * bxx[i] + y[i] * bxy[i] + (1 - LOSS_LAMBDA) * sgn / N
		}
	}
	l.l1 /= N
	l.ssim /= N
	l.loss = (1 - LOSS_LAMBDA) * l.l1 + LOSS_LAMBDA * (1 - l.ssim)
	return
}
