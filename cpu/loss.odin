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

import "base:runtime"
import "core:math"

LOSS_LAMBDA :: 0.2
SSIM_C1 :: 0.01 * 0.01
SSIM_C2 :: 0.03 * 0.03

// Per-photo exposure (training on photos): the pull of gain toward 1 and
// offset toward 0, in the units of a mean squared colour. 0.01 against a
// photo whose colours vary by 0.2 (variance 0.04) keeps about 80% of a
// gain's departure from 1.
EXPOSURE_RIDGE :: 0.01

// A photo's exposure (gain, offset) relative to the photos' mean (mg, mo):
// the photo's composed with the mean's inverse, so that the average photo
// is identity and the splats carry what all the photos share.
exposure_relative :: proc(gain, offset, mg, mo: [3]f64) -> (g, o: [3]f64) {
	g = gain / mg
	o = offset - gain * mo / mg
	return
}

// The gain and offset per channel that bring image nearest target:
// least squares, Σ (g x + o − y)² / N + μ ((g − 1)² + o²), solved in f64.
exposure_fit :: proc(image, target: [][3]f64, mu: f64 = EXPOSURE_RIDGE) -> (gain, offset: [3]f64) {
	n := f64(len(image))
	ex, ey, exx, exy: [3]f64
	for i in 0 ..< len(image) {
		x, y := image[i], target[i]
		ex += x
		ey += y
		exx += x * x
		exy += x * y
	}
	ex /= n
	ey /= n
	exx /= n
	exy /= n
	for c in 0 ..< 3 {
		det := (exx[c] + mu) * (1 + mu) - ex[c] * ex[c]
		gain[c] = ((exy[c] + mu) * (1 + mu) - ex[c] * ey[c]) / det
		offset[c] = ((exx[c] + mu) * ey[c] - ex[c] * (exy[c] + mu)) / det
	}
	return
}

// PSNR once the photo's own brightness is taken out: the image through the
// gain and offset per channel that bring it nearest the target. A photo the
// camera took darker is not held against the splats, so models trained with
// and without per-photo exposure can be told apart. The pull is only what
// keeps an image of one colour solvable.
EXPOSURE_SCORE_RIDGE :: 1e-5

psnr_fitted :: proc(image, target: [][3]f64) -> f64 {
	gain, offset := exposure_fit(image, target, EXPOSURE_SCORE_RIDGE)
	se: f64
	for x, i in image {
		for c in 0 ..< 3 {
			d := clamp(gain[c] * x[c] + offset[c], 0, 1) - target[i][c]
			se += d * d
		}
	}
	return 10 * math.log10(1 / max(se / f64(3 * len(image)), 1e-12))
}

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

// image against target, w x h; the gradient into dL_dC when it is not nil.
// Its 17 planes are on the temp allocator and freed on return: a caller that
// scores photo after photo would otherwise keep them all (at 1920 x 1080,
// 280 MB a photo; 0045's run on home's 85 held-out photos was killed on its
// sixth scoring).
loss_l1_ssim :: proc(image, target: [][3]f64, w, h: int, dL_dC: [][3]f64 = nil) -> (l: Loss) {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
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
			sp := ssim_partials(a1, a2, b1, b2, ux, uy)
			l.ssim += sp.s
			dm[i] = dS * sp.dm
			dxx[i] = dS * sp.dxx
			dxy[i] = dS * sp.dxy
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

// SSIM at a pixel, S = a1 a2 / (b1 b2), and its derivatives by the blurred
// means (dm: by the render's mean), E[x²] (dxx) and E[xy] (dxy), before the
// factor -λ / (3 w h). a1, b1 and b2 are at least C1 or C2 above zero, but a2
// = 2 cov + C2 crosses zero where render and photo are anticorrelated (cov =
// -C2/2), and at exactly 0 the form S (2 my / a2) is 0 times inf: NaN in dL/dC
// for that channel (0058; the NaN behind 0052 to 0057). S / a2 and S / a1 are
// written as a1 / (b1 b2) and a2 / (b1 b2): nothing divides by a2.
// train/fit.odin's ssim kernel has the same lines.
Ssim_Partials :: struct {
	s, dm, dxx, dxy: f64,
}

ssim_partials :: proc(a1, a2, b1, b2, ux, uy: f64) -> (p: Ssim_Partials) {
	q := 1 / (b1 * b2)
	p.s = a1 * a2 * q
	p.dm = 2 * uy * (a2 - a1) * q - 2 * ux * p.s / b1 + 2 * ux * p.s / b2
	p.dxx = -p.s / b2
	p.dxy = 2 * a1 * q
	return
}
