package cpu

// SH trained with the splats (patch 0059, --sh-degree N): each splat has, beside
// its base colour, up to 15 coefficients a channel (degrees 1 to 3) that add
// view-dependent colour, as Brush and 3DGS train it; at export they are baked
// into the base colour (sandtable draws base colour only). Without them,
// training paints light that changes with the angle (sky on roofs, glare) with
// semi-transparent splats near single cameras: haze and blotches from any
// other view.
//
// The frame is the viewer's (RUB); d is the unit direction from the camera to
// the splat. The basis is sh_colour's (the same formulas, applied in RUB). A
// splat's colour seen along d is base + sum_k Y_k(d) rest_k, clamped at 0; the
// base colour is the trained colour as before (3DGS's SH_C0 dc + 0.5).
// rest is coefficient by coefficient, a vec3 each: rest[3 k + c].
//
// Not trained: the direction's gradient into the position (gsplat and 3DGS
// pass it on; it is small, and the position has its own gradient).

import "core:math"

SH_TRAIN_COEFFS :: 15
SH_TRAIN_FLOATS :: 3 * SH_TRAIN_COEFFS
SH_TRAIN_UP_EVERY :: 1000 // 3DGS: one degree more every 1,000 steps, up to the asked one
SH_TRAIN_LR_SHARE :: 1.0 / 20 // 3DGS: f_rest's rate is the colour's / 20

sh_train_coeffs :: proc(degree: int) -> int {
	switch degree {
	case 0: return 0
	case 1: return 3
	case 2: return 8
	}
	return 15
}

// The degree that trains at step t (from 1), up to the asked one.
sh_train_degree_at :: proc(asked, t: int) -> int {
	return min(asked, max(t - 1, 0) / SH_TRAIN_UP_EVERY)
}

sh_basis64 :: proc(d: [3]f64, degree: int) -> (b: [15]f64) {
	x, y, z := d.x, d.y, d.z
	if degree < 1 do return
	c1 := f64(SH_C1)
	b[0], b[1], b[2] = -c1 * y, c1 * z, -c1 * x
	if degree < 2 do return
	xx, yy, zz, xy, yz, xz := x * x, y * y, z * z, x * y, y * z, x * z
	b[3] = f64(SH_C2[0]) * xy
	b[4] = f64(SH_C2[1]) * yz
	b[5] = f64(SH_C2[2]) * (2 * zz - xx - yy)
	b[6] = f64(SH_C2[3]) * xz
	b[7] = f64(SH_C2[4]) * (xx - yy)
	if degree < 3 do return
	b[8] = f64(SH_C3[0]) * y * (3 * xx - yy)
	b[9] = f64(SH_C3[1]) * xy * z
	b[10] = f64(SH_C3[2]) * y * (4 * zz - xx - yy)
	b[11] = f64(SH_C3[3]) * z * (2 * zz - 3 * xx - 3 * yy)
	b[12] = f64(SH_C3[4]) * x * (4 * zz - xx - yy)
	b[13] = f64(SH_C3[5]) * z * (xx - yy)
	b[14] = f64(SH_C3[6]) * x * (xx - 3 * yy)
	return
}

// The camera's centre in RUB from its view matrix: -Rᵀ t.
camera_eye :: proc(view: Mat4) -> (e: [3]f64) {
	for j in 0 ..< 3 do for i in 0 ..< 3 do e[j] -= f64(view[i, j]) * f64(view[i, 3])
	return
}

sh_dir :: proc(pos, eye: [3]f64) -> [3]f64 {
	d := pos - eye
	l := math.sqrt(d.x * d.x + d.y * d.y + d.z * d.z)
	return d / l if l > 0 else d
}

// The colour along d and the clamp's mask (1: above 0, the gradient passes).
sh_train_colour :: proc(base: [3]f64, rest: []f64, d: [3]f64, degree: int) -> (rgb, mask: [3]f64) {
	b := sh_basis64(d, degree)
	k := sh_train_coeffs(degree)
	for c in 0 ..< 3 {
		v := base[c]
		for j in 0 ..< k do v += b[j] * rest[3 * j + c]
		mask[c] = 1 if v > 0 else 0
		rgb[c] = max(v, 0)
	}
	return
}

// dL/dbase and dL/drest from dL/dcolour; rest's coefficients above the degree get 0.
sh_train_backward :: proc(gcol, mask, d: [3]f64, degree: int) -> (gbase: [3]f64, grest: [SH_TRAIN_FLOATS]f64) {
	b := sh_basis64(d, degree)
	g := gcol * mask
	gbase = g
	for j in 0 ..< sh_train_coeffs(degree) do for c in 0 ..< 3 do grest[3 * j + c] = b[j] * g[c]
	return
}

// The bake: each splat's colour averaged over the cameras that have it in
// view (frustum, near to far, no occlusion), as sh_bake_range does for a
// file's SH, here in RUB on the trained coefficients. A splat no camera sees
// gets its colour from the cameras' mean position. For lo ..< hi; returns how
// many no camera saw.
sh_train_bake_range :: proc(pos: [][3]f32, base: [][3]f32, rest: []f32, degree: int, cams: []Project_Camera, lo, hi: int, out: [][3]f32) -> (unseen: int) {
	eyes := make([][3]f64, len(cams), context.temp_allocator)
	mean: [3]f64
	for c, k in cams {
		eyes[k] = camera_eye(c.view)
		mean += eyes[k]
	}
	if len(cams) > 0 do mean /= f64(len(cams))
	r: [SH_TRAIN_FLOATS]f64
	for i in lo ..< hi {
		p := [3]f64{f64(pos[i].x), f64(pos[i].y), f64(pos[i].z)}
		bs := [3]f64{f64(base[i].x), f64(base[i].y), f64(base[i].z)}
		for j in 0 ..< SH_TRAIN_FLOATS do r[j] = f64(rest[i * SH_TRAIN_FLOATS + j])
		sum: [3]f64
		seen := 0
		for c, k in cams {
			v := c.view * [4]f32{pos[i].x, pos[i].y, pos[i].z, 1}
			depth := -v.z
			if depth < c.near || depth > c.far do continue
			q := c.proj * v
			if q.w <= 0 || abs(q.x) > q.w || abs(q.y) > q.w do continue
			rgb, _ := sh_train_colour(bs, r[:], sh_dir(p, eyes[k]), degree)
			sum += rgb
			seen += 1
		}
		if seen == 0 {
			unseen += 1
			rgb, _ := sh_train_colour(bs, r[:], sh_dir(p, mean), degree)
			sum, seen = rgb, 1
		}
		m := sum / f64(seen)
		out[i] = {f32(m.x), f32(m.y), f32(m.z)}
	}
	return
}

// The copies one refine made, in its two phases (the dead refilled, then the
// added): src's SH goes to dst, and Adam's SH moments are cleared at both
// (mcmc_refine clears the source's and the copy's m and v). The phases run in
// order: a copy of phase 2 may come from a slot phase 1 refilled.
Refine_Moves :: struct {
	phase: [2][dynamic][2]i32,
}

refine_moves_clear :: proc(rm: ^Refine_Moves) {
	for &p in rm.phase do clear(&p)
}

refine_moves_destroy :: proc(rm: ^Refine_Moves) {
	for &p in rm.phase do delete(p)
}
