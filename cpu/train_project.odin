package cpu

// Training's projection and its gradients, on the CPU: next step 2, stage 2.
//
// The forward is project_splat's maths (sandtable's vertex shader) in f64 on
// training's parameters, ending in the Blend_Splat that cpu/blend.odin draws:
//   q̂ = q / |q|, R = quat_mat(q̂), S = diag(exp(log_scale))
//   M = R S, Σ = M Mᵀ, Σv = W Σ Wᵀ (W the view's upper 3 x 3)
//   t = V (pos, 1), clip = P t, centre = ((x/w + 1) / 2 · width, (1 - y/w) / 2 · height)
//   J = [[fx/tz, 0, -fx u/tz], [0, fy/tz, -fy v/tz]], u = tx/tz and v = ty/tz
//       held within 15% past the image's edges (0076, Brush's Jacobian clamp,
//       jacobian_clamp), or [[fx, 0, 0], [0, fy, 0]] orthographic
//   cov = J Σv Jᵀ + 0.3 px², conic = cov⁻¹ (det clamped at 1e-6)
//   radius = Brush's footprint (0071, footprint_brush): the half size of the
//            box where alpha = opacity exp(power) stays at or above 1/255,
//            sqrt(2 ln(255 opacity) max(cov_xx, cov_yy)), with the opacity
//            the blend draws with (after the floor); no cap; 0 where it
//            reaches 1/255 nowhere (it then draws nothing). Was 3 sqrt(the
//            largest eigenvalue), clamped to 0.5..1024: an opaque splat's
//            tail past 3σ (alpha up to 1.1%) was cut, a huge splat cut short
//   opacity = sigmoid(opacity_logit), colour as it is
// with the same culls (behind, near/far, off screen with the margin). The cut
// is not applied: training does not cut.
//
// Parameters are in the viewer's frame (RUB), quaternion x, y, z, w as
// Packed_Splat holds it but unnormalised: the forward normalises, and the
// gradient goes through the normalisation. Colour is the blend's colour
// directly for now; view-dependent colour (SH) comes later and will add a
// gradient to the position.
//
// No gradient flows through the hard decisions: the culls, the radius (the
// blend's quad, a hard edge) and the det clamp. The opacity uses the exact
// sigmoid (pack_splat saturates it at ±12 for packing only).
//
// project_train_backward recomputes the forward's intermediates instead of
// keeping them, as the GPU kernel will.
//
// 0067, Brush's Mip-Splatting 3D filter: a floor f > 0 (cpu/brush.odin's
// brush_floors, a constant to training) widens every axis to sqrt(s² + f²)
// and scales the opacity by Π s / sqrt(s² + f²), clamped to [1e-6, 1 - 1e-6]
// (Brush's apply_scale_floor). The gradient goes through both: d log s' /
// d log s = s² / s'², and the opacity adds o (1 - s² / s'²) per axis; a
// clamped opacity passes none. f = 0: no floor, as before.

import "core:math"
import "core:math/linalg"

Train_Splat :: struct {
	pos:           [3]f64, // metres, RUB
	log_scale:     [3]f64, // ln of metres along the splat's axes
	rot:           [4]f64, // x, y, z, w; any length but zero
	opacity_logit: f64,
	colour:        [3]f64,
}

// dL/d of each Train_Splat field, in the same order.
Train_Grad :: Train_Splat
TRAIN_PARAMS :: 14
#assert(size_of(Train_Splat) == TRAIN_PARAMS * size_of(f64))

@(private = "file")
M3 :: matrix[3, 3]f64

@(private = "file")
M4 :: matrix[4, 4]f64

// Everything the backward needs from the forward.
@(private = "file")
Train_Proj :: struct {
	q:            [4]f64, // normalised
	q_len:        f64,
	R, M, Sv, W:  M3,
	s:            [3]f64,
	P, V:         M4,
	t, clip:      [4]f64,
	J:            matrix[2, 3]f64,
	fx, fy:       f64,
	c00, c01, c11: f64,
	det:          f64,
	det_clamped:  bool,
	// 0067: the floor (all 1 and open without one)
	coef:         f64,    // Π s / s'
	ratio_sq:     [3]f64, // (s / s')²
	opac_open:    bool,   // the floored opacity not clamped
	// 0076: Brush's Jacobian clamp: u = tx/tz and v = ty/tz as J takes them,
	// and whether each was clamped (then no gradient flows through it)
	u, v:         f64,
	u_clamped:    bool,
	v_clamped:    bool,
}

// 0076: Brush's Jacobian clamp (brush-render camera.rs,
// calculate_jacobian_clamp_limits; 3DGS's computeCov2D clamps the same at
// 1.3 tan(fov / 2)). The covariance's Jacobian is taken at a centre held
// within 15% of the image past each edge, so a splat near or past the edge of
// the frame does not get a footprint (and gradients) that blow up with the
// perspective. In osplat's frame (RUB, tz < 0) with u = tx/tz, v = ty/tz the
// centre lands at x = cx - fx u, y = cy + fy v, and cx, cy come out of the
// projection's third column (colmap_proj). Returns u and v as clamped.
JACOBIAN_CLAMP_MARGIN :: 0.15

jacobian_clamp :: proc(t: [4]f64, P: matrix[4, 4]f64, screen: [2]f64, fx, fy: f64) -> (u, v: f64, u_clamped, v_clamped: bool) {
	W, H := screen.x, screen.y
	cx := (1 - P[0, 2]) * W * 0.5
	cy := (P[1, 2] + 1) * H * 0.5
	m := JACOBIAN_CLAMP_MARGIN
	u_lo, u_hi := (cx - (1 + m) * W) / fx, (cx + m * W) / fx
	v_lo, v_hi := (-m * H - cy) / fy, ((1 + m) * H - cy) / fy
	u, v = t.x / t.z, t.y / t.z
	u_clamped = u < u_lo || u > u_hi
	v_clamped = v < v_lo || v > v_hi
	u = clamp(u, u_lo, u_hi)
	v = clamp(v, v_lo, v_hi)
	return
}

BRUSH_FLOOR_OPACITY_EPS :: 1e-6 // Brush's FLOOR_OPACITY_EPS

@(private = "file")
to_m4 :: proc(m: Mat4) -> (r: M4) {
	for i in 0 ..< 4 do for j in 0 ..< 4 do r[i, j] = f64(m[i, j])
	return
}

@(private = "file")
quat_mat_64 :: proc(q: [4]f64) -> M3 {
	x, y, z, w := q[0], q[1], q[2], q[3]
	return M3{
		1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
		2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
		2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
	}
}

train_sigmoid :: proc(x: f64) -> f64 {
	return 1 / (1 + math.exp(-x))
}

// The training parameters of a packed splat. Opacity 0 and 255 have no
// finite logit: they are taken half a step inside, 0.5/255 and 254.5/255.
train_splat_from_packed :: proc(p: Packed_Splat) -> Train_Splat {
	c := unpack_color(p)
	a := clamp(f64(c[3]), 0.5 / 255, 254.5 / 255)
	return {
		pos           = {f64(p.pos.x), f64(p.pos.y), f64(p.pos.z)},
		log_scale     = {math.ln(f64(p.scale[0])), math.ln(f64(p.scale[1])), math.ln(f64(p.scale[2]))},
		rot           = {f64(p.rot[0]), f64(p.rot[1]), f64(p.rot[2]), f64(p.rot[3])},
		opacity_logit = math.ln(a / (1 - a)),
		colour        = {f64(c[0]), f64(c[1]), f64(c[2])},
	}
}

@(private = "file")
project_train_full :: proc(s: Train_Splat, cam: Project_Camera, floor: f64 = 0) -> (b: Blend_Splat, cull: Cull, k: Train_Proj) {
	k.V = to_m4(cam.view)
	k.P = to_m4(cam.proj)
	k.t = k.V * [4]f64{s.pos.x, s.pos.y, s.pos.z, 1}
	k.clip = k.P * k.t
	if k.t.z >= -1e-4 || k.clip.w <= 0 do return b, .Behind, k
	depth := k.clip.z / k.clip.w
	if depth < 0 || depth > 1 do return b, .Near_Far, k

	k.q_len = math.sqrt(s.rot[0] * s.rot[0] + s.rot[1] * s.rot[1] + s.rot[2] * s.rot[2] + s.rot[3] * s.rot[3])
	k.q = s.rot / k.q_len
	k.R = quat_mat_64(k.q)
	for j in 0 ..< 3 do k.s[j] = math.exp(s.log_scale[j])
	opacity := train_sigmoid(s.opacity_logit)
	k.coef, k.ratio_sq, k.opac_open = 1, {1, 1, 1}, true
	if floor > 0 {
		for j in 0 ..< 3 {
			sf := math.sqrt(k.s[j] * k.s[j] + floor * floor)
			r := k.s[j] / sf
			k.s[j] = sf
			k.coef *= r
			k.ratio_sq[j] = r * r
		}
		o := opacity * k.coef
		k.opac_open = o > BRUSH_FLOOR_OPACITY_EPS && o < 1 - BRUSH_FLOOR_OPACITY_EPS
		opacity = clamp(o, BRUSH_FLOOR_OPACITY_EPS, 1 - BRUSH_FLOOR_OPACITY_EPS)
	}
	for i in 0 ..< 3 do for j in 0 ..< 3 do k.M[i, j] = k.R[i, j] * k.s[j]
	sigma := k.M * linalg.transpose(k.M)
	for i in 0 ..< 3 do for j in 0 ..< 3 do k.W[i, j] = k.V[i, j]
	k.Sv = k.W * sigma * linalg.transpose(k.W)

	screen := [2]f64{f64(cam.screen.x), f64(cam.screen.y)}
	k.fx = k.P[0, 0] * screen.x * 0.5
	k.fy = k.P[1, 1] * screen.y * 0.5
	if cam.ortho {
		k.J = {k.fx, 0, 0, 0, k.fy, 0}
	} else {
		tz := k.t.z
		// 0076: J at the clamped centre; unclamped, -fx u / tz = -fx tx / tz²
		k.u, k.v, k.u_clamped, k.v_clamped = jacobian_clamp(k.t, k.P, screen, k.fx, k.fy)
		k.J = {k.fx / tz, 0, -k.fx * k.u / tz, 0, k.fy / tz, -k.fy * k.v / tz}
	}
	cov := k.J * k.Sv * linalg.transpose(k.J)
	k.c00, k.c01, k.c11 = cov[0, 0] + 0.3, cov[0, 1], cov[1, 1] + 0.3
	k.det = k.c00 * k.c11 - k.c01 * k.c01
	if k.det < 1e-6 {
		k.det = 1e-6
		k.det_clamped = true
	}
	b.conic = {k.c11 / k.det, -k.c01 / k.det, k.c00 / k.det}

	b.radius = footprint_brush(k.c00, k.c11, opacity)

	ndc := [2]f64{k.clip.x / k.clip.w, k.clip.y / k.clip.w}
	half := screen * 0.5
	px := ndc * half
	reach := half * (1 + f64(cam.margin))
	if abs(px.x) - b.radius > reach.x || abs(px.y) - b.radius > reach.y do return b, .Off_Screen, k

	b.centre = {(ndc.x + 1) * half.x, (1 - ndc.y) * half.y}
	b.opacity = opacity
	b.depth = abs(k.t.z)
	// 0072: the colour drawn is clamped at 0, as Brush's rasteriser does
	// (max(colour, 0)); the parameter itself may leave [0, 1]
	for c in 0 ..< 3 do b.colour[c] = max(s.colour[c], 0)
	return b, .Visible, k
}

project_train :: proc(s: Train_Splat, cam: Project_Camera, floor: f64 = 0) -> (b: Blend_Splat, cull: Cull) {
	b, cull, _ = project_train_full(s, cam, floor)
	return
}

// dL/d(parameters) of one splat from its blend gradients (blend_backward's
// Blend_Grad for it). Zero for a culled splat. floor: project_train's.
project_train_backward :: proc(s: Train_Splat, cam: Project_Camera, g: Blend_Grad, floor: f64 = 0) -> (out: Train_Grad) {
	b, cull, k := project_train_full(s, cam, floor)
	if cull != .Visible do return

	// 0072: through the draw's clamp at 0 (a colour at 0 still passes, so
	// one held there by a clamp of the parameter can come back)
	for c in 0 ..< 3 do out.colour[c] = g.colour[c] if s.colour[c] >= 0 else 0
	// 0067: through the floor's factor; nothing through its clamp
	g_opacity := g.opacity if k.opac_open else 0
	o_raw := train_sigmoid(s.opacity_logit)
	out.opacity_logit = g_opacity * k.coef * o_raw * (1 - o_raw)

	// conic = (c11, -c01, c00) / det, det = c00 c11 - c01²
	D := k.det
	ga, gb, gc := g.conic[0], g.conic[1], g.conic[2]
	gc00 := gc / D
	gc01 := -gb / D
	gc11 := ga / D
	if !k.det_clamped {
		// d(1/det) = -d(det) / det²; the conic's numerators times that
		gdet := -(ga * k.c11 - gb * k.c01 + gc * k.c00) / (D * D)
		gc00 += gdet * k.c11
		gc11 += gdet * k.c00
		gc01 += gdet * -2 * k.c01
	}

	// cov = J Σv Jᵀ: c01 is one number standing for both off-diagonal entries
	G2 := matrix[2, 2]f64{gc00, 0.5 * gc01, 0.5 * gc01, gc11}
	gSv := linalg.transpose(k.J) * G2 * k.J
	gJ := 2 * G2 * k.J * k.Sv

	// centre = ((x/w + 1) w_px/2, (1 - y/w) h_px/2), clip = P t
	hw, hh := 0.5 * f64(cam.screen.x), 0.5 * f64(cam.screen.y)
	cw := k.clip.w
	gclip := [4]f64{g.centre.x * hw / cw, -g.centre.y * hh / cw, 0, -(g.centre.x * hw * k.clip.x - g.centre.y * hh * k.clip.y) / (cw * cw)}
	gt := linalg.transpose(k.P) * gclip
	if !cam.ortho {
		tz := k.t.z
		// J02 = -fx u / tz. Unclamped, u = tx/tz: dJ02/dtx = -fx / tz²,
		// dJ02/dtz = 2 fx u / tz². Clamped, u is a constant: nothing to tx,
		// fx u / tz² to tz. The same for v and J12.
		if !k.u_clamped do gt.x += gJ[0, 2] * -k.fx / (tz * tz)
		if !k.v_clamped do gt.y += gJ[1, 2] * -k.fy / (tz * tz)
		du: f64 = 1 if k.u_clamped else 2
		dv: f64 = 1 if k.v_clamped else 2
		gt.z += gJ[0, 0] * -k.fx / (tz * tz) + gJ[0, 2] * du * k.fx * k.u / (tz * tz)
		gt.z += gJ[1, 1] * -k.fy / (tz * tz) + gJ[1, 2] * dv * k.fy * k.v / (tz * tz)
	}
	// t = V (pos, 1)
	gpos := linalg.transpose(k.V) * gt
	out.pos = gpos.xyz

	// Σv = W Σ Wᵀ, Σ = M Mᵀ, M = R S
	gSigma := linalg.transpose(k.W) * gSv * k.W
	gM := 2 * gSigma * k.M
	gR: M3
	for i in 0 ..< 3 do for j in 0 ..< 3 do gR[i, j] = gM[i, j] * k.s[j]
	for j in 0 ..< 3 {
		// M[i, j] = R[i, j] s_j, and ds/d(log s) = s
		gs := gM[0, j] * k.R[0, j] + gM[1, j] * k.R[1, j] + gM[2, j] * k.R[2, j]
		// 0067: through s' = sqrt(s² + f²) and the opacity's Π s / s'
		out.log_scale[j] = gs * k.s[j]
		if floor > 0 do out.log_scale[j] = out.log_scale[j] * k.ratio_sq[j] + g_opacity * b.opacity * (1 - k.ratio_sq[j])
	}

	// R = quat_mat(q̂)
	x, y, z, w := k.q[0], k.q[1], k.q[2], k.q[3]
	gq: [4]f64
	gq[0] = 2 * (y * gR[0, 1] + z * gR[0, 2] + y * gR[1, 0] - 2 * x * gR[1, 1] - w * gR[1, 2] + z * gR[2, 0] + w * gR[2, 1] - 2 * x * gR[2, 2])
	gq[1] = 2 * (-2 * y * gR[0, 0] + x * gR[0, 1] + w * gR[0, 2] + x * gR[1, 0] + z * gR[1, 2] - w * gR[2, 0] + z * gR[2, 1] - 2 * y * gR[2, 2])
	gq[2] = 2 * (-2 * z * gR[0, 0] - w * gR[0, 1] + x * gR[0, 2] + w * gR[1, 0] - 2 * z * gR[1, 1] + y * gR[1, 2] + x * gR[2, 0] + y * gR[2, 1])
	gq[3] = 2 * (-z * gR[0, 1] + y * gR[0, 2] + z * gR[1, 0] - x * gR[1, 2] - y * gR[2, 0] + x * gR[2, 1])
	// q̂ = q / |q|
	dot := gq[0] * x + gq[1] * y + gq[2] * z + gq[3] * w
	out.rot = (gq - dot * k.q) / k.q_len
	return
}
