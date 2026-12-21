package cpu

// Where a gradient stops being finite (patch 0057). Adam on the GPU skips a
// splat whose gradient is not finite (m, v and the parameters unchanged),
// counts those by part, and keeps the first one's parameters, its nine blend
// gradients and its fourteen projected ones (Nonfinite, read from the GPU's
// 512-byte record). trace_back replays the projection's backward for that
// splat term by term, in f32 as the GPU computes it and in f64, and names the
// first term that is not finite:
//   blend gradients already not finite   the blend's backward made it
//   f32 not finite, f64 finite           f32 overflow in the projection's backward
//   both not finite                      the splat itself is degenerate (|q| = 0,
//                                        exp of a huge log scale, ...)
//   neither                              the GPU differs from this replay (fast
//                                        maths, or the camera): see the gradients
// A second record keeps the first splat whose gradient was finite but whose
// parameters were not after Adam's update and the noise.
//
// The terms follow train/project.odin's back line for line (cpu.
// project_train_backward is the same maths in f64; the test holds the two
// together).

import "base:intrinsics"
import "core:fmt"
import "core:math"
import "core:math/linalg"
import "core:slice"
import "core:strings"

NONFINITE_BYTES :: 512
NONFINITE_PARTS :: [5]string{"position", "opacity", "scale", "rotation", "colour"}

// the GPU's record, as u32 (train/fit.odin's Adam writes it)
NF_SKIPS :: 0     // splat-steps whose gradient was not finite
NF_BY_PART :: 1   // 5 counts, by NONFINITE_PARTS
NF_CLAIM_A :: 6
NF_MADE :: 7      // splat-steps with a finite gradient that Adam or the noise made not finite
NF_CLAIM_B :: 8
NF_A :: 16        // index, step, cull, pad, params 16, grads 16, blend 9
NF_B :: 64        // index, step, pad 2, params before 16, gradient with regularisers 16, params after 16
#assert(NF_A + 4 + 16 + 16 + 9 <= NF_B && NF_B + 4 + 48 <= NONFINITE_BYTES / 4)

Nonfinite_Grad :: struct {
	index, step, cull: u32,
	params:            Record,
	grads:             Record,
	blend:             [9]f32, // centre 2, conic 3, colour 3, opacity
}

Nonfinite_Made :: struct {
	index, step:   u32,
	before, after: Record,
	grads:         Record, // with the regularisers' gradients added
}

Nonfinite :: struct {
	skips:   u32,
	by_part: [5]u32,
	made:    u32,
	first:   Maybe(Nonfinite_Grad),
	first_made: Maybe(Nonfinite_Made),
}

nonfinite_parse :: proc(w: []u32) -> (nf: Nonfinite) {
	assert(len(w) >= NONFINITE_BYTES / 4)
	rec :: proc(w: []u32) -> (r: Record) {
		for k in 0 ..< 16 do r[k] = transmute(f32)w[k]
		return
	}
	nf.skips = w[NF_SKIPS]
	for k in 0 ..< 5 do nf.by_part[k] = w[NF_BY_PART + k]
	nf.made = w[NF_MADE]
	if w[NF_CLAIM_A] != 0 {
		a := Nonfinite_Grad{index = w[NF_A], step = w[NF_A + 1], cull = w[NF_A + 2]}
		a.params = rec(w[NF_A + 4:])
		a.grads = rec(w[NF_A + 20:])
		for k in 0 ..< 9 do a.blend[k] = transmute(f32)w[NF_A + 36 + k]
		nf.first = a
	}
	if w[NF_CLAIM_B] != 0 {
		b := Nonfinite_Made{index = w[NF_B], step = w[NF_B + 1]}
		b.before = rec(w[NF_B + 4:])
		b.grads = rec(w[NF_B + 20:])
		b.after = rec(w[NF_B + 36:])
		nf.first_made = b
	}
	return
}

// One replayed term: its name, its largest magnitude, whether all of it is finite.
Trace_Term :: struct {
	name:   string,
	most:   f64,
	finite: bool,
}

Trace :: struct {
	terms:     [dynamic]Trace_Term,
	first_bad: int, // index into terms, -1: all finite
	cull:      Cull,
}

trace_destroy :: proc(tr: ^Trace) {
	delete(tr.terms)
}

@(private = "file")
fin :: proc(x: $T) -> bool where intrinsics.type_is_float(T) {
	return !math.is_nan(x) && !math.is_inf(x)
}

@(private = "file")
note :: proc(tr: ^Trace, name: string, vals: ..$T) where intrinsics.type_is_float(T) {
	t := Trace_Term{name = name, finite = true}
	for v in vals {
		if !fin(v) do t.finite = false
		else do t.most = max(t.most, abs(f64(v)))
	}
	if !t.finite && tr.first_bad < 0 do tr.first_bad = len(tr.terms)
	append(&tr.terms, t)
}

@(private = "file")
flat3_s :: proc(m: matrix[3, 3]$T) -> []T {
	return slice.clone([]T{m[0, 0], m[0, 1], m[0, 2], m[1, 0], m[1, 1], m[1, 2], m[2, 0], m[2, 1], m[2, 2]}, context.temp_allocator)
}

// train/project.odin's project_full and back for one splat (a GPU record) with
// its blend gradients, in T (f32: as the GPU; f64: as the CPU references).
trace_back :: proc(p: Record, blend: [9]f32, cam: Project_Camera, $T: typeid, allocator := context.allocator) -> (tr: Trace) where intrinsics.type_is_float(T) {
	tr.terms = make([dynamic]Trace_Term, allocator)
	tr.first_bad = -1
	M3 :: matrix[3, 3]T
	M4 :: matrix[4, 4]T
	V, P: M4
	for i in 0 ..< 4 do for j in 0 ..< 4 {
		V[i, j] = T(cam.view[i, j])
		P[i, j] = T(cam.proj[i, j])
	}
	pos := [3]T{T(p[R_POS]), T(p[R_POS + 1]), T(p[R_POS + 2])}
	ls := [3]T{T(p[R_LOG_SCALE]), T(p[R_LOG_SCALE + 1]), T(p[R_LOG_SCALE + 2])}
	rot := [4]T{T(p[R_ROT]), T(p[R_ROT + 1]), T(p[R_ROT + 2]), T(p[R_ROT + 3])}
	ol := T(p[R_OPACITY])
	note(&tr, "params: position", ..pos[:])
	note(&tr, "params: log scale", ..ls[:])
	note(&tr, "params: rotation", ..rot[:])
	note(&tr, "params: opacity logit", ..[]T{ol})
	bl: [9]T
	for k in 0 ..< 9 do bl[k] = T(blend[k])
	note(&tr, "blend gradients (centre, conic, colour, opacity)", ..bl[:])

	// ---- forward
	t := V * [4]T{pos.x, pos.y, pos.z, 1}
	clip := P * t
	note(&tr, "t = V pos", ..t[:])
	note(&tr, "clip = P t", ..clip[:])
	if t.z >= -1e-4 || clip.w <= 0 {
		tr.cull = .Behind
		return
	}
	depth := clip.z / clip.w
	if depth < 0 || depth > 1 {
		tr.cull = .Near_Far
		return
	}
	q_len := math.sqrt(rot[0] * rot[0] + rot[1] * rot[1] + rot[2] * rot[2] + rot[3] * rot[3])
	note(&tr, "|q|", ..[]T{q_len})
	q := rot / q_len
	note(&tr, "q / |q|", ..q[:])
	x, y, z, w := q[0], q[1], q[2], q[3]
	R := M3{
		1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
		2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
		2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
	}
	s: [3]T
	for j in 0 ..< 3 do s[j] = math.exp(ls[j])
	note(&tr, "s = exp(log scale)", ..s[:])
	M: M3
	for i in 0 ..< 3 do for j in 0 ..< 3 do M[i, j] = R[i, j] * s[j]
	sigma := M * linalg.transpose(M)
	note(&tr, "Σ = M Mᵀ", ..flat3_s(sigma))
	W: M3
	for i in 0 ..< 3 do for j in 0 ..< 3 do W[i, j] = V[i, j]
	Sv := W * sigma * linalg.transpose(W)
	note(&tr, "Σv = W Σ Wᵀ", ..flat3_s(Sv))
	fx := P[0, 0] * T(cam.screen.x) * 0.5
	fy := P[1, 1] * T(cam.screen.y) * 0.5
	J: matrix[2, 3]T
	if cam.ortho {
		J = {fx, 0, 0, 0, fy, 0}
	} else {
		tz := t.z
		J = {fx / tz, 0, -fx * t.x / (tz * tz), 0, fy / tz, -fy * t.y / (tz * tz)}
	}
	note(&tr, "J", ..[]T{J[0, 0], J[0, 2], J[1, 1], J[1, 2]})
	cov := J * Sv * linalg.transpose(J)
	c00, c01, c11 := cov[0, 0] + 0.3, cov[0, 1], cov[1, 1] + 0.3
	note(&tr, "cov = J Σv Jᵀ + 0.3", ..[]T{c00, c01, c11})
	det := c00 * c11 - c01 * c01
	note(&tr, "det", ..[]T{det})
	det_clamped := false
	if det < 1e-6 {
		det = 1e-6
		det_clamped = true
	}
	note(&tr, "conic", ..[]T{c11 / det, -c01 / det, c00 / det})
	ndc := [2]T{clip.x / clip.w, clip.y / clip.w}
	mid := T(0.5) * (c00 + c11)
	radius := clamp(3 * math.sqrt(mid + math.sqrt(max(0, mid * mid - det))), 0.5, 1024)
	half := [2]T{T(cam.screen.x) * 0.5, T(cam.screen.y) * 0.5}
	reach := half * (1 + T(cam.margin))
	if abs(ndc.x * half.x) - radius > reach.x || abs(ndc.y * half.y) - radius > reach.y {
		tr.cull = .Off_Screen
		return
	}
	tr.cull = .Visible
	o := 1 / (1 + math.exp(-ol))

	// ---- backward
	note(&tr, "d opacity logit", ..[]T{bl[8] * o * (1 - o)})
	ga, gb, gc := bl[2], bl[3], bl[4]
	gc00 := gc / det
	gc01 := -gb / det
	gc11 := ga / det
	if !det_clamped {
		gdet := -(ga * c11 - gb * c01 + gc * c00) / (det * det)
		note(&tr, "d det", ..[]T{gdet})
		gc00 += gdet * c11
		gc11 += gdet * c00
		gc01 += gdet * -2 * c01
	}
	note(&tr, "d cov", ..[]T{gc00, gc01, gc11})
	G2 := matrix[2, 2]T{gc00, 0.5 * gc01, 0.5 * gc01, gc11}
	gSv := linalg.transpose(J) * G2 * J
	gJ := 2 * G2 * J * Sv
	note(&tr, "d Σv = Jᵀ G J", ..flat3_s(gSv))
	note(&tr, "d J = 2 G J Σv", ..[]T{gJ[0, 0], gJ[0, 2], gJ[1, 1], gJ[1, 2]})
	hw, hh := half.x, half.y
	cw := clip.w
	gclip := [4]T{bl[0] * hw / cw, -bl[1] * hh / cw, 0, -(bl[0] * hw * clip.x - bl[1] * hh * clip.y) / (cw * cw)}
	note(&tr, "d clip", ..gclip[:])
	gt := linalg.transpose(P) * gclip
	if !cam.ortho {
		tx, ty, tz := t.x, t.y, t.z
		gt.x += gJ[0, 2] * -fx / (tz * tz)
		gt.y += gJ[1, 2] * -fy / (tz * tz)
		gt.z += gJ[0, 0] * -fx / (tz * tz) + gJ[0, 2] * 2 * fx * tx / (tz * tz * tz)
		gt.z += gJ[1, 1] * -fy / (tz * tz) + gJ[1, 2] * 2 * fy * ty / (tz * tz * tz)
	}
	note(&tr, "d t", ..gt[:])
	gpos := linalg.transpose(V) * gt
	note(&tr, "d position", ..[]T{gpos.x, gpos.y, gpos.z})
	gSigma := linalg.transpose(W) * gSv * W
	note(&tr, "d Σ = Wᵀ dΣv W", ..flat3_s(gSigma))
	gM := 2 * gSigma * M
	note(&tr, "d M = 2 dΣ M", ..flat3_s(gM))
	gR: M3
	for i in 0 ..< 3 do for j in 0 ..< 3 do gR[i, j] = gM[i, j] * s[j]
	note(&tr, "d R", ..flat3_s(gR))
	gls: [3]T
	for j in 0 ..< 3 do gls[j] = (gM[0, j] * R[0, j] + gM[1, j] * R[1, j] + gM[2, j] * R[2, j]) * s[j]
	note(&tr, "d log scale", ..gls[:])
	gq: [4]T
	gq[0] = 2 * (y * gR[0, 1] + z * gR[0, 2] + y * gR[1, 0] - 2 * x * gR[1, 1] - w * gR[1, 2] + z * gR[2, 0] + w * gR[2, 1] - 2 * x * gR[2, 2])
	gq[1] = 2 * (-2 * y * gR[0, 0] + x * gR[0, 1] + w * gR[0, 2] + x * gR[1, 0] + z * gR[1, 2] - w * gR[2, 0] + z * gR[2, 1] - 2 * y * gR[2, 2])
	gq[2] = 2 * (-2 * z * gR[0, 0] - w * gR[0, 1] + x * gR[0, 2] + w * gR[1, 0] - 2 * z * gR[1, 1] + y * gR[1, 2] + x * gR[2, 0] + y * gR[2, 1])
	gq[3] = 2 * (-z * gR[0, 1] + y * gR[0, 2] + z * gR[1, 0] - x * gR[1, 2] - y * gR[2, 0] + x * gR[2, 1])
	note(&tr, "d q̂", ..gq[:])
	dq := gq[0] * x + gq[1] * y + gq[2] * z + gq[3] * w
	grot := (gq - dq * q) / q_len
	note(&tr, "d rotation", ..grot[:])
	return
}

@(private = "file")
record_finite :: proc(r: Record) -> bool {
	for k in 0 ..< 16 do if !fin(r[k]) do return false
	return true
}

// The lines that say where the first non-finite gradient came from; cam is
// the camera of the step it happened at (nil: unknown, no replay).
nonfinite_report :: proc(nf: Nonfinite, cam: Maybe(Project_Camera), allocator := context.temp_allocator) -> string {
	b := strings.builder_make(allocator)
	parts := NONFINITE_PARTS
	fmt.sbprintf(&b, "nonfinite: %d splat-steps skipped by Adam (gradient not finite); by part:", nf.skips)
	for k in 0 ..< 5 do fmt.sbprintf(&b, " %s %d", parts[k], nf.by_part[k])
	fmt.sbprintf(&b, "  |  %d made not finite by the update or the noise", nf.made)
	if a, ok := nf.first.?; ok {
		fmt.sbprintf(&b, "\nnonfinite: first at step %d, splat %d (cull %d):", a.step, a.index, a.cull)
		fmt.sbprintf(&b, "\nnonfinite:   params   pos %v opacity logit %v log scale %v rotation %v colour %v", a.params[0:3], a.params[3], a.params[4:7], a.params[8:12], a.params[12:15])
		fmt.sbprintf(&b, "\nnonfinite:   grads    pos %v opacity logit %v log scale %v rotation %v colour %v", a.grads[0:3], a.grads[3], a.grads[4:7], a.grads[8:12], a.grads[12:15])
		fmt.sbprintf(&b, "\nnonfinite:   blend    centre %v conic %v colour %v opacity %v", a.blend[0:2], a.blend[2:5], a.blend[5:8], a.blend[8])
		if c, has := cam.?; has {
			t32 := trace_back(a.params, a.blend, c, f32, context.temp_allocator)
			t64 := trace_back(a.params, a.blend, c, f64, context.temp_allocator)
			line :: proc(b: ^strings.Builder, label: string, tr: Trace) {
				if tr.cull != .Visible {
					fmt.sbprintf(b, "\nnonfinite:   %s replay: culled (%v) with this camera", label, tr.cull)
					return
				}
				if tr.first_bad < 0 {
					fmt.sbprintf(b, "\nnonfinite:   %s replay: all finite", label)
					return
				}
				bad := tr.terms[tr.first_bad]
				fmt.sbprintf(b, "\nnonfinite:   %s replay: first not finite: %s", label, bad.name)
				// the terms just before it, with their size
				for k in max(0, tr.first_bad - 4) ..< tr.first_bad do fmt.sbprintf(b, "  |  %s %.3g", tr.terms[k].name, tr.terms[k].most)
			}
			line(&b, "f32", t32)
			line(&b, "f64", t64)
			verdict: string
			bad_blend := false
			for v in a.blend do if !fin(v) do bad_blend = true
			switch {
			case bad_blend:
				verdict = "the blend's backward (its gradients arrive not finite)"
			case !record_finite(a.params):
				verdict = "the parameters were already not finite (the refine or the noise)"
			case t32.cull != .Visible:
				verdict = "no replay: the camera culls it (wrong camera?)"
			case t32.first_bad >= 0 && t64.first_bad < 0:
				verdict = fmt.tprintf("f32 overflow in the projection's backward at %s", t32.terms[t32.first_bad].name)
			case t32.first_bad >= 0:
				verdict = fmt.tprintf("a degenerate splat: not finite even in f64, at %s", t64.terms[t64.first_bad].name)
			case:
				verdict = "the replay is finite: the GPU differs (fast maths?)"
			}
			fmt.sbprintf(&b, "\nnonfinite:   cause: %s", verdict)
		}
	}
	if m, ok := nf.first_made.?; ok {
		fmt.sbprintf(&b, "\nnonfinite: first made not finite at step %d, splat %d:", m.step, m.index)
		fmt.sbprintf(&b, "\nnonfinite:   before %v", m.before)
		fmt.sbprintf(&b, "\nnonfinite:   grads  %v", m.grads)
		fmt.sbprintf(&b, "\nnonfinite:   after  %v", m.after)
	}
	return strings.to_string(b)
}
