package cpu

import "core:math"
import "core:math/rand"
import "core:strings"
import "core:testing"

@(private = "file")
nf_record :: proc(pos: [3]f32, log_scale: [3]f32, rot: [4]f32, logit: f32) -> (r: Record) {
	r[R_POS], r[R_POS + 1], r[R_POS + 2] = pos.x, pos.y, pos.z
	r[R_OPACITY] = logit
	for k in 0 ..< 3 do r[R_LOG_SCALE + k] = log_scale[k]
	for k in 0 ..< 4 do r[R_ROT + k] = rot[k]
	r[R_COLOUR], r[R_COLOUR + 1], r[R_COLOUR + 2] = 0.5, 0.4, 0.3
	return
}

@(private = "file")
nf_blend :: proc() -> [9]f32 {
	return {0.3, -0.2, 0.01, -0.02, 0.015, 0.1, 0.2, 0.3, -0.4}
}

@(private = "file")
last_named :: proc(tr: Trace, name: string) -> (Trace_Term, bool) {
	#reverse for term in tr.terms do if term.name == name do return term, true
	return {}, false
}

// The replay in f64 is project_train_backward: the port follows the GPU's
// kernel, the CPU reference judges it.
@(test)
trace_back_f64_is_project_train_backward :: proc(t: ^testing.T) {
	rand.reset(57)
	cam := look_camera({1, 2, 10}, {0, 0, 0}, {1280, 720})
	checked := 0
	for _ in 0 ..< 200 {
		r := nf_record(
			{rand.float32_range(-3, 3), rand.float32_range(-3, 3), rand.float32_range(-3, 3)},
			{math.ln(rand.float32_range(0.01, 0.5)), math.ln(rand.float32_range(0.01, 0.5)), math.ln(rand.float32_range(0.01, 0.5))},
			{rand.float32_range(-1, 1), rand.float32_range(-1, 1), rand.float32_range(-1, 1), rand.float32_range(0.3, 1)},
			rand.float32_range(-3, 3),
		)
		bl := [9]f32{}
		for &v in bl do v = rand.float32_range(-1, 1)
		tr := trace_back(r, bl, cam, f64)
		defer trace_destroy(&tr)
		s := Train_Splat {
			pos           = {f64(r[0]), f64(r[1]), f64(r[2])},
			opacity_logit = f64(r[3]),
			log_scale     = {f64(r[4]), f64(r[5]), f64(r[6])},
			rot           = {f64(r[8]), f64(r[9]), f64(r[10]), f64(r[11])},
			colour        = {f64(r[12]), f64(r[13]), f64(r[14])},
		}
		g := Blend_Grad{centre = {f64(bl[0]), f64(bl[1])}, conic = {f64(bl[2]), f64(bl[3]), f64(bl[4])}, colour = {f64(bl[5]), f64(bl[6]), f64(bl[7])}, opacity = f64(bl[8])}
		want := project_train_backward(s, cam, g)
		if tr.cull != .Visible {
			testing.expect(t, want == Train_Grad{}, "culled in the replay, not in the reference")
			continue
		}
		checked += 1
		testing.expect(t, tr.first_bad < 0, "a normal splat replays finite")
		most :: proc(v: []f64) -> (m: f64) {
			for x in v do m = max(m, abs(x))
			return
		}
		for name, k in ([]string{"d position", "d log scale", "d rotation", "d opacity logit"}) {
			term, ok := last_named(tr, name)
			testing.expectf(t, ok, "no term %s", name)
			ref: f64
			switch k {
			case 0: ref = most(want.pos[:])
			case 1: ref = most(want.log_scale[:])
			case 2: ref = most(want.rot[:])
			case 3: ref = abs(want.opacity_logit)
			}
			testing.expectf(t, abs(term.most - ref) <= 1e-9 * max(ref, 1), "%s: replay %v, reference %v", name, term.most, ref)
		}
	}
	testing.expectf(t, checked > 50, "only %d visible", checked)
}

// A huge scale overflows f32 in det (c00 c11), not f64: an f32 overflow.
@(test)
trace_back_names_f32_overflow :: proc(t: ^testing.T) {
	cam := look_camera({1, 2, 10}, {0, 0, 0}, {1280, 720})
	r := nf_record({0, 0, 0}, {20, 19, 18}, {0.1, 0.2, 0.3, 0.9}, 0)
	t32 := trace_back(r, nf_blend(), cam, f32)
	defer trace_destroy(&t32)
	t64 := trace_back(r, nf_blend(), cam, f64)
	defer trace_destroy(&t64)
	testing.expect(t, t32.cull == .Visible && t64.cull == .Visible)
	testing.expect(t, t32.first_bad >= 0, "f32 should overflow")
	testing.expect(t, t64.first_bad < 0, "f64 should stay finite")
	if t32.first_bad >= 0 do testing.expectf(t, t32.terms[t32.first_bad].name == "det", "first bad %s", t32.terms[t32.first_bad].name)

	nf := Nonfinite{skips = 1, first = Nonfinite_Grad{index = 7, step = 900, params = r, blend = nf_blend()}}
	rep := nonfinite_report(nf, cam)
	testing.expectf(t, strings.contains(rep, "cause: f32 overflow in the projection's backward at det"), "report:\n%s", rep)
}

// A zero quaternion is not finite in f64 either: a degenerate splat.
@(test)
trace_back_names_degenerate :: proc(t: ^testing.T) {
	cam := look_camera({1, 2, 10}, {0, 0, 0}, {1280, 720})
	r := nf_record({0, 0, 0}, {-3, -3, -3}, {0, 0, 0, 0}, 0)
	t64 := trace_back(r, nf_blend(), cam, f64)
	defer trace_destroy(&t64)
	testing.expect(t, t64.first_bad >= 0)
	if t64.first_bad >= 0 do testing.expectf(t, t64.terms[t64.first_bad].name == "q / |q|", "first bad %s", t64.terms[t64.first_bad].name)
	rep := nonfinite_report({first = Nonfinite_Grad{params = r, blend = nf_blend()}}, cam)
	testing.expectf(t, strings.contains(rep, "cause: a degenerate splat: not finite even in f64, at q / |q|"), "report:\n%s", rep)

	// blend gradients that arrive not finite: the blend's backward
	bl := nf_blend()
	bl[3] = math.nan_f32()
	good := nf_record({0, 0, 0}, {-3, -3, -3}, {0, 0, 0, 1}, 0)
	rep = nonfinite_report({first = Nonfinite_Grad{params = good, blend = bl}}, cam)
	testing.expectf(t, strings.contains(rep, "cause: the blend's backward"), "report:\n%s", rep)
}

// The GPU's 512 bytes parse back to what was written.
@(test)
nonfinite_parse_reads_the_record :: proc(t: ^testing.T) {
	w: [NONFINITE_BYTES / 4]u32
	w[NF_SKIPS] = 12
	for k in 0 ..< 5 do w[NF_BY_PART + k] = u32(k + 1)
	w[NF_MADE] = 3
	w[NF_CLAIM_A] = 12
	w[NF_A], w[NF_A + 1], w[NF_A + 2] = 99, 1234, 0
	for k in 0 ..< 16 do w[NF_A + 4 + k] = transmute(u32)f32(k)
	for k in 0 ..< 16 do w[NF_A + 20 + k] = transmute(u32)f32(-k)
	for k in 0 ..< 9 do w[NF_A + 36 + k] = transmute(u32)f32(0.5 * f32(k))
	nf := nonfinite_parse(w[:])
	testing.expect(t, nf.skips == 12 && nf.made == 3 && nf.by_part == {1, 2, 3, 4, 5})
	a, ok := nf.first.?
	testing.expect(t, ok && a.index == 99 && a.step == 1234 && a.params[5] == 5 && a.grads[7] == -7 && a.blend[8] == 4)
	_, made := nf.first_made.?
	testing.expect(t, !made, "no claim B: no record")
}
