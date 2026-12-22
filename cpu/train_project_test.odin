package cpu

import "core:hash"
import "core:log"
import "core:math"
import "core:math/rand"
import "core:slice"
import "core:testing"

@(private) // also train_step_test.odin's
look_camera :: proc(eye, target: Vec3, screen: [2]f32, ortho_half_h: f32 = 0) -> Project_Camera {
	cam := Project_Camera{view = look_at(eye, target, {0, 1, 0}), screen = screen, near = 0.1, far = 100}
	if ortho_half_h > 0 {
		half_w := ortho_half_h * screen.x / screen.y
		cam.proj = ortho(-half_w, half_w, -ortho_half_h, ortho_half_h, cam.near, cam.far)
		cam.ortho = true
	} else {
		cam.proj = perspective(40, screen.x / screen.y, cam.near, cam.far)
	}
	return cam
}

@(private = "file")
random_quat :: proc() -> [4]f64 {
	for {
		q := [4]f64{rand.float64_range(-1, 1), rand.float64_range(-1, 1), rand.float64_range(-1, 1), rand.float64_range(-1, 1)}
		l := math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
		if l > 0.3 && l < 1 do return q / l
	}
}

@(private = "file")
random_train_splat :: proc(box: f64, scale_lo, scale_hi: f64, logit_lo, logit_hi: f64) -> Train_Splat {
	q := random_quat() * rand.float64_range(0.5, 2) // unnormalised on purpose
	return {
		pos           = {rand.float64_range(-box, box), rand.float64_range(-box, box), rand.float64_range(-box, box)},
		log_scale     = {math.ln(rand.float64_range(scale_lo, scale_hi)), math.ln(rand.float64_range(scale_lo, scale_hi)), math.ln(rand.float64_range(scale_lo, scale_hi))},
		rot           = q,
		opacity_logit = rand.float64_range(logit_lo, logit_hi),
		colour        = {rand.float64(), rand.float64(), rand.float64()},
	}
}

@(private = "file")
test_cameras :: proc() -> [3]Project_Camera {
	return {
		look_camera({1, 2, 10}, {0, 0, 0}, {1280, 720}),
		look_camera({1, 2, 10}, {0, 0, 0}, {1280, 720}, 6),
		game_camera(game_frame({0, 0, 0}, 12), {896, 512}, {1280, 720}, 12),
	}
}

@(private = "file")
CAMERA_NAMES := [3]string{"perspective", "orthographic", "game"}

// From a packed splat, the training projection is project_splat's. The packed
// quaternion is f16 and not quite unit; project_splat uses it as it is and
// training normalises it, which moves the conic by up to about 1e-3.
@(test)
train_projection_is_project_splat :: proc(t: ^testing.T) {
	rng := rand.create(21)
	context.random_generator = rand.default_random_generator(&rng)
	for cam, ci in test_cameras() {
		compared, cull_differ := 0, 0
		worst_centre, worst_conic, worst_radius: f64
		for _ in 0 ..< 3000 {
			q := random_quat()
			sc := [3]f32{rand.float32_range(0.01, 0.6), rand.float32_range(0.01, 0.6), rand.float32_range(0.01, 0.6)}
			p := Packed_Splat {
				pos   = {rand.float32_range(-7, 7), rand.float32_range(-3, 3), rand.float32_range(-7, 7)},
				rgba  = rand.uint32() & 0xffffff | u32(1 + rand.int_max(254)) << 24,
				rot   = {f16(q[0]), f16(q[1]), f16(q[2]), f16(q[3])},
				scale = {f16(sc[0]), f16(sc[1]), f16(sc[2]), 0},
			}
			want, wc := project_splat(p, cam)
			got, gc := project_train(train_splat_from_packed(p), cam)
			if wc != gc {
				// 0071: the off-screen cull goes by each one's own footprint
				if wc == .Off_Screen || gc == .Off_Screen do continue
				cull_differ += 1
				continue
			}
			if wc != .Visible do continue
			w := blend_splat_from_projected(want, cam.screen)
			// 0076: past the Jacobian clamp's window training's covariance is
			// Brush's, not the viewer's (sandtable's, unclamped)
			if !cam.ortho {
				m := JACOBIAN_CLAMP_MARGIN
				W, H := f64(cam.screen.x), f64(cam.screen.y)
				if w.centre.x < -m * W || w.centre.x > (1 + m) * W || w.centre.y < -m * H || w.centre.y > (1 + m) * H do continue
			}
			compared += 1
			worst_centre = max(worst_centre, abs(got.centre.x - w.centre.x), abs(got.centre.y - w.centre.y))
			// the covariance, the conic's inverse: a thin splat's conic is ill-conditioned
			cg, cw := conic_to_cov(got.conic), conic_to_cov(w.conic)
			big := max(cw[0], cw[2])
			for k in 0 ..< 3 do worst_conic = max(worst_conic, abs(cg[k] - cw[k]) / big)
			// 0071: training's radius is Brush's footprint of its covariance (as
			// good as the viewer's, above) and opacity, not the viewer's 3σ
			// (sandtable's, the default)
			want_r := footprint_brush(cg[0], cg[2], got.opacity)
			worst_radius = max(worst_radius, abs(got.radius - want_r) / max(want_r, 1))
			testing.expect(t, abs(got.opacity - w.opacity) < 1e-6 && abs(got.colour.r - w.colour.r) + abs(got.colour.g - w.colour.g) + abs(got.colour.b - w.colour.b) < 1e-6, "opacity and colour as packed")
		}
		log.infof("%s: %d compared, culls differ %d; worst centre %.2g px, covariance %.2g, radius %.2g (relative)", CAMERA_NAMES[ci], compared, cull_differ, worst_centre, worst_conic, worst_radius)
		testing.expectf(t, compared > 1000, "%s: only %d visible", CAMERA_NAMES[ci], compared)
		testing.expectf(t, cull_differ * 1000 <= compared, "%s: %d culls differ", CAMERA_NAMES[ci], cull_differ)
		testing.expectf(t, worst_centre < 1e-2, "%s: centre %.3g px off", CAMERA_NAMES[ci], worst_centre)
		testing.expectf(t, worst_conic < 5e-3 && worst_radius < 5e-3, "%s: covariance %.3g, radius %.3g off", CAMERA_NAMES[ci], worst_conic, worst_radius)
	}
}

@(private = "file")
conic_to_cov :: proc(c: [3]f64) -> [3]f64 {
	det := c[0] * c[2] - c[1] * c[1]
	return {c[2] / det, -c[1] / det, c[0] / det}
}

@(private = "file")
TRAIN_NAMES := [TRAIN_PARAMS]string{"pos.x", "pos.y", "pos.z", "log_scale.x", "log_scale.y", "log_scale.z", "rot.x", "rot.y", "rot.z", "rot.w", "opacity_logit", "colour.r", "colour.g", "colour.b"}

@(private = "file")
FD_TOLERANCE :: 1e-5

// |a - n| relative to the larger of the two, or to a thousandth of the
// largest gradient around for the ones near zero.
@(private = "file")
fd_error :: proc(a, n, scale: f64) -> f64 {
	return abs(a - n) / max(abs(a), abs(n), 1e-3 * scale, 1e-300)
}

// Projection alone: with random upstream gradients g on the blend's inputs,
// L = g · project_train(s), and project_train_backward(s, g) is dL/ds.
@(test)
train_projection_gradients :: proc(t: ^testing.T) {
	rng := rand.create(22)
	context.random_generator = rand.default_random_generator(&rng)
	cams := test_cameras()
	cams[0] = look_camera({0.5, 1, 3}, {0, 0, 0}, {64, 48}) // close: large off-axis terms
	for cam, ci in cams {
		checked, skipped := 0, 0
		worst: f64
		for _ in 0 ..< 40 {
			s := random_train_splat(1.5, 0.02, 0.8, -3, 3)
			if _, c := project_train(s, cam); c != .Visible do continue
			g := Blend_Grad{}
			for j in 0 ..< BLEND_PARAMS do ([^]f64)(&g)[j] = rand.float64_range(-1, 1)
			loss :: proc(s: Train_Splat, cam: Project_Camera, g: Blend_Grad) -> (l: f64, cull: Cull) {
				b: Blend_Splat
				g := g
				b, cull = project_train(s, cam)
				for j in 0 ..< BLEND_PARAMS do l += ([^]f64)(&b)[j] * ([^]f64)(&g)[j]
				return
			}
			grad := project_train_backward(s, cam, g)
			scale: f64
			for j in 0 ..< TRAIN_PARAMS do scale = max(scale, abs(([^]f64)(&grad)[j]))
			for j in 0 ..< TRAIN_PARAMS {
				p := &([^]f64)(&s)[j]
				v := p^
				step := 1e-6 * max(1, abs(v))
				p^ = v + step
				lp, cp := loss(s, cam, g)
				p^ = v - step
				lm, cm := loss(s, cam, g)
				p^ = v
				if cp != .Visible || cm != .Visible {
					skipped += 1
					continue
				}
				checked += 1
				n := (lp - lm) / (2 * step)
				a := ([^]f64)(&grad)[j]
				err := fd_error(a, n, scale)
				worst = max(worst, err)
				testing.expectf(t, err <= FD_TOLERANCE, "%s: %s: backward %.9g, finite difference %.9g", CAMERA_NAMES[ci], TRAIN_NAMES[j], a, n)
			}
		}
		log.infof("projection %s: %d parameters checked, %d skipped, worst relative error %.2g", CAMERA_NAMES[ci], checked, skipped, worst)
		testing.expectf(t, checked > 200 && skipped * 50 <= checked, "%s: %d checked, %d skipped", CAMERA_NAMES[ci], checked, skipped)
	}
}

@(private = "file")
Train_Scene :: struct {
	splats:  []Train_Splat,
	cam:     Project_Camera,
	bg:      [3]f64,
	weights: [][3]f64,
}

// Project, sort far to near by view depth, blend. The structure hash covers
// the culls, the order and the blend's hard decisions.
@(private = "file")
train_render :: proc(sc: Train_Scene) -> (img: [][3]f64, px: []Blend_Pixel, blend: []Blend_Splat, order: []u32, structure: u64) {
	n := len(sc.splats)
	blend = make([]Blend_Splat, n, context.temp_allocator)
	depth := make([]f64, n, context.temp_allocator)
	visible := make([dynamic]u32, 0, n, context.temp_allocator)
	culls := make([]u8, n, context.temp_allocator)
	for s, i in sc.splats {
		c: Cull
		blend[i], c = project_train(s, sc.cam)
		culls[i] = u8(c)
		if c != .Visible do continue
		v := sc.cam.view * [4]f32{f32(s.pos.x), f32(s.pos.y), f32(s.pos.z), 1}
		depth[i] = f64(v.z) // more negative: farther
		append(&visible, u32(i))
	}
	order = visible[:]
	context.user_ptr = &depth
	slice.stable_sort_by(order, proc(a, b: u32) -> bool {
		d := (^[]f64)(context.user_ptr)^
		return d[a] < d[b]
	})
	w, h := int(sc.cam.screen.x), int(sc.cam.screen.y)
	img, px = blend_forward(blend, order, w, h, sc.bg, ALPHA_MAX_TRAIN, context.temp_allocator)
	structure = blend_structure(blend, order, px, w, ALPHA_MAX_TRAIN)
	structure ~= hash.fnv64a(culls) * 31
	structure ~= hash.fnv64a(slice.to_bytes(order)) * 17
	return
}

@(private = "file")
train_loss :: proc(sc: Train_Scene) -> (l: f64, structure: u64) {
	img, _, _, _, st := train_render(sc)
	for c, i in img do l += c.x * sc.weights[i].x + c.y * sc.weights[i].y + c.z * sc.weights[i].z
	return l, st
}

// End to end: L = Σ w · blend(project(splats)) on a 16 x 16 image, every
// parameter of every splat against a central difference; the blend's and
// the projection's backward chained.
@(test)
train_end_to_end_gradients :: proc(t: ^testing.T) {
	cams := [2]Project_Camera{look_camera({0.6, 0.8, 4}, {0, 0, 0}, {16, 16}), look_camera({0.6, 0.8, 4}, {0, 0, 0}, {16, 16}, 1.5)}
	for cam, ci in cams {
		checked, skipped: int
		worst: f64
		for seed in 0 ..< 6 {
			rng := rand.create(u64(3000 + seed))
			context.random_generator = rand.default_random_generator(&rng)
			sc := Train_Scene {
				splats  = make([]Train_Splat, 7, context.temp_allocator),
				cam     = cam,
				bg      = {0.2, 0.3, 0.4},
				weights = make([][3]f64, 16 * 16, context.temp_allocator),
			}
			for &s in sc.splats do s = random_train_splat(1, 0.1, 0.5, -1, 3)
			for &wt in sc.weights do wt = {rand.float64_range(-1, 1), rand.float64_range(-1, 1), rand.float64_range(-1, 1)}

			_, px, blend, order, s0 := train_render(sc)
			bgrad := make([]Blend_Grad, len(sc.splats), context.temp_allocator)
			blend_backward(blend, order, 16, 16, sc.bg, ALPHA_MAX_TRAIN, px, sc.weights, bgrad)
			grads := make([]Train_Grad, len(sc.splats), context.temp_allocator)
			scale: f64
			for s, i in sc.splats {
				grads[i] = project_train_backward(s, cam, bgrad[i])
				for j in 0 ..< TRAIN_PARAMS do scale = max(scale, abs(([^]f64)(&grads[i])[j]))
			}
			for si in 0 ..< len(sc.splats) do for j in 0 ..< TRAIN_PARAMS {
				p := &([^]f64)(&sc.splats[si])[j]
				v := p^
				a := ([^]f64)(&grads[si])[j]
				n: f64
				found := false
				for step := 1e-6 * max(1, abs(v)); step > 1e-10; step *= 0.1 {
					p^ = v + step
					lp, sp := train_loss(sc)
					p^ = v - step
					lm, sm := train_loss(sc)
					p^ = v
					if sp == s0 && sm == s0 {
						n = (lp - lm) / (2 * step)
						found = true
						break
					}
				}
				if !found {
					skipped += 1
					continue
				}
				checked += 1
				err := fd_error(a, n, scale)
				worst = max(worst, err)
				testing.expectf(t, err <= FD_TOLERANCE, "%s seed %d: splat %d %s: backward %.9g, finite difference %.9g", CAMERA_NAMES[ci], seed, si, TRAIN_NAMES[j], a, n)
			}
		}
		log.infof("end to end %s: %d parameters checked, %d skipped, worst relative error %.2g", CAMERA_NAMES[ci], checked, skipped, worst)
		testing.expectf(t, checked > 300 && skipped * 50 <= checked, "%s: %d checked, %d skipped", CAMERA_NAMES[ci], checked, skipped)
	}
}

// 0067: the projection's gradients through Brush's 3D filter (a floor per
// splat, brush_floor.odin) against finite differences: floors from a tenth
// to three times the splat's smallest axis, and opacities that the floored
// factor clamps at either end (no gradient through the clamp).
@(test)
train_projection_gradients_floor :: proc(t: ^testing.T) {
	rng := rand.create(67)
	context.random_generator = rand.default_random_generator(&rng)
	cams := test_cameras()
	cams[0] = look_camera({0.5, 1, 3}, {0, 0, 0}, {64, 48})
	for cam, ci in cams {
		checked, skipped, clamped := 0, 0, 0
		worst: f64
		for k in 0 ..< 60 {
			s := random_train_splat(1.5, 0.005, 0.5, -3, 3)
			smallest := math.exp(min(s.log_scale.x, s.log_scale.y, s.log_scale.z))
			f := smallest * rand.float64_range(0.1, 3)
			switch k % 10 {
			case 8: s.opacity_logit = 16; f = smallest * 1e-3 // over 1 - 1e-6: clamped
			case 9: s.opacity_logit = -14                        // under 1e-6: clamped
			}
			if _, c := project_train(s, cam, f); c != .Visible do continue
			if o, _ := brush_floored(s.opacity_logit, s.log_scale, f); o <= BRUSH_FLOOR_OPACITY_EPS || o >= 1 - BRUSH_FLOOR_OPACITY_EPS do clamped += 1
			g := Blend_Grad{}
			for j in 0 ..< BLEND_PARAMS do ([^]f64)(&g)[j] = rand.float64_range(-1, 1)
			loss :: proc(s: Train_Splat, cam: Project_Camera, g: Blend_Grad, f: f64) -> (l: f64, cull: Cull) {
				b: Blend_Splat
				g := g
				b, cull = project_train(s, cam, f)
				for j in 0 ..< BLEND_PARAMS do l += ([^]f64)(&b)[j] * ([^]f64)(&g)[j]
				return
			}
			grad := project_train_backward(s, cam, g, f)
			scale: f64
			for j in 0 ..< TRAIN_PARAMS do scale = max(scale, abs(([^]f64)(&grad)[j]))
			for j in 0 ..< TRAIN_PARAMS {
				p := &([^]f64)(&s)[j]
				v := p^
				step := 1e-6 * max(1, abs(v))
				p^ = v + step
				lp, cp := loss(s, cam, g, f)
				p^ = v - step
				lm, cm := loss(s, cam, g, f)
				p^ = v
				if cp != .Visible || cm != .Visible {
					skipped += 1
					continue
				}
				checked += 1
				n := (lp - lm) / (2 * step)
				a := ([^]f64)(&grad)[j]
				err := fd_error(a, n, scale)
				worst = max(worst, err)
				testing.expectf(t, err <= FD_TOLERANCE, "floor %s: %s: backward %.9g, finite difference %.9g", CAMERA_NAMES[ci], TRAIN_NAMES[j], a, n)
			}
		}
		log.infof("projection with a floor, %s: %d parameters checked (%d splats clamped), %d skipped, worst relative error %.2g", CAMERA_NAMES[ci], checked, clamped, skipped, worst)
		testing.expectf(t, checked > 300 && skipped * 50 <= checked && clamped >= 2, "floor %s: %d checked, %d skipped, %d clamped", CAMERA_NAMES[ci], checked, skipped, clamped)
	}
}

// 0067: a splat with its floor folded in (brush_floored) draws as the splat
// under the floor, on every camera; with no floor nothing changes.
@(test)
train_projection_floor_folds :: proc(t: ^testing.T) {
	rng := rand.create(68)
	context.random_generator = rand.default_random_generator(&rng)
	worst: f64
	compared := 0
	for cam in test_cameras() {
		for _ in 0 ..< 400 {
			s := random_train_splat(1.5, 0.005, 0.5, -3, 3)
			f := math.exp(min(s.log_scale.x, s.log_scale.y, s.log_scale.z)) * rand.float64_range(0.1, 3)
			a, ca := project_train(s, cam, f)
			o, ls := brush_floored(s.opacity_logit, s.log_scale, f)
			folded := s
			folded.log_scale = ls
			folded.opacity_logit = math.ln(o / (1 - o))
			b, cb := project_train(folded, cam)
			testing.expect(t, ca == cb)
			if ca != .Visible do continue
			compared += 1
			av, bv := a, b
			for j in 0 ..< BLEND_PARAMS do worst = max(worst, abs(([^]f64)(&av)[j] - ([^]f64)(&bv)[j]) / max(1, abs(([^]f64)(&av)[j])))
			// the floor only widens and thins (0071: the footprint can shrink
			// with the opacity, the covariance cannot)
			testing.expect(t, b.opacity <= train_sigmoid(s.opacity_logit))
			n, _ := project_train(s, cam)
			cb_, cn_ := conic_to_cov(b.conic), conic_to_cov(n.conic)
			testing.expect(t, cb_[0] >= cn_[0] * (1 - 1e-9) && cb_[2] >= cn_[2] * (1 - 1e-9))
			testing.expect(t, b.radius == footprint_brush(cb_[0], cb_[2], b.opacity) || abs(b.radius - footprint_brush(cb_[0], cb_[2], b.opacity)) < 1e-9 * max(b.radius, 1))
		}
	}
	log.infof("floor folded: %d visible splats compared, worst relative %.1e", compared, worst)
	testing.expectf(t, compared > 300 && worst < 1e-9, "%d compared, worst %.2g", compared, worst)
	// f = 0: project_train as before, bit for bit
	s := random_train_splat(1, 0.01, 0.3, -2, 2)
	cam := test_cameras()[0]
	a, _ := project_train(s, cam)
	b, _ := project_train(s, cam, 0)
	testing.expect(t, a == b)
}

// 0071, Brush's footprint: alpha falls to exactly 1/255 at its edge, about
// 3.33 σ at opacity 1 (past the old 3σ, where alpha is still 1.1%), less for
// the faint, nothing under 1/255, and no cap at 1024 px.
@(test)
footprint_brush_edge :: proc(t: ^testing.T) {
	cov := 4.0 // σ 2 px
	r := footprint_brush(cov, cov, 1)
	testing.expectf(t, abs(r / 2 - math.sqrt(2 * math.ln(255.0))) < 1e-12 && r > 3 * 2, "opacity 1: %.4f σ", r / 2)
	for o in ([]f64{1, 0.5, 0.05, 0.01}) {
		e := footprint_brush(cov, cov, o)
		alpha := o * math.exp(-0.5 * e * e / cov)
		testing.expectf(t, abs(alpha * 255 - 1) < 1e-9, "opacity %v: alpha at the edge %.6f of 1/255", o, alpha * 255)
	}
	testing.expect(t, footprint_brush(cov, cov, 0.5 / 255) == 0 && footprint_brush(cov, cov, 1.0 / 255) == 0)
	// the longer axis bounds the box; a huge splat is not cut at 1024 px
	testing.expect(t, footprint_brush(1, 9, 1) == footprint_brush(9, 1, 1))
	testing.expect(t, footprint_brush(1e6, 1e6, 1) > 3000)
	// an opaque splat's tail past 3σ is drawn: a fragment at 3.2σ is kept
	s := Blend_Splat{centre = {50, 50}, conic = {1 / cov, 0, 1 / cov}, opacity = 1, radius = footprint_brush(cov, cov, 1)}
	_, kept := blend_fragment(s, {50 + 3.2 * 2, 50}, ALPHA_MAX_TRAIN)
	testing.expect(t, kept)
}

// 0072: Brush's colour is free in training and drawn clamped at 0: a
// channel under 0 draws 0 and passes no gradient, one at 0 or over passes it.
@(test)
train_projection_colour_clamp :: proc(t: ^testing.T) {
	cam := test_cameras()[0]
	s := random_train_splat(1, 0.05, 0.2, -1, 1)
	s.pos = {0, 0, 0}
	s.colour = {-0.2, 0, 1.4}
	b, c := project_train(s, cam)
	testing.expect(t, c == .Visible)
	testing.expectf(t, b.colour == {0, 0, 1.4}, "drawn %v", b.colour)
	g := project_train_backward(s, cam, {colour = {1, 2, 3}})
	testing.expectf(t, g.colour == {0, 2, 3}, "gradient %v", g.colour)
}

// 0076: Brush's Jacobian clamp holds u = tx/tz and v = ty/tz where the centre
// lands within 15% past each edge, with the principal point off the middle.
@(test)
jacobian_clamp_window :: proc(t: ^testing.T) {
	W, H := 640.0, 480.0
	cam := Colmap_Camera{width = 640, height = 480, fx = 500, fy = 520, cx = 300, cy = 260}
	P := colmap_proj_f64(cam, 640, 480, 0.1, 100)
	d := 7.0
	// centre x = cx - fx u, y = cy + fy v (RUB, tz = -d): from a pixel back to t
	at :: proc(px, py, d: f64, c: Colmap_Camera) -> [4]f64 {
		u, v := (c.cx - px) / c.fx, (py - c.cy) / c.fy
		return {u * -d, v * -d, -d, 1}
	}
	for f in ([]f64{-0.3, -0.16, -0.14, 0, 0.5, 1, 1.14, 1.16, 1.4}) {
		u, v, uc, vc := jacobian_clamp(at(f * W, f * H, d, cam), P, {W, H}, cam.fx, cam.fy)
		out := f < -0.15 || f > 1.15
		testing.expectf(t, uc == out && vc == out, "at %.2f of the image: clamped %v %v", f, uc, vc)
		edge := clamp(f, -0.15, 1.15)
		testing.expectf(t, abs(cam.cx - cam.fx * u - edge * W) < 1e-9 && abs(cam.cy + cam.fy * v - edge * H) < 1e-9, "at %.2f: J's centre at %.4f, %.4f px", f, cam.cx - cam.fx * u, cam.cy + cam.fy * v)
	}
}

// 0076: past the clamp's window the covariance stops following the centre
// (a big splat slid sideways at one depth keeps its footprint), and the
// backward still matches finite differences with u or v clamped.
@(test)
train_projection_gradients_clamped :: proc(t: ^testing.T) {
	rng := rand.create(76)
	context.random_generator = rand.default_random_generator(&rng)
	cam := look_camera({0, 0, 10}, {0, 0, 0}, {640, 480})

	big := random_train_splat(0, 2, 2, 2, 2)
	big.rot = {0, 0, 0, 1}
	conic_at :: proc(s: Train_Splat, x: f64, cam: Project_Camera) -> (conic: [3]f64, ok: bool) {
		s := s
		s.pos = {x, 0, 0}
		b, c := project_train(s, cam)
		return b.conic, c == .Visible
	}
	a, oka := conic_at(big, 7.5, cam)
	b, okb := conic_at(big, 8.5, cam)
	c, okc := conic_at(big, 2, cam)
	e, oke := conic_at(big, 3, cam)
	testing.expect(t, oka && okb && okc && oke, "all four visible")
	for k in 0 ..< 3 do testing.expectf(t, abs(a[k] - b[k]) <= 1e-12 * abs(a[k]) + 1e-15, "clamped: conic %v at x 7.5, %v at 8.5", a, b)
	testing.expectf(t, abs(c[0] - e[0]) > 1e-6 * abs(c[0]), "in the window the conic follows the centre: %v, %v", c, e)

	checked, skipped, clamped := 0, 0, 0
	worst: f64
	for k in 0 ..< 80 {
		s := random_train_splat(0, 1.5, 3, 0, 3)
		side := 1.0 if k % 2 == 0 else -1.0
		switch k % 4 {
		case 0, 1: s.pos = {side * rand.float64_range(6.6, 9), rand.float64_range(-2, 2), rand.float64_range(-1, 1)}
		case:      s.pos = {rand.float64_range(-3, 3), side * rand.float64_range(5, 7), rand.float64_range(-1, 1)}
		}
		if _, cl := project_train(s, cam); cl != .Visible do continue
		{
			V := matrix[4, 4]f64{}
			P := matrix[4, 4]f64{}
			for i in 0 ..< 4 do for j in 0 ..< 4 {
				V[i, j] = f64(cam.view[i, j])
				P[i, j] = f64(cam.proj[i, j])
			}
			tv := V * [4]f64{s.pos.x, s.pos.y, s.pos.z, 1}
			fx := P[0, 0] * f64(cam.screen.x) * 0.5
			fy := P[1, 1] * f64(cam.screen.y) * 0.5
			_, _, uc, vc := jacobian_clamp(tv, P, {f64(cam.screen.x), f64(cam.screen.y)}, fx, fy)
			if uc || vc do clamped += 1
		}
		g := Blend_Grad{}
		for j in 0 ..< BLEND_PARAMS do ([^]f64)(&g)[j] = rand.float64_range(-1, 1)
		loss :: proc(s: Train_Splat, cam: Project_Camera, g: Blend_Grad) -> (l: f64, cull: Cull) {
			b: Blend_Splat
			g := g
			b, cull = project_train(s, cam)
			for j in 0 ..< BLEND_PARAMS do l += ([^]f64)(&b)[j] * ([^]f64)(&g)[j]
			return
		}
		grad := project_train_backward(s, cam, g)
		scale: f64
		for j in 0 ..< TRAIN_PARAMS do scale = max(scale, abs(([^]f64)(&grad)[j]))
		for j in 0 ..< TRAIN_PARAMS {
			p := &([^]f64)(&s)[j]
			v := p^
			step := 1e-6 * max(1, abs(v))
			p^ = v + step
			lp, cp := loss(s, cam, g)
			p^ = v - step
			lm, cm := loss(s, cam, g)
			p^ = v
			if cp != .Visible || cm != .Visible {
				skipped += 1
				continue
			}
			checked += 1
			n := (lp - lm) / (2 * step)
			a := ([^]f64)(&grad)[j]
			err := fd_error(a, n, scale)
			worst = max(worst, err)
			testing.expectf(t, err <= FD_TOLERANCE, "clamped: %s: backward %.9g, finite difference %.9g", TRAIN_NAMES[j], a, n)
		}
	}
	log.infof("projection past the clamp: %d parameters checked (%d splats clamped), %d skipped, worst relative error %.2g", checked, clamped, skipped, worst)
	testing.expectf(t, checked > 300 && clamped >= 20 && skipped * 50 <= checked, "clamped: %d checked, %d clamped, %d skipped", checked, clamped, skipped)
}

// The camera's gradient as a sum of the splats' (pose.odin) against moving
// the camera: the scenes of the end-to-end test, seen by a camera that is
// corrected already, a turn about and a shift along each of its axes.
@(test)
the_cameras_gradient :: proc(t: ^testing.T) {
	base := look_camera({0.6, 0.8, 4}, {0, 0, 0}, {16, 16})
	view: matrix[4, 4]f64
	for i in 0 ..< 4 do for j in 0 ..< 4 do view[i, j] = f64(base.view[i, j])
	corrected := pose_none(3)
	corrected.turn = turn_matrix({0.01, -0.02, 0.015})
	corrected.shift = {0.01, 0.02, -0.01}
	put :: proc(sc: ^Train_Scene, v: matrix[4, 4]f64) {
		for i in 0 ..< 4 do for j in 0 ..< 4 do sc.cam.view[i, j] = f32(v[i, j])
	}
	checked := 0
	worst: f64
	for seed in 0 ..< 40 {
		rng := rand.create(u64(9000 + seed))
		context.random_generator = rand.default_random_generator(&rng)
		sc := Train_Scene {
			splats  = make([]Train_Splat, 7, context.temp_allocator),
			cam     = base,
			bg      = {0.2, 0.3, 0.4},
			weights = make([][3]f64, 16 * 16, context.temp_allocator),
		}
		for &s in sc.splats do s = random_train_splat(1, 0.1, 0.5, -1, 3)
		for &wt in sc.weights do wt = {rand.float64_range(-1, 1), rand.float64_range(-1, 1), rand.float64_range(-1, 1)}
		now := pose_view(corrected, view)
		put(&sc, now)
		_, px, blend, order, s0 := train_render(sc)
		bgrad := make([]Blend_Grad, len(sc.splats), context.temp_allocator)
		blend_backward(blend, order, 16, 16, sc.bg, ALPHA_MAX_TRAIN, px, sc.weights, bgrad)
		grads := make([]Train_Grad, len(sc.splats), context.temp_allocator)
		for s, i in sc.splats do grads[i] = project_train_backward(s, sc.cam, bgrad[i])
		eye: [3]f64
		for j in 0 ..< 3 do for i in 0 ..< 3 do eye[j] -= now[i, j] * now[i, 3]
		world := pose_gradient(sc.splats, grads, eye)
		g: [6]f64
		scale: f64
		for i in 0 ..< 3 do for j in 0 ..< 3 {
			g[i] += now[i, j] * world[j]
			g[3 + i] += now[i, j] * world[3 + j]
		}
		for x in g do scale = max(scale, abs(x))
		for k in 0 ..< 6 {
			STEP :: 1e-3 // the camera's matrix is f32
			l: [2]f64
			same := true
			for sign, e in ([2]f64{1, -1}) {
				d: [6]f64
				d[k] = sign * STEP
				moved := pose_none(1)
				moved.turn = turn_matrix({d[0], d[1], d[2]})
				moved.shift = {d[3], d[4], d[5]}
				put(&sc, pose_view(moved, now))
				s: u64
				l[e], s = train_loss(sc)
				same &&= s == s0
			}
			if !same do continue
			checked += 1
			n := (l[0] - l[1]) / (2 * STEP)
			err := abs(g[k] - n) / scale
			worst = max(worst, err)
			testing.expectf(t, err < 2e-3, "seed %d axis %d: summed %.6g, by moving the camera %.6g", seed, k, g[k], n)
		}
	}
	log.infof("the camera's gradient: %d checked, worst relative error %.2g", checked, worst)
	testing.expect(t, checked >= 50)
}
