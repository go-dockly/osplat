package cpu

import "core:fmt"
import "core:hash"
import "core:log"
import "core:math"
import "core:math/rand"
import "core:testing"

// A random elliptic splat: Σ = R diag(s1², s2²) Rᵀ + 0.3 px², conic = Σ⁻¹,
// radius 3 σ of the long axis, as the project pass makes them.
@(private = "file")
random_shape :: proc(sigma_lo, sigma_hi: f64) -> (conic: [3]f64, radius: f64) {
	s1 := rand.float64_range(sigma_lo, sigma_hi)
	s2 := rand.float64_range(sigma_lo, sigma_hi)
	th := rand.float64_range(0, math.PI)
	co, si := math.cos(th), math.sin(th)
	sxx := co * co * s1 * s1 + si * si * s2 * s2 + 0.3
	syy := si * si * s1 * s1 + co * co * s2 * s2 + 0.3
	sxy := co * si * (s1 * s1 - s2 * s2)
	det := sxx * syy - sxy * sxy
	mid := 0.5 * (sxx + syy)
	l1 := mid + math.sqrt(max(mid * mid - det, 0.01))
	return {syy / det, -sxy / det, sxx / det}, 3 * math.sqrt(l1)
}

// The viewer's draw, from packed splats: with alpha_max = 1 the training
// forward is raster_reference to 1/255 (raster_reference blends far to near
// with no stop at 1e-4, the forward near to far with it). Some splats have
// opacity 255, so alpha reaches 1 at their centres; with the training clamp
// those pixels change.
@(test)
blend_forward_is_the_viewer :: proc(t: ^testing.T) {
	rng := rand.create(11)
	context.random_generator = rand.default_random_generator(&rng)
	w, h := 48, 32
	screen := [2]f32{f32(w), f32(h)}
	projected := make([]Projected, 60, context.temp_allocator)
	splats := make([]Blend_Splat, len(projected), context.temp_allocator)
	order := make([]u32, len(projected), context.temp_allocator)
	for &p, i in projected {
		conic, radius := random_shape(0.7, 6)
		c := [2]f32{rand.float32_range(-4, screen.x + 4), rand.float32_range(-4, screen.y + 4)}
		opacity := u32(rand.int_max(256)) if i % 4 != 0 else 255
		p = {
			ndc    = {c.x / screen.x * 2 - 1, 1 - c.y / screen.y * 2},
			conic  = {f32(conic[0]), f32(conic[1]), f32(conic[2])},
			radius = f32(radius),
			rgba   = rand.uint32() & 0xffffff | opacity << 24,
		}
		splats[i] = blend_splat_from_projected(p, screen)
		order[i] = u32(i)
	}
	bg := [3]f32{0.1, 0.2, 0.3}
	ref := raster_reference(projected, order, w, h, bg, context.temp_allocator)
	img, _ := blend_forward(splats, order, w, h, {0.1, 0.2, 0.3}, 1, context.temp_allocator)
	worst := 0
	for c, i in img do for k in 0 ..< 3 {
		worst = max(worst, abs(int(to_u8(f32(c[k]))) - int(ref[i * 4 + k])))
	}
	testing.expectf(t, worst <= 1, "the training forward without the clamp is %d/255 from raster_reference", worst)

	clamped, _ := blend_forward(splats, order, w, h, {0.1, 0.2, 0.3}, ALPHA_MAX_TRAIN, context.temp_allocator)
	changed := 0
	for c, i in clamped do if c != img[i] do changed += 1
	testing.expect(t, changed > 0, "the clamp changes some pixels")
}

@(private = "file")
Scene :: struct {
	splats:    []Blend_Splat,
	order:     []u32,
	w, h:      int,
	bg:        [3]f64,
	weights:   [][3]f64, // L = Σ weights · C, so dL/dC = weights
	alpha_max: f64,
}

@(private = "file")
make_scene :: proc(n: int, sigma_lo, sigma_hi, opacity_lo, opacity_hi: f64, bg: [3]f64) -> Scene {
	sc := Scene {
		splats    = make([]Blend_Splat, n, context.temp_allocator),
		order     = make([]u32, n, context.temp_allocator),
		w         = 16,
		h         = 16,
		bg        = bg,
		weights   = make([][3]f64, 16 * 16, context.temp_allocator),
		alpha_max = ALPHA_MAX_TRAIN,
	}
	for &s, i in sc.splats {
		conic, radius := random_shape(sigma_lo, sigma_hi)
		s = {
			centre  = {rand.float64_range(1, 15), rand.float64_range(1, 15)},
			conic   = conic,
			colour  = {rand.float64(), rand.float64(), rand.float64()},
			opacity = rand.float64_range(opacity_lo, opacity_hi),
			radius  = radius,
		}
		sc.order[i] = u32(i)
	}
	for &wt in sc.weights do wt = {rand.float64_range(-1, 1), rand.float64_range(-1, 1), rand.float64_range(-1, 1)}
	return sc
}

// The loss and a hash of every hard decision the forward took (which
// fragments were kept, which clamped, where each pixel stopped): a finite
// difference is only valid if a step changes none of them.
@(private = "file")
scene_loss :: proc(sc: Scene) -> (l: f64, structure: u64) {
	img, px := blend_forward(sc.splats, sc.order, sc.w, sc.h, sc.bg, sc.alpha_max, context.temp_allocator)
	for c, i in img do l += c.x * sc.weights[i].x + c.y * sc.weights[i].y + c.z * sc.weights[i].z
	return l, blend_structure(sc.splats, sc.order, px, sc.w, sc.alpha_max)
}

// A hash of every hard decision a forward took: which fragments were kept,
// which clamped, where each pixel stopped. Also train_project_test.odin's.
@(private)
blend_structure :: proc(splats: []Blend_Splat, order: []u32, px: []Blend_Pixel, w: int, alpha_max: f64) -> u64 {
	n := len(order)
	bits := make([dynamic]u8, 0, len(px) * 8, context.temp_allocator)
	for p, i in px {
		pc := [2]f64{f64(i % w) + 0.5, f64(i / w) + 0.5}
		append(&bits, u8(p.last))
		for k in 0 ..< int(p.last) {
			f, ok := blend_fragment(splats[order[n - 1 - k]], pc, alpha_max)
			append(&bits, u8(ok) | u8(f.clamped) << 1)
		}
	}
	return hash.fnv64a(bits[:])
}

@(private = "file")
FD_TOLERANCE :: 1e-6 // relative to max(1, |analytic|, |numeric|)

// Every parameter of every splat: the backward's gradient against a central
// difference of the forward. Steps that cross a hard edge are retried
// smaller; parameters for which every step does are skipped and counted.
@(private = "file")
check_gradients :: proc(t: ^testing.T, sc: Scene, name: string) -> (checked, skipped: int, worst: f64) {
	_, px := blend_forward(sc.splats, sc.order, sc.w, sc.h, sc.bg, sc.alpha_max, context.temp_allocator)
	grads := make([]Blend_Grad, len(sc.splats), context.temp_allocator)
	blend_backward(sc.splats, sc.order, sc.w, sc.h, sc.bg, sc.alpha_max, px, sc.weights, grads)
	_, s0 := scene_loss(sc)
	NAMES := [BLEND_PARAMS]string{"centre.x", "centre.y", "conic.a", "conic.b", "conic.c", "colour.r", "colour.g", "colour.b", "opacity"}
	for si in 0 ..< len(sc.splats) do for j in 0 ..< BLEND_PARAMS {
		p := &([^]f64)(&sc.splats[si])[j]
		v := p^
		analytic := ([^]f64)(&grads[si])[j]
		numeric: f64
		found := false
		for step := 1e-6; step > 1e-10; step *= 0.1 {
			p^ = v + step
			lp, sp := scene_loss(sc)
			p^ = v - step
			lm, sm := scene_loss(sc)
			p^ = v
			if sp == s0 && sm == s0 {
				numeric = (lp - lm) / (2 * step)
				found = true
				break
			}
		}
		if !found {
			skipped += 1
			continue
		}
		checked += 1
		err := abs(analytic - numeric) / max(1, abs(analytic), abs(numeric))
		worst = max(worst, err)
		testing.expectf(t, err <= FD_TOLERANCE, "%s: splat %d %s: backward %.9g, finite difference %.9g", name, si, NAMES[j], analytic, numeric)
	}
	return
}

@(private = "file")
run_scenes :: proc(t: ^testing.T, name: string, seeds: int, n: int, sigma_lo, sigma_hi, opacity_lo, opacity_hi: f64, bg: [3]f64) -> (clamped, stopped, cut_short: int) {
	checked, skipped: int
	worst: f64
	for seed in 0 ..< seeds {
		rng := rand.create(u64(1000 + seed))
		context.random_generator = rand.default_random_generator(&rng)
		sc := make_scene(n, sigma_lo, sigma_hi, opacity_lo, opacity_hi, bg)
		c, s, wr := check_gradients(t, sc, fmt.tprintf("%s seed %d", name, seed))
		checked += c
		skipped += s
		worst = max(worst, wr)
		// what the scene exercised
		_, px := blend_forward(sc.splats, sc.order, sc.w, sc.h, sc.bg, sc.alpha_max, context.temp_allocator)
		for p, i in px {
			pc := [2]f64{f64(i % sc.w) + 0.5, f64(i / sc.w) + 0.5}
			if p.T < BLEND_T_STOP do stopped += 1
			for k in 0 ..< len(sc.order) {
				f, ok := blend_fragment(sc.splats[sc.order[len(sc.order) - 1 - k]], pc, sc.alpha_max)
				if !ok do continue
				if k >= int(p.last) {
					cut_short += 1 // a kept fragment the stop left out
					break
				}
				if f.clamped do clamped += 1
			}
		}
	}
	log.infof("%s: %d parameters checked, %d skipped, worst relative error %.2g; %d fragments clamped, %d pixels stopped, %d with kept fragments left behind", name, checked, skipped, worst, clamped, stopped, cut_short)
	testing.expectf(t, checked > 0 && skipped * 50 <= checked, "%s: %d parameters checked, %d skipped (every step crossed a hard edge)", name, checked, skipped)
	testing.expectf(t, worst <= FD_TOLERANCE, "%s: worst relative error %.3g", name, worst)
	return
}

// Overlapping half-transparent splats on black.
@(test)
blend_gradients_overlap :: proc(t: ^testing.T) {
	run_scenes(t, "overlap", 8, 6, 0.8, 4, 0.2, 0.9, {0, 0, 0})
}

// A grey-blue background: acc starts from it, and T_N · bg depends on every alpha.
@(test)
blend_gradients_background :: proc(t: ^testing.T) {
	run_scenes(t, "background", 8, 5, 0.8, 4, 0.2, 0.7, {0.3, 0.6, 0.9})
}

// Near-opaque splats: alpha reaches the 0.99 clamp, which passes gradient to
// colour only.
@(test)
blend_gradients_clamp :: proc(t: ^testing.T) {
	clamped, _, _ := run_scenes(t, "clamp", 8, 5, 1, 4, 0.993, 1.0, {0.2, 0.2, 0.2})
	testing.expectf(t, clamped > 0, "clamp: no fragment was clamped (%d)", clamped)
}

// Many large dense splats: pixels stop at T < 1e-4 with kept fragments left
// behind, which the backward must not walk.
@(test)
blend_gradients_stop :: proc(t: ^testing.T) {
	_, stopped, cut_short := run_scenes(t, "stop", 6, 14, 3, 6, 0.9, 0.98, {0.5, 0.5, 0.5})
	testing.expectf(t, stopped > 0 && cut_short > 0, "stop: %d pixels stopped, %d with kept fragments left behind", stopped, cut_short)
}
