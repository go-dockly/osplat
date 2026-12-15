package cpu

import "core:hash"
import "core:log"
import "core:math"
import "core:math/rand"
import "core:slice"
import "core:testing"

@(private = "file")
step_splat :: proc(box: f64) -> Train_Splat {
	q := [4]f64{rand.float64_range(-1, 1), rand.float64_range(-1, 1), rand.float64_range(-1, 1), rand.float64_range(0.3, 1)}
	return {
		pos           = {rand.float64_range(-box, box), rand.float64_range(-box, box), rand.float64_range(-box, box)},
		log_scale     = {math.ln(rand.float64_range(0.1, 0.5)), math.ln(rand.float64_range(0.1, 0.5)), math.ln(rand.float64_range(0.1, 0.5))},
		rot           = q * rand.float64_range(0.5, 2),
		opacity_logit = rand.float64_range(-1, 3),
		colour        = {rand.float64(), rand.float64(), rand.float64()},
	}
}

// The order is the depth keys', and equal keys keep splat index order: what
// the GPU's scan compaction and stable sort give. A third of the splats share
// a position with another, so their keys tie.
@(test)
train_step_order :: proc(t: ^testing.T) {
	rng := rand.create(77)
	context.random_generator = rand.default_random_generator(&rng)
	cam := look_camera({0.6, 0.8, 6}, {0, 0, 0}, {48, 32})
	splats := make([]Train_Splat, 300, context.temp_allocator)
	for &s, i in splats {
		s = step_splat(1.5)
		if i % 3 == 2 do s.pos = splats[i - 2].pos // a tie, two places apart
	}
	splats[5].pos = {0, 0, 50} // behind the camera
	dl := make([][3]f64, 48 * 32, context.temp_allocator)
	st := train_step(splats, cam, {0.1, 0.2, 0.3}, ALPHA_MAX_TRAIN, dl, allocator = context.temp_allocator)

	want := make([dynamic]u32, context.temp_allocator)
	for s, i in splats do if _, c := project_train(s, cam); c == .Visible do append(&want, u32(i))
	context.user_ptr = &splats
	key :: proc(i: u32) -> u32 {
		sp := (^[]Train_Splat)(context.user_ptr)^
		return train_depth_key(sp[i], look_camera({0.6, 0.8, 6}, {0, 0, 0}, {48, 32}))
	}
	slice.sort_by(want[:], proc(a, b: u32) -> bool {
		ka, kb := key(a), key(b)
		return ka < kb || (ka == kb && a < b)
	})
	testing.expect_value(t, st.culls[5], Cull.Behind)
	testing.expectf(t, len(st.order) == len(want) && len(want) > 250, "visible %d, want %d", len(st.order), len(want))
	ties := 0
	for k in 0 ..< min(len(st.order), len(want)) {
		testing.expectf(t, st.order[k] == want[k], "entry %d: splat %d, want %d", k, st.order[k], want[k])
		testing.expect_value(t, st.keys[k], key(st.order[k]))
		if k > 0 && st.keys[k] == st.keys[k - 1] do ties += 1
	}
	testing.expectf(t, ties >= 80, "only %d ties", ties)
	// the culled splat has no gradient
	testing.expect_value(t, st.grads[5], Train_Grad{})

	// given keys are sorted by instead: the CPU's own keys reversed reverse
	// the order of distinct keys
	given := make([]u32, len(splats), context.temp_allocator)
	for s, i in splats do given[i] = DEPTH_KEY_MAX - train_depth_key(s, cam)
	rev := train_step(splats, cam, {0.1, 0.2, 0.3}, ALPHA_MAX_TRAIN, dl, given, context.temp_allocator)
	testing.expect_value(t, len(rev.order), len(st.order))
	for k in 0 ..< len(rev.order) do testing.expect_value(t, rev.keys[k], DEPTH_KEY_MAX - st.keys[len(st.keys) - 1 - k])
}

@(private = "file")
Step_Scene :: struct {
	splats:  []Train_Splat,
	cam:     Project_Camera,
	weights: [][3]f64,
}

@(private = "file")
step_loss :: proc(sc: Step_Scene) -> (l: f64, structure: u64) {
	st := train_step(sc.splats, sc.cam, {0.2, 0.3, 0.4}, ALPHA_MAX_TRAIN, sc.weights, allocator = context.temp_allocator)
	for c, i in st.image do l += c.x * sc.weights[i].x + c.y * sc.weights[i].y + c.z * sc.weights[i].z
	structure = blend_structure(st.blend, st.order, st.pixels, int(sc.cam.screen.x), ALPHA_MAX_TRAIN)
	structure ~= hash.fnv64a(slice.to_bytes(st.culls)) * 31
	structure ~= hash.fnv64a(slice.to_bytes(st.order)) * 17
	return
}

// The step's gradients of L = Σ w · image against central differences of the
// step's own image: the stages are chained in the right order and land on
// the right splats.
@(test)
train_step_gradients :: proc(t: ^testing.T) {
	cams := [2]Project_Camera{look_camera({0.6, 0.8, 4}, {0, 0, 0}, {16, 16}), look_camera({0.6, 0.8, 4}, {0, 0, 0}, {16, 16}, 1.5)}
	checked, skipped: int
	worst: f64
	for cam in cams do for seed in 0 ..< 4 {
		rng := rand.create(u64(5000 + seed))
		context.random_generator = rand.default_random_generator(&rng)
		sc := Step_Scene{splats = make([]Train_Splat, 7, context.temp_allocator), cam = cam, weights = make([][3]f64, 16 * 16, context.temp_allocator)}
		for &s in sc.splats do s = step_splat(1)
		for &w in sc.weights do w = {rand.float64_range(-1, 1), rand.float64_range(-1, 1), rand.float64_range(-1, 1)}
		st := train_step(sc.splats, cam, {0.2, 0.3, 0.4}, ALPHA_MAX_TRAIN, sc.weights, allocator = context.temp_allocator)
		_, s0 := step_loss(sc)
		scale: f64
		for &g in st.grads do for j in 0 ..< TRAIN_PARAMS do scale = max(scale, abs(([^]f64)(&g)[j]))
		for si in 0 ..< len(sc.splats) do for j in 0 ..< TRAIN_PARAMS {
			p := &([^]f64)(&sc.splats[si])[j]
			v := p^
			a := ([^]f64)(&st.grads[si])[j]
			num: f64
			found := false
			for step := 1e-6 * max(1, abs(v)); step > 1e-10; step *= 0.1 {
				p^ = v + step
				lp, sp := step_loss(sc)
				p^ = v - step
				lm, sm := step_loss(sc)
				p^ = v
				if sp == s0 && sm == s0 {
					num = (lp - lm) / (2 * step)
					found = true
					break
				}
			}
			if !found {
				skipped += 1
				continue
			}
			checked += 1
			err := abs(a - num) / max(1e-3 * scale, abs(a), abs(num), 1e-12)
			worst = max(worst, err)
			testing.expectf(t, err <= 1e-5, "seed %d splat %d param %d: step %.9g, finite difference %.9g", seed, si, j, a, num)
		}
	}
	log.infof("train step: %d parameters checked, %d skipped, worst relative error %.2g", checked, skipped, worst)
	testing.expectf(t, checked > 400 && skipped * 50 <= checked, "%d checked, %d skipped", checked, skipped)
}
