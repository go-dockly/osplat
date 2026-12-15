package cpu

import "core:math"
import "core:math/rand"
import "core:os"
import "core:testing"

// Trained splats written as a .ply load back as the same packed splats as
// pack_splat makes of raw_from_train, and those are the parameters again to
// the packing's precision: the frame's turn and the quaternion's order are
// undone exactly.
@(test)
train_ply_round_trip :: proc(t: ^testing.T) {
	rng := rand.create(9)
	context.random_generator = rand.default_random_generator(&rng)
	splats := make([]Train_Splat, 500, context.temp_allocator)
	for &s in splats {
		q := [4]f64{rand.float64_range(-1, 1), rand.float64_range(-1, 1), rand.float64_range(-1, 1), rand.float64_range(0.2, 1)}
		s = {
			pos           = {rand.float64_range(-5, 5), rand.float64_range(-5, 5), rand.float64_range(-5, 5)},
			log_scale     = {rand.float64_range(-5, 0), rand.float64_range(-5, 0), rand.float64_range(-5, 0)},
			rot           = q * rand.float64_range(0.5, 2),
			opacity_logit = rand.float64_range(-4, 5),
			colour        = {rand.float64(), rand.float64(), rand.float64()},
		}
	}
	path := "/tmp/owgpu_train_ply_round_trip.ply"
	testing.expect_value(t, write_train_ply(path, splats), "")
	defer os.remove(path)
	loaded, info, err, detail := load_ply(path, context.temp_allocator)
	testing.expectf(t, err == .None, "load: %v %s", err, detail)
	testing.expect_value(t, len(loaded), len(splats))
	testing.expect_value(t, info.kept, len(splats))
	for s, i in splats {
		if i >= len(loaded) do break
		want, drop := pack_splat(raw_from_train(s))
		testing.expect_value(t, drop, Drop.Kept)
		testing.expectf(t, loaded[i] == want, "splat %d: loaded %v, packed %v", i, loaded[i], want)
		back := train_splat_from_packed(loaded[i])
		for k in 0 ..< 3 {
			testing.expectf(t, abs(back.pos[k] - s.pos[k]) <= 1e-6 * max(1, abs(s.pos[k])), "splat %d pos %d", i, k)
			testing.expectf(t, abs(back.colour[k] - s.colour[k]) <= 0.5 / 255 + 1e-6, "splat %d colour %d: %f, %f", i, k, back.colour[k], s.colour[k])
			testing.expectf(t, abs(back.log_scale[k] - s.log_scale[k]) <= 1e-3, "splat %d log scale %d", i, k) // f16: 11 bits
		}
		// the quaternion up to its length (and sign); f16 leaves the loaded one
		// unit only to about 2e-4
		n := math.sqrt(s.rot[0] * s.rot[0] + s.rot[1] * s.rot[1] + s.rot[2] * s.rot[2] + s.rot[3] * s.rot[3])
		nb := math.sqrt(back.rot[0] * back.rot[0] + back.rot[1] * back.rot[1] + back.rot[2] * back.rot[2] + back.rot[3] * back.rot[3])
		dot: f64
		for k in 0 ..< 4 do dot += back.rot[k] * s.rot[k] / (n * nb)
		testing.expectf(t, abs(dot) > 1 - 1e-5, "splat %d rotation: %v, %v", i, back.rot, s.rot)
		a := 1 / (1 + math.exp(-s.opacity_logit))
		b := 1 / (1 + math.exp(-back.opacity_logit))
		testing.expectf(t, abs(a - b) <= 0.5 / 255 + 1e-6, "splat %d opacity: %f, %f", i, a, b)
	}
}

// Every view renders `screen` and sees the cloud's centre; the held-out ones
// are every 8th.
@(test)
train_views_frame_the_centre :: proc(t: ^testing.T) {
	center := Vec3{1, 2, -3}
	views, names := train_views(center, 20, {448, 256}, context.temp_allocator)
	testing.expect_value(t, len(views), 56)
	testing.expect_value(t, len(names), len(views))
	for v, i in views {
		testing.expect_value(t, v.screen, [2]f32{448, 256})
		c := v.proj * v.view * [4]f32{center.x, center.y, center.z, 1}
		ndc := c.xyz / c.w
		testing.expectf(t, abs(ndc.x) < 0.2 && abs(ndc.y) < 0.2 && ndc.z > 0 && ndc.z < 1, "view %d (%s): centre at %v", i, names[i], ndc)
	}
}
