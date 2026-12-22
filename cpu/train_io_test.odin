package cpu

import "core:fmt"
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
	path := "/tmp/osplat_train_ply_round_trip.ply"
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
	testing.expect_value(t, len(views), 96)
	testing.expect_value(t, len(names), len(views))
	for v, i in views {
		testing.expect_value(t, v.screen, [2]f32{448, 256})
		c := v.proj * v.view * [4]f32{center.x, center.y, center.z, 1}
		ndc := c.xyz / c.w
		testing.expectf(t, abs(ndc.x) < 0.2 && abs(ndc.y) < 0.2 && ndc.z > 0 && ndc.z < 1, "view %d (%s): centre at %v", i, names[i], ndc)
	}
}

// 0073: a coefficient of the file's frame (RDF) times SH_RDF_TO_RUB is the
// same colour in training's (RUB): sh_colour on the file's against
// sh_train_colour on the converted, at random directions, every degree.
@(test)
train_capture_sh_frame :: proc(t: ^testing.T) {
	rng := rand.create(73)
	context.random_generator = rand.default_random_generator(&rng)
	worst: f64
	for degree in 1 ..= 3 {
		coeffs := sh_train_coeffs(degree)
		for _ in 0 ..< 200 {
			file := make([]f32, 3 * coeffs, context.temp_allocator)
			for &v in file do v = rand.float32_range(-0.3, 0.3)
			dc := [3]f32{2, 2, 2} // well above 0: no clamp
			d := [3]f32{rand.float32_range(-1, 1), rand.float32_range(-1, 1), rand.float32_range(-1, 1)}
			d /= math.sqrt(d.x * d.x + d.y * d.y + d.z * d.z)
			want := sh_colour(degree, coeffs, dc, file, d)
			rub := make([]f32, SH_TRAIN_FLOATS, context.temp_allocator)
			sh_rest_rdf_to_rub(file, coeffs, rub)
			r64 := make([]f64, SH_TRAIN_FLOATS, context.temp_allocator)
			for v, i in rub do r64[i] = f64(v)
			base: [3]f64
			for c in 0 ..< 3 do base[c] = 0.5 + SH_C0_64 * f64(dc[c])
			got, _ := sh_train_colour(base, r64, {f64(d.x), -f64(d.y), -f64(d.z)}, degree)
			for c in 0 ..< 3 do worst = max(worst, abs(got[c] - f64(want[c])))
		}
	}
	testing.expectf(t, worst < 1e-5, "RDF to RUB: worst colour %.2g off", worst)
}

// 0073: load_ply_train keeps what load_ply keeps, in its order, with the
// file's f32 values (not 8-bit colour and opacity, f16 scale and rotation,
// or the packing's scale clamp), and the SH in training's layout.
@(test)
train_capture_load :: proc(t: ^testing.T) {
	props := make([dynamic]string, context.temp_allocator)
	append(&props, "float x", "float y", "float z", "float f_dc_0", "float f_dc_1", "float f_dc_2")
	for k in 0 ..< 45 do append(&props, fmt.tprintf("float f_rest_%d", k))
	append(&props, "float opacity", "float scale_0", "float scale_1", "float scale_2", "float rot_0", "float rot_1", "float rot_2", "float rot_3")
	rec :: proc(pos: [3]f64, dc: f64, rest0: f64, opacity: f64, scale: f64) -> []f64 {
		r := make([dynamic]f64, context.temp_allocator)
		append(&r, pos[0], pos[1], pos[2], dc, dc + 0.001, dc + 0.002)
		for k in 0 ..< 45 do append(&r, rest0 + f64(k) * 0.01)
		append(&r, opacity, scale, scale, scale, 0.9, 0.1, 0.2, 0.3)
		return r[:]
	}
	records := [][]f64{
		rec({1, 2, 3}, 0.123456, 0.05, 1.234567, -2.5),
		rec({0, 0, 0}, 0, 0, -9, -2), // under 1/255: dropped
		rec({-4, 5, -6}, -0.7, -0.2, 3, -13.5), // past pack_splat's scale clamp
	}
	data := make_ply(props[:], records)
	path := fmt.tprintf("%s/osplat_test_capture.ply", os.temp_directory(context.temp_allocator) or_else "/tmp")
	testing.expect(t, os.write_entire_file(path, data) == nil)
	packed, _, perr, _ := load_ply(path, context.temp_allocator)
	c, err := load_ply_train(path, context.temp_allocator)
	testing.expect(t, perr == .None && err == "", err)
	testing.expectf(t, len(c.splats) == len(packed) && len(c.splats) == 2 && c.degree == 3 && len(c.rest) == 2 * SH_TRAIN_FLOATS, "%d splats (%d packed), degree %d", len(c.splats), len(packed), c.degree)
	s := c.splats[0]
	testing.expectf(t, abs(s.colour[0] - (0.5 + SH_C0_64 * f64(f32(0.123456)))) < 1e-12, "colour %v: the f32, not 8 bits", s.colour)
	testing.expect(t, abs(s.opacity_logit - f64(f32(1.234567))) < 1e-12)
	testing.expect(t, s.pos == {1, -2, -3})
	testing.expect(t, s.rot == {f64(f32(0.1)), -f64(f32(0.2)), -f64(f32(0.3)), f64(f32(0.9))})
	testing.expect(t, c.splats[1].log_scale[0] == -13.5) // pack_splat would hold it at -12
	// f_rest_k of channel c is file[c * 15 + k]: here 0.05 + 0.01 (c 15 + k);
	// training's rest[3 k + c] in RUB carries its sign
	for k in 0 ..< 15 do for ch in 0 ..< 3 {
		want := SH_RDF_TO_RUB[k] * f32(0.05 + 0.01 * f64(ch * 15 + k))
		testing.expectf(t, abs(c.rest[3 * k + ch] - want) < 1e-6, "rest k %d c %d: %v, want %v", k, ch, c.rest[3 * k + ch], want)
	}
	// the round trip back through the packing agrees with load_ply's
	p, _ := pack_splat(raw_from_train(s))
	testing.expect(t, p.rgba == packed[0].rgba)
}

// A capture with SH written by train_ply_* reads back as the same
// parameters and coefficients, a base colour outside [0, 1] included, at
// every degree.
@(test)
train_ply_keeps_sh :: proc(t: ^testing.T) {
	rng := rand.create(21)
	context.random_generator = rand.default_random_generator(&rng)
	path := fmt.tprintf("%s/osplat_train_ply_keeps_sh.ply", os.temp_directory(context.temp_allocator) or_else "/tmp")
	defer os.remove(path)
	for degree in 0 ..= 3 {
		splats := make([]Train_Splat, 50, context.temp_allocator)
		rest := make([]f32, 50 * SH_TRAIN_FLOATS, context.temp_allocator)
		used := 3 * sh_train_coeffs(degree)
		for &s, i in splats {
			s = {pos = {f64(i), 2, 3}, log_scale = {-3, -2, -1}, rot = {0, 0, 0, 1}, opacity_logit = 1}
			for &c in s.colour do c = rand.float64_range(-0.5, 1.5) if degree > 0 else rand.float64()
			for k in 0 ..< used do rest[i * SH_TRAIN_FLOATS + k] = f32(rand.float64_range(-1, 1))
		}
		testing.expect_value(t, write_train_ply(path, splats, rest, degree), "")
		c, err := load_ply_train(path, context.temp_allocator)
		testing.expect_value(t, err, "")
		testing.expect_value(t, c.degree, degree)
		testing.expect_value(t, len(c.splats), len(splats))
		for s, i in c.splats {
			for k in 0 ..< 3 do testing.expectf(t, abs(s.colour[k] - splats[i].colour[k]) < 1e-6, "degree %d splat %d colour %v, %v", degree, i, s.colour, splats[i].colour)
			if degree > 0 do for k in 0 ..< SH_TRAIN_FLOATS do testing.expectf(t, c.rest[i * SH_TRAIN_FLOATS + k] == rest[i * SH_TRAIN_FLOATS + k], "degree %d splat %d coefficient %d", degree, i, k)
		}
	}
}

// With free_colour a base colour outside [0, 1] stays; without, it is clamped.
@(test)
adam_free_colour :: proc(t: ^testing.T) {
	for free in ([]bool{false, true}) {
		a := adam_default(1)
		a.free_colour = free
		p, q, g, m, v: [TRAIN_PARAMS]f64
		p[11], p[12] = 1.3, -0.2
		q = p
		adam_step(a, 1, p[:], g[:], m[:], v[:])
		m, v = {}, {}
		mcmc_adam_step(a, {}, 1, 1, q[:], g[:], m[:], v[:], nil, nil)
		want := [2]f64{1.3, -0.2} if free else [2]f64{1, 0}
		testing.expectf(t, p[11] == want[0] && p[12] == want[1], "free %v: adam_step left %v", free, p[11:13])
		testing.expectf(t, q[11] == want[0] && q[12] == want[1], "free %v: mcmc_adam_step left %v", free, q[11:13])
	}
}
