package cpu

import "core:math"
import "core:math/rand"
import "core:testing"

@(private = "file")
rand_dir :: proc() -> [3]f64 {
	for {
		d := [3]f64{rand.float64_range(-1, 1), rand.float64_range(-1, 1), rand.float64_range(-1, 1)}
		l := math.sqrt(d.x * d.x + d.y * d.y + d.z * d.z)
		if l > 0.1 && l <= 1 do return d / l
	}
}

// dL/dbase and dL/drest against central differences of L = gcol · colour.
@(test)
sh_train_backward_is_the_gradient :: proc(t: ^testing.T) {
	rand.reset(59)
	for degree in 1 ..= 3 {
		for _ in 0 ..< 40 {
			base := [3]f64{rand.float64_range(0.3, 0.8), rand.float64_range(0.3, 0.8), rand.float64_range(0.3, 0.8)}
			rest: [SH_TRAIN_FLOATS]f64
			for &r in rest do r = rand.float64_range(-0.1, 0.1)
			d := rand_dir()
			gcol := [3]f64{rand.float64_range(-1, 1), rand.float64_range(-1, 1), rand.float64_range(-1, 1)}
			_, mask := sh_train_colour(base, rest[:], d, degree)
			gbase, grest := sh_train_backward(gcol, mask, d, degree)
			loss :: proc(base: [3]f64, rest: []f64, d: [3]f64, degree: int, gcol: [3]f64) -> f64 {
				rgb, _ := sh_train_colour(base, rest, d, degree)
				return gcol.x * rgb.x + gcol.y * rgb.y + gcol.z * rgb.z
			}
			h :: 1e-6
			for c in 0 ..< 3 {
				bp, bm := base, base
				bp[c] += h
				bm[c] -= h
				fd := (loss(bp, rest[:], d, degree, gcol) - loss(bm, rest[:], d, degree, gcol)) / (2 * h)
				testing.expectf(t, abs(fd - gbase[c]) < 1e-7, "degree %d base %d: %v against %v", degree, c, gbase[c], fd)
			}
			for j in 0 ..< SH_TRAIN_FLOATS {
				rp, rm := rest, rest
				rp[j] += h
				rm[j] -= h
				fd := (loss(base, rp[:], d, degree, gcol) - loss(base, rm[:], d, degree, gcol)) / (2 * h)
				testing.expectf(t, abs(fd - grest[j]) < 1e-7, "degree %d rest %d: %v against %v", degree, j, grest[j], fd)
				if j >= 3 * sh_train_coeffs(degree) do testing.expectf(t, grest[j] == 0, "degree %d: rest %d above the degree has a gradient", degree, j)
			}
		}
	}
}

// The basis is sh_colour's (the file reader's): the same colour from the
// same coefficients, laid out channel by channel there, coefficient by
// coefficient here.
@(test)
sh_train_colour_is_sh_colour :: proc(t: ^testing.T) {
	rand.reset(591)
	for degree in 1 ..= 3 {
		k := sh_train_coeffs(degree)
		for _ in 0 ..< 50 {
			dc := [3]f32{rand.float32_range(-1, 1), rand.float32_range(-1, 1), rand.float32_range(-1, 1)}
			file := make([]f32, 3 * k, context.temp_allocator)
			ours: [SH_TRAIN_FLOATS]f64
			for c in 0 ..< 3 do for j in 0 ..< k {
				v := rand.float32_range(-0.3, 0.3)
				file[c * k + j] = v
				ours[3 * j + c] = f64(v)
			}
			d64 := rand_dir()
			d := [3]f32{f32(d64.x), f32(d64.y), f32(d64.z)}
			want := sh_colour(degree, k, dc, file, d)
			base := [3]f64{f64(SH_C0 * dc.x + 0.5), f64(SH_C0 * dc.y + 0.5), f64(SH_C0 * dc.z + 0.5)}
			got, _ := sh_train_colour(base, ours[:], {f64(d.x), f64(d.y), f64(d.z)}, degree)
			for c in 0 ..< 3 do testing.expectf(t, abs(got[c] - f64(want[c])) < 1e-5, "degree %d: %v against sh_colour's %v", degree, got, want)
		}
	}
}

@(test)
sh_train_degree_steps_up :: proc(t: ^testing.T) {
	testing.expect(t, sh_train_degree_at(3, 1) == 0 && sh_train_degree_at(3, 1000) == 0 && sh_train_degree_at(3, 1001) == 1)
	testing.expect(t, sh_train_degree_at(3, 3001) == 3 && sh_train_degree_at(3, 30000) == 3 && sh_train_degree_at(1, 30000) == 1)
}

// Baking: with no coefficients the base colour comes back; with them, the
// mean over the cameras that see the splat.
@(test)
sh_train_bake_averages_the_cameras :: proc(t: ^testing.T) {
	cams := []Project_Camera{
		look_camera({0, 0, 10}, {0, 0, 0}, {640, 360}),
		look_camera({10, 0, 0}, {0, 0, 0}, {640, 360}),
		look_camera({0, 0, -10}, {50, 0, 0}, {640, 360}), // looks away: does not see the splat
	}
	pos := [][3]f32{{0, 0, 0}}
	base := [][3]f32{{0.5, 0.4, 0.3}}
	rest := make([]f32, SH_TRAIN_FLOATS)
	defer delete(rest)
	out := make([][3]f32, 1)
	defer delete(out)
	unseen := sh_train_bake_range(pos, base, rest, 3, cams, 0, 1, out)
	testing.expect(t, unseen == 0)
	testing.expectf(t, out[0] == base[0], "no coefficients: %v, not %v", out[0], base[0])
	for &r in rest do r = 0.05
	_ = sh_train_bake_range(pos, base, rest, 3, cams, 0, 1, out)
	want: [3]f64
	r64: [SH_TRAIN_FLOATS]f64
	for j in 0 ..< SH_TRAIN_FLOATS do r64[j] = 0.05
	for c in cams[:2] {
		rgb, _ := sh_train_colour({0.5, 0.4, 0.3}, r64[:], sh_dir({0, 0, 0}, camera_eye(c.view)), 3)
		want += rgb / 2
	}
	for c in 0 ..< 3 do testing.expectf(t, abs(f64(out[0][c]) - want[c]) < 1e-6, "bake %v, the two cameras' mean %v", out[0], want)
}

// The refine's moves: one per copy, by phase, each to a slot that now holds
// its source's record.
@(test)
mcmc_refine_records_its_moves :: proc(t: ^testing.T) {
	rand.reset(592)
	live, cap := 200, 400
	p := make([]Record, cap)
	m := make([]Record, cap)
	v := make([]Record, cap)
	defer delete(p)
	defer delete(m)
	defer delete(v)
	for i in 0 ..< live {
		p[i][R_POS] = f32(i)
		p[i][R_ROT + 3] = 1
		p[i][R_OPACITY] = -10 if i % 10 == 0 else rand.float32_range(-2, 2)
	}
	rm: Refine_Moves
	defer refine_moves_destroy(&rm)
	rng := rand.create(5)
	st := mcmc_refine(p, m, v, live, cap, rand.default_random_generator(&rng), &rm)
	testing.expectf(t, len(rm.phase[0]) == st.dead && st.dead == 20, "phase 1: %d moves, %d dead", len(rm.phase[0]), st.dead)
	testing.expectf(t, len(rm.phase[1]) == st.added && st.added > 0, "phase 2: %d moves, %d added", len(rm.phase[1]), st.added)
	for ph in rm.phase do for mv in ph {
		s, d := int(mv[0]), int(mv[1])
		testing.expectf(t, s != d && p[d] == p[s], "move %d → %d: the slot does not hold the source's record", s, d)
	}
}
