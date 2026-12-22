package cpu

import "core:fmt"
import "core:math/linalg"
import "core:math/rand"
import "core:os"
import "core:testing"

// A .ply with SH through the viewer's 56 bytes: from any angle the colour is
// the file's own (cpu.sh_colour, 3DGS's formula in the file's frame), a base
// outside [0, 1] included, for the splats that --min-opacity leaves.
@(test)
viewer_sh_is_the_files :: proc(t: ^testing.T) {
	rng := rand.create(5)
	context.random_generator = rand.default_random_generator(&rng)
	path := fmt.tprintf("%s/osplat_viewer_sh.ply", os.temp_directory(context.temp_allocator) or_else "/tmp")
	defer os.remove(path)
	for degree in 1 ..= 3 {
		N :: 60
		splats := make([]Train_Splat, N, context.temp_allocator)
		rest := make([]f32, N * SH_TRAIN_FLOATS, context.temp_allocator)
		for &s, i in splats {
			s = {pos = {f64(i), 2, -3}, log_scale = {-3, -2, -1}, rot = {0, 0, 0, 1}, opacity_logit = -3.5 if i % 3 == 0 else 1}
			for &c in s.colour do c = rand.float64_range(-0.5, 1.5)
			for k in 0 ..< 3 * sh_train_coeffs(degree) do rest[i * SH_TRAIN_FLOATS + k] = f32(rand.float64_range(-0.5, 0.5))
		}
		testing.expect_value(t, write_train_ply(path, splats, rest, degree), "")
		got, deg, err := load_ply_view_sh(path, {clean = {min_opacity = 0.05}}, context.temp_allocator)
		testing.expect(t, err == "" && deg == degree && len(got) == N * 2 / 3)
		all, serr := load_ply_sh(path, context.temp_allocator)
		testing.expect_value(t, serr, "")
		k := 0
		for i in 0 ..< N do if i % 3 != 0 {
			for _ in 0 ..< 8 {
				d := linalg.normalize([3]f64{rand.float64_range(-1, 1), rand.float64_range(-1, 1), rand.float64_range(-1, 1)})
				a := splat_sh_colour(got[k], degree, d)
				n3 := 3 * all.coeffs
				b := sh_colour(degree, all.coeffs, all.dc[i], all.rest[i * n3:][:n3], {f32(d.x), f32(-d.y), f32(-d.z)})
				for c in 0 ..< 3 do testing.expectf(t, abs(a[c] - f64(b[c])) < 0.012, "degree %d splat %d channel %d: %.4f, the file %.4f", degree, i, c, a[c], b[c])
			}
			k += 1
		}
	}
}
