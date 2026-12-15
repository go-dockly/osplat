package cpu

import "core:fmt"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:testing"

@(test)
sh_colour_values :: proc(t: ^testing.T) {
	rest: [45]f32
	// no higher degrees: the base colour
	c := sh_colour(3, 15, {1, -1, 0}, rest[:], {0, 0, 1})
	testing.expect(t, abs(c[0] - (0.5 + SH_C0)) < 1e-6 && abs(c[1] - (0.5 - SH_C0)) < 1e-6 && abs(c[2] - 0.5) < 1e-6)
	// degree 1, red's first coefficient (-C1 y), looking along +y
	rest[0] = 1
	c = sh_colour(3, 15, {}, rest[:], {0, 1, 0})
	testing.expect(t, abs(c[0] - (0.5 - SH_C1)) < 1e-6 && c[1] == 0.5 && c[2] == 0.5)
	// green's 6th (degree 2, C2[2] (2 z² - x² - y²)), looking along +z: blue untouched
	rest = {}
	rest[15 + 5] = 1
	c = sh_colour(3, 15, {}, rest[:], {0, 0, 1})
	testing.expect(t, abs(c[1] - (0.5 + 2 * SH_C2[2])) < 1e-6 && c[0] == 0.5 && c[2] == 0.5)
	// blue's last (degree 3, C3[6] x (x² - 3 y²), C3[6] < 0): along -x it adds
	// 0.59; along +x it takes 0.59 off 0.5 and clamps at 0
	rest = {}
	rest[30 + 14] = 1
	c = sh_colour(3, 15, {}, rest[:], {-1, 0, 0})
	testing.expect(t, abs(c[2] - (0.5 - SH_C3[6])) < 1e-6)
	c = sh_colour(3, 15, {}, rest[:], {1, 0, 0})
	testing.expect(t, c[2] == 0 && c[0] == 0.5)
	// degree 1 file (3 a channel): only the first three bases
	r1 := [9]f32{0, 0, 1, 0, 0, 0, 0, 0, 0}
	c = sh_colour(1, 3, {}, r1[:], {-1, 0, 0})
	testing.expect(t, abs(c[0] - (0.5 + SH_C1)) < 1e-6)
}

// Brush's layout (59 properties: no normals) and order (f_rest_ in text
// order: 0, 1, 10, 11, ...); the second record is transparent and dropped,
// so the third's f_rest must come out second.
@(test)
sh_load_aligned :: proc(t: ^testing.T) {
	names := make([dynamic]string, context.temp_allocator)
	for n in ([]string{"x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"}) do append(&names, n)
	rest_names := make([dynamic]string, context.temp_allocator)
	for k in 0 ..< 45 do append(&rest_names, fmt.tprintf("f_rest_%d", k))
	slice.sort(rest_names[:]) // f_rest_0, f_rest_1, f_rest_10, ...
	testing.expect_value(t, rest_names[2], "f_rest_10")
	for n in rest_names do append(&names, n)
	for n in ([]string{"opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"}) do append(&names, n)
	testing.expect_value(t, len(names), 59)
	head := "ply\nformat binary_little_endian 1.0\nelement vertex 4\n"
	for n in names do head = fmt.tprintf("%sproperty float %s\n", head, n)
	head = fmt.tprintf("%send_header\n", head)
	data := make([dynamic]u8, context.temp_allocator)
	append(&data, ..transmute([]u8)head)
	for r in 0 ..< 4 {
		rec: [59]f32
		rec[0], rec[1], rec[2] = f32(r), -f32(r), 2
		// each f_rest_k holds 100 r + k, wherever the header puts it
		for n, j in rest_names {
			k, _ := strconv.parse_int(n[len("f_rest_"):])
			rec[6 + j] = f32(100 * r + k)
		}
		rec[51] = -10 if r == 1 else 2  // opacity: record 1 transparent
		rec[55] = 1                     // rot_0, w
		bytes := transmute([59 * 4]u8)rec
		append(&data, ..bytes[:])
	}
	path := fmt.tprintf("%s/owgpu_sh_test.ply", os.temp_directory(context.temp_allocator) or_else "/tmp")
	testing.expect(t, os.write_entire_file(path, data[:]) == nil)
	defer os.remove(path)

	s, err := load_ply_sh(path)
	defer sh_destroy(s)
	testing.expect(t, err == "", err)
	testing.expect_value(t, s.degree, 3)
	testing.expect_value(t, len(s.pos), 3)
	testing.expect_value(t, s.rest[45 * 1 + 0], 200)
	testing.expect_value(t, s.rest[45 * 1 + 44], 244)
	testing.expect_value(t, s.rest[45 * 2 + 0], 300)
	for k in 0 ..< 45 do testing.expect_value(t, s.rest[45 * 1 + k], f32(200 + k))
	splats, _, lerr, _ := load_ply(path)
	defer delete(splats)
	testing.expect(t, lerr == .None && len(splats) == 3)
	for p, i in splats do testing.expect(t, p.pos.x == s.pos[i].x && p.pos.y == -s.pos[i].y, "the same splats in the same order")
}
