package spz

import "core:fmt"
import "core:math"
import "core:math/linalg"
import "core:os"
import "core:math/rand"
import "core:strings"
import "core:testing"

import ospz "../../ospz"

import "../cpu"

// A .ply in Brush's layout with n random splats: positions over 20 m,
// random rotations, scales stretched up to 30 times, opacities from faint
// to solid.
@(private = "file")
random_ply :: proc(n: int) -> []u8 {
	props := []string{
		"x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
		"scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
	}
	b := strings.builder_make(context.temp_allocator)
	strings.write_string(&b, "ply\nformat binary_little_endian 1.0\n")
	strings.write_string(&b, "element vertex ")
	strings.write_int(&b, n)
	strings.write_byte(&b, '\n')
	for p in props {
		strings.write_string(&b, "property float ")
		strings.write_string(&b, p)
		strings.write_byte(&b, '\n')
	}
	strings.write_string(&b, "end_header\n")
	r := rand.create(7)
	g := rand.default_random_generator(&r)
	u :: proc(g: rand.Generator, lo, hi: f32) -> f32 {return lo + (hi - lo) * rand.float32(g)}
	for _ in 0 ..< n {
		v := [14]f32{
			u(g, -10, 10), u(g, -10, 10), u(g, -10, 10),
			u(g, -1.5, 1.5), u(g, -1.5, 1.5), u(g, -1.5, 1.5),
			u(g, -4, 6), // sigmoid: 0.018 to 0.998
			u(g, -6, -1), u(g, -6, -2.5), u(g, -6, -3),
			u(g, -1, 1), u(g, -1, 1), u(g, -1, 1), u(g, -1, 1),
		}
		for x in v {
			le := f32le(x)
			bytes := transmute([4]u8)le
			strings.write_bytes(&b, bytes[:])
		}
	}
	return b.buf[:]
}

// The .ply loaded as osplat loads it (cpu), and the .spz ospz makes of it the
// way its cli does (load to RUB, save from RUB) loaded through load_spz_bytes:
// the same splats, to SPZ's quantisation. A wrong axis, sign or quaternion
// order would be off by metres or turn the covariance; quantisation is
// 1/4096 m in position, 1/16 in log scale, 8 bits in colour and opacity,
// about a degree in rotation.
@(test)
spz_loads_as_its_ply :: proc(t: ^testing.T) {
	N :: 2000
	ply := random_ply(N)

	// osplat's own .ply path
	h, perr, _ := cpu.ply_parse_header(ply)
	testing.expect_value(t, perr, cpu.Ply_Error.None)
	want := make([dynamic]cpu.Packed_Splat, context.temp_allocator)
	for i in 0 ..< h.count {
		p, drop := cpu.pack_splat(cpu.ply_read_record(ply[h.data_offset + i * h.stride:], &h))
		if drop == .Kept do append(&want, p)
	}

	// the .spz, as ospz's cli writes it
	cloud, lerr := ospz.load_splat_from_ply_bytes(ply, {to = .RUB})
	testing.expect_value(t, lerr, ospz.Spz_Error.None)
	defer ospz.release_gaussian_cloud(&cloud)
	data, serr := ospz.save_spz_to_bytes(&cloud, {from = .RUB})
	testing.expect_value(t, serr, ospz.Spz_Error.None)
	defer delete(data)
	testing.expect(t, !is_ply(data) && is_ply(ply))

	got, info, err := load_spz_bytes(data)
	defer delete(got)
	testing.expectf(t, err == "", "load: %s", err)
	testing.expect_value(t, info.points, N)
	testing.expect_value(t, info.version, u32(ospz.LATEST_SPZ_HEADER_VERSION))
	// opacity is 8 bits in SPZ: a splat right at 1/255 may fall either side
	testing.expectf(t, abs(len(got) - len(want)) <= 2, "kept %d against the .ply's %d", len(got), len(want))
	if abs(len(got) - len(want)) > 0 do return // compared by index below

	worst_pos, worst_cov, worst_col: f32
	for i in 0 ..< len(want) {
		a, b := want[i], got[i]
		worst_pos = max(worst_pos, linalg.length(a.pos - b.pos))
		ca, cb := cpu.covariance(a), cpu.covariance(b)
		scale := max(abs(ca[0, 0]), abs(ca[1, 1]), abs(ca[2, 2]))
		for r in 0 ..< 3 do for c in 0 ..< 3 do worst_cov = max(worst_cov, abs(ca[r, c] - cb[r, c]) / scale)
		ka, kb := cpu.unpack_color(a), cpu.unpack_color(b)
		for k in 0 ..< 4 do worst_col = max(worst_col, abs(ka[k] - kb[k]))
	}
	testing.expectf(t, worst_pos < 5e-4, "position off by %v m", worst_pos)
	testing.expectf(t, worst_cov < 0.2, "covariance off by %v of its largest axis", worst_cov)
	testing.expectf(t, worst_col < 4.0 / 255, "colour or opacity off by %v", worst_col * 255)
	_ = math.PI
}

// The cut of a .spz loads as exactly the splats of the whole .spz that the
// cut keeps; and ply_to_spz writes what ospz's cli would.
@(test)
spz_cut_and_convert :: proc(t: ^testing.T) {
	dir := os.temp_directory(context.temp_allocator) or_else "/tmp"
	ply_path := fmt.tprintf("%s/osplat_spz_test.ply", dir)
	spz_path := fmt.tprintf("%s/osplat_spz_test.spz", dir)
	cut_path := fmt.tprintf("%s/osplat_spz_test_cut.spz", dir)
	defer os.remove(ply_path)
	defer os.remove(spz_path)
	defer os.remove(cut_path)
	testing.expect(t, os.write_entire_file(ply_path, random_ply(3000)) == nil)

	n, err := ply_to_spz(ply_path, spz_path)
	testing.expectf(t, err == "" && n == 3000, "ply_to_spz: %s %d", err, n)

	cut := cpu.Cut{kind = .Ellipse, centre = {1, -2}, half = {6, 4}, angle = 30, heights = true, bottom = -5, top = 4, contain = true}
	kept, total, cerr := export_spz(spz_path, cut_path, {cut = cut})
	testing.expectf(t, cerr == "" && total == 3000 && kept > 100 && kept < 1500, "export_spz: %s kept %d of %d", cerr, kept, total)

	whole, _, e1 := load_spz(spz_path)
	defer delete(whole)
	part, info, e2 := load_spz(cut_path)
	defer delete(part)
	testing.expect(t, e1 == "" && e2 == "")
	want := make([dynamic]cpu.Packed_Splat, context.temp_allocator)
	for s in whole do if cpu.inside_cut_splat(cut, s) do append(&want, s)
	testing.expectf(t, len(part) == len(want) && info.points == kept, "cut %d, the whole file's inside %d", len(part), len(want))
	if len(part) != len(want) do return
	worst: f32
	for i in 0 ..< len(want) do worst = max(worst, linalg.length(part[i].pos - want[i].pos))
	testing.expectf(t, worst < 5e-4, "same splats, in order: %v m", worst)
	testing.expect_value(t, info.sh_degree, i32(0)) // random_ply has no SH: none invented
}

// --keep exported from a .spz: it loads back as exactly the splats the
// viewer keeps of the .spz (load, keep_most), in order.
@(test)
spz_export_keeps_the_share :: proc(t: ^testing.T) {
	dir := os.temp_directory(context.temp_allocator) or_else "/tmp"
	ply_path := fmt.tprintf("%s/osplat_spz_keep.ply", dir)
	spz_path := fmt.tprintf("%s/osplat_spz_keep.spz", dir)
	out_path := fmt.tprintf("%s/osplat_spz_keep_out.spz", dir)
	defer os.remove(ply_path)
	defer os.remove(spz_path)
	defer os.remove(out_path)
	testing.expect(t, os.write_entire_file(ply_path, random_ply(2000)) == nil)
	_, err := ply_to_spz(ply_path, spz_path)
	testing.expect_value(t, err, "")

	kept, total, kerr := export_spz(spz_path, out_path, {keep = 0.4})
	testing.expectf(t, kerr == "" && total == 2000 && kept == 800, "export_spz: %s kept %d of %d", kerr, kept, total)
	whole, _, e1 := load_spz(spz_path)
	defer delete(whole)
	want, _ := cpu.keep_most(whole, 0.4)
	part, _, e2 := load_spz(out_path)
	defer delete(part)
	testing.expect(t, e1 == "" && e2 == "")
	testing.expectf(t, len(part) == len(want), "exported %d, the viewer keeps %d", len(part), len(want))
	if len(part) != len(want) do return
	worst: f32
	for i in 0 ..< len(want) do worst = max(worst, linalg.length(part[i].pos - want[i].pos))
	testing.expectf(t, worst < 5e-4, "same splats, in order: %v m", worst)
}
