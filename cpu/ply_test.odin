package cpu

import "core:fmt"
import "core:math"
import "core:math/linalg"
import "core:math/rand"
import "core:os"
import "core:strings"
import "core:testing"

// A synthetic .ply: `props` in file order ("float x", "uchar red", ...), one
// value per property per record, written as the property's type.
@(private)
make_ply :: proc(props: []string, records: [][]f64, extra_header := "", allocator := context.temp_allocator) -> []u8 {
	b := strings.builder_make(allocator)
	fmt.sbprintf(&b, "ply\nformat binary_little_endian 1.0\ncomment synthetic\n%selement vertex %d\n", extra_header, len(records))
	for p in props do fmt.sbprintf(&b, "property %s\n", p)
	strings.write_string(&b, "end_header\n")
	for rec in records {
		for p, i in props {
			t := p[:strings.index_byte(p, ' ')]
			switch t {
			case "float":
				v := f32le(rec[i])
				bytes := transmute([4]u8)v
				strings.write_bytes(&b, bytes[:])
			case "double":
				v := f64le(rec[i])
				bytes := transmute([8]u8)v
				strings.write_bytes(&b, bytes[:])
			case "uchar":
				strings.write_byte(&b, u8(rec[i]))
			}
		}
	}
	return b.buf[:]
}

BRUSH_PROPS := []string{
	"float x", "float y", "float z", "float nx", "float ny", "float nz",
	"float f_dc_0", "float f_dc_1", "float f_dc_2",
	"float f_rest_0", "float f_rest_1",
	"float opacity", "float scale_0", "float scale_1", "float scale_2",
	"float rot_0", "float rot_1", "float rot_2", "float rot_3",
}

// x y z, n, dc, rest, opacity, scale, rot(w x y z)
@(private = "file")
brush_record :: proc(pos: [3]f64, dc: [3]f64, opacity: f64, scale: [3]f64, rot: [4]f64) -> []f64 {
	r := make([]f64, len(BRUSH_PROPS), context.temp_allocator)
	vals := [?]f64{
		pos[0], pos[1], pos[2], 0, 0, 0,
		dc[0], dc[1], dc[2], 9, 9,
		opacity, scale[0], scale[1], scale[2],
		rot[0], rot[1], rot[2], rot[3],
	}
	copy(r, vals[:])
	return r
}

@(private = "file")
write_temp :: proc(t: ^testing.T, name: string, data: []u8) -> string {
	path := fmt.tprintf("%s/osplat_test_%s.ply", os.temp_directory(context.temp_allocator) or_else "/tmp", name)
	testing.expect(t, os.write_entire_file(path, data) == nil, "write temp file")
	return path
}

@(test)
header_brush_layout :: proc(t: ^testing.T) {
	data := make_ply(BRUSH_PROPS, {brush_record({1, 2, 3}, {0, 0, 0}, 0, {0, 0, 0}, {1, 0, 0, 0})})
	h, err, _ := ply_parse_header(data)
	testing.expect_value(t, err, Ply_Error.None)
	testing.expect_value(t, h.count, 1)
	testing.expect_value(t, h.stride, len(BRUSH_PROPS) * 4)
	testing.expect_value(t, h.properties, len(BRUSH_PROPS))
	testing.expect_value(t, h.offset[.X], 0)
	testing.expect_value(t, h.offset[.DC0], 6 * 4)
	testing.expect_value(t, h.offset[.Opacity], 11 * 4)
	testing.expect_value(t, h.offset[.Rot3], 18 * 4)
	testing.expect_value(t, h.data_offset, len(data) - h.stride)
}

// The header decides where each field is; a file with a different order and
// non-float extras must read the same values.
@(test)
header_any_order_and_extras :: proc(t: ^testing.T) {
	props := []string{
		"uchar red", "float rot_3", "float scale_2", "float opacity", "double extra",
		"float z", "float y", "float x", "float rot_0", "float rot_1", "float rot_2",
		"float f_dc_2", "float f_dc_1", "float f_dc_0", "float scale_0", "float scale_1",
	}
	rec := []f64{200, 0.4, -1, 2, 123.5, 3, 2, 1, 0.1, 0.2, 0.3, -0.5, 0, 0.5, -2, -3}
	data := make_ply(props, {rec}, extra_header = "obj_info anything\n")
	h, err, _ := ply_parse_header(data)
	testing.expect_value(t, err, Ply_Error.None)
	testing.expect_value(t, h.stride, 1 + 14 * 4 + 8) // uchar, 14 floats, a double
	r := ply_read_record(data[h.data_offset:], &h)
	testing.expect_value(t, r.pos, [3]f32{1, 2, 3})
	testing.expect_value(t, r.dc, [3]f32{0.5, 0, -0.5})
	testing.expect_value(t, r.opacity, f32(2))
	testing.expect_value(t, r.scale, [3]f32{-2, -3, -1})
	testing.expect_value(t, r.rot, [4]f32{0.1, 0.2, 0.3, 0.4})
}

// splat-transform's opacity: the value itself, above 1 for a merged splat, & it
// wins over a logit wherever the two stand.
@(test)
opacity_linear :: proc(t: ^testing.T) {
	rest := []string{"float x", "float y", "float z", "float rot_0", "float rot_1", "float rot_2", "float rot_3", "float scale_0", "float scale_1", "float scale_2"}
	dc := []string{"float f_dc_0", "float f_dc_1", "float f_dc_2"}
	Case :: struct {
		o:     f64,
		alpha: u32, // 0: dropped as transparent
	}
	for before in 0 ..< 3 { // 0: no logit in the file, 1: before it, 2: after it
		props := make([dynamic]string, context.temp_allocator)
		append(&props, ..rest)
		if before == 1 do append(&props, "float opacity")
		append(&props, "float opacity_linear")
		if before == 2 do append(&props, "float opacity")
		append(&props, ..dc)
		for c in ([]Case{{0.5, 128}, {0.05, 13}, {0.9, 230}, {1, 255}, {1.5, 255}, {0, 0}, {0.001, 0}}) {
			rec := make([dynamic]f64, context.temp_allocator)
			append(&rec, 1, 2, 3, 1, 0, 0, 0, -3, -3, -3)
			if before == 1 do append(&rec, -1)
			append(&rec, c.o)
			if before == 2 do append(&rec, -1)
			append(&rec, 0, 0, 0)
			data := make_ply(props[:], {rec[:]})
			h, err, detail := ply_parse_header(data)
			testing.expectf(t, err == .None, "%v %s", err, detail)
			p, drop := pack_splat(ply_read_record(data[h.data_offset:], &h))
			testing.expectf(t, (drop == .Transparent) == (c.alpha == 0) && p.rgba >> 24 == c.alpha, "%v, layout %d: alpha %d, %v", c, before, p.rgba >> 24, drop)
		}
	}
	text := "ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty uchar opacity_linear\nend_header\n"
	_, err, _ := ply_parse_header(transmute([]u8)text)
	testing.expect_value(t, err, Ply_Error.Field_Not_Float)
}

@(test)
header_errors :: proc(t: ^testing.T) {
	Case :: struct {
		text: string,
		want: Ply_Error,
	}
	ok_props := "property float x\nproperty float y\nproperty float z\nproperty float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\nproperty float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\nproperty float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
	cases := []Case{
		{"PLY\n", .Not_Ply},
		{"ply\nformat binary_little_endian 1.0\nelement vertex 1\n", .No_Header_End},
		{fmt.tprintf("ply\nformat ascii 1.0\nelement vertex 1\n%send_header\n", ok_props), .Not_Binary_Little_Endian},
		{fmt.tprintf("ply\nformat binary_big_endian 1.0\nelement vertex 1\n%send_header\n", ok_props), .Not_Binary_Little_Endian},
		{fmt.tprintf("ply\nformat binary_little_endian 1.0\nelement camera 1\nproperty float a\nelement vertex 1\n%send_header\n", ok_props), .Element_Before_Vertex},
		{"ply\nformat binary_little_endian 1.0\nend_header\n", .No_Vertex_Element},
		{fmt.tprintf("ply\nformat binary_little_endian 1.0\nelement vertex 1\n%sproperty list uchar int idx\nend_header\n", ok_props), .List_Property},
		{fmt.tprintf("ply\nformat binary_little_endian 1.0\nelement vertex 1\n%sproperty quaternion q\nend_header\n", ok_props), .Unknown_Type},
		{fmt.tprintf("ply\nformat binary_little_endian 1.0\nelement vertex 1\n%sproperty float x\nend_header\n", ok_props), .Duplicate_Field},
		{fmt.tprintf("ply\nformat binary_little_endian 1.0\nelement vertex 1\n%send_header\n", ok_props[len("property float x\n"):]), .Missing_Field},
		{fmt.tprintf("ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty double x\n%send_header\n", ok_props[len("property float x\n"):]), .Field_Not_Float},
		{"ply\nformat binary_little_endian 1.0\nelement vertex -3\nend_header\n", .Bad_Header_Line},
	}
	for c, i in cases {
		_, err, _ := ply_parse_header(transmute([]u8)c.text)
		testing.expectf(t, err == c.want, "case %d: got %v, want %v", i, err, c.want)
	}
	// an empty element after the vertices, as some exporters add, is fine
	text := fmt.tprintf("ply\r\nformat binary_little_endian 1.0\r\nelement vertex 0\r\n%selement face 0\r\nproperty list uchar int vertex_indices\r\nend_header\r\n", ok_props)
	h, err, _ := ply_parse_header(transmute([]u8)text)
	testing.expect_value(t, err, Ply_Error.None)
	testing.expect_value(t, h.data_offset, len(text))
}

// Values through the whole conversion: colour, opacity, scale, frame flip.
@(test)
pack_values :: proc(t: ^testing.T) {
	r := Raw_Splat{
		pos = {1, 2, 3},
		dc = {0, 1, -10},
		opacity = 0, // sigmoid 0.5
		scale = {0, math.ln(f32(0.25)), 20}, // 1, 0.25, clamped to exp(8)
		rot = {2, 0, 0, 0}, // identity, not normalised
	}
	p, drop := pack_splat(r)
	testing.expect_value(t, drop, Drop.Kept)
	testing.expect_value(t, p.pos, [3]f32{1, -2, -3})
	c := unpack_color(p)
	testing.expect_value(t, c[0], f32(128) / 255) // 0.5 -> 127.5 rounds to 128
	testing.expect_value(t, c[1], f32(to_u8(0.5 + SH_C0)) / 255)
	testing.expect_value(t, c[2], 0)          // clamped
	testing.expect_value(t, c[3], f32(128) / 255)
	testing.expect_value(t, p.scale[0], f16(1))
	testing.expect_value(t, p.scale[1], f16(0.25))
	testing.expect(t, abs(f32(p.scale[2]) - math.exp(f32(8))) < 2, "scale clamped at exp(8)")
	testing.expect_value(t, p.rot, [4]f16{0, 0, 0, 1})

	_, drop = pack_splat({opacity = -6, rot = {1, 0, 0, 0}}) // alpha 0.0025 < 1/255
	testing.expect_value(t, drop, Drop.Transparent)
	_, drop = pack_splat({pos = {math.nan_f32(), 0, 0}, rot = {1, 0, 0, 0}})
	testing.expect_value(t, drop, Drop.Not_Finite)
	_, drop = pack_splat({scale = {0, math.inf_f32(1), 0}, rot = {1, 0, 0, 0}})
	testing.expect_value(t, drop, Drop.Not_Finite)
	// an infinite logit is an opacity: 1 kept (a .spz alpha of 255 decodes so), 0 transparent
	p, drop = pack_splat({opacity = math.inf_f32(1), rot = {1, 0, 0, 0}})
	testing.expect_value(t, drop, Drop.Kept)
	testing.expect_value(t, unpack_color(p)[3], 1)
	_, drop = pack_splat({opacity = math.inf_f32(-1), rot = {1, 0, 0, 0}})
	testing.expect_value(t, drop, Drop.Transparent)
	_, drop = pack_splat({opacity = math.nan_f32(), rot = {1, 0, 0, 0}})
	testing.expect_value(t, drop, Drop.Not_Finite)
	p, drop = pack_splat({rot = {0, 0, 0, 0}})
	testing.expect_value(t, drop, Drop.Kept)
	testing.expect_value(t, p.rot, [4]f16{0, 0, 0, 1}) // a zero quaternion becomes identity
}

// The frame change as geometry: points on a splat's ellipsoid, flipped into
// RUB, must lie on the ellipsoid of the packed splat. Equivalently its
// covariance must be C Σ C with C = diag(1, -1, -1).
@(test)
pack_rotation_follows_frame :: proc(t: ^testing.T) {
	rng := rand.create(42)
	context.random_generator = rand.default_random_generator(&rng)
	C := matrix[3, 3]f32{1, 0, 0, 0, -1, 0, 0, 0, -1}
	for _ in 0 ..< 200 {
		r := Raw_Splat{
			opacity = 3,
			scale = {rand.float32_range(-4, 1), rand.float32_range(-4, 1), rand.float32_range(-4, 1)},
			rot = {rand.float32_range(-2, 2), rand.float32_range(-2, 2), rand.float32_range(-2, 2), rand.float32_range(-2, 2)},
		}
		// Σ in the file's frame, from the raw quaternion in full precision
		w, x, y, z := r.rot[0], r.rot[1], r.rot[2], r.rot[3]
		n := math.sqrt(w * w + x * x + y * y + z * z)
		R := quat_mat(x / n, y / n, z / n, w / n)
		S := matrix[3, 3]f32{math.exp(r.scale[0]), 0, 0, 0, math.exp(r.scale[1]), 0, 0, 0, math.exp(r.scale[2])}
		M := R * S
		want := C * (M * linalg.transpose(M)) * C

		p, _ := pack_splat(r)
		got := covariance(p)
		big := max(math.exp(r.scale[0]), math.exp(r.scale[1]), math.exp(r.scale[2]))
		for i in 0 ..< 3 do for j in 0 ..< 3 {
			// f16 rotation and scale: ~1e-3 relative to the largest axis squared
			testing.expectf(t, abs(got[i, j] - want[i, j]) <= 4e-3 * big * big, "Σ[%d,%d] %v vs %v", i, j, got[i, j], want[i, j])
		}
		qn := f32(p.rot[0]) * f32(p.rot[0]) + f32(p.rot[1]) * f32(p.rot[1]) + f32(p.rot[2]) * f32(p.rot[2]) + f32(p.rot[3]) * f32(p.rot[3])
		testing.expect(t, abs(qn - 1) < 2e-3, "unit quaternion")
	}
}

// End to end through a file: drops counted, order kept, bounds from the kept.
@(test)
load_file :: proc(t: ^testing.T) {
	recs := make([dynamic][]f64, context.temp_allocator)
	N :: 200_000 // more than CHUNK_RECORDS, so chunk boundaries are crossed
	for i in 0 ..< N {
		op := 2.0
		if i % 10 == 3 do op = -8 // transparent
		pos := [3]f64{f64(i % 100) * 0.1, -f64(i / 100 % 50) * 0.1, 1}
		if i == 77 do pos.x = math.inf_f64(1)
		append(&recs, brush_record(pos, {0, 0, 0}, op, {-3, -3, -3}, {1, 0, 0, 0}))
	}
	path := write_temp(t, "load", make_ply(BRUSH_PROPS, recs[:]))
	defer os.remove(path)

	splats, info, err, detail := load_ply(path)
	defer delete(splats)
	testing.expectf(t, err == .None, "load: %v %s", err, detail)
	testing.expect_value(t, info.header.count, N)
	testing.expect_value(t, info.dropped[.Transparent], N / 10)
	testing.expect_value(t, info.dropped[.Not_Finite], 1)
	testing.expect_value(t, info.kept, N - N / 10 - 1)
	testing.expect_value(t, len(splats), info.kept)
	// record 0 first, record 1 next; y flipped, z flipped
	testing.expect_value(t, splats[0].pos, [3]f32{0, 0, -1})
	testing.expect_value(t, splats[1].pos, [3]f32{0.1, 0, -1})
	testing.expect(t, abs(info.center.x - 4.95) < 0.2 && abs(info.center.y - 2.45) < 0.2, "centre")
	testing.expect(t, info.extent > 9 && info.extent < 10.5, "extent")

	// cut the file short: the header promises more than is there
	data, _ := os.read_entire_file(path, context.temp_allocator)
	short := write_temp(t, "short", data[:len(data) - 10])
	defer os.remove(short)
	_, _, err, _ = load_ply(short)
	testing.expect_value(t, err, Ply_Error.Truncated)

	_, _, err, _ = load_ply("/nonexistent/osplat.ply")
	testing.expect_value(t, err, Ply_Error.Io)
}
