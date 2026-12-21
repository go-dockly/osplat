package cpu

// View-dependent colour (spherical harmonics, degrees 1 to 3) as 3DGS and
// Brush write and draw it, for judging a capture against photos the way its
// trainer saw it (train/photos.odin's --photo-sh). sandtable and the viewer draw
// the base colour only; this is not for drawing.
//
// A 3DGS .ply holds the higher degrees as f_rest_0 .. f_rest_{3k-1}, k = 3, 8
// or 15 coefficients a channel, channel by channel (all of red's, then
// green's, then blue's). Colour from a direction d (unit, from the camera to
// the splat, in the file's frame) is 3DGS's eval_sh + 0.5, clamped at 0.

import "base:intrinsics"
import "core:fmt"
import "core:math"
import "core:os"
import "core:strconv"
import "core:strings"

SH_C1 :: f32(0.4886025119029199)
SH_C2 := [5]f32{1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396}
SH_C3 := [7]f32{-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658, 1.445305721320277, -0.5900435899266435}

Sh_Set :: struct {
	degree: int,       // 1, 2 or 3
	coeffs: int,       // a channel's coefficients above degree 0: 3, 8 or 15
	pos:    [][3]f32,  // the file's frame (RDF), one per kept splat, in load_ply's order
	dc:     [][3]f32,
	rest:   []f32,     // coeffs * 3 a splat, as the file holds them
}

// Each f_rest_k's offset in a record, k = 0 .. count-1, from the header
// text. Brush lists them in text order (f_rest_0, f_rest_1, f_rest_10, ...):
// a value belongs to the k in its name, wherever it sits.
@(private = "package")
find_f_rest :: proc(head: []u8, data_offset: int) -> (offsets: []int, err: string) {
	text := string(head[:data_offset])
	in_vertex := false
	at := 0
	found := make([dynamic][2]int, context.temp_allocator) // k, offset
	for line in strings.split_lines(text, context.temp_allocator) {
		f := strings.fields(line, context.temp_allocator)
		if len(f) == 0 do continue
		switch f[0] {
		case "element":
			in_vertex = len(f) >= 2 && f[1] == "vertex"
		case "property":
			if !in_vertex || len(f) < 3 do continue
			size, _ := type_size(f[1])
			if strings.has_prefix(f[2], "f_rest_") {
				k, ok := strconv.parse_int(f[2][len("f_rest_"):], 10)
				if !ok || k < 0 do return nil, fmt.tprintf("property %s: not f_rest_ and a number", f[2])
				if f[1] != "float" && f[1] != "float32" do return nil, fmt.tprintf("%s is %s, not float", f[2], f[1])
				append(&found, [2]int{k, at})
			}
			at += size
		}
	}
	offsets = make([]int, len(found), context.temp_allocator)
	for &o in offsets do o = -1
	for kf in found {
		if kf[0] >= len(offsets) do return nil, fmt.tprintf("f_rest_%d among %d f_rest properties", kf[0], len(found))
		if offsets[kf[0]] >= 0 do return nil, fmt.tprintf("f_rest_%d twice", kf[0])
		offsets[kf[0]] = kf[1]
	}
	return offsets, ""
}

// The view-dependent colour of the splats load_ply keeps from path, in the
// same order (a splat it drops is dropped here by the same rule).
load_ply_sh :: proc(path: string, allocator := context.allocator) -> (s: Sh_Set, err: string) {
	f, oerr := os.open(path)
	if oerr != nil do return s, fmt.tprintf("%s: %v", path, oerr)
	defer os.close(f)
	size, _ := os.file_size(f)
	head := make([]u8, min(MAX_HEADER, int(size)), context.temp_allocator)
	if !read_full(f, head, 0) do return s, "cannot read the header"
	h, perr, detail := ply_parse_header(head)
	if perr != .None do return s, fmt.tprintf("%v %s", perr, detail)
	offs, ferr := find_f_rest(head, h.data_offset)
	if ferr != "" do return s, ferr
	count := len(offs)
	switch count {
	case 9:  s.degree = 1
	case 24: s.degree = 2
	case 45: s.degree = 3
	case 0:  return s, "no f_rest properties: the capture has base colour only"
	case:    return s, fmt.tprintf("%d f_rest properties: want 9, 24 or 45", count)
	}
	s.coeffs = count / 3

	pos := make([dynamic][3]f32, 0, h.count, allocator)
	dc := make([dynamic][3]f32, 0, h.count, allocator)
	rest := make([dynamic]f32, 0, h.count * count, allocator)
	buf := make([]u8, CHUNK_RECORDS * h.stride)
	defer delete(buf)
	for first := 0; first < h.count; first += CHUNK_RECORDS {
		n := min(CHUNK_RECORDS, h.count - first)
		chunk := buf[:n * h.stride]
		if !read_full(f, chunk, i64(h.data_offset) + i64(first) * i64(h.stride)) do return s, "truncated"
		for i in 0 ..< n {
			rec := chunk[i * h.stride:]
			raw := ply_read_record(rec, &h)
			if _, drop := pack_splat(raw); drop != .Kept do continue
			append(&pos, raw.pos)
			append(&dc, raw.dc)
			for k in 0 ..< count {
				v := f32(intrinsics.unaligned_load((^f32le)(&rec[offs[k]])))
				append(&rest, v if is_finite(v) else 0)
			}
		}
	}
	s.pos, s.dc, s.rest = pos[:], dc[:], rest[:]
	return s, ""
}

sh_destroy :: proc(s: Sh_Set, allocator := context.allocator) {
	delete(s.pos, allocator)
	delete(s.dc, allocator)
	delete(s.rest, allocator)
}

// One splat's colour seen along d (unit, camera to splat, the file's frame):
// 3DGS's eval_sh + 0.5, clamped at 0.
sh_colour :: proc(degree, coeffs: int, dc: [3]f32, rest: []f32, d: [3]f32) -> (rgb: [3]f32) {
	x, y, z := d.x, d.y, d.z
	b: [15]f32
	b[0], b[1], b[2] = -SH_C1 * y, SH_C1 * z, -SH_C1 * x
	if degree >= 2 {
		xx, yy, zz, xy, yz, xz := x * x, y * y, z * z, x * y, y * z, x * z
		b[3] = SH_C2[0] * xy
		b[4] = SH_C2[1] * yz
		b[5] = SH_C2[2] * (2 * zz - xx - yy)
		b[6] = SH_C2[3] * xz
		b[7] = SH_C2[4] * (xx - yy)
		if degree >= 3 {
			b[8] = SH_C3[0] * y * (3 * xx - yy)
			b[9] = SH_C3[1] * xy * z
			b[10] = SH_C3[2] * y * (4 * zz - xx - yy)
			b[11] = SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy)
			b[12] = SH_C3[4] * x * (4 * zz - xx - yy)
			b[13] = SH_C3[5] * z * (xx - yy)
			b[14] = SH_C3[6] * x * (xx - 3 * yy)
		}
	}
	for c in 0 ..< 3 {
		v := SH_C0 * dc[c] + 0.5
		for k in 0 ..< coeffs do v += b[k] * rest[c * coeffs + k]
		rgb[c] = max(v, 0)
	}
	return
}

// Every splat's colour from a camera at eye (the file's frame), into out.
sh_colours :: proc(s: Sh_Set, eye: [3]f32, out: [][3]f32) {
	n3 := 3 * s.coeffs
	for p, i in s.pos {
		d := p - eye
		l := math.sqrt(d.x * d.x + d.y * d.y + d.z * d.z)
		if l > 0 do d /= l
		out[i] = sh_colour(s.degree, s.coeffs, s.dc[i], s.rest[i * n3:(i + 1) * n3], d)
	}
}

// --photo-bake-sh: each splat's colour averaged over the cameras that have
// it in view (inside the frustum, between near and far; no occlusion), as a
// base colour. sandtable draws base colour only, and the higher degrees
// average to zero over the whole sphere but not over the directions a drone
// films from: dropped, they take that average with them (home's renders
// were darker than its photos). For splats lo ..< hi into out[lo:hi]; a
// splat no camera sees gets its colour from the cameras' mean position.
// Returns how many no camera saw.
sh_bake_range :: proc(s: Sh_Set, cams: []Project_Camera, lo, hi: int, out: [][3]f32) -> (unseen: int) {
	if len(cams) == 0 do return hi - lo
	eyes := make([][3]f32, len(cams), context.temp_allocator)
	mean: [3]f32
	for c, k in cams {
		// the camera's centre, RUB: −Rᵀ t; then the file's frame (RDF)
		e: [3]f32
		for j in 0 ..< 3 do for i in 0 ..< 3 do e[j] -= c.view[i, j] * c.view[i, 3]
		eyes[k] = {e.x, -e.y, -e.z}
		mean += eyes[k]
	}
	mean /= f32(len(cams))
	n3 := 3 * s.coeffs
	for i in lo ..< hi {
		p := s.pos[i]
		rub := [4]f32{p.x, -p.y, -p.z, 1}
		rest := s.rest[i * n3:(i + 1) * n3]
		sum: [3]f32
		seen := 0
		for c, k in cams {
			v := c.view * rub
			depth := -v.z
			if depth < c.near || depth > c.far do continue
			q := c.proj * v
			if q.w <= 0 || abs(q.x) > q.w || abs(q.y) > q.w do continue
			sum += sh_colour(s.degree, s.coeffs, s.dc[i], rest, unit(p - eyes[k]))
			seen += 1
		}
		if seen > 0 {
			out[i] = sum / f32(seen)
		} else {
			out[i] = sh_colour(s.degree, s.coeffs, s.dc[i], rest, unit(p - mean))
			unseen += 1
		}
	}
	return
}

@(private = "file")
unit :: proc(d: [3]f32) -> [3]f32 {
	l := math.sqrt(d.x * d.x + d.y * d.y + d.z * d.z)
	return d / l if l > 0 else d
}
