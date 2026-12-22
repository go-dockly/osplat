package cpu

// View-dependent colour for the viewer: what a splat with SH needs beside its
// Packed_Splat, 56 bytes. The base colour is here too, as an f16 a channel:
// under SH it may lie outside [0, 1] (the bands bring it back), which the 8
// bits of Packed_Splat.rgba cannot hold. The 45 coefficients are signed bytes
// over the splat's own largest, training's layout and frame (rest[3 k + c],
// RUB: sh_train.odin), so an error is at most 1/254 of that.
//
// colour(d) = max(base + sum_k basis_k(d) rest_k, 0), d from the camera to the
// splat, as training and Brush draw it; the picture then clips at 1.

import "base:intrinsics"
import "core:fmt"
import "core:math/linalg"
import "core:os"

Splat_Sh :: struct {
	base:  [3]f16,
	scale: f16,    // the largest coefficient's size
	rest:  [48]i8, // 45 used
}
#assert(size_of(Splat_Sh) == 56)

// base in RGB (0.5 + SH_C0 dc), rest in training's layout and frame
pack_splat_sh :: proc(base: [3]f32, rest: []f32) -> (s: Splat_Sh) {
	for c in 0 ..< 3 do s.base[c] = f16(clamp(base[c], -1000, 1000))
	big: f32
	for v in rest do big = max(big, abs(v))
	s.scale = f16(min(big, 60000))
	m := f32(s.scale)
	if m <= 0 do return
	for v, j in rest {
		q := clamp(v / m, -1, 1) * 127
		s.rest[j] = i8(q + 0.5 if q >= 0 else q - 0.5)
	}
	return
}

// The reference of the project pass's colour (render/project.odin).
splat_sh_colour :: proc(s: Splat_Sh, degree: int, d: [3]f64) -> (rgb: [3]f64) {
	b := sh_basis64(d, degree)
	for c in 0 ..< 3 {
		v := f64(s.base[c])
		for k in 0 ..< sh_train_coeffs(degree) do v += b[k] * f64(s.rest[3 * k + c]) / 127 * f64(s.scale)
		rgb[c] = max(v, 0)
	}
	return
}

splat_sh_seen :: proc(s: Splat_Sh, degree: int, pos: [3]f32, eye: [3]f64) -> [3]f64 {
	d := [3]f64{f64(pos.x), f64(pos.y), f64(pos.z)} - eye
	return splat_sh_colour(s, degree, linalg.normalize0(d))
}

// The SH of the splats the viewer shows of a .ply: those load_ply keeps and
// then the filter (what load_source pruned), in their order. degree 0 and no
// error: the file has none.
load_ply_view_sh :: proc(path: string, filter: Export_Filter, allocator := context.allocator) -> (out: []Splat_Sh, degree: int, err: string) {
	f, oerr := os.open(path)
	if oerr != nil do return nil, 0, fmt.tprintf("%v", oerr)
	defer os.close(f)
	size, _ := os.file_size(f)
	head := make([]u8, min(MAX_HEADER, int(size)), context.temp_allocator)
	if !read_full(f, head, 0) do return nil, 0, "cannot read the header"
	h, perr, detail := ply_parse_header(head)
	if perr != .None do return nil, 0, fmt.tprintf("%v %s", perr, detail)
	offs, ferr := find_f_rest(head, h.data_offset)
	if ferr != "" do return nil, 0, ferr
	switch len(offs) {
	case 0:  return nil, 0, ""
	case 9:  degree = 1
	case 24: degree = 2
	case 45: degree = 3
	case:    return nil, 0, fmt.tprintf("%d f_rest properties: want 9, 24 or 45", len(offs))
	}
	coeffs := len(offs) / 3
	all := make([]Splat_Sh, h.count, allocator)
	packed := make([]Packed_Splat, h.count)
	defer delete(packed)
	loaded := make([]bool, h.count)
	defer delete(loaded)
	buf := make([]u8, CHUNK_RECORDS * h.stride)
	defer delete(buf)
	file, rest: [SH_TRAIN_FLOATS]f32
	for first := 0; first < h.count; first += CHUNK_RECORDS {
		n := min(CHUNK_RECORDS, h.count - first)
		chunk := buf[:n * h.stride]
		if !read_full(f, chunk, i64(h.data_offset) + i64(first) * i64(h.stride)) {
			delete(all, allocator)
			return nil, 0, "truncated"
		}
		for i in 0 ..< n {
			rec := chunk[i * h.stride:]
			raw := ply_read_record(rec, &h)
			p, drop := pack_splat(raw)
			packed[first + i], loaded[first + i] = p, drop == .Kept
			if drop != .Kept do continue
			for o, k in offs {
				v := f32(intrinsics.unaligned_load((^f32le)(&rec[o])))
				file[k] = v if is_finite(v) else 0
			}
			sh_rest_rdf_to_rub(file[:], coeffs, rest[:])
			all[first + i] = pack_splat_sh(0.5 + SH_C0 * raw.dc, rest[:])
		}
	}
	return all[:sh_select(all, packed, loaded, filter)], degree, ""
}

// Compacts all to what the viewer shows; how many.
sh_select :: proc(all: []Splat_Sh, packed: []Packed_Splat, loaded: []bool, filter: Export_Filter) -> (n: int) {
	keep := export_select(packed, loaded, filter)
	defer delete(keep)
	for k, i in keep do if k {
		all[n] = all[i]
		n += 1
	}
	return
}
