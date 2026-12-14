package cpu

// Export of the cut (X in the viewer, --export): the source .ply again, with
// only the records the viewer keeps under the cut, byte for byte. Every
// property survives (all of Brush's 59: spherical harmonics, normals, what
// the viewer never reads), so the file is the capture, cut, not the
// viewer's 32-byte copy of it. A record is kept when the loader keeps it
// (pack_splat: finite, not transparent) and the cut keeps that packed splat
// (inside_cut_splat): the same test as --cut, in the same frame.
//
// Two passes over the source: one to count what is kept (the header comes
// first and gives the count), one to copy. Elements after the vertices
// (none in Brush's or gsplat's files) are refused rather than dropped.
//
// .spz: ospz converts the .ply (its cli: from=X.ply to=X.spz), with the SH
// it can store.

import "core:fmt"
import "core:os"
import "core:strings"
import "core:time"

Export_Info :: struct {
	total:   int, // records in the source
	kept:    int,
	bytes:   i64, // written
	seconds: f64,
}

export_cut_ply :: proc(src, dst: string, cuts: ..Cut) -> (info: Export_Info, err: string) {
	t0 := time.tick_now()
	f, oerr := os.open(src)
	if oerr != nil do return info, fmt.tprintf("%s: %v", src, oerr)
	defer os.close(f)
	size, serr := os.file_size(f)
	if serr != nil do return info, fmt.tprint(serr)
	head := make([]u8, min(MAX_HEADER, int(size)), context.temp_allocator)
	if !read_full(f, head, 0) do return info, "cannot read the header"
	h, perr, detail := ply_parse_header(head)
	if perr != .None do return info, fmt.tprintf("%v %s", perr, detail)
	records_end := i64(h.data_offset) + i64(h.count) * i64(h.stride)
	if records_end > size do return info, "the source is truncated"
	if records_end < size do return info, "the source has data after the vertices (another element): not exported"
	info.total = h.count

	keep := make([]bool, h.count)
	defer delete(keep)
	buf := make([]u8, CHUNK_RECORDS * h.stride)
	defer delete(buf)
	for first := 0; first < h.count; first += CHUNK_RECORDS {
		n := min(CHUNK_RECORDS, h.count - first)
		chunk := buf[:n * h.stride]
		if !read_full(f, chunk, i64(h.data_offset) + i64(first) * i64(h.stride)) do return info, "read failed"
		for i in 0 ..< n {
			p, drop := pack_splat(ply_read_record(chunk[i * h.stride:], &h))
			inside := drop == .Kept
			for c in cuts do inside = inside && inside_cut_splat(c, p)
			if inside {
				keep[first + i] = true
				info.kept += 1
			}
		}
	}

	header, herr := export_header(string(head[:h.data_offset]), info.kept, ..cuts)
	if herr != "" do return info, herr
	out, cerr := os.create(dst)
	if cerr != nil do return info, fmt.tprintf("%s: %v", dst, cerr)
	defer os.close(out)
	write :: proc(out: ^os.File, b: []u8) -> bool {
		n, e := os.write(out, b)
		return e == nil && n == len(b)
	}
	if !write(out, transmute([]u8)header) do return info, "write failed"
	info.bytes = i64(len(header))
	obuf := make([]u8, CHUNK_RECORDS * h.stride)
	defer delete(obuf)
	for first := 0; first < h.count; first += CHUNK_RECORDS {
		n := min(CHUNK_RECORDS, h.count - first)
		chunk := buf[:n * h.stride]
		if !read_full(f, chunk, i64(h.data_offset) + i64(first) * i64(h.stride)) do return info, "read failed"
		o := 0
		for i in 0 ..< n do if keep[first + i] {
			copy(obuf[o:o + h.stride], chunk[i * h.stride:(i + 1) * h.stride])
			o += h.stride
		}
		if o > 0 && !write(out, obuf[:o]) do return info, "write failed"
		info.bytes += i64(o)
	}
	info.seconds = time.duration_seconds(time.tick_since(t0))
	return info, ""
}

// The source header with the vertex count changed and a comment naming the
// cut; every other line as it was.
export_header :: proc(src_header: string, count: int, cuts: ..Cut) -> (string, string) {
	b := strings.builder_make(context.temp_allocator)
	rest := src_header
	found := false
	for line in strings.split_lines_iterator(&rest) {
		words := strings.fields(line, context.temp_allocator)
		if len(words) == 3 && words[0] == "element" && words[1] == "vertex" {
			for c in cuts do if c.kind != .None do fmt.sbprintf(&b, "comment cut by owgpu splatview: --cut \"%s\"\n", format_cut(c))
			fmt.sbprintf(&b, "element vertex %d\n", count)
			found = true
			continue
		}
		strings.write_string(&b, strings.trim_right(line, "\r"))
		strings.write_byte(&b, '\n')
	}
	if !found do return "", "no vertex element in the header"
	return strings.to_string(b), ""
}

// <source without .ply>_cut.ply, next to the source.
export_path :: proc(src: string, allocator := context.temp_allocator) -> string {
	base := strings.trim_suffix(src, ".ply")
	return fmt.aprintf("%s_cut.ply", base, allocator = allocator)
}
