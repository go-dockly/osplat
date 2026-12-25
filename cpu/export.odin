package cpu

// Export of the cut and the pruning (X in the viewer, --export): the source
// .ply again, with only the records the viewer keeps, byte for byte. Every
// property survives (all of Brush's 59: spherical harmonics, normals, what
// the viewer never reads), so the file is the capture, cut, not the
// viewer's 32-byte copy of it. A record is kept as the viewer keeps it
// (export_select): the loader keeps it (pack_splat: finite, not
// transparent), --cut and --crop keep that packed splat, --keep keeps it
// among those (keep_mask, ties in order as keep_most), and the cut applied
// live in the window keeps it: the same tests, in the same frame and order.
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

// What the viewer kept: the load's --cut, --crop and --keep, in that order,
// then what was deleted by hand and the cut applied live in the window (Enter).
Export_Filter :: struct {
	cut:  Cut,
	crop: [][2]f32, // at least 3 points; nil: none
	keep: f32,      // the share of what the cut and crop leave; 0 or 1: all
	live: Cut,
	live_clean: Clean, // the floaters hidden live, with it
	clean: Clean,   // --min-opacity, --max-size, --below: after the crop, before keep
	marks: []Marks, // of the splats the load kept, in their order: the deleted go (cpu/pick.odin); nil: none
	share: f32,     // last of all: so much of what is left, the most important of it; 0 or 1: all
}

// Which splats an export keeps: `loaded[i]` says whether the loader kept
// splat i (its packed form is splats[i]). Returns a mask in `allocator`; ok is
// false if f.marks are not those of this file's splats.
export_select :: proc(splats: []Packed_Splat, loaded: []bool, f: Export_Filter, allocator := context.allocator) -> (keep: []bool, ok: bool) #optional_ok {
	n := len(splats)
	keep = make([]bool, n, allocator)
	tried := make([dynamic]int, 0, n, context.temp_allocator)
	for p, i in splats {
		if !loaded[i] do continue
		if f.cut.kind != .None && !inside_cut_splat(f.cut, p) do continue
		if len(f.crop) >= 3 && !inside_footprint(f.crop, p.pos.x, p.pos.z) do continue
		if clean_drops(f.clean, p) do continue
		append(&tried, i)
	}
	cand := clean_attached(splats, tried[:], f.clean.attached)
	if f.keep > 0 && f.keep < 1 {
		scores := make([]f32, len(cand), context.temp_allocator)
		for c, k in cand do scores[k] = importance(splats[c])
		mask, _ := keep_mask(scores, f.keep, context.temp_allocator)
		for c, k in cand do keep[c] = mask[k]
	} else {
		for c in cand do keep[c] = true
	}
	if f.marks != nil {
		k := 0
		for &v in keep do if v {
			if k < len(f.marks) && .Deleted in f.marks[k] do v = false
			k += 1
		}
		if k != len(f.marks) do return keep, false
	}
	if f.live.kind != .None do for p, i in splats do if keep[i] && !inside_cut_splat(f.live, p) do keep[i] = false
	if clean_active(f.live_clean) do for p, i in splats do if clean_drops(f.live_clean, p) do keep[i] = false
	if f.share > 0 && f.share < 1 {
		// marks and live limits first: --keep's own place is before them, for
		// the marks count the splats it left
		left := make([dynamic]int, 0, n, context.temp_allocator)
		scores := make([dynamic]f32, 0, n, context.temp_allocator)
		for k, i in keep do if k {
			append(&left, i)
			append(&scores, importance(splats[i]))
		}
		mask, _ := keep_mask(scores[:], f.share, context.temp_allocator)
		for i, k in left do keep[i] = mask[k]
	}
	return keep, true
}

Export_Info :: struct {
	total:   int, // records in the source
	kept:    int,
	bytes:   i64, // written
	seconds: f64,
}

export_ply :: proc(src, dst: string, filter: Export_Filter) -> (info: Export_Info, err: string) {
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

	// every record packed, as the loader does, then chosen as the viewer does
	packed := make([]Packed_Splat, h.count)
	defer delete(packed)
	loaded := make([]bool, h.count)
	defer delete(loaded)
	buf := make([]u8, CHUNK_RECORDS * h.stride)
	defer delete(buf)
	for first := 0; first < h.count; first += CHUNK_RECORDS {
		n := min(CHUNK_RECORDS, h.count - first)
		chunk := buf[:n * h.stride]
		if !read_full(f, chunk, i64(h.data_offset) + i64(first) * i64(h.stride)) do return info, "read failed"
		for i in 0 ..< n {
			p, drop := pack_splat(ply_read_record(chunk[i * h.stride:], &h))
			packed[first + i], loaded[first + i] = p, drop == .Kept
		}
	}
	keep, same := export_select(packed, loaded, filter)
	defer delete(keep)
	if !same do return info, "the file has changed since it was opened"
	for k in keep do if k do info.kept += 1

	header, herr := export_header(string(head[:h.data_offset]), info.kept, filter)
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
// cut and the pruning; every other line as it was.
export_header :: proc(src_header: string, count: int, f: Export_Filter) -> (string, string) {
	b := strings.builder_make(context.temp_allocator)
	rest := src_header
	found := false
	for line in strings.split_lines_iterator(&rest) {
		words := strings.fields(line, context.temp_allocator)
		if len(words) == 3 && words[0] == "element" && words[1] == "vertex" {
			for c in ([]Cut{f.cut, f.live}) do if c.kind != .None do fmt.sbprintf(&b, "comment cut by osplat: --cut \"%s\"\n", format_cut(c))
			if len(f.crop) >= 3 {
				strings.write_string(&b, "comment cropped by osplat: --crop \"")
				for q, k in f.crop do fmt.sbprintf(&b, "%s%g,%g", ";" if k > 0 else "", q.x, q.y)
				strings.write_string(&b, "\"\n")
			}
			for c in ([]Clean{f.clean, f.live_clean}) {
				if c.min_opacity > 0 do fmt.sbprintf(&b, "comment cleaned by osplat: --min-opacity %g\n", c.min_opacity)
				if c.max_size > 0 do fmt.sbprintf(&b, "comment cleaned by osplat: --max-size %g\n", c.max_size)
				if c.capped do fmt.sbprintf(&b, "comment cleaned by osplat: --below %g\n", c.below)
				if c.attached > 0 do fmt.sbprintf(&b, "comment cleaned by osplat: --attached %g\n", c.attached)
			}
			by_hand := 0
			for m in f.marks do if .Deleted in m do by_hand += 1
			if by_hand > 0 do fmt.sbprintf(&b, "comment cleaned by osplat: %d splats removed by hand or before the sky\n", by_hand)
			for k in ([]f32{f.keep, f.share}) do if k > 0 && k < 1 do fmt.sbprintf(&b, "comment pruned by osplat: --keep %g\n", k)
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
