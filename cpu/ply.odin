package cpu

// Streaming loader for 3DGS .ply files as Brush (and the reference 3DGS code)
// write them: binary little-endian, one `vertex` element, one property per
// field. The header gives the order; it is never assumed. The file is read in
// chunks of records and each record is converted and packed on the spot, so
// a 2 GB file never sits in memory next to its 273 MB packed form.

import "base:intrinsics"
import "core:fmt"
import "core:math"
import "core:os"
import "core:strconv"
import "core:strings"
import "core:time"

// The fields the viewer reads. Everything else in a record (normals, f_rest_*
// for SH degrees 1-3, anything a tool adds) is skipped by its size.
Field :: enum {
	X, Y, Z,
	DC0, DC1, DC2,
	Opacity,
	Scale0, Scale1, Scale2,
	Rot0, Rot1, Rot2, Rot3,
}

FIELD_NAMES := [Field]string {
	.X = "x", .Y = "y", .Z = "z",
	.DC0 = "f_dc_0", .DC1 = "f_dc_1", .DC2 = "f_dc_2",
	.Opacity = "opacity",
	.Scale0 = "scale_0", .Scale1 = "scale_1", .Scale2 = "scale_2",
	.Rot0 = "rot_0", .Rot1 = "rot_1", .Rot2 = "rot_2", .Rot3 = "rot_3",
}

// PlayCanvas's splat-transform writes this in place of the logit for a scene it
// has thinned out: the opacity itself, which a merged splat can have above 1.
// As there it wins where a file has both.
FIELD_OPACITY_LINEAR :: "opacity_linear"

Ply_Header :: struct {
	count:       int,          // vertices in the file
	stride:      int,          // bytes per vertex record
	data_offset: int,          // where the first record starts
	offset:      [Field]int,   // byte offset of each field within a record
	linear:      bool,         // offset[.Opacity] is of FIELD_OPACITY_LINEAR
	properties:  int,          // properties per record, used or not
}

Ply_Error :: enum {
	None,
	Io,
	Not_Ply,               // no "ply" magic
	No_Header_End,         // no "end_header" in the first MAX_HEADER bytes
	Not_Binary_Little_Endian,
	Bad_Header_Line,
	Element_Before_Vertex, // another element first: its record size would be unknown
	No_Vertex_Element,
	List_Property,         // a list in the vertex element (meshes, not splats)
	Unknown_Type,
	Duplicate_Field,
	Missing_Field,
	Field_Not_Float,       // a field the viewer reads is not float32
	Truncated,             // fewer bytes than count * stride
	Out_Of_Memory,
}

MAX_HEADER :: 64 * 1024

// `detail` names the line or property behind an error, for the message.
ply_parse_header :: proc(data: []u8) -> (h: Ply_Header, err: Ply_Error, detail: string) {
	if len(data) < 4 || string(data[:4]) != "ply\n" && string(data[:min(len(data), 5)]) != "ply\r\n" {
		return h, .Not_Ply, ""
	}
	text := string(data[:min(len(data), MAX_HEADER)])
	end := strings.index(text, "end_header")
	if end < 0 do return h, .No_Header_End, ""
	// the binary data starts right after the line ending of end_header
	data_start := end + len("end_header")
	if data_start < len(text) && text[data_start] == '\r' do data_start += 1
	if data_start >= len(text) || text[data_start] != '\n' do return h, .No_Header_End, ""
	h.data_offset = data_start + 1

	seen: [Field]bool
	in_vertex, had_vertex, format_ok := false, false, false
	linear_at := 0
	lines := text[:end]
	for line_raw in strings.split_lines_iterator(&lines) {
		line := strings.trim_space(line_raw)
		if line == "" || line == "ply" do continue
		words := strings.fields(line, context.temp_allocator)
		switch words[0] {
		case "comment", "obj_info":
			continue
		case "format":
			if len(words) < 2 || words[1] != "binary_little_endian" do return h, .Not_Binary_Little_Endian, line
			format_ok = true
		case "element":
			if len(words) != 3 do return h, .Bad_Header_Line, line
			n, ok := strconv.parse_int(words[2])
			if !ok || n < 0 do return h, .Bad_Header_Line, line
			if words[1] == "vertex" {
				in_vertex, had_vertex = true, true
				h.count = n
			} else {
				// Elements after the vertices are never read; one before
				// them with records would shift where they start.
				if !had_vertex && n > 0 do return h, .Element_Before_Vertex, line
				in_vertex = false
			}
		case "property":
			if !in_vertex do continue
			if len(words) >= 2 && words[1] == "list" do return h, .List_Property, line
			if len(words) != 3 do return h, .Bad_Header_Line, line
			size, is_float := type_size(words[1])
			if size == 0 do return h, .Unknown_Type, line
			if words[2] == FIELD_OPACITY_LINEAR {
				if h.linear do return h, .Duplicate_Field, words[2]
				if !is_float || size != 4 do return h, .Field_Not_Float, words[2]
				h.linear = true
				linear_at = h.stride
			}
			for f in Field {
				if FIELD_NAMES[f] != words[2] do continue
				if seen[f] do return h, .Duplicate_Field, words[2]
				if !is_float || size != 4 do return h, .Field_Not_Float, words[2]
				seen[f] = true
				h.offset[f] = h.stride
			}
			h.stride += size
			h.properties += 1
		case:
			return h, .Bad_Header_Line, line
		}
	}
	if !format_ok do return h, .Not_Binary_Little_Endian, ""
	if !had_vertex do return h, .No_Vertex_Element, ""
	if h.linear do seen[.Opacity], h.offset[.Opacity] = true, linear_at
	for f in Field do if !seen[f] do return h, .Missing_Field, FIELD_NAMES[f]
	return h, .None, ""
}

@(private = "package")
type_size :: proc(t: string) -> (size: int, is_float: bool) {
	switch t {
	case "char", "uchar", "int8", "uint8":       return 1, false
	case "short", "ushort", "int16", "uint16":   return 2, false
	case "int", "uint", "int32", "uint32":       return 4, false
	case "float", "float32":                     return 4, true
	case "double", "float64":                    return 8, true
	}
	return 0, false
}

// 1 & more, which is drawn as 1, gives +inf & 0 & less -inf, as in a .spz
// (pack_splat); NaN stays.
@(private = "file")
logit_of :: #force_inline proc(o: f32) -> f32 {
	if o >= 1 do return math.inf_f32(1)
	if o <= 0 do return math.inf_f32(-1)
	return math.ln(o / (1 - o))
}

// One record's fields, as stored (RDF frame, logit opacity, log scales).
ply_read_record :: #force_inline proc(rec: []u8, h: ^Ply_Header) -> (r: Raw_Splat) {
	get :: #force_inline proc(rec: []u8, off: int) -> f32 {
		return f32(intrinsics.unaligned_load((^f32le)(&rec[off])))
	}
	r.pos = {get(rec, h.offset[.X]), get(rec, h.offset[.Y]), get(rec, h.offset[.Z])}
	r.dc = {get(rec, h.offset[.DC0]), get(rec, h.offset[.DC1]), get(rec, h.offset[.DC2])}
	r.opacity = get(rec, h.offset[.Opacity])
	if h.linear do r.opacity = logit_of(r.opacity)
	r.scale = {get(rec, h.offset[.Scale0]), get(rec, h.offset[.Scale1]), get(rec, h.offset[.Scale2])}
	r.rot = {get(rec, h.offset[.Rot0]), get(rec, h.offset[.Rot1]), get(rec, h.offset[.Rot2]), get(rec, h.offset[.Rot3])}
	return
}

Load_Info :: struct {
	header:      Ply_Header,
	kept:        int,
	dropped:     [Drop]int, // [.Kept] unused
	file_bytes:  i64,
	seconds:     f64,
	center:      Vec3,      // robust bounds of the kept splats, RUB, for framing
	extent:      f32,
}

// Records read per chunk: 64 Ki records of Brush's 248 bytes is 16 MB.
CHUNK_RECORDS :: 64 * 1024

// Reads and packs a whole file. The result is allocated with `allocator`
// and holds only the splats that were kept (see pack_splat).
load_ply :: proc(path: string, allocator := context.allocator) -> (splats: []Packed_Splat, info: Load_Info, err: Ply_Error, detail: string) {
	t0 := time.tick_now()
	f, oerr := os.open(path)
	if oerr != nil do return nil, info, .Io, fmt.tprint(oerr)
	defer os.close(f)
	size, serr := os.file_size(f)
	if serr != nil do return nil, info, .Io, fmt.tprint(serr)
	info.file_bytes = size

	head := make([]u8, min(MAX_HEADER, int(size)), context.temp_allocator)
	if !read_full(f, head, 0) do return nil, info, .Io, "header"
	h: Ply_Header
	h, err, detail = ply_parse_header(head)
	if err != .None do return
	info.header = h
	if i64(h.data_offset) + i64(h.count) * i64(h.stride) > size {
		return nil, info, .Truncated, fmt.tprintf("%d bytes for %d records of %d, file has %d", i64(h.data_offset) + i64(h.count) * i64(h.stride), h.count, h.stride, size)
	}

	out, aerr := make([]Packed_Splat, h.count, allocator)
	if aerr != nil do return nil, info, .Out_Of_Memory, ""

	buf := make([]u8, CHUNK_RECORDS * h.stride)
	defer delete(buf)
	kept := 0
	for first := 0; first < h.count; first += CHUNK_RECORDS {
		n := min(CHUNK_RECORDS, h.count - first)
		chunk := buf[:n * h.stride]
		if !read_full(f, chunk, i64(h.data_offset) + i64(first) * i64(h.stride)) {
			delete(out, allocator)
			return nil, info, .Truncated, ""
		}
		for i in 0 ..< n {
			p, drop := pack_splat(ply_read_record(chunk[i * h.stride:], &h))
			if drop != .Kept {
				info.dropped[drop] += 1
				continue
			}
			out[kept] = p
			kept += 1
		}
	}
	info.kept = kept
	splats = out[:kept]
	info.center, info.extent = robust_bounds(splats, 0.02, 0.98)
	info.seconds = time.duration_seconds(time.tick_since(t0))
	return splats, info, .None, ""
}

@(private)
read_full :: proc(f: ^os.File, p: []u8, offset: i64) -> bool {
	done := 0
	for done < len(p) {
		n, e := os.read_at(f, p[done:], offset + i64(done))
		if n <= 0 || (e != nil && n == 0) do return false
		done += n
	}
	return true
}
