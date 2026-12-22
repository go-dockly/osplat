package cpu

// Training's way in and out: the views a capture is trained from (--train),
// and the trained splats written back as a 3DGS .ply (with their SH, if they
// were trained with any), which load_ply and ospz read like any capture.

import "base:intrinsics"
import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strings"

// 0073: a capture's splats as training starts from them, from the .ply's f32
// fields and not the viewer's packing (8-bit colour and opacity, 16-bit scale
// and rotation, no SH). One per record load_ply keeps (pack_splat's rule), in
// its order. Its view-dependent colour, if it has f_rest, comes in rest:
// SH_TRAIN_FLOATS a splat in training's layout (coefficient by coefficient,
// rest[3 k + c]) and frame (sh_train's basis in RUB: sh_rest_rdf_to_rub).
Train_Capture :: struct {
	splats: []Train_Splat,
	degree: int,   // of the file's SH: 0 (none) to 3
	rest:   []f32, // SH_TRAIN_FLOATS a splat; nil if degree 0
}

// The sign each of the 15 basis functions (sh_basis64's order) takes under
// RDF -> RUB, (x, y, z) -> (x, -y, -z): -1 where its polynomial is odd in
// y and z together. A coefficient of the file's frame times it is the same
// colour in training's.
SH_RDF_TO_RUB := [15]f32{-1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1}

// One splat's f_rest, channel by channel in the file's frame (rest_file[c
// coeffs + k], 3DGS's layout), to training's rest[3 k + c] in RUB.
sh_rest_rdf_to_rub :: proc(file: []f32, coeffs: int, out: []f32) {
	for &o in out do o = 0
	for k in 0 ..< coeffs do for c in 0 ..< 3 do out[3 * k + c] = SH_RDF_TO_RUB[k] * file[c * coeffs + k]
}

// The training parameters of one record (the file's frame, RDF, logit
// opacity, log scales, w x y z rotation): pack_splat's conversions without
// its quantisation or its scale clamp. An infinite logit (a .spz's alpha
// of 255 through ospz) is held at +-20; a rotation of no length is the
// identity, as pack_splat makes it.
train_splat_from_raw :: proc(r: Raw_Splat) -> (s: Train_Splat) {
	s.pos = {f64(r.pos.x), -f64(r.pos.y), -f64(r.pos.z)}
	for k in 0 ..< 3 do s.log_scale[k] = f64(r.scale[k])
	w, x, y, z := f64(r.rot[0]), f64(r.rot[1]), -f64(r.rot[2]), -f64(r.rot[3]) // RDF -> RUB
	n := math.sqrt(w * w + x * x + y * y + z * z)
	s.rot = {x, y, z, w} if n > 1e-8 && n <= math.F64_MAX else {0, 0, 0, 1}
	s.opacity_logit = clamp(f64(r.opacity), -20, 20)
	for c in 0 ..< 3 do s.colour[c] = 0.5 + SH_C0_64 * f64(r.dc[c])
	return
}

load_ply_train :: proc(path: string, allocator := context.allocator) -> (c: Train_Capture, err: string) {
	f, oerr := os.open(path)
	if oerr != nil do return c, fmt.tprintf("%s: %v", path, oerr)
	defer os.close(f)
	size, _ := os.file_size(f)
	head := make([]u8, min(MAX_HEADER, int(size)), context.temp_allocator)
	if !read_full(f, head, 0) do return c, "cannot read the header"
	h, perr, detail := ply_parse_header(head)
	if perr != .None do return c, fmt.tprintf("%v %s", perr, detail)
	offs, ferr := find_f_rest(head, h.data_offset)
	if ferr != "" do return c, ferr
	count := len(offs)
	switch count {
	case 0:  c.degree = 0
	case 9:  c.degree = 1
	case 24: c.degree = 2
	case 45: c.degree = 3
	case:    return c, fmt.tprintf("%d f_rest properties: want 0, 9, 24 or 45", count)
	}
	coeffs := count / 3
	splats := make([dynamic]Train_Splat, 0, h.count, allocator)
	rest: [dynamic]f32
	if count > 0 do rest = make([dynamic]f32, 0, h.count * SH_TRAIN_FLOATS, allocator)
	file := make([]f32, max(count, 1), context.temp_allocator)
	buf := make([]u8, CHUNK_RECORDS * h.stride)
	defer delete(buf)
	for first := 0; first < h.count; first += CHUNK_RECORDS {
		n := min(CHUNK_RECORDS, h.count - first)
		chunk := buf[:n * h.stride]
		if !read_full(f, chunk, i64(h.data_offset) + i64(first) * i64(h.stride)) {
			delete(splats)
			delete(rest)
			return {}, "truncated"
		}
		for i in 0 ..< n {
			rec := chunk[i * h.stride:]
			raw := ply_read_record(rec, &h)
			if _, drop := pack_splat(raw); drop != .Kept do continue
			append(&splats, train_splat_from_raw(raw))
			if count == 0 do continue
			for k in 0 ..< count {
				v := f32(intrinsics.unaligned_load((^f32le)(&rec[offs[k]])))
				file[k] = v if is_finite(v) else 0
			}
			at := len(rest)
			resize(&rest, at + SH_TRAIN_FLOATS)
			sh_rest_rdf_to_rub(file, coeffs, rest[at:])
		}
	}
	c.splats = splats[:]
	c.rest = rest[:] if count > 0 else nil
	return c, ""
}

train_capture_destroy :: proc(c: ^Train_Capture, allocator := context.allocator) {
	delete(c.splats, allocator)
	delete(c.rest, allocator)
	c^ = {}
}

// training's rest[3 k + c] (RUB) to a file's f_rest, channel by channel (RDF):
// the inverse of sh_rest_rdf_to_rub
sh_rest_rub_to_rdf :: proc(rest: []f32, coeffs: int, out: []f32) {
	for k in 0 ..< coeffs do for c in 0 ..< 3 do out[c * coeffs + k] = SH_RDF_TO_RUB[k] * rest[3 * k + c]
}

// A record of the file's frame (RDF) from training's parameters (RUB): the
// inverse of pack_splat's conversion, before its clamps and quantisation.
// The colour is clamped to [0, 1] (0072): Brush's recipe leaves it free in
// training, and a file with base colour only is drawn with it, which the
// viewer and sandtable hold in 8 bits. free: as trained, for a file with SH,
// whose colour is base + bands.
raw_from_train :: proc(s: Train_Splat, free := false) -> Raw_Splat {
	c := s.colour
	if !free do for &x in c do x = clamp(x, 0, 1)
	return {
		pos     = {f32(s.pos.x), -f32(s.pos.y), -f32(s.pos.z)},
		dc      = {f32((c[0] - 0.5) / f64(SH_C0)), f32((c[1] - 0.5) / f64(SH_C0)), f32((c[2] - 0.5) / f64(SH_C0))},
		opacity = f32(s.opacity_logit),
		scale   = {f32(s.log_scale[0]), f32(s.log_scale[1]), f32(s.log_scale[2])},
		rot     = {f32(s.rot[3]), f32(s.rot[0]), -f32(s.rot[1]), -f32(s.rot[2])}, // x, y, z, w RUB -> w, x, y, z RDF
	}
}

// Trained splats to a 3DGS .ply, binary little-endian, one float a property,
// a chunk at a time: x y z, f_dc_0..2, f_rest_0.. (with SH of degree 1 to 3:
// 9, 24 or 45, channel by channel), opacity, scale_0..2, rot_0..3.
Train_Ply :: struct {
	f:      ^os.File,
	coeffs: int, // SH coefficients a channel past the DC; 0: base colour only
}

train_ply_begin :: proc(path: string, count, sh_degree: int) -> (w: Train_Ply, err: string) {
	w.coeffs = sh_train_coeffs(sh_degree)
	b := strings.builder_make(context.temp_allocator)
	strings.write_string(&b, "ply\nformat binary_little_endian 1.0\ncomment trained by osplat (--train)\n")
	fmt.sbprintf(&b, "element vertex %d\n", count)
	for p in ([]string{"x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"}) do fmt.sbprintf(&b, "property float %s\n", p)
	for k in 0 ..< 3 * w.coeffs do fmt.sbprintf(&b, "property float f_rest_%d\n", k)
	for p in ([]string{"opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"}) do fmt.sbprintf(&b, "property float %s\n", p)
	strings.write_string(&b, "end_header\n")
	oerr: os.Error
	w.f, oerr = os.create(path)
	if oerr != nil do return w, fmt.tprint(oerr)
	header := transmute([]u8)strings.to_string(b)
	if n, werr := os.write(w.f, header); werr != nil || n != len(header) {
		os.close(w.f)
		return w, "write failed"
	}
	return w, ""
}

// rest: SH_TRAIN_FLOATS a splat, training's layout; not read without SH
train_ply_write :: proc(w: Train_Ply, splats: []Train_Splat, rest: []f32) -> string {
	nr := 3 * w.coeffs
	stride := 14 + nr
	data := make([]f32, len(splats) * stride)
	defer delete(data)
	for s, i in splats {
		r := raw_from_train(s, w.coeffs > 0)
		o := data[i * stride:][:stride]
		copy(o[0:3], r.pos[:])
		copy(o[3:6], r.dc[:])
		if nr > 0 do sh_rest_rub_to_rdf(rest[i * SH_TRAIN_FLOATS:][:SH_TRAIN_FLOATS], w.coeffs, o[6:][:nr])
		t := o[6 + nr:]
		t[0] = r.opacity
		copy(t[1:4], r.scale[:])
		copy(t[4:8], r.rot[:])
	}
	bytes := slice.to_bytes(data)
	if n, err := os.write(w.f, bytes); err != nil || n != len(bytes) do return "write failed (disk full?)"
	return ""
}

train_ply_end :: proc(w: Train_Ply) -> string {
	if err := os.close(w.f); err != nil do return fmt.tprint(err)
	return ""
}

// All at once; "" or the error.
write_train_ply :: proc(path: string, splats: []Train_Splat, rest: []f32 = nil, sh_degree := 0) -> string {
	w, err := train_ply_begin(path, len(splats), sh_degree)
	if err != "" do return err
	werr := train_ply_write(w, splats, rest)
	cerr := train_ply_end(w)
	return werr if werr != "" else cerr
}

TRAIN_VIEW_HOLD_OUT :: 8 // every 8th view is held out of training

// The views a pruned capture is repaired from, all rendering `screen`: 96,
// round `center`. sandtable's game camera at three view heights, 16
// azimuths each, and an orbit ring at three pitches, 16 yaws each. The game
// heights are 0.6, 1 and 1.6 times H = 0.85 extent: H is --view's height
// when train_run frames on it (the zoom-in end, then a closer and a wider
// view), and the orbit stands 1.6 extents off. Every
// TRAIN_VIEW_HOLD_OUT-th is held out to judge the repair. (Two heights,
// two pitches and 12 azimuths, 56 views, left the home capture's training
// views at 39.8 dB and the held-out ones at 33.9.)
train_views :: proc(center: Vec3, extent: f32, screen: [2]f32, allocator := context.allocator) -> (views: []Project_Camera, names: []string) {
	vs := make([dynamic]Project_Camera, allocator)
	ns := make([dynamic]string, allocator)
	gc := game_frame(center, extent)
	H := 0.85 * extent
	for k in ([]f32{0.6, 1, 1.6}) do for a in 0 ..< 16 {
		c := gc
		c.view_height = H * k
		game_turn(&c, f32(a) * 22.5)
		append(&vs, game_camera(c, screen, screen, extent))
		append(&ns, fmt.aprintf("game %.1f H %5.1f°", k, f32(a) * 22.5, allocator = allocator))
	}
	o := orbit_frame(center, extent)
	near, far := clip_planes(extent, false, 0)
	for pitch in ([]f32{0.15, 0.5, 0.9}) do for k in 0 ..< 16 {
		v := o
		v.pitch = pitch
		v.yaw = f32(k) * 2 * math.PI / 16
		append(&vs, Project_Camera{view = orbit_view(v), proj = perspective(o.fovy_deg, screen.x / screen.y, near, far), screen = screen, near = near, far = far})
		append(&ns, fmt.aprintf("orbit %.2f %5.1f°", pitch, f32(k) * 22.5, allocator = allocator))
	}
	return vs[:], ns[:]
}
