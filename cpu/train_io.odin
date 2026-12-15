package cpu

// Training's way in and out: the views a capture is trained from (--train),
// and the trained splats written back as a 3DGS .ply (SH degree 0), which
// load_ply and ospz read like any capture.

import "core:fmt"
import "core:math"
import "core:os"
import "core:strings"

// A record of the file's frame (RDF) from training's parameters (RUB): the
// inverse of pack_splat's conversion, before its clamps and quantisation.
raw_from_train :: proc(s: Train_Splat) -> Raw_Splat {
	return {
		pos     = {f32(s.pos.x), -f32(s.pos.y), -f32(s.pos.z)},
		dc      = {f32((s.colour[0] - 0.5) / f64(SH_C0)), f32((s.colour[1] - 0.5) / f64(SH_C0)), f32((s.colour[2] - 0.5) / f64(SH_C0))},
		opacity = f32(s.opacity_logit),
		scale   = {f32(s.log_scale[0]), f32(s.log_scale[1]), f32(s.log_scale[2])},
		rot     = {f32(s.rot[3]), f32(s.rot[0]), -f32(s.rot[1]), -f32(s.rot[2])}, // x, y, z, w RUB -> w, x, y, z RDF
	}
}

TRAIN_PLY_PROPERTIES :: [?]string {
	"x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
	"scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
}

// Binary little-endian, one float per property; "" or the error.
write_train_ply :: proc(path: string, splats: []Train_Splat) -> string {
	props := TRAIN_PLY_PROPERTIES
	b := strings.builder_make(context.temp_allocator)
	strings.write_string(&b, "ply\nformat binary_little_endian 1.0\ncomment trained by owgpu (--train)\n")
	fmt.sbprintf(&b, "element vertex %d\n", len(splats))
	for p in props do fmt.sbprintf(&b, "property float %s\n", p)
	strings.write_string(&b, "end_header\n")
	header := strings.to_string(b)
	stride := len(props) * 4
	data := make([]u8, len(header) + len(splats) * stride)
	defer delete(data)
	copy(data, header)
	rec := ([^]f32)(&data[len(header)]) if len(splats) > 0 else nil
	for s, i in splats {
		r := raw_from_train(s)
		v := [len(props)]f32{
			r.pos[0], r.pos[1], r.pos[2], r.dc[0], r.dc[1], r.dc[2], r.opacity,
			r.scale[0], r.scale[1], r.scale[2], r.rot[0], r.rot[1], r.rot[2], r.rot[3],
		}
		// unaligned after the header: copy bytes
		copy(([^]u8)(rec)[i * stride:][:stride], ([^]u8)(&v)[:stride])
	}
	if err := os.write_entire_file(path, data); err != nil do return fmt.tprint(err)
	return ""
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
