package cpu

// A COLMAP model in text form, the photos' cameras for training (next step 2,
// stage 6). The collector (go-dockly/missions, cmd/collector) leaves one in
// recon/undistorted/sparse/0: aligned (up is -y, metres, take-off at y = 0)
// and undistorted, so every camera is a pinhole and the photos beside it in
// images/ have no lens distortion left to undo.
//
// Frames. COLMAP's world is the .ply's (RDF); its cameras are RDF too (x
// right, y down, z forward). The viewer's world and view space are RUB (y up,
// z back). Both turn by C = diag(1, -1, -1), a half turn about x, as pack.odin
// turns the splats. A photo's pose (R, t) maps a world point p to R p + t, so
// for a point of the viewer's world p_v = C p:
//
//   view = C (R C p_v + t) = (C R C) p_v + C t
//
// Pixels. COLMAP's pinhole is u = fx x/z + cx, v = fy y/z + cy in the RDF
// camera, with a pixel's centre at its index + 0.5; the viewer's pixel centres
// are there too (blend.odin). colmap_proj puts fx, fy, cx and cy into the
// projection so that the viewer's ((x/w + 1)/2 W, (1 - y/w)/2 H) lands on
// (u, v): the third column carries the principal point's offset from the
// image's middle, zero for the collector's cameras (cx = W/2, cy = H/2).
//
// Only PINHOLE and SIMPLE_PINHOLE are read. Another model still has lens
// distortion in its photos, and splat training does not undo it: run COLMAP's
// image_undistorter (the collector's reconstruct does).

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"

Colmap_Camera :: struct {
	id:             int,
	width, height:  int,
	fx, fy, cx, cy: f64,
}

Colmap_Observation :: struct {
	xy:       [2]f64, // pixels, centre of the top-left pixel at (0.5, 0.5)
	point_id: int,    // -1: not triangulated
}

Colmap_Image :: struct {
	id:           int,
	q:            [4]f64, // w, x, y, z: world to camera, both RDF
	t:            [3]f64,
	camera_id:    int,
	name:         string,
	observations: []Colmap_Observation,
}

Colmap_Point :: struct {
	id:    int,
	xyz:   [3]f64, // COLMAP's world (RDF)
	rgb:   [3]u8,
	error: f64,    // COLMAP's mean reprojection error over the point's track, pixels
}

Colmap_Model :: struct {
	dir:     string, // the folder that holds cameras.txt
	cameras: []Colmap_Camera,
	images:  []Colmap_Image, // in the file's order
	points:  []Colmap_Point,
}

// The model's lines without its comments. Blank lines stay: in images.txt an
// image that saw no triangulated point has an empty second line.
@(private = "file")
data_lines :: proc(text: string) -> [dynamic]string {
	lines := make([dynamic]string, context.temp_allocator)
	for line in strings.split_lines(text, context.temp_allocator) {
		l := strings.trim_right(line, "\r")
		if strings.has_prefix(strings.trim_left_space(l), "#") do continue
		append(&lines, l)
	}
	// a trailing newline leaves one empty line at the end; images.txt's last
	// image may have no newline after its (empty) observation line
	for len(lines) > 0 && strings.trim_space(lines[len(lines) - 1]) == "" && len(lines) % 2 == 1 {
		pop(&lines)
	}
	return lines
}

@(private = "file")
fields :: proc(line: string) -> []string {
	return strings.fields(line, context.temp_allocator)
}

@(private = "file")
parse_f :: proc(s: string) -> (f64, bool) {
	return strconv.parse_f64(s)
}

parse_colmap_cameras :: proc(text: string, allocator := context.allocator) -> (cams: []Colmap_Camera, err: string) {
	out := make([dynamic]Colmap_Camera, allocator)
	for line, n in strings.split_lines(text, context.temp_allocator) {
		l := strings.trim_space(line)
		if l == "" || l[0] == '#' do continue
		f := fields(l)
		if len(f) < 4 do return nil, fmt.tprintf("cameras.txt line %d: want CAMERA_ID MODEL WIDTH HEIGHT PARAMS", n + 1)
		c: Colmap_Camera
		ok: bool
		c.id, ok = strconv.parse_int(f[0])
		if !ok do return nil, fmt.tprintf("cameras.txt line %d: id %q", n + 1, f[0])
		c.width, _ = strconv.parse_int(f[2])
		c.height, _ = strconv.parse_int(f[3])
		if c.width <= 0 || c.height <= 0 do return nil, fmt.tprintf("cameras.txt line %d: size %s x %s", n + 1, f[2], f[3])
		p := make([dynamic]f64, context.temp_allocator)
		for s in f[4:] {
			v, vok := parse_f(s)
			if !vok do return nil, fmt.tprintf("cameras.txt line %d: parameter %q", n + 1, s)
			append(&p, v)
		}
		switch f[1] {
		case "PINHOLE":
			if len(p) != 4 do return nil, fmt.tprintf("cameras.txt line %d: PINHOLE wants fx fy cx cy", n + 1)
			c.fx, c.fy, c.cx, c.cy = p[0], p[1], p[2], p[3]
		case "SIMPLE_PINHOLE":
			if len(p) != 3 do return nil, fmt.tprintf("cameras.txt line %d: SIMPLE_PINHOLE wants f cx cy", n + 1)
			c.fx, c.fy, c.cx, c.cy = p[0], p[0], p[1], p[2]
		case:
			return nil, fmt.tprintf(
				"camera %d is %s: its photos still have lens distortion; run colmap image_undistorter (the collector's reconstruct does) and point at its output",
				c.id, f[1],
			)
		}
		append(&out, c)
	}
	if len(out) == 0 do return nil, "cameras.txt has no camera"
	return out[:], ""
}

parse_colmap_images :: proc(text: string, allocator := context.allocator) -> (images: []Colmap_Image, err: string) {
	lines := data_lines(text)
	if len(lines) % 2 == 1 && strings.trim_space(lines[len(lines) - 1]) != "" {
		// the last image's observation line is missing altogether
		append(&lines, "")
	}
	out := make([dynamic]Colmap_Image, allocator)
	for i := 0; i + 1 < len(lines); i += 2 {
		f := fields(lines[i])
		if len(f) < 10 do return nil, fmt.tprintf("images.txt: image %d: want IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME, got %q", len(out) + 1, lines[i])
		im: Colmap_Image
		ok: bool
		im.id, ok = strconv.parse_int(f[0])
		if !ok do return nil, fmt.tprintf("images.txt: image id %q", f[0])
		for k in 0 ..< 4 {
			im.q[k], ok = parse_f(f[1 + k])
			if !ok do return nil, fmt.tprintf("images.txt: image %d: quaternion %q", im.id, f[1 + k])
		}
		for k in 0 ..< 3 {
			im.t[k], ok = parse_f(f[5 + k])
			if !ok do return nil, fmt.tprintf("images.txt: image %d: translation %q", im.id, f[5 + k])
		}
		im.camera_id, ok = strconv.parse_int(f[8])
		if !ok do return nil, fmt.tprintf("images.txt: image %d: camera %q", im.id, f[8])
		// a name may hold spaces: everything after the camera id
		rest := strings.trim_space(lines[i])
		for _ in 0 ..< 9 {
			rest = strings.trim_left_space(rest[strings.index_any(rest, " \t"):])
		}
		im.name = strings.clone(rest, allocator)
		q := im.q
		if math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) < 1e-9 do return nil, fmt.tprintf("images.txt: image %d has a zero quaternion", im.id)

		o := fields(lines[i + 1])
		if len(o) % 3 != 0 do return nil, fmt.tprintf("images.txt: image %d: observations not in threes (X Y POINT3D_ID)", im.id)
		obs := make([]Colmap_Observation, len(o) / 3, allocator)
		for k in 0 ..< len(obs) {
			x, xok := parse_f(o[3 * k])
			y, yok := parse_f(o[3 * k + 1])
			pid, pok := strconv.parse_int(o[3 * k + 2])
			if !(xok && yok && pok) do return nil, fmt.tprintf("images.txt: image %d: observation %d", im.id, k)
			obs[k] = {{x, y}, pid}
		}
		im.observations = obs
		append(&out, im)
	}
	if len(out) == 0 do return nil, "images.txt has no image"
	return out[:], ""
}

parse_colmap_points :: proc(text: string, allocator := context.allocator) -> (points: []Colmap_Point, err: string) {
	out := make([dynamic]Colmap_Point, allocator)
	for line, n in strings.split_lines(text, context.temp_allocator) {
		l := strings.trim_space(line)
		if l == "" || l[0] == '#' do continue
		f := fields(l)
		if len(f) < 8 do return nil, fmt.tprintf("points3D.txt line %d: want POINT3D_ID X Y Z R G B ERROR TRACK[]", n + 1)
		p: Colmap_Point
		ok: bool
		p.id, ok = strconv.parse_int(f[0])
		if !ok do return nil, fmt.tprintf("points3D.txt line %d: id %q", n + 1, f[0])
		for k in 0 ..< 3 {
			p.xyz[k], ok = parse_f(f[1 + k])
			if !ok do return nil, fmt.tprintf("points3D.txt line %d: position %q", n + 1, f[1 + k])
			c, cok := strconv.parse_int(f[4 + k])
			if !cok || c < 0 || c > 255 do return nil, fmt.tprintf("points3D.txt line %d: colour %q", n + 1, f[4 + k])
			p.rgb[k] = u8(c)
		}
		p.error, ok = parse_f(f[7])
		if !ok do return nil, fmt.tprintf("points3D.txt line %d: error %q", n + 1, f[7])
		append(&out, p)
	}
	return out[:], ""
}

// dir is the model (cameras.txt, images.txt, points3D.txt) or a folder with
// the model in sparse/0, as the collector's undistorted/ is.
read_colmap :: proc(dir: string, allocator := context.allocator) -> (m: Colmap_Model, err: string) {
	model := dir
	if !os.exists(fmt.tprintf("%s/cameras.txt", model)) {
		model = fmt.tprintf("%s/sparse/0", dir)
		if !os.exists(fmt.tprintf("%s/cameras.txt", model)) {
			if os.exists(fmt.tprintf("%s/cameras.bin", model)) || os.exists(fmt.tprintf("%s/cameras.bin", dir)) {
				return {}, fmt.tprintf("%s: the model is binary; colmap model_converter --output_type TXT (the collector writes text)", dir)
			}
			return {}, fmt.tprintf("%s: no cameras.txt in it or in its sparse/0", dir)
		}
	}
	read :: proc(model, name: string) -> (string, string) {
		path := fmt.tprintf("%s/%s", model, name)
		data, rerr := os.read_entire_file(path, context.temp_allocator)
		if rerr != nil do return "", fmt.tprintf("%s: %v", path, rerr)
		return string(data), ""
	}
	text: string
	if text, err = read(model, "cameras.txt"); err != "" do return
	if m.cameras, err = parse_colmap_cameras(text, allocator); err != "" do return
	if text, err = read(model, "images.txt"); err != "" do return
	if m.images, err = parse_colmap_images(text, allocator); err != "" do return
	if text, err = read(model, "points3D.txt"); err != "" do return
	if m.points, err = parse_colmap_points(text, allocator); err != "" do return
	m.dir = strings.clone(model, allocator)
	for im in m.images {
		if colmap_camera(m, im.camera_id) == nil do return m, fmt.tprintf("images.txt: image %d (%s) uses camera %d, which cameras.txt does not have", im.id, im.name, im.camera_id)
	}
	return m, ""
}

colmap_camera :: proc(m: Colmap_Model, id: int) -> ^Colmap_Camera {
	for &c in m.cameras do if c.id == id do return &c
	return nil
}

// COLMAP's quaternion (w, x, y, z) as a rotation matrix, normalised first.
colmap_rotation :: proc(q: [4]f64) -> matrix[3, 3]f64 {
	n := math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
	w, x, y, z := q[0] / n, q[1] / n, q[2] / n, q[3] / n
	return matrix[3, 3]f64{
		1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
		2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
		2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
	}
}

// A point of COLMAP's world in the viewer's (RUB).
colmap_point_rub :: proc(p: [3]f64) -> [3]f64 {
	return {p.x, -p.y, -p.z}
}

// The photo's view matrix in the viewer's frame: (C R C | C t), see the top.
colmap_view_f64 :: proc(im: Colmap_Image) -> (v: matrix[4, 4]f64) {
	R := colmap_rotation(im.q)
	c := [3]f64{1, -1, -1}
	for i in 0 ..< 3 {
		for j in 0 ..< 3 do v[i, j] = c[i] * R[i, j] * c[j]
		v[i, 3] = c[i] * im.t[i]
	}
	v[3, 3] = 1
	return
}

colmap_view :: proc(im: Colmap_Image) -> (v: Mat4) {
	d := colmap_view_f64(im)
	for i in 0 ..< 4 do for j in 0 ..< 4 do v[i, j] = f32(d[i, j])
	return
}

// Where the photo was taken, in the viewer's frame: C (-Rᵀ t).
colmap_camera_position :: proc(im: Colmap_Image) -> [3]f64 {
	R := colmap_rotation(im.q)
	c: [3]f64
	for j in 0 ..< 3 do for i in 0 ..< 3 do c[j] -= R[i, j] * im.t[i]
	return colmap_point_rub(c)
}

// The projection for a w x h render of the camera's photo (the photo scaled
// to w x h; fx and cx scale with the width, fy and cy with the height), with
// clip depth 0 at near and 1 at far as perspective's.
colmap_proj_f64 :: proc(c: Colmap_Camera, w, h: int, near, far: f64) -> (p: matrix[4, 4]f64) {
	sx, sy := f64(w) / f64(c.width), f64(h) / f64(c.height)
	fx, fy, cx, cy := c.fx * sx, c.fy * sy, c.cx * sx, c.cy * sy
	W, H := f64(w), f64(h)
	p[0, 0] = 2 * fx / W
	p[0, 2] = 1 - 2 * cx / W
	p[1, 1] = 2 * fy / H
	p[1, 2] = 2 * cy / H - 1
	p[2, 2] = far / (near - far)
	p[2, 3] = near * far / (near - far)
	p[3, 2] = -1
	return
}

colmap_proj :: proc(c: Colmap_Camera, w, h: int, near, far: f32) -> (p: Mat4) {
	d := colmap_proj_f64(c, w, h, f64(near), f64(far))
	for i in 0 ..< 4 do for j in 0 ..< 4 do p[i, j] = f32(d[i, j])
	return
}

// A point of the viewer's world through a view and projection to pixels, the
// way training's projection places a splat's centre:
// ((x/w + 1)/2 W, (1 - y/w)/2 H). ok is false behind the camera.
colmap_pixel :: proc(view, proj: matrix[4, 4]f64, p: [3]f64, w, h: int) -> (px: [2]f64, ok: bool) {
	t := view * [4]f64{p.x, p.y, p.z, 1}
	if t.z >= 0 do return {}, false
	clip := proj * t
	return {(clip.x / clip.w + 1) * 0.5 * f64(w), (1 - clip.y / clip.w) * 0.5 * f64(h)}, true
}

Colmap_Reprojection :: struct {
	images, observations: int,
	behind:               int,    // observations whose point is behind their camera
	missing:              int,    // observations naming a point points3D.txt lacks
	mean, median, p90:    f64,    // pixels, ours
	max:                  f64,
	colmap_mean:          f64,    // COLMAP's, its points' errors weighted by their tracks
	worst_image:          string, // the image with the largest mean error
	worst_mean:           f64,
	off_images:           int,    // images whose mean error is over COLMAP_OFF_PX: badly posed
	bias:                 [2]f64, // mean of ours - COLMAP's, signed: noise averages out, an offset does not
}

// A photo whose observations are this far off on average (pixels of the
// model's camera) is badly posed: training would pull the splats towards an
// image that does not line up. Home's flight has one at 26 px; the rest of its
// 676 average 1.4.
COLMAP_OFF_PX :: 4.0

// Every triangulated observation of every photo, its point projected through
// the photo's camera as training will (the view and projection in f32, as the
// GPU gets them, the arithmetic in f64), against where COLMAP saw it. view_of
// is colmap_view; the tests pass a broken one to see the check fail.
// per_image, when given (one per image), gets each image's mean error, or -1
// for an image with no triangulated observation.
colmap_reprojection :: proc(m: Colmap_Model, view_of := colmap_view, per_image: []f64 = nil) -> (r: Colmap_Reprojection) {
	pts := make(map[int]^Colmap_Point, len(m.points), context.temp_allocator)
	for &p in m.points do pts[p.id] = &p
	errs := make([dynamic]f64, context.temp_allocator)
	sum, colmap_sum: f64
	bias_sum: [2]f64
	for im, ii in m.images {
		if ii < len(per_image) do per_image[ii] = -1
		cam := colmap_camera(m, im.camera_id)
		if cam == nil do continue
		r.images += 1
		v32 := view_of(im)
		p32 := colmap_proj(cam^, cam.width, cam.height, 0.01, 1e4)
		view, proj: matrix[4, 4]f64
		for i in 0 ..< 4 do for j in 0 ..< 4 {
			view[i, j] = f64(v32[i, j])
			proj[i, j] = f64(p32[i, j])
		}
		im_sum: f64
		im_n: int
		for o in im.observations {
			if o.point_id < 0 do continue
			p, found := pts[o.point_id]
			if !found {
				r.missing += 1
				continue
			}
			px, ok := colmap_pixel(view, proj, colmap_point_rub(p.xyz), cam.width, cam.height)
			if !ok {
				r.behind += 1
				continue
			}
			e := math.sqrt((px.x - o.xy.x) * (px.x - o.xy.x) + (px.y - o.xy.y) * (px.y - o.xy.y))
			append(&errs, e)
			bias_sum += px - o.xy
			sum += e
			colmap_sum += p.error
			im_sum += e
			im_n += 1
			r.max = max(r.max, e)
		}
		if im_n > 0 && ii < len(per_image) do per_image[ii] = im_sum / f64(im_n)
		if im_n > 0 && im_sum / f64(im_n) > COLMAP_OFF_PX do r.off_images += 1
		if im_n > 0 && im_sum / f64(im_n) > r.worst_mean {
			r.worst_mean = im_sum / f64(im_n)
			r.worst_image = im.name
		}
	}
	r.observations = len(errs)
	if r.observations == 0 do return
	r.mean = sum / f64(r.observations)
	r.colmap_mean = colmap_sum / f64(r.observations)
	r.bias = bias_sum / f64(r.observations)
	slice.sort(errs[:])
	r.median = errs[r.observations / 2]
	r.p90 = errs[r.observations * 9 / 10]
	return
}

// The check's verdict: our reprojection must be COLMAP's. Our mean error
// within 5% (plus 0.02 px) of the mean COLMAP reports for the same
// observations, and no offset: the signed mean of ours - COLMAP's under 0.1
// px in x and in y (a half-pixel slip shows there clearly, where in the mean
// error it hides in noise like home's); nothing behind a camera, no point
// missing. No fixed limit in
// pixels: that is the model's quality, not our conversion's (home's flight
// averages 1.43 px). COLMAP's errors are from before undistortion, so ours
// come out a little different (home: 1.415 px, 1% under).
colmap_reprojection_ok :: proc(r: Colmap_Reprojection) -> bool {
	if r.observations == 0 || r.behind > 0 || r.missing > 0 do return false
	if abs(r.bias.x) > 0.1 || abs(r.bias.y) > 0.1 do return false
	return abs(r.mean - r.colmap_mean) <= 0.05 * r.colmap_mean + 0.02
}

colmap_free :: proc(m: Colmap_Model, allocator := context.allocator) {
	for im in m.images {
		delete(im.name, allocator)
		delete(im.observations, allocator)
	}
	delete(m.cameras, allocator)
	delete(m.images, allocator)
	delete(m.points, allocator)
	delete(m.dir, allocator)
}
