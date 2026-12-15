package cpu

// The COLMAP reader and the pose conversion against a model made the way
// COLMAP makes one: cameras posed in COLMAP's frames (world y down, camera
// RDF), points seen through its pinhole u = fx x/z + cx, the files written in
// its text format. Nothing here goes through colmap.odin's conversion, so a
// wrong axis there shows as pixels.

import "core:fmt"
import "core:math"
import "core:math/linalg"
import "core:strings"
import "core:testing"

@(private = "file")
V3 :: [3]f64

// world to camera for a camera at c looking at target; rows are the camera's
// x, y, z axes in COLMAP's world. Which way x points does not matter here,
// only that it is a rotation (det +1) with z forward.
@(private = "file")
pose_rdf :: proc(c, target: V3) -> (R: matrix[3, 3]f64, t: V3) {
	z := linalg.normalize(target - c)
	x := linalg.normalize(linalg.cross(z, V3{0, -1, 0}))
	y := linalg.cross(z, x)
	R = matrix[3, 3]f64{
		x.x, x.y, x.z,
		y.x, y.y, y.z,
		z.x, z.y, z.z,
	}
	t = -(R * c)
	return
}

// rotation matrix to COLMAP's (w, x, y, z), Shepperd's method
@(private = "file")
quat_of :: proc(R: matrix[3, 3]f64) -> [4]f64 {
	tr := R[0, 0] + R[1, 1] + R[2, 2]
	if tr > 0 {
		s := 2 * math.sqrt(tr + 1)
		return {0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s}
	}
	if R[0, 0] > R[1, 1] && R[0, 0] > R[2, 2] {
		s := 2 * math.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2])
		return {(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s}
	}
	if R[1, 1] > R[2, 2] {
		s := 2 * math.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2])
		return {(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s}
	}
	s := 2 * math.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1])
	return {(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s}
}

@(private = "file")
Synth :: struct {
	cameras, images, points: string,
}

// A drone's orbit: 12 photos 30 m out and 20 m up (y = -20: COLMAP's y is
// down) round a 20 x 6 x 20 m block of 200 points, one PINHOLE camera with
// its principal point off the middle. noise is the observations' error in
// pixels (a fixed pattern, so the test does not wander); points3D.txt gets
// each point's true mean error over its track, as COLMAP writes it.
@(private = "file")
synth_model :: proc(noise: f64) -> Synth {
	W, H := 3750, 2109
	fx, fy, cx, cy := 2811.74, 2811.74, 1871.25, 1060.5
	cam := fmt.tprintf("# Camera list\n# Number of cameras: 1\n1 PINHOLE %d %d %.17g %.17g %.17g %.17g\n", W, H, fx, fy, cx, cy)

	N :: 200
	pts: [N]V3
	for i in 0 ..< N {
		a := f64(i)
		pts[i] = {10 * math.sin(a * 1.7), -3 - 3 * math.sin(a * 0.37), 10 * math.cos(a * 2.3)}
	}
	err_sum: [N]f64
	err_n: [N]int
	tracks: [N]strings.Builder
	for i in 0 ..< N do strings.builder_init(&tracks[i], context.temp_allocator)

	img := strings.builder_make(context.temp_allocator)
	strings.write_string(&img, "# Image list with two lines of data per image:\n#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
	for k in 0 ..< 12 {
		ang := f64(k) * math.TAU / 12
		c := V3{30 * math.cos(ang), -20, 30 * math.sin(ang)}
		R, t := pose_rdf(c, {1, -2, 0.5})
		q := quat_of(R)
		if k % 2 == 1 do q = -q // q and -q are the same rotation
		fmt.sbprintf(&img, "%d %.17g %.17g %.17g %.17g %.17g %.17g %.17g 1 frame %04d.jpg\n", k + 1, q[0], q[1], q[2], q[3], t.x, t.y, t.z, k)
		if k == 5 {
			// a photo that saw no triangulated point: an empty second line
			strings.write_string(&img, "\n")
			continue
		}
		first := true
		for p, i in pts {
			x := R * p + t
			if x.z <= 0 do continue
			u := fx * x.x / x.z + cx
			v := fy * x.y / x.z + cy
			if u < 0 || v < 0 || u > f64(W) || v > f64(H) do continue
			du := noise * math.sin(f64(i * 7 + k * 3))
			dv := noise * math.cos(f64(i * 5 + k * 11))
			err_sum[i] += math.sqrt(du * du + dv * dv)
			err_n[i] += 1
			if !first do strings.write_string(&img, " ")
			first = false
			fmt.sbprintf(&img, "%.17g %.17g %d", u + du, v + dv, i + 1)
			fmt.sbprintf(&tracks[i], " %d 0", k + 1)
		}
		strings.write_string(&img, " 100.5 200.5 -1\n") // an untriangulated keypoint
	}

	pt := strings.builder_make(context.temp_allocator)
	strings.write_string(&pt, "# 3D point list\n")
	for p, i in pts {
		if err_n[i] == 0 do continue
		fmt.sbprintf(&pt, "%d %.17g %.17g %.17g 128 64 32 %.17g%s\n", i + 1, p.x, p.y, p.z, err_sum[i] / f64(err_n[i]), strings.to_string(tracks[i]))
	}
	return {cam, strings.to_string(img), strings.to_string(pt)}
}

@(private = "file")
parse_synth :: proc(t: ^testing.T, s: Synth) -> (m: Colmap_Model, ok: bool) {
	err: string
	m.cameras, err = parse_colmap_cameras(s.cameras, context.temp_allocator)
	testing.expect(t, err == "", err)
	m.images, err = parse_colmap_images(s.images, context.temp_allocator)
	testing.expect(t, err == "", err)
	m.points, err = parse_colmap_points(s.points, context.temp_allocator)
	testing.expect(t, err == "", err)
	return m, err == ""
}

@(test)
colmap_parse :: proc(t: ^testing.T) {
	m, ok := parse_synth(t, synth_model(0))
	if !ok do return
	testing.expect_value(t, len(m.cameras), 1)
	testing.expect_value(t, m.cameras[0].width, 3750)
	testing.expect_value(t, m.cameras[0].cx, 1871.25)
	testing.expect_value(t, len(m.images), 12)
	testing.expect_value(t, m.images[0].name, "frame 0000.jpg") // a name with a space
	testing.expect_value(t, len(m.images[5].observations), 0)
	testing.expect_value(t, m.images[11].id, 12)
	last := m.images[0].observations[len(m.images[0].observations) - 1]
	testing.expect(t, last.point_id == -1 && last.xy == {100.5, 200.5})

	// the last image without its trailing empty line, and without a newline
	s := synth_model(0)
	trimmed := strings.trim_right(s.images, "\n")
	ims, err := parse_colmap_images(trimmed, context.temp_allocator)
	testing.expect(t, err == "" && len(ims) == 12, err)

	_, cerr := parse_colmap_cameras("1 SIMPLE_RADIAL 1920 1080 1412 960 540 0.0357\n", context.temp_allocator)
	testing.expect(t, strings.contains(cerr, "image_undistorter"), cerr)
	sp, serr := parse_colmap_cameras("3 SIMPLE_PINHOLE 100 50 80 50 25\n", context.temp_allocator)
	testing.expect(t, serr == "" && sp[0].fx == 80 && sp[0].fy == 80 && sp[0].cy == 25, serr)
}

@(test)
colmap_rotation_convention :: proc(t: ^testing.T) {
	// a quarter turn about z, (w, x, y, z) = (cos 45°, 0, 0, sin 45°): x goes to y
	h := math.sqrt(f64(0.5))
	R := colmap_rotation({h, 0, 0, h})
	v := R * V3{1, 0, 0}
	testing.expect(t, abs(v.x) < 1e-12 && abs(v.y - 1) < 1e-12 && abs(v.z) < 1e-12)
	// unnormalised and negated, the same
	R2 := colmap_rotation({-2 * h, 0, 0, -2 * h})
	for i in 0 ..< 3 do for j in 0 ..< 3 do testing.expect(t, abs(R[i, j] - R2[i, j]) < 1e-12)
}

@(test)
colmap_reprojects :: proc(t: ^testing.T) {
	m, ok := parse_synth(t, synth_model(0))
	if !ok do return
	r := colmap_reprojection(m)
	testing.expectf(t, r.observations > 1000 && r.images == 12, "%d observations in %d images", r.observations, r.images)
	testing.expectf(t, r.max < 2e-3, "exact observations reproject within f32: max %g px", r.max)
	testing.expect(t, colmap_reprojection_ok(r))

	// with noise, ours is COLMAP's
	m, ok = parse_synth(t, synth_model(0.6))
	if !ok do return
	r = colmap_reprojection(m)
	testing.expectf(t, abs(r.mean - r.colmap_mean) < 1e-3, "mean %g px, COLMAP's %g", r.mean, r.colmap_mean)
	testing.expect(t, colmap_reprojection_ok(r))
}

// The check must fail when the conversion breaks.
@(test)
colmap_check_fails_when_broken :: proc(t: ^testing.T) {
	m, ok := parse_synth(t, synth_model(0.3))
	if !ok do return
	testing.expect(t, colmap_reprojection_ok(colmap_reprojection(m)))

	// the camera not turned into RUB (R and t as COLMAP's, the points turned)
	no_flip :: proc(im: Colmap_Image) -> (v: Mat4) {
		R := colmap_rotation(im.q)
		for i in 0 ..< 3 {
			for j in 0 ..< 3 do v[i, j] = f32(R[i, j])
			v[i, 3] = f32(im.t[i])
		}
		v[3, 3] = 1
		return
	}
	r := colmap_reprojection(m, no_flip)
	testing.expectf(t, !colmap_reprojection_ok(r), "no flip must fail: median %g px, %d behind", r.median, r.behind)

	// the rotation's transpose (camera to world read as world to camera)
	transposed :: proc(im: Colmap_Image) -> Mat4 {
		q := im.q
		q.yzw = -q.yzw
		return colmap_view(Colmap_Image{q = q, t = im.t})
	}
	r = colmap_reprojection(m, transposed)
	testing.expectf(t, !colmap_reprojection_ok(r), "transposed must fail: median %g px", r.median)

	// half a pixel off: the principal point read as a pixel index
	m.cameras[0].cx -= 0.5
	m.cameras[0].cy -= 0.5
	r = colmap_reprojection(m)
	testing.expectf(t, !colmap_reprojection_ok(r), "half a pixel must fail: mean %g px, COLMAP's %g", r.mean, r.colmap_mean)

	// and at home's noise (COLMAP's mean 1.43 px), where it hides better
	m, ok = parse_synth(t, synth_model(1.6))
	if !ok do return
	r = colmap_reprojection(m)
	testing.expectf(t, colmap_reprojection_ok(r), "noisy model must pass: mean %g px, COLMAP's %g", r.mean, r.colmap_mean)
	m.cameras[0].cx -= 0.5
	m.cameras[0].cy -= 0.5
	r = colmap_reprojection(m)
	testing.expectf(t, !colmap_reprojection_ok(r), "half a pixel in noise must fail: mean %g px, COLMAP's %g", r.mean, r.colmap_mean)
}

// One badly posed photo is counted, and does not fail the check.
@(test)
colmap_counts_off_photos :: proc(t: ^testing.T) {
	m, ok := parse_synth(t, synth_model(0.3))
	if !ok do return
	testing.expect_value(t, colmap_reprojection(m).off_images, 0)
	// photo 3 moved 2 m sideways after COLMAP placed it: its observations stay
	m.images[2].t.x += 2
	r := colmap_reprojection(m)
	testing.expect_value(t, r.off_images, 1)
	testing.expect_value(t, r.worst_image, "frame 0002.jpg")
}

// A scaled render keeps the photo's geometry: a point at pixel (u, v) of the
// photo lands at (u, v) times the scale.
@(test)
colmap_proj_scales :: proc(t: ^testing.T) {
	m, ok := parse_synth(t, synth_model(0))
	if !ok do return
	cam := m.cameras[0]
	im := m.images[0]
	view := colmap_view_f64(im)
	full := colmap_proj_f64(cam, cam.width, cam.height, 0.01, 1e4)
	half := colmap_proj_f64(cam, 1875, 1055, 0.01, 1e4)
	for o in im.observations {
		if o.point_id < 0 do continue
		p := colmap_point_rub(m.points[0].xyz)
		for q in m.points do if q.id == o.point_id do p = colmap_point_rub(q.xyz)
		a, aok := colmap_pixel(view, full, p, cam.width, cam.height)
		b, bok := colmap_pixel(view, half, p, 1875, 1055)
		testing.expect(t, aok && bok)
		testing.expect(t, abs(b.x - a.x * 1875 / 3750) < 1e-6 && abs(b.y - a.y * 1055 / 2109) < 1e-6)
	}
	// the camera's position: the view sends it to the origin
	c := colmap_camera_position(im)
	o := view * [4]f64{c.x, c.y, c.z, 1}
	testing.expect(t, abs(o.x) < 1e-9 && abs(o.y) < 1e-9 && abs(o.z) < 1e-9)
}
