package collector

import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:os"
import "core:strings"
import "core:testing"

@(private = "file")
mat_mul :: proc(a, b: Mat3) -> (c: Mat3) {
	for i in 0 ..< 3 do for j in 0 ..< 3 do for k in 0 ..< 3 do c[i][j] += a[i][k] * b[k][j]
	return
}

@(private = "file")
write_pose :: proc(b: ^strings.Builder, id: int, r: Mat3, c: Vec3, name: string) {
	q, t := quat_from_mat(r), turn(r, c) * -1
	fmt.sbprintf(b, "%d", id)
	for x in ([7]f64{q[0], q[1], q[2], q[3], t[0], t[1], t[2]}) do fmt.sbprintf(b, " %s", digits(x, 17))
	fmt.sbprintf(b, " 1 %s\n\n", name)
}

// A drone flight in a true world (metres, z up), hidden in a COLMAP-like
// model frame: rotated, scaled by 1/k and shifted. Cameras are level (no roll)
// and pitched down; height is `height(i)`. Gives the model's images.txt, the
// manifest with telemetry heights, and the true camera centres.
@(private)
synthetic_flight :: proc(n: int, turning: bool, k: f64, height: proc(i: int) -> f64) -> (images: string, m: Manifest, truth: []Vec3) {
	state := rand.create(7)
	gen := rand.default_random_generator(&state)
	axis := unit({rand.float64(gen) - 0.5, rand.float64(gen) - 0.5, rand.float64(gen) - 0.5}) * math.sin(f64(1.1))
	hide := mat_from_quat({math.cos(f64(1.1)), axis[0], axis[1], axis[2]})
	b := strings.builder_make()
	strings.write_string(&b, "# Image list\n")
	truth = make([]Vec3, n)
	for i in 0 ..< n {
		c := Vec3{f64(i) * 0.5, 0, height(i)}
		f := Vec3{0, 1, 0}
		if turning {
			a := 2 * math.PI * f64(i) / f64(n) * 1.5
			c = {25 * math.cos(a), 25 * math.sin(a), height(i)}
			f = {-math.cos(a), -math.sin(a), 0} // towards the house at the origin
		}
		pitch := 0.3 + 0.4 * f64(i % 7) / 7 // 17..40 degrees down
		f = unit(f * math.cos(pitch) + {0, 0, -math.sin(pitch)})
		right := unit(cross(f, {0, 0, 1})) // horizontal: no roll
		name := fmt.aprintf("dji_0001_x_%06d.jpg", i)
		write_pose(&b, i + 1, mat_mul({right, cross(f, right), f}, transposed(hide)), turn(hide, c) * (1 / k) + {3, -7, 11}, name)
		append(&m.frames, Frame_Record{path = fmt.aprintf("images/%s", name), source = "DJI_0001.MP4", timestamp_ms = i64(i) * 250})
		truth[i] = c
	}
	// telemetry: 1 Hz, 0.1 m resolution, like the Mini's
	heights := make([dynamic]Height_Sample)
	for ms := 0; ms <= n * 250; ms += 1000 do append(&heights, Height_Sample{i64(ms), math.round(height(min(ms / 250, n - 1)) * 10) / 10})
	append(&m.sources, Source_Record{path = "DJI_0001.MP4", width = 1920, height = 1080, telemetry = Telemetry{format = "dji", f_number = 1.7, heights = heights[:]}})
	return strings.to_string(b), m, truth
}

@(private = "file")
aligned :: proc(t: ^testing.T, images: string, m: Manifest) -> (a: Alignment, poses: []Pose) {
	dir := test_dir(t)
	defer os.remove_all(dir)
	put(t, join(dir, "images.txt"), images)
	err: Error
	poses, err = read_poses(dir)
	testing.expect(t, err == nil, why(err))
	a, err = compute_alignment(dir, m)
	testing.expect(t, err == nil, why(err))
	return
}

@(test)
an_orbit_is_upright_and_in_metres :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	images, m, truth := synthetic_flight(200, true, 3.7, proc(i: int) -> f64 {return 4 + 6 * math.sin(f64(i) / 15)}) // -2..10 m around take-off
	a, poses := aligned(t, images, m)
	testing.expect_value(t, len(poses), 200)
	testing.expectf(t, a.metric && a.up_from == "level cameras" && a.camera_roll_rms_deg <= 0.01, "%v", a)
	testing.expectf(t, abs(a.sim3.scale - 3.7) <= 0.05, "scale %v", a.sim3.scale)
	testing.expect_value(t, a.centre, "where the cameras look")
	testing.expectf(t, abs(a.flight_radius_p90 - 25) <= 0.5, "radius %v", a.flight_radius_p90)
	// y = -height above take-off
	for p, i in poses {
		y := apply(a.sim3, p.c)[1]
		testing.expectf(t, abs(y + truth[i][2]) <= 0.15, "camera %d at y %v, want %v", i, y, -truth[i][2])
	}
	// Telemetry heights are rounded to 0.1 m and sampled at 1 Hz: the scale
	// comes out within about half a percent.
	d, want := norm(apply(a.sim3, poses[0].c) - apply(a.sim3, poses[100].c)), norm(truth[0] - truth[100])
	testing.expectf(t, abs(d - want) <= 0.01 * want, "distance %v m, want %v", d, want)
}

@(test)
without_telemetry_upright_but_unscaled :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	images, m, truth := synthetic_flight(120, true, 2, proc(i: int) -> f64 {return 5 + f64(i % 10)})
	m.sources[0].telemetry = nil
	a, poses := aligned(t, images, m)
	testing.expectf(t, !a.metric && a.sim3.scale == 1 && strings.contains(a.note, "no telemetry"), "%v", a)
	// heights differ by the true differences / 2
	dy, want := apply(a.sim3, poses[3].c)[1] - apply(a.sim3, poses[0].c)[1], -(truth[3][2] - truth[0][2]) / 2
	testing.expectf(t, abs(dy - want) <= 1e-6, "dy %v, want %v", dy, want)
}

@(test)
a_straight_flight_uses_the_mean_up :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	images, m, _ := synthetic_flight(120, false, 1, proc(i: int) -> f64 {return 3 + f64(i) / 10})
	a, poses := aligned(t, images, m)
	testing.expect(t, strings.has_prefix(a.up_from, "mean camera up"), a.up_from)
	testing.expect_value(t, a.centre, "the cameras' centroid") // parallel views have no common target
	// tilted by the mean pitch, but the right way up: it climbs
	testing.expect(t, apply(a.sim3, poses[119].c)[1] < apply(a.sim3, poses[0].c)[1])
}

@(test)
one_height_gives_no_scale :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	images, m, _ := synthetic_flight(120, true, 2, proc(i: int) -> f64 {return 5})
	a, _ := aligned(t, images, m)
	testing.expectf(t, !a.metric && strings.contains(a.note, "too little"), "%v", a)
}

// As on missions/home: a fifth of the frames from a crash (the camera rolled
// 60-180°, the drone on its side or upside down) and one camera COLMAP put
// hundreds of units away. Without dropping them, up came out 15° off and the
// height fit had r = 0.11.
@(test)
a_crash_does_not_tilt_it :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	images, m, truth := synthetic_flight(200, true, 2.8, proc(i: int) -> f64 {return 4 + 6 * math.sin(f64(i) / 15)})
	_, poses := aligned(t, images, m)
	b := strings.builder_make()
	strings.write_string(&b, images)
	for k in 0 ..< 50 {
		roll := math.to_radians(60 + f64(k % 5) * 30) // about the view axis
		c := poses[k * 4].c
		if k == 0 do roll, c = 0, c + {120, -80, 260} // level but misplaced
		r := mat_mul({{math.cos(roll), -math.sin(roll), 0}, {math.sin(roll), math.cos(roll), 0}, {0, 0, 1}}, poses[k * 4].r)
		name := fmt.aprintf("dji_0001_crash_%03d.jpg", k)
		write_pose(&b, 1000 + k, r, c, name)
		append(&m.frames, Frame_Record{path = fmt.aprintf("images/%s", name), source = "DJI_0001.MP4", timestamp_ms = i64(k * 4) * 250})
	}
	a, _ := aligned(t, strings.to_string(b), m)
	testing.expectf(t, a.level_cameras == 201 && a.cameras == 250 && a.camera_roll_rms_deg <= 0.01, "%v", a)
	testing.expectf(t, a.metric && abs(a.sim3.scale - 2.8) / 2.8 <= 0.01, "%v", a)
	testing.expectf(t, abs(a.flight_radius_p90 - 25) <= 0.5, "radius %v", a.flight_radius_p90)
	for p, i in poses do testing.expect(t, abs(apply(a.sim3, p.c)[1] + truth[i][2]) <= 0.2)
}

// Rolls of 15° and 60° together tilt the first answer: only once the wild ones
// are gone do the others stand out.
@(test)
rolled_cameras_go_in_rounds :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	images, m, _ := synthetic_flight(200, true, 1, proc(i: int) -> f64 {return 5})
	_, poses := aligned(t, images, m)
	up, _, _, _ := estimate_up(poses)
	for &p, i in poses do if i < 30 {
		roll := math.to_radians(f64(60 if i < 20 else 15))
		p.r = mat_mul({{math.cos(roll), -math.sin(roll), 0}, {math.sin(roll), math.cos(roll), 0}, {0, 0, 1}}, p.r)
	}
	got, roll, level, keep := estimate_up(poses)
	kept := 0
	for k in keep do if k do kept += 1
	testing.expectf(t, level && kept == 170 && roll < 0.01 && dot(up, got) > 1 - 1e-9, "%d kept, %v° rms", kept, roll)
}

// A third of the cameras at wild heights, though not far enough to be left out
// as misplaced: least squares alone would follow them.
@(test)
wild_heights_do_not_drag_the_scale :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	m: Manifest
	heights := make([]Height_Sample, 90)
	poses := make([]Pose, 90)
	for i in 0 ..< 90 {
		h := 2 + f64(i) / 10
		heights[i] = {i64(i) * 250, h}
		name := fmt.aprintf("%02d.jpg", i)
		poses[i] = {name = name, c = {0, 0, h / 3 + (60 if i >= 60 else 0)}}
		append(&m.frames, Frame_Record{path = fmt.aprintf("images/%s", name), source = "a", timestamp_ms = i64(i) * 250})
	}
	append(&m.sources, Source_Record{path = "a", telemetry = Telemetry{heights = heights}})
	fit, no_fit := fit_heights(poses, {0, 0, 1}, m)
	testing.expectf(t, no_fit == "" && abs(fit.slope - 3) < 1e-9 && abs(fit.offset) < 1e-9 && fit.n == 60, "%v %s", fit, no_fit)
}

@(test)
eigenvectors :: proc(t: ^testing.T) {
	values, vectors := eigen_symmetric({{2, 1, 0}, {1, 2, 0}, {0, 0, 5}})
	testing.expectf(t, abs(values[0] - 1) < 1e-9 && abs(values[1] - 3) < 1e-9 && abs(values[2] - 5) < 1e-9, "%v", values)
	testing.expectf(t, abs(abs(vectors[0][0]) - math.sqrt(f64(0.5))) < 1e-9 && abs(vectors[0][0] + vectors[0][1]) < 1e-9, "%v", vectors)
}

@(test)
the_shortest_rotation :: proc(t: ^testing.T) {
	for v in ([]Vec3{{0, 1, 0}, {0, -1, 0}, {1, 2, 3}, {-0.2, 0.9, -0.1}}) {
		a := unit(v)
		r := rotation_between(a, {0, -1, 0})
		testing.expectf(t, norm(turn(r, a) - {0, -1, 0}) < 1e-9, "%v", a)
		same := mat_mul(mat_from_quat(quat_from_mat(r)), transposed(r))
		for i in 0 ..< 3 do testing.expectf(t, same[i][i] > 1 - 1e-9, "quaternion round trip of %v", a)
	}
}

@(test)
a_transform_file_comes_back :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	dir := test_dir(t)
	defer os.remove_all(dir)
	s := Sim3{3.7, {0.1, 0.2, 0.3, 1.0 / 3}, {1, -2, 1e-7}}
	put(t, join(dir, "a.sim3"), sim3_text(s))
	got, err := read_sim3(join(dir, "a.sim3"))
	testing.expect(t, err == nil && got == s)
	testing.expect_value(t, sim3_text({3.7, {0.5, 0.5, 0.5, 0.5}, {1, -2, 3}}), "3.7000000000000002 0.5 0.5 0.5 0.5 1 -2 3")
	other := s
	other.translation[1] += 1e-12
	testing.expect(t, same_sim3(s, other), "another processor's rounding")
	other.translation[1] += 1e-5
	testing.expect(t, !same_sim3(s, other), "another alignment")
}
