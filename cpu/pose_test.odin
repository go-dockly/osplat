package cpu

import "core:math"
import "core:math/rand"
import "core:testing"

@(private = "file")
random_view :: proc() -> matrix[4, 4]f64 {
	r :: rand.float64_range
	im := Colmap_Image{q = {r(-1, 1), r(-1, 1), r(-1, 1), r(-1, 1)}, t = {r(-9, 9), r(-9, 9), r(-9, 9)}}
	return colmap_view_f64(im)
}

@(test)
a_pose_goes_to_colmap_and_back :: proc(t: ^testing.T) {
	for k in 0 ..< 200 {
		v := random_view()
		if k < 3 { // half turns: w is 0
			v = 1
			for i in 0 ..< 3 do if i != k do v[i, i] = -1
		}
		q, p := colmap_pose(v)
		w := colmap_view_f64({q = q, t = p})
		for i in 0 ..< 4 do for j in 0 ..< 4 do testing.expectf(t, abs(v[i, j] - w[i, j]) < 1e-9, "%d: %v %v", k, v, w)
	}
}

@(test)
turns_there_and_back :: proc(t: ^testing.T) {
	for w in ([][3]f64{{}, {1e-5, 0, 0}, {0.01, -0.02, 0.005}, {0.5, 0.3, -0.7}}) {
		back := turn_vector(turn_matrix(w))
		for k in 0 ..< 3 do testing.expectf(t, abs(back[k] - w[k]) < 1e-9, "%v %v", w, back)
	}
}

// A camera that sees points a little off where they should be is walked to
// where it sees them right: pose_step's axes, signs & the shift's scale.
@(test)
a_camera_finds_its_place :: proc(t: ^testing.T) {
	rng := rand.create(21)
	context.random_generator = rand.default_random_generator(&rng)
	truth := random_view()
	eye: [3]f64
	for j in 0 ..< 3 do for i in 0 ..< 3 do eye[j] -= truth[i, j] * truth[i, 3]
	splats: [40]Train_Splat
	aim: [40][2]f64
	see :: proc(v: matrix[4, 4]f64, p: [3]f64) -> [3]f64 {
		o: [3]f64
		for i in 0 ..< 3 do o[i] = v[i, 0] * p.x + v[i, 1] * p.y + v[i, 2] * p.z + v[i, 3]
		return o
	}
	for &s, k in splats {
		c := [3]f64{rand.float64_range(-5, 5), rand.float64_range(-4, 4), -rand.float64_range(5, 20)}
		for j in 0 ..< 3 do for i in 0 ..< 3 do s.pos[j] += truth[i, j] * (c[i] - truth[i, 3])
		s.rot = {0, 0, 0, 1}
		aim[k] = {c.x / c.z, c.y / c.z}
	}
	off := pose_none(12)
	off.turn, off.shift = turn_matrix({0.002, -0.001, 0.0015}), {0.001, -0.002, 0.001}
	start := pose_view(off, truth)
	error :: proc(v: matrix[4, 4]f64, splats: []Train_Splat, aim: [][2]f64) -> (e: f64) {
		for s, k in splats {
			c := see(v, s.pos)
			e += math.pow(c.x / c.z - aim[k].x, 2) + math.pow(c.y / c.z - aim[k].y, 2)
		}
		return math.sqrt(e / f64(len(splats)))
	}
	p := pose_none(12)
	before := error(start, splats[:], aim[:])
	N :: 400
	for n in 0 ..< N {
		v := pose_view(p, start)
		grads: [40]Train_Grad
		at: [3]f64
		for j in 0 ..< 3 do for i in 0 ..< 3 do at[j] -= v[i, j] * v[i, 3]
		for s, k in splats {
			c := see(v, s.pos)
			d := [2]f64{c.x / c.z - aim[k].x, c.y / c.z - aim[k].y}
			g := [3]f64{d.x / c.z, d.y / c.z, -(d.x * c.x + d.y * c.y) / (c.z * c.z)}
			for j in 0 ..< 3 do for i in 0 ..< 3 do grads[k].pos[j] += v[i, j] * g[i]
		}
		pose_step(&p, v, pose_gradient(splats[:], grads[:], at), pose_rate(N / 10 + n, N + N / 10, 4))
	}
	after := error(pose_view(p, start), splats[:], aim[:])
	testing.expectf(t, after < before / 50, "off by %.3g, then %.3g", before, after)

	// never far from COLMAP's, & a gradient that is not finite does nothing
	for _ in 0 ..< 10 do pose_step(&p, start, {1, 1, 1, 1, 1, 1}, 0.01)
	w := turn_vector(p.turn)
	testing.expect(t, max(abs(w.x), abs(w.y), abs(w.z), abs(p.shift.x), abs(p.shift.y), abs(p.shift.z)) <= POSE_MOST)
	was := p
	pose_step(&p, start, {1, math.nan_f64(), 1, 1, 1, 1}, 0.01)
	testing.expect(t, p == was)
}

// Twelve cameras round a house. What they all moved together goes, what each
// moved alone stays.
@(test)
what_all_cameras_share_is_taken_out :: proc(t: ^testing.T) {
	rng := rand.create(22)
	context.random_generator = rand.default_random_generator(&rng)
	N :: 12
	views: [N]matrix[4, 4]f64
	used: [N]int
	common, own, both: [N]Pose
	W, S, G := [3]f64{0.001, -0.002, 0.0015}, [3]f64{0.02, 0.01, -0.03}, 0.001
	for k in 0 ..< N {
		used[k] = k
		q := random_view()
		a := 2 * math.PI * f64(k) / N
		eye := [3]f64{12 * math.cos(a), 5 + 2 * math.sin(3 * a), 12 * math.sin(a)}
		for i in 0 ..< 3 do q[i, 3] = -(q[i, 0] * eye.x + q[i, 1] * eye.y + q[i, 2] * eye.z)
		views[k] = q
		d := 9 + f64(k % 4)
		move := [3]f64{W.y * eye.z - W.z * eye.y, W.z * eye.x - W.x * eye.z, W.x * eye.y - W.y * eye.x} + S + G * eye
		turn, shift: [3]f64
		for i in 0 ..< 3 do for j in 0 ..< 3 {
			turn[i] += q[i, j] * W[j]
			shift[i] += q[i, j] * move[j] / d
		}
		small :: proc() -> [3]f64 {return {rand.float64_normal(0, 1e-3), rand.float64_normal(0, 1e-3), rand.float64_normal(0, 1e-3)}}
		common[k], own[k] = pose_none(d), pose_none(d)
		common[k].turn, common[k].shift = turn_matrix(turn), shift
		own[k].turn, own[k].shift = turn_matrix(small()), small()
		both[k] = pose_none(d)
		both[k].turn, both[k].shift = common[k].turn * own[k].turn, common[k].shift + own[k].shift
	}
	size :: proc(a: []Pose) -> (s: f64) {
		for p in a {
			w := turn_vector(p.turn)
			s += w.x * w.x + w.y * w.y + w.z * w.z + p.shift.x * p.shift.x + p.shift.y * p.shift.y + p.shift.z * p.shift.z
		}
		return math.sqrt(s / f64(len(a)))
	}
	was, alone := size(common[:]), size(own[:])
	pose_take_out_common(common[:], views[:], used[:])
	testing.expectf(t, size(common[:]) < 0.01 * was, "%.3g left of %.3g", size(common[:]), was)
	pose_take_out_common(own[:], views[:], used[:])
	testing.expectf(t, size(own[:]) > 0.8 * alone, "%.3g left of %.3g", size(own[:]), alone)
	pose_take_out_common(both[:], views[:], used[:])
	for k in 0 ..< N {
		a, b := turn_vector(both[k].turn), turn_vector(own[k].turn)
		for i in 0 ..< 3 do testing.expectf(t, abs(a[i] - b[i]) < 5e-5 && abs(both[k].shift[i] - own[k].shift[i]) < 5e-5, "%d: %v %v, %v %v", k, a, b, both[k].shift, own[k].shift)
	}
}

// Level cameras round a house that all look down a little more: the scene
// sinking says the same, and it is that which is taken out.
@(test)
cameras_that_all_tilt :: proc(t: ^testing.T) {
	N :: 12
	views: [N]matrix[4, 4]f64
	used: [N]int
	p: [N]Pose
	for k in 0 ..< N {
		used[k] = k
		a := 2 * math.PI * f64(k) / N
		s, c := math.sin(a), math.cos(a)
		v: matrix[4, 4]f64 = 1
		v[0, 0], v[0, 2], v[2, 0], v[2, 2] = c, -s, s, c // back is outward
		v[2, 3] = -10
		views[k] = v
		p[k] = pose_none(10)
		p[k].turn = turn_matrix({1e-3, 0, 0})
	}
	pose_take_out_common(p[:], views[:], used[:])
	for q, k in p {
		w := turn_vector(q.turn)
		testing.expectf(t, abs(q.shift.y + w.x) < 5e-5 && abs(q.shift.x - w.y) < 5e-5, "%d: %v %v", k, w, q.shift)
	}
}
