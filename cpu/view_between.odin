package cpu

import "core:math"
import "core:math/linalg"

// A camera from which nothing was photographed: t of the way from view a to
// view b (world to camera, looking along -z), turned as far, then `back` behind
// that.
view_between :: proc(a, b: Mat4, t, back: f32) -> Mat4 {
	parts :: proc(v: Mat4) -> (q: quaternion128, eye: Vec3) {
		R := matrix[3, 3]f32{v[0, 0], v[0, 1], v[0, 2], v[1, 0], v[1, 1], v[1, 2], v[2, 0], v[2, 1], v[2, 2]}
		return linalg.quaternion_from_matrix3_f32(R), -(linalg.transpose(R) * Vec3{v[0, 3], v[1, 3], v[2, 3]})
	}
	qa, ea := parts(a)
	qb, eb := parts(b)
	R := linalg.matrix3_from_quaternion_f32(linalg.quaternion_slerp_f32(qa, qb, t))
	eye := math.lerp(ea, eb, t) + back * Vec3{R[2, 0], R[2, 1], R[2, 2]}
	at := -(R * eye)
	return {
		R[0, 0], R[0, 1], R[0, 2], at.x,
		R[1, 0], R[1, 1], R[1, 2], at.y,
		R[2, 0], R[2, 1], R[2, 2], at.z,
		0, 0, 0, 1,
	}
}

// Of the views in `views`, one of the `few` that stand nearest to view k & look
// within 60 degrees of where it looks; pick chooses. k itself if there is none.
view_neighbour :: proc(views: []Mat4, k, few, pick: int) -> int {
	Near :: struct {
		d: f32,
		i: int,
	}
	near := make([]Near, few, context.temp_allocator)
	n := 0
	v := views[k]
	for o, i in views {
		if i == k || o[2, 0] * v[2, 0] + o[2, 1] * v[2, 1] + o[2, 2] * v[2, 2] < 0.5 do continue
		c := Near{linalg.length(view_eye(o) - view_eye(v)), i}
		if n == few && c.d >= near[n - 1].d do continue
		if n < few do n += 1
		j := n - 1
		for ; j > 0 && near[j - 1].d > c.d; j -= 1 do near[j] = near[j - 1]
		near[j] = c
	}
	return near[pick % n].i if n > 0 else k
}

// Where a view (world to camera) stands.
view_eye :: proc(v: Mat4) -> Vec3 {
	return -Vec3{
		v[0, 0] * v[0, 3] + v[1, 0] * v[1, 3] + v[2, 0] * v[2, 3],
		v[0, 1] * v[0, 3] + v[1, 1] * v[1, 3] + v[2, 1] * v[2, 3],
		v[0, 2] * v[0, 3] + v[1, 2] * v[1, 3] + v[2, 2] * v[2, 3],
	}
}

// A camera that looks at what one at `eye` saw, target, from elsewhere: turned
// round it by `turn` & raised by `lift`, both in radians, `far` times as far
// away. It stays between 5 degrees above the target's level (or as low as eye
// was) & 80.
view_around :: proc(eye, target, up: Vec3, turn, lift, far: f32) -> Mat4 {
	d := eye - target
	dist := max(linalg.length(d), 1e-6)
	u := linalg.normalize(up)
	level := d - linalg.dot(d, u) * u
	if linalg.length(level) < 1e-3 * dist { // straight down: any side is as good
		side := Vec3{1, 0, 0} if abs(u.x) < 0.8 else Vec3{0, 0, 1}
		level = side - linalg.dot(side, u) * u
	}
	level = linalg.normalize(level)
	was := math.asin(clamp(linalg.dot(d, u) / dist, -1, 1))
	e := clamp(was + lift, min(was, math.to_radians(f32(5))), math.to_radians(f32(80)))
	level = level * math.cos(turn) + linalg.cross(u, level) * math.sin(turn)
	return look_at(target + (level * math.cos(e) + u * math.sin(e)) * dist * far, target, u)
}
