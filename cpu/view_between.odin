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
	eye :: proc(v: Mat4) -> Vec3 {
		return -Vec3{v[0, 0] * v[0, 3] + v[1, 0] * v[1, 3] + v[2, 0] * v[2, 3], v[0, 1] * v[0, 3] + v[1, 1] * v[1, 3] + v[2, 1] * v[2, 3], v[0, 2] * v[0, 3] + v[1, 2] * v[1, 3] + v[2, 2] * v[2, 3]}
	}
	near := make([]Near, few, context.temp_allocator)
	n := 0
	v := views[k]
	for o, i in views {
		if i == k || o[2, 0] * v[2, 0] + o[2, 1] * v[2, 1] + o[2, 2] * v[2, 2] < 0.5 do continue
		c := Near{linalg.length(eye(o) - eye(v)), i}
		if n == few && c.d >= near[n - 1].d do continue
		if n < few do n += 1
		j := n - 1
		for ; j > 0 && near[j - 1].d > c.d; j -= 1 do near[j] = near[j - 1]
		near[j] = c
	}
	return near[pick % n].i if n > 0 else k
}
