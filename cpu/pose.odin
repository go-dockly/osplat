package cpu

// --photo-poses: each training photo's camera, corrected while the splats
// train. COLMAP's poses are good to about a pixel; that pixel is a tile's
// edge smeared over all the photos that see it.
//
// A camera moved one way sees what it would if every splat moved the other
// way, and training has every splat's gradient already. So the camera's is a
// sum over them, with nothing more to be derived through the projection:
//   shift   -Σ dL/dp
//   turn    -Σ (p - eye) x dL/dp + the turn of the splat itself, from dL/dq
// SH colours look from the eye to the splat: a turn on the spot leaves that
// alone, a shift of millimetres changes it by nothing worth having, and it is
// left out (3DGS's gradient has it).
//
// The correction is kept in the photo's own axes (right, up, back) and shifts
// in shares of the distance to what the photo sees: 0.001 either way is then
// about the same number of pixels, so one rate does for both. Every photo has
// its own Adam, stepped when the photo is drawn: the fewer times that is, the
// longer its steps.

import "base:intrinsics"
import "core:math"
import "core:slice"

POSE_REACH :: 2.5e-3     // radians, or shares of the distance: what a photo's steps add up to at most, 3 pixels of a 1920 px photo
POSE_LR_MOST :: 5e-4     // a step's, however seldom a photo is drawn
POSE_LR_FALL :: 0.01     // the last step's, of the first
POSE_FROM :: 0.05        // of the run: before, the splats are too coarse to line a photo up with
POSE_MOST :: 0.02        // no camera goes farther from COLMAP's than this in any axis
@(private = "file")
BETA1 :: 0.9
@(private = "file")
BETA2 :: 0.99            // 0.999 is for thousands of steps; a photo is drawn some dozen times

Pose :: struct {
	turn:     matrix[3, 3]f64, // the camera's new axes in its old ones
	shift:    [3]f64,          // in its old axes, shares of `distance`
	distance: f64,             // metres, to what it sees
	m, v:     [6]f64,          // Adam's, turn then shift
	steps:    i64,
}

pose_none :: proc(distance: f64) -> Pose {
	return {turn = 1, distance = distance}
}

// The view matrix with the correction in it.
pose_view :: proc(p: Pose, view: matrix[4, 4]f64) -> (out: matrix[4, 4]f64) {
	// x = view w is in the old axes; the new ones are `turn`'s columns, from
	// an eye moved by `shift`
	T := intrinsics.transpose(p.turn)
	for i in 0 ..< 3 {
		for j in 0 ..< 3 do for k in 0 ..< 3 do out[i, j] += T[i, k] * view[k, j]
		for k in 0 ..< 3 do out[i, 3] += T[i, k] * (view[k, 3] - p.shift[k] * p.distance)
	}
	out[3, 3] = 1
	return
}

// What a camera at eye would gain from a turn about each world axis and from
// a shift along each (metres): dL/dturn, dL/dshift.
pose_gradient :: proc(splats: []Train_Splat, grads: []Train_Grad, eye: [3]f64) -> (g: [6]f64) {
	cross :: proc(a, b: [3]f64) -> [3]f64 {return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}}
	turn, shift: [3]f64
	for s, i in splats {
		d := grads[i]
		q, gq := [3]f64{s.rot[0], s.rot[1], s.rot[2]}, [3]f64{d.rot[0], d.rot[1], d.rot[2]}
		shift -= d.pos
		turn -= cross(s.pos - eye, d.pos) + 0.5 * (s.rot[3] * gq + cross(q, gq) - d.rot[3] * q)
	}
	return {turn.x, turn.y, turn.z, shift.x, shift.y, shift.z}
}

// One step of a photo's Adam. view: the one the gradient (pose_gradient) was
// taken at. A gradient that is not finite is skipped.
pose_step :: proc(p: ^Pose, view: matrix[4, 4]f64, world: [6]f64, lr: f64) {
	g: [6]f64
	for i in 0 ..< 3 do for j in 0 ..< 3 {
		g[i] += view[i, j] * world[j]
		g[3 + i] += view[i, j] * world[3 + j] * p.distance
	}
	for x in g do if math.is_nan(x) || math.is_inf(x) do return
	p.steps += 1
	c1, c2 := 1 - math.pow(BETA1, f64(p.steps)), 1 - math.pow(BETA2, f64(p.steps))
	d: [6]f64
	for k in 0 ..< 6 {
		p.m[k] = BETA1 * p.m[k] + (1 - BETA1) * g[k]
		p.v[k] = BETA2 * p.v[k] + (1 - BETA2) * g[k] * g[k]
		if p.v[k] > 0 do d[k] = -lr * (p.m[k] / c1) / math.sqrt(p.v[k] / c2)
	}
	// the step is in the new axes; the shift is kept in the old
	turned := p.turn * turn_matrix({d[0], d[1], d[2]})
	moved := p.shift + p.turn * [3]f64{d[3], d[4], d[5]}
	for x in turn_vector(turned) do if abs(x) > POSE_MOST do return
	for x in moved do if abs(x) > POSE_MOST do return
	p.turn, p.shift = turned, moved
}

// The rate of the first correction in a run of n steps over so many photos.
pose_rate_start :: proc(n, photos: int) -> f64 {
	drawn := (1 - POSE_FROM) * f64(n) / f64(max(photos, 1))
	mean := (1 - POSE_LR_FALL) / -math.ln(f64(POSE_LR_FALL)) // of a rate falling from 1
	return min(POSE_REACH / max(drawn * mean, 1), POSE_LR_MOST)
}

// Step s of a run of n over so many photos: 0 before POSE_FROM, then falling.
pose_rate :: proc(s, n, photos: int) -> f64 {
	from := int(POSE_FROM * f64(n))
	if s < from do return 0
	t := f64(s - from) / f64(max(n - 1 - from, 1))
	return pose_rate_start(n, photos) * math.pow(POSE_LR_FALL, t)
}

// Takes out what the corrections of `used` have in common: a turn, a shift and
// a growth of the whole scene, which the photos cannot tell from none. Left
// alone the cameras and the splats wander off together (0.13 degrees in 1,500
// steps with cameras that were right), the splats always a little behind, and
// COLMAP's points and the photos' sky masks no longer fit. Done after every
// pass over the photos, when it is a fraction of a pixel.
pose_take_out_common :: proc(poses: []Pose, views: []matrix[4, 4]f64, used: []int) {
	if len(used) < 3 do return
	to_world :: proc(v: matrix[4, 4]f64, a: [3]f64) -> (o: [3]f64) {
		for j in 0 ..< 3 do for i in 0 ..< 3 do o[j] += v[i, j] * a[i]
		return
	}
	to_camera :: proc(v: matrix[4, 4]f64, a: [3]f64) -> (o: [3]f64) {
		for i in 0 ..< 3 do for j in 0 ..< 3 do o[i] += v[i, j] * a[j]
		return
	}
	eye_of :: proc(v: matrix[4, 4]f64) -> [3]f64 {return -to_world(v, {v[0, 3], v[1, 3], v[2, 3]})}
	middle: [3]f64
	size: f64
	for i in used do middle += eye_of(views[i]) / f64(len(used))
	for i in used do size += poses[i].distance / f64(len(used))
	// the shift a common motion gives the camera at e (from the middle, in
	// sizes): x is turn, shift, growth; three rows of seven
	rows :: proc(e: [3]f64) -> [3][7]f64 {
		return {{0, e.z, -e.y, 1, 0, 0, e.x}, {-e.z, 0, e.x, 0, 1, 0, e.y}, {e.y, -e.x, 0, 0, 0, 1, e.z}}
	}
	// Least squares over what each correction does to the picture: a turn to
	// the right and a shift to the right move it the same way (all cameras
	// tilting while the scene sinks is common motion too), so their sum counts,
	// and each by itself hardly.
	A: [7][8]f64
	for i in used {
		p := poses[i]
		have: [6]f64 // in the camera's axes: turn, shift
		row: [6][7]f64
		w := turn_vector(p.turn)
		e := rows((eye_of(views[i]) - middle) / size)
		for r in 0 ..< 3 {
			have[r], have[3 + r] = w[r], p.shift[r]
			for k in 0 ..< 3 {
				row[r][k] = views[i][r, k]
				for c in 0 ..< 7 do row[3 + r][c] += views[i][r, k] * e[k][c] * size / p.distance
			}
		}
		// two of the six, and what each counts
		Count :: struct {x, y: int, f, g: f64}
		for c in ([6]Count{
			{3, 1, 1, -1},           // shift right, less the turn about up
			{4, 0, 1, 1},            // shift up, and the turn about right
			{5, 5, 0.35, 0},         // nearer, seen at the picture's edges
			{2, 2, 0.35, 0},         // rolled, as well
			{3, 3, 0.05, 0},         // and, so that turn and shift are both settled,
			{4, 4, 0.05, 0},         // the shifts by themselves
		}) {
			x, y, f, g := c.x, c.y, c.f, c.g
			want := f * have[x] + g * have[y]
			for a in 0 ..< 7 {
				ra := f * row[x][a] + g * row[y][a]
				for b in 0 ..< 7 do A[a][b] += ra * (f * row[x][b] + g * row[y][b])
				A[a][7] += ra * want
			}
		}
	}
	for k in 0 ..< 7 do A[k][k] += 1e-9 * f64(len(used)) // cameras in one spot say nothing of growth
	x: [7]f64
	for k in 0 ..< 7 { // it is symmetric and positive: no pivoting
		for r in k + 1 ..< 7 {
			f := A[r][k] / A[k][k]
			for c in k ..< 8 do A[r][c] -= f * A[k][c]
		}
	}
	for k := 6; k >= 0; k -= 1 {
		x[k] = A[k][7]
		for c in k + 1 ..< 7 do x[k] -= A[k][c] * x[c]
		x[k] /= A[k][k]
	}
	for i in used {
		p := &poses[i]
		shift: [3]f64
		for row, k in rows((eye_of(views[i]) - middle) / size) do for c in 0 ..< 7 do shift[k] += row[c] * x[c]
		p.turn = turn_matrix(-to_camera(views[i], {x[0], x[1], x[2]})) * p.turn
		p.shift -= to_camera(views[i], shift) * size / p.distance
	}
}

// A turn by |w| about w.
turn_matrix :: proc(w: [3]f64) -> matrix[3, 3]f64 {
	a := math.sqrt(w.x * w.x + w.y * w.y + w.z * w.z)
	if a < 1e-12 do return matrix[3, 3]f64{1, -w.z, w.y, w.z, 1, -w.x, -w.y, w.x, 1}
	n := w / a
	s, c := math.sin(a), math.cos(a)
	d := 1 - c
	return matrix[3, 3]f64{
		c + n.x * n.x * d, n.x * n.y * d - n.z * s, n.x * n.z * d + n.y * s,
		n.y * n.x * d + n.z * s, c + n.y * n.y * d, n.y * n.z * d - n.x * s,
		n.z * n.x * d - n.y * s, n.z * n.y * d + n.x * s, c + n.z * n.z * d,
	}
}

// Its inverse, for turns well under a half circle.
turn_vector :: proc(R: matrix[3, 3]f64) -> [3]f64 {
	w := [3]f64{R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]} / 2
	s := math.sqrt(w.x * w.x + w.y * w.y + w.z * w.z)
	if s < 1e-12 do return w
	return w * (math.asin(min(s, 1)) / s)
}

// How far off the solid things in a photo are: the median depth of COLMAP's
// points in it; `otherwise` if it has none.
pose_distance :: proc(m: Colmap_Model, im: Colmap_Image, points: map[int][3]f64, otherwise: f64) -> f64 {
	view := colmap_view_f64(im)
	depth := make([dynamic]f64, 0, len(im.observations), context.temp_allocator)
	for o in im.observations {
		p := points[o.point_id] or_continue
		z := -(view[2, 0] * p.x + view[2, 1] * p.y + view[2, 2] * p.z + view[2, 3])
		if z > 0 do append(&depth, z)
	}
	if len(depth) == 0 do return otherwise
	slice.sort(depth[:])
	return depth[len(depth) / 2]
}

// A view matrix as COLMAP writes a pose: world to camera, both RDF.
colmap_pose :: proc(view: matrix[4, 4]f64) -> (q: [4]f64, t: [3]f64) {
	c := [3]f64{1, -1, -1}
	R: matrix[3, 3]f64
	for i in 0 ..< 3 {
		for j in 0 ..< 3 do R[i, j] = c[i] * view[i, j] * c[j]
		t[i] = c[i] * view[i, 3]
	}
	// from the largest of the four, so that none is divided by nearly nothing
	d := [4]f64{R[0, 0] + R[1, 1] + R[2, 2], R[0, 0] - R[1, 1] - R[2, 2], R[1, 1] - R[0, 0] - R[2, 2], R[2, 2] - R[0, 0] - R[1, 1]}
	k := 0
	for x, i in d do if x > d[k] do k = i
	r := 2 * math.sqrt(1 + d[k])
	a := [3]f64{R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]} / r
	switch k {
	case 0: q = {r / 4, a.x, a.y, a.z}
	case 1: q = {a.x, r / 4, (R[0, 1] + R[1, 0]) / r, (R[0, 2] + R[2, 0]) / r}
	case 2: q = {a.y, (R[0, 1] + R[1, 0]) / r, r / 4, (R[1, 2] + R[2, 1]) / r}
	case 3: q = {a.z, (R[0, 2] + R[2, 0]) / r, (R[1, 2] + R[2, 1]) / r, r / 4}
	}
	if q[0] < 0 do q = -q
	return
}
