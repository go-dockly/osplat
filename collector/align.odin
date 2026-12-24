package collector

import "core:fmt"
import "core:math"
import "core:slice"
import "core:strconv"
import "core:strings"

// Aligning a COLMAP model with the world. COLMAP's frame has no up and no
// unit: the scene comes out tilted and at an arbitrary scale. sandtable (and
// any game camera) needs up = +Y and metres. Drone footage carries both:
//
//   - up: a gimbal keeps the camera from rolling, so every camera's right
//     axis lies in the horizontal plane; up is the direction perpendicular
//     to all of them (the smallest eigenvector of the sum of their outer
//     products). Cameras that did roll (a crash: the drone on its side)
//     are dropped, repeatedly, until the rest agree. The cameras' mean up
//     vector only picks its sign. This needs
//     the flight to have turned: with one heading the right axes are all
//     parallel, and up is the mean camera up instead, tilted by the pitch.
//   - scale: the telemetry's height above take-off against the level
//     cameras' heights along that up. The fit starts from the median of
//     pairwise slopes, so a camera COLMAP put hundreds of units away (the
//     frame after a crash) cannot drag it, then refines by least squares
//     without outliers. It also sets the origin: take-off height is 0.
//
// The result is a similarity transform x' = s R x + t in the frame of the
// splat PLY (x right, y down, z forward, which sandtable turns into y up),
// written for colmap model_transformer. Whatever trains on recon/undistorted
// is in this frame already: a trained splat is never aligned again.

@(private)
Vec3 :: [3]f64
@(private)
Mat3 :: [3]Vec3 // rows
@(private)
Quat :: [4]f64 // w, x, y, z: COLMAP's and the PLY's order

@(private)
dot :: proc(a, b: Vec3) -> f64 {return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]}
@(private)
norm :: proc(a: Vec3) -> f64 {return math.sqrt(dot(a, a))}
@(private)
unit :: proc(a: Vec3) -> Vec3 {return a * (1 / norm(a))}
@(private)
cross :: proc(a, b: Vec3) -> Vec3 {
	return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}
}
@(private)
turn :: proc(m: Mat3, v: Vec3) -> Vec3 {return {dot(m[0], v), dot(m[1], v), dot(m[2], v)}}
@(private)
turn_back :: proc(m: Mat3, v: Vec3) -> Vec3 {return turn(transposed(m), v)}
@(private)
transposed :: proc(m: Mat3) -> (t: Mat3) {
	for i in 0 ..< 3 do for j in 0 ..< 3 do t[i][j] = m[j][i]
	return
}

@(private)
mat_from_quat :: proc(q: Quat) -> Mat3 {
	n := math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
	w, x, y, z := q[0] / n, q[1] / n, q[2] / n, q[3] / n
	return {
		{1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)},
		{2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)},
		{2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)},
	}
}

@(private)
quat_from_mat :: proc(m: Mat3) -> (q: Quat) {
	switch {
	case m[0][0] + m[1][1] + m[2][2] > 0:
		s := math.sqrt(m[0][0] + m[1][1] + m[2][2] + 1) * 2
		q = {s / 4, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s}
	case m[0][0] > m[1][1] && m[0][0] > m[2][2]:
		s := math.sqrt(1 + m[0][0] - m[1][1] - m[2][2]) * 2
		q = {(m[2][1] - m[1][2]) / s, s / 4, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s}
	case m[1][1] > m[2][2]:
		s := math.sqrt(1 + m[1][1] - m[0][0] - m[2][2]) * 2
		q = {(m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, s / 4, (m[1][2] + m[2][1]) / s}
	case:
		s := math.sqrt(1 + m[2][2] - m[0][0] - m[1][1]) * 2
		q = {(m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, s / 4}
	}
	return -q if q[0] < 0 else q
}

// COLMAP's file format for model_transformer: scale, rotation (w x y z),
// translation, applied as x' = s R x + t.
Sim3 :: struct {
	scale:         f64,
	rotation_wxyz: Quat,
	translation:   Vec3,
}

@(private)
apply :: proc(t: Sim3, x: Vec3) -> Vec3 {
	return turn(mat_from_quat(t.rotation_wxyz), x) * t.scale + t.translation
}

@(private)
sim3_numbers :: proc(t: Sim3) -> [8]f64 {
	r, p := t.rotation_wxyz, t.translation
	return {t.scale, r[0], r[1], r[2], r[3], p[0], p[1], p[2]}
}

@(private)
sim3_text :: proc(t: Sim3) -> string {
	parts: [8]string
	for x, i in sim3_numbers(t) do parts[i] = digits(x, 17)
	return strings.join(parts[:], " ")
}

@(private)
read_sim3 :: proc(path: string) -> (t: Sim3, err: Error) {
	text := read_text(path) or_return
	f := strings.fields(text, context.temp_allocator)
	if len(f) != 8 do return t, fail("%s: want 8 numbers (scale qw qx qy qz tx ty tz), got %d", path, len(f))
	v: [8]f64
	for &x, i in v {
		ok: bool
		if x, ok = strconv.parse_f64(f[i]); !ok do return t, fail("%s: %q is no number", path, f[i])
	}
	return {v[0], {v[1], v[2], v[3], v[4]}, {v[5], v[6], v[7]}}, nil
}

// The same transform but for its last digits, as another compiler or
// processor rounds them.
@(private)
same_sim3 :: proc(a, b: Sim3) -> bool {
	x, y := sim3_numbers(a), sim3_numbers(b)
	for i in 0 ..< len(x) do if abs(x[i] - y[i]) > 1e-9 * max(1, abs(x[i])) do return false
	return true
}

@(private)
Pose :: struct {
	name: string,
	r:    Mat3, // camera from world
	c:    Vec3, // centre in the world
}

@(private)
right_of :: proc(p: Pose) -> Vec3 {return p.r[0]}
@(private)
up_of :: proc(p: Pose) -> Vec3 {return -p.r[1]}

// The poses of a text model: images.txt has a line "ID QW QX QY QZ TX TY TZ
// CAMERA_ID NAME" per image, then one of keypoints (in threes, so never 10
// fields).
@(private)
read_poses :: proc(model: string) -> (poses: []Pose, err: Error) {
	path := join(model, "images.txt")
	text := read_text(path) or_return
	out: [dynamic]Pose
	rest := text
	next: for line in strings.split_lines_iterator(&rest) {
		// the keypoints' lines are long: not worth splitting
		if strings.has_prefix(line, "#") || len(line) > 2000 do continue
		f := strings.fields(line)
		defer delete(f)
		if len(f) != 10 do continue
		if _, ok := strconv.parse_int(f[0]); !ok do continue
		v: [7]f64
		for &x, i in v {
			ok: bool
			if x, ok = strconv.parse_f64(f[i + 1]); !ok do continue next
		}
		r := mat_from_quat({v[0], v[1], v[2], v[3]})
		append(&out, Pose{f[9], r, turn_back(r, {v[4], v[5], v[6]}) * -1})
	}
	if len(out) == 0 do return nil, fail("%s: no image poses", path)
	return out[:], nil
}

// What align worked out, for the report.
Alignment :: struct {
	sim3:                Sim3,
	up_in_model:         Vec3,
	up_from:             string, // "level cameras" or "mean camera up ..."
	camera_roll_rms_deg: f64,    // how level the kept cameras were
	level_cameras:       int,    // cameras used; the rest rolled
	cameras:             int,
	metric:              bool,   // scaled from telemetry heights
	height_fit_r:        f64,    // correlation of the fit
	height_samples:      int,
	height_residual_m:   f64,
	note:                string `json:"note,omitempty"`,
	// How far the flight went from its centre, after alignment (90th
	// percentile, horizontal): what osplat make crops to (1.2 times it).
	flight_radius_p90:   f64,
	centre:              string, // what the origin is
}

@(private)
compute_alignment :: proc(model: string, m: Manifest) -> (a: Alignment, err: Error) {
	poses := read_poses(model) or_return
	if len(poses) < 3 do return a, fail("fewer than 3 cameras")
	up, roll, level, keep := estimate_up(poses)
	a.up_in_model, a.camera_roll_rms_deg, a.cameras = up, roll, len(poses)
	a.up_from = "level cameras" if level else "mean camera up (the flight hardly turned)"
	for k in keep do if k do a.level_cameras += 1

	// Cameras far from the rest are misplaced, not flown: leave them out of
	// the centre and the height fit.
	near := near_cameras(poses)
	centre: Vec3
	fitted: [dynamic]Pose
	defer delete(fitted)
	for p, i in poses do if near[i] && keep[i] {
		centre += p.c
		append(&fitted, p)
	}
	if len(fitted) == 0 do return a, fail("no camera is both level and near the rest")
	centre *= 1 / f64(len(fitted))

	fit, no_fit := fit_heights(fitted[:], up, m)
	scale := 1.0
	if no_fit == "" {
		scale = fit.slope
		if scale < 0 {
			// The telemetry is the better judge of which way is up:
			// h = a (up.c) + b = (-a) ((-up).c) + b.
			up, scale = up * -1, -scale
			a.up_in_model = up
		}
		a.metric, a.height_fit_r, a.height_samples, a.height_residual_m = true, fit.r, fit.n, fit.residual
	} else {
		a.note = no_fit
	}

	// R turns up into -Y (the PLY's y points down).
	r := rotation_between(up, {0, -1, 0})
	// The origin goes where the cameras look, when they look at one place
	// (an orbit around a house): that is the property's centre, and what
	// osplat make crops around. Otherwise the cameras' centroid.
	if look, ok := look_at(fitted[:], r); ok {
		centre = turn_back(r, {look[0], turn(r, centre)[1], look[1]})
		a.centre = "where the cameras look"
	} else {
		a.centre = "the cameras' centroid"
	}
	t := turn(r, centre) * scale * -1
	// y' = -(height above take-off) = -(scale * up.x + offset)
	if a.metric do t[1] = -fit.offset
	a.sim3 = {scale, quat_from_mat(r), t}
	dist := make([]f64, len(fitted))
	defer delete(dist)
	for p, i in fitted {
		q := apply(a.sim3, p.c)
		dist[i] = math.hypot(q[0], q[2])
	}
	slice.sort(dist)
	a.flight_radius_p90 = dist[len(dist) * 9 / 10]
	return a, nil
}

// The unit vector most perpendicular to the right axes of the level cameras,
// signed to agree with their up. Cameras rolled more than 4x the median (at
// least 5°) are dropped and up found again, until no more drop out; so are
// cameras upside down. level is false when the right axes do not span the
// horizontal (one heading all flight); keep marks the cameras used.
@(private)
estimate_up :: proc(poses: []Pose) -> (up: Vec3, roll_deg: f64, level: bool, keep: []bool) {
	solve :: proc(poses: []Pose, keep: []bool) -> (Vec3, f64, bool) {
		m: Mat3
		mean_up: Vec3
		n := 0.0
		for p, i in poses do if keep[i] {
			n += 1
			right := right_of(p)
			mean_up += up_of(p)
			for a in 0 ..< 3 do for b in 0 ..< 3 do m[a][b] += right[a] * right[b]
		}
		// ascending: the first is the up direction, the second the spread of headings
		values, vectors := eigen_symmetric(m)
		if values[1] / n < 0.05 do return unit(mean_up), 0, false
		u := vectors[0]
		if dot(u, mean_up) < 0 do u *= -1
		return u, math.to_degrees(math.asin(math.sqrt(max(values[0], 0) / n))), true
	}
	keep = make([]bool, len(poses))
	slice.fill(keep, true)
	rolls, kept := make([]f64, len(poses)), make([dynamic]f64)
	next := make([]bool, len(poses))
	defer {
		delete(rolls)
		delete(kept)
		delete(next)
	}
	for _ in 0 ..< 10 {
		up, roll_deg, level = solve(poses, keep)
		if !level do return
		clear(&kept)
		for p, i in poses {
			rolls[i] = math.to_degrees(math.asin(min(abs(dot(up, right_of(p))), 1)))
			if keep[i] do append(&kept, rolls[i])
		}
		slice.sort(kept[:])
		limit := max(5, 4 * middle(kept[:]))
		left := 0
		for &k, i in next {
			k = rolls[i] <= limit
			if k do left += 1
		}
		// most cameras rolled: no gimbal to trust; keep the last answer
		if left < 3 || left < len(poses) / 4 do return
		same := slice.equal(next, keep)
		copy(keep, next)
		if same do break
	}
	// Upside down (rolled 180°) passes the roll test, its right axis being
	// horizontal again; its up points the other way. Also a crash frame.
	for p, i in poses do if keep[i] && dot(up, up_of(p)) < 0 do keep[i] = false
	up, roll_deg, level = solve(poses, keep)
	return
}

// The point, horizontally (x, z after rotating by r), closest to every
// camera's line of sight: the least-squares intersection of the viewing rays.
// ok is false when the rays are close to parallel (a flight past something,
// not around it) or meet far outside the flight, or behind most cameras.
@(private)
look_at :: proc(poses: []Pose, r: Mat3) -> (at: [2]f64, ok: bool) {
	Ray :: struct {
		c, d: [2]f64,
	}
	a00, a01, a11, b0, b1: f64
	rays := make([dynamic]Ray)
	defer delete(rays)
	mean: [2]f64
	for p in poses {
		f, c := turn(r, p.r[2]), turn(r, p.c)
		h := math.hypot(f[0], f[2])
		if h < 0.3 do continue // looking almost straight down or up
		dx, dz := f[0] / h, f[2] / h
		// (I - d d^T) projects onto the ray's normal
		p00, p01, p11 := 1 - dx * dx, -dx * dz, 1 - dz * dz
		a00 += p00
		a01 += p01
		a11 += p11
		b0 += p00 * c[0] + p01 * c[2]
		b1 += p01 * c[0] + p11 * c[2]
		mean += {c[0], c[2]}
		append(&rays, Ray{{c[0], c[2]}, {dx, dz}})
	}
	n := f64(len(rays))
	det := a00 * a11 - a01 * a01
	if len(rays) < 10 || det < 0.05 * n * n do return // eigenvalues of the normalised matrix both well above 0
	at = {(a11 * b0 - a01 * b1) / det, (a00 * b1 - a01 * b0) / det}
	// In front of most cameras, and within the flight's reach.
	mean /= n
	ahead, spread := 0, 0.0
	for ray in rays {
		to := at - ray.c
		if to[0] * ray.d[0] + to[1] * ray.d[1] > 0 do ahead += 1
		spread = max(spread, math.hypot(ray.c[0] - mean[0], ray.c[1] - mean[1]))
	}
	return at, f64(ahead) >= 0.75 * n && math.hypot(at[0] - mean[0], at[1] - mean[1]) <= spread
}

// The cameras within 10x the median distance of the median centre: the rest
// are misplaced, not flown.
@(private)
near_cameras :: proc(poses: []Pose) -> []bool {
	v := make([]f64, len(poses))
	defer delete(v)
	centre: Vec3
	for axis in 0 ..< 3 {
		for p, i in poses do v[i] = p.c[axis]
		slice.sort(v)
		centre[axis] = middle(v)
	}
	for p, i in poses do v[i] = norm(p.c - centre)
	slice.sort(v)
	limit := 10 * middle(v)
	near := make([]bool, len(poses))
	for p, i in poses do near[i] = norm(p.c - centre) <= limit || limit == 0
	return near
}

// The median of the slopes between pairs of points and the median intercept
// for it (Theil-Sen). Unlike least squares, a few wild points cannot move it.
// Over 1500 points it uses every k-th pair.
@(private)
median_slope_fit :: proc(xs, ys: []f64) -> (a, b: f64) {
	n := len(xs)
	step := max(n / 1500, 1)
	slopes := make([dynamic]f64)
	defer delete(slopes)
	for i := 0; i < n; i += step {
		for j := i + 1; j < n; j += step {
			if dx := xs[j] - xs[i]; abs(dx) > 1e-9 do append(&slopes, (ys[j] - ys[i]) / dx)
		}
	}
	if len(slopes) == 0 do return 0, 0
	slice.sort(slopes[:])
	a = middle(slopes[:])
	intercepts := make([]f64, n)
	defer delete(intercepts)
	for x, i in xs do intercepts[i] = ys[i] - a * x
	slice.sort(intercepts)
	return a, middle(intercepts)
}

// Eigenvalues (ascending) and unit eigenvectors of a symmetric 3x3 matrix, by
// Jacobi rotations.
@(private)
eigen_symmetric :: proc(m: Mat3) -> (values: [3]f64, vectors: [3]Vec3) {
	a, v := m, Mat3{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}
	for _ in 0 ..< 50 {
		if a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2] < 1e-24 do break
		for p in 0 ..< 2 do for q in p + 1 ..< 3 {
			if abs(a[p][q]) < 1e-300 do continue
			theta := (a[q][q] - a[p][p]) / (2 * a[p][q])
			t := math.copy_sign(1, theta) / (abs(theta) + math.sqrt(theta * theta + 1))
			c := 1 / math.sqrt(t * t + 1)
			s := t * c
			for k in 0 ..< 3 do a[k][p], a[k][q] = c * a[k][p] - s * a[k][q], s * a[k][p] + c * a[k][q]
			for k in 0 ..< 3 do a[p][k], a[q][k] = c * a[p][k] - s * a[q][k], s * a[p][k] + c * a[q][k]
			for k in 0 ..< 3 do v[k][p], v[k][q] = c * v[k][p] - s * v[k][q], s * v[k][p] + c * v[k][q]
		}
	}
	order := [3]int{0, 1, 2}
	for i in 1 ..< 3 do for j := i; j > 0 && a[order[j]][order[j]] < a[order[j - 1]][order[j - 1]]; j -= 1 {
		order[j], order[j - 1] = order[j - 1], order[j]
	}
	for k, i in order do values[i], vectors[i] = a[k][k], unit({v[0][k], v[1][k], v[2][k]})
	return
}

// The shortest rotation taking unit a to unit b.
@(private)
rotation_between :: proc(a, b: Vec3) -> (m: Mat3) {
	v, c := cross(a, b), dot(a, b)
	if c < -1 + 1e-9 {
		// Opposite: half a turn about any axis perpendicular to a.
		axis := cross(a, {1, 0, 0})
		if norm(axis) < 1e-6 do axis = cross(a, {0, 0, 1})
		axis = unit(axis)
		for i in 0 ..< 3 {
			for j in 0 ..< 3 do m[i][j] = 2 * axis[i] * axis[j]
			m[i][i] -= 1
		}
		return
	}
	x := Mat3{{0, -v[2], v[1]}, {v[2], 0, -v[0]}, {-v[1], v[0], 0}}
	k := 1 / (1 + c)
	for i in 0 ..< 3 {
		for j in 0 ..< 3 {
			sq := 0.0
			for l in 0 ..< 3 do sq += x[i][l] * x[l][j]
			m[i][j] = x[i][j] + sq * k
		}
		m[i][i] += 1
	}
	return
}

@(private)
Height_Fit :: struct {
	slope, offset: f64,
	r, residual:   f64,
	n:             int,
}

// Fits telemetry height = slope * (up . centre) + offset over the images whose
// time falls inside their source's telemetry. A negative slope means up points
// the other way. no_fit: why there is none.
@(private)
fit_heights :: proc(poses: []Pose, up: Vec3, m: Manifest) -> (fit: Height_Fit, no_fit: string) {
	frames: map[string]int // into m.frames
	defer delete(frames)
	for f, i in m.frames do frames[image_name(f.path)] = i
	heights: map[string][]Height_Sample
	defer delete(heights)
	for s in m.sources do if t, ok := s.telemetry.?; ok && len(t.heights) > 1 do heights[s.path] = t.heights
	if len(heights) == 0 do return fit, "no telemetry heights: not scaled to metres (re-run telemetry, or set --world-scale in sandtable)"
	xs, ys, res: [dynamic]f64
	defer {
		delete(xs)
		delete(ys)
		delete(res)
	}
	for p in poses {
		f := frames[p.name] or_continue
		h := height_at(heights[m.frames[f].source], m.frames[f].timestamp_ms) or_continue
		append(&xs, dot(up, p.c))
		append(&ys, h)
	}
	if len(xs) < 10 do return fit, fmt.aprintf("only %d images have a telemetry height: not scaled", len(xs))

	keep := make([]bool, len(xs))
	defer delete(keep)
	slice.fill(keep, true)
	a, b := median_slope_fit(xs[:], ys[:])
	for round in 0 ..< 5 {
		if round > 0 do a, b = line_fit(xs[:], ys[:], keep)
		clear(&res)
		for x, i in xs do if keep[i] do append(&res, abs(ys[i] - (a * x + b)))
		slice.sort(res[:])
		limit := max(3 * 1.4826 * middle(res[:]), 0.3) // 0.3 m: the telemetry's resolution
		for x, i in xs do keep[i] = abs(ys[i] - (a * x + b)) <= limit
	}
	a, b = line_fit(xs[:], ys[:], keep)
	sq: f64
	n := 0
	for i in 0 ..< len(xs) do if keep[i] {
		xs[n], ys[n] = xs[i], ys[i]
		d := ys[n] - (a * xs[n] + b)
		sq += d * d
		n += 1
	}
	fit = {a, b, correlation(xs[:n], ys[:n]), math.sqrt(sq / f64(n)), n}
	if s := spread(ys[:n]); s < 1 do return fit, fmt.aprintf("the flight's height varied by %.1f m only: too little to scale from", s)
	if abs(fit.r) < 0.9 do return fit, fmt.aprintf("camera heights do not follow the telemetry (r = %.2f): not scaled", fit.r)
	return fit, ""
}

// The height at a video time, between two entries; false outside them.
@(private)
height_at :: proc(h: []Height_Sample, ms: i64) -> (m: f64, ok: bool) {
	if len(h) == 0 || ms < h[0].ms || ms > h[len(h) - 1].ms do return 0, false
	lo, hi := 0, len(h) - 1 // the first entry at or after ms
	for lo < hi {
		mid := (lo + hi) / 2
		if h[mid].ms >= ms do hi = mid
		else do lo = mid + 1
	}
	if h[lo].ms == ms || lo == 0 do return h[lo].m, true
	p, q := h[lo - 1], h[lo]
	return p.m + f64(ms - p.ms) / f64(q.ms - p.ms) * (q.m - p.m), true
}

@(private)
line_fit :: proc(xs, ys: []f64, keep: []bool) -> (a, b: f64) {
	n, sx, sy, sxx, sxy: f64
	for x, i in xs do if keep[i] {
		n += 1
		sx += x
		sy += ys[i]
		sxx += x * x
		sxy += x * ys[i]
	}
	d := n * sxx - sx * sx
	if n < 2 || d == 0 do return 0, sy / max(n, 1)
	a = (n * sxy - sx * sy) / d
	return a, (sy - a * sx) / n
}

@(private)
correlation :: proc(xs, ys: []f64) -> f64 {
	n := f64(len(xs))
	mx, my, sxy, sxx, syy: f64
	for x, i in xs {
		mx += x
		my += ys[i]
	}
	mx /= n
	my /= n
	for x, i in xs {
		sxy += (x - mx) * (ys[i] - my)
		sxx += (x - mx) * (x - mx)
		syy += (ys[i] - my) * (ys[i] - my)
	}
	return sxy / math.sqrt(sxx * syy) if sxx != 0 && syy != 0 else 0
}

// The standard deviation.
@(private)
spread :: proc(v: []f64) -> f64 {
	m, s: f64
	for x in v do m += x
	m /= f64(len(v))
	for x in v do s += (x - m) * (x - m)
	return math.sqrt(s / f64(len(v)))
}

@(private)
alignment_line :: proc(a: Alignment) -> string {
	b := strings.builder_make()
	fmt.sbprintf(&b, "up from %s", a.up_from)
	if a.camera_roll_rms_deg > 0 do fmt.sbprintf(&b, " (%d of %d cameras, roll %.1f° rms)", a.level_cameras, a.cameras, a.camera_roll_rms_deg)
	if a.centre != "" do fmt.sbprintf(&b, "; centre %s", a.centre)
	if a.metric do fmt.sbprintf(&b, "; metres from %d telemetry heights (r = %.3f, ±%.2f m), take-off at y = 0", a.height_samples, a.height_fit_r, a.height_residual_m)
	else if a.note != "" do fmt.sbprintf(&b, "; %s", a.note)
	return strings.to_string(b)
}
