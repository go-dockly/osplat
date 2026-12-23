package cpu

// Which photos show this spot (W in the viewer, viewer/spot.odin): how well a
// place was photographed, asked of the splats and the photos' cameras, with no
// training. A wall that comes out with holes was either not photographed well
// enough, which only another flight cures, or it was, and the fault is
// elsewhere.
//
// The spot is on the surface round the click and not simply where the click
// lands: at a hole that is inside the house.

import "core:fmt"
import "core:math"
import "core:math/linalg"
import "core:os"
import "core:slice"
import "core:sync"
import "core:thread"

Spot :: struct {
	at:     Vec3,
	normal: Vec3, // out of the surface, to the side it was clicked from
	flat:   bool, // the normal is a surface's; false: only the way to the camera
	hole:   f32,  // metres the click went behind the surface round it; 0: it did not
}

Spot_Photo :: struct {
	view:           matrix[4, 4]f64, // RUB
	eye:            Vec3,
	fx, fy, cx, cy: f64, // of the picture as it is on the disk
	w, h:           int,
	image:          int, // of the model's
}

Spot_Shown :: enum u8 {
	Outside, // not in the picture, or seen from behind
	Hidden,  // something stands before it
	Shown,
}

Spot_View :: struct {
	photo:    int, // of the photos asked
	shown:    Spot_Shown,
	px:       [2]f64, // where in the picture
	depth:    f64,    // metres before the camera
	distance: f32,
	angle:    f32,    // degrees off straight on
	side:     [2]f32, // where the camera is, seen from before the spot: right and up, -1 to 1
	place:    int,    // photos taken from nearly one place share a number; -1: does not show it
}

SPOT_RINGS :: [5]f32{8, 18, 45, 80, 120} // pixels round the click
SPOT_NEAR :: 2                           // the first so many are its own surroundings
SPOT_ROUND :: 8                          // looked at on each
@(private = "file")
SPOT_SAMPLES :: 1 + len(SPOT_RINGS) * SPOT_ROUND
SPOT_THICK :: 0.01     // a surface's, in shares of its distance
SPOT_SLANT :: 60       // degrees: more slanted than this a photo says little of a surface
SPOT_BEHIND :: 85
SPOT_PLACE :: 5        // degrees, seen from the spot, between two places that count as two
SPOT_FEW :: 4          // places; fewer cannot hold a surface where it belongs

@(private = "file")
Sample :: struct {
	at:    Vec3,
	depth: f32,
	ok:    bool,
}

// c: of the picture as it is on the disk. Where it was taken is in the view.
spot_photo :: proc(view: matrix[4, 4]f64, c: Colmap_Camera, image: int) -> (p: Spot_Photo) {
	p = {view = view, fx = c.fx, fy = c.fy, cx = c.cx, cy = c.cy, w = c.width, h = c.height, image = image}
	for j in 0 ..< 3 do for i in 0 ..< 3 do p.eye[j] -= f32(view[i, j] * view[i, 3])
	return
}

// Where half of the light of one pixel has been stopped.
@(private = "file")
spot_sample :: proc(splats: []Packed_Splat, marks: []Marks, cam: Project_Camera, px: [2]f32) -> (s: Sample) {
	sum: f32
	for h in pick_at(splats, marks, cam, px) {
		sum += h.share
		if sum < 0.5 do continue
		x := (2 * px.x / cam.screen.x - 1) / cam.proj[0, 0] * h.depth
		y := (1 - 2 * px.y / cam.screen.y) / cam.proj[1, 1] * h.depth
		p := linalg.inverse(cam.view) * [4]f32{x, y, -h.depth, 1}
		return {p.xyz, h.depth, true}
	}
	return
}

// The surface clicked on, for a perspective camera. If most of what lies
// further round the click is one plane and the click went through it, that is
// a wall with a hole in it, and the wall is meant. Else it is what was hit,
// with the plane of its own surroundings: a post before a wall stays the
// post, and near a house's corner it is the side that was clicked.
spot_find :: proc(splats: []Packed_Splat, marks: []Marks, cam: Project_Camera, px: [2]f32) -> (spot: Spot, ok: bool) {
	Work :: struct {
		splats:  []Packed_Splat,
		marks:   []Marks,
		cam:     Project_Camera,
		px:      [SPOT_SAMPLES][2]f32,
		samples: [SPOT_SAMPLES]Sample,
		next:    int,
	}
	work := Work{splats = splats, marks = marks, cam = cam}
	work.px[0] = px
	for r, ring in SPOT_RINGS do for k in 0 ..< SPOT_ROUND {
		a := 2 * math.PI * (f32(k) + 0.5 * f32(ring % 2)) / SPOT_ROUND
		work.px[1 + ring * SPOT_ROUND + k] = px + r * [2]f32{math.cos(a), math.sin(a)}
	}
	in_threads(&work, SPOT_SAMPLES, proc(w: ^Work) {
		for {
			k := sync.atomic_add(&w.next, 1)
			if k >= SPOT_SAMPLES do return
			w.samples[k] = spot_sample(w.splats, w.marks, w.cam, w.px[k])
			free_all(context.temp_allocator)
		}
	})
	s := work.samples
	inv := linalg.inverse(cam.view)
	eye := Vec3{inv[0, 3], inv[1, 3], inv[2, 3]}
	x := (2 * px.x / cam.screen.x - 1) / cam.proj[0, 0]
	y := (1 - 2 * px.y / cam.screen.y) / cam.proj[1, 1]
	ray := (inv * [4]f32{x, y, -1, 0}).xyz // to a depth of 1

	NEAR :: 1 + SPOT_NEAR * SPOT_ROUND
	thick := SPOT_THICK * s[0].depth
	if wall, count := spot_plane(s[NEAR:], eye, ray); count >= (SPOT_SAMPLES - NEAR) * 6 / 10 {
		behind := s[0].depth - linalg.dot(wall.at - eye, ray) / linalg.dot(ray, ray) if s[0].ok else 0
		if !s[0].ok || behind > 2 * thick {
			wall.hole = behind
			return wall, true
		}
	}
	if !s[0].ok do return {}, false
	spot = {at = s[0].at, normal = linalg.normalize(eye - s[0].at)}
	if own, count := spot_plane(s[:NEAR], eye, ray); count >= NEAR * 6 / 10 && abs(linalg.dot(own.normal, s[0].at - own.at)) < thick {
		spot.normal, spot.flat = own.normal, true
	}
	return spot, true
}

// The plane through three of the places that most of them lie on, turned to
// the eye, where the ray meets it.
@(private = "file")
spot_plane :: proc(s: []Sample, eye, ray: Vec3) -> (spot: Spot, best: int) {
	for a in 0 ..< len(s) do for b in a + 1 ..< len(s) do for c in b + 1 ..< len(s) {
		if !s[a].ok || !s[b].ok || !s[c].ok do continue
		n := linalg.cross(s[b].at - s[a].at, s[c].at - s[a].at)
		size := linalg.length(s[b].at - s[a].at) * linalg.length(s[c].at - s[a].at)
		if linalg.length(n) < 0.3 * size || size == 0 do continue // nearly in a line
		n = linalg.normalize(n)
		if linalg.dot(n, eye - s[a].at) < 0 do n = -n
		if -linalg.dot(n, linalg.normalize(ray)) < 0.1 do continue
		count := 0
		for q in s do if q.ok && abs(linalg.dot(n, q.at - s[a].at)) < SPOT_THICK * q.depth do count += 1
		if count > best {
			best = count
			spot = {at = eye + linalg.dot(n, s[a].at - eye) / linalg.dot(n, ray) * ray, normal = n, flat = true}
		}
	}
	return
}

// Every photo's view of the spot, in the photos' order. Hidden: the splats on
// the way stop half of the light or more; those within a hand of the surface
// are the surface.
spot_views :: proc(splats: []Packed_Splat, marks: []Marks, spot: Spot, photos: []Spot_Photo, allocator := context.allocator) -> []Spot_View {
	views := make([]Spot_View, len(photos), allocator)
	Ray :: struct {
		to:        Vec3, // from the spot to the camera
		from, end: f32,  // what counts of the way, metres from the spot
		view:      int,
	}
	rays := make([dynamic]Ray, context.temp_allocator)
	right := linalg.cross(Vec3{0, 1, 0}, spot.normal) // of someone who stands before the surface
	if linalg.length(right) < 0.1 do right = {1, 0, 0}
	right = linalg.normalize(right)
	up := linalg.normalize(linalg.cross(spot.normal, right))
	for p, k in photos {
		v := &views[k]
		v.photo, v.place = k, -1
		at := [3]f64{f64(spot.at.x), f64(spot.at.y), f64(spot.at.z)}
		c: [3]f64
		for i in 0 ..< 3 do c[i] = p.view[i, 0] * at.x + p.view[i, 1] * at.y + p.view[i, 2] * at.z + p.view[i, 3]
		v.depth = -c.z
		way := p.eye - spot.at
		v.distance = linalg.length(way)
		if v.depth <= 0.05 || v.distance == 0 do continue
		v.px = {p.fx * c.x / v.depth + p.cx, p.cy - p.fy * c.y / v.depth}
		way /= v.distance
		v.angle = math.to_degrees(math.acos(clamp(linalg.dot(way, spot.normal), -1, 1)))
		v.side = {linalg.dot(way, right), linalg.dot(way, up)}
		if v.px.x < 0 || v.px.y < 0 || v.px.x >= f64(p.w) || v.px.y >= f64(p.h) do continue
		if spot.flat && v.angle > SPOT_BEHIND do continue
		v.shown = .Shown
		thick := max(0.15, SPOT_THICK * v.distance)
		if spot.flat do thick /= max(math.cos(math.to_radians(v.angle)), 0.2) // as deep on a slant
		append(&rays, Ray{way, thick, v.distance - 0.05, k})
	}

	Work :: struct {
		splats: []Packed_Splat,
		marks:  []Marks,
		at:     Vec3,
		rays:   []Ray,
		sums:   []f64, // Σ log(1 - alpha), a ray's
		lock:   sync.Mutex,
		next:   int,
	}
	work := Work{splats = splats, marks = marks, at = spot.at, rays = rays[:], sums = make([]f64, len(rays), context.temp_allocator)}
	if len(rays) > 0 do in_threads(&work, (len(splats) + SPOT_CHUNK - 1) / SPOT_CHUNK, proc(w: ^Work) {
		sums := make([]f64, len(w.rays))
		defer delete(sums)
		for {
			lo := sync.atomic_add(&w.next, SPOT_CHUNK)
			if lo >= len(w.splats) do break
			for i in lo ..< min(lo + SPOT_CHUNK, len(w.splats)) {
				s := w.splats[i]
				d := s.pos - w.at
				dd := linalg.dot(d, d)
				reach := 3.34 * max(f32(s.scale[0]), f32(s.scale[1]), f32(s.scale[2]))
				for r, k in w.rays {
					t := linalg.dot(d, r.to)
					if t < r.from || t > r.end || dd - t * t > reach * reach do continue
					if w.marks != nil && .Deleted in w.marks[i] do break
					sums[k] += math.ln(1 - f64(spot_alpha(s, d - t * r.to, r.to)))
				}
			}
		}
		sync.guard(&w.lock)
		for x, k in sums do w.sums[k] += x
	})
	for r, k in rays do if work.sums[k] < math.ln(f64(0.5)) do views[r.view].shown = .Hidden
	spot_places(views, spot, photos)
	return views
}

@(private = "file")
SPOT_CHUNK :: 32768

// What a splat stops of a thin ray that passes it at `off`, square to `to`.
@(private = "file")
spot_alpha :: proc(s: Packed_Splat, off, to: Vec3) -> f32 {
	q := quaternion(w = f32(s.rot[3]), x = f32(s.rot[0]), y = f32(s.rot[1]), z = f32(s.rot[2]))
	R := linalg.matrix3_from_quaternion(q)
	a := linalg.normalize(linalg.cross(to, Vec3{1, 0, 0} if abs(to.x) < 0.7 else Vec3{0, 1, 0}))
	b := linalg.cross(to, a)
	xx, xy, yy: f32 = 1e-10, 0, 1e-10
	for c in 0 ..< 3 {
		axis := Vec3{R[0, c], R[1, c], R[2, c]} * f32(s.scale[c])
		u, v := linalg.dot(axis, a), linalg.dot(axis, b)
		xx += u * u
		xy += u * v
		yy += v * v
	}
	u, v := linalg.dot(off, a), linalg.dot(off, b)
	e := (yy * u * u - 2 * xy * u * v + xx * v * v) / max(xx * yy - xy * xy, 1e-20)
	return min(f32(s.rgba >> 24) / 255 * math.exp(-0.5 * e), 0.999)
}

// Neighbouring frames of a video say the same thing twice, so what counts is
// from how many places the spot was photographed. The best photo first (the
// straightest), then every one SPOT_PLACE degrees or more from all before.
@(private = "file")
spot_places :: proc(views: []Spot_View, spot: Spot, photos: []Spot_Photo) {
	by := spot_best(views, context.temp_allocator)
	firsts := make([dynamic]Vec3, context.temp_allocator)
	for k in by {
		way := linalg.normalize(photos[k].eye - spot.at)
		near, most := -1, math.cos(math.to_radians(f32(SPOT_PLACE)))
		for f, j in firsts do if c := linalg.dot(f, way); c > most do near, most = j, c
		if near < 0 {
			near = len(firsts)
			append(&firsts, way)
		}
		views[k].place = near
	}
}

// Those that show it, the straightest first.
spot_best :: proc(views: []Spot_View, allocator := context.allocator) -> []int {
	by := make([dynamic]int, allocator)
	for v, k in views do if v.shown == .Shown do append(&by, k)
	context.user_ptr = raw_data(views)
	slice.sort_by(by[:], proc(a, b: int) -> bool {
		v := ([^]Spot_View)(context.user_ptr)
		return v[a].angle < v[b].angle if v[a].angle != v[b].angle else a < b
	})
	return by[:]
}

Spot_Sum :: struct {
	photos:   int, // asked
	shown:    int,
	hidden:   int, // in the picture, but something stands before it
	good:     int, // shown, and not too slanted
	places:   int, // that the good ones were taken from
	straight: f32, // the least angle of those that show it
	nearest:  f32, // metres, of the good ones, or of any
	left, right, above, below: int, // places of the good ones, more than 15 degrees to that side
}

spot_sum :: proc(views: []Spot_View) -> (s: Spot_Sum) {
	s.photos, s.straight, s.nearest = len(views), 180, max(f32)
	seen := make(map[int]bool, context.temp_allocator)
	for v in views {
		if v.shown == .Hidden do s.hidden += 1
		if v.shown != .Shown do continue
		s.shown += 1
		s.straight = min(s.straight, v.angle)
		if v.angle > SPOT_SLANT do continue
		s.good += 1
		s.nearest = min(s.nearest, v.distance)
		if v.place in seen do continue
		seen[v.place] = true
		s.places += 1
		ASIDE :: 0.2588 // the sine of 15 degrees
		s.left += int(v.side.x < -ASIDE)
		s.right += int(v.side.x > ASIDE)
		s.above += int(v.side.y > ASIDE)
		s.below += int(v.side.y < -ASIDE)
	}
	if s.good == 0 do for v in views do if v.shown == .Shown do s.nearest = min(s.nearest, v.distance)
	return
}

@(private = "file")
in_threads :: proc(work: ^$T, jobs: int, run: proc(w: ^T)) {
	threads := make([]^thread.Thread, clamp(min(os.get_processor_core_count(), jobs), 1, 16))
	defer delete(threads)
	for &t in threads do t = thread.create_and_start_with_poly_data(work, run)
	for t in threads {
		thread.join(t)
		thread.destroy(t)
	}
}

// What that comes to, for the title and the interface, and what to do.
spot_says :: proc(s: Spot_Sum, allocator := context.allocator) -> (seen, advice: string) {
	context.allocator = allocator
	photos :: proc(n: int) -> string {return "1 photo" if n == 1 else fmt.tprintf("%d photos", n)}
	show :: proc(n: int) -> string {return "1 photo shows" if n == 1 else fmt.tprintf("%d photos show", n)}
	switch {
	case s.shown == 0 && s.hidden == 0:
		return fmt.aprintf("No photo shows it."), fmt.aprintf("Film it.")
	case s.shown == 0:
		return fmt.aprintf("No photo shows it: in %s something is in the way.", photos(s.hidden)), fmt.aprintf("Film it from this side of what is in the way.")
	case s.good == 0:
		return fmt.aprintf("%s it, all at a slant.", show(s.shown)), fmt.aprintf("Film it straight on.")
	}
	seen = fmt.aprintf("%s it well, from %s.", show(s.good), "1 place" if s.places == 1 else fmt.tprintf("%d places", s.places))
	if s.places < SPOT_FEW do return seen, fmt.aprintf("That is little: film it straight on, moving along it.")
	return seen, fmt.aprintf("That should do: if it has holes, it is not for want of photos.")
}
