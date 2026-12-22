package cpu

// Where a photo shows open sky. Two look for it, each finding what the other
// misses, and nothing leaves the machine:
//
//   a small network  that has learnt sky (sky_net.odin): clouds, and the sky
//                    between branches; it also likes sunlit white walls
//   its look         light, no redder or greener than it is blue, without fine
//                    detail, and reaching the picture's top edge over
//                    neighbours alike: clear and evenly grey sky
//
// What is known of the place then takes out what neither can tell from sky:
//
//   the horizon      the model is upright (the collector's), so every pixel's
//                    height above the horizon is known: under it is no sky
//   the points       COLMAP's triangulated points nearby are on solid things,
//                    whichever photos saw them: where several lie in what looks
//                    like sky, away from its border, it is a wall of the sky's
//                    colour. (Far ones may be a cloud's: it has points too.)
//
// What it leaves out is a gap; what it takes in wrongly is a hole in a roof.
// So it is careful: slivers and small patches do not count, and an edge of
// SKY_EDGE pixels round the sky is marked as neither.

import "core:math"
import "core:slice"

SKY_SIZE :: 640          // the masks' long side
SKY_NONE :: u8(0)
SKY_EDGE_VALUE :: u8(128)
SKY_YES :: u8(255)
SKY_EDGE :: 3            // pixels of the mask, between sky and the rest
SKY_ABOVE :: 1.0         // degrees over the horizon
SKY_STEP :: 9            // of 255: between the pixels 2 to either side, the most in a channel
SKY_SURE :: 0.5          // the network's answer: sky from here on,
SKY_NEVER :: 0.02        // and under this none, whatever it looks like: white walls, a roof in glare
SKY_BLUR :: 2            // pixels its border may be off: it sees the photo smaller than the mask
SKY_LUMA :: 77           // of 255
SKY_TINT :: 13           // of 255: red or green over blue
SKY_SLIVER :: 4          // pixels: what no square of twice this and one fits into is none
SKY_CELL :: 16           // pixels: a cell with this many
SKY_CELL_POINTS :: 3     // points or more well inside the sky is solid, and those round it
SKY_PATCH :: 0.004       // of the picture: what is smaller is none
SKY_POINT_ERROR :: 2.0   // pixels: points COLMAP is less sure of do not count,
SKY_POINT_SEEN :: 3      // nor those fewer photos saw,
SKY_POINT_REACH :: 2.0   // nor those farther from the camera than this times the flight's radius

Sky_Camera :: struct {
	fx, fy, cx, cy: f64, // at the mask's size
	view:           matrix[4, 4]f64, // colmap_view_f64
}

sky_camera :: proc(m: Colmap_Model, im: Colmap_Image, w, h: int) -> Sky_Camera {
	c := colmap_camera(m, im.camera_id)
	sx, sy := f64(w) / f64(c.width), f64(h) / f64(c.height)
	return {c.fx * sx, c.fy * sy, c.cx * sx, c.cy * sy, colmap_view_f64(im)}
}

// The sine of a pixel's height over the horizon, seen from the camera.
sky_height :: proc(c: Sky_Camera, x, y: f64) -> f64 {
	d := [3]f64{(x - c.cx) / c.fx, -(y - c.cy) / c.fy, -1}
	up := c.view[0, 1] * d.x + c.view[1, 1] * d.y + c.view[2, 1] * d.z // the view's transpose, its y
	return up / math.sqrt(d.x * d.x + d.y * d.y + 1)
}

// rgb: the photo at w x h. points: where solid points are in it (sky_points).
// sure: the network's answer (sky_net_run), or nil: by its look alone.
// The mask is in `allocator`.
sky_find :: proc(rgb: []u8, w, h: int, cam: Sky_Camera, points: [][2]f64, sure: []f32, allocator := context.allocator) -> (mask: []u8, share: f32) {
	n := w * h
	mask = make([]u8, n, allocator)
	least := math.sin(math.to_radians(f64(SKY_ABOVE)))
	may := make([]bool, n, context.temp_allocator)
	any_ := false
	for y in 0 ..< h do for x in 0 ..< w do if sky_height(cam, f64(x) + 0.5, f64(y) + 0.5) > least {
		may[y * w + x] = true
		any_ = true
	}
	if !any_ do return

	at :: #force_inline proc(rgb: []u8, w, h, x, y, c: int) -> int {
		return int(rgb[3 * (clamp(y, 0, h - 1) * w + clamp(x, 0, w - 1)) + c])
	}
	learnt := make([]bool, n, context.temp_allocator)
	for y in 0 ..< h do for x in 0 ..< w {
		i := y * w + x
		if !may[i] do continue
		if sure != nil {
			learnt[i] = sure[i] >= SKY_SURE
			if sure[i] < SKY_NEVER {
				may[i] = false
				continue
			}
		}
		r, g, b := int(rgb[3 * i]), int(rgb[3 * i + 1]), int(rgb[3 * i + 2])
		may[i] = max(r, g) - b <= SKY_TINT && (3 * r + 6 * g + b) >= 10 * SKY_LUMA
		if !may[i] do continue
		step := 0
		for c in 0 ..< 3 {
			step = max(step, abs(at(rgb, w, h, x - 2, y, c) - at(rgb, w, h, x + 2, y, c)), abs(at(rgb, w, h, x, y - 2, c) - at(rgb, w, h, x, y + 2, c)))
		}
		may[i] = step <= SKY_STEP
	}

	if sure != nil {
		short := make([]bool, n, context.temp_allocator)
		shrink(learnt, short, w, h, SKY_BLUR)
		learnt = short
	}

	sky := make([]bool, n, context.temp_allocator)
	inside := make([]bool, n, context.temp_allocator)
	cw, ch := (w + SKY_CELL - 1) / SKY_CELL, (h + SKY_CELL - 1) / SKY_CELL
	solid := make([]int, cw * ch, context.temp_allocator)
	for turn in 0 ..< 2 {
		for &v in sky do v = false
		flood(may, sky, w, h)
		for v, i in learnt do sky[i] ||= v
		shrink(sky, inside, w, h, SKY_SLIVER)
		if turn == 1 do break
		// the points well inside it: those at its border are the roof's
		walls := false
		for p in points {
			x, y := int(p.x), int(p.y)
			if p.x < 0 || p.y < 0 || x >= w || y >= h || !inside[y * w + x] do continue
			solid[y / SKY_CELL * cw + x / SKY_CELL] += 1
			walls ||= solid[y / SKY_CELL * cw + x / SKY_CELL] >= SKY_CELL_POINTS
		}
		if !walls do break
		for cy in 0 ..< ch do for cx in 0 ..< cw do if solid[cy * cw + cx] >= SKY_CELL_POINTS {
			for y in max(cy - 1, 0) * SKY_CELL ..< min((cy + 2) * SKY_CELL, h) do for x in max(cx - 1, 0) * SKY_CELL ..< min((cx + 2) * SKY_CELL, w) {
				may[y * w + x] = false
				learnt[y * w + x] = false
			}
		}
	}
	patches(inside, solid, w, h, cw)
	spread(inside, sky, w, h, SKY_SLIVER) // without its slivers

	// the steps are looked at 2 pixels aside, and the network's sky was cut by
	// as much, so the sky found ends 2 short of its border: what is within
	// SKY_EDGE of it is neither
	spread(sky, inside, w, h, SKY_EDGE)
	yes := 0
	for i in 0 ..< n {
		if sky[i] {
			mask[i] = SKY_YES
			yes += 1
		} else if inside[i] {
			mask[i] = SKY_EDGE_VALUE
		}
	}
	return mask, f32(yes) / f32(n)
}

// Drops the patches of `inside` that are too small, or that lie among the
// solid cells: what the points left over of a wall.
@(private = "file")
patches :: proc(inside: []bool, solid: []int, w, h, cw: int) {
	seen := make([]bool, len(inside), context.temp_allocator)
	patch := make([dynamic]i32, 0, 4096, context.temp_allocator)
	for start in 0 ..< len(inside) {
		if !inside[start] || seen[start] do continue
		clear(&patch)
		append(&patch, i32(start))
		seen[start] = true
		for k := 0; k < len(patch); k += 1 {
			i := int(patch[k])
			x, y := i % w, i / w
			for j in ([4]int{i - 1 if x > 0 else i, i + 1 if x < w - 1 else i, i - w if y > 0 else i, i + w if y < h - 1 else i}) {
				if inside[j] && !seen[j] {
					seen[j] = true
					append(&patch, i32(j))
				}
			}
		}
		// pixels within two cells of a solid one
		by_wall := 0
		for i in patch {
			cx, cy := int(i) % w / SKY_CELL, int(i) / w / SKY_CELL
			near: for dy in -2 ..= 2 do for dx in -2 ..= 2 {
				x, y := cx + dx, cy + dy
				if x < 0 || y < 0 || x >= cw || y * cw + x >= len(solid) do continue
				if solid[y * cw + x] >= SKY_CELL_POINTS {
					by_wall += 1
					break near
				}
			}
		}
		if f64(len(patch)) < SKY_PATCH * f64(w * h) || f64(by_wall) > 0.5 * f64(len(patch)) do for i in patch do inside[i] = false
	}
}

// The model's sure points, and how far from a camera they count.
Sky_Solid :: struct {
	points: [][3]f64, // RUB
	reach:  f64,
}

sky_solid :: proc(m: Colmap_Model, allocator := context.allocator) -> (s: Sky_Solid) {
	seen := make(map[int]int, len(m.points))
	defer delete(seen)
	for im in m.images do for o in im.observations do if o.point_id >= 0 do seen[o.point_id] += 1
	out := make([dynamic][3]f64, 0, len(m.points), allocator)
	for p in m.points do if p.error <= SKY_POINT_ERROR && seen[p.id] >= SKY_POINT_SEEN do append(&out, colmap_point_rub(p.xyz))
	s.points = out[:]
	// the flight's radius: the 90th percentile from the cameras' middle, on the ground
	middle: [3]f64
	for im in m.images do middle += colmap_camera_position(im) / f64(len(m.images))
	far := make([]f64, len(m.images))
	defer delete(far)
	for im, i in m.images {
		d := colmap_camera_position(im) - middle
		far[i] = math.sqrt(d.x * d.x + d.z * d.z)
	}
	slice.sort(far)
	if len(far) > 0 do s.reach = SKY_POINT_REACH * far[len(far) * 9 / 10]
	return
}

// Where they are in a photo, whichever photos they were seen in: at w x h,
// those in the picture.
sky_points :: proc(s: Sky_Solid, c: Sky_Camera, w, h: int, allocator := context.temp_allocator) -> []([2]f64) {
	out := make([dynamic][2]f64, allocator)
	for q in s.points {
		t := c.view * [4]f64{q.x, q.y, q.z, 1}
		if t.z >= 0 || t.x * t.x + t.y * t.y + t.z * t.z > s.reach * s.reach do continue
		x, y := c.cx - c.fx * t.x / t.z, c.cy + c.fy * t.y / t.z
		if x >= 0 && y >= 0 && x < f64(w) && y < f64(h) do append(&out, [2]f64{x, y})
	}
	return out[:]
}

// What of `may` reaches the top edge over its neighbours.
@(private = "file")
flood :: proc(may, sky: []bool, w, h: int) {
	todo := make([dynamic]i32, 0, 4096, context.temp_allocator)
	reach :: #force_inline proc(may, sky: []bool, todo: ^[dynamic]i32, i: int) {
		if may[i] && !sky[i] {
			sky[i] = true
			append(todo, i32(i))
		}
	}
	for x in 0 ..< w do reach(may, sky, &todo, x)
	for len(todo) > 0 {
		i := int(pop(&todo))
		x, y := i % w, i / w
		if x > 0 do reach(may, sky, &todo, i - 1)
		if x < w - 1 do reach(may, sky, &todo, i + 1)
		if y > 0 do reach(may, sky, &todo, i - w)
		if y < h - 1 do reach(may, sky, &todo, i + w)
	}
}

// out: within r pixels (a square) of a true one.
@(private = "file")
spread :: proc(from, out: []bool, w, h, r: int) {
	row := make([]bool, len(from), context.temp_allocator)
	for y in 0 ..< h {
		last := -r - 1
		for x in 0 ..< w {
			if from[y * w + x] do last = x
			row[y * w + x] = x - last <= r
		}
		last = w + r
		for x := w - 1; x >= 0; x -= 1 {
			if from[y * w + x] do last = x
			row[y * w + x] ||= last - x <= r
		}
	}
	for x in 0 ..< w {
		last := -r - 1
		for y in 0 ..< h {
			if row[y * w + x] do last = y
			out[y * w + x] = y - last <= r
		}
		last = h + r
		for y := h - 1; y >= 0; y -= 1 {
			if row[y * w + x] do last = y
			out[y * w + x] ||= last - y <= r
		}
	}
}

// out: no false one within r pixels; past the picture's edge there is none.
@(private = "file")
shrink :: proc(from, out: []bool, w, h, r: int) {
	not := make([]bool, len(from), context.temp_allocator)
	for v, i in from do not[i] = !v
	spread(not, out, w, h, r)
	for &v in out do v = !v
}

// ---- what floats before it

SKY_VOTES :: 3       // photos at least that see the sky where a splat is
SKY_SHARE :: 0.03    // and of those looking up at it: many photos make more mistakes
SKY_LARGE :: 0.1     // metres, a splat's longest axis: from here on its ends count too

// A photo's mask and what is needed to look up a point in it.
Sky_View :: struct {
	cam:  Sky_Camera,
	pos:  [3]f64, // the camera's
	w, h: int,
	mask: []u8,
}

sky_view :: proc(m: Colmap_Model, im: Colmap_Image, w, h: int, mask: []u8) -> Sky_View {
	return {sky_camera(m, im, w, h), colmap_camera_position(im), w, h, mask}
}

// Whether a splat floats: where a photo shows open sky nothing solid can be
// before it, however far. Most photos that look up at a floater do not show
// it, for the house is before it, so a few that see sky there are enough. Of
// 9,709 splats on a real building's walls and trees one had 3 votes, none 5;
// of the 150 large pale ones round it 102 had 3. Photos that look down have
// the ground behind it and nothing to say.
// A large one's middle may be inside the roof: it floats too if two of the
// four ends of its longer axes do. One end alone is a roof's edge.
sky_floats :: proc(views: []Sky_View, s: Packed_Splat) -> bool {
	if sky_before(views, s.pos) do return true
	size := [3]f32{f32(s.scale[0]), f32(s.scale[1]), f32(s.scale[2])}
	if max(size.x, size.y, size.z) < SKY_LARGE do return false
	R := quat_mat(f32(s.rot[0]), f32(s.rot[1]), f32(s.rot[2]), f32(s.rot[3]))
	least := 0
	if size[1] < size[least] do least = 1
	if size[2] < size[least] do least = 2
	ends := 0
	for k in 1 ..= 2 {
		a := (least + k) % 3
		d := size[a] * Vec3{R[0, a], R[1, a], R[2, a]}
		if sky_before(views, s.pos + d) do ends += 1
		if sky_before(views, s.pos - d) do ends += 1
	}
	return ends >= 2
}

@(private = "file")
sky_before :: proc(views: []Sky_View, p: Vec3) -> bool {
	least := math.sin(math.to_radians(f64(SKY_ABOVE)))
	up, sky := 0, 0
	q := [3]f64{f64(p.x), f64(p.y), f64(p.z)}
	for &v in views {
		d := q - v.pos
		if d.y <= 0 do continue
		if d.y * d.y < least * least * (d.x * d.x + d.y * d.y + d.z * d.z) do continue
		c := &v.cam
		z := -(c.view[2, 0] * d.x + c.view[2, 1] * d.y + c.view[2, 2] * d.z)
		if z <= 0 do continue
		x := c.cx + c.fx * (c.view[0, 0] * d.x + c.view[0, 1] * d.y + c.view[0, 2] * d.z) / z
		y := c.cy - c.fy * (c.view[1, 0] * d.x + c.view[1, 1] * d.y + c.view[1, 2] * d.z) / z
		if x < 0 || y < 0 || x >= f64(v.w) || y >= f64(v.h) do continue
		up += 1
		if v.mask[int(y) * v.w + int(x)] == SKY_YES do sky += 1
	}
	return sky >= SKY_VOTES && f64(sky) >= SKY_SHARE * f64(up)
}
