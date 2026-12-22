package cpu

// Where a photo shows open sky, from what is known of it already: no model
// that has learnt what sky looks like, and nothing that leaves the machine.
//
//   the horizon   the model is upright (the collector's), so every pixel's
//                 height above the horizon is known: under it is no sky
//   its look      smooth, light, and no redder or greener than it is blue
//   its place     it reaches the picture's top edge, over neighbours alike
//   the points    COLMAP's triangulated points are on solid things, whichever
//                 photos saw them: where several lie in what looks like sky,
//                 away from its border, it is a wall of the sky's colour
//
// What it leaves out is a gap; what it takes in wrongly is a hole in a roof.
// So it is careful: slivers do not count, and an edge of SKY_EDGE pixels round
// the sky is marked as neither.

import "core:math"

SKY_SIZE :: 640          // the masks' long side
SKY_NONE :: u8(0)
SKY_EDGE_VALUE :: u8(128)
SKY_YES :: u8(255)
SKY_EDGE :: 3            // pixels of the mask, between sky and the rest
SKY_ABOVE :: 1.0         // degrees over the horizon
SKY_STEP :: 9            // of 255: between the pixels 2 to either side, the most in a channel
SKY_LUMA :: 77           // of 255
SKY_TINT :: 13           // of 255: red or green over blue
SKY_SLIVER :: 4          // pixels: what no square of twice this and one fits into is none
SKY_CELL :: 16           // pixels: a cell with this many
SKY_CELL_POINTS :: 3     // points or more well inside the sky is solid, and those round it
SKY_POINT_ERROR :: 2.0   // pixels: points COLMAP is less sure of do not count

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
// The mask is in `allocator`.
sky_find :: proc(rgb: []u8, w, h: int, cam: Sky_Camera, points: [][2]f64, allocator := context.allocator) -> (mask: []u8, share: f32) {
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
	for y in 0 ..< h do for x in 0 ..< w {
		i := y * w + x
		if !may[i] do continue
		r, g, b := int(rgb[3 * i]), int(rgb[3 * i + 1]), int(rgb[3 * i + 2])
		ok := max(r, g) - b <= SKY_TINT && (3 * r + 6 * g + b) >= 10 * SKY_LUMA
		for c in 0 ..< 3 do if ok {
			ok = abs(at(rgb, w, h, x - 2, y, c) - at(rgb, w, h, x + 2, y, c)) <= SKY_STEP && abs(at(rgb, w, h, x, y - 2, c) - at(rgb, w, h, x, y + 2, c)) <= SKY_STEP
		}
		may[i] = ok
	}

	sky := make([]bool, n, context.temp_allocator)
	inside := make([]bool, n, context.temp_allocator)
	flood(may, sky, w, h)
	// the points well inside it: those at its border are the roof's
	shrink(sky, inside, w, h, SKY_SLIVER)
	cw, ch := (w + SKY_CELL - 1) / SKY_CELL, (h + SKY_CELL - 1) / SKY_CELL
	solid := make([]int, cw * ch, context.temp_allocator)
	walls := false
	for p in points {
		x, y := int(p.x), int(p.y)
		if p.x < 0 || p.y < 0 || x >= w || y >= h || !inside[y * w + x] do continue
		solid[y / SKY_CELL * cw + x / SKY_CELL] += 1
		walls ||= solid[y / SKY_CELL * cw + x / SKY_CELL] >= SKY_CELL_POINTS
	}
	if walls {
		for cy in 0 ..< ch do for cx in 0 ..< cw do if solid[cy * cw + cx] >= SKY_CELL_POINTS {
			for y in max(cy - 1, 0) * SKY_CELL ..< min((cy + 2) * SKY_CELL, h) do for x in max(cx - 1, 0) * SKY_CELL ..< min((cx + 2) * SKY_CELL, w) do may[y * w + x] = false
		}
		for &v in sky do v = false
		flood(may, sky, w, h)
		shrink(sky, inside, w, h, SKY_SLIVER)
	}
	spread(inside, sky, w, h, SKY_SLIVER) // without its slivers

	// the step test looks 2 pixels aside, so the sky found ends 2 short of
	// its border: what is within SKY_EDGE of it is neither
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

// Where the model's sure points are in a photo, whichever photos they were
// seen in: at w x h, those in the picture.
sky_points :: proc(m: Colmap_Model, im: Colmap_Image, w, h: int, allocator := context.temp_allocator) -> []([2]f64) {
	c := sky_camera(m, im, w, h)
	out := make([dynamic][2]f64, allocator)
	for p in m.points {
		if p.error > SKY_POINT_ERROR do continue
		q := colmap_point_rub(p.xyz)
		t := c.view * [4]f64{q.x, q.y, q.z, 1}
		if t.z >= 0 do continue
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
