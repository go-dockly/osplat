package cpu

// The cut: a rectangle or an ellipse on the ground, drawn in the game camera
// (B, see main.odin), that keeps the splats whose footprint (x, z) is inside
// it: the property without its neighbours. With heights, a box or a
// cylinder: only what lies between the bottom and the top, without the haze
// above the roofs and under the ground. It replaces
// picking a polygon point by point (--crop still takes one).
//
// The shape's axes are the view's at the azimuth it was drawn at: u along the
// screen's right on the ground, v away from the camera. Turning the view
// until the plot sits square on screen and then dragging gives a box along
// the plot.
//
// The same test runs in three places: here, to prune at load (--cut); in
// the project pass, to drop the splats outside it live (Enter); and in the
// overlay that draws it. `cut_measure` is the one formula: 1 on the outline,
// below 1 inside.

import "core:fmt"
import "core:math"
import "core:math/linalg"
import "core:strconv"
import "core:strings"

Cut_Kind :: enum u32 {
	None,
	Rect,
	Ellipse,
}

Cut :: struct {
	kind:    Cut_Kind,
	centre:  [2]f32, // x, z
	half:    [2]f32, // along u, v
	angle:   f32,    // degrees: the azimuth of the view the axes follow
	heights: bool,   // y must also lie in [bottom, top]
	bottom:  f32,
	top:     f32,
	// Whole splats only: the splat's visible extent (where its own opacity
	// falls under 1/255, at most 3 sigma: what the tile raster draws) must
	// fit inside, not just its centre. Takes the faint streaks that reach
	// across the cut's edges.
	contain: bool,
}

CUT_MIN_HEIGHT :: f32(0.25) // metres between bottom and top

// The shape's axes on the ground, as (x, z): u the view's right, v away.
cut_axes :: proc(angle: f32) -> (u, v: [2]f32) {
	az := math.to_radians(angle)
	return {math.cos(az), -math.sin(az)}, {-math.sin(az), -math.cos(az)}
}

cut_local :: proc(c: Cut, p: [2]f32) -> [2]f32 {
	u, v := cut_axes(c.angle)
	d := p - c.centre
	return {d.x * u.x + d.y * u.y, d.x * v.x + d.y * v.y}
}

cut_world :: proc(c: Cut, l: [2]f32) -> [2]f32 {
	u, v := cut_axes(c.angle)
	return c.centre + u * l.x + v * l.y
}

// 1 on the outline, less inside: max(|u|/a, |v|/b) for the rectangle, the
// elliptic radius for the ellipse.
cut_measure :: proc(c: Cut, p: [2]f32) -> f32 {
	l := cut_local(c, p)
	q := l / [2]f32{max(c.half.x, 1e-6), max(c.half.y, 1e-6)}
	switch c.kind {
	case .Rect:    return max(abs(q.x), abs(q.y))
	case .Ellipse: return math.sqrt(q.x * q.x + q.y * q.y)
	case .None:
	}
	return 0
}

inside_cut :: proc(c: Cut, x, y, z: f32) -> bool {
	if c.kind == .None do return true
	if c.heights && (y < c.bottom || y > c.top) do return false
	return cut_measure(c, {x, z}) <= 1
}

// Raises or lowers the top or the bottom; they stay CUT_MIN_HEIGHT apart.
cut_move_height :: proc(c: ^Cut, top: bool, by: f32) {
	if top {
		c.top = max(c.top + by, c.bottom + CUT_MIN_HEIGHT)
	} else {
		c.bottom = min(c.bottom + by, c.top - CUT_MIN_HEIGHT)
	}
}

// How far a splat shows along the cut's axes u and v and along y: its
// visible extent, sqrt(2 ln(255 alpha)) sigma up to 3 sigma (the tile raster's
// splat_extent), 0 for a splat under 1/255.
cut_reach :: proc(c: Cut, s: Packed_Splat) -> [3]f32 {
	alpha := f32(s.rgba >> 24) / 255
	if alpha * 255 <= 1 do return {}
	k := min(f32(3), math.sqrt(2 * math.ln(255 * alpha)))
	sigma := covariance(s)
	u2, v2 := cut_axes(c.angle)
	along :: proc(sigma: matrix[3, 3]f32, n: [3]f32) -> f32 {
		return math.sqrt(max(linalg.dot(n, sigma * n), 0))
	}
	return k * [3]f32{along(sigma, {u2.x, 0, u2.y}), along(sigma, {v2.x, 0, v2.y}), math.sqrt(max(sigma[1, 1], 0))}
}

// The test for a whole splat: its centre, or with contain its visible extent.
inside_cut_splat :: proc(c: Cut, s: Packed_Splat) -> bool {
	if c.kind == .None do return true
	if !c.contain do return inside_cut(c, s.pos.x, s.pos.y, s.pos.z)
	e := cut_reach(c, s)
	if c.heights && (s.pos.y - e.z < c.bottom || s.pos.y + e.z > c.top) do return false
	l := cut_local(c, {s.pos.x, s.pos.z})
	q := ([2]f32{abs(l.x), abs(l.y)} + e.xy) / [2]f32{max(c.half.x, 1e-6), max(c.half.y, 1e-6)}
	// the corner of the splat's box nearest the outline, for the ellipse: a
	// little stricter than the ellipse itself
	m := max(q.x, q.y) if c.kind == .Rect else math.sqrt(q.x * q.x + q.y * q.y)
	return m <= 1
}

// Keeps the splats inside the cut, in order; returns the kept part.
cut_splats :: proc(splats: []Packed_Splat, c: Cut) -> []Packed_Splat {
	if c.kind == .None do return splats
	kept := 0
	for s in splats {
		if inside_cut_splat(c, s) {
			splats[kept] = s
			kept += 1
		}
	}
	return splats[:kept]
}

// ---- editing with the mouse ---------------------------------------------

Cut_Edit :: enum {
	None,
	New,    // drawn from the press to the cursor
	Move,   // pressed inside: follows the cursor
	Resize, // pressed on the outline: those sides follow it, the opposite ones stay
}

Cut_Drag :: struct {
	edit:   Cut_Edit,
	start:  [2]f32, // ground point pressed
	before: Cut,    // the cut when pressed
	sides:  [2]i32, // Resize: -1 or +1 for the side of u and of v that moves, 0 none
}

CUT_MIN_HALF :: f32(0.05) // metres: a click does not make an empty cut

// A press at ground point p. tol: how near the outline counts as on it,
// world units (a few pixels' worth). A new cut gets the view's axes.
cut_drag_begin :: proc(c: ^Cut, p: [2]f32, tol: f32, kind: Cut_Kind, view_azimuth: f32) -> Cut_Drag {
	d := Cut_Drag{start = p, before = c^}
	if c.kind != .None {
		m := cut_measure(c^, p)
		near := tol / max(min(c.half.x, c.half.y), 1e-6)
		if abs(m - 1) <= near {
			l := cut_local(c^, p)
			q := l / c.half
			d.edit = .Resize
			// a corner moves both sides, an edge one; on an ellipse, the
			// diagonals both and the ends of an axis one
			if abs(q.x) >= 0.5 * m do d.sides.x = 1 if q.x > 0 else -1
			if abs(q.y) >= 0.5 * m do d.sides.y = 1 if q.y > 0 else -1
			return d
		}
		if m < 1 {
			d.edit = .Move
			return d
		}
	}
	d.edit = .New
	c^ = {kind = kind, centre = p, angle = view_azimuth}
	d.before = c^
	return d
}

cut_drag_update :: proc(c: ^Cut, d: Cut_Drag, p: [2]f32) {
	switch d.edit {
	case .None:
	case .Move:
		c.centre = d.before.centre + (p - d.start)
	case .New:
		// the press and the cursor are opposite corners
		a := cut_local(d.before, d.start)
		b := cut_local(d.before, p)
		c.half = {max(abs(b.x - a.x) * 0.5, CUT_MIN_HALF), max(abs(b.y - a.y) * 0.5, CUT_MIN_HALF)}
		c.centre = cut_world(d.before, (a + b) * 0.5)
	case .Resize:
		b := d.before
		l := cut_local(b, p)
		mid := [2]f32{}
		half := b.half
		for k in 0 ..< 2 {
			if d.sides[k] == 0 do continue
			fixed := -f32(d.sides[k]) * b.half[k]
			half[k] = max(abs(l[k] - fixed) * 0.5, CUT_MIN_HALF)
			mid[k] = (l[k] + fixed) * 0.5
		}
		c.half = half
		c.centre = cut_world(b, mid)
	}
}

// ---- the flag -----------------------------------------------------------

// "rect,CX,CZ,A,B,ANGLE" or "ellipse,…": centre, half sizes, azimuth; with
// heights ",BOTTOM,TOP" after them; ",contain" last for whole splats.
format_cut :: proc(c: Cut, allocator := context.temp_allocator) -> string {
	name := "ellipse" if c.kind == .Ellipse else "rect"
	tail := ",contain" if c.contain else ""
	if c.heights {
		return fmt.aprintf("%s,%.3f,%.3f,%.3f,%.3f,%.2f,%.3f,%.3f%s", name, c.centre.x, c.centre.y, c.half.x, c.half.y, c.angle, c.bottom, c.top, tail, allocator = allocator)
	}
	return fmt.aprintf("%s,%.3f,%.3f,%.3f,%.3f,%.2f%s", name, c.centre.x, c.centre.y, c.half.x, c.half.y, c.angle, tail, allocator = allocator)
}

parse_cut :: proc(s: string) -> (c: Cut, ok: bool) {
	parts := strings.split(s, ",", context.temp_allocator)
	if len(parts) > 0 && strings.trim_space(parts[len(parts) - 1]) == "contain" {
		c.contain = true
		parts = parts[:len(parts) - 1]
	}
	if len(parts) != 6 && len(parts) != 8 do return {}, false
	contain := c.contain
	defer if ok do c.contain = contain
	switch strings.trim_space(parts[0]) {
	case "rect":    c.kind = .Rect
	case "ellipse": c.kind = .Ellipse
	case:           return {}, false
	}
	f: [5]f32
	for k in 0 ..< 5 {
		f[k] = strconv.parse_f32(strings.trim_space(parts[k + 1])) or_return
	}
	if f[2] <= 0 || f[3] <= 0 do return {}, false
	c.centre, c.half, c.angle = {f[0], f[1]}, {f[2], f[3]}, f[4]
	if len(parts) == 8 {
		c.heights = true
		c.bottom = strconv.parse_f32(strings.trim_space(parts[6])) or_return
		c.top = strconv.parse_f32(strings.trim_space(parts[7])) or_return
		if c.top <= c.bottom do return {}, false
	}
	return c, true
}
