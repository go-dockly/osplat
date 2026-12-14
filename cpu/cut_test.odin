package cpu

import "core:testing"

@(private = "file")
near :: proc(a, b: [2]f32, eps: f32 = 1e-4) -> bool {
	return abs(a.x - b.x) < eps && abs(a.y - b.y) < eps
}

// The axes follow the view: at azimuth 45 the shape's u runs along the
// screen's right, which is (+x, -z) on the ground; a rectangle and an
// ellipse of the same size agree on the axes and differ on the diagonal.
@(test)
cut_shape :: proc(t: ^testing.T) {
	r := Cut{kind = .Rect, centre = {2, 3}, half = {4, 1}, angle = 45}
	u, _ := cut_axes(45)
	testing.expect(t, near(u, {0.70710678, -0.70710678}))
	testing.expect(t, abs(cut_measure(r, r.centre + u * 4) - 1) < 1e-5, "u end on the outline")
	testing.expect(t, inside_cut(r, 2, 0, 3) && !inside_cut(r, 2 + 5 * u.x, 0, 3 + 5 * u.y))
	e := r
	e.kind = .Ellipse
	corner := cut_world(r, {3.5, 0.9})
	testing.expect(t, inside_cut(r, corner.x, 0, corner.y) && !inside_cut(e, corner.x, 0, corner.y), "a corner: in the box, out of the ellipse")
	testing.expect(t, near(cut_local(r, cut_world(r, {1.5, -0.25})), {1.5, -0.25}), "local and world round trip")
	testing.expect(t, inside_cut({}, 1e6, 7, -1e6), "no cut keeps everything")

	splats := []Packed_Splat{{pos = {2, 50, 3}}, {pos = {20, 0, 3}}, {pos = {corner.x, -9, corner.y}}}
	kept := cut_splats(splats, e)
	testing.expect(t, len(kept) == 1 && kept[0].pos.y == 50, "inside at any height, the rest gone")
}

// Drawing, moving and resizing with the mouse.
@(test)
cut_editing :: proc(t: ^testing.T) {
	c: Cut
	d := cut_drag_begin(&c, {1, 1}, 0.1, .Rect, 0)
	testing.expect_value(t, d.edit, Cut_Edit.New)
	cut_drag_update(&c, d, {5, -3}) // azimuth 0: u is +x, v is -z
	testing.expect(t, near(c.centre, {3, -1}) && near(c.half, {2, 2}), "opposite corners")
	testing.expect(t, c.kind == .Rect && c.angle == 0)

	d = cut_drag_begin(&c, {3.5, -1.2}, 0.1, .Rect, 0)
	testing.expect_value(t, d.edit, Cut_Edit.Move)
	cut_drag_update(&c, d, {4.5, 0.8})
	testing.expect(t, near(c.centre, {4, 1}) && near(c.half, {2, 2}), "moved, same size")

	// the right edge (u = +2), away from the corners: only u changes, the
	// left edge stays
	d = cut_drag_begin(&c, {6.05, 1.2}, 0.1, .Rect, 0)
	testing.expect(t, d.edit == .Resize && d.sides == {1, 0})
	cut_drag_update(&c, d, {8, 1.2})
	testing.expect(t, near(c.half, {3, 2}) && near(c.centre, {5, 1}), "right edge to x 8, left stays at 2")

	// a corner moves both
	corner := cut_world(c, {3, 2})
	d = cut_drag_begin(&c, corner, 0.1, .Rect, 0)
	testing.expect(t, d.edit == .Resize && d.sides == {1, 1})

	// outside a cut: a new one, of the shape asked for, along the view now
	d = cut_drag_begin(&c, {50, 50}, 0.1, .Ellipse, 30)
	testing.expect(t, d.edit == .New && c.kind == .Ellipse && c.angle == 30)
	cut_drag_update(&c, d, {50, 50})
	testing.expect(t, c.half == {CUT_MIN_HALF, CUT_MIN_HALF}, "a click is not an empty cut")
}

// With heights, a box: the haze above the roof and under the ground goes,
// the footprint test still holds between them.
@(test)
cut_volume :: proc(t: ^testing.T) {
	c := Cut{kind = .Rect, centre = {0, 0}, half = {5, 5}, heights = true, bottom = -0.5, top = 8}
	testing.expect(t, inside_cut(c, 1, 0, 1) && inside_cut(c, 1, 8, 1) && inside_cut(c, 1, -0.5, 1), "between, edges included")
	testing.expect(t, !inside_cut(c, 1, 8.01, 1) && !inside_cut(c, 1, -0.6, 1), "above the top, under the bottom")
	testing.expect(t, !inside_cut(c, 6, 3, 1), "outside the footprint at a good height")
	splats := []Packed_Splat{{pos = {0, 20, 0}}, {pos = {0, 3, 0}}, {pos = {0, -4, 0}}}
	kept := cut_splats(splats, c)
	testing.expect(t, len(kept) == 1 && kept[0].pos.y == 3)
	cut_move_height(&c, true, -100)
	testing.expect(t, c.top == c.bottom + CUT_MIN_HEIGHT, "the top stops above the bottom")
	cut_move_height(&c, false, 100)
	testing.expect(t, c.bottom == c.top - CUT_MIN_HEIGHT, "the bottom stops under the top")
}

@(test)
cut_flag :: proc(t: ^testing.T) {
	c := Cut{kind = .Ellipse, centre = {-1.25, 3.5}, half = {12, 7.25}, angle = 52.5}
	back, ok := parse_cut(format_cut(c))
	testing.expect(t, ok && back == c, "format and parse round trip")
	c.heights, c.bottom, c.top = true, -1.5, 9.25
	back, ok = parse_cut(format_cut(c))
	testing.expect(t, ok && back == c, "with heights too")
	for bad in ([]string{"circle,0,0,1,1,0", "rect,0,0,1,1", "rect,0,0,-1,1,0", "rect,0,0,1,x,0", "rect,0,0,1,1,0,5,2", "rect,0,0,1,1,0,1"}) {
		_, bok := parse_cut(bad)
		testing.expectf(t, !bok, "%q refused", bad)
	}
}
