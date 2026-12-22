package cpu

import "core:testing"

@(private = "file")
GREY :: u32(205 | 208 << 8 | 212 << 16)
@(private = "file")
BRICK :: u32(150 | 70 << 8 | 55 << 16)

@(private = "file")
ball :: proc(pos: Vec3, rgb: u32, alpha: u32, s: f32) -> Packed_Splat {
	return {pos = pos, rgba = rgb | alpha << 24, rot = {0, 0, 0, 1}, scale = {f16(s), f16(s), f16(s), 0}}
}

// A brick wall at z = 0, 4 x 4 m, a haze blob a metre before it, and a grey
// post of the haze's colour 3 m to the side. haze: from this index on; post too.
@(private = "file")
scene :: proc() -> (s: [dynamic]Packed_Splat, haze, post: int) {
	s.allocator = context.temp_allocator
	for x in -20 ..= 20 do for y in -20 ..= 20 do append(&s, ball({0.1 * f32(x), 0.1 * f32(y), 0}, BRICK, 240, 0.06))
	haze = len(s)
	for x in -3 ..= 3 do for y in -3 ..= 3 do for z in -1 ..= 1 do append(&s, ball({0.1 * f32(x), 0.1 * f32(y), 1 + 0.1 * f32(z)}, GREY, 12, 0.08))
	post = len(s)
	for y in -10 ..= 10 do append(&s, ball({3, 0.1 * f32(y), 1}, GREY, 240, 0.06))
	return
}

@(private = "file")
front :: proc() -> Project_Camera {
	near, far := clip_planes(5, false, 0)
	return {view = look_at({0, 0, 8}, {}, {0, 1, 0}), proj = perspective(40, 1, near, far), screen = {400, 400}, near = near, far = far}
}

// The first click takes the wall, the second what hangs before it, and
// growing from there takes the whole blob and nothing else.
@(test)
a_second_click_takes_the_haze :: proc(t: ^testing.T) {
	s, haze, post := scene()
	marks := make([]Marks, len(s), context.temp_allocator)
	hits := pick_at(s[:], marks, front(), {200, 200})
	first, ok := pick_strongest(hits, marks, .All)
	testing.expect(t, ok && first.index < haze, "the wall gives the pixel most")
	second, ok2 := pick_strongest(hits, marks, .Unselected, first.depth - 0.1)
	testing.expect(t, ok2 && second.index >= haze && second.index < post, "the haze is next forward")
	g := grow(s[:], marks, {}, {}, second.index, 0.1, 2, 100_000, context.temp_allocator)
	testing.expect_value(t, len(g.list), post - haze)
	for i in g.list do testing.expect(t, int(i) >= haze && int(i) < post, "only the blob")
	testing.expect(t, !g.stopped && !g.edge, "all of it, well inside the reach")
	// as far as the post, but nothing leads there
	far := grow(s[:], marks, {}, {}, second.index, 0.1, 8, 100_000, context.temp_allocator)
	testing.expect_value(t, len(far.list), post - haze)
	// any colour: through the gap of a metre at a coarser cell it does take the wall
	any_colour := grow(s[:], marks, {}, {}, second.index, 1, 16, 100_000, context.temp_allocator)
	testing.expect(t, len(any_colour.list) > post - haze, "the colour is what held it")
}

// The shares are the raster's for that pixel, and what is deleted is not there.
@(test)
a_click_sees_what_is_drawn :: proc(t: ^testing.T) {
	s := []Packed_Splat{ball({0, 0, 0}, BRICK, 255, 1), ball({0, 0, 1}, GREY, 51, 1), ball({0, 0, 2}, GREY, 102, 1), ball({2, 0, 1}, GREY, 255, 0.1)}
	marks := make([]Marks, 4, context.temp_allocator)
	hits := pick_at(s, marks, front(), {200, 200})
	testing.expect_value(t, len(hits), 3)
	if len(hits) == 3 {
		want, which := [3]f32{0.4, 0.6 * 0.2, 0.6 * 0.8}, [3]int{2, 1, 0}
		for h, k in hits do testing.expectf(t, abs(h.share - want[k]) < 1e-3 && h.index == which[k], "%v", h)
	}
	marks[2] = {.Deleted}
	hits = pick_at(s, marks, front(), {200, 200})
	testing.expect(t, len(hits) == 2 && abs(hits[0].share - 0.2) < 1e-3, "the deleted one lets the light through")
	// Alt sees only the selected, Shift only the others
	marks[1] = {.Selected}
	sel, _ := pick_strongest(hits, marks, .Selected)
	rest, _ := pick_strongest(hits, marks, .Unselected)
	testing.expect(t, sel.index == 1 && rest.index == 0)
	// off the middle, against the reference's own projection: the same splat
	aside := front()
	q, _ := project_splat(s[3], aside)
	px := [2]f32{(q.ndc.x + 1) * 200, (1 - q.ndc.y) * 200}
	hits = pick_at(s, marks, aside, px)
	best, ok := pick_strongest(hits, marks, .All)
	testing.expect(t, ok && best.index == 3, "the small one where it is drawn")
}

// A streak is next to what it lies across, not only to what is near its
// middle; the guard stops round the click; what is hidden is left alone.
@(test)
growing_keeps_to_its_limits :: proc(t: ^testing.T) {
	streak := ball({}, GREY, 20, 0.05)
	streak.scale[0] = 1
	s := []Packed_Splat{streak, ball({1.4, 0, 0}, GREY, 20, 0.05), ball({0, 1.4, 0}, GREY, 20, 0.05)}
	g := grow(s, nil, {}, {}, 0, 0.1, 2, 100, context.temp_allocator)
	testing.expect(t, len(g.list) == 2 && g.list[1] == 1, "along the streak, not across it")

	row := make([dynamic]Packed_Splat, context.temp_allocator)
	for x in -100 ..= 100 do append(&row, ball({0.1 * f32(x), 0, 0}, GREY, 240, 0.05))
	long := grow(row[:], nil, {}, {}, 100, 0.1, 2, 100_000, context.temp_allocator)
	testing.expect(t, long.edge && !long.stopped)
	for i in long.list do testing.expect(t, abs(row[i].pos.x) <= 2.001, "no further than the reach")
	few := grow(row[:], nil, {}, {}, 100, 0.1, 8, 20, context.temp_allocator)
	testing.expectf(t, few.stopped && len(few.list) >= 20 && len(few.list) < 40, "stopped at %d", len(few.list))
	for i in few.list do testing.expect(t, abs(row[i].pos.x) < 2.5, "the ones round the click")

	marks := make([]Marks, len(row), context.temp_allocator)
	marks[103] = {.Deleted}
	cut := Cut{kind = .Rect, half = {0.55, 5}}
	for i in grow(row[:], marks, cut, {}, 100, 0.1, 2, 100_000, context.temp_allocator).list do testing.expect(t, i != 103 && abs(row[i].pos.x) < 0.56, "nothing hidden")
}
