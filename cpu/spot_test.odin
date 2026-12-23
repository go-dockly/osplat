package cpu

import "core:math"
import "core:math/linalg"
import "core:testing"

@(private = "file")
ball :: proc(pos: Vec3, alpha: u32, s: f32) -> Packed_Splat {
	return {pos = pos, rgba = 0x00a0a0a0 | alpha << 24, rot = {0, 0, 0, 1}, scale = {f16(s), f16(s), f16(s), 0}}
}

// A wall 6 x 4 m at z = 0 with a hole a metre wide in it, a second wall 3 m
// behind, a hedge before the left half, and a post before the right.
@(private = "file")
house :: proc() -> [dynamic]Packed_Splat {
	s := make([dynamic]Packed_Splat, context.temp_allocator)
	for x in -30 ..= 30 do for y in 0 ..= 40 {
		p := Vec3{0.1 * f32(x), 0.1 * f32(y), 0}
		if linalg.length(p - {0, 2, 0}) > 0.5 do append(&s, ball(p, 240, 0.07))
		append(&s, ball(p - {0, 0, 3}, 240, 0.07))
	}
	for x in -30 ..= -12 do for y in 0 ..= 12 do append(&s, ball({0.1 * f32(x), 0.1 * f32(y), 2}, 240, 0.07))
	for y in 0 ..= 30 do append(&s, ball({2, 0.1 * f32(y), 1}, 250, 0.1))
	return s
}

@(private = "file")
W :: 800
@(private = "file")
H :: 600

@(private = "file")
from :: proc(eye, to: Vec3) -> Project_Camera {
	near, far := clip_planes(10, false, 0)
	return {view = look_at(eye, to, {0, 1, 0}), proj = perspective(50, f32(W) / H, near, far), screen = {W, H}, near = near, far = far}
}

@(private = "file")
photo :: proc(eye, to: Vec3) -> Spot_Photo {
	v := look_at(eye, to, {0, 1, 0})
	d: matrix[4, 4]f64
	for i in 0 ..< 4 do for j in 0 ..< 4 do d[i, j] = f64(v[i, j])
	return spot_photo(d, {width = W, height = H, fx = 600, fy = 600, cx = W / 2, cy = H / 2}, 0)
}

@(private = "file")
off :: proc(a, b: Vec3) -> f32 {return linalg.length(a - b)}

@(test)
a_click_in_a_hole_is_on_the_wall :: proc(t: ^testing.T) {
	s := house()
	spot, ok := spot_find(s[:], nil, from({0, 2, 9}, {0, 2, 0}), {W / 2, H / 2})
	testing.expectf(t, ok && spot.flat && off(spot.at, {0, 2, 0}) < 0.08 && spot.normal.z > 0.99, "straight on: %v", spot)
	testing.expectf(t, abs(spot.hole - 3) < 0.15, "the click went 3 m behind it: %v", spot.hole)
	spot, ok = spot_find(s[:], nil, from({4, 4, 8}, {0.1, 2, 0}), {W / 2, H / 2})
	testing.expectf(t, ok && spot.flat && off(spot.at, {0.1, 2, 0}) < 0.12 && spot.normal.z > 0.99 && spot.hole > 2, "aslant: %v", spot)
	// where there is no hole, the wall, and the post before it is itself
	spot, ok = spot_find(s[:], nil, from({0, 2, 9}, {-1.5, 3, 0}), {W / 2, H / 2})
	testing.expectf(t, ok && spot.flat && off(spot.at, {-1.5, 3, 0}) < 0.1 && spot.hole == 0, "the wall: %v", spot)
	spot, ok = spot_find(s[:], nil, from({2, 2, 9}, {2, 2, 0}), {W / 2, H / 2})
	testing.expectf(t, ok && abs(spot.at.z - 1) < 0.15 && spot.hole == 0, "the post: %v", spot)
	// a hand from a corner it is the side that was clicked, whatever is round it
	for y in 0 ..= 40 do for z in 1 ..= 40 do append(&s, ball({3, 0.1 * f32(y), -0.1 * f32(z)}, 240, 0.07))
	spot, ok = spot_find(s[:], nil, from({14, 3, 14}, {2.6, 3.4, 0}), {W / 2, H / 2})
	testing.expectf(t, ok && off(spot.at, {2.6, 3.4, 0}) < 0.15 && spot.hole == 0 && (!spot.flat || spot.normal.z > 0.95), "by the corner: %v", spot)
	_, ok = spot_find(s[:], nil, from({0, 2, 9}, {0, 20, 0}), {W / 2, H / 2})
	testing.expect(t, !ok, "the sky")
}

@(test)
who_shows_a_spot :: proc(t: ^testing.T) {
	s := house()
	spot := Spot{at = {-2, 1, 0}, normal = {0, 0, 1}, flat = true}
	photos := []Spot_Photo {
		photo({-2, 1, 8}, {-2, 1, 0}),     // 0 the hedge is before it
		photo({-2, 7, 6}, {-2, 1, 0}),     // 1 over the hedge, from above
		photo({-2.2, 7.1, 6}, {-2, 1, 0}), // 2 the next frame
		photo({-2, 7, 6}, {-2, 1, 12}),    // 3 looks away
		photo({-2, 1, -8}, {-2, 1, 0}),    // 4 from behind
		photo({9, 2, 2}, {-2, 1, 0}),      // 5 along the wall, past the hedge
		photo({-2, 1, 1}, {-2, 1, 0}),     // 6 between hedge and wall
	}
	v := spot_views(s[:], nil, spot, photos, context.temp_allocator)
	want := [?]Spot_Shown{.Hidden, .Shown, .Shown, .Outside, .Outside, .Shown, .Shown}
	for w, k in want do testing.expectf(t, v[k].shown == w, "photo %d: %v, not %v", k, v[k], w)
	testing.expectf(t, off(photos[5].eye, {9, 2, 2}) < 1e-4, "taken from %v", photos[5].eye)
	testing.expectf(t, abs(v[1].px.x - W / 2) < 0.01 && abs(v[1].px.y - H / 2) < 0.01, "in the picture's middle: %v", v[1].px)
	aside := []Spot_Photo{photo({-2, 1, 10}, {-4, 0, 0})} // looks to the left of it and under it: it is up on the right
	a := spot_views(nil, nil, spot, aside, context.temp_allocator)[0]
	testing.expectf(t, a.px.x > W / 2 + 50 && a.px.y < H / 2 - 30, "up on the right: %v", a.px)
	testing.expectf(t, abs(v[1].angle - 45) < 0.1 && v[1].side.y > 0.7 && abs(v[1].side.x) < 0.01, "from above: %v", v[1])
	testing.expectf(t, v[5].angle > SPOT_SLANT && v[5].side.x > 0.9, "along the wall, from the right: %v", v[5])
	testing.expect(t, v[1].place == v[2].place && v[1].place != v[6].place && v[0].place == -1, "two frames are one place")
	sum := spot_sum(v)
	testing.expect_value(t, sum, Spot_Sum{photos = 7, shown = 4, hidden = 1, good = 3, places = 2, straight = 0, nearest = 1, above = 1})
	best := spot_best(v, context.temp_allocator)
	testing.expect(t, len(best) == 4 && best[0] == 6 && best[3] == 5, "the straightest first")
	// a deleted hedge hides nothing
	marks := make([]Marks, len(s), context.temp_allocator)
	for p, i in s do if p.pos.z == 2 do marks[i] = {.Deleted}
	testing.expect_value(t, spot_views(s[:], marks, spot, photos, context.temp_allocator)[0].shown, Spot_Shown.Shown)
	// a faint veil does not hide it, three do
	veil := make([dynamic]Packed_Splat, context.temp_allocator)
	for z in 3 ..= 5 {
		append(&veil, ball({-2, 1, f32(z)}, 64, 0.5))
		shown := spot_views(veil[:], nil, spot, photos[:1], context.temp_allocator)[0].shown
		testing.expectf(t, shown == (.Shown if z < 5 else .Hidden), "%d veils: %v", z - 2, shown)
	}
	testing.expect(t, math.pow(f32(191.0 / 255), 2) > 0.5 && math.pow(f32(191.0 / 255), 3) < 0.5)
}

@(test)
what_a_spot_needs :: proc(t: ^testing.T) {
	for c in ([]struct{s: Spot_Sum, seen, advice: string} {
		{{photos = 9}, "No photo shows it.", "Film it."},
		{{photos = 9, hidden = 2}, "No photo shows it: in 2 photos something is in the way.", "Film it from this side of what is in the way."},
		{{photos = 9, shown = 3}, "3 photos show it, all at a slant.", "Film it straight on."},
		{{photos = 9, shown = 3, good = 1, places = 1}, "1 photo shows it well, from 1 place.", "That is little: film it straight on, moving along it."},
		{{photos = 9, shown = 9, good = 8, places = SPOT_FEW}, "8 photos show it well, from 4 places.", "That should do: if it has holes, it is not for want of photos."},
	}) {
		seen, advice := spot_says(c.s, context.temp_allocator)
		testing.expect_value(t, seen, c.seen)
		testing.expect_value(t, advice, c.advice)
	}
}
