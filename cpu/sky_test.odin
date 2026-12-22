package cpu

import "core:math"
import "core:testing"

@(private = "file")
W :: 160
@(private = "file")
H :: 120

// A camera at pos, level, looking along -z, 90 degrees wide.
@(private = "file")
level :: proc(pos: [3]f64) -> Sky_Camera {
	v: matrix[4, 4]f64 = 1
	v[0, 3], v[1, 3], v[2, 3] = -pos.x, -pos.y, -pos.z
	return {80, 80, 80, 60, v}
}

// Pale sky down to the horizon at row 60 and grey road under it, as light; a
// brick house from row 30; beside it a wall as white as the sky, its edge soft.
@(private = "file")
picture :: proc() -> []u8 {
	rgb := make([]u8, W * H * 3, context.temp_allocator)
	for y in 0 ..< H do for x in 0 ..< W {
		c := [3]u8{u8(215 - y / 4), u8(222 - y / 4), u8(232 - y / 5)}
		if y >= 60 do c = {200, 204, 210}
		if x >= 30 && x < 70 && y >= 30 do c = {150, 80, 60}
		if x >= 100 && x < 140 && y >= 30 && y < 60 do c = {212, 218, 226}
		copy(rgb[3 * (y * W + x):], c[:])
	}
	return rgb
}

@(test)
the_sky_is_found :: proc(t: ^testing.T) {
	rgb := picture()
	at :: proc(m: []u8, x, y: int) -> u8 {return m[y * W + x]}
	mask, share := sky_find(rgb, W, H, level({}), nil, nil, context.temp_allocator)
	testing.expect(t, share > 0.3 && share < 0.5)
	testing.expect_value(t, at(mask, 10, 10), SKY_YES)
	testing.expect_value(t, at(mask, 85, 50), SKY_YES) // between the two
	testing.expect_value(t, at(mask, 50, 45), SKY_NONE) // brick
	testing.expect_value(t, at(mask, 50, 28), SKY_EDGE_VALUE) // over the roof
	for y in 62 ..< H do for x in 0 ..< W do testing.expect(t, at(mask, x, y) != SKY_YES, "no sky under the horizon")
	testing.expect_value(t, at(mask, 120, 45), SKY_YES) // the white wall: nothing tells it from sky

	// but COLMAP's points on it do, and they take none of the sky beside it
	points := make([dynamic][2]f64, context.temp_allocator)
	for x in 0 ..< 13 do for y in 0 ..< 10 do append(&points, [2]f64{101.5 + 3 * f64(x), 31.5 + 3 * f64(y)})
	mask, _ = sky_find(rgb, W, H, level({}), points[:], nil, context.temp_allocator)
	testing.expect(t, at(mask, 120, 45) != SKY_YES, "a wall")
	testing.expect_value(t, at(mask, 10, 10), SKY_YES)
	testing.expect_value(t, at(mask, 15, 50), SKY_YES)
	// points along the roof's edge are the roof's
	points = make([dynamic][2]f64, context.temp_allocator)
	for x in 30 ..< 70 do append(&points, [2]f64{f64(x), 29})
	mask, _ = sky_find(rgb, W, H, level({}), points[:], nil, context.temp_allocator)
	testing.expect_value(t, at(mask, 50, 20), SKY_YES)
}

@(test)
a_tilted_horizon :: proc(t: ^testing.T) {
	// looking 45 degrees up everything up to the lower corners is over it; down, nothing
	a := math.to_radians(f64(45))
	for s in ([]f64{1, -1}) {
		c := level({})
		c.view[1, 1], c.view[1, 2], c.view[2, 1], c.view[2, 2] = math.cos(a), s * math.sin(a), -s * math.sin(a), math.cos(a)
		h := sky_height(c, 80, 60)
		testing.expectf(t, abs(h - s * math.sin(a)) < 1e-9, "%v %v", s, h)
	}
}

// Forty photos of a house whose roof is at 8 m, taken at 2 m, some seeing
// what hangs over it and some with the house before it, and one from above.
@(test)
what_hangs_before_the_sky :: proc(t: ^testing.T) {
	at :: proc(p: Vec3, size: Vec3 = 0.05) -> Packed_Splat {
		return {pos = p, rot = {0, 0, 0, 1}, scale = {f16(size.x), f16(size.y), f16(size.z), 0}}
	}
	views: [41]Sky_View
	for &v, k in views {
		x := f64(k % 5) - 2
		v = {cam = level({x, 2, 20}), pos = {x, 2, 20}, w = W, h = H, mask = make([]u8, W * H, context.temp_allocator)}
		// 20 m away: the roof, 6 m over the camera, is row 60 - 80 * 6 / 20 = 36
		if k < 5 do for y in 0 ..< 33 do for i in 0 ..< W do v.mask[y * W + i] = SKY_YES
	}
	views[40].cam, views[40].pos = level({0, 30, 20}), {0, 30, 20}
	house, over := Vec3{0, 6, 0}, Vec3{0.5, 11, 0}
	testing.expect(t, sky_floats(views[:], at(over)), "5 of 40 see sky there: the others see the house")
	testing.expect(t, !sky_floats(views[:], at(house)))
	testing.expect(t, !sky_floats(views[:2], at(over)), "two photos are not enough")
	testing.expect(t, !sky_floats(views[:], at({0, 1, 0})), "nobody looks up at it")
	// a large one whose middle is in the house, and a roof splat over the edge
	testing.expect(t, !sky_floats(views[:], at(house, {4, 4, 4})), "one end up is not enough")
	round := at(house, {4, 4, 0.1})
	// turned 45 degrees about z: two ends up
	round.rot = {0, 0, f16(math.sin(f32(math.PI) / 8)), f16(math.cos(f32(math.PI) / 8))}
	testing.expect(t, sky_floats(views[:], round), "two ends before the sky")
	// two masks that took the house for sky
	for k in 5 ..< 7 do for &m in views[k].mask do m = SKY_YES
	testing.expect(t, !sky_floats(views[:], at(house)), "two bad masks")
}

@(test)
the_network_and_the_look :: proc(t: ^testing.T) {
	rgb := picture()
	at :: proc(m: []u8, x, y: int) -> u8 {return m[y * W + x]}
	// a cloud too rough for the look: only the network finds it
	for y in 0 ..< 30 do for x in 0 ..< 60 do if (x / 3 + y / 3) % 2 == 0 {
		for c in 0 ..< 3 do rgb[3 * (y * W + x) + c] -= 60
	}
	sure := make([]f32, W * H, context.temp_allocator)
	for &v in sure do v = 0.2
	mask, _ := sky_find(rgb, W, H, level({}), nil, sure, context.temp_allocator)
	testing.expect_value(t, at(mask, 30, 12), SKY_NONE)
	testing.expect_value(t, at(mask, 85, 20), SKY_YES) // it doubts, the look does not
	// it knows the cloud, and the white wall for what it is; it takes the road for sky, and a speck
	for y in 0 ..< H do for x in 0 ..< W {
		if y < 30 && x < 60 || y >= 60 do sure[y * W + x] = 1
		if x >= 95 && x < 145 && y >= 27 && y < 60 do sure[y * W + x] = 0
		if x >= 40 && x < 58 && y >= 38 && y < 56 do sure[y * W + x] = 1
	}
	mask, _ = sky_find(rgb, W, H, level({}), nil, sure, context.temp_allocator)
	testing.expect_value(t, at(mask, 30, 12), SKY_YES)
	testing.expect_value(t, at(mask, 120, 45), SKY_NONE)
	testing.expect_value(t, at(mask, 85, 50), SKY_YES)
	testing.expect_value(t, at(mask, 80, 90), SKY_NONE)
	testing.expect_value(t, at(mask, 49, 47), SKY_NONE)
	testing.expect_value(t, at(mask, 50, 29), SKY_EDGE_VALUE) // its border may be off
	// points on what it takes for sky are believed over it
	for &v in sure do v = 1
	points := make([dynamic][2]f64, context.temp_allocator)
	for x in 0 ..< 13 do for y in 0 ..< 10 do append(&points, [2]f64{101.5 + 3 * f64(x), 31.5 + 3 * f64(y)})
	mask, _ = sky_find(rgb, W, H, level({}), points[:], sure, context.temp_allocator)
	testing.expect(t, at(mask, 120, 45) != SKY_YES)
	testing.expect_value(t, at(mask, 10, 10), SKY_YES)
}

// The network as built in, on a made-up photo: sky over a brick wall.
@(test)
the_network_knows_sky :: proc(t: ^testing.T) {
	net, ok := sky_net_init()
	testing.expect(t, ok)
	defer sky_net_destroy(&net)
	rgb := make([]u8, W * H * 3, context.temp_allocator)
	for y in 0 ..< H do for x in 0 ..< W {
		c := [3]u8{u8(90 + y), u8(140 + y), 235}
		if y >= 70 do c = {150, 80, 60} if y % 6 != 0 && (x + y / 6 * 7) % 14 != 0 else {190, 180, 170}
		copy(rgb[3 * (y * W + x):], c[:])
	}
	p := sky_net_run(net, rgb, W, H, context.temp_allocator)
	sky, wall: f32
	for y in 5 ..< 60 do for x in 5 ..< W - 5 do sky += p[y * W + x] / (55 * (W - 10))
	for y in 80 ..< H - 5 do for x in 5 ..< W - 5 do wall += p[y * W + x] / (35 * (W - 10))
	testing.expectf(t, sky > 0.95 && wall < 0.05, "sky %.3f, wall %.3f", sky, wall)
}

// Only near points that COLMAP is sure of stop the sky.
@(test)
which_points_are_solid :: proc(t: ^testing.T) {
	m := Colmap_Model {
		points = make([]Colmap_Point, 4, context.temp_allocator),
		images = make([]Colmap_Image, 4, context.temp_allocator),
	}
	// four cameras 10 m from their middle, looking along z (RDF); before them a
	// wall's point, a cloud's, one badly placed and one that two photos saw
	for &im, k in m.images {
		at := [4][3]f64{{10, 0, 0}, {-10, 0, 0}, {0, 0, 10}, {0, 0, -10}}
		im.q = {1, 0, 0, 0}
		im.t = -at[k]
		im.observations = make([]Colmap_Observation, 4, context.temp_allocator)
		for &o, j in im.observations do o.point_id = j + 1 if j < 3 || k < 2 else -1
	}
	m.points[0] = {id = 1, xyz = {0, 0, 15}, error = 0.5}
	m.points[1] = {id = 2, xyz = {0, 0, 300}, error = 0.5}
	m.points[2] = {id = 3, xyz = {0, 0, 15}, error = 3}
	m.points[3] = {id = 4, xyz = {0, 0, 15}, error = 0.5}
	s := sky_solid(m, context.temp_allocator)
	testing.expect_value(t, len(s.points), 2)
	testing.expect(t, abs(s.reach - 20) < 1e-9)
	testing.expect_value(t, len(sky_points(s, level({}), W, H)), 1)
}
