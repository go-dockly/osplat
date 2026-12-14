package cpu

import "core:testing"

@(private = "file")
splat_at :: proc(x, y, z: f32, alpha: u32 = 255, s: f32 = 0.1) -> Packed_Splat {
	return {pos = {x, y, z}, rgba = alpha << 24 | 0x808080, rot = {0, 0, 0, 1}, scale = {f16(s), f16(s), f16(s), 0}}
}

// A concave footprint (an L): the notch is out, the arms are in, height
// does not matter, and the kept splats keep their order.
@(test)
crop_to_a_footprint :: proc(t: ^testing.T) {
	poly := [][2]f32{{0, 0}, {10, 0}, {10, 4}, {4, 4}, {4, 10}, {0, 10}}
	testing.expect(t, inside_footprint(poly, 2, 2) && inside_footprint(poly, 8, 2) && inside_footprint(poly, 2, 8))
	testing.expect(t, !inside_footprint(poly, 8, 8), "the notch")
	testing.expect(t, !inside_footprint(poly, -1, 5) && !inside_footprint(poly, 5, -1) && !inside_footprint(poly, 11, 2))
	splats := []Packed_Splat{splat_at(2, 0, 2), splat_at(8, 50, 8), splat_at(8, -30, 2), splat_at(20, 0, 0), splat_at(2, 9, 8)}
	kept := crop(splats, poly)
	testing.expect_value(t, len(kept), 3)
	testing.expect(t, kept[0].pos == {2, 0, 2} && kept[1].pos == {8, -30, 2} && kept[2].pos == {2, 9, 8}, "in order, any height")
	testing.expect_value(t, len(crop(splats[:2], [][2]f32{{0, 0}, {1, 1}})), 2) // under three points: no crop
}

// keep_most keeps exactly the share asked for, the most important first,
// in the original order, ties included up to the count.
@(test)
keep_the_most_important :: proc(t: ^testing.T) {
	splats := make([]Packed_Splat, 10)
	defer delete(splats)
	for i in 0 ..< 10 do splats[i] = splat_at(f32(i), 0, 0, u32(25 * (i + 1)), 0.1)
	kept, thr := keep_most(splats, 0.3)
	testing.expect_value(t, len(kept), 3)
	testing.expect(t, kept[0].pos.x == 7 && kept[1].pos.x == 8 && kept[2].pos.x == 9, "the three most opaque, in order")
	testing.expect(t, thr == importance(splat_at(7, 0, 0, 200, 0.1)))

	// size counts as much as opacity: a big faint splat beats a small opaque one
	big_faint := splat_at(0, 0, 0, 50, 1)
	small_opaque := splat_at(0, 0, 0, 255, 0.1)
	testing.expect(t, importance(big_faint) > importance(small_opaque))
	// a needle (one long axis) counts by its two largest axes
	needle := Packed_Splat{rgba = 255 << 24, rot = {0, 0, 0, 1}, scale = {1, 0.01, 0.01, 0}}
	testing.expect(t, abs(importance(needle) - f32(f16(1)) * f32(f16(0.01))) < 1e-6)

	same := make([]Packed_Splat, 7)
	defer delete(same)
	for i in 0 ..< 7 do same[i] = splat_at(f32(i), 0, 0)
	k2, _ := keep_most(same, 0.5)
	testing.expect_value(t, len(k2), 4) // ceil(3.5), all tied
	testing.expect(t, k2[0].pos.x == 0 && k2[3].pos.x == 3, "ties: the first ones")
	all, _ := keep_most(same, 1)
	testing.expect_value(t, len(all), 7)
}

@(test)
parse_a_footprint :: proc(t: ^testing.T) {
	poly, ok := parse_footprint("1.5,-2; 3,4;-5,6 ;")
	defer delete(poly)
	testing.expect(t, ok && len(poly) == 3 && poly[0] == {1.5, -2} && poly[2] == {-5, 6})
	for bad in ([]string{"1,2;3,4", "1,2;3;5,6", "a,b;1,2;3,4", ""}) {
		_, bok := parse_footprint(bad)
		testing.expectf(t, !bok, "%q refused", bad)
	}
	splats := []Packed_Splat{splat_at(0, 1, 0), splat_at(0, 2, 0), splat_at(0, 3, 0), splat_at(0, 4, 0), splat_at(0, 5, 0), splat_at(0, 6, 0), splat_at(0, 7, 0), splat_at(0, 8, 0), splat_at(0, 9, 0)}
	testing.expect(t, height_quantile(splats, 0) == 1, "every 8th: the first and the ninth")
	testing.expect(t, height_quantile(splats, 1) == 9)
}
