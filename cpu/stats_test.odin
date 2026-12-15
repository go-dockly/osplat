package cpu

import "core:testing"

// 200 tiles: 100 empty, 98 of 10 pairs, one of 500 and one of 1520. The
// heaviest 1% are 2 tiles, with 2020 of the 3000 pairs.
@(test)
tile_spread_tail :: proc(t: ^testing.T) {
	lengths := make([]u32, 200)
	defer delete(lengths)
	for i in 100 ..< 198 do lengths[i] = 10
	lengths[7], lengths[50] = 1520, 500 // among the empty ones, out of order
	lengths[198], lengths[199] = 0, 0
	d := tile_spread(lengths)
	testing.expect_value(t, d.tiles, 200)
	testing.expect_value(t, d.used, 100)
	testing.expect_value(t, d.mean, 15.0)
	testing.expect_value(t, d.p50, 10)
	testing.expect_value(t, d.p99, 500)
	testing.expect_value(t, d.max, 1520)
	testing.expect_value(t, d.top_n, 2)
	testing.expect_value(t, d.top_share, 2020.0 / 3000.0)
}
