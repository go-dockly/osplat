package cpu

import "core:math"
import "core:math/rand"
import "core:testing"

@(private = "file")
round_projected :: proc(centre: [2]f32, screen: [2]f32, sigma_px: f32, rgba: u32) -> Projected {
	v := sigma_px * sigma_px + 0.3
	return {
		ndc    = {centre.x / screen.x * 2 - 1, 1 - centre.y / screen.y * 2},
		conic  = {1 / v, 0, 1 / v},
		radius = 3 * math.sqrt(v),
		rgba   = rgba,
	}
}

// Every pixel a quad covers is in one of the tiles tile_rect returns, also
// for quads on tile borders and half off the target.
@(test)
tile_rect_covers_quad :: proc(t: ^testing.T) {
	rng := rand.create(5)
	context.random_generator = rand.default_random_generator(&rng)
	w, h := 200, 120
	tx, ty := i32((w + TILE - 1) / TILE), i32((h + TILE - 1) / TILE)
	for _ in 0 ..< 2000 {
		c := [2]f32{rand.float32_range(-20, f32(w) + 20), rand.float32_range(-20, f32(h) + 20)}
		if rand.float32() < 0.3 do c = {f32(rand.int_max(13) * TILE), f32(rand.int_max(8) * TILE)} // on borders
		r := rand.float32_range(0.5, 40)
		x0, y0, x1, y1 := tile_rect(c, {r, r}, tx, ty)
		for y in 0 ..< h do for x in 0 ..< w {
			px := [2]f32{f32(x) + 0.5, f32(y) + 0.5}
			if abs(px.x - c.x) > r || abs(px.y - c.y) > r do continue
			tile_x, tile_y := i32(x / TILE), i32(y / TILE)
			if tile_x < x0 || tile_x > x1 || tile_y < y0 || tile_y > y1 {
				testing.expectf(t, false, "pixel (%d, %d) of a quad at %v r %v is outside tiles %d..%d, %d..%d", x, y, c, r, x0, x1, y0, y1)
				return
			}
		}
	}
	testing.expect_value(t, tile_count({-100, -100}, {5, 5}, tx, ty), 0)
	testing.expect_value(t, tile_count({8, 8}, {2, 2}, tx, ty), 1)
	testing.expect_value(t, tile_count({16, 16}, {2, 2}, tx, ty), 4) // on a corner
	testing.expect_value(t, tile_count({40, 8}, {30, 1}, tx, ty), 5)  // a thin box: x 10..70, tiles 0..4
	testing.expect_value(t, tile_count({40, 8}, {0, 0}, tx, ty), 0)   // cannot reach 1/255
}

// One opaque-ish splat: full alpha at its centre, the background past 3 σ.
@(test)
reference_single_splat :: proc(t: ^testing.T) {
	screen := [2]f32{64, 48}
	p := round_projected({32, 24}, screen, 4, 0xff0000ff) // red, opacity 1
	img := raster_reference({p}, {0}, 64, 48, {0, 0, 1}, context.temp_allocator)
	centre := (24 * 64 + 31) * 4 // pixel (31, 24): centre 0.5 px off
	testing.expect(t, img[centre] > 250 && img[centre + 2] < 5, "red at the centre")
	far := (24 * 64 + 50) * 4 // 18 px away, past 3 sigma (12.1 px)
	testing.expect(t, img[far] == 0 && img[far + 2] == 255, "background outside the quad")
}

// Order matters: near over far. Blending far to near (this) equals blending
// near to far with transmittance (the GPU's way) to rounding.
@(test)
reference_order_and_front_to_back :: proc(t: ^testing.T) {
	screen := [2]f32{32, 32}
	far := round_projected({16, 16}, screen, 3, 0x80ff0000)  // blue, opacity 0.5
	near := round_projected({17, 16}, screen, 3, 0x8000ff00) // green, opacity 0.5
	img := raster_reference({far, near}, {0, 1}, 32, 32, {0, 0, 0}, context.temp_allocator)
	i := (16 * 32 + 16) * 4
	testing.expect(t, img[i + 1] > img[i + 2], "the near (green) splat is on top")

	// front to back at that pixel, as render/tiles.odin does it
	bg := [3]f32{0, 0, 0}
	c: [3]f32
	T := f32(1)
	for p in ([]Projected{near, far}) {
		a, ok := splat_alpha_at(p, splat_pixel_centre(p.ndc, screen), {16.5, 16.5})
		if !ok do continue
		col := [3]f32{f32(p.rgba & 0xff), f32((p.rgba >> 8) & 0xff), f32((p.rgba >> 16) & 0xff)} / 255
		c += T * a * col
		T *= 1 - a
	}
	c += T * bg
	for k in 0 ..< 3 do testing.expectf(t, abs(int(to_u8(c[k])) - int(img[i + k])) <= 1, "channel %d: %v vs %d", k, c[k], img[i + k])
}

// The tight box loses nothing: every pixel the soft draw keeps (inside the
// quad and alpha >= 1/255) is inside splat_extent, for elongated, turned,
// faint and opaque splats.
@(test)
extent_holds_every_kept_pixel :: proc(t: ^testing.T) {
	rng := rand.create(11)
	context.random_generator = rand.default_random_generator(&rng)
	screen := [2]f32{128, 128}
	smaller := 0
	for _ in 0 ..< 3000 {
		// a 2D covariance from random axes and angle, as the project pass makes them
		sa, sb := rand.float32_range(0.2, 12), rand.float32_range(0.2, 12)
		th := rand.float32_range(0, math.PI)
		c, s := math.cos(th), math.sin(th)
		c00 := c * c * sa * sa + s * s * sb * sb + 0.3
		c11 := s * s * sa * sa + c * c * sb * sb + 0.3
		c01 := c * s * (sa * sa - sb * sb)
		det := c00 * c11 - c01 * c01
		mid := 0.5 * (c00 + c11)
		radius := clamp(3 * math.sqrt(mid + math.sqrt(max(0, mid * mid - det))), 0.5, 1024)
		op := u32(rand.int_max(256))
		p := Projected{ndc = {0, 0}, conic = {c11 / det, -c01 / det, c00 / det}, radius = radius, rgba = op << 24 | 0xffffff}
		ext := splat_extent(p)
		if ext.x < radius * 0.99 || ext.y < radius * 0.99 do smaller += 1
		centre := splat_pixel_centre(p.ndc, screen)
		for y in 0 ..< 128 do for x in 0 ..< 128 {
			px := [2]f32{f32(x) + 0.5, f32(y) + 0.5}
			if _, ok := splat_alpha_at(p, centre, px); !ok do continue
			d := px - centre
			if abs(d.x) > ext.x || abs(d.y) > ext.y {
				testing.expectf(t, false, "kept pixel %v outside extent %v (radius %v, opacity %d)", d, ext, radius, op)
				return
			}
		}
	}
	testing.expect(t, smaller > 1500, "the box is tighter than the quad for most splats")
}

// One 16 x 16 image, one tile. 300 copies of a flat splat of opacity 128/255
// over the whole tile (alpha 0.502 within 1.2e-4 everywhere): each pixel is
// opaque after 14 (0.498^13 = 1.2e-4, 0.498^14 = 5.8e-5), so 14 blended and
// 14 walked a pixel in every variant, and the walk stops in the first batch:
// 256 of the 300 entries loaded with batches of 256, 64 with batches of 64.
@(test)
raster_counts_early_stop :: proc(t: ^testing.T) {
	flat := Projected{ndc = {0, 0}, conic = {1e-6, 0, 1e-6}, radius = 20, rgba = 0x80_808080}
	projected := make([]Projected, 300)
	defer delete(projected)
	order := make([]u32, 300)
	defer delete(order)
	for i in 0 ..< 300 {
		projected[i] = flat
		order[i] = u32(i)
	}
	for subw in ([]int{4, 8, 16}) {
		n := raster_counts(projected, order, 16, 16, 256, subw)
		testing.expect_value(t, n, Raster_Counts{loaded = 256, walked = 14 * 256, blended = 14 * 256, opaque = 256})
	}
	n := raster_counts(projected, order, 16, 16, 64, 4)
	testing.expect_value(t, n.loaded, 64)
	// 13 copies: never opaque, so the whole list is loaded and walked
	n = raster_counts(projected, order[:13], 16, 16, 256, 4)
	testing.expect_value(t, n, Raster_Counts{loaded = 13, walked = 13 * 256, blended = 13 * 256, opaque = 0})
}

// One small splat at (2, 2), box 1.5 px: it touches sub-tile 0 only, so the
// 16 pixels of that 4 x 4 sub-tile walk it (64 of the 8 x 8 one, all 256 with
// no lists); the 16 pixels in its box blend it (alpha >= exp(-2.25) = 0.105);
// none is opaque (alpha <= exp(-0.25) = 0.78).
@(test)
raster_counts_sub_tiles :: proc(t: ^testing.T) {
	p := Projected{ndc = {2.0 / 16 * 2 - 1, 1 - 2.0 / 16 * 2}, conic = {1, 0, 1}, radius = 1.5, rgba = 0xff_808080}
	order := []u32{0}
	for c in ([]struct {
			subw:   int,
			walked: u64,
		}{{4, 16}, {8, 64}, {16, 256}}) {
		n := raster_counts({p}, order, 16, 16, 256, c.subw)
		testing.expect_value(t, n, Raster_Counts{loaded = 1, walked = c.walked, blended = 16, opaque = 0})
	}
	testing.expect_value(t, sub_tile_mask({2, 2}, {1.5, 1.5}, {0, 0}, 4), 1)
	// on the border of sub-tiles 0 and 1 of the first row, and 4 and 5 below
	testing.expect_value(t, sub_tile_mask({4, 4}, {1, 1}, {0, 0}, 4), 0b11_0011)
	// its left edge, 3.8, is past sub-tile 0's last pixel centre (3.5): sub-tile 1 only
	testing.expect_value(t, sub_tile_mask({5, 2}, {1.2, 1.2}, {0, 0}, 4), 0b10)
	// the same in the second tile of a row: origin 16
	testing.expect_value(t, sub_tile_mask({21, 2}, {1.2, 1.2}, {16, 0}, 4), 0b10)
}
