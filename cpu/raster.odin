package cpu

// CPU references for the tile rasteriser (tiles.odin).
//
// tile_rect: the 16 x 16 tiles a projected splat's quad can touch. The
// hardware draw covers the pixels whose centres are within `radius` of the
// splat's centre on both axes (the quad); every such pixel's tile is inside
// this rectangle, so binning loses nothing.
//
// raster_reference: the soft draw as the hardware does it, with no tiles:
// splats far to near, every pixel of each quad, premultiplied "over"
// (ONE, ONE_MINUS_SRC_ALPHA) onto the background, in floats. The GPU tile
// rasteriser blends front to back per tile instead and stops when a pixel is
// opaque; the two agree to rounding, and this one knows nothing of tiles.

import "core:math"

TILE :: 16

// Centre in window pixels, y down, from NDC (y up).
splat_pixel_centre :: proc(ndc: [2]f32, screen: [2]f32) -> [2]f32 {
	return {(ndc.x + 1) * 0.5 * screen.x, (1 - ndc.y) * 0.5 * screen.y}
}

// Half-extents in pixels of the box that holds every pixel the soft draw
// keeps: inside sandtable's square quad (|d| <= radius on both axes) and
// where alpha = opacity · exp(power) >= 1/255. With Σ = conic⁻¹ (the
// 2D covariance plus the 0.3 px² filter), power >= -m²/2 is an ellipse whose
// box has half-extents m·sqrt(Σ00), m·sqrt(Σ11), with m² = 2 ln(255 opacity).
// Usually much smaller than the quad: an elongated splat gets a thin box, a
// faint one a small one. Zero when the splat cannot reach 1/255 anywhere.
// Binning and the raster use it; the image cannot change, since every pixel
// outside it is discarded by the fragment rule anyway.
splat_extent :: proc(p: Projected) -> [2]f32 {
	opacity := f32(p.rgba >> 24) / 255
	if opacity * 255 <= 1 do return {}
	det := p.conic[0] * p.conic[2] - p.conic[1] * p.conic[1]
	if det <= 0 do return {p.radius, p.radius}
	s00 := p.conic[2] / det
	s11 := p.conic[0] / det
	m := math.sqrt(2 * math.ln(255 * opacity))
	// a hair of slack for the GPU's rounding; it only adds pixels that are then discarded
	return {min(m * math.sqrt(s00) * 1.001 + 1e-3, p.radius), min(m * math.sqrt(s11) * 1.001 + 1e-3, p.radius)}
}

// Inclusive tile range of a box around `centre`; empty (x1 < x0 or y1 < y0)
// if it misses the target.
tile_rect :: proc(centre: [2]f32, ext: [2]f32, tiles_x, tiles_y: i32) -> (x0, y0, x1, y1: i32) {
	x0 = max(i32(math.floor((centre.x - ext.x) / TILE)), 0)
	y0 = max(i32(math.floor((centre.y - ext.y) / TILE)), 0)
	x1 = min(i32(math.floor((centre.x + ext.x) / TILE)), tiles_x - 1)
	y1 = min(i32(math.floor((centre.y + ext.y) / TILE)), tiles_y - 1)
	return
}

tile_count :: proc(centre: [2]f32, ext: [2]f32, tiles_x, tiles_y: i32) -> int {
	if ext.x <= 0 || ext.y <= 0 do return 0
	x0, y0, x1, y1 := tile_rect(centre, ext, tiles_x, tiles_y)
	if x1 < x0 || y1 < y0 do return 0
	return int(x1 - x0 + 1) * int(y1 - y0 + 1)
}

// The soft fragment shader at one pixel centre; ok = false where the
// hardware would discard (outside the quad, power > 0, alpha < 1/255).
splat_alpha_at :: proc(p: Projected, centre: [2]f32, pixel: [2]f32) -> (alpha: f32, ok: bool) {
	d := pixel - centre
	if abs(d.x) > p.radius || abs(d.y) > p.radius do return 0, false
	dx, dy := d.x, -d.y // sandtable's vPix is y up
	power := -0.5 * (p.conic[0] * dx * dx + p.conic[2] * dy * dy) - p.conic[1] * dx * dy
	if power > 0 do return 0, false
	alpha = math.exp(power) * f32(p.rgba >> 24) / 255
	if alpha < 1.0 / 255.0 do return 0, false
	return alpha, true
}

// `order`: indices into `projected`, far to near. Returns RGBA8, row-major,
// y down.
raster_reference :: proc(projected: []Projected, order: []u32, w, h: int, background: [3]f32, allocator := context.allocator) -> []u8 {
	img := make([][3]f32, w * h, context.temp_allocator)
	for &c in img do c = background
	screen := [2]f32{f32(w), f32(h)}
	for slot in order {
		p := projected[slot]
		c := splat_pixel_centre(p.ndc, screen)
		col := [3]f32{f32(p.rgba & 0xff), f32((p.rgba >> 8) & 0xff), f32((p.rgba >> 16) & 0xff)} / 255
		// pixels whose centre (x + 0.5) is within radius
		x0 := max(int(math.ceil(c.x - p.radius - 0.5)), 0)
		x1 := min(int(math.floor(c.x + p.radius - 0.5)), w - 1)
		y0 := max(int(math.ceil(c.y - p.radius - 0.5)), 0)
		y1 := min(int(math.floor(c.y + p.radius - 0.5)), h - 1)
		for y in y0 ..= y1 do for x in x0 ..= x1 {
			a, ok := splat_alpha_at(p, c, {f32(x) + 0.5, f32(y) + 0.5})
			if !ok do continue
			dst := &img[y * w + x]
			dst^ = col * a + dst^ * (1 - a)
		}
	}
	out := make([]u8, w * h * 4, allocator)
	for c, i in img {
		for k in 0 ..< 3 do out[i * 4 + k] = to_u8(c[k])
		out[i * 4 + 3] = 255
	}
	return out
}
