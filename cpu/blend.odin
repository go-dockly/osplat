package cpu

// Training's blend and its gradients, on the CPU: the reference for the GPU
// backward (next step 2, stage 1).
//
// The forward is the tile raster's blend (render/tiles.odin, blend_one) per pixel,
// near to far, with one change: alpha is clamped to alpha_max. Everything
// else is the viewer's rule:
//   a fragment is dropped outside the quad (|d| > radius on either axis),
//   where power > 0, and where alpha = opacity · exp(power) < 1/255;
//   C += T · alpha · colour, T *= 1 - alpha;
//   the pixel stops after the fragment that takes T below 1e-4 (that
//   fragment is blended, unlike 3DGS, which drops it);
//   the background is added at the end: C + T · background.
// With alpha_max = 1 this is the viewer's draw (blend_forward_is_the_viewer).
// Training uses ALPHA_MAX_TRAIN = 0.999, Brush's cap (kernels/rasterize.rs,
// 0070; 3DGS's is 0.99): the backward recovers each fragment's T by dividing
// by 1 - alpha, which alpha = 1 (opacity 255 at a splat's centre) would make
// a division by zero. A clamped alpha is a constant: no gradient flows
// through it to opacity, conic or centre. At 0.99 an opaque layer still lets
// 1% of what is behind through, at 0.999 a tenth of that: a surface needs
// fewer layers to hide the background and the splats behind it.
//
// The backward walks each pixel back to front from its last kept fragment.
// With T_i the transmittance in front of fragment i and acc_i the colour
// behind it as i would see it unoccluded (the background "over"-ed with every
// fragment after i, starting from the background):
//   C       = Σ c_j α_j T_j + T_N · bg
//   dC/dc_i = α_i T_i
//   dC/dα_i = T_i (c_i - acc_i)
//   T_i     = T_{i+1} / (1 - α_i)
//   acc_{i-1} = α_i c_i + (1 - α_i) acc_i
// so the walk needs only what the forward kept per pixel: the final T and how
// far the walk went. Then α = opacity · G, G = exp(power), and
//   power = -½ (a dx² + c dy²) - b dx dy,  dx = px - μx,  dy = μy - py
// (y down in pixels, sandtable's vPix y up), which gives opacity, conic and
// the 2D centre.
//
// Solid surfaces (--photo-solid; Blend_Solid). The photos only say what a line
// of sight adds up to, so a wall may let a third of the light through as long
// as what stands behind it, in the house, is of the right colour: right from
// where the photos were taken and see-through from anywhere else. So light
// stopped off the surface has a price. The surface is where T falls under a
// half; a fragment at depth z costs
//   off = d² / (1 + d²),  d = (z - surface) / (SOLID_SOFT surface)
// a unit of light it stops, the background 1. That is one more channel,
// blended as a colour is: Σ off_j α_j T_j + T_N, whose gradient to α the same
// walk gives. The surface and the depths are held fixed for the step, so
// nothing moves for it: what is off fades, what is on grows denser. A pixel
// that never gets to a half has no surface and no price: sky, thin twigs.
//
// In f64: the finite differences (blend_test.odin) need it, and the GPU's f32
// will be checked against this.

import "core:math"

ALPHA_MAX_TRAIN :: 0.999
SOLID_PRICE :: 0.05 // --photo-solid: of a whole picture stopped off its surface, beside a loss that starts near 0.2 and ends near 0.03
SOLID_SOFT :: 0.02  // a fiftieth of the depth off costs half
BLEND_ALPHA_MIN :: 1.0 / 255.0 // render/tiles.odin's fragment cut
BLEND_T_STOP :: 1e-4 // render/tiles.odin's opaque test

// A projected splat as training sees it: floats, no packing.
Blend_Splat :: struct {
	centre:  [2]f64, // pixels, y down (splat_pixel_centre)
	conic:   [3]f64, // (a, b, c) as in Projected
	colour:  [3]f64,
	opacity: f64,
	radius:  f64, // the quad's half size: a hard edge, no gradient
	depth:   f64, // along the view, for the surface; no gradient
}

// dL/d of each Blend_Splat field but the radius, in the same order.
Blend_Grad :: struct {
	centre:  [2]f64,
	conic:   [3]f64,
	colour:  [3]f64,
	opacity: f64,
}
BLEND_PARAMS :: 9
#assert(size_of(Blend_Grad) == BLEND_PARAMS * size_of(f64))
#assert(offset_of(Blend_Splat, opacity) == offset_of(Blend_Grad, opacity))

// What the forward keeps per pixel for the backward.
Blend_Pixel :: struct {
	last: i32, // entries of the pixel's tile list walked, up to and including the last kept fragment; 0 if none
	T:    f64, // transmittance after the walk
	surface: f64, // the depth where it fell under a half; 0: nowhere
}

// One kept fragment. alpha is after the clamp; g = exp(power).
Blend_Fragment :: struct {
	alpha, g: f64,
	dx, dy:   f64, // y up
	clamped:  bool,
}

blend_splat_from_projected :: proc(p: Projected, screen: [2]f32) -> Blend_Splat {
	c := splat_pixel_centre(p.ndc, screen)
	return {
		centre  = {f64(c.x), f64(c.y)},
		conic   = {f64(p.conic[0]), f64(p.conic[1]), f64(p.conic[2])},
		colour  = {f64(p.rgba & 0xff), f64((p.rgba >> 8) & 0xff), f64((p.rgba >> 16) & 0xff)} / 255,
		opacity = f64(p.rgba >> 24) / 255,
		radius  = f64(p.radius),
	}
}

// The fragment rule at one pixel centre, shared by the forward and the
// backward so that both keep the same fragments. splat_alpha_at in floats,
// plus the clamp.
blend_fragment :: proc(s: Blend_Splat, pixel: [2]f64, alpha_max: f64) -> (f: Blend_Fragment, ok: bool) {
	d := pixel - s.centre
	if abs(d.x) > s.radius || abs(d.y) > s.radius do return {}, false
	dx, dy := d.x, -d.y
	power := -0.5 * (s.conic[0] * dx * dx + s.conic[2] * dy * dy) - s.conic[1] * dx * dy
	if power > 0 do return {}, false
	g := math.exp(power)
	alpha := s.opacity * g
	if alpha < BLEND_ALPHA_MIN do return {}, false
	f = {alpha = alpha, g = g, dx = dx, dy = dy}
	if alpha > alpha_max {
		f.alpha = alpha_max
		f.clamped = true
	}
	return f, true
}

// Half-extents of the box holding every pixel where a splat's fragment is
// kept (inside the quad, alpha before the clamp >= 1/255): splat_extent in
// floats. Zero if it is kept nowhere.
blend_extent :: proc(s: Blend_Splat) -> [2]f64 {
	if s.opacity * 255 < 1 do return {}
	a, b, c := s.conic[0], s.conic[1], s.conic[2]
	det := a * c - b * b
	if det <= 0 do return {s.radius, s.radius}
	m := math.sqrt(2 * math.ln(255 * s.opacity))
	e := [2]f64{m * math.sqrt(c / det), m * math.sqrt(a / det)} * (1 + 1e-9) + 1e-9
	return {min(e.x, s.radius), min(e.y, s.radius)}
}

// Per 16 x 16 tile, the splats whose box touches it, near to far: what a
// pixel walks. The same binning as the GPU's, in floats; it only spares the
// walk splats that cannot be kept at the pixel, so nothing changes.
Blend_Lists :: struct {
	tiles_x: int,
	starts:  []int, // per tile, into items; one more at the end
	items:   []u32, // indices into the splats
}

blend_lists :: proc(splats: []Blend_Splat, order: []u32, w, h: int, allocator := context.allocator) -> (l: Blend_Lists) {
	tx, ty := (w + TILE - 1) / TILE, (h + TILE - 1) / TILE
	l.tiles_x = tx
	l.starts = make([]int, tx * ty + 1, allocator)
	rect :: proc(s: Blend_Splat, tx, ty: int) -> (x0, y0, x1, y1: int, ok: bool) {
		e := blend_extent(s)
		if e.x <= 0 do return
		x0 = max(int(math.floor((s.centre.x - e.x) / TILE)), 0)
		y0 = max(int(math.floor((s.centre.y - e.y) / TILE)), 0)
		x1 = min(int(math.floor((s.centre.x + e.x) / TILE)), tx - 1)
		y1 = min(int(math.floor((s.centre.y + e.y) / TILE)), ty - 1)
		return x0, y0, x1, y1, x1 >= x0 && y1 >= y0
	}
	for slot in order {
		x0, y0, x1, y1 := rect(splats[slot], tx, ty) or_continue
		for y in y0 ..= y1 do for x in x0 ..= x1 do l.starts[y * tx + x + 1] += 1
	}
	for t in 0 ..< tx * ty do l.starts[t + 1] += l.starts[t]
	l.items = make([]u32, l.starts[tx * ty], allocator)
	fill := make([]int, tx * ty, context.temp_allocator)
	copy(fill, l.starts[:tx * ty])
	for k := len(order) - 1; k >= 0; k -= 1 { 	// near to far
		x0, y0, x1, y1 := rect(splats[order[k]], tx, ty) or_continue
		for y in y0 ..= y1 do for x in x0 ..= x1 {
			t := y * tx + x
			l.items[fill[t]] = order[k]
			fill[t] += 1
		}
	}
	return
}

// The list pixel (x, y) walks, near to far.
blend_list_at :: proc(l: Blend_Lists, x, y: int) -> []u32 {
	t := (y / TILE) * l.tiles_x + x / TILE
	return l.items[l.starts[t]:l.starts[t + 1]]
}

// `order`: indices into `splats`, far to near, as for raster_reference.
// Returns the image (row-major, y down, with the background) and what the
// backward needs per pixel. drawn (optional, per slot, set not cleared):
// true where a fragment of the splat was blended, Brush's visible
// (rasterize.rs), which its noise and refine record go by.
blend_forward :: proc(splats: []Blend_Splat, order: []u32, w, h: int, background: [3]f64, alpha_max: f64, allocator := context.allocator, drawn: []bool = nil) -> (image: [][3]f64, pixels: []Blend_Pixel) {
	image = make([][3]f64, w * h, allocator)
	pixels = make([]Blend_Pixel, w * h, allocator)
	lists := blend_lists(splats, order, w, h, context.temp_allocator)
	for y in 0 ..< h do for x in 0 ..< w {
		pc := [2]f64{f64(x) + 0.5, f64(y) + 0.5}
		c: [3]f64
		T := 1.0
		last := 0
		surface := 0.0
		for slot, k in blend_list_at(lists, x, y) { 	// near to far
			s := splats[slot]
			f, ok := blend_fragment(s, pc, alpha_max)
			if !ok do continue
			c += T * f.alpha * s.colour
			if T >= 0.5 && T * (1 - f.alpha) < 0.5 do surface = s.depth
			T *= 1 - f.alpha
			last = k + 1
			if drawn != nil do drawn[slot] = true

			if T < BLEND_T_STOP do break
		}
		image[y * w + x] = c + T * background
		pixels[y * w + x] = {i32(last), T, surface}
	}
	return
}

// What a unit of light stopped at depth z costs, 0 on the surface to 1.
solid_off :: proc(z, surface: f64) -> f64 {
	d := (z - surface) / (SOLID_SOFT * surface)
	return d * d / (1 + d * d)
}

// Adds dL/d(parameters) into `grads` (indexed like `splats`), given dL/dC per
// pixel and the forward's `pixels` from the same splats, order and alpha_max.
// refine (0062, optional, per slot): Brush's refine weight of the step, the
// sum over a splat's unclamped fragments of |dL/dcentre * (w, h)| over the
// pixel's final alpha (at least 1e-5): brush_refine_weight. solid: a pixel's
// price for light stopped off its surface; it counts for no splat's refine.
blend_backward :: proc(splats: []Blend_Splat, order: []u32, w, h: int, background: [3]f64, alpha_max: f64, pixels: []Blend_Pixel, dL_dC: [][3]f64, grads: []Blend_Grad, refine: []f64 = nil, solid: f64 = 0) {
	lists := blend_lists(splats, order, w, h, context.temp_allocator)
	for y in 0 ..< h do for x in 0 ..< w {
		i := y * w + x
		pc := [2]f64{f64(x) + 0.5, f64(y) + 0.5}
		g := dL_dC[i]
		T := pixels[i].T
		a_final := 1 - T
		acc := background // the colour behind the fragment, unoccluded
		acc_off := 1.0
		price := solid if pixels[i].surface > 0 else 0
		list := blend_list_at(lists, x, y)
		for k := int(pixels[i].last) - 1; k >= 0; k -= 1 { 	// far to near
			slot := list[k]
			s := splats[slot]
			f, ok := blend_fragment(s, pc, alpha_max)
			if !ok do continue
			T /= 1 - f.alpha // now in front of this fragment
			gr := &grads[slot]
			gr.colour += f.alpha * T * g
			d := s.colour - acc
			dL_dalpha := T * (d.x * g.x + d.y * g.y + d.z * g.z)
			acc = f.alpha * s.colour + (1 - f.alpha) * acc
			solid_dalpha := 0.0
			if price > 0 {
				off := solid_off(s.depth, pixels[i].surface)
				solid_dalpha = price * T * (off - acc_off)
				acc_off = f.alpha * off + (1 - f.alpha) * acc_off
			}
			if f.clamped do continue
			gr.opacity += (dL_dalpha + solid_dalpha) * f.g
			dL_dpower := (dL_dalpha + solid_dalpha) * f.alpha
			a, b, c := s.conic[0], s.conic[1], s.conic[2]
			gr.conic += dL_dpower * [3]f64{-0.5 * f.dx * f.dx, -f.dx * f.dy, -0.5 * f.dy * f.dy}
			dp_ddx := -(a * f.dx + b * f.dy)
			dp_ddy := -(c * f.dy + b * f.dx)
			// dx = px - μx, dy = μy - py
			dc := [2]f64{-dp_ddx, dp_ddy}
			gr.centre += dL_dpower * dc
			if refine != nil do refine[slot] += brush_refine_weight(dL_dalpha * f.alpha * dc, w, h, a_final)
		}
	}
}
