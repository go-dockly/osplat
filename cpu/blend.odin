package cpu

// Training's blend and its gradients, on the CPU: the reference for the GPU
// backward (next step 2, stage 1).
//
// The forward is the tile raster's blend (tiles.odin, blend_one) per pixel,
// near to far, with one change: alpha is clamped to alpha_max. Everything
// else is the viewer's rule:
//   a fragment is dropped outside the quad (|d| > radius on either axis),
//   where power > 0, and where alpha = opacity · exp(power) < 1/255;
//   C += T · alpha · colour, T *= 1 - alpha;
//   the pixel stops after the fragment that takes T below 1e-4 (that
//   fragment is blended, unlike 3DGS, which drops it);
//   the background is added at the end: C + T · background.
// With alpha_max = 1 this is the viewer's draw (blend_forward_is_the_viewer).
// Training uses ALPHA_MAX_TRAIN = 0.99, as 3DGS does: the backward recovers
// each fragment's T by dividing by 1 - alpha, which alpha = 1 (opacity 255
// at a splat's centre) would make a division by zero. A clamped alpha is a
// constant: no gradient flows through it to opacity, conic or centre.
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
// In f64: the finite differences (blend_test.odin) need it, and the GPU's f32
// will be checked against this.

import "core:math"

ALPHA_MAX_TRAIN :: 0.99
BLEND_ALPHA_MIN :: 1.0 / 255.0 // tiles.odin's fragment cut
BLEND_T_STOP :: 1e-4 // tiles.odin's opaque test

// A projected splat as training sees it: floats, no packing.
Blend_Splat :: struct {
	centre:  [2]f64, // pixels, y down (splat_pixel_centre)
	conic:   [3]f64, // (a, b, c) as in Projected
	colour:  [3]f64,
	opacity: f64,
	radius:  f64, // the quad's half size: a hard edge, no gradient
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
	last: i32, // entries of the near-to-far walk up to and including the last kept fragment; 0 if none
	T:    f64, // transmittance after the walk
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

// `order`: indices into `splats`, far to near, as for raster_reference.
// Returns the image (row-major, y down, with the background) and what the
// backward needs per pixel.
blend_forward :: proc(splats: []Blend_Splat, order: []u32, w, h: int, background: [3]f64, alpha_max: f64, allocator := context.allocator) -> (image: [][3]f64, pixels: []Blend_Pixel) {
	image = make([][3]f64, w * h, allocator)
	pixels = make([]Blend_Pixel, w * h, allocator)
	n := len(order)
	for y in 0 ..< h do for x in 0 ..< w {
		pc := [2]f64{f64(x) + 0.5, f64(y) + 0.5}
		c: [3]f64
		T := 1.0
		last := 0
		for k in 0 ..< n { 	// near to far
			s := splats[order[n - 1 - k]]
			f, ok := blend_fragment(s, pc, alpha_max)
			if !ok do continue
			c += T * f.alpha * s.colour
			T *= 1 - f.alpha
			last = k + 1
			if T < BLEND_T_STOP do break
		}
		image[y * w + x] = c + T * background
		pixels[y * w + x] = {i32(last), T}
	}
	return
}

// Adds dL/d(parameters) into `grads` (indexed like `splats`), given dL/dC per
// pixel and the forward's `pixels` from the same splats, order and alpha_max.
blend_backward :: proc(splats: []Blend_Splat, order: []u32, w, h: int, background: [3]f64, alpha_max: f64, pixels: []Blend_Pixel, dL_dC: [][3]f64, grads: []Blend_Grad) {
	n := len(order)
	for y in 0 ..< h do for x in 0 ..< w {
		i := y * w + x
		pc := [2]f64{f64(x) + 0.5, f64(y) + 0.5}
		g := dL_dC[i]
		T := pixels[i].T
		acc := background // the colour behind the fragment, unoccluded
		for k := int(pixels[i].last) - 1; k >= 0; k -= 1 { 	// far to near
			slot := order[n - 1 - k]
			s := splats[slot]
			f, ok := blend_fragment(s, pc, alpha_max)
			if !ok do continue
			T /= 1 - f.alpha // now in front of this fragment
			gr := &grads[slot]
			gr.colour += f.alpha * T * g
			d := s.colour - acc
			dL_dalpha := T * (d.x * g.x + d.y * g.y + d.z * g.z)
			acc = f.alpha * s.colour + (1 - f.alpha) * acc
			if f.clamped do continue
			gr.opacity += dL_dalpha * f.g
			dL_dpower := dL_dalpha * f.alpha
			a, b, c := s.conic[0], s.conic[1], s.conic[2]
			gr.conic += dL_dpower * [3]f64{-0.5 * f.dx * f.dx, -f.dx * f.dy, -0.5 * f.dy * f.dy}
			dp_ddx := -(a * f.dx + b * f.dy)
			dp_ddy := -(c * f.dy + b * f.dx)
			// dx = px - μx, dy = μy - py
			gr.centre += dL_dpower * [2]f64{-dp_ddx, dp_ddy}
		}
	}
}
