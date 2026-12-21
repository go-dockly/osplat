package cpu

// Conversion from a 3DGS record to what the GPU reads, done once on load so
// no shader ever sees a logit, a log scale or an unnormalised quaternion.
//
// Frame: the file is COLMAP's RDF (x right, y down, z forward). Like sandtable
// the viewer works in RUB (y up, z back), which is a 180 degree turn about x:
// C = diag(1, -1, -1). Positions become C p; a rotation R becomes C R C, which
// for a quaternion (w, x, y, z) is (w, x, -y, -z). Covariances then follow:
// C R S S^T R^T C = (C R C) S S^T (C R C)^T because C C = I.

import "core:math"
import "core:math/linalg"
import "core:slice"

SH_C0 :: f32(0.28209479177387814)

// What a .ply record holds, as stored.
Raw_Splat :: struct {
	pos:     [3]f32, // metres, RDF
	dc:      [3]f32, // SH degree 0
	opacity: f32,    // logit
	scale:   [3]f32, // log metres
	rot:     [4]f32, // w, x, y, z, not normalised
}

// 32 bytes per splat; 8.54 M of them are 273 MB in one storage buffer.
// The WGSL side (render/splats.odin) declares the same layout:
//   struct Splat { pos: array<f32, 3>, rgba: u32, rot: vec2<u32>, scale: vec2<u32> }
// with rot and scale read through unpack2x16float.
Packed_Splat :: struct {
	pos:   [3]f32, // metres, RUB
	rgba:  u32,    // r | g << 8 | b << 16 | a << 24: unpack4x8unorm gives (r, g, b, a)
	rot:   [4]f16, // x, y, z, w: unit length, RUB (the order sandtable's quat_mat takes)
	scale: [4]f16, // metres along the splat's own axes; [3] is padding
}
#assert(size_of(Packed_Splat) == 32)
#assert(offset_of(Packed_Splat, rgba) == 12)
#assert(offset_of(Packed_Splat, rot) == 16)
#assert(offset_of(Packed_Splat, scale) == 24)

Drop :: enum {
	Kept,
	Not_Finite,  // NaN or infinity in a field: a broken record
	Transparent, // alpha < 1/255: invisible, and sandtable drops it too
}

pack_splat :: proc(r: Raw_Splat) -> (p: Packed_Splat, drop: Drop) {
	for v in r.pos do if !is_finite(v) do return p, .Not_Finite
	for v in r.scale do if !is_finite(v) do return p, .Not_Finite
	for v in r.dc do if !is_finite(v) do return p, .Not_Finite
	// An infinite logit is an opacity of 1 or 0: ospz decodes a .spz alpha of
	// 255 as inv_sigmoid(1) = +inf, and dropping it lost the most opaque
	// splats of every .spz (230 of the horned lizard sample; more after
	// training, which drives opacities up). Only NaN is broken.
	if math.is_nan(r.opacity) do return p, .Not_Finite

	a := sigmoid(r.opacity)
	if a < 1.0 / 255.0 do return p, .Transparent

	p.pos = {r.pos.x, -r.pos.y, -r.pos.z}

	// The same clamp as sandtable: exp(8) is 3 km, exp(-12) a few microns.
	// Linear f16 keeps 11 bits of relative precision from 6e-5 m up; below
	// that a splat is far under a pixel at any view this viewer has.
	for k in 0 ..< 3 do p.scale[k] = f16(math.exp(clamp(r.scale[k], -12, 8)))

	w, x, y, z := r.rot[0], r.rot[1], -r.rot[2], -r.rot[3] // RDF -> RUB
	n := math.sqrt(w * w + x * x + y * y + z * z)
	if is_finite(n) && n > 1e-8 {
		inv := 1 / n
		p.rot = {f16(x * inv), f16(y * inv), f16(z * inv), f16(w * inv)}
	} else {
		p.rot = {0, 0, 0, 1}
	}

	c := [3]f32{0.5 + SH_C0 * r.dc[0], 0.5 + SH_C0 * r.dc[1], 0.5 + SH_C0 * r.dc[2]}
	p.rgba = u32(to_u8(c[0])) | u32(to_u8(c[1])) << 8 | u32(to_u8(c[2])) << 16 | u32(to_u8(a)) << 24
	return p, .Kept
}

// Back from the packed form, for tests and for checking against sandtable.
unpack_color :: proc(p: Packed_Splat) -> [4]f32 {
	return {f32(p.rgba & 0xff), f32((p.rgba >> 8) & 0xff), f32((p.rgba >> 16) & 0xff), f32(p.rgba >> 24)} / 255
}

// Rotation matrix of a unit quaternion, rows. The same matrix sandtable's GLSL
// quat_mat builds (it lists it column by column).
quat_mat :: proc(x, y, z, w: f32) -> matrix[3, 3]f32 {
	return matrix[3, 3]f32{
		1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
		2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
		2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
	}
}

// World-space covariance of a packed splat: R S S^T R^T.
covariance :: proc(p: Packed_Splat) -> matrix[3, 3]f32 {
	R := quat_mat(f32(p.rot[0]), f32(p.rot[1]), f32(p.rot[2]), f32(p.rot[3]))
	S := matrix[3, 3]f32{
		f32(p.scale[0]), 0, 0,
		0, f32(p.scale[1]), 0,
		0, 0, f32(p.scale[2]),
	}
	M := R * S
	return M * linalg.transpose(M)
}

sigmoid :: proc(x: f32) -> f32 {
	if x >= 12 do return 1
	if x <= -12 do return 0
	return 1 / (1 + math.exp(-x))
}

is_finite :: #force_inline proc(x: f32) -> bool {
	return (transmute(u32)x & 0x7fffffff) < 0x7f800000
}

to_u8 :: #force_inline proc(v: f32) -> u8 {
	return u8(clamp(v, 0, 1) * 255 + 0.5)
}

// Centre and size from the 2nd to 98th percentile of every 8th splat, so stray
// splats far out do not decide the framing. sandtable's robust_bounds.
robust_bounds :: proc(splats: []Packed_Splat, lo_q, hi_q: f32) -> (center: Vec3, extent: f32) {
	if len(splats) == 0 do return {}, 1
	STEP :: 8
	m := (len(splats) + STEP - 1) / STEP
	tmp := make([]f32, m, context.temp_allocator)
	lo, hi: Vec3
	for axis in 0 ..< 3 {
		for i in 0 ..< m do tmp[i] = splats[i * STEP].pos[axis]
		slice.sort(tmp)
		lo[axis] = tmp[int(f32(m - 1) * lo_q)]
		hi[axis] = tmp[int(f32(m - 1) * hi_q)]
	}
	center = (lo + hi) * 0.5
	e := hi - lo
	extent = max(e.x, e.y, e.z)
	if extent < 1e-4 do extent = 1
	return
}
