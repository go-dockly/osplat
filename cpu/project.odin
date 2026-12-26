package cpu

// CPU reference of the project pass, applied to a packed splat: the vertex shader
// sandtable had, line for line, before it drew with osplat's passes. It is what the
// WGSL in render/project.odin is checked against (`--check`, and the tests here), so
// it follows that shader rather than any cleaner formulation.
//
// Per splat:
//   Σ = R S Sᵀ Rᵀ from the unit quaternion and scales
//   Σv = W Σ Wᵀ with W the view matrix's upper 3 x 3
//   J  = the Jacobian of view -> pixels at the centre: perspective
//        (fx / z, -fx x / z², ...) or orthographic (fx, fy, no depth terms),
//        fx = proj[0][0] · width / 2, fy = proj[1][1] · height / 2
//   cov = J Σv Jᵀ + 0.3 px² on the diagonal (the low-pass filter)
//   conic = cov⁻¹; radius = 3 · sqrt(largest eigenvalue), clamped to 0.5..1024 px
//   (or with --footprint brush, footprint_brush: see Footprint)
// It is culled behind the camera (z ≥ -1e-4 or clip w ≤ 0). The GPU's fixed
// function then clips every quad whose depth is outside near..far (one depth
// per quad) and the rest of a quad that is off screen; the project pass does
// those culls itself, before any vertex work, and they are the same here.

import "core:math"

Project_Camera :: struct {
	view:   Mat4,
	proj:   Mat4,
	screen: [2]f32, // render target size in pixels
	near:   f32,
	far:    f32,
	ortho:  bool,
	// The off-screen cull's box grows by this share of the half size on
	// each side: sandtable's game camera sorts and draws what reaches its
	// view plus CULL_MARGIN (0.3). 0: the target itself.
	margin: f32,
	// Applied live (Enter in the game camera, for both cameras): the splats
	// outside it are dropped before anything else. kind None: no cut.
	cut:    Cut,
	// For the eye alone, on the GPU: what is outside the cut is shown faintly, &
	// splats narrower than `lod` pixels (one sigma) are thinned out (cpu/steady.odin).
	ghost:  bool,
	lod:    f32,
	clean:  Clean, // the floaters, live too: --min-opacity's, --max-size's and --below's test
}

// One visible splat after projection; the layout the GPU writes (32 bytes).
Projected :: struct {
	ndc:    [2]f32, // centre in normalised device coordinates, y up
	conic:  [3]f32, // inverse 2D covariance in pixels², (a, b, c): power = -½(a x² + c y²) - b x y
	radius: f32,    // pixels, the quad's half size
	rgba:   u32,    // as packed
	depth:  f32,    // clip z / w, 0 at near, 1 at far: for the crisp mode's depth test
}
#assert(size_of(Projected) == 32)

Cull :: enum {
	Visible,
	Behind,    // behind the camera
	Near_Far,  // outside the depth range: the quad would be clipped whole
	Off_Screen, // the quad does not touch the target
	Cut,        // outside the cut (cpu/cut.odin)
	Clean,      // too faint, too large or too high (cpu/prune.odin)
	Deleted,    // by hand (cpu/pick.odin)
}

// cull_off_screen false: the reproject pass (render/project.odin), which refreshes
// splats already chosen and keeps them whether or not they reach the view.
project_splat :: proc(p: Packed_Splat, cam: Project_Camera, cull_off_screen := true, marks: Marks = {}) -> (out: Projected, cull: Cull) {
	if .Deleted in marks do return out, .Deleted
	if !inside_cut_splat(cam.cut, p) do return out, .Cut
	if clean_drops(cam.clean, p) do return out, .Clean
	rgba := lit(p.rgba) if .Selected in marks else p.rgba
	mean := [4]f32{p.pos.x, p.pos.y, p.pos.z, 1}
	tv := cam.view * mean
	clip := cam.proj * tv
	// sandtable: tz >= -1e-4 || clip.w <= 0 -> discarded
	if tv.z >= -1e-4 || clip.w <= 0 do return out, .Behind
	depth := clip.z / clip.w
	if depth < 0 || depth > 1 do return out, .Near_Far

	sigma := covariance(p)
	W := matrix[3, 3]f32{
		cam.view[0, 0], cam.view[0, 1], cam.view[0, 2],
		cam.view[1, 0], cam.view[1, 1], cam.view[1, 2],
		cam.view[2, 0], cam.view[2, 1], cam.view[2, 2],
	}
	Sv := W * sigma * transpose_3(W)

	fx := cam.proj[0, 0] * cam.screen.x * 0.5
	fy := cam.proj[1, 1] * cam.screen.y * 0.5
	tz := tv.z
	J00, J02, J11, J12: f32
	if cam.ortho {
		J00, J02 = fx, 0
		J11, J12 = fy, 0
	} else {
		J00, J02 = fx / tz, -fx * tv.x / (tz * tz)
		J11, J12 = fy / tz, -fy * tv.y / (tz * tz)
	}
	// J Σv Jᵀ with J = [[J00, 0, J02], [0, J11, J12]]
	c00 := J00 * J00 * Sv[0, 0] + 2 * J00 * J02 * Sv[0, 2] + J02 * J02 * Sv[2, 2]
	c01 := J00 * J11 * Sv[0, 1] + J00 * J12 * Sv[0, 2] + J02 * J11 * Sv[2, 1] + J02 * J12 * Sv[2, 2]
	c11 := J11 * J11 * Sv[1, 1] + 2 * J11 * J12 * Sv[1, 2] + J12 * J12 * Sv[2, 2]
	c00 += 0.3
	c11 += 0.3
	det := c00 * c11 - c01 * c01
	if det < 1e-6 do det = 1e-6
	inv := 1 / det
	out.conic = {c11 * inv, -c01 * inv, c00 * inv}

	radius: f32
	switch footprint {
	case .Sandtable:
		mid := 0.5 * (c00 + c11)
		disc := max(0, mid * mid - det)
		radius = clamp(3 * math.sqrt(mid + math.sqrt(disc)), 0.5, 1024)
	case .Brush:
		radius = f32(footprint_brush(f64(c00), f64(c11), f64(rgba >> 24) / 255))
	}

	out.ndc = {clip.x / clip.w, clip.y / clip.w}
	// Off screen: the quad's pixel square misses the target (and its
	// margin) entirely.
	half := cam.screen * 0.5
	px := [2]f32{out.ndc.x * half.x, out.ndc.y * half.y}
	reach := half * (1 + cam.margin)
	if cull_off_screen && (abs(px.x) - radius > reach.x || abs(px.y) - radius > reach.y) do return out, .Off_Screen

	out.radius = radius
	out.rgba = rgba
	out.depth = depth
	return out, .Visible
}

// Which footprint the viewer's project pass gives a splat (--footprint,
// 0071), set once at start-up; training always uses Brush's.
//   Sandtable  sandtable's vertex shader: 3 sqrt(the largest eigenvalue),
//              clamped to 0.5..1024 px. The game draws this
//   Brush      footprint_brush, from the splat's 8-bit opacity: how Brush
//              (and training, since 0071) draws it
Footprint :: enum u32 {
	Sandtable,
	Brush,
}
footprint: Footprint

// Brush's footprint (kernels/helpers.rs, compute_bbox_extent and
// project_forward's cull): the half extents of the box where a splat's alpha,
// opacity exp(-½ dᵀ cov⁻¹ d), stays at or above 1/255 are sqrt(2 ln(255
// opacity) cov_xx) and sqrt(2 ln(255 opacity) cov_yy); the larger, so the
// quad's square holds the ellipse. About 3.33 σ at opacity 1, less for the
// faint; no cap. 0 if the splat reaches 1/255 nowhere.
footprint_brush :: proc(cov_xx, cov_yy, opacity: f64) -> f64 {
	if !(opacity * 255 > 1) do return 0
	return math.sqrt(2 * math.ln(255 * opacity) * max(cov_xx, cov_yy))
}

@(private = "file")
transpose_3 :: proc(m: matrix[3, 3]f32) -> matrix[3, 3]f32 {
	return matrix[3, 3]f32{
		m[0, 0], m[1, 0], m[2, 0],
		m[0, 1], m[1, 1], m[2, 1],
		m[0, 2], m[1, 2], m[2, 2],
	}
}

// Back-to-front sort key, 16 bits: larger view depth first. Depth between
// the near and far planes is mapped on a log scale, so the key's resolution
// is relative: with far / near = 8000 (sandtable's perspective planes) one
// step is 0.014% of the depth, 1.4 mm at 10 m. No min / max pass over the
// visible splats is needed, unlike sandtable's CPU sort, which quantises
// over the visible range. The sort sorts on these 16 bits (DEPTH_KEY_BITS).
DEPTH_KEY_BITS :: 16
DEPTH_KEY_MAX :: (1 << DEPTH_KEY_BITS) - 1

depth_key :: proc(view_depth, near, far: f32) -> u32 {
	d := clamp(view_depth, near, far)
	t := math.ln(d / near) / math.ln(far / near)
	return u32((1 - t) * DEPTH_KEY_MAX + 0.5)
}
