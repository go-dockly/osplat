package cpu

// Triangles instead of splats (--recipe triangles): what one draws, and its
// gradients, in f64: the reference train/tri.odin's shaders are checked against.
//
// After "Triangle Splatting+" (Held et al. 2025, arXiv 2509.25122), which ends
// with opaque triangles that any engine's rasterizer draws, and "Triangle
// Splatting" (arXiv 2505.19175), whose window it uses. Written from the papers'
// maths; the authors' rasterizers are under 3DGS's non-commercial licence and
// nothing of them is here.
//
// A scene is a mesh: vertices (position, opacity logit, colour), and triangles
// of three of them. A triangle's opacity o is its least vertex's. At a pixel's
// centre p inside it, with s_k the distance to side k and r the radius of the
// circle inscribed,
//   u = min_k s_k / r      1 at the circle's centre, 0 on the sides
//   α = o max(u, TRI_U_MIN)^σ
// so σ = 1 is a soft pyramid, whose slope tells the vertices where to go, and
// σ -> 0 the hard triangle a GPU draws. Training lowers σ and raises the least
// opacity (tri_sigma, tri_floor) until the two are the same picture; then no
// conversion is left that could lose anything. (u^σ alone has no bounded slope
// at the sides once σ < 1: a sample next to one threw its triangle about, by a
// number f32 does not hold. Below TRI_U_MIN the window is flat.) Blended near to far by the depth
// of the middle, like splats, with blend.odin's rules (cut at 1/255, stop at
// T < 1e-4, alpha at most alpha_max with no gradient through the cap).
//
// Colour is interpolated between the vertices as a GPU does it, true to
// perspective (the papers' is linear on the screen):
//   b_k  the barycentric weights on the screen,  w_k = 1 / depth of vertex k
//   c    = Σ b_k w_k c_k / Σ b_k w_k
//
// With b_k = E_k / A for E_k twice the area p spans with the side opposite k,
// A the triangle's, L_k that side's length and P the sum of them:
//   s_k / r = b_k P / L_k,
// and ln u's derivatives are those of ln E_k + ln P - ln L_k - ln A. The
// colour's: dc/db_k = w_k (c_k - c) / D, dc/dw_k = b_k (c_k - c) / D, D = Σ b w;
// A falls out of them, since Σ b_k w_k (c_k - c) = 0.

import "core:math"
import "core:math/linalg"

TRI_VERTEX_FLOATS :: 7
TRI_CORNER_GRADS :: 6 // screen x and y, 1 / depth, red, green, blue
TRI_GRADS :: 3 * TRI_CORNER_GRADS + 1 // and the opacity
TRI_U_MIN :: 0.01
TRI_AREA_MIN :: 1e-3 // px²: smaller on the screen is not drawn

Tri_Vertex :: struct {
	pos:    [3]f64, // the viewer's world (RUB)
	logit:  f64,    // opacity: tri_opacity
	colour: [3]f64,
}
#assert(size_of(Tri_Vertex) == TRI_VERTEX_FLOATS * size_of(f64))

// The camera as the triangles take it: the view, and the pinhole in pixels
// (y down; cx, cy: the principal point).
Tri_Camera :: struct {
	view:           matrix[4, 4]f64,
	fx, fy, cx, cy: f64,
	near, far:      f64,
	w, h:           int,
}

// How the triangles are drawn at a step of training.
Tri_Look :: struct {
	sigma:      f64,
	floor:      f64, // the least opacity a vertex has
	alpha_max:  f64,
	background: [3]f64,
}

// A triangle on the screen.
Tri_Screen :: struct {
	q:       [3][2]f64, // the corners, pixels
	w:       [3]f64,    // 1 / depth
	colour:  [3][3]f64,
	opacity: f64,
	least:   int,       // the corner whose opacity it is
	depth:   f64,       // of the middle: the order
	visible: bool,
}

// dL/d of what Tri_Screen holds of each corner, and of the opacity.
Tri_Screen_Grad :: struct {
	q:       [3][2]f64,
	w:       [3]f64,
	colour:  [3][3]f64,
	opacity: f64,
}

tri_camera :: proc(cam: Project_Camera) -> (c: Tri_Camera) {
	for i in 0 ..< 4 do for j in 0 ..< 4 do c.view[i, j] = f64(cam.view[i, j])
	W, H := f64(cam.screen.x), f64(cam.screen.y)
	c.w, c.h = int(cam.screen.x), int(cam.screen.y)
	c.fx, c.fy = 0.5 * W * f64(cam.proj[0, 0]), 0.5 * H * f64(cam.proj[1, 1])
	c.cx = 0.5 * W * (1 - f64(cam.proj[0, 2]))
	c.cy = 0.5 * H * (1 + f64(cam.proj[1, 2]))
	c.near, c.far = f64(cam.near), f64(cam.far)
	return
}

// The same camera for an image `by` times as large each way.
tri_camera_scaled :: proc(c: Tri_Camera, by: int) -> Tri_Camera {
	s := c
	k := f64(by)
	s.fx, s.fy, s.cx, s.cy = k * c.fx, k * c.fy, k * c.cx, k * c.cy
	s.w, s.h = by * c.w, by * c.h
	return s
}

tri_opacity :: proc(logit, floor: f64) -> f64 {
	return floor + (1 - floor) / (1 + math.exp(-logit))
}

// The logit that gives opacity o over the floor, both a little inside (0, 1).
tri_logit :: proc(o, floor: f64) -> f64 {
	x := clamp((o - floor) / (1 - floor), 1e-6, 1 - 1e-6)
	return math.ln(x / (1 - x))
}

@(private)
cross2 :: proc(a, b: [2]f64) -> f64 {return a.x * b.y - a.y * b.x}

tri_project :: proc(v: [3]Tri_Vertex, cam: Tri_Camera, look: Tri_Look) -> (t: Tri_Screen) {
	t.opacity = 2
	lo, hi := [2]f64{math.F64_MAX, math.F64_MAX}, [2]f64{-math.F64_MAX, -math.F64_MAX}
	for k in 0 ..< 3 {
		p := cam.view * [4]f64{v[k].pos.x, v[k].pos.y, v[k].pos.z, 1}
		if -p.z < cam.near || -p.z > cam.far do return
		t.w[k] = -1 / p.z
		t.q[k] = {cam.cx + cam.fx * p.x * t.w[k], cam.cy - cam.fy * p.y * t.w[k]}
		t.colour[k] = v[k].colour
		t.depth -= p.z / 3
		if o := tri_opacity(v[k].logit, look.floor); o < t.opacity do t.opacity, t.least = o, k
		lo, hi = linalg.min(lo, t.q[k]), linalg.max(hi, t.q[k])
	}
	if hi.x <= 0 || hi.y <= 0 || lo.x >= f64(cam.w) || lo.y >= f64(cam.h) do return
	if t.opacity * 255 < 1 || abs(cross2(t.q[1] - t.q[0], t.q[2] - t.q[0])) < TRI_AREA_MIN do return
	t.visible = true
	return
}

Tri_Fragment :: struct {
	alpha:   f64,    // after the cap
	free:    f64,    // before it
	power:   f64,    // u^σ
	side:    int,    // the k whose side is nearest
	b:       [3]f64, // on the screen
	D:       f64,    // Σ b w: 1 / the depth here
	colour:  [3]f64,
	clamped: bool,
	flat:    bool,   // u is under TRI_U_MIN
}

// The three weights at p, and the length of the side opposite each corner; the
// weights are linear in p, taken from corner 0 so that f32 keeps their digits.
@(private)
tri_weights :: proc(q: [3][2]f64, p: [2]f64) -> (b: [3]f64) {
	d, e1, e2 := p - q[0], q[1] - q[0], q[2] - q[0]
	a := cross2(e1, e2)
	b[1] = cross2(d, e2) / a
	b[2] = cross2(e1, d) / a
	b[0] = 1 - b[1] - b[2]
	return
}

tri_colour_at :: proc(t: Tri_Screen, b: [3]f64) -> (c: [3]f64, D: f64) {
	for k in 0 ..< 3 {
		D += b[k] * t.w[k]
		c += b[k] * t.w[k] * t.colour[k]
	}
	return c / D, D
}

tri_fragment :: proc(t: Tri_Screen, p: [2]f64, look: Tri_Look) -> (f: Tri_Fragment, ok: bool) {
	f.b = tri_weights(t.q, p)
	if min(f.b[0], f.b[1], f.b[2]) <= 0 do return
	L: [3]f64
	for k in 0 ..< 3 do L[k] = linalg.length(t.q[(k + 2) % 3] - t.q[(k + 1) % 3])
	P := L[0] + L[1] + L[2]
	u := math.F64_MAX
	for k in 0 ..< 3 do if x := f.b[k] * P / L[k]; x < u do u, f.side = x, k
	f.flat = u < TRI_U_MIN
	f.power = math.pow(max(u, TRI_U_MIN), look.sigma)
	f.free = t.opacity * f.power
	if f.free < BLEND_ALPHA_MIN do return
	f.alpha = min(f.free, look.alpha_max)
	f.clamped = f.free > look.alpha_max
	f.colour, f.D = tri_colour_at(t, f.b)
	return f, true
}

// The triangles near to far by the depth of their middle, in the image's tiles:
// what each pixel walks. order: indices, far to near (train_depth_key's keys
// and the stable sort, as the GPU's), or nil to sort here.
Tri_Lists :: struct {
	tiles_x: int,
	lists:   [][dynamic]u32, // per tile, near to far
}

tri_order :: proc(tris: []Tri_Screen, cam: Tri_Camera, allocator := context.allocator) -> []u32 {
	n := 0
	for t in tris do n += int(t.visible)
	keys := make([]u32, n, context.temp_allocator)
	order := make([]u32, n, allocator)
	k := 0
	for t, i in tris do if t.visible {
		keys[k], order[k] = depth_key(f32(t.depth), f32(cam.near), f32(cam.far)), u32(i)
		k += 1
	}
	radix_sort_pairs(keys, order, make([]u32, n, context.temp_allocator), make([]u32, n, context.temp_allocator), DEPTH_KEY_BITS)
	return order
}

tri_lists :: proc(tris: []Tri_Screen, order: []u32, w, h: int, allocator := context.temp_allocator) -> (l: Tri_Lists) {
	tx, ty := (w + TILE - 1) / TILE, (h + TILE - 1) / TILE
	l.tiles_x = tx
	l.lists = make([][dynamic]u32, tx * ty, allocator)
	for &a in l.lists do a.allocator = allocator
	#reverse for i in order {
		q := tris[i].q
		lo := linalg.min(linalg.min(q[0], q[1]), q[2])
		hi := linalg.max(linalg.max(q[0], q[1]), q[2])
		for y in max(int(math.floor(lo.y / TILE)), 0) ..= min(int(math.floor(hi.y / TILE)), ty - 1) {
			for x in max(int(math.floor(lo.x / TILE)), 0) ..= min(int(math.floor(hi.x / TILE)), tx - 1) do append(&l.lists[y * tx + x], i)
		}
	}
	return
}

@(private = "file")
list_at :: proc(l: Tri_Lists, x, y: int) -> []u32 {return l.lists[(y / TILE) * l.tiles_x + x / TILE][:]}

// The soft picture. weight (optional, per triangle, raised not cleared): the
// most any pixel took of it, α T, which pruning and densifying go by.
tri_forward :: proc(tris: []Tri_Screen, order: []u32, w, h: int, look: Tri_Look, allocator := context.allocator, weight: []f64 = nil) -> (image: [][3]f64, pixels: []Blend_Pixel) {
	image = make([][3]f64, w * h, allocator)
	pixels = make([]Blend_Pixel, w * h, allocator)
	lists := tri_lists(tris, order, w, h)
	for y in 0 ..< h do for x in 0 ..< w {
		c: [3]f64
		T := 1.0
		last := 0
		for i, k in list_at(lists, x, y) {
			f := tri_fragment(tris[i], {f64(x) + 0.5, f64(y) + 0.5}, look) or_continue
			c += T * f.alpha * f.colour
			if weight != nil do weight[i] = max(weight[i], T * f.alpha)
			T *= 1 - f.alpha
			last = k + 1
			if T < BLEND_T_STOP do break
		}
		image[y * w + x] = c + T * look.background
		pixels[y * w + x] = {last = i32(last), T = T}
	}
	return
}

// The picture an engine draws: every triangle opaque, the nearest at each
// pixel's centre by its depth there (not its middle's).
tri_opaque :: proc(tris: []Tri_Screen, order: []u32, w, h: int, background: [3]f64, allocator := context.allocator) -> (image: [][3]f64) {
	image = make([][3]f64, w * h, allocator)
	lists := tri_lists(tris, order, w, h)
	for y in 0 ..< h do for x in 0 ..< w {
		c := background
		nearest: f64
		for i in list_at(lists, x, y) {
			b := tri_weights(tris[i].q, {f64(x) + 0.5, f64(y) + 0.5})
			if min(b[0], b[1], b[2]) <= 0 do continue
			if ct, D := tri_colour_at(tris[i], b); D > nearest do c, nearest = ct, D
		}
		image[y * w + x] = c
	}
	return
}

// Adds a fragment's share: da = dL/dα (0 when capped), dc = dL/d(its colour).
@(private)
tri_fragment_backward :: proc(t: Tri_Screen, f: Tri_Fragment, p: [2]f64, sigma, da: f64, dc: [3]f64, g: ^Tri_Screen_Grad) {
	q := t.q
	A := cross2(q[1] - q[0], q[2] - q[0])
	// dE_k/dq, E_k = (q_j - q_i) x (p - q_i), i = k + 1, j = k + 2, times s
	side :: proc(q: [3][2]f64, p: [2]f64, k: int, s: f64, g: ^[3][2]f64) {
		i, j := (k + 1) % 3, (k + 2) % 3
		g[i] += s * [2]f64{q[j].y - p.y, p.x - q[j].x}
		g[j] += s * [2]f64{p.y - q[i].y, q[i].x - p.x}
	}
	if !f.clamped {
		g.opacity += da * f.power
	}
	if !f.clamped && !f.flat {
		s := da * sigma * f.free // dL/d ln u
		k := f.side
		side(q, p, k, s / (f.b[k] * A), &g.q)
		L: [3]f64
		dir: [3][2]f64 // along the side opposite each corner, from k + 1 to k + 2
		for m in 0 ..< 3 {
			dir[m] = q[(m + 2) % 3] - q[(m + 1) % 3]
			L[m] = linalg.length(dir[m])
			dir[m] /= L[m]
		}
		P := L[0] + L[1] + L[2]
		for m in 0 ..< 3 {
			x := s / P - (s / L[m] if m == k else 0) // of L_m
			g.q[(m + 2) % 3] += x * dir[m]
			g.q[(m + 1) % 3] -= x * dir[m]
			// - ln A: dA/dq_m
			a, b := q[(m + 1) % 3], q[(m + 2) % 3]
			g.q[m] -= s / A * [2]f64{a.y - b.y, b.x - a.x}
		}
	}
	for m in 0 ..< 3 {
		g.colour[m] += f.b[m] * t.w[m] / f.D * dc
		hm := linalg.dot(dc, t.colour[m] - f.colour) / f.D
		g.w[m] += hm * f.b[m]
		side(q, p, m, hm * t.w[m] / A, &g.q)
	}
}

// Adds dL/d(each triangle's corners and opacity), from dL/dC per pixel and what
// the forward kept: blend_backward's walk, far to near.
tri_backward :: proc(tris: []Tri_Screen, order: []u32, w, h: int, look: Tri_Look, pixels: []Blend_Pixel, dL_dC: [][3]f64, grads: []Tri_Screen_Grad) {
	lists := tri_lists(tris, order, w, h)
	for y in 0 ..< h do for x in 0 ..< w {
		p := [2]f64{f64(x) + 0.5, f64(y) + 0.5}
		i := y * w + x
		g := dL_dC[i]
		T := pixels[i].T
		acc := look.background
		list := list_at(lists, x, y)
		for k := int(pixels[i].last) - 1; k >= 0; k -= 1 {
			t := tris[list[k]]
			f := tri_fragment(t, p, look) or_continue
			T /= 1 - f.alpha
			tri_fragment_backward(t, f, p, look.sigma, T * linalg.dot(f.colour - acc, g), f.alpha * T * g, &grads[list[k]])
			acc = f.alpha * f.colour + (1 - f.alpha) * acc
		}
	}
}

// A triangle's gradients to its vertices', added.
tri_project_backward :: proc(v: [3]Tri_Vertex, cam: Tri_Camera, look: Tri_Look, t: Tri_Screen, g: Tri_Screen_Grad, out: [3]^Tri_Vertex) {
	for k in 0 ..< 3 {
		p := cam.view * [4]f64{v[k].pos.x, v[k].pos.y, v[k].pos.z, 1}
		w := t.w[k]
		// q = c + f (x, -y) w, w = -1 / z
		d := [3]f64{g.q[k].x * cam.fx * w, -g.q[k].y * cam.fy * w, w * w * (g.q[k].x * cam.fx * p.x - g.q[k].y * cam.fy * p.y + g.w[k])}
		for j in 0 ..< 3 do for i in 0 ..< 3 do out[k].pos[j] += cam.view[i, j] * d[i]
		out[k].colour += g.colour[k]
	}
	s := 1 / (1 + math.exp(-v[t.least].logit))
	out[t.least].logit += g.opacity * (1 - look.floor) * s * (1 - s)
}

// All of it: the picture of a mesh and, with dL_dC, dL/d(every vertex).
Tri_Step :: struct {
	tris:   []Tri_Screen,
	order:  []u32,
	image:  [][3]f64,
	pixels: []Blend_Pixel,
	weight: []f64,
	screen: []Tri_Screen_Grad,
	grads:  []Tri_Vertex,
}

tri_step :: proc(verts: []Tri_Vertex, index: [][3]u32, cam: Tri_Camera, look: Tri_Look, dL_dC: [][3]f64 = nil, order: []u32 = nil, allocator := context.allocator) -> (st: Tri_Step) {
	corners :: proc(verts: []Tri_Vertex, i: [3]u32) -> [3]Tri_Vertex {return {verts[i[0]], verts[i[1]], verts[i[2]]}}
	st.tris = make([]Tri_Screen, len(index), allocator)
	for i, k in index do st.tris[k] = tri_project(corners(verts, i), cam, look)
	st.order = order if order != nil else tri_order(st.tris, cam, allocator)
	st.weight = make([]f64, len(index), allocator)
	st.image, st.pixels = tri_forward(st.tris, st.order, cam.w, cam.h, look, allocator, st.weight)
	if dL_dC == nil do return
	st.screen = make([]Tri_Screen_Grad, len(index), allocator)
	tri_backward(st.tris, st.order, cam.w, cam.h, look, st.pixels, dL_dC, st.screen)
	st.grads = make([]Tri_Vertex, len(verts), allocator)
	for i, k in index do if st.tris[k].visible {
		tri_project_backward(corners(verts, i), cam, look, st.tris[k], st.screen[k], {&st.grads[i[0]], &st.grads[i[1]], &st.grads[i[2]]})
	}
	return
}
