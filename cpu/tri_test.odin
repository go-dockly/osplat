package cpu

import "core:fmt"
import "core:log"
import "core:math"
import "core:math/linalg"
import "core:math/rand"
import "core:strings"
import "core:testing"

@(private = "file")
tri_test_camera :: proc(w, h: int) -> Tri_Camera {
	proj := perspective(60, f32(w) / f32(h), 0.1, 100)
	proj[0, 2], proj[1, 2] = 0.08, -0.05 // a principal point off the middle, as COLMAP's
	return tri_camera({view = look_at({0.4, 0.7, 3.2}, {0, 0, 0}, {0, 1, 0}), proj = proj, screen = {f32(w), f32(h)}, near = 0.1, far = 100})
}

// A mesh of loose triangles and some that share vertices.
@(private = "file")
tri_test_mesh :: proc(n: int, size: f64) -> (v: []Tri_Vertex, index: [][3]u32) {
	vs := make([dynamic]Tri_Vertex, context.temp_allocator)
	is := make([dynamic][3]u32, context.temp_allocator)
	r :: proc(a: f64) -> f64 {return rand.float64_range(-a, a)}
	for i in 0 ..< n {
		c := [3]f64{r(1), r(1), r(1)}
		for _ in 0 ..< 3 do append(&vs, Tri_Vertex{pos = c + {r(size), r(size), r(size)}, logit = r(2.5), colour = {rand.float64(), rand.float64(), rand.float64()}})
		b := u32(3 * i)
		append(&is, [3]u32{b, b + 1, b + 2})
		if i % 3 == 2 do append(&is, [3]u32{b, b - 2, b + 1}) // across to the one before
	}
	return vs[:], is[:]
}

// What a step decided: a finite difference across a change of it is not one.
@(private = "file")
tri_structure :: proc(st: Tri_Step, cam: Tri_Camera, look: Tri_Look) -> (h: u64) {
	lists := tri_lists(st.tris, st.order, cam.w, cam.h)
	mix :: proc(h: ^u64, x: int) {h^ = (h^ ~ u64(x + 1)) * 1099511628211}
	for t in st.tris do mix(&h, int(t.visible) * 4 + t.least)
	for i in st.order do mix(&h, int(i))
	for px, i in st.pixels {
		x, y := i % cam.w, i / cam.w
		list := lists.lists[(y / TILE) * lists.tiles_x + x / TILE][:]
		mix(&h, int(px.last))
		for k in 0 ..< int(px.last) {
			f, ok := tri_fragment(st.tris[list[k]], {f64(x) + 0.5, f64(y) + 0.5}, look)
			mix(&h, f.side * 8 + int(f.flat) * 4 + int(f.clamped) * 2 + int(ok))
		}
	}
	return
}

// Every number of every vertex against a central difference, from the soft
// start of training to the nearly hard end of it.
@(test)
tri_gradients :: proc(t: ^testing.T) {
	NAMES := [TRI_VERTEX_FLOATS]string{"x", "y", "z", "logit", "red", "green", "blue"}
	Case :: struct {
		sigma, floor, alpha_max, size: f64,
	}
	for c, ci in ([]Case{{1, 0, 0.999, 0.5}, {1, 0.1, 0.25, 0.6}, {0.3, 0.5, 0.999, 0.6}, {0.02, 0.8, 0.999, 0.6}}) {
		rng := rand.create(u64(70 + ci))
		context.random_generator = rand.default_random_generator(&rng)
		cam := tri_test_camera(20, 17)
		look := Tri_Look{c.sigma, c.floor, c.alpha_max, {0.2, 0.1, 0.4}}
		v, index := tri_test_mesh(12, c.size)
		dl := make([][3]f64, cam.w * cam.h, context.temp_allocator)
		for &d in dl do d = {rand.float64_range(-1, 1), rand.float64_range(-1, 1), rand.float64_range(-1, 1)}
		loss :: proc(st: Tri_Step, dl: [][3]f64) -> (l: f64) {
			for p, i in st.image do l += linalg.dot(p, dl[i])
			return
		}
		st := tri_step(v, index, cam, look, dl, allocator = context.temp_allocator)
		s0 := tri_structure(st, cam, look)
		checked, skipped, clamped := 0, 0, 0
		worst: f64
		for &vert, vi in v do for j in 0 ..< TRI_VERTEX_FLOATS {
			p := &([^]f64)(&vert)[j]
			x := p^
			got := ([^]f64)(&st.grads[vi])[j]
			found := false
			for step := 1e-6; step > 1e-10 && !found; step *= 0.1 {
				p^ = x + step
				a := tri_step(v, index, cam, look, allocator = context.temp_allocator)
				p^ = x - step
				b := tri_step(v, index, cam, look, allocator = context.temp_allocator)
				p^ = x
				if tri_structure(a, cam, look) != s0 || tri_structure(b, cam, look) != s0 do continue
				found = true
				want := (loss(a, dl) - loss(b, dl)) / (2 * step)
				err := abs(got - want) / max(1, abs(got), abs(want))
				worst = max(worst, err)
				testing.expectf(t, err < 2e-6, "case %d vertex %d %s: %.9g, finite difference %.9g", ci, vi, NAMES[j], got, want)
			}
			if found do checked += 1
			else do skipped += 1
		}
		for f in st.weight do if f >= c.alpha_max do clamped += 1
		most: f64
		for g in st.grads do most = max(most, linalg.length(g.pos))
		log.infof("triangles, sigma %g: %d gradients, %d skipped, worst %.1e (the largest dL/dx %.1f); %d triangles at the cap", c.sigma, checked, skipped, worst, most, clamped)
		testing.expectf(t, ci != 1 || clamped > 0, "case %d: nothing reached the cap", ci)
		testing.expectf(t, checked > 0 && skipped * 10 <= checked, "case %d: %d checked, %d skipped", ci, checked, skipped)
	}
}

// u is 1 at the inscribed circle's centre and falls to 0 at the sides, whatever
// the triangle and whichever way round it goes.
@(test)
tri_window :: proc(t: ^testing.T) {
	look := Tri_Look{sigma = 1, alpha_max = 1}
	q := [3][2]f64{{10, 12}, {90, 20}, {30, 70}}
	for turn in 0 ..< 2 {
		if turn == 1 do q[1], q[2] = q[2], q[1]
		tri := Tri_Screen{q = q, w = {1, 1, 1}, opacity = 1, visible = true}
		a, b, c := linalg.length(q[1] - q[2]), linalg.length(q[2] - q[0]), linalg.length(q[0] - q[1])
		middle := (a * q[0] + b * q[1] + c * q[2]) / (a + b + c)
		f, ok := tri_fragment(tri, middle, look)
		testing.expectf(t, ok && abs(f.alpha - 1) < 1e-12, "the circle's centre: %v", f.alpha)
		on_side := 0.5 * (q[0] + q[1])
		f, ok = tri_fragment(tri, linalg.lerp(on_side, middle, 0.5), look)
		testing.expectf(t, ok && f.alpha < 0.75 && f.alpha > 0.2, "half way to a side: %v", f.alpha)
		_, ok = tri_fragment(tri, on_side + 0.01 * (on_side - middle), look)
		testing.expect(t, !ok, "outside")
	}
}

// Once σ is near 0 and every vertex opaque, the soft picture is the engine's:
// the reason to train this way.
@(test)
tri_soft_ends_as_opaque :: proc(t: ^testing.T) {
	rng := rand.create(5)
	context.random_generator = rand.default_random_generator(&rng)
	cam := tri_test_camera(64, 48)
	// side by side, so that the order of the middles is the order of the pixels
	v := make([dynamic]Tri_Vertex, context.temp_allocator)
	index := make([dynamic][3]u32, context.temp_allocator)
	for i in 0 ..< 6 do for j in 0 ..< 5 {
		o := [3]f64{f64(i) * 0.5 - 1.4, f64(j) * 0.45 - 1, 0.3 * f64((i + j) % 2)}
		b := u32(len(v))
		for d in ([3][3]f64{{0, 0, 0}, {0.4, 0.05, 0.1}, {0.1, 0.4, -0.1}}) do append(&v, Tri_Vertex{pos = o + d, colour = {rand.float64(), rand.float64(), rand.float64()}})
		append(&index, [3]u32{b, b + 1, b + 2})
	}
	psnr :: proc(a, b: [][3]f64) -> f64 {
		se: f64
		for x, i in a do se += linalg.dot(x - b[i], x - b[i])
		return 10 * math.log10(1 / max(se / f64(3 * len(a)), 1e-12))
	}
	bg := [3]f64{0.1, 0.1, 0.1}
	soft := tri_step(v[:], index[:], cam, {1, 0.3, 0.9999, bg}, allocator = context.temp_allocator)
	hard := tri_step(v[:], index[:], cam, {1e-4, 0.9999, 0.9999, bg}, allocator = context.temp_allocator)
	engine := tri_opaque(hard.tris, hard.order, cam.w, cam.h, bg, context.temp_allocator)
	a, b := psnr(soft.image, engine), psnr(hard.image, engine)
	testing.expectf(t, a < 25 && b > 60, "against the engine's picture: %.1f dB soft, %.1f dB at the end", a, b)
}

// A pixel of the mesh lies where the camera's own projection puts it, and the
// colour at a triangle's middle is the world's middle's, not the screen's.
@(test)
tri_true_to_perspective :: proc(t: ^testing.T) {
	cam := tri_test_camera(200, 150)
	look := Tri_Look{sigma = 0.01, alpha_max = 0.999}
	v := [3]Tri_Vertex{{pos = {-1, 0, 2}, logit = 9, colour = {1, 0, 0}}, {pos = {1, -0.2, -3}, logit = 9, colour = {0, 1, 0}}, {pos = {0, 1, 0}, logit = 9, colour = {0, 0, 1}}}
	tri := tri_project(v, cam, look)
	testing.expect(t, tri.visible)
	at := (v[0].pos + v[1].pos + v[2].pos) / 3
	p := cam.view * [4]f64{at.x, at.y, at.z, 1}
	q := [2]f64{cam.cx - cam.fx * p.x / p.z, cam.cy + cam.fy * p.y / p.z}
	f, ok := tri_fragment(tri, q, look)
	testing.expect(t, ok)
	for c in f.colour do testing.expectf(t, abs(c - 1.0 / 3) < 1e-12, "the middle's colour is %v", f.colour)
	testing.expect(t, linalg.length(q - (tri.q[0] + tri.q[1] + tri.q[2]) / 3) > 2, "a view without foreshortening shows nothing")
	big := tri_camera_scaled(cam, 2)
	tri2 := tri_project(v, big, look)
	testing.expect(t, linalg.length(tri2.q[1] - 2 * tri.q[1]) < 1e-9, fmt.tprint("twice the image, twice the pixels:", tri2.q[1], tri.q[1]))
}

@(private = "file")
tri_test_points :: proc(n: int) -> []Colmap_Point {
	pts := make([]Colmap_Point, n, context.temp_allocator)
	for &p, i in pts { // the floor y = 0 and a wall x = 5
		a, b := rand.float64_range(-5, 5), rand.float64_range(0, 5)
		p = {id = i, xyz = {a, 0, b} if i % 2 == 0 else {5, -b, a}, rgb = {200, 100, 50}}
	}
	return pts
}

// Each starting triangle lies in the surface its point is on.
@(test)
tri_start_lies_in_the_surface :: proc(t: ^testing.T) {
	rng := rand.create(9)
	context.random_generator = rand.default_random_generator(&rng)
	pts := tri_test_points(2000)
	mesh := tri_from_points(pts, 0)
	defer tri_mesh_destroy(&mesh)
	testing.expect(t, len(mesh.index) == 2000 && len(mesh.verts) == 6000 && len(mesh.m) == 6000)
	flat := 0
	for i, k in mesh.index {
		a, b, c := mesh.verts[i[0]].pos, mesh.verts[i[1]].pos, mesh.verts[i[2]].pos
		n := linalg.normalize(linalg.cross(b - a, c - a))
		if abs(n.y if k % 2 == 0 else n.x) > 0.99 do flat += 1
	}
	testing.expectf(t, flat > 1900, "%d of 2000 lie in their surface", flat) // not those in the corner
}

// Subdividing changes nothing of a mesh drawn hard, but its counts; a side two
// triangles share gets one vertex; and what is not seen, or faint, goes.
@(test)
tri_refine_keeps_the_picture :: proc(t: ^testing.T) {
	rng := rand.create(3)
	gen := rand.default_random_generator(&rng)
	mesh: Tri_Mesh
	defer tri_mesh_destroy(&mesh)
	for p in ([][3]f32{{-1, -1, 0}, {1, -1, 0.2}, {1, 1, 0}, {-1, 1, -0.3}, {3, 3, 0}, {3.1, 3, 0}, {3, 3.1, 0}}) {
		append(&mesh.verts, Tri_Vertex_32{pos = p, logit = 2, colour = {0.5 + 0.4 * p.x / 3, 0.5 - 0.3 * p.y / 3, 0.3}})
		append(&mesh.m, Tri_Vertex_32{logit = p.x})
		append(&mesh.v, Tri_Vertex_32{})
	}
	append(&mesh.index, [3]u32{0, 1, 2}, [3]u32{0, 2, 3}, [3]u32{4, 5, 6})
	cam := tri_test_camera(64, 48)
	draw :: proc(mesh: Tri_Mesh, cam: Tri_Camera, floor: f64) -> [][3]f64 {
		vs := make([]Tri_Vertex, len(mesh.verts), context.temp_allocator)
		for v, i in mesh.verts do vs[i] = tri_vertex_64(v)
		st := tri_step(vs, mesh.index[:], cam, {1e-9, floor, 1, {}}, allocator = context.temp_allocator)
		return tri_opaque(st.tris, st.order, cam.w, cam.h, {}, context.temp_allocator)
	}
	before := draw(mesh, cam, 0)
	o := Tri_Refine_Options{prune = true, under = 0.3, share = 1, faint = 0.3, faint_share = 1, size_most = 1e4, grow = 1, cap_tris = 100, cap_verts = 100, next = 0.5}
	st := tri_refine(&mesh, {0.9, 0.9, 0.1}, {50, 50, 2}, {3, 5, 3}, o, gen)
	testing.expectf(t, st.unseen == 1 && st.split == 2 && st.tris == 8, "%v", st)
	testing.expectf(t, st.verts == 9, "%d vertices: the shared side has one middle", st.verts)
	testing.expect(t, mesh.m[1].logit == 1 && mesh.m[8].logit == 0, "the moments go with their vertices")
	for v in mesh.verts do testing.expectf(t, abs(tri_opacity(f64(v.logit), 0.5) - tri_opacity(2, 0)) < 1e-5, "the opacity through the new floor: %v", tri_opacity(f64(v.logit), 0.5))
	worst: f64
	for p, i in draw(mesh, cam, 0.5) do worst = max(worst, linalg.length(p - before[i]))
	// between perspective's true colours at the corners and at the middles: small
	testing.expectf(t, worst < 5e-2, "the picture changed by %v", worst)
	o = {prune = true, under = 0.5, share = 1, faint = 0.5, faint_share = 1, size_most = 1e4, floor = 0.5, next = 0.5}
	w := make([]f32, len(mesh.index), context.temp_allocator)
	for &x in w do x = 1
	seen := make([]u32, len(mesh.index), context.temp_allocator)
	for &x, i in seen do x = 0x80000001 if i != 3 else 0x100 // one of them in a single photo
	st = tri_refine(&mesh, w, w, seen, o, gen)
	testing.expectf(t, st.lone == 1 && st.tris == 7, "%v", st)
	o.faint = 0.95
	st = tri_refine(&mesh, w[:7], w[:7], seen[:7], o, gen)
	testing.expectf(t, st.faint == 7 && st.verts == 0, "%v", st)
}

// However many are under the weight, only the share that has least goes; and
// sharpening takes an opacity over a half up, one under it down.
@(test)
tri_refine_is_gentle :: proc(t: ^testing.T) {
	mesh: Tri_Mesh
	defer tri_mesh_destroy(&mesh)
	N :: 100
	weight, size := make([]f32, N, context.temp_allocator), make([]f32, N, context.temp_allocator)
	seen := make([]u32, N, context.temp_allocator)
	for i in 0 ..< N {
		for k in 0 ..< 3 {
			append(&mesh.verts, Tri_Vertex_32{pos = {f32(i), f32(k % 2), f32(k / 2)}, logit = 1 if i % 2 == 0 else -1})
			append(&mesh.m, Tri_Vertex_32{})
			append(&mesh.v, Tri_Vertex_32{})
		}
		append(&mesh.index, [3]u32{u32(3 * i), u32(3 * i + 1), u32(3 * i + 2)})
		weight[i], size[i], seen[i] = f32((i * 37) % N) / 1000, 10, 3 // all under 0.235
	}
	st := tri_refine(&mesh, weight, size, seen, {prune = true, under = 0.235, share = 0.1, faint = 0.1, faint_share = 0.5, sharpen = 1.5, size_most = 1e4}, {})
	testing.expectf(t, st.unseen >= 10 && st.unseen <= 11 && st.tris == N - st.unseen, "%v", st)
	for v in mesh.verts do testing.expect(t, abs(v.logit) == 1.5)
	// all of them faint yet, when what is under a half goes: half stay, and
	// sharpened, some are made more opaque
	for t_, i in mesh.index do for c in t_ do mesh.verts[c].logit = -1 - f32(i) / 50
	n := len(mesh.index)
	// but what a photo sees much of, the last here, never goes for that
	weight[0], weight[n - 1] = 0.4, 0.4
	first, last := mesh.verts[mesh.index[0][0]].pos, mesh.verts[mesh.index[n - 1][0]].pos
	mesh.verts[mesh.index[n - 1][0]].logit = -5
	st = tri_refine(&mesh, weight[:n], size[:n], seen[:n], {prune = true, faint = 0.5, faint_share = 0.5, faint_keep = 0.3, sharpen = 2, size_most = 1e4}, {})
	testing.expect(t, mesh.verts[mesh.index[0][0]].pos == first && mesh.verts[mesh.index[len(mesh.index) - 1][0]].pos == last)
	testing.expectf(t, st.faint == n / 2 - 1, "%v of %d", st, n)
	up := 0
	for v, i in mesh.verts do up += int(v.logit > -1 - f32(i / 3) / 50 + 1e-4)
	testing.expectf(t, up > len(mesh.verts) / 4, "%d of %d more opaque", up, len(mesh.verts))
}

// A triangle from a splat lies in its plane, across its thinnest axis, as far
// out along the others as it is wide; and a faint splat gives none.
@(test)
tri_starts_from_splats :: proc(t: ^testing.T) {
	s := Train_Splat{pos = {1, 2, 3}, log_scale = {math.ln(f64(0.4)), math.ln(f64(0.001)), math.ln(f64(0.1))}, rot = {0, 0, 2 * math.sin(f64(0.3)), 2 * math.cos(f64(0.3))}, opacity_logit = 1.5, colour = {0.2, 1.4, 0.6}}
	faint, small := s, s
	faint.opacity_logit = -4
	small.log_scale -= 1
	mesh := tri_from_splats({faint, s, small}, 10)
	defer tri_mesh_destroy(&mesh)
	testing.expect(t, len(mesh.index) == 2 && len(mesh.verts) == 6 && len(mesh.m) == 6 && len(mesh.v) == 6)
	c, sn := math.cos(f64(0.6)), math.sin(f64(0.6)) // turned by 0.6 about z
	x, y := [3]f64{c, sn, 0}, [3]f64{-sn, c, 0}
	mid: [3]f64
	for v in mesh.verts[:3] {
		d := [3]f64{f64(v.pos.x), f64(v.pos.y), f64(v.pos.z)} - s.pos
		mid += d
		testing.expectf(t, abs(linalg.dot(d, y)) < 1e-5, "off the splat's plane by %v", linalg.dot(d, y))
		r := math.sqrt(math.pow(linalg.dot(d, x) / 0.4, 2) + math.pow(d.z / 0.1, 2))
		testing.expectf(t, abs(r - TRI_SPLAT_CORNERS) < 1e-4, "a corner %v deviations out", r)
		testing.expect(t, abs(tri_opacity(f64(v.logit), 0) - train_sigmoid(1.5)) < 1e-6 && v.colour == {0.2, 1, 0.6})
	}
	testing.expect(t, linalg.length(mid) < 1e-5)
	one := tri_from_splats({small, faint, s}, 1) // no room for both: the one that covers more
	defer tri_mesh_destroy(&one)
	testing.expect(t, len(one.index) == 1 && one.verts[0].reach == mesh.verts[0].reach)
}

@(test)
tri_schedule :: proc(t: ^testing.T) {
	for c in ([][2]int{{600, 10}, {3000, 40}, {30000, 300}, {7000, 587}, {1000, 112}}) {
		steps, photos := c[0], c[1]
		grown := 1.0
		last := 0
		for s in 1 ..= steps do if tri_refine_due(s, steps, photos) {
			testing.expectf(t, s - last >= photos, "%v: a refine %d steps after the last has not seen every photo", c, s - last)
			last = s
			grown *= 1 + tri_grow(s, steps, photos)
		}
		// 26 times 23 %, in however many refines: as many triangles for as long a part of a run
		testing.expectf(t, abs(grown / math.pow(f64(1.23), 26) - 1) < 0.02, "%v: grown %.0f times", c, grown)
		testing.expect(t, tri_sigma(0, steps) == 1 && abs(tri_sigma(steps, steps) - TRI_SIGMA_END) < 1e-12)
		testing.expect(t, tri_floor(steps / 2, steps) == 0 && tri_floor(steps * 5 / 6, steps) == TRI_FLOOR_END)
		testing.expect(t, tri_sigma(0, steps, 0.5) == 0.5 && abs(tri_sigma(steps, steps, 0.5) - TRI_SIGMA_END) < 1e-12)
		// what is over half opaque only gets more so, and as much in few refines as in many
		sharper, kept := 1.0, 1.0
		for s in 1 ..= steps do if tri_refine_due(s, steps, photos) {
			f := tri_sharpen(s, steps, photos)
			testing.expect(t, f >= 1 && (tri_floor(s, steps) == 0 || f == 1))
			sharper *= f
			if x := s * TRI_STEPS / steps; x > TRI_PRUNE_FROM && x < TRI_SOLID_FROM do kept *= 1 - tri_prune_share(steps, photos)
		}
		testing.expectf(t, sharper > 4 && sharper < 9, "%v: the logits %.1f times", c, sharper)
		testing.expectf(t, kept > 0.4, "%v: %.2f of the triangles must stay", c, kept)
		testing.expect(t, tri_lr_position(steps / 60, steps) == 0 && tri_lr_position(steps / 2, steps) > 0)
	}
}

// A vertex's reach is its triangles' size: the scene twice as large, twice it;
// a spike of the same length, less.
@(test)
tri_reach_is_the_size :: proc(t: ^testing.T) {
	reach :: proc(h, scale: f32) -> f32 {
		mesh: Tri_Mesh
		defer tri_mesh_destroy(&mesh)
		for p in ([][3]f32{{0, 0, 0}, {1, 0, 0}, {0.5, h, 0}}) do append(&mesh.verts, Tri_Vertex_32{pos = p * scale})
		append(&mesh.index, [3]u32{0, 1, 2})
		tri_reach(&mesh)
		return mesh.verts[0].reach
	}
	r := reach(0.8660254, 1)
	testing.expectf(t, abs(r - 1) < 1e-5, "an equilateral triangle of side 1: %v", r)
	testing.expect(t, abs(reach(0.8660254, 2) - 2) < 1e-5 && reach(0.01, 1) < 0.15)
}

// Adam as the splats' (cpu.adam_step), number by number.
@(test)
tri_adam_is_adam :: proc(t: ^testing.T) {
	v := []Tri_Vertex{{{1, 2, 3}, 0.5, {0.2, 0.4, 0.99}}}
	m, s := []Tri_Vertex{{}}, []Tri_Vertex{{}}
	g := []Tri_Vertex{{{0.3, -2, 0}, 4, {-1, 1e-6, -1}}}
	n := []int{0}
	tri_adam(v, m, s, g, {0.5}, n, 0.02, 0.1, 0.02)
	want := Tri_Vertex{{0.99, 2.01, 3}, 0.4, {0.22, 0.38, 1}}
	for x, j in transmute([TRI_VERTEX_FLOATS]f64)want do testing.expectf(t, abs((transmute([TRI_VERTEX_FLOATS]f64)v[0])[j] - x) < 1e-9, "%d: %v", j, v[0])
	g[0].pos.x = math.nan_f64()
	was := v[0]
	tri_adam(v, m, s, g, {0.5}, n, 0.02, 0.1, 0.02)
	testing.expect(t, v[0] == was, "a gradient that is no number leaves the vertex")
	mw, sw := m[0], s[0]
	g[0] = {}
	for _ in 0 ..< 50 do tri_adam(v, m, s, g, {0.5}, n, 0.02, 0.1, 0.02)
	testing.expect(t, v[0] == was && m[0] == mw && s[0] == sw && n[0] == 1, "photos that do not show it leave the vertex and its moments")
}

// What tri_export writes is what the viewer reads; what it did not write, or
// not to the end, is refused and not read past.
@(test)
tri_glb_read_back :: proc(t: ^testing.T) {
	mesh := Tri_Mesh{}
	defer tri_mesh_destroy(&mesh)
	for i in 0 ..< 256 {
		c := f32(i) / 255
		append(&mesh.verts, Tri_Vertex_32{pos = {f32(i) - 100, f32(i % 7), -0.3 * f32(i)}, colour = {c, 1 - c, c * c}})
	}
	for i in 0 ..< 85 do append(&mesh.index, [3]u32{u32(3 * i), u32(3 * i + 1), u32(255 - i)})
	b := strings.builder_make()
	defer strings.builder_destroy(&b)
	tri_glb(mesh, &b)
	m, err := mesh_from_glb(b.buf[:])
	defer mesh_file_destroy(&m)
	testing.expect(t, err == "" && len(m.verts) == 256 && len(m.index) == 85, err)
	for v, i in m.verts {
		w := mesh.verts[i]
		testing.expect(t, v.pos == w.pos && v.colour.a == 255)
		for k in 0 ..< 3 do testing.expectf(t, abs(int(v.colour[k]) - int(w.colour[k] * 255 + 0.5)) == 0, "%v for %v", v.colour, w.colour * 255)
	}
	for x, i in m.index do testing.expect(t, x == mesh.index[i])
	center, extent, low, high := mesh_file_bounds(m)
	testing.expect(t, extent > 200 && extent < 256 && abs(center.x - 27.5) < 8 && low >= 0 && high <= 6)
	for n in 0 ..< len(b.buf) do if n < 2000 || n % 97 == 0 || n == len(b.buf) - 1 {
		short, serr := mesh_from_glb(b.buf[:n])
		testing.expectf(t, serr != "" && short.verts == nil, "%d of %d bytes taken", n, len(b.buf))
	}
	last := len(b.buf) - 4
	b.buf[last], b.buf[last + 1] = 0, 1 // corner 256 of 256
	_, serr := mesh_from_glb(b.buf[:])
	testing.expect(t, serr != "")
}
