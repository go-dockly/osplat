package train

// --check tri: train/tri.odin's step against cpu.tri_step, on a mesh made of the
// cloud: a triangle on each of up to TRI_CHECK_MOST splats, across its two
// longest axes, every third joined to the one before by the vertices they then
// share. Three looks (soft; half way, the cap low enough to bite; nearly hard),
// from outside with one sample a pixel and with 2 x 2, and from inside, where
// triangles are large and many are culled: the picture, the opaque picture,
// the same drawn as the viewer draws a mesh, each triangle's weight, dL/d(every vertex) for a smooth dL/dC, one step of
// Adam. In a third of the pixels dL/dC is as if they showed sky (--photo-sky),
// which has another background. The depth order is the GPU's: the keys come from f32 depths, and equal
// neighbours may swap.

import "core:fmt"
import "core:math"
import "core:math/linalg"
import "core:time"

import "vendor:wgpu"

import "../check"
import "../cpu"
import "../../owgpu/gpu"
import "../render"

TRI_CHECK_MOST :: 20000
TRI_CHECK_IMAGE :: 2e-3  // a channel this far off counts as off
TRI_CHECK_OFF :: 1e-3    // the share that may be: a sample on a side is in for one, out for the other
TRI_CHECK_GRAD :: 2e-2   // a vertex's gradient, relative to it or to a hundredth of the largest
TRI_CHECK_GRADS :: 5e-3  // the share that may be
TRI_CHECK_DRAWN :: 2e-2  // of the pixels, drawn as a mesh by the GPU's rasteriser

@(private = "file")
tri_check_mesh :: proc(cloud: []cpu.Packed_Splat) -> (mesh: cpu.Tri_Mesh) {
	// a packed opacity of 1/255 is just what is culled under: in f32 to one side, in f64 to the other
	faintest := f32(math.ln(f64(1.5 / 253.5)))
	every := max(1, (len(cloud) + TRI_CHECK_MOST - 1) / TRI_CHECK_MOST)
	for i := 0; i < len(cloud); i += every {
		s := cpu.train_splat_from_packed(cloud[i])
		p := splat_32(s)
		axis := [3]int{0, 1, 2} // longest first
		for a in 0 ..< 2 do for b in a + 1 ..< 3 do if p.log_scale[axis[b]] > p.log_scale[axis[a]] do axis[a], axis[b] = axis[b], axis[a]
		q := quaternion(x = p.rot.x, y = p.rot.y, z = p.rot.z, w = p.rot.w)
		q = linalg.normalize(q)
		dir :: proc(q: quaternion128, axis: int, len: f32) -> [3]f32 {
			v: [3]f32
			v[axis] = len
			return linalg.quaternion128_mul_vector3(q, v)
		}
		grow := f32(3 * math.pow(f64(every), 1.0 / 3))
		u, v := dir(q, axis[0], grow * math.exp(p.log_scale[axis[0]])), dir(q, axis[1], grow * math.exp(p.log_scale[axis[1]]))
		k := u32(len(mesh.verts))
		n := len(mesh.index)
		for d, j in ([3][3]f32{u, -0.5 * u + v, -0.5 * u - v}) {
			c := p.colour
			c[j] = 1 - c[j]
			append(&mesh.verts, cpu.Tri_Vertex_32{pos = p.pos + d, logit = max(p.opacity_logit, faintest) + 0.4 * f32(j), colour = c})
			append(&mesh.m, cpu.Tri_Vertex_32{})
			append(&mesh.v, cpu.Tri_Vertex_32{})
		}
		append(&mesh.index, [3]u32{k, k + 1, k + 2})
		if n % 4 == 3 do append(&mesh.index, [3]u32{k, k - 2, k + 1})
	}
	return
}

tri_check :: proc(g: ^gpu.Device, cloud: []cpu.Packed_Splat, cams: []cpu.Project_Camera, names: []string) -> bool {
	if len(cloud) == 0 do return true
	if !g.has_float_atomics {
		check.headline("check tri      skipped: no f32 atomics on this adapter")
		return true
	}
	mesh := tri_check_mesh(cloud)
	defer cpu.tri_mesh_destroy(&mesh)
	cpu.tri_reach(&mesh)
	Case :: struct {
		cam:  int,
		ss:   u32,
		look: cpu.Tri_Look,
	}
	bg := [3]f64{0.1, 0.05, 0.2}
	all := true
	for c in ([]Case{{0, 1, {1, 0, 0.999, bg}}, {0, 2, {0.4, 0.1, 0.5, bg}}, {1, 1, {0.4, 0.3, 0.999, bg}}, {1, 1, {0.01, 0.9, 0.999, bg}}}) {
		same := tri_check_case(g, mesh, cams[c.cam], names[c.cam], c.ss, c.look) or_return
		all &&= same
	}
	return all
}

@(private = "file")
tri_check_case :: proc(g: ^gpu.Device, mesh: cpu.Tri_Mesh, cam: cpu.Project_Camera, name: string, ss: u32, look: cpu.Tri_Look) -> (same, ok: bool) {
	w, h := u32(cam.screen.x), u32(cam.screen.y)
	nt, nv := len(mesh.index), len(mesh.verts)
	// room past the mesh, so that what lies there would show
	st := tri_step_init(g, u32(nt + 77), u32(nv + 50), w, h, ss, u32(nt) * 64 + 1 << 20) or_return
	defer tri_step_destroy(&st)
	tri_upload(g, &st, mesh)
	SKY :: [3]f32{0.9, 0.2, 0.6}
	tri_set(g, &st, cam, look, sky = SKY)
	px := int(w * h)
	dl := make([][4]f32, px)
	defer delete(dl)
	for &d, i in dl {
		c := check_weight(i % int(w), i / int(w))
		d = {c.r, c.g, c.b, 1 if (i % int(w) / 8 + i / int(w) / 8) % 3 == 0 else 0}
	}
	wgpu.QueueWriteBuffer(g.queue, st.dl_dc, 0, raw_data(dl), uint(px * 16))
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	tri_encode(&st, enc, .Gradient)
	tri_encode(&st, enc, .Gradient) // from what a step leaves, not from cleared buffers
	gpu.submit_wait(g, enc)
	img, solid := make([][4]f32, px), make([][4]f32, px)
	defer delete(img)
	defer delete(solid)
	vg := make([]cpu.Tri_Vertex_32, nv)
	defer delete(vg)
	weight := make([]f32, nt)
	defer delete(weight)
	args, pairs: [4]u32
	gpu.read_rows(g, st.image, img) or_return
	gpu.read_rows(g, st.vgrads, vg) or_return
	gpu.read_rows(g, st.weight, weight) or_return
	gpu.read_rows(g, st.args, args[:]) or_return
	gpu.read_rows(g, st.pair_args, pairs[:]) or_return
	order := make([]u32, args[1])
	defer delete(order)
	gpu.read_rows(g, st.depth_sort.out_vals, order) or_return
	enc = wgpu.DeviceCreateCommandEncoder(g.device, nil)
	tri_encode(&st, enc, .Opaque)
	gpu.submit_wait(g, enc)
	gpu.read_rows(g, st.image, solid) or_return
	best := max(f64)
	for _ in 0 ..< 3 {
		enc = wgpu.DeviceCreateCommandEncoder(g.device, nil)
		tri_encode(&st, enc, .Gradient)
		t0 := time.tick_now()
		gpu.submit_wait(g, enc, true)
		best = min(best, time.duration_milliseconds(time.tick_since(t0)))
	}

	// the CPU's, at the samples
	big := cpu.tri_camera_scaled(cpu.tri_camera(cam), int(ss))
	verts := make([]cpu.Tri_Vertex, nv)
	defer delete(verts)
	for v, i in mesh.verts do verts[i] = cpu.tri_vertex_64(v)
	S := int(ss)
	dl64, dl_sky := make([][3]f64, big.w * big.h), make([][3]f64, big.w * big.h)
	defer delete(dl64)
	defer delete(dl_sky)
	for i in 0 ..< len(dl64) {
		c := dl[(i / big.w) / S * int(w) + (i % big.w) / S]
		(&dl64[i] if c.a == 0 else &dl_sky[i])^ = {f64(c.r), f64(c.g), f64(c.b)} / f64(S * S)
	}
	ref := cpu.tri_step(verts, mesh.index[:], big, look, dl64, order, context.temp_allocator)
	// the pixels of each background in turn, the others weighing nothing
	behind := look
	behind.background = {f64(SKY.r), f64(SKY.g), f64(SKY.b)}
	for r, i in cpu.tri_step(verts, mesh.index[:], big, behind, dl_sky, order, context.temp_allocator).grads {
		a, b := transmute([7]f64)ref.grads[i], transmute([7]f64)r
		ref.grads[i] = transmute(cpu.Tri_Vertex)(a + b)
	}
	visible, culls := 0, 0
	for t in ref.tris do visible += int(t.visible)
	seen := make([]bool, nt)
	defer delete(seen)
	for i in order do seen[i] = true
	for t, i in ref.tris do if t.visible != seen[i] do culls += 1
	compare :: proc(got: [][4]f32, want: [][3]f64, w, S: int) -> (off: int, worst: f64) {
		for p, i in got {
			m: [3]f64
			for y in 0 ..< S do for x in 0 ..< S do m += want[((i / w) * S + y) * w * S + (i % w) * S + x]
			m /= f64(S * S)
			for c in 0 ..< 3 {
				d := abs(f64(p[c]) - m[c])
				worst = max(worst, d)
				if d > TRI_CHECK_IMAGE do off += 1
			}
		}
		return
	}
	off, worst := compare(img, ref.image, int(w), S)
	solid_off, solid_worst := compare(solid, cpu.tri_opaque(ref.tris, order, big.w, big.h, look.background, context.temp_allocator), int(w), S)
	w_off := 0
	for x, i in ref.weight do if abs(f64(weight[i]) - x) > TRI_CHECK_IMAGE do w_off += 1

	hw_off, hw_worst := 0, 0.0
	if S == 1 do hw_off, hw_worst = tri_check_drawn(g, mesh, cam, ref.tris, order, big, context.temp_allocator) or_return

	// the gradients, position, opacity and colour apart
	KINDS := [3][2]int{{0, 3}, {3, 4}, {4, 7}}
	largest, diff2, ref2: [3]f64
	for r in ref.grads do for kd, k in KINDS do for j in kd[0] ..< kd[1] do largest[k] = max(largest[k], abs((transmute([7]f64)r)[j]))
	bad, moved := 0, 0
	for r, i in ref.grads {
		a, b := transmute([8]f32)vg[i], transmute([7]f64)r
		if b == {} && a == {} do continue
		moved += 1
		is_bad := false
		for kd, k in KINDS do for j in kd[0] ..< kd[1] {
			d := abs(f64(a[j]) - b[j])
			diff2[k] += d * d
			ref2[k] += b[j] * b[j]
			if d > TRI_CHECK_GRAD * max(abs(b[j]), 1e-2 * largest[k]) do is_bad = true
		}
		bad += int(is_bad)
	}
	l2: f64
	for k in 0 ..< 3 do l2 = max(l2, math.sqrt(diff2[k] / max(ref2[k], 1e-300)))

	// Adam's first step, from the GPU's own gradients
	adam_worst := tri_check_adam(g, &st, mesh, verts, vg) or_return

	same = culls * 1000 <= nt && pairs[2] <= st.capacity && f64(off) <= TRI_CHECK_OFF * f64(3 * px) && f64(solid_off) <= TRI_CHECK_OFF * f64(3 * px) && f64(hw_off) <= TRI_CHECK_DRAWN * f64(px) &&
		w_off * 200 <= nt && f64(bad) <= TRI_CHECK_GRADS * f64(max(moved, 1)) && moved > 0 && adam_worst <= 1
	check.headline(
		"check tri      %-8s %s  |  sigma %.2f, floor %.1f, %dx%d samples: %d triangles, %d visible (%d culled otherwise), %d pairs  |  image off %.3f%% (worst %.0e), opaque %.3f%% (%.0e)%s  |  weights off %d  |  gradients of %d vertices: %.3f%% off, L2 %.0e  |  adam %.2f of allowed  |  %.0f ms",
		name, "ok" if same else "MISMATCH", look.sigma, look.floor, ss, ss, nt, args[1], culls, pairs[2], 100 * f64(off) / f64(3 * px), worst, 100 * f64(solid_off) / f64(3 * px), solid_worst,
		fmt.tprintf(", drawn as a mesh %.3f%% (%.0e)", 100 * f64(hw_off) / f64(px), hw_worst) if S == 1 else "",
		w_off, moved, 100 * f64(bad) / f64(max(moved, 1)), l2, adam_worst, best,
	)
	return same, true
}

// The viewer's draw (render/mesh.odin) of what cpu.tri_opaque draws: the pixels
// further off than its 8 bits. Its rasteriser puts corners on a grid of a 256th
// of a pixel, so where a side passes that near a pixel's middle they differ.
@(private = "file")
tri_check_drawn :: proc(g: ^gpu.Device, mesh: cpu.Tri_Mesh, cam: cpu.Project_Camera, tris: []cpu.Tri_Screen, order: []u32, big: cpu.Tri_Camera, allocator := context.allocator) -> (off: int, worst: f64, ok: bool) {
	verts := make([]cpu.Mesh_Vertex, len(mesh.verts), allocator)
	for &v, i in verts {
		c := mesh.verts[i].colour
		v = {mesh.verts[i].pos, {u8(clamp(c.r, 0, 1) * 255 + 0.5), u8(clamp(c.g, 0, 1) * 255 + 0.5), u8(clamp(c.b, 0, 1) * 255 + 0.5), 255}}
	}
	index := make([dynamic][3]u32, allocator)
	for t, i in tris do if t.visible do append(&index, mesh.index[i])
	vp := cam.proj * cam.view
	uniforms := wgpu.DeviceCreateBuffer(g.device, &{label = "mesh check", usage = {.Uniform, .CopyDst}, size = size_of(vp)})
	defer gpu.release_buffer(uniforms)
	wgpu.QueueWriteBuffer(g.queue, uniforms, 0, &vp, size_of(vp))
	m := render.mesh_init(g, verts, index[:], uniforms, 1) or_return
	defer render.mesh_destroy(&m)
	w, h := u32(big.w), u32(big.h)
	picture := wgpu.DeviceCreateTexture(g.device, &{
		label = "mesh check", usage = {.RenderAttachment, .CopySrc}, dimension = ._2D, size = {w, h, 1}, format = g.config.format, mipLevelCount = 1, sampleCount = 1,
	})
	defer wgpu.TextureRelease(picture)
	view := wgpu.TextureCreateView(picture, nil)
	defer wgpu.TextureViewRelease(view)
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	render.mesh_encode(g, &m, enc, view, w, h)
	gpu.submit_wait(g, enc)
	got := gpu.read_texture(g, picture, w, h, allocator) or_return
	bg := render.BACKGROUND
	for want, i in cpu.tri_opaque(tris, order, big.w, big.h, {f64(bg.r), f64(bg.g), f64(bg.b)} / 255, allocator) {
		d: f64
		for c in 0 ..< 3 do d = max(d, abs(f64(got[i][c]) / 255 - want[c]))
		worst = max(worst, d)
		off += int(d > 1.6 / 255)
	}
	return off, worst, true
}

// The worst of a parameter's change against cpu.tri_adam's, over what f32 allows.
@(private = "file")
tri_check_adam :: proc(g: ^gpu.Device, st: ^Tri_Step, mesh: cpu.Tri_Mesh, verts: []cpu.Tri_Vertex, vg: []cpu.Tri_Vertex_32) -> (worst: f64, ok: bool) {
	lr := [3]f64{0.05, 0.03, 0.002}
	target := make([][4]f32, int(st.w * st.h))
	defer delete(target)
	for &p, i in target do p = {f32(i % 7) / 7, 0.5, f32(i % 11) / 11, 1}
	wgpu.QueueWriteBuffer(g.queue, st.fit.target, 0, raw_data(target), uint(len(target) * 16))
	tri_set_adam(g, st, lr[0], lr[1], lr[2])
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	tri_encode(st, enc, .Train)
	gpu.submit_wait(g, enc)
	n := len(verts)
	after := make([]cpu.Tri_Vertex_32, n)
	defer delete(after)
	gpu.read_rows(g, st.vgrads, vg) or_return
	gpu.read_rows(g, st.verts, after) or_return
	loss: [4]f32
	gpu.read_rows(g, st.fit.loss_out, loss[:]) or_return
	if !(loss[0] > 0) {
		fmt.eprintln("check tri: no loss")
		return 0, false
	}
	want, m, v, gr := make([]cpu.Tri_Vertex, n), make([]cpu.Tri_Vertex, n), make([]cpu.Tri_Vertex, n), make([]cpu.Tri_Vertex, n)
	defer delete(want)
	defer delete(m)
	defer delete(v)
	defer delete(gr)
	copy(want, verts)
	for x, i in vg do gr[i] = cpu.tri_vertex_64(x)
	reach := make([]f64, n)
	defer delete(reach)
	for x, i in mesh.verts do reach[i] = f64(x.reach)
	turns := make([]int, n)
	defer delete(turns)
	cpu.tri_adam(want, m, v, gr, reach, turns, lr[0], lr[1], lr[2])
	for x, i in after {
		a, b, was := transmute([7]f64)cpu.tri_vertex_64(x), transmute([7]f64)want[i], transmute([7]f64)verts[i]
		gi := transmute([7]f64)gr[i]
		if turns[i] == 0 && a != was do worst = max(worst, 1e9) // one not in the picture moved
		for j in 0 ..< 7 {
			if abs(gi[j]) < 1e-18 do continue // g² under f32's smallest
			r := lr[0] * reach[i] if j < 3 else lr[1] if j == 3 else lr[2]
			worst = max(worst, abs(a[j] - b[j]) / (1e-3 * r + 2.4e-7 * abs(was[j])))
		}
	}
	return worst, true
}
