package cpu

import "core:math"
import "core:testing"

// A wall across the view, leaning, 5 m off in the middle. The mesh lacks a
// square of it: in one picture it shows the ground there, in another a second
// wall 2 m behind. Both are closed, on the wall, in its colour, once.
@(test)
tri_fill_closes_holes :: proc(t: ^testing.T) {
	W, H :: 64, 48
	cam := Tri_Camera{view = 1, fx = 600, fy = 600, cx = 32, cy = 24, near = 0.1, far = 100}
	wall :: proc(x: int) -> f64 {return 5 + 0.01 * (f64(x) + 0.5 - 32)}
	splats, drawn := make([][4]f32, W * H), make([][4]f32, W * H)
	rgb := make([]u8, 3 * W * H)
	defer delete(splats)
	defer delete(drawn)
	defer delete(rgb)
	for behind in ([]f64{0, 7}) {
		for &c in rgb do c = 51
		for y in 0 ..< H do for x in 0 ..< W {
			z := wall(x)
			splats[y * W + x] = {f32(z - 0.05), f32(z), f32(z + 0.05), 0.01}
			hole := x >= 20 && x < 40 && y >= 10 && y < 30
			d := 1 / z if !hole else (1 / behind if behind > 0 else 0)
			drawn[y * W + x] = {f32(d), 0.9, 0.9, 0.9}
		}
		mesh: Tri_Mesh
		filled: Tri_Filled
		defer tri_mesh_destroy(&mesh)
		defer delete(filled)
		st := tri_fill(&mesh, &filled, 1, cam, W, H, splats, drawn, rgb)
		testing.expectf(t, st.solid == W * H && st.open == 400 && st.tris == 200, "%v", st)
		area: f64
		for v in mesh.verts {
			x := f64(v.pos.x) / -f64(v.pos.z) * 600 + 32
			testing.expectf(t, math.abs(-f64(v.pos.z) / (1 + TRI_FILL_DEEPER * 2.0 / 600) - (5 + 0.01 * (x - 32))) < 1e-3 && v.colour == {0.2, 0.2, 0.2}, "%v", v)
			testing.expectf(t, x > 19.99 && x < 40.01, "%v", v)
		}
		for tri in mesh.index {
			p: [3][2]f64
			for c, k in tri {
				q := mesh.verts[c].pos
				p[k] = {f64(q.x), f64(q.y)} / -f64(q.z) * 600
			}
			area += math.abs((p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[1].y - p[0].y) * (p[2].x - p[0].x)) / 2
		}
		testing.expectf(t, math.abs(area - 400) < 0.01, "%.3f pixels covered", area)
		testing.expect(t, len(mesh.verts) == 11 * 11 && len(mesh.m) == len(mesh.verts) && len(mesh.v) == len(mesh.verts))
		// the next picture still sees the mesh as it was: nothing twice
		st = tri_fill(&mesh, &filled, 2, cam, W, H, splats, drawn, rgb)
		testing.expectf(t, st.open == 400 && st.tris == 0, "%v", st)
	}
	// judged by others: what lies on what two photos show stays, not what hides it
	// there, nor what no photo has
	for how in ([]string{"stays", "hides", "alone", "spoils"}) {
		mesh: Tri_Mesh
		filled: Tri_Filled
		defer tri_mesh_destroy(&mesh)
		defer delete(filled)
		for &d in drawn do d = {0.2, 0.2, 0.2, 0.2}
		for y in 20 ..< 24 do for x in 20 ..< 24 do drawn[y * W + x] = 0
		put := tri_fill(&mesh, &filled, 1, cam, W, H, splats, drawn, rgb)
		testing.expect(t, put.tris > 0)
		if how == "hides" do for &s in splats do s.xyz *= 1.5
		if how == "spoils" do for &c in rgb do c = 200 // the others show another colour, & the mesh has it
		if how == "spoils" do for &d in drawn do d = {1.0 / 5.6, 0.784, 0.784, 0.784}
		n := tri_near(cam, W, H, splats, drawn, rgb)
		defer delete(n.px)
		if how == "hides" do for &s in splats do s.xyz /= 1.5
		why := tri_fill_judge(&mesh, 0, {n, n, n}, 1 if how == "alone" else 3)
		want := Tri_Judged{}
		switch how {
		case "alone", "hides": want.unsure = put.tris // the one that hides lies so far before the rest that no photo has it there either
		case "spoils":         want.no_good = put.tris
		}
		testing.expectf(t, why == want && len(mesh.index) == (put.tris if how == "stays" else 0), "%s: %v of %d", how, why, put.tris)
	}
	for &c in rgb do c = 51
	// what is behind & looks right may be right: haze before a wall is not the wall
	{
		for &d in drawn do d = {1.0 / 7, 0.2, 0.2, 0.2}
		mesh: Tri_Mesh
		filled: Tri_Filled
		defer tri_mesh_destroy(&mesh)
		st := tri_fill(&mesh, &filled, 1, cam, W, H, splats, drawn, rgb)
		testing.expectf(t, st.open == 0 && st.tris == 0, "%v", st)
	}
	// closing: another colour behind is let be, the ground is not
	{
		for &d in drawn do d = {1.0 / 7, 0.9, 0.9, 0.9}
		mesh: Tri_Mesh
		filled: Tri_Filled
		defer tri_mesh_destroy(&mesh)
		defer delete(filled)
		st := tri_fill(&mesh, &filled, 1, cam, W, H, splats, drawn, rgb, closing = true)
		testing.expectf(t, st.open == 0 && st.tris == 0, "%v", st)
		for &d in drawn do d = {0.2, 0.2, 0.2, 0.2}
		for y in 20 ..< 24 do for x in 20 ..< 24 do drawn[y * W + x] = 0
		st = tri_fill(&mesh, &filled, 1, cam, W, H, splats, drawn, rgb, closing = true)
		testing.expectf(t, st.open == 16 && st.tris == 8, "%v", st)
		// it does great good in one view, a little harm in another: that is one too many
		good := tri_near(cam, W, H, splats, drawn, rgb)
		defer delete(good.px)
		for &d in drawn do d = {1.0 / 5.6, 0.22, 0.22, 0.22}
		for &c in rgb do c = 56
		bad := tri_near(cam, W, H, splats, drawn, rgb)
		defer delete(bad.px)
		for &c in rgb do c = 51
		why := tri_fill_judge(&mesh, 0, {good}, 1, closing = true)
		testing.expectf(t, why == {} && len(mesh.index) == 8, "%v", why) // one photo is enough
		why = tri_fill_judge(&mesh, 0, {good, good, good, good, bad}, 5, closing = true)
		testing.expectf(t, why == {} && len(mesh.index) == 8, "%v", why)
		why = tri_fill_judge(&mesh, 0, {good, bad}, 2)
		testing.expectf(t, why == {} && len(mesh.index) == 8, "%v", why) // while there is training to come
		why = tri_fill_judge(&mesh, 0, {good, bad}, 2, closing = true)
		testing.expectf(t, why == {no_good = 8} && len(mesh.index) == 0, "%v", why)
	}
	// fog has no place to put one, nor has what the splats let light through
	for &s, k in splats do s = {3, 5, 7, 0.01} if k % 2 == 0 else {5, 5, 5, 0.5}
	mesh: Tri_Mesh
	filled: Tri_Filled
	defer tri_mesh_destroy(&mesh)
	st := tri_fill(&mesh, &filled, 1, cam, W, H, splats, drawn, rgb)
	testing.expectf(t, st.solid == 0 && st.tris == 0 && st.thick == 0, "%v", st)
	for &d in drawn do d = 0 // the ground: now the fog is counted, not what light goes through
	st = tri_fill(&mesh, &filled, 1, cam, W, H, splats, drawn, rgb)
	testing.expectf(t, st.thick == W * H / 2 && st.tris == 0, "%v", st)
}
