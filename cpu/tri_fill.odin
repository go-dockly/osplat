package cpu

import "core:math"
import "core:math/linalg"

// Holes in a mesh made from splats, closed.
//
// Once the mesh is solid nothing grows, & a vertex moves by a hundredth of what
// it did: what is open then stays open. But the splats know where the surface
// is. One view at a time: where they are solid & the mesh shows the ground, or
// something well behind, two triangles go on each cell of pixels, at the splats'
// depth, in the picture's colours. A hole with another layer behind it costs
// little loss, or none from where the photos were taken; its depth tells it.
//
// The triangles' sides are still soft then, & as they harden more opens. So once
// again when training is over (`closing`): only where one sees through, for now
// nothing trains the colours of what is put there, & before a surface that the
// mesh does have it only spoils it.

TRI_FILL_UNTIL :: 25000 // of TRI_STEPS: at each refine from when all is solid to here; what is put there still needs its colours trained
TRI_FILL_SOLID :: 0.1  // the light a pixel of the splats lets through at most, to be a surface
TRI_FILL_THICK :: 0.1  // of its depth: from where a tenth of the light is stopped to where nine are. Thicker is fog, & has no place to put a triangle
TRI_FILL_BEHIND :: 0.05 // of its depth: so much behind the splats' far side the mesh is not that surface
TRI_FILL_WRONG_COLOUR :: 0.1 // & so far off in a channel; if it is not, the splats have haze there & the mesh may well be right
TRI_FILL_STEEP :: 3.0  // of a cell's width: one whose corners differ by more in depth goes over an edge
TRI_FILL_GROUND :: 0.25 // the squared error of a pixel that shows the ground, whatever colour that has
TRI_FILL_DEEPER :: 1.5 // cells' widths behind the splats' surface: what is there of the mesh round the hole stays in front
TRI_FILL_SURE :: 2     // photos that must have the splats' surface there, within TRI_FILL_FRONT. A blob before a camera where no photo was taken is solid too
TRI_FILL_FRONT :: 0.03 // of the depth: so much before the splats' surface a triangle hides it
TRI_FILL_WRONG :: 0.1  // of the views that show the place, the most in which it may
TRI_CLOSE_SURE :: 1    // the same once training is over (`closing`)
TRI_CLOSE_WORSE :: 0.25 // & then the most views that come out worse with it, for each that comes out better
TRI_FILL_CELL :: 240   // cells to a picture's width, of at least 2 pixels
TRI_FILL_LEAST :: 0.25 // of a cell's pixels

// What was filled, so that the next view that sees the hole leaves it alone: a
// box of about a cell, its size by powers of two, & the view.
Tri_Filled :: map[[4]i32]int

Tri_Fill_Stats :: struct {
	solid, open: int, // pixels
	thick:       int, // that let no light through either, but too thick for a surface (TRI_FILL_THICK), & the mesh shows the ground: not tried
	tris:        int,
}

// Triangles that went, by the first that applies.
Tri_Judged :: struct {
	unsure:  int, // fewer photos show a surface there than must (TRI_FILL_SURE, TRI_CLOSE_SURE)
	hides:   int, // what the splats show, from elsewhere
	no_good: int, // the pictures would be further off
}

@(private = "file")
box :: proc(p: [3]f64, level: int) -> [4]i32 {
	s := math.pow(2, f64(level))
	return {i32(math.floor(p.x / s)), i32(math.floor(p.y / s)), i32(math.floor(p.z / s)), i32(level)}
}

@(private = "file")
solid :: proc(s: [4]f32) -> bool {
	return s.a < TRI_FILL_SOLID && s.x > 0 && s.z > 0 && s.z - s.x < TRI_FILL_THICK * s.y
}

// Solid in the splats, & not there in the mesh.
@(private = "file")
open :: proc(s, d: [4]f32, rgb: []u8, k: int, closing: bool) -> bool {
	if !solid(s) do return false
	if d.x * s.z < 0.5 do return true
	if closing do return false
	if d.x * s.z >= 1 - TRI_FILL_BEHIND do return false
	for c in 0 ..< 3 do if abs(d[c + 1] - f32(rgb[3 * k + c]) / 255) > TRI_FILL_WRONG_COLOUR do return true
	return false
}

// splats: per pixel the depth where a tenth, a half & nine tenths of the light
// are stopped (0: nowhere) & what goes through. drawn: 1 / the mesh's depth, 0
// where it has none, & its colour. view: any number, another for each view.
tri_fill :: proc(mesh: ^Tri_Mesh, filled: ^Tri_Filled, view: int, cam: Tri_Camera, w, h: int, splats, drawn: [][4]f32, rgb: []u8, closing := false) -> (st: Tri_Fill_Stats) {
	cell := max(2, w / TRI_FILL_CELL)
	nx, ny := w / cell, h / cell
	corners := make([]i32, (nx + 1) * (ny + 1)) // the vertex there + 1
	defer delete(corners)
	for s, k in splats {
		st.solid += int(solid(s))
		st.thick += int(s.a < TRI_FILL_SOLID && !solid(s) && drawn[k].x == 0)
		st.open += int(open(s, drawn[k], rgb, k, closing))
	}
	if st.open == 0 do return
	R := matrix[3, 3]f64{
		cam.view[0, 0], cam.view[0, 1], cam.view[0, 2],
		cam.view[1, 0], cam.view[1, 1], cam.view[1, 2],
		cam.view[2, 0], cam.view[2, 1], cam.view[2, 2],
	}
	back := linalg.transpose(R)
	at := [3]f64{cam.view[0, 3], cam.view[1, 3], cam.view[2, 3]}
	// the mean of the four pixels that meet there; 0 if an edge runs between them
	depth_at :: proc(splats: [][4]f32, w, h, x, y: int, steep: f64) -> (z: f64) {
		n := 0
		lo, hi := math.F64_MAX, 0.0
		for py in max(y - 1, 0) ..= min(y, h - 1) do for px in max(x - 1, 0) ..= min(x, w - 1) {
			if s := splats[py * w + px]; solid(s) {
				z += f64(s.y)
				lo, hi = min(lo, f64(s.y)), max(hi, f64(s.y))
				n += 1
			}
		}
		return z / f64(n) if n > 0 && hi - lo <= steep * lo else 0
	}
	steep := TRI_FILL_STEEP * f64(cell) / cam.fx
	for cy in 0 ..< ny do for cx in 0 ..< nx {
		n := 0
		for y in cy * cell ..< (cy + 1) * cell do for x in cx * cell ..< (cx + 1) * cell do n += int(open(splats[y * w + x], drawn[y * w + x], rgb, y * w + x, closing))
		if f64(n) < TRI_FILL_LEAST * f64(cell * cell) do continue
		z: [4]f64
		p: [4][3]f64
		lo, hi := math.F64_MAX, 0.0
		for k in 0 ..< 4 {
			x, y := (cx + (k & 1)) * cell, (cy + (k >> 1)) * cell
			z[k] = depth_at(splats, w, h, x, y, steep)
			lo, hi = min(lo, z[k]), max(hi, z[k])
			deep := z[k] * (1 + TRI_FILL_DEEPER * f64(cell) / cam.fx)
			p[k] = back * ([3]f64{(f64(x) - cam.cx) / cam.fx * deep, -(f64(y) - cam.cy) / cam.fy * deep, -deep} - at)
		}
		if lo <= 0 || hi - lo > steep * lo do continue
		middle := (p[0] + p[1] + p[2] + p[3]) / 4
		level := int(math.ceil(math.log2(f64(cell) * lo / cam.fx)))
		taken := false
		for l in level - 1 ..= level + 2 do if by, has := filled[box(middle, l)]; has && by != view do taken = true
		if taken do continue
		filled[box(middle, level)] = view
		v: [4]u32
		for k in 0 ..< 4 {
			gx, gy := cx + (k & 1), cy + (k >> 1)
			c := &corners[gy * (nx + 1) + gx]
			if c^ == 0 {
				i := min(gy * cell, h - 1) * w + min(gx * cell, w - 1)
				colour := [3]f32{f32(rgb[3 * i]), f32(rgb[3 * i + 1]), f32(rgb[3 * i + 2])} / 255
				append(&mesh.verts, Tri_Vertex_32{pos = {f32(p[k].x), f32(p[k].y), f32(p[k].z)}, logit = 4, colour = colour})
				append(&mesh.m, Tri_Vertex_32{})
				append(&mesh.v, Tri_Vertex_32{})
				c^ = i32(len(mesh.verts))
			}
			v[k] = u32(c^ - 1)
		}
		append(&mesh.index, [3]u32{v[0], v[2], v[1]}, [3]u32{v[1], v[2], v[3]})
		st.tris += 2
	}
	return
}

// What is kept of a view to judge the others' triangles by, in squares of pixels.
Tri_Near :: struct {
	cam:        Tri_Camera,
	side, w, h: int, // of a square in pixels; squares
	px:         []Tri_Near_Px,
}

Tri_Near_Px :: struct {
	z:      f16,   // where the splats stop half the light, the nearest; 0 unless all of the square is solid
	mesh:   f16,   // 1 / the depth of what the mesh has there, the mean
	err:    f16,   // the mesh's squared error against the picture, a channel's mean
	rest:   f16,   // what one colour, the mean, would leave
	colour: [4]u8, // the picture's mean
}

tri_near :: proc(cam: Tri_Camera, w, h: int, splats, drawn: [][4]f32, rgb: []u8) -> (n: Tri_Near) {
	side := max(4, w / TRI_FILL_CELL)
	n = {cam, side, w / side, h / side, make([]Tri_Near_Px, (w / side) * (h / side))}
	for y in 0 ..< n.h do for x in 0 ..< n.w {
		lo := max(f32)
		mesh, err: f32
		sum, sum2: [3]f32
		for py in 0 ..< side do for px in 0 ..< side {
			k := (y * side + py) * w + x * side + px
			s, d := splats[k], drawn[k]
			lo = min(lo, s.y if s.a < TRI_FILL_SOLID && s.z > 0 else 0)
			c := [3]f32{f32(rgb[3 * k]), f32(rgb[3 * k + 1]), f32(rgb[3 * k + 2])} / 255
			sum += c
			sum2 += c * c
			mesh += d.x
			off := d.yzw - c
			err += TRI_FILL_GROUND if d.x == 0 else (off.x * off.x + off.y * off.y + off.z * off.z) / 3
		}
		if lo <= 0 do continue
		m := 1 / f32(side * side)
		mean := sum * m
		rest := sum2 * m - mean * mean
		n.px[y * n.w + x] = {f16(lo), f16(mesh * m), f16(err * m), f16((rest.x + rest.y + rest.z) / 3), {u8(mean.x * 255 + 0.5), u8(mean.y * 255 + 0.5), u8(mean.z * 255 + 0.5), 0}}
	}
	return
}

// Of the triangles from `first` on, two to a cell as tri_fill puts them, those
// go that hide in other views what the splats show there, those on nothing that
// the photos, the first of the views, show, & those that leave the pictures in
// which they would be seen further off, all together, than they are. closing: one
// photo is enough, but hardly a view may come out worse: a hole's error is so
// great that all together it would excuse many.
tri_fill_judge :: proc(mesh: ^Tri_Mesh, first: int, views: []Tri_Near, photos: int, closing := false) -> (st: Tri_Judged) {
	need := TRI_CLOSE_SURE if closing else TRI_FILL_SURE
	k := first
	for i := first; i + 1 < len(mesh.index); i += 2 {
		a, b := mesh.index[i], mesh.index[i + 1]
		corners := [4]Tri_Vertex_32{mesh.verts[a[0]], mesh.verts[a[1]], mesh.verts[a[2]], mesh.verts[b[2]]}
		p := (corners[0].pos + corners[1].pos + corners[2].pos + corners[3].pos) / 4
		colour := (corners[0].colour + corners[1].colour + corners[2].colour + corners[3].colour) / 4
		shown, hides, sure := 0, 0, 0
		better, worse := 0, 0
		gain: f64
		for &v, j in views {
			q := v.cam.view * [4]f64{f64(p.x), f64(p.y), f64(p.z), 1}
			z := -q.z
			if z <= v.cam.near do continue
			x := int(math.floor((v.cam.cx + v.cam.fx * q.x / z) / f64(v.side)))
			y := int(math.floor((v.cam.cy - v.cam.fy * q.y / z) / f64(v.side)))
			if x < 0 || y < 0 || x >= v.w || y >= v.h do continue
			s := v.px[y * v.w + x]
			at := f64(s.z)
			if at <= 0 do continue
			shown += 1
			hides += int(z < (1 - TRI_FILL_FRONT) * at)
			sure += int(j < photos && abs(z - at) < TRI_FILL_FRONT * at)
			if z * f64(s.mesh) < 0.995 { // before what the mesh has there: it would be seen
				off := colour - {f32(s.colour.r), f32(s.colour.g), f32(s.colour.b)} / 255
				by := f64(s.err) - f64(s.rest) - f64(off.x * off.x + off.y * off.y + off.z * off.z) / 3
				gain += by
				better += int(by > 0)
				worse += int(by < 0)
			}
		}
		switch {
		case sure < need:                              st.unsure += 2; continue
		case f64(hides) > TRI_FILL_WRONG * f64(shown): st.hides += 2; continue
		case gain <= 0, closing && f64(worse) > TRI_CLOSE_WORSE * f64(better): st.no_good += 2; continue
		}
		mesh.index[k], mesh.index[k + 1] = a, b
		k += 2
	}
	resize(&mesh.index, k)
	return
}
