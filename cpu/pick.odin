package cpu

// Click to remove, the part that needs no window: what a click hits, what
// hangs together with it, and the marks a splat gets. The window's side is
// viewer/eraser.odin; the project pass (render/project.odin) drops what is
// marked deleted and lights up what is selected.
//
// The marks are a byte a splat, beside the splats, and not in Packed_Splat's
// padding: a selection changes splats all over the array, and sending 8 MB
// again after a click is nothing where 270 MB is not.

import "core:math"
import "core:slice"

Mark :: enum u8 {
	Selected,
	Deleted,
	Before, // was selected before the last click: what its sliders start from again
}
Marks :: bit_set[Mark; u8]

// How a selected splat is drawn: most of the way to magenta, which no house
// or garden is, and less faint, or haze would not show it.
LIT := [4]f32{1, 0.1, 0.75, 1}
LIT_MIX := [4]f32{0.75, 0.75, 0.75, 0.3}

lit :: proc(rgba: u32) -> u32 {
	out: u32
	for c in 0 ..< 4 {
		v := f32(rgba >> u32(8 * c) & 255) / 255
		out |= u32(to_u8(v + (LIT[c] - v) * LIT_MIX[c])) << u32(8 * c)
	}
	return out
}

// Not on screen, whatever the camera: nothing unseen is ever selected or deleted.
hidden :: proc(p: Packed_Splat, m: Marks, cut: Cut, clean: Clean) -> bool {
	return .Deleted in m || !inside_cut_splat(cut, p) || clean_drops(clean, p)
}

// A splat's longest axis as its f16's bits, which order as the numbers do
// (none is negative): turning 8 million halves into floats is most of a click.
@(private = "file")
longest_bits :: #force_inline proc(p: Packed_Splat) -> u16 {
	return max(transmute(u16)p.scale[0], transmute(u16)p.scale[1], transmute(u16)p.scale[2])
}

// ---- what a click hits

Pick_Hit :: struct {
	index: int,
	depth: f32, // metres before the camera
	share: f32, // of the pixel's colour, 0 to 1
}

// The splats drawn at a pixel (from the top left), near to far, with the
// share of its colour each gives: the raster's sum for that one pixel.
pick_at :: proc(splats: []Packed_Splat, marks: []Marks, cam: Project_Camera, px: [2]f32, allocator := context.temp_allocator) -> []Pick_Hit {
	hits := make([dynamic]Pick_Hit, allocator)
	v, half := cam.view, cam.screen * 0.5
	fx, fy := cam.proj[0, 0] * half.x, cam.proj[1, 1] * half.y
	at := [2]f32{px.x - half.x, half.y - px.y} // from the middle, y up
	SMALL :: 0.1 // metres; nearly all are smaller
	small := transmute(u16)f16(SMALL)
	for p, i in splats {
		// most are far from the pixel: a circle round the splat says so
		// before anything dear. 3.34 sigma is where opacity 1 falls under 1/255
		z := -(v[2, 0] * p.pos.x + v[2, 1] * p.pos.y + v[2, 2] * p.pos.z + v[2, 3])
		if z <= cam.near do continue
		x := v[0, 0] * p.pos.x + v[0, 1] * p.pos.y + v[0, 2] * p.pos.z + v[0, 3]
		y := v[1, 0] * p.pos.x + v[1, 1] * p.pos.y + v[1, 2] * p.pos.z + v[1, 3]
		d: [2]f32
		j: f32 // the Jacobian's size, squared
		if cam.ortho {
			d = {(x + cam.proj[0, 3] / cam.proj[0, 0]) * fx, (y + cam.proj[1, 3] / cam.proj[1, 1]) * fy} - at
			j = fx * fx + fy * fy
		} else {
			tx, ty := x / z, y / z
			d = {tx * fx, ty * fy} - at
			j = (fx * fx * (1 + tx * tx) + fy * fy * (1 + ty * ty)) / (z * z)
		}
		off, longest := (d.x * d.x + d.y * d.y) / (3.34 * 3.34) - 0.3, longest_bits(p)
		if off > j * SMALL * SMALL && longest <= small do continue
		s := f32(transmute(f16)longest)
		if off > j * s * s do continue
		if marks != nil && .Deleted in marks[i] do continue
		q, cull := project_splat(p, cam)
		if cull != .Visible do continue
		d = at - q.ndc * half
		if max(abs(d.x), abs(d.y)) > q.radius do continue
		a := f32(p.rgba >> 24) / 255 * math.exp(-0.5 * (q.conic[0] * d.x * d.x + q.conic[2] * d.y * d.y) - q.conic[1] * d.x * d.y)
		if a < 1.0 / 255 do continue
		append(&hits, Pick_Hit{i, z, a})
	}
	slice.sort_by(hits[:], proc(a, b: Pick_Hit) -> bool {return a.depth < b.depth if a.depth != b.depth else a.index < b.index})
	through: f32 = 1
	n := 0
	for &h in hits {
		if through < 1e-3 do break
		a := h.share
		h.share = through * a
		through *= 1 - a
		n += 1
	}
	return hits[:n]
}

Pick_From :: enum {
	All,
	Selected,   // Alt: only what is selected can be taken away
	Unselected, // Shift, and a second click: only what is not can be added
}

// The one that gives the pixel most. Haze before a wall loses that way, so a
// second click asks again with `before`: only what is nearer than that.
pick_strongest :: proc(hits: []Pick_Hit, marks: []Marks, from: Pick_From, before := max(f32)) -> (hit: Pick_Hit, ok: bool) {
	for h in hits {
		if h.depth >= before do break
		sel := .Selected in marks[h.index]
		if from == .Selected && !sel || from == .Unselected && sel do continue
		if h.share > hit.share do hit, ok = h, true
	}
	return
}

// ---- what hangs together with it

GROW_CELLS :: 16 // the reach is cut into this many cells

Grown :: struct {
	list:    []u32, // the splats, the seed among them
	stopped: bool,  // at `most`: more than a floater has
	edge:    bool,  // it came to the reach: there may be more of it
}

// How unlike two base colours are: 0 the same, 1 black and white.
colour_distance :: proc(a, b: u32) -> f32 {
	sum: f32
	for c in ([3]u32{0, 8, 16}) {
		d := f32(i32(a >> c & 255) - i32(b >> c & 255))
		sum += d * d
	}
	return math.sqrt(sum / 3) / 255
}

// From the seed on to neighbours of about its colour (colour_distance to the
// seed's, not to the neighbour's, or a slow change of shade would lead
// anywhere), up to `far` metres away. Neighbours are cells, a sixteenth of
// the reach wide, that touch over faces, edges or corners; a splat fills
// every cell it lies across, since a streak's neighbours are nowhere near
// its middle. The nearest cells come first, so what stops at `most` splats
// is what lies round the click.
grow :: proc(splats: []Packed_Splat, marks: []Marks, cut: Cut, clean: Clean, seed: int, unlike, far: f32, most: int, allocator := context.allocator) -> (g: Grown) {
	N :: 2 * GROW_CELLS + 1
	Cell :: struct {
		count: i32,
		full:  bool, // something of the colour lies in it
		seen:  bool,
	}
	cells := make([]Cell, N * N * N, context.temp_allocator)
	Like :: struct {
		index: u32,
		cell:  u16,
	}
	like := make([dynamic]Like)
	defer delete(like)
	from := splats[seed]
	limits := clean_active(clean) || cut.kind != .None
	size := far / (GROW_CELLS + 0.5) // the seed is in the middle of the middle cell
	within := transmute(u16)f16(size / 3)
	cell_of :: #force_inline proc(d: Vec3, size: f32) -> (c: int, ok: bool) {
		k: [3]int
		for a in 0 ..< 3 {
			k[a] = int(math.floor(d[a] / size + 0.5)) + GROW_CELLS
			if k[a] < 0 || k[a] >= N do return 0, false
		}
		return k.x + N * (k.y + N * k.z), true
	}
	for p, i in splats {
		d := p.pos - from.pos
		if d.x * d.x + d.y * d.y + d.z * d.z > far * far do continue
		if colour_distance(p.rgba, from.rgba) > unlike do continue
		m := marks[i] if marks != nil else {}
		if .Deleted in m || limits && hidden(p, m, cut, clean) do continue
		c := cell_of(d, size) or_continue
		cells[c].count += 1
		cells[c].full = true
		append(&like, Like{u32(i), u16(c)})
		// across its two longer axes, to 1.5 sigma
		if longest_bits(p) < within do continue // it lies in its own cell
		s := [3]f32{f32(p.scale[0]), f32(p.scale[1]), f32(p.scale[2])}
		R := quat_mat(f32(p.rot[0]), f32(p.rot[1]), f32(p.rot[2]), f32(p.rot[3]))
		least := 0
		if s[1] < s[least] do least = 1
		if s[2] < s[least] do least = 2
		a, b := (least + 1) % 3, (least + 2) % 3
		steps :: proc(s, size: f32) -> int {return min(int(math.ceil(1.5 * s / size)), N)}
		na, nb := steps(s[a], size), steps(s[b], size)
		for ia in -na ..= na do for ib in -nb ..= nb {
			u, w := 1.5 * s[a] * f32(ia) / f32(max(na, 1)), 1.5 * s[b] * f32(ib) / f32(max(nb, 1))
			if q, inside := cell_of(d + u * Vec3{R[0, a], R[1, a], R[2, a]} + w * Vec3{R[0, b], R[1, b], R[2, b]}, size); inside do cells[q].full = true
		}
	}
	queue := make([dynamic]int, 0, 1024, context.temp_allocator)
	middle := GROW_CELLS * (1 + N * (1 + N))
	cells[middle].seen = true
	append(&queue, middle)
	total := 0
	for at := 0; at < len(queue); at += 1 {
		c := queue[at]
		total += int(cells[c].count)
		if total >= most {
			g.stopped = true
			for q in queue[at + 1:] do cells[q].seen = false
			break
		}
		x, y, z := c % N, c / N % N, c / (N * N)
		r := [3]int{x, y, z} - GROW_CELLS
		if r.x * r.x + r.y * r.y + r.z * r.z >= (GROW_CELLS - 1) * (GROW_CELLS - 1) do g.edge = true
		for dz in max(z - 1, 0) ..= min(z + 1, N - 1) do for dy in max(y - 1, 0) ..= min(y + 1, N - 1) do for dx in max(x - 1, 0) ..= min(x + 1, N - 1) {
			q := dx + N * (dy + N * dz)
			if cells[q].seen || !cells[q].full do continue
			cells[q].seen = true
			append(&queue, q)
		}
	}
	n := 0
	for l in like do if cells[l.cell].seen do n += 1
	g.list = make([]u32, n, allocator)
	n = 0
	for l in like do if cells[l.cell].seen {
		g.list[n] = l.index
		n += 1
	}
	return
}
