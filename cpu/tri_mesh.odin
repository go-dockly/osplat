package cpu

// The mesh the triangles are (cpu/tri.odin): its start from COLMAP's points,
// the schedule that takes it from soft to opaque, the refine that prunes and
// subdivides it, and its files. All that a run does to it off the GPU.
//
// The schedule is Triangle Splatting+'s for 30,000 steps, stretched or shrunk
// to a run's length. The start is not: it joins COLMAP's points by a Delaunay
// triangulation; here each point gets a triangle of its own, as in Triangle
// Splatting, but lying in the surface its neighbours span. Triangles come to
// share vertices where one is subdivided.

import "core:fmt"
import "core:math"
import "core:math/linalg"
import "core:math/rand"
import "core:os"
import "core:slice"
import "core:strings"

// the schedule's steps are of this many
TRI_STEPS :: 30000
TRI_EVERY :: 500              // a refine each, but not before every photo was trained on (tri_every)
TRI_GROW_UNTIL :: 13000       // subdivides from the first refine to here
TRI_GROW :: 0.23              // triangles added each TRI_EVERY, of the triangles
TRI_PRUNE_FROM :: 4000
TRI_PRUNE_SHARE :: 0.19       // of the triangles: no more go for their weight, those of the least first, in each TRI_SHARPEN_EVERY
TRI_FAINT :: 0.1              // opacity: under this a triangle goes, until TRI_SOLID_FROM
TRI_LONE :: 0.5               // weight: with this much in one photo, one that no other sees goes
TRI_SHARPEN :: 1.7            // times this every logit in each TRI_SHARPEN_EVERY, from TRI_PRUNE_FROM to TRI_SOLID_FROM
TRI_SHARPEN_EVERY :: 4000
TRI_SHARPEN_DOWN :: 0.65      // of the vertices, the most it makes fainter
TRI_SOLID_FROM :: 18000       // what is under half opaque goes, but no more than half the triangles; the least opacity rises from a half
TRI_SOLID_UNTIL :: 22500      // to this
TRI_SOLID_KEEP :: 0.3         // weight: with this much in a photo it stays though under half opaque. Of a wall in thin layers all could go at once, & nothing would close the hole
TRI_FLOOR_END :: 0.9999
TRI_SIGMA_SPLATS :: 0.5       // sigma's start from trained splats: their surfaces are found
TRI_SIGMA_END :: 1e-4         // linearly over the run
TRI_PRUNE :: 0.235            // a triangle can go if its weight in every photo is under this
TRI_PRUNE_RISE :: 0.01        // more each TRI_EVERY from TRI_PRUNE_RISE_FROM on
TRI_PRUNE_RISE_FROM :: 5000
TRI_PRUNE_LAST :: 0.5         // and at the end: what no photo shows at least half of a pixel of
TRI_SEEN :: 0.1               // of a pixel: what a photo must take of a triangle to have seen it
TRI_SPLIT_LARGEST :: 100      // of the triangles, subdivided each growing refine whatever their weight
TRI_SPLIT_LEAST :: 4          // pixels: one that is nowhere larger is not subdivided
TRI_SIZE_MOST :: 0.75         // of the photo's long side: larger goes (1400 px of theirs)

TRI_INIT_OPACITY :: 0.28
TRI_INIT_SIZE :: 1.2          // of the corners from the point, times the rms distance to its 3 nearest
TRI_SPLAT_CORNERS :: 3.0      // from a trained splat: its deviations from the middle to a corner. Its window at TRI_SIGMA_SPLATS then takes as much as the splat
TRI_SPLAT_LEAST :: 0.1        // opacity: fainter splats get no triangle
TRI_LR_POSITION :: 0.05       // of the size of a vertex's triangles, to a hundredth of it
TRI_LR_POSITION_FROM :: 1000  // held still before
TRI_LR_LOGIT :: 0.03
TRI_LR_COLOUR :: 0.0016 * 0.28209479177387814 * 12 // to a quarter of it. Theirs is a rate of SH's DC, a twelfth of this at the start (tri_lr_colour)

Tri_Vertex_32 :: struct {
	pos:    [3]f32,
	logit:  f32,
	colour: [3]f32,
	reach:  f32, // the size of its triangles (tri_reach): its position's rate is of this; in Adam's v, its turns
}
#assert(size_of(Tri_Vertex_32) == 32)

Tri_Mesh :: struct {
	verts: [dynamic]Tri_Vertex_32,
	m, v:  [dynamic]Tri_Vertex_32, // Adam's moments
	index: [dynamic][3]u32,
}

tri_mesh_destroy :: proc(mesh: ^Tri_Mesh) {
	delete(mesh.verts)
	delete(mesh.m)
	delete(mesh.v)
	delete(mesh.index)
	mesh^ = {}
}

tri_vertex_64 :: proc(v: Tri_Vertex_32) -> Tri_Vertex {
	return {{f64(v.pos.x), f64(v.pos.y), f64(v.pos.z)}, f64(v.logit), {f64(v.colour.r), f64(v.colour.g), f64(v.colour.b)}}
}

// ---------------------------------------------------------------------------
// the schedule; s counts from 1

@(private = "file")
of_run :: proc(s, steps: int) -> f64 {return f64(s) * TRI_STEPS / f64(steps)}

tri_sigma :: proc(s, steps: int, from := 1.0) -> f64 {
	return from - (from - TRI_SIGMA_END) * clamp(f64(s) / f64(steps), 0, 1)
}

// Steps between refines: 60 of them in a run, fewer where that is less than a
// pass over the photos. A refine drops what no photo showed since the last one,
// so it must have asked them all: after 116 of 587 it dropped the house.
tri_every :: proc(steps, photos: int) -> int {return max(steps * TRI_EVERY / TRI_STEPS, photos, 1)}

tri_refine_due :: proc(s, steps, photos: int) -> bool {return s % tri_every(steps, photos) == 0 && s < steps}

// Triangles to add at a refine at step s, of the triangles: what the refines a
// TRI_EVERY apart since the last one would have.
tri_grow :: proc(s, steps, photos: int) -> f64 {
	to := min(of_run(s, steps), TRI_GROW_UNTIL)
	from := of_run(s - tri_every(steps, photos), steps)
	return math.pow(1 + TRI_GROW, max(to - from, 0) / TRI_EVERY) - 1
}

// the least opacity, from the refine at step s on
tri_floor :: proc(s, steps: int) -> f64 {
	x := of_run(s, steps)
	if x < TRI_SOLID_FROM do return 0
	return 0.5 + (TRI_FLOOR_END - 0.5) * min((x - TRI_SOLID_FROM) / (TRI_SOLID_UNTIL - TRI_SOLID_FROM), 1)
}

// How many TRI_SHARPEN_EVERY since the last refine.
@(private = "file")
sharpenings :: proc(steps, photos: int) -> f64 {return of_run(tri_every(steps, photos), steps) / TRI_SHARPEN_EVERY}

// What the refine at step s multiplies every logit with: before all are solid
// each triangle takes a side, over half opaque more so, under it less, & can go
// back while its photos want it to. Where nearly all are under a half yet, in a
// short run, the side is that of TRI_SHARPEN_DOWN of them (tri_refine). The paper raises the least opacity of all
// alike instead: a haze in front of a wall then turns solid with the wall.
tri_sharpen :: proc(s, steps, photos: int) -> f64 {
	x := of_run(s, steps)
	return math.pow(TRI_SHARPEN, sharpenings(steps, photos)) if x > TRI_PRUNE_FROM && x < TRI_SOLID_FROM else 1
}

// The most of the triangles that may go for their weight at one refine. Where
// many share a pixel none of them has much of it, all are under tri_prune_under,
// & with them all goes the surface (a flight's first prune took 1.4 of 1.5 M).
// The few that share least gone, the others have more of it by the next.
tri_prune_share :: proc(steps, photos: int) -> f64 {
	return 1 - math.pow(1 - TRI_PRUNE_SHARE, sharpenings(steps, photos))
}

tri_prune_under :: proc(s, steps: int) -> f64 {
	return TRI_PRUNE + TRI_PRUNE_RISE * max(math.floor((of_run(s, steps) - TRI_PRUNE_RISE_FROM) / TRI_EVERY), 0)
}

// Of a vertex's reach (tri_reach): Adam moves it by about its rate a step
// whatever the gradient, so the rate has to know how large the triangles are.
// One by the cameras' radius, as the paper's, does not: a triangle is 6 % of it
// in one scene, 0.2 % in a flight round a house with 300,000 points, whose mesh
// was shredded by steps as long as its triangles. (128 photos of a building, 1,344
// steps, held out: 13.7 dB by the radius; of the triangles 0.015 16.3, 0.05 18.7,
// 0.15 17.7.)
tri_lr_position :: proc(s, steps: int) -> f64 {
	if of_run(s, steps) < TRI_LR_POSITION_FROM do return 0
	return TRI_LR_POSITION * math.pow(0.01, f64(s) / f64(steps))
}

// Where a few half opaque triangles made a pixel's colour together the nearest
// has to bring all of it once it is solid, & those that lay behind it are gone.
// At a third of this rate a short run had no time to: a building held out,
// opaque, 6 rounds of the photos: SSIM 0.631, at this one 0.652; after 27
// rounds the same (docs/triangles.md).
tri_lr_colour :: proc(s, steps: int) -> f64 {
	return TRI_LR_COLOUR * math.pow(0.25, f64(s) / f64(steps))
}

// torch's Adam over the vertices, each kind of number at its rate; the colour
// kept in [0, 1]. A vertex whose gradient is not finite stays as it is, & so does
// one the photo does not show (no gradient at all), with its moments: a step is
// one photo, & in a flight round a house nine of ten do not show a given vertex.
// Over those m's memory of ten steps would run out, leaving it to every photo
// alone, & v would shrink: steps three times as long, each after another photo.
// reach: per vertex, what lr_position is of; turns: how often it was stepped.
tri_adam :: proc(verts, m, v, g: []Tri_Vertex, reach: []f64, turns: []int, lr_position, lr_logit, lr_colour: f64) {
	B1, B2, EPS :: 0.9, 0.999, 1e-15
	for &vert, i in verts {
		p, mi, vi, gi := ([^]f64)(&vert), ([^]f64)(&m[i]), ([^]f64)(&v[i]), ([^]f64)(&g[i])
		fine := true
		for j in 0 ..< TRI_VERTEX_FLOATS do fine &&= !math.is_nan(gi[j]) && !math.is_inf(gi[j])
		if !fine || g[i] == {} do continue
		turns[i] += 1
		bc1, bc2 := 1 - math.pow(f64(B1), f64(turns[i])), 1 - math.pow(f64(B2), f64(turns[i]))
		for j in 0 ..< TRI_VERTEX_FLOATS {
			mi[j] = B1 * mi[j] + (1 - B1) * gi[j]
			vi[j] = B2 * vi[j] + (1 - B2) * gi[j] * gi[j]
			lr := lr_position * reach[i] if j < 3 else lr_logit if j == 3 else lr_colour
			p[j] -= lr * (mi[j] / bc1) / (math.sqrt(vi[j] / bc2) + EPS)
			if j > 3 do p[j] = clamp(p[j], 0, 1)
		}
	}
}

// ---------------------------------------------------------------------------
// the start

// A triangle on each point, corners TRI_INIT_SIZE times the rms distance to its
// 3 nearest away from it, in the plane its neighbours lie in (any plane, where
// there are too few of them), turned at random in it. Over max_n points, a
// random max_n of them.
tri_from_points :: proc(points: []Colmap_Point, max_n: int, seed: u64 = 1) -> (mesh: Tri_Mesh) {
	n := len(points)
	pts := make([][3]f64, n)
	defer delete(pts)
	for p, i in points do pts[i] = colmap_point_rub(p.xyz)
	d2 := mean_sq_dist_3nn(pts)
	defer delete(d2)
	normals := tri_normals(pts, d2)
	defer delete(normals)
	order := points_subset(n, max_n, seed)
	defer delete(order)
	rng := rand.create(seed + 1)
	gen := rand.default_random_generator(&rng)
	spread := math.sqrt(f64(n) / f64(max(len(order), 1))) // fewer points, each for more of the surface
	for i in order {
		nrm := normals[i]
		if nrm == {} do nrm = linalg.normalize([3]f64{rand.norm_float64(gen), rand.norm_float64(gen), rand.norm_float64(gen)} + 1e-9)
		a := linalg.normalize(linalg.cross(nrm, [3]f64{1, 0, 0} if abs(nrm.x) < 0.7 else [3]f64{0, 1, 0}))
		b := linalg.cross(nrm, a)
		r := clamp(TRI_INIT_SIZE * spread * math.sqrt(d2[i]), 1e-4, 1e3)
		turn := rand.float64_range(0, 2 * math.PI, gen)
		first := u32(len(mesh.verts))
		for k in 0 ..< 3 {
			w := turn + f64(k) * 2 * math.PI / 3
			p := pts[i] + r * (math.cos(w) * a + math.sin(w) * b)
			append(&mesh.verts, Tri_Vertex_32{
				pos    = {f32(p.x), f32(p.y), f32(p.z)},
				logit  = f32(tri_logit(TRI_INIT_OPACITY, 0)),
				colour = {f32(points[i].rgb[0]), f32(points[i].rgb[1]), f32(points[i].rgb[2])} / 255,
			})
		}
		append(&mesh.index, [3]u32{first, first + 1, first + 2})
	}
	resize(&mesh.m, len(mesh.verts))
	resize(&mesh.v, len(mesh.verts))
	tri_reach(&mesh)
	return
}

// A triangle for each splat of a trained scene: in the plane of its two longer
// axes & stretched as it is, its corners TRI_SPLAT_CORNERS deviations from its
// middle, turned at random; its colour & opacity. The training that comes finds
// its surfaces there, where from COLMAP's points it has to clear a fog first, for
// which a flight's photos show each of them too seldom. Splats too faint to
// matter get none; of more than max_n, those with the most opacity times area.
tri_from_splats :: proc(splats: []Train_Splat, max_n: int, seed: u64 = 1) -> (mesh: Tri_Mesh) {
	Pick :: struct {
		cover: f64,
		i:     int,
	}
	picks := make([dynamic]Pick, 0, len(splats))
	defer delete(picks)
	thin :: proc(s: Train_Splat) -> (k: int) { // the shortest axis
		for j in 1 ..< 3 do if s.log_scale[j] < s.log_scale[k] do k = j
		return
	}
	for s, i in splats {
		op := train_sigmoid(s.opacity_logit)
		if op < TRI_SPLAT_LEAST do continue
		k := thin(s)
		append(&picks, Pick{op * math.exp(s.log_scale[(k + 1) % 3] + s.log_scale[(k + 2) % 3]), i})
	}
	if len(picks) > max_n {
		slice.sort_by(picks[:], proc(a, b: Pick) -> bool {return a.cover > b.cover || a.cover == b.cover && a.i < b.i})
		resize(&picks, max_n)
	}
	rng := rand.create(seed + 1)
	gen := rand.default_random_generator(&rng)
	reserve(&mesh.verts, 3 * len(picks))
	reserve(&mesh.index, len(picks))
	for pick in picks {
		s := splats[pick.i]
		k := thin(s)
		i, j := (k + 1) % 3, (k + 2) % 3
		R := quat_mat_64(linalg.normalize(s.rot))
		a := [3]f64{R[0, i], R[1, i], R[2, i]} * math.exp(s.log_scale[i]) * TRI_SPLAT_CORNERS
		b := [3]f64{R[0, j], R[1, j], R[2, j]} * math.exp(s.log_scale[j]) * TRI_SPLAT_CORNERS
		logit := f32(tri_logit(clamp(train_sigmoid(s.opacity_logit), 0.01, 0.99), 0))
		c := linalg.clamp(s.colour, 0, 1)
		turn := rand.float64_range(0, 2 * math.PI, gen)
		first := u32(len(mesh.verts))
		for m in 0 ..< 3 {
			w := turn + f64(m) * 2 * math.PI / 3
			p := s.pos + math.cos(w) * a + math.sin(w) * b
			append(&mesh.verts, Tri_Vertex_32{pos = {f32(p.x), f32(p.y), f32(p.z)}, logit = logit, colour = {f32(c.r), f32(c.g), f32(c.b)}})
		}
		append(&mesh.index, [3]u32{first, first + 1, first + 2})
	}
	resize(&mesh.m, len(mesh.verts))
	resize(&mesh.v, len(mesh.verts))
	tri_reach(&mesh)
	return
}

// Each vertex's reach: the mean size of its triangles, one's size being the side
// of the equilateral triangle of its area. By the area, so that a spike, long and
// thin, does not move the faster for it.
tri_reach :: proc(mesh: ^Tri_Mesh) {
	n := make([]f32, len(mesh.verts))
	defer delete(n)
	for &v in mesh.verts do v.reach = 0
	for t in mesh.index {
		a, b, c := mesh.verts[t[0]].pos, mesh.verts[t[1]].pos, mesh.verts[t[2]].pos
		size := math.sqrt(linalg.length(linalg.cross(b - a, c - a)) * 1.1547005)
		for k in t {
			mesh.verts[k].reach += size
			n[k] += 1
		}
	}
	for &v, i in mesh.verts do v.reach /= max(n[i], 1)
}

// Each point's normal, of either sign: the direction in which the points round
// it, within three times its distance to its nearest, spread least. Zero where
// they are fewer than 4 or lie on a line.
@(private)
tri_normals :: proc(pts: [][3]f64, d2: []f64) -> []f64x3 {
	out := make([]f64x3, len(pts))
	if len(pts) < 4 do return out
	// a grid whose cells hold a few points; a point in a sparse place finds none
	ds := slice.clone(d2, context.temp_allocator)
	slice.sort(ds)
	cell := 3 * math.sqrt(ds[len(ds) * 3 / 4])
	key :: proc(p: [3]f64, cell: f64) -> [3]i32 {return {i32(math.floor(p.x / cell)), i32(math.floor(p.y / cell)), i32(math.floor(p.z / cell))}}
	head := make(map[[3]i32]i32, len(pts) / 4)
	defer delete(head)
	next := make([]i32, len(pts))
	defer delete(next)
	for p, i in pts {
		k := key(p, cell)
		next[i] = head[k] or_else -1
		head[k] = i32(i)
	}
	MOST :: 64 // neighbours are enough
	for p, i in pts {
		reach2 := min(9 * d2[i], cell * cell)
		k := key(p, cell)
		sum: [3]f64
		sq: matrix[3, 3]f64
		cnt := 0
		search: for dx in i32(-1) ..= 1 do for dy in i32(-1) ..= 1 do for dz in i32(-1) ..= 1 {
			for j := head[k + {dx, dy, dz}] or_else -1; j >= 0; j = next[j] {
				d := pts[j] - p
				if linalg.dot(d, d) > reach2 do continue
				sum += d
				for a in 0 ..< 3 do for b in 0 ..< 3 do sq[a, b] += d[a] * d[b]
				cnt += 1
				if cnt >= MOST do break search
			}
		}
		if cnt < 4 do continue
		m := sum / f64(cnt)
		for a in 0 ..< 3 do for b in 0 ..< 3 do sq[a, b] = sq[a, b] / f64(cnt) - m[a] * m[b]
		val, vec := symmetric_eigen(sq)
		lo, hi := 0, 0
		for a in 1 ..< 3 {
			if val[a] < val[lo] do lo = a
			if val[a] > val[hi] do hi = a
		}
		mid := 3 - lo - hi
		if lo == hi || val[mid] < 1e-3 * val[hi] do continue // on a line
		out[i] = linalg.normalize([3]f64{vec[0, lo], vec[1, lo], vec[2, lo]})
	}
	return out
}

@(private)
f64x3 :: [3]f64

// Jacobi's rotations: the eigenvalues, and the vectors as columns.
@(private)
symmetric_eigen :: proc(a: matrix[3, 3]f64) -> (val: [3]f64, vec: matrix[3, 3]f64) {
	a := a
	vec = 1
	for _ in 0 ..< 24 {
		p, q := 0, 1
		if abs(a[0, 2]) > abs(a[p, q]) do p, q = 0, 2
		if abs(a[1, 2]) > abs(a[p, q]) do p, q = 1, 2
		if abs(a[p, q]) < 1e-300 do break
		th := 0.5 * math.atan2(2 * a[p, q], a[q, q] - a[p, p])
		c, s := math.cos(th), math.sin(th)
		r: matrix[3, 3]f64 = 1
		r[p, p], r[q, q], r[p, q], r[q, p] = c, c, s, -s
		a = linalg.transpose(r) * a * r
		a[p, q], a[q, p] = 0, 0
		vec = vec * r
	}
	return {a[0, 0], a[1, 1], a[2, 2]}, vec
}

// ---------------------------------------------------------------------------
// the refine

Tri_Refine_Options :: struct {
	prune:       bool,
	under:       f64, // weight
	share:       f64, // of the triangles, the most that go for their weight
	faint:       f64, // opacity
	faint_share: f64, // of the triangles, the most that go for that
	faint_keep:  f64, // weight from which none goes for that; 0: whatever its weight
	sharpen:     f64, // times the logits; 0: as they are
	size_most:   f64, // pixels
	grow:        f64, // triangles to add, of the triangles; 0: none
	cap_tris:    int,
	cap_verts:   int,
	floor, next: f64, // the least opacity now, and from now on
}

Tri_Refine_Stats :: struct {
	faint, unseen, large: int, // pruned, by the first that applies
	lone:                 int, // seen in one photo: no other could say it is not there
	split:                int,
	tris, verts:          int,
}

// weight, size, seen: per triangle, the most any photo's pixel took of it, its
// largest extent in pixels, and a bit for each photo that saw it (by its number
// mod 32), since the last refine. Seen by one photo it can hang anywhere on its
// rays, and what is opaque there hides the place from everywhere else: gone, as
// in Triangle Splatting; but only where that photo sees it well (TRI_LONE), for a
// faint one can be in many photos and take too little of each to count as seen.
tri_refine :: proc(mesh: ^Tri_Mesh, weight, size: []f32, seen: []u32, o: Tri_Refine_Options, gen: rand.Generator) -> (st: Tri_Refine_Stats) {
	kept := make([dynamic]f32, 0, len(mesh.index)) // the weights of the triangles that stay
	defer delete(kept)
	if o.prune {
		under := o.under
		if n := len(mesh.index); o.share < 1 && n > 0 {
			sorted := slice.clone(weight[:n])
			defer delete(sorted)
			slice.sort(sorted)
			under = min(under, f64(sorted[int(o.share * f64(n))]))
		}
		opacity := make([]f32, len(mesh.index))
		defer delete(opacity)
		for t, i in mesh.index {
			opacity[i] = 1
			for c in t do opacity[i] = min(opacity[i], f32(tri_opacity(f64(mesh.verts[c].logit), o.floor)))
		}
		faint := o.faint
		if n := len(mesh.index); o.faint_share < 1 && n > 0 {
			sorted := slice.clone(opacity)
			defer delete(sorted)
			slice.sort(sorted)
			faint = min(faint, f64(sorted[int(o.faint_share * f64(n))]))
		}
		k := 0
		for t, i in mesh.index {
			op := f64(opacity[i])
			switch {
			case op < faint && (o.faint_keep == 0 || f64(weight[i]) < o.faint_keep):  st.faint += 1; continue
			case f64(weight[i]) <= under:     st.unseen += 1; continue
			case f64(size[i]) > o.size_most:    st.large += 1; continue
			case seen[i] & (seen[i] - 1) == 0 && weight[i] >= TRI_LONE:  st.lone += 1; continue
			}
			mesh.index[k] = t
			append(&kept, weight[i] if size[i] >= TRI_SPLIT_LEAST else 0)
			k += 1
		}
		resize(&mesh.index, k)
	} else {
		for w, i in weight do append(&kept, w if size[i] >= TRI_SPLIT_LEAST else 0)
	}
	if o.grow > 0 && len(mesh.index) > 0 do st.split = tri_subdivide(mesh, kept[:], o, gen)
	tri_drop_unused(mesh)
	tri_reach(mesh)
	if n := len(mesh.verts); o.sharpen > 0 && o.sharpen != 1 && n > 0 {
		sorted := make([]f32, n)
		defer delete(sorted)
		for v, i in mesh.verts do sorted[i] = v.logit
		slice.sort(sorted)
		side := f64(min(sorted[int(TRI_SHARPEN_DOWN * f64(n))], 0))
		for &v in mesh.verts do v.logit = f32(clamp(side + (f64(v.logit) - side) * o.sharpen, -12, 12))
	}
	if o.next != o.floor do for &v in mesh.verts {
		v.logit = f32(tri_logit(clamp(tri_opacity(f64(v.logit), o.floor), o.next + 1e-6, 1 - 1e-6), o.next))
	}
	st.tris, st.verts = len(mesh.index), len(mesh.verts)
	return
}

// Picks triangles by weight, without putting back, and the largest, and makes
// four of each at the middles of its sides; a side two of them share gets one.
@(private = "file")
tri_subdivide :: proc(mesh: ^Tri_Mesh, weight: []f32, o: Tri_Refine_Options, gen: rand.Generator) -> (split: int) {
	n := len(mesh.index)
	want := int(math.ceil(o.grow * f64(n) / 3)) // each adds three
	room := min((o.cap_tris - n) / 3, (o.cap_verts - len(mesh.verts)) / 3)
	want = min(want, room, n)
	if want <= 0 do return 0
	Pick :: struct {
		key: f64,
		i:   int,
	}
	picks := make([]Pick, n)
	defer delete(picks)
	// the largest of u^(1/w) are a draw by weight without putting back
	for &p, i in picks do p = {math.ln(max(rand.float64(gen), 1e-300)) / f64(weight[i]) if weight[i] > 0 else -math.F64_MAX, i}
	slice.sort_by(picks, proc(a, b: Pick) -> bool {return a.key > b.key || a.key == b.key && a.i < b.i})
	chosen := make([]bool, n)
	defer delete(chosen)
	for p in picks[:want] do if p.key > -math.F64_MAX {
		chosen[p.i] = true
		split += 1
	}
	for &p, i in picks {
		t := mesh.index[i]
		a, b, c := mesh.verts[t[0]].pos, mesh.verts[t[1]].pos, mesh.verts[t[2]].pos
		p = {f64(linalg.length(linalg.cross(b - a, c - a))), i}
	}
	slice.sort_by(picks, proc(a, b: Pick) -> bool {return a.key > b.key || a.key == b.key && a.i < b.i})
	for p in picks[:min(TRI_SPLIT_LARGEST, n)] do if !chosen[p.i] && weight[p.i] > 0 && split < room {
		chosen[p.i] = true
		split += 1
	}
	middle := make(map[[2]u32]u32, 2 * split)
	defer delete(middle)
	half :: proc(mesh: ^Tri_Mesh, middle: ^map[[2]u32]u32, o: Tri_Refine_Options, a, b: u32) -> u32 {
		k := [2]u32{min(a, b), max(a, b)}
		if at, has := middle[k]; has do return at
		va, vb := mesh.verts[a], mesh.verts[b]
		op := 0.5 * (tri_opacity(f64(va.logit), o.floor) + tri_opacity(f64(vb.logit), o.floor))
		append(&mesh.verts, Tri_Vertex_32{pos = 0.5 * (va.pos + vb.pos), logit = f32(tri_logit(op, o.floor)), colour = 0.5 * (va.colour + vb.colour)})
		append(&mesh.m, Tri_Vertex_32{})
		append(&mesh.v, Tri_Vertex_32{})
		middle[k] = u32(len(mesh.verts) - 1)
		return middle[k]
	}
	for i in 0 ..< n do if chosen[i] {
		t := mesh.index[i]
		ab, bc, ca := half(mesh, &middle, o, t[0], t[1]), half(mesh, &middle, o, t[1], t[2]), half(mesh, &middle, o, t[2], t[0])
		mesh.index[i] = {ab, bc, ca}
		append(&mesh.index, [3]u32{t[0], ab, ca}, [3]u32{ab, t[1], bc}, [3]u32{ca, bc, t[2]})
	}
	return
}

// The vertices no triangle has, gone; the others in their order.
tri_drop_unused :: proc(mesh: ^Tri_Mesh) {
	at := make([]u32, len(mesh.verts))
	defer delete(at)
	for t in mesh.index do for c in t do at[c] = 1
	k: u32
	for i in 0 ..< len(mesh.verts) {
		if at[i] == 0 do continue
		mesh.verts[k], mesh.m[k], mesh.v[k] = mesh.verts[i], mesh.m[i], mesh.v[i]
		at[i] = k
		k += 1
	}
	resize(&mesh.verts, int(k))
	resize(&mesh.m, int(k))
	resize(&mesh.v, int(k))
	for &t in mesh.index do t = {at[t[0]], at[t[1]], at[t[2]]}
}

// ---------------------------------------------------------------------------
// the files

// OUT.glb: glTF, y up as the viewer's world, one mesh with a colour a vertex, no
// light (KHR_materials_unlit) and both sides drawn; every engine reads it.
// OUT.ply: a mesh with 8-bit colours, in COLMAP's frame as osplat's other .ply.
tri_export :: proc(mesh: Tri_Mesh, path: string) -> (err: string) {
	b := strings.builder_make()
	defer strings.builder_destroy(&b)
	if strings.has_suffix(strings.to_lower(path, context.temp_allocator), ".glb") do tri_glb(mesh, &b)
	else do tri_ply(mesh, &b)
	if werr := os.write_entire_file(path, b.buf[:]); werr != nil do return fmt.tprint(werr)
	return ""
}

@(private = "file")
put :: proc(b: ^strings.Builder, x: $T) {
	x := x
	append(&b.buf, ..slice.bytes_from_ptr(&x, size_of(T)))
}

@(private)
tri_ply :: proc(mesh: Tri_Mesh, b: ^strings.Builder) {
	fmt.sbprintf(
		b, "ply\nformat binary_little_endian 1.0\ncomment trained by osplat (--recipe triangles)\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face %d\nproperty list uchar int vertex_indices\nend_header\n",
		len(mesh.verts), len(mesh.index),
	)
	for v in mesh.verts {
		put(b, [3]f32{v.pos.x, -v.pos.y, -v.pos.z})
		for c in v.colour do append(&b.buf, u8(clamp(c, 0, 1) * 255 + 0.5))
	}
	for t in mesh.index {
		append(&b.buf, 3)
		put(b, t)
	}
}

// glTF's colours are light, the photos' are sRGB
@(private)
srgb_to_linear :: proc(c: f32) -> f32 {
	x := clamp(c, 0, 1)
	return x / 12.92 if x <= 0.04045 else math.pow((x + 0.055) / 1.055, 2.4)
}

@(private)
tri_glb :: proc(mesh: Tri_Mesh, b: ^strings.Builder) {
	lo, hi := [3]f32{max(f32), max(f32), max(f32)}, [3]f32{min(f32), min(f32), min(f32)}
	for v in mesh.verts do lo, hi = linalg.min(lo, v.pos), linalg.max(hi, v.pos)
	if len(mesh.verts) == 0 do lo, hi = {}, {}
	nv, ni := len(mesh.verts), 3 * len(mesh.index)
	j := strings.builder_make(context.temp_allocator)
	// four 16-bit colour numbers a vertex, for the 4 bytes a row must fill
	fmt.sbprintf(
		&j, `{{"asset":{{"version":"2.0","generator":"osplat"}},"extensionsUsed":["KHR_materials_unlit"],"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],"materials":[{{"pbrMetallicRoughness":{{"metallicFactor":0,"roughnessFactor":1}},"doubleSided":true,"extensions":{{"KHR_materials_unlit":{{}}}}}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"COLOR_0":1}},"indices":2,"material":0}}]}}],"buffers":[{{"byteLength":%d}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":%d,"target":34962}},{{"buffer":0,"byteOffset":%d,"byteLength":%d,"target":34962}},{{"buffer":0,"byteOffset":%d,"byteLength":%d,"target":34963}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":%d,"type":"VEC3","min":[%.9g,%.9g,%.9g],"max":[%.9g,%.9g,%.9g]}},{{"bufferView":1,"componentType":5123,"normalized":true,"count":%d,"type":"VEC4"}},{{"bufferView":2,"componentType":5125,"count":%d,"type":"SCALAR"}}]}}`,
		20 * nv + 4 * ni, 12 * nv, 12 * nv, 8 * nv, 20 * nv, 4 * ni, nv, lo.x, lo.y, lo.z, hi.x, hi.y, hi.z, nv, ni,
	)
	for len(j.buf) % 4 != 0 do append(&j.buf, ' ')
	bin := 20 * nv + 4 * ni
	reserve(&b.buf, 28 + len(j.buf) + bin)
	put(b, [3]u32{0x46546C67, 2, u32(28 + len(j.buf) + bin)})
	put(b, [2]u32{u32(len(j.buf)), 0x4E4F534A})
	append(&b.buf, ..j.buf[:])
	put(b, [2]u32{u32(bin), 0x004E4942})
	for v in mesh.verts do put(b, v.pos)
	for v in mesh.verts {
		c: [4]u16
		for k in 0 ..< 3 do c[k] = u16(srgb_to_linear(v.colour[k]) * 65535 + 0.5)
		c[3] = 65535
		put(b, c)
	}
	for t in mesh.index do put(b, t)
}
