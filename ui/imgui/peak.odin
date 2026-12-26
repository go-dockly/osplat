package imgui_ui

// The Splatterhorn: the mountain of splats from the project's site
// (splatterhorn/src/scripts/peak.ts), which here acts out what a setting or a
// tool does: trained longer it grows sharp, uneven light makes it patchy, a
// crop takes its foot away. What it shows is a Scenery, a handful of numbers;
// going from one to another is going from number to number.

import "core:math"
import "core:math/linalg"
import "core:math/rand"
import "core:slice"

import "../../../owgpu/draw"
import "../../../owgpu/gpu"
import im "lib"

@(private)
Scenery :: struct {
	progress: f32, // of training: 0 haze, 1 sharp
	yaw:      f32, // radians, added to where it stands
	pitch:    f32, // seen from above, 0 to 1
	splats:   f32, // how much of the splats shows
	dots:     f32, // as points
	mesh:     f32, // as triangles
	share:    f32, // of the splats there are
	floaters: f32, // haze in the air
	dropped:  f32, // where it was, dashed
	crop:     f32, // the foot cut off, with its outline
	uneven:   f32, // light that differs from photo to photo
	shake:    f32, // seen twice, a little off
	sheen:    f32, // a gleam that wanders
	grid:     f32,
	hole:     f32, // a side nobody filmed
	pick:     f32, // one floater, lit up under a cross
	paths:    f32, // flights round it, 0 to 3
	shots:    f32, // photos taken on each
	held:     f32, // every eighth kept back
	joined:   f32, // lines between the flights' photos
	way:      f32, // a film's camera on its way:
	way_turn: f32, //   radians from its start to its end
	way_from: [2]f32, // where it starts, height & distance
	way_to:   [2]f32, // where it ends
	way_at:   f32, //   how far along it is, 0 to 1
	way_ahead: f32, //  & from the front to the back by this, over or beside it
	way_aside: f32, //  or from the left to the right
	way_off:  f32,  //  to the right of it all the way
	way_dip:  f32,  //  lower in the middle
	way_look: f32,  //  1: straight ahead or level, not at the mountain
}

@(private)
STILL :: Scenery{progress = 1, splats = 1, share = 1}

// Follows `to`, all numbers alike.
@(private)
scenery_ease :: proc(s: ^Scenery, to: Scenery, speed: f32) {
	N :: size_of(Scenery) / size_of(f32)
	a, b := transmute([N]f32)s^, transmute([N]f32)to
	k := 1 - math.exp(-speed * min(im.GetIO().DeltaTime, 0.1))
	for &v, i in a {
		if abs(b[i] - v) < 0.003 do v = b[i]
		else {
			v += (b[i] - v) * k
			moving = true
		}
	}
	s^ = transmute(Scenery)a
}

@(private = "file") V3 :: [3]f32

@(private = "file")
Flake :: struct {
	p, start, u, v:  V3, // where it ends & where it begins, its half axes
	colour:          int,
	hard, alpha, delay, luck: f32,
	floater:         bool,
}

@(private = "file")
Facet :: struct {
	p:      [3]V3,
	colour: int,
}

@(private = "file") LIT_SHADE := [8]u32{0xFFD0A6, 0xFFAB7D, 0xFF8A66, 0xF76F5B, 0x5A50C4, 0x7368DA, 0x8D83EA, 0xA79FF2}
@(private = "file") flakes: [dynamic]Flake
@(private = "file") facets: [dynamic]Facet
@(private = "file") sprite: u64
@(private = "file") SPRITE :: 64

@(private)
peak_init :: proc(g: ^gpu.Device, m: ^draw.Mesh) {
	// left a gaussian, right a disc with a soft rim; white, tinted when drawn
	px := make([][4]u8, 2 * SPRITE * SPRITE, context.temp_allocator)
	for y in 0 ..< SPRITE do for x in 0 ..< SPRITE {
		d := [2]f32{f32(x) + 0.5, f32(y) + 0.5} - SPRITE / 2
		r := linalg.length(d) / (SPRITE / 2 - 1.5)
		soft := max(0, (math.exp(-3.2 * r * r) - 0.0408) / 0.9592) if r < 1 else 0
		disc := clamp((1 - r) * (SPRITE / 2) * 0.9 + 0.5, 0, 1)
		px[y * 2 * SPRITE + x] = {255, 255, 255, u8(soft * 255)}
		px[y * 2 * SPRITE + SPRITE + x] = {255, 255, 255, u8(disc * 255)}
	}
	sprite = draw.mesh_texture(g, m, 2 * SPRITE, SPRITE, slice.to_bytes(px))
	build()
}

@(private)
peak_destroy :: proc() {
	delete(flakes)
	delete(facets)
	flakes, facets = nil, nil
}

@(private = "file")
smooth :: proc(x: f32) -> f32 {
	return x * x * (3 - 2 * x)
}

@(private = "file")
clamp01 :: proc(x: f32) -> f32 {
	return clamp(x, 0, 1)
}

// Four ridges & a summit that leans; t: 0 at the top, 1 at the foot.
@(private = "file")
ridge :: proc(k: int, t: f32) -> V3 {
	WIDE := [4]f32{0.98, 0.86, 1.04, 0.9}
	a := math.PI * 0.5 + 0.12 + f32(k) * math.PI * 0.5
	kink := 1 + 0.07 * math.sin(t * 9 + f32(k % 4) * 2.1) * t
	r := (0.012 + 0.63 * math.pow(t, 1.16)) * WIDE[k % 4] * kink
	cx := 0.1 * math.pow(max(0, 1 - t), 1.5) - 0.045 * math.sin(math.PI * t)
	return {cx + r * math.cos(a), 0.5 - t, r * math.sin(a)}
}

@(private = "file")
build :: proc() {
	state := rand.create(20261222)
	context.random_generator = rand.default_random_generator(&state)
	light := linalg.normalize(V3{-0.86, 0.35, 0.42})
	facing :: proc(n, p: V3, t: f32) -> V3 {return -n if linalg.dot(n, p) < 0 && t > 0.1 else n}

	ROWS :: 32
	for i in 0 ..< ROWS {
		t := (f32(i) + 0.35) / ROWS
		size := 0.0165 + 0.05 * math.pow(t, 0.9)
		for k in 0 ..< 4 {
			a, b := ridge(k, t), ridge(k + 1, t)
			a2, b2 := ridge(k, t + 0.03), ridge(k + 1, t + 0.03)
			across := linalg.normalize(b - a)
			n := max(1, int(math.round(linalg.length(b - a) / (size * 0.92))))
			for j in 0 ..< n {
				f := clamp01((f32(j) + 0.5 + (rand.float32() - 0.5) * 0.5) / f32(n))
				p := a + (b - a) * f
				down := linalg.normalize(a2 + (b2 - a2) * f - p)
				dir := linalg.normalize(down + across * (rand.float32() - 0.5) * 0.34)
				normal := facing(linalg.normalize(linalg.cross(across, down)), p, t)
				lit := linalg.dot(normal, light) > 0.05
				loose := max(0, t - 0.74) * 0.5
				p += {(rand.float32() - 0.5) * loose * 0.5, (rand.float32() - 0.5) * (size * 0.5 + loose * 0.5), (rand.float32() - 0.5) * loose * 0.5}
				l, w := size * (0.98 + rand.float32() * 0.3), size * (0.46 + rand.float32() * 0.12)
				append(&flakes, Flake{
					p = p,
					start = {p.x * 0.5 + (rand.float32() - 0.5) * 0.5, p.y * 0.55 + (rand.float32() - 0.5) * 0.36 - 0.04, p.z * 0.5 + (rand.float32() - 0.5) * 0.5},
					u = dir * l, v = across * w,
					colour = int(rand.float32() * 3.99) + (0 if lit else 4),
					hard = 1 - smooth(clamp01((t - 0.5) / 0.22)),
					alpha = 1 - math.pow(clamp01((t - 0.78) / 0.24), 1.3) * 0.72,
					delay = rand.float32() * 0.5 + t * 0.2,
					luck = rand.float32(),
				})
			}
		}
	}
	for _ in 0 ..< 46 {
		a, r, s := rand.float32() * math.TAU, 0.34 + rand.float32() * 0.27, 0.03 + rand.float32() * 0.05
		p := V3{math.cos(a) * r, -0.32 + rand.float32() * 0.8, math.sin(a) * r}
		b := rand.float32() * math.PI
		append(&flakes, Flake{
			p = p, start = p, u = {math.cos(b) * s, math.sin(b) * s, 0}, v = {-math.sin(b) * s * 0.6, math.cos(b) * s * 0.6, 0},
			colour = int(rand.float32() * 7.99), alpha = 0.6, luck = rand.float32(), floater = true,
		})
	}

	// the same mountain in few triangles
	LEVELS := [?]f32{0, 0.1, 0.22, 0.36, 0.52, 0.7, 0.9}
	at :: proc(k: int, t: f32, j, n: int) -> V3 {
		p := linalg.lerp(ridge(k, t), ridge(k + 1, t), f32(j) / f32(n))
		if j == 0 || j == n do return p // the ridges are shared
		h := math.sin(f32(k * 31 + j * 17) + t * 40)
		return p + {p.x * 0.10 * h, 0.018 * h, p.z * 0.10 * h}
	}
	facet :: proc(a, b, c: V3, light: V3) {
		n := linalg.cross(b - a, c - a)
		if linalg.length(n) < 1e-7 do return
		n = facing(linalg.normalize(n), (a + b + c) / 3, 1)
		append(&facets, Facet{{a, b, c}, int(rand.float32() * 3.99) + (0 if linalg.dot(n, light) > 0.05 else 4)})
	}
	for k in 0 ..< 4 do for l in 0 ..< len(LEVELS) - 1 {
		t0, t1 := LEVELS[l], LEVELS[l + 1]
		n0, n1 := max(l, 1), l + 1
		for j in 0 ..< n1 {
			if l > 0 && j < n0 do facet(at(k, t0, j, n0), at(k, t1, j + 1, n1), at(k, t0, j + 1, n0), light)
			facet(at(k, t0, min(j, n0), n0), at(k, t1, j, n1), at(k, t1, j + 1, n1), light)
		}
	}
}

@(private = "file")
View :: struct {
	cy, sy, cp, sp: f32,
	s, x, y:        f32,
}

@(private = "file")
turn :: proc(w: View, a: V3) -> V3 {
	x, z := a.x * w.cy + a.z * w.sy, -a.x * w.sy + a.z * w.cy
	return {x, a.y * w.cp - z * w.sp, a.y * w.sp + z * w.cp}
}

@(private = "file")
on :: proc(w: View, q: V3) -> im.Vec2 {
	return {w.x + q.x * w.s, w.y - q.y * w.s}
}

// Into r, on the window's draw list.
@(private)
peak :: proc(r: Rect, s: Scenery, alpha: f32 = 1) {
	d := im.GetWindowDrawList()
	yaw, pitch := 0.16 + s.yaw, 0.16 + s.pitch * 1.1
	size := min(r.h * 0.80, r.w * 0.62) * (1 - 0.22 * s.pitch)
	w := View{math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), size, r.x + r.w / 2, r.y + r.h * (0.48 - 0.03 * s.pitch)}
	thin := clamp(size / 420, 0.45, 1) // strokes and dots of a small one

	if s.grid > 0.01 do for i in -5 ..= 5 {
		o := f32(i) * 0.15
		for e in ([]([2]V3){{{o, -0.5, -0.75}, {o, -0.5, 0.75}}, {{-0.75, -0.5, o}, {0.75, -0.5, o}}}) {
			im.DrawList_AddLine(d, on(w, turn(w, e[0])), on(w, turn(w, e[1])), col(LILAC, 0.35 * s.grid * alpha), 1)
		}
	}
	flights(d, w, s, alpha, thin, back = true)
	camera_way(d, w, s, alpha, thin, back = true)

	Item :: struct {
		z: f32,
		i: int, // a flake, or past them a facet
	}
	items := make([dynamic]Item, 0, len(flakes) + len(facets), context.temp_allocator)
	// the ridges reach the rim of the crop at this height, & there it stands
	limit := 0.76 - 0.44 * s.crop
	foot := 0.5 - math.pow(limit / 0.63, 1 / 1.16)
	for f, i in flakes {
		if f.floater ? s.floaters < 0.01 : s.splats < 0.01 && s.dots < 0.01 do continue
		e := clamp01((s.progress * 1.8 - f.delay) / 1.1)
		append(&items, Item{turn(w, f.start + (f.p - f.start) * smooth(e)).z, i})
	}
	if s.mesh > 0.01 do for f, i in facets do append(&items, Item{turn(w, (f.p[0] + f.p[1] + f.p[2]) / 3).z, len(flakes) + i})
	slice.sort_by(items[:], proc(a, b: Item) -> bool {return a.z < b.z})

	im.DrawList_PushTexture(d, {_TexID = im.TextureID(sprite)})
	// a flake is at most a dot, & soft & hard, twice when it is shaken: more
	// than was reserved would write past the end
	DABS :: 5
	quads := len(items) * DABS
	im.DrawList_PrimReserve(d, i32(quads * 6), i32(quads * 4))
	used := 0
	dab :: proc(d: ^im.DrawList, c: im.Vec2, u, v: [2]f32, hard: bool, rgb: u32, a: f32, used: ^int) {
		if a < 0.01 do return
		l := f32(0.5) if hard else 0
		im.DrawList_PrimQuadUV(d, {c.x - u.x - v.x, c.y - u.y - v.y}, {c.x + u.x - v.x, c.y + u.y - v.y}, {c.x + u.x + v.x, c.y + u.y + v.y}, {c.x - u.x + v.x, c.y - u.y + v.y},
			{l, 0}, {l + 0.5, 0}, {l + 0.5, 1}, {l, 1}, col(rgb, a))
		used^ += 1
	}
	WHITE_UV :: im.Vec2{0.75, 0.5}
	for it in items {
		if it.i >= len(flakes) {
			f := facets[it.i - len(flakes)]
			c := (f.p[0] + f.p[1] + f.p[2]) / 3
			a := s.mesh * alpha * clamp01((c.y - foot) / 0.03 + 1)
			if a < 0.01 do continue
			p: [3]im.Vec2
			for q, k in f.p do p[k] = on(w, turn(w, q))
			im.DrawList_PrimQuadUV(d, p[0], p[1], p[2], p[2], WHITE_UV, WHITE_UV, WHITE_UV, WHITE_UV, col(LIT_SHADE[f.colour], a))
			used += 1
			continue
		}
		f := flakes[it.i]
		e := smooth(clamp01((s.progress * 1.8 - f.delay) / 1.1))
		q := turn(w, f.start + (f.p - f.start) * e)
		c := on(w, q)
		rgb := LIT_SHADE[f.colour]
		if f.floater {
			picked := s.pick > 0.01 && it.i == PICKED()
			u, v := turn(w, f.u) * w.s, turn(w, f.v) * w.s
			dab(d, c, {u.x, -u.y} * 1.9, {v.x, -v.y} * 1.9, false, mix(rgb, CORAL, s.pick if picked else 0), (f.alpha + (0.4 * s.pick if picked else 0)) * s.floaters * alpha, &used)
			continue
		}
		a := alpha * clamp01((f.p.y - foot) / 0.03) * clamp01((s.share - f.luck) * 12 + 1)
		if s.hole > 0.01 {
			away := linalg.length(f.p - V3{0.13, -0.14, 0.30})
			a *= 1 - s.hole * 0.93 * clamp01((0.23 - away) / 0.06)
		}
		if a < 0.01 do continue
		if s.uneven > 0.01 {
			band := math.sin(math.atan2(f.p.z, f.p.x) * 3 + f.p.y * 5)
			rgb = mix(rgb, 0xFFFFFF if band > 0 else NIGHT, s.uneven * abs(band) * (0.42 if band > 0 else 0.62))
		}
		if s.sheen > 0.01 {
			gleam := math.exp(-square((f.p.x * 0.8 + f.p.y - 0.35 * math.sin(f32(im.GetTime()) * 1.4)) * 7))
			rgb = mix(rgb, 0xFFFFFF, s.sheen * gleam * 0.8)
		}
		if s.dots > 0.01 {
			k := 1.7 * thin
			dab(d, c, {k, 0}, {0, k}, true, rgb, 0.95 * s.dots * a, &used)
		}
		if s.splats < 0.01 do continue
		u, v := turn(w, f.u) * w.s, turn(w, f.v) * w.s
		grow := (1 + (1 - e) * 1.5) * (1 + 0.5 * (1 - s.share))
		hard := f.hard * smooth(clamp01((e - 0.45) / 0.55)) * (1 - 0.8 * clamp01(s.shake))
		a *= (0.3 + 0.7 * e) * f.alpha * s.splats
		off := im.Vec2{0.016 * s.shake * w.s, 0.007 * s.shake * w.s}
		for side in 0 ..< (2 if s.shake > 0.02 else 1) {
			c := c
			if side == 1 do c.x, c.y = c.x + off.x, c.y - off.y
			else do c.x, c.y = c.x - off.x, c.y + off.y
			b := a * (1 - 0.35 * clamp01(s.shake))
			dab(d, c, {u.x, -u.y} * grow * 1.65, {v.x, -v.y} * grow * 1.65, false, rgb, b * (1 - hard), &used)
			dab(d, c, {u.x, -u.y} * grow, {v.x, -v.y} * grow, true, rgb, b * hard, &used)
		}
	}
	assert(used <= quads)
	im.DrawList_PrimUnreserve(d, i32((quads - used) * 6), i32((quads - used) * 4))
	im.DrawList_PopTexture(d)

	if s.dropped > 0.01 do for f in flakes do if f.floater {
		c := on(w, turn(w, f.p))
		u, v := turn(w, f.u) * w.s, turn(w, f.v) * w.s
		dashes(d, c, {u.x, -u.y}, {v.x, -v.y}, 7, col(LILAC, 0.55 * s.dropped * alpha), 1.1 * thin + 0.2)
	}
	if s.crop > 0.01 {
		c := on(w, turn(w, {0, foot, 0}))
		u, v := turn(w, {limit, 0, 0}) * w.s, turn(w, {0, 0, limit}) * w.s
		dashes(d, c, {u.x, -u.y}, {v.x, -v.y}, 26, col(WHITE, 0.95 * s.crop * alpha), 2 * thin + 0.3)
	}
	flights(d, w, s, alpha, thin, back = false)
	camera_way(d, w, s, alpha, thin, back = false)
	if s.pick > 0.01 {
		c := on(w, turn(w, flakes[PICKED()].p))
		k := 0.085 * w.s
		ink := col(WHITE, s.pick * alpha)
		im.DrawList_AddCircle(d, c, k, ink, 0, 2 * thin + 0.3)
		for o in ([]im.Vec2{{1, 0}, {-1, 0}, {0, 1}, {0, -1}}) do im.DrawList_AddLine(d, {c.x + o.x * k * 0.65, c.y + o.y * k * 0.65}, {c.x + o.x * k * 1.45, c.y + o.y * k * 1.45}, ink, 2 * thin + 0.3)
	}
}

// The floater the cross is on: to the right & high, where nothing hides it.
@(private = "file")
PICKED :: proc() -> int {
	@(static) at := -1
	if at >= 0 do return at
	best := min(f32)
	for f, i in flakes do if f.floater {
		v := f.p.x + 0.6 * f.p.y + 0.5 * f.p.z + 2 * linalg.length(f.u)
		if v > best do at, best = i, v
	}
	return at
}

@(private = "file")
square :: proc(x: f32) -> f32 {
	return x * x
}

@(private = "file")
dashes :: proc(d: ^im.DrawList, c: im.Vec2, u, v: [2]f32, n: int, ink: u32, thick: f32) {
	for i in 0 ..< n {
		p: [5]im.Vec2
		for &q, k in p {
			a := (f32(i) + 0.55 * f32(k) / 4) / f32(n) * math.TAU
			o := u * math.cos(a) + v * math.sin(a)
			q = {c.x + o.x, c.y + o.y}
		}
		im.DrawList_AddPolyline(d, &p[0], len(p), ink, thick)
	}
}

// The way of a film's camera, & the camera on it, looking at the mountain.
@(private = "file")
camera_way :: proc(d: ^im.DrawList, w: View, s: Scenery, alpha, thin: f32, back: bool) {
	if s.way < 0.01 do return
	at :: proc(s: Scenery, t: f32) -> V3 {
		a := -0.55 + s.way_turn * t
		p := s.way_from + (s.way_to - s.way_from) * smooth(t)
		return {math.sin(a) * p.y + s.way_aside * (2 * t - 1) + s.way_off, p.x - s.way_dip * math.sin(math.PI * t), math.cos(a) * p.y - s.way_ahead * (2 * t - 1)}
	}
	N :: 72
	last: im.Vec2
	open := false
	for i in 0 ..= N {
		q := turn(w, at(s, f32(i) / N))
		if (q.z < 0) != back {
			open = false
			continue
		}
		p := on(w, q)
		if open do im.DrawList_AddLine(d, last, p, col(WHITE, s.way * alpha * (0.3 if back else 0.9)), 1.7 * thin + 0.3)
		last, open = p, true
	}
	eye := turn(w, at(s, clamp01(s.way_at)))
	if (eye.z < 0) != back do return
	// what it sees, as a cone of light, & the camera
	c := on(w, eye)
	here := at(s, clamp01(s.way_at))
	look := V3{0.02, -0.05, 0}
	look += (V3{here.x, here.y - 0.05, here.z - 0.8} - look) * s.way_look
	to := on(w, turn(w, look))
	dir := linalg.normalize([2]f32{to.x - c.x, to.y - c.y} + 1e-4)
	side := [2]f32{-dir.y, dir.x}
	ink := s.way * alpha * (0.4 if back else 1)
	k := 0.24 * w.s
	im.DrawList_AddTriangleFilled(d, c, {c.x + (dir.x + 0.36 * side.x) * k, c.y + (dir.y + 0.36 * side.y) * k}, {c.x + (dir.x - 0.36 * side.x) * k, c.y + (dir.y - 0.36 * side.y) * k}, col(APRICOT, 0.30 * ink))
	im.DrawList_AddCircleFilled(d, c, 5.5 * thin + 1, col(WHITE, ink))
	im.DrawList_AddCircleFilled(d, c, 3.6 * thin + 0.6, col(CORAL, ink))
}

// The ways the drone flew, the half behind the mountain before it is drawn.
@(private = "file")
flights :: proc(d: ^im.DrawList, w: View, s: Scenery, alpha, thin: f32, back: bool) {
	if s.paths < 0.01 do return
	at :: proc(k: int, a: f32) -> V3 {
		HIGH := [3]f32{0.10, -0.20, 0.38}
		WIDE := [3]f32{0.64, 0.74, 0.44}
		return {math.cos(a) * WIDE[k], HIGH[k] + 0.02 * math.sin(a * 2 + f32(k)), math.sin(a) * WIDE[k]}
	}
	for k in 0 ..< 3 {
		on_ := clamp01(s.paths - f32(k)) * alpha
		if on_ < 0.01 do continue
		ink := col(WHITE, on_ * (0.35 if back else 0.95))
		N :: 96
		last: im.Vec2
		open := false
		for i in 0 ..= N {
			q := turn(w, at(k, f32(i) / N * math.TAU))
			if (q.z < 0) != back {
				open = false
				continue
			}
			p := on(w, q)
			if open do im.DrawList_AddLine(d, last, p, ink, 1.6 * thin + 0.2)
			last, open = p, true
		}
		n := int(s.shots + 0.5)
		for i in 0 ..< n {
			q := turn(w, at(k, (f32(i) + 0.3 * f32(k)) / f32(n) * math.TAU))
			if (q.z < 0) != back do continue
			p := on(w, q)
			k8 := i % 8 == 4
			if k8 && s.held > 0.5 {
				im.DrawList_AddCircleFilled(d, p, 4.6 * thin + 0.6, col(INDIGO, on_))
				im.DrawList_AddCircle(d, p, 4.6 * thin + 0.6, col(CORAL, on_ * (0.5 if back else 1)), 0, 2 * thin)
			} else {
				im.DrawList_AddCircleFilled(d, p, 3.4 * thin + 0.5, col(APRICOT, on_ * (0.45 if back else 1)))
			}
		}
		if k > 0 && s.joined > 0.01 do for i in 0 ..< 10 {
			a := f32(i) / 10 * math.TAU
			p, q := turn(w, at(0, a)), turn(w, at(k, a))
			if (p.z < 0) != back do continue
			im.DrawList_AddLine(d, on(w, p), on(w, q), col(LILAC, s.joined * on_ * (0.2 if back else 0.55)), 1)
		}
	}
	if !back && s.hole > 0.01 {
		// from the photos that would have to be there
		spot := on(w, turn(w, {0.13, -0.14, 0.30}))
		for a in ([]f32{0.75, 1.1, 1.5}) {
			p := on(w, turn(w, at(0, a)))
			im.DrawList_AddLine(d, p, spot, col(CORAL, 0.9 * s.hole * alpha), 1.5 * thin + 0.2)
			im.DrawList_AddCircleFilled(d, p, 4 * thin + 0.5, col(CORAL, s.hole * alpha))
		}
		im.DrawList_AddCircle(d, spot, 0.05 * w.s, col(WHITE, s.hole * alpha), 0, 2 * thin)
	}
}
