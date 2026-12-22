package cpu

// Training a capture from COLMAP's points alone (stage 6b): the starting
// cloud, and 3DGS-MCMC's densification (Kheradmand et al. 2024, "3D Gaussian
// Splatting as Markov Chain Monte Carlo"), with gsplat's MCMC settings. The
// GPU's side (train/fit.odin's Adam: the noise and the regularisers) is
// checked against mcmc_adam_step; the refine (relocate and add) runs here on
// the parameters read back every MCMC_REFINE_EVERY steps.
//
// The cap. Every buffer is made for MCMC_CAP splats once; the live ones are
// the first `live` slots, the rest are not drawn and not trained. A refine
// moves the dead (opacity <= MCMC_MIN_OPACITY) onto live splats picked by
// opacity, and grows the live count by MCMC_GROW up to the cap. Splitting a
// splat into copies keeps what it draws: the copies share an opacity o' with
// 1 - (1 - o')^N = o, and a scale whose 1-D profile, composited N times, has
// the original's integral (mcmc_relocation).
//
// Layout. The refine works on the GPU's records as they are read back: 16
// f32 per splat (Train_Splat_32: position, opacity logit, log scale, pad,
// rotation x y z w, colour, pad), and Adam's m and v in the same layout.

import "core:math"
import "core:math/linalg"
import "core:math/rand"
import "core:slice"

MCMC_INIT_OPACITY :: 0.5   // gsplat's MCMC init_opa
MCMC_INIT_SCALE :: 0.1     // times the root mean square distance to the 3 nearest points (gsplat's init_scale)
MCMC_MIN_OPACITY :: 0.005  // dead at or under this; also the least a relocated opacity gets
MCMC_GROW :: 0.05          // live splats added per refine, of the live
MCMC_REFINE_EVERY :: 100
MCMC_REFINE_START :: 500   // gsplat: refine_start_iter
MCMC_REFINE_STOP :: 25000  // of 30,000 steps; a run of other length stops at the same share
MCMC_NOISE_LR :: 5e5       // the position noise, times the position's rate
MCMC_OPACITY_REG :: 0.01   // + this times the mean opacity, over the live splats
MCMC_SCALE_REG :: 0.01     // + this times the mean scale, over the live splats' axes
MCMC_N_MAX :: 51           // copies of one splat in one relocation, at most (gsplat's n_max)

// the GPU record's floats (Train_Splat_32)
R_POS :: 0
R_OPACITY :: 3
R_LOG_SCALE :: 4
R_ROT :: 8
R_COLOUR :: 12

Record :: [16]f32

// The share of a run that refines: MCMC_REFINE_STOP of 30,000.
mcmc_refine_stop :: proc(steps: int) -> int {
	return steps * MCMC_REFINE_STOP / 30000
}

// whether a refine follows step s (counted from 1)
mcmc_refine_due :: proc(s, steps: int) -> bool {
	return s % MCMC_REFINE_EVERY == 0 && s > MCMC_REFINE_START && s <= mcmc_refine_stop(steps)
}

// ---------------------------------------------------------------------------
// the starting cloud

// Each point's mean squared distance to its 3 nearest others (3DGS's
// distCUDA2, gsplat's knn), at least 1e-7, by a k-d tree.
mean_sq_dist_3nn :: proc(pts: [][3]f64, allocator := context.allocator) -> []f64 {
	n := len(pts)
	out := make([]f64, n, allocator)
	if n < 2 {
		for &o in out do o = 1
		return out
	}
	best := nearest3_sq(pts)
	defer delete(best)
	for b3, i in best {
		k := 0
		sum: f64
		for b in b3 do if b < math.F64_MAX {
			sum += b
			k += 1
		}
		out[i] = max(sum / f64(max(k, 1)), 1e-7)
	}
	return out
}

// Each point's squared distances to its 3 nearest others, ascending, by a
// k-d tree; F64_MAX where there are fewer than 3 others. (0060: Brush's start
// takes the 2 nearest, mean_sq_dist_3nn the 3.)
nearest3_sq :: proc(pts: [][3]f64, allocator := context.allocator) -> [][3]f64 {
	n := len(pts)
	out := make([][3]f64, n, allocator)
	for &o in out do o = {math.F64_MAX, math.F64_MAX, math.F64_MAX}
	if n < 2 do return out
	idx := make([]i32, n)
	defer delete(idx)
	for i in 0 ..< n do idx[i] = i32(i)
	axis := make([]u8, n) // the split axis of the node at each slot of idx
	defer delete(axis)
	kd_build(pts, idx, axis, 0, n)
	for i in 0 ..< n do kd_query(pts, idx, axis, 0, n, pts[i], i32(i), &out[i])
	return out
}

// the node of idx[lo:hi] is its middle slot, split on the axis of the widest
// spread; the halves on either side are its children
@(private = "file")
kd_build :: proc(pts: [][3]f64, idx: []i32, axis: []u8, lo, hi: int) {
	if hi - lo <= 1 do return
	mn := [3]f64{math.F64_MAX, math.F64_MAX, math.F64_MAX}
	mx := -mn
	for k in lo ..< hi {
		p := pts[idx[k]]
		for a in 0 ..< 3 {
			mn[a] = min(mn[a], p[a])
			mx[a] = max(mx[a], p[a])
		}
	}
	d := mx - mn
	ax := 0
	if d[1] > d[ax] do ax = 1
	if d[2] > d[ax] do ax = 2
	mid := (lo + hi) / 2
	kd_select(pts, idx[lo:hi], mid - lo, ax)
	axis[mid] = u8(ax)
	kd_build(pts, idx, axis, lo, mid)
	kd_build(pts, idx, axis, mid + 1, hi)
}

// quickselect: s[k] holds the k-th smallest on axis ax, smaller ones before it
@(private = "file")
kd_select :: proc(pts: [][3]f64, s: []i32, k, ax: int) {
	lo, hi := 0, len(s) - 1
	for hi > lo {
		pivot := pts[s[(lo + hi) / 2]][ax]
		i, j := lo, hi
		for i <= j {
			for pts[s[i]][ax] < pivot do i += 1
			for pts[s[j]][ax] > pivot do j -= 1
			if i <= j {
				s[i], s[j] = s[j], s[i]
				i += 1
				j -= 1
			}
		}
		if k <= j do hi = j
		else if k >= i do lo = i
		else do return
	}
}

@(private = "file")
kd_query :: proc(pts: [][3]f64, idx: []i32, axis: []u8, lo, hi: int, q: [3]f64, self: i32, best: ^[3]f64) {
	if hi <= lo do return
	mid := (lo + hi) / 2
	p := idx[mid]
	if p != self {
		d := pts[p] - q
		d2 := d.x * d.x + d.y * d.y + d.z * d.z
		if d2 < best[2] {
			// keep best sorted ascending
			if d2 < best[0] do best^ = {d2, best[0], best[1]}
			else if d2 < best[1] do best^ = {best[0], d2, best[1]}
			else do best[2] = d2
		}
	}
	if hi - lo == 1 do return
	ax := int(axis[mid])
	diff := q[ax] - pts[p][ax]
	near_lo, near_hi, far_lo, far_hi := lo, mid, mid + 1, hi
	if diff > 0 do near_lo, near_hi, far_lo, far_hi = mid + 1, hi, lo, mid
	kd_query(pts, idx, axis, near_lo, near_hi, q, self, best)
	if diff * diff < best[2] do kd_query(pts, idx, axis, far_lo, far_hi, q, self, best)
}

// COLMAP's points as the starting splats, in the viewer's frame: the point's
// colour, a sphere MCMC_INIT_SCALE times the root mean square distance to its
// 3 nearest points, opacity MCMC_INIT_OPACITY. Over max_n points, a random
// max_n of them (seeded); the distances are taken over all of them.
points_to_splats :: proc(points: []Colmap_Point, max_n: int, seed: u64 = 1, allocator := context.allocator) -> []Packed_Splat {
	n := len(points)
	pts := make([][3]f64, n)
	defer delete(pts)
	for p, i in points do pts[i] = colmap_point_rub(p.xyz)
	d2 := mean_sq_dist_3nn(pts)
	defer delete(d2)
	order := points_subset(n, max_n, seed)
	defer delete(order)
	out := make([]Packed_Splat, len(order), allocator)
	a := u32(to_u8(MCMC_INIT_OPACITY))
	for i, k in order {
		s := f16(clamp(MCMC_INIT_SCALE * math.sqrt(d2[i]), 1e-4, 1e3))
		c := points[i].rgb
		out[k] = {
			pos   = {f32(pts[i].x), f32(pts[i].y), f32(pts[i].z)},
			rgba  = u32(c[0]) | u32(c[1]) << 8 | u32(c[2]) << 16 | a << 24,
			rot   = {0, 0, 0, 1},
			scale = {s, s, s, 0},
		}
	}
	return out
}

// The points a start keeps: all of them, or over max_n a random max_n
// (seeded), in their order. (Factored out in 0060 for Brush's start.)
points_subset :: proc(n, max_n: int, seed: u64) -> []int {
	order := make([]int, n)
	for i in 0 ..< n do order[i] = i
	if max_n > 0 && n > max_n {
		r := rand.create(seed)
		gen := rand.default_random_generator(&r)
		rand.shuffle(order, gen)
		slice.sort(order[:max_n])
		return order[:max_n] // the allocation's start: delete frees it all
	}
	return order
}

// ---------------------------------------------------------------------------
// the noise and the regularisers: the GPU's Adam (train/fit.odin) step for step

// PCG's output hash, as the shader's
pcg :: #force_inline proc "contextless" (v: u32) -> u32 {
	s := v * 747796405 + 2891336453
	w := ((s >> ((s >> 28) + 4)) ~ s) * 277803737
	return (w >> 22) ~ w
}

// a uniform in (0, 1) for splat i, step t, draw k: exact in f32 as in f64
noise_uniform :: proc "contextless" (i, t, k, seed: u32) -> f64 {
	h := pcg(i ~ pcg(t ~ pcg(k + seed)))
	return (f64(h >> 8) + 0.5) / 16777216
}

// three standard normals for splat i at step t (Box-Muller)
noise_normal3 :: proc "contextless" (i, t, seed: u32) -> [3]f64 {
	u0, u1 := noise_uniform(i, t, 0, seed), noise_uniform(i, t, 1, seed)
	u2, u3 := noise_uniform(i, t, 2, seed), noise_uniform(i, t, 3, seed)
	r1 := math.sqrt(-2 * math.ln(u0))
	r2 := math.sqrt(-2 * math.ln(u2))
	return {r1 * math.cos(2 * math.PI * u1), r1 * math.sin(2 * math.PI * u1), r2 * math.cos(2 * math.PI * u3)}
}

// The scene's size. gsplat trains in a world scaled so the cameras' radius
// is about 1, and its settings are for that world. The noise is a rate (in
// metres here: 1.6e-4 times the radius R) times a covariance (m²), so in
// metres it is the normalised world's noise times R²/R = R... over R² of
// ours: noise = lr noise_lr Σ / R². The scale regulariser is on the scale in
// the normalised world, s / R. Unnormalised, home (R about 37 m) had noise
// about 1,000 times gsplat's for its splats: 2.65 M of 3 M splats died
// between refines, every refine.
Mcmc :: struct {
	visible_only: bool, // Adam skips the splats the view culls: m and v unchanged
	opacity_reg:  f64,
	scale_reg:    f64,
	noise_lr:     f64,  // 0: no noise; with brush_noise Brush's weight (BRUSH_NOISE_WEIGHT)
	brush_noise:  bool, // 0061: Brush's noise instead (cpu.brush_noise): the view's splats, (1 - o)^150, isotropic, clamped
	noise_clamp:  f64,  // brush_noise: each axis within +- this (Brush: the box's median size)
	noise_rate:   f64,  // brush_noise: the position rate it scales by; 0: the Adam's (the check sets one with every rate 0)
	radius:       f64,  // the scene's: the cameras' radius as the position's rate (cpu.adam_default's extent); 0 counts as 1
	seed:         u32,
}

mcmc_default :: proc(radius: f64, seed: u32 = 1) -> Mcmc {
	return {visible_only = true, opacity_reg = MCMC_OPACITY_REG, scale_reg = MCMC_SCALE_REG, noise_lr = MCMC_NOISE_LR, radius = radius, seed = seed}
}

@(private = "file")
mcmc_radius :: proc(mc: Mcmc) -> f64 {
	return mc.radius if mc.radius > 0 else 1
}

// the noise's factor on fade Σ ε: the position's rate times noise_lr over R²
mcmc_noise_factor :: proc(mc: Mcmc, lr_position: f64) -> f64 {
	if mc.brush_noise do return mc.noise_lr * (mc.noise_rate if mc.noise_rate > 0 else lr_position)
	r := mcmc_radius(mc)
	return lr_position * mc.noise_lr / (r * r)
}

// the scale regulariser's factor on e^s, per log scale: over the live
// splats' 3 axes, on the scale over R
mcmc_scale_reg :: proc(mc: Mcmc, live: int) -> f64 {
	return mc.scale_reg / (f64(3 * max(live, 1)) * mcmc_radius(mc))
}

sigmoid64 :: proc(x: f64) -> f64 {
	return 1 / (1 + math.exp(-x))
}

// The noise one splat's position gets after its Adam update (3DGS-MCMC's
// add_noise): Σ ε times factor (mcmc_noise_factor), faded by
// sigmoid(-100 (o - 0.005)), so only the nearly transparent wander. p is
// Train_Splat's order (TRAIN_PARAMS).
mcmc_noise :: proc(p: []f64, factor: f64, i, t, seed: u32) -> [3]f64 {
	o := sigmoid64(p[10])
	fade := sigmoid64(-100 * (o - MCMC_MIN_OPACITY))
	q := [4]f64{p[6], p[7], p[8], p[9]}
	ql := math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
	q /= ql
	x, y, z, w := q.x, q.y, q.z, q.w
	R := matrix[3, 3]f64{
		1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
		2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
		2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
	}
	s := [3]f64{math.exp(p[3]), math.exp(p[4]), math.exp(p[5])}
	M := R * matrix[3, 3]f64{s.x, 0, 0, 0, s.y, 0, 0, 0, s.z}
	sigma := M * linalg.transpose(M)
	e := noise_normal3(i, t, seed)
	return (factor * fade) * (sigma * e)
}

// Adam's step t (from 1) for the first `live` splats with 3DGS-MCMC's
// additions, in the order the GPU takes them: per splat, unless frozen,
// - if the view sees it (or not visible_only): the regularisers' gradients
//   added (opacity_reg/live times dσ/dlogit, mcmc_scale_reg times e^s),
//   then Adam as adam_step;
// - then the noise on its position, from the parameters Adam left.
// visible and frozen are per splat (nil: all visible, none frozen). With
// Brush's noise (mc.brush_noise), visible is the splats the forward drew
// (blend_forward's drawn), as the GPU's noise gate takes tb.drawn.

mcmc_adam_step :: proc(a: Adam, mc: Mcmc, t: int, live: int, params, grads, m, v: []f64, visible, frozen: []bool) {
	P :: TRAIN_PARAMS
	lr := adam_rates(a)
	bc1 := 1 - math.pow(a.beta1, f64(t))
	bc2 := 1 - math.pow(a.beta2, f64(t))
	for i in 0 ..< live {
		if frozen != nil && frozen[i] do continue
		p := params[i * P:][:P]
		o_before := sigmoid64(p[10]) // Brush's noise fades by the forward's opacity
		if !mc.visible_only || visible == nil || visible[i] {
			g: [P]f64
			copy(g[:], grads[i * P:][:P])
			o := sigmoid64(p[10])
			g[10] += mc.opacity_reg / f64(live) * o * (1 - o)
			for k in 3 ..< 6 do g[k] += mcmc_scale_reg(mc, live) * math.exp(p[k])
			for j in 0 ..< P {
				if a.brush_colour && j >= 11 do break // 0072: as adam_step, below
				k := i * P + j
				m[k] = a.beta1 * m[k] + (1 - a.beta1) * g[j]
				v[k] = a.beta2 * v[k] + (1 - a.beta2) * g[j] * g[j]
				p[j] -= lr[j] * (m[k] / bc1) / (math.sqrt(v[k] / bc2) + a.eps)
				if j >= 11 && !a.free_colour do p[j] = clamp(p[j], 0, 1) // as adam_step
			}
			if a.brush_colour do adam_colour_mini(a, t, p[11:14], g[11:14], m[i * P + 11:][:3], v[i * P + 11:][:3])
		}
		if mc.noise_lr > 0 && mc.brush_noise {
			if visible == nil || visible[i] {
				d := brush_noise(o_before, mcmc_noise_factor(mc, a.lr_position), mc.noise_clamp, u32(i), u32(t), mc.seed)
				for k in 0 ..< 3 do p[k] += d[k]
			}
		} else if mc.noise_lr > 0 {
			d := mcmc_noise(p, mcmc_noise_factor(mc, a.lr_position), u32(i), u32(t), mc.seed)
			for k in 0 ..< 3 do p[k] += d[k]
		}
	}
}

// ---------------------------------------------------------------------------
// the refine

// N copies of a splat of opacity o: their opacity, and the factor on its
// scale (gsplat's compute_relocation, n clamped to MCMC_N_MAX).
mcmc_relocation :: proc(o: f64, copies: int) -> (new_o, coeff: f64) {
	n := clamp(copies, 1, MCMC_N_MAX)
	new_o = 1 - math.pow(1 - o, 1 / f64(n))
	// Σ_{j=1..n} C(n, j) (-1)^(j+1) o'^j / √j: the hockey stick of gsplat's
	// double sum
	denom: f64
	c := 1.0 // C(n, j)
	for j in 1 ..= n {
		c = c * f64(n - j + 1) / f64(j)
		sign := 1.0 if j % 2 == 1 else -1.0
		denom += sign * c * math.pow(new_o, f64(j)) / math.sqrt(f64(j))
	}
	coeff = o / denom
	return
}

Refine_Stats :: struct {
	live_before, dead, added, live: int,
	// why splats die (summed over refines for the log):
	dead_untouched: int, // dead with m and v all 0: Adam never updated them since they were made
	dead_floor:     int, // dead at the relocation's floor (opacity >= 0.0049): made dead, not driven there
	born:           int, // slots written: sources and their copies
	born_low:       int, // of those, at opacity under 0.01
	clamped:        int, // sources picked more than MCMC_N_MAX - 1 times (their copies too opaque)
	max_picks:      int,
	o10, o50, o90:  f64, // the live's opacity before the refine (a sample)
	// splats with a parameter or a moment not finite: moved like the dead,
	// never a source (one NaN weight made the sum NaN, and every pick went to
	// the last candidate: home, 2.2 M copies of one splat a refine)
	broken:         int,
	broken_by:      [6]int, // position, opacity, scale, rotation, colour, m or v
}

BROKEN_NAMES :: [6]string{"position", "opacity", "scale", "rotation", "colour", "m or v"}

// which of a splat's parts are not finite (bits by BROKEN_NAMES)
@(private = "file")
broken_parts :: proc(p, m, v: Record) -> (bits: u8) {
	fin :: proc(x: f32) -> bool {return !math.is_nan(x) && !math.is_inf(x)}
	for k in 0 ..< 3 do if !fin(p[R_POS + k]) do bits |= 1
	if !fin(p[R_OPACITY]) do bits |= 2
	for k in 0 ..< 3 do if !fin(p[R_LOG_SCALE + k]) do bits |= 4
	for k in 0 ..< 4 do if !fin(p[R_ROT + k]) do bits |= 8
	if p[R_ROT] == 0 && p[R_ROT + 1] == 0 && p[R_ROT + 2] == 0 && p[R_ROT + 3] == 0 do bits |= 8
	for k in 0 ..< 3 do if !fin(p[R_COLOUR + k]) do bits |= 16
	for k in 0 ..< 16 do if !fin(m[k]) || !fin(v[k]) do bits |= 32
	return
}

// adds a refine's stats into a sum for the log (quantiles: the last's)
refine_stats_add :: proc(sum: ^Refine_Stats, r: Refine_Stats) {
	sum.dead += r.dead
	sum.added += r.added
	sum.live = r.live
	sum.dead_untouched += r.dead_untouched
	sum.dead_floor += r.dead_floor
	sum.born += r.born
	sum.born_low += r.born_low
	sum.clamped += r.clamped
	sum.max_picks = max(sum.max_picks, r.max_picks)
	sum.o10, sum.o50, sum.o90 = r.o10, r.o50, r.o90
	sum.broken += r.broken
	for k in 0 ..< 6 do sum.broken_by[k] += r.broken_by[k]
}

@(private = "file")
logit :: proc(o: f64) -> f64 {
	return math.ln(o / (1 - o))
}

// picks k of cands with replacement, each with probability its weight's share
@(private = "file")
sample_by :: proc(cands: []int, weight: []f64, k: int, gen: rand.Generator) -> []int {
	cdf := make([]f64, len(cands))
	defer delete(cdf)
	sum: f64
	for c, j in cands {
		sum += weight[c]
		cdf[j] = sum
	}
	out := make([]int, k)
	for &o in out {
		u := rand.float64(gen) * sum
		// the first j with cdf[j] > u
		lo, hi := 0, len(cdf) - 1
		for lo < hi {
			mid := (lo + hi) / 2
			if cdf[mid] > u do hi = mid
			else do lo = mid + 1
		}
		o = cands[lo]
	}
	return out
}

// Splits each picked splat into itself and copies into the slots `into`
// (picks[j] is copied to into[j]); their m and v cleared.
@(private = "file")
split_into :: proc(params, m, v: []Record, picks, into: []int, st: ^Refine_Stats, moves: ^[dynamic][2]i32 = nil) {
	count := make(map[int]int)
	defer delete(count)
	for s in picks do count[s] += 1
	for s, c in count {
		o := sigmoid64(f64(params[s][R_OPACITY]))
		no, coeff := mcmc_relocation(o, c + 1)
		no = clamp(no, MCMC_MIN_OPACITY, 1 - 1.1920929e-7)
		st.born += c + 1
		if no < 0.01 do st.born_low += c + 1
		if c + 1 > MCMC_N_MAX do st.clamped += 1
		st.max_picks = max(st.max_picks, c)
		params[s][R_OPACITY] = f32(logit(no))
		for k in 0 ..< 3 do params[s][R_LOG_SCALE + k] += f32(math.ln(coeff))
		m[s] = {}
		v[s] = {}
	}
	for s, j in picks {
		d := into[j]
		params[d] = params[s]
		m[d] = {}
		v[d] = {}
		if moves != nil do append(moves, [2]i32{i32(s), i32(d)})
	}
}

// One refine on the read-back records: the dead moved onto live splats picked
// by opacity, then MCMC_GROW more up to cap. Returns the new live count.
// moves (0059): every copy, by phase, for the SH that live beside the records.
mcmc_refine :: proc(params, m, v: []Record, live, cap: int, gen: rand.Generator, moves: ^Refine_Moves = nil) -> (st: Refine_Stats) {
	st.live_before = live
	opac := make([]f64, live)
	defer delete(opac)
	dead, alive: [dynamic]int
	defer delete(dead)
	defer delete(alive)
	for i in 0 ..< live {
		if bits := broken_parts(params[i], m[i], v[i]); bits != 0 {
			st.broken += 1
			for k in 0 ..< 6 do if bits & (1 << u8(k)) != 0 do st.broken_by[k] += 1
			opac[i] = 0
			append(&dead, i)
			continue
		}
		opac[i] = sigmoid64(f64(params[i][R_OPACITY]))
		if opac[i] <= MCMC_MIN_OPACITY do append(&dead, i)
		else do append(&alive, i)
	}
	st.dead = len(dead)
	for d in dead {
		if m[d] == {} && v[d] == {} do st.dead_untouched += 1
		if opac[d] >= 0.0049 do st.dead_floor += 1
	}
	{
		// quantiles of a sample of the live
		step := max(1, live / 65536)
		smp: [dynamic]f64
		defer delete(smp)
		for i := 0; i < live; i += step do append(&smp, opac[i])
		slice.sort(smp[:])
		if len(smp) > 0 {
			st.o10, st.o50, st.o90 = smp[len(smp) / 10], smp[len(smp) / 2], smp[len(smp) * 9 / 10]
		}
	}
	if len(dead) > 0 && len(alive) > 0 {
		picks := sample_by(alive[:], opac, len(dead), gen)
		defer delete(picks)
		split_into(params, m, v, picks, dead[:], &st, &moves.phase[0] if moves != nil else nil)
	}
	target := min(cap, int(f64(live) * (1 + MCMC_GROW)))
	st.live = live
	if target > live {
		for i in 0 ..< live {
			opac[i] = sigmoid64(f64(params[i][R_OPACITY]))
			if !(opac[i] >= 0) do opac[i] = 0 // not finite: never a source
		}
		all := make([]int, live)
		defer delete(all)
		for i in 0 ..< live do all[i] = i
		picks := sample_by(all, opac, target - live, gen)
		defer delete(picks)
		into := make([]int, target - live)
		defer delete(into)
		for j in 0 ..< len(into) do into[j] = live + j
		split_into(params, m, v, picks, into, &st, &moves.phase[1] if moves != nil else nil)
		st.added = target - live
		st.live = target
	}
	return
}
