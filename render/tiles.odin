package render

// The compute tile rasteriser: the soft splat draw without the hardware's
// triangles, after Brush's approach. Per frame, after the project pass and
// the depth sort (far to near):
//   count    each splat, in depth order: how many 16 x 16 tiles its box of
//            kept pixels touches (cpu.splat_extent, cpu.tile_rect)
//   scan     prefix sum of those counts: where each splat's pairs start;
//            the total goes to pair_args, clamped to the capacity
//   emit     one (tile, slot) pair per tile touched, in depth order
//   sort     the pairs by tile only, stably, so each tile's list stays far
//            to near (the same radix sort, on as few bits as the tile
//            count needs)
//   ranges   where each tile's list starts and ends
//   raster   one 16 x 16 workgroup per tile walks its list near to far in
//            batches of 256 splats held in workgroup memory, blends front to
//            back with transmittance, and stops once every pixel of the tile
//            is opaque (T < 1e-4). Each batch is split into sixteen ordered
//            lists, one per 4 x 4 sub-tile, of the entries whose box
//            touches it; a thread walks only its own sub-tile's list.
// The image goes to a storage texture that a full-screen triangle copies to
// the surface. cpu.raster_reference is the same soft draw, far to near with
// no tiles; --check compares the two.

import "core:fmt"
import "core:math/bits"
import "core:strings"

import "vendor:wgpu"

import "../cpu"
import "../check"
import "../../owgpu/gpu"

// Pairs the buffers hold per projected splat. Splats in the orbit view are
// mostly a few pixels across and touch 1 to 4 tiles; an overflow is counted
// and shown rather than written past the end.
PAIRS_PER_SPLAT :: 4
PAIRS_LEAST :: 2 << 20 // a small scene seen from close by wants many more a splat: without this the lower tiles went missing

TILES_WGSL :: `
struct Projected {
	ndc: vec2<f32>,
	conic_a: f32,
	conic_b: f32,
	conic_c: f32,
	radius: f32,
	rgba: u32,
	depth: f32,
}

struct Tile_Params {
	screen: vec2<f32>,
	tiles_x: u32,
	tiles_y: u32,
	capacity: u32,
	n_max: u32,
	_a: u32,
	_b: u32,
	background: vec4<f32>,
}

@group(0) @binding(0) var<uniform> TP: Tile_Params;
@group(0) @binding(1) var<storage, read> draw_args: array<u32>;   // [1] visible splats
@group(0) @binding(2) var<storage, read> projected: array<Projected>;
@group(0) @binding(3) var<storage, read> order: array<u32>;       // slots, far to near
@group(0) @binding(4) var<storage, read_write> offsets: array<u32>; // tiles per splat, then scanned
@group(0) @binding(5) var<storage, read> scan_total: array<u32>;
@group(0) @binding(6) var<storage, read_write> pair_args: array<u32>; // [1] pairs used, [2] pairs wanted
@group(0) @binding(7) var<storage, read_write> pair_keys: array<u32>;
@group(0) @binding(8) var<storage, read_write> pair_vals: array<u32>;
@group(0) @binding(9) var<storage, read_write> ranges: array<u32>;   // [2 tile], [2 tile + 1]
@group(0) @binding(10) var out_image: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(11) var<storage, read> rects: array<vec2<u32>>; // per slot, from the project pass
// binding 12, the fragment counts, is declared only by the counting build (STATS_CODE)

fn linear_id(gid: vec3<u32>, nwg: vec3<u32>) -> u32 {
	return gid.x + gid.y * nwg.x * 256u;
}

fn centre_px(p: Projected) -> vec2<f32> {
	return vec2<f32>((p.ndc.x + 1.0) * 0.5 * TP.screen.x, (1.0 - p.ndc.y) * 0.5 * TP.screen.y);
}

// cpu.splat_extent: half-extents of the box holding every pixel the soft
// draw keeps (inside the quad, alpha >= 1/255); zero if none.
fn splat_extent(p: Projected) -> vec2<f32> {
	let opacity = f32(p.rgba >> 24u) / 255.0;
	if (opacity * 255.0 <= 1.0) { return vec2<f32>(0.0); }
	let det = p.conic_a * p.conic_c - p.conic_b * p.conic_b;
	if (det <= 0.0) { return vec2<f32>(p.radius); }
	let m = sqrt(2.0 * log(255.0 * opacity));
	let e = vec2<f32>(m * sqrt(p.conic_c / det), m * sqrt(p.conic_a / det)) * 1.001 + 1e-3;
	return min(e, vec2<f32>(p.radius));
}

// cpu.tile_rect
fn tile_rect(c: vec2<f32>, e: vec2<f32>) -> vec4<i32> {
	let x0 = max(i32(floor((c.x - e.x) / 16.0)), 0);
	let y0 = max(i32(floor((c.y - e.y) / 16.0)), 0);
	let x1 = min(i32(floor((c.x + e.x) / 16.0)), i32(TP.tiles_x) - 1);
	let y1 = min(i32(floor((c.y + e.y) / 16.0)), i32(TP.tiles_y) - 1);
	return vec4<i32>(x0, y0, x1, y1);
}

@compute @workgroup_size(256)
// count_tiles and count_folded run over the sorted splats only (dispatched
// indirectly on the count): what lies in offsets past it is stale, and
// finish_count does not read the scan's total but its value at the count.
fn count_tiles(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = linear_id(gid, nwg);
	if (i >= draw_args[1]) { return; }
	var n = 0u;
	let p = projected[order[i]];
	let e = splat_extent(p);
	let r = tile_rect(centre_px(p), e);
	if (e.x > 0.0 && r.z >= r.x && r.w >= r.y) { n = u32((r.z - r.x + 1) * (r.w - r.y + 1)); }
	offsets[i] = n;
}

// Bin_Variant.Folded: the project pass already found each slot's tiles.
fn rect_unpack(r: vec2<u32>) -> vec4<i32> {
	return vec4<i32>(i32(r.x & 0xffffu), i32(r.x >> 16u), i32(r.y & 0xffffu), i32(r.y >> 16u));
}

@compute @workgroup_size(256)
fn count_folded(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = linear_id(gid, nwg);
	if (i >= draw_args[1]) { return; }
	var n = 0u;
	let r = rect_unpack(rects[order[i]]);
	if (r.z >= r.x && r.w >= r.y) { n = u32((r.z - r.x + 1) * (r.w - r.y + 1)); }
	offsets[i] = n;
}

@compute @workgroup_size(256)
fn emit_folded(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = linear_id(gid, nwg);
	if (i >= draw_args[1]) { return; }
	let slot = order[i];
	let r = rect_unpack(rects[slot]);
	var at = offsets[i];
	for (var y = r.y; y <= r.w; y++) {
		for (var x = r.x; x <= r.z; x++) {
			if (at < TP.capacity) {
				pair_keys[at] = u32(y) * TP.tiles_x + u32(x);
				pair_vals[at] = slot;
			}
			at++;
		}
	}
}

@compute @workgroup_size(1)
fn finish_count() {
	// the exclusive sum at the count is the pairs of the sorted splats;
	// with every slot sorted it is the scan's total
	let v = draw_args[1];
	var wanted = scan_total[0];
	if (v < TP.n_max) { wanted = offsets[v]; }
	pair_args[0] = 0u;
	pair_args[1] = min(wanted, TP.capacity);
	pair_args[2] = wanted;
}

@compute @workgroup_size(256)
fn emit(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = linear_id(gid, nwg);
	if (i >= draw_args[1]) { return; }
	let slot = order[i];
	let p = projected[slot];
	let e = splat_extent(p);
	if (e.x <= 0.0) { return; } // counted as 0
	let r = tile_rect(centre_px(p), e);
	var at = offsets[i];
	for (var y = r.y; y <= r.w; y++) {
		for (var x = r.x; x <= r.z; x++) {
			if (at < TP.capacity) {
				pair_keys[at] = u32(y) * TP.tiles_x + u32(x);
				pair_vals[at] = slot;
			}
			at++;
		}
	}
}

@compute @workgroup_size(256)
fn find_ranges(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let j = linear_id(gid, nwg);
	let m = pair_args[1];
	if (j >= m) { return; }
	let tile = pair_keys[j];
	if (j == 0u || pair_keys[j - 1u] != tile) { ranges[2u * tile] = j; }
	if (j + 1u == m || pair_keys[j + 1u] != tile) { ranges[2u * tile + 1u] = j + 1u; }
}

// The raster is built from this text once per variant (Raster_Variant):
// BATCH entries are held in workgroup memory at a time, and each tile is
// split into sub-tiles of SUBW x SUBW pixels with an ordered list per
// sub-tile; SUBW 16 is no lists, every thread walking the whole batch.
const BATCH: u32 = {{BATCH}}u;
const SUBW: u32 = {{SUBW}}u;
const SUBX: u32 = 16u / SUBW;          // sub-tiles per row
const NSUB: u32 = SUBX * SUBX;         // sub-tiles per tile: 16, 4 or 1
const LANES: u32 = (NSUB + 2u) / 3u;   // words of packed counters per entry
// The counting build (--stats, --check): each thread counts in registers what
// it loaded, walked and blended; the workgroup adds them up once at the end.
// Lines marked [count] exist only in that build: tiles_wgsl drops them from
// the timed one, which compiles from the same text as before the count.
{{STATS_CODE}}

var<workgroup> b_centre: array<vec2<f32>, BATCH>;
var<workgroup> b_conic: array<vec4<f32>, BATCH>; // a, b, c, -
var<workgroup> b_ext: array<vec2<f32>, BATCH>;
var<workgroup> b_rgba: array<u32, BATCH>;
// Per batch, NSUB ordered lists of batch indices, one per sub-tile: list s
// holds, near to far, the entries whose box touches sub-tile s. An entry's
// place in list s is how many earlier entries also touch s: a prefix sum
// over the batch of NSUB counters, packed three to a word (10 bits each; a
// batch has at most 256 entries). Indices are 8 bits, four to a word.
var<workgroup> b_cnt: array<u32, BATCH * LANES>;              // [entry * LANES + lane]
var<workgroup> b_list: array<atomic<u32>, NSUB * BATCH / 4u>; // [(sub * BATCH + i) / 4], byte (i % 4)
var<workgroup> b_len: array<u32, NSUB>;
var<workgroup> r_lo: u32;
var<workgroup> r_hi: u32;
var<workgroup> done_now: u32;
var<workgroup> done_count: atomic<u32>;

fn sub_mask(c: vec2<f32>, e: vec2<f32>, origin: vec2<f32>) -> u32 {
	// sub-tiles whose pixel centres the box can reach
	var xm = 0u;
	var ym = 0u;
	for (var q = 0u; q < SUBX; q++) {
		let lo = origin + vec2<f32>(f32(q * SUBW) + 0.5);
		let hi = lo + vec2<f32>(f32(SUBW - 1u));
		if (c.x + e.x >= lo.x && c.x - e.x <= hi.x) { xm = xm | (1u << q); }
		if (c.y + e.y >= lo.y && c.y - e.y <= hi.y) { ym = ym | (1u << q); }
	}
	var mask = 0u;
	for (var q = 0u; q < SUBX; q++) {
		if ((ym >> q & 1u) != 0u) { mask = mask | (xm << (SUBX * q)); }
	}
	return mask;
}

// One entry over the pixel at pc: (C, T) in, (C, T) out; unchanged if the
// pixel is outside its box of kept pixels or the fragment rule drops it.
fn blend_one(k: u32, pc: vec2<f32>, ct: vec4<f32>) -> vec4<f32> {
	let d = pc - b_centre[k];
	let e = b_ext[k];
	if (abs(d.x) > e.x || abs(d.y) > e.y) { return ct; } // outside the box of kept pixels
	let cn = b_conic[k];
	let dx = d.x;
	let dy = -d.y; // sandtable's vPix is y up
	let power = -0.5 * (cn.x * dx * dx + cn.z * dy * dy) - cn.y * dx * dy;
	if (power > 0.0) { return ct; }
	let col = unpack4x8unorm(b_rgba[k]);
	let alpha = exp(power) * col.a;
	if (alpha < 1.0 / 255.0) { return ct; }
	return vec4<f32>(ct.rgb + ct.a * alpha * col.rgb, ct.a * (1.0 - alpha));
}

@compute @workgroup_size(16, 16)
fn raster(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3<u32>) {
	let tile = wid.y * TP.tiles_x + wid.x;
	let px = wid.x * 16u + lid.x;
	let py = wid.y * 16u + lid.y;
	let inside = px < u32(TP.screen.x) && py < u32(TP.screen.y);
	let sub = (lid.y / SUBW) * SUBX + lid.x / SUBW; // this thread's sub-tile
	let origin = vec2<f32>(f32(wid.x * 16u), f32(wid.y * 16u));
	if (t == 0u) {
		r_lo = ranges[2u * tile];
		r_hi = ranges[2u * tile + 1u];
		atomicStore(&done_count, 0u);
	}
	let lo = workgroupUniformLoad(&r_lo);
	var hi = workgroupUniformLoad(&r_hi);
	let pc = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);
	var ct = vec4<f32>(0.0, 0.0, 0.0, 1.0); // colour so far, transmittance
	var done = !inside;
	if (done) { atomicAdd(&done_count, 1u); }
	var n_loaded = 0u;  // [count] thread 0: batch entries read from the pair list
	var n_walked = 0u;  // [count] entries this pixel's thread went through
	var n_blended = 0u; // [count] of those, fragments that changed it

	// The list is far to near; walk it from the end, BATCH at a time.
	loop {
		if (hi <= lo) { break; }
		var start = lo;
		if (hi - lo > BATCH) { start = hi - BATCH; }
		let cnt = hi - start;
		if (t == 0u) { n_loaded += cnt; } // [count]
		workgroupBarrier();

		// load entry t (t = 0 nearest) and count it into the sub-tiles it touches
		var mask = 0u;
		if (t < cnt) {
			let p = projected[pair_vals[hi - 1u - t]];
			let c = centre_px(p);
			let e = splat_extent(p);
			b_centre[t] = c;
			b_conic[t] = vec4<f32>(p.conic_a, p.conic_b, p.conic_c, 0.0);
			b_ext[t] = e;
			b_rgba[t] = p.rgba;
			if (NSUB > 1u) { mask = sub_mask(c, e, origin); }
		}
		if (NSUB > 1u) {
			// Scalars, not arrays: the same scan written with arrays in
			// function memory gave run-to-run different, wrong images in
			// --check on the sandbox's Vulkan. The cause was not pinned down
			// (the sort's scatter uses such arrays and is exact); this form
			// is exact in repeated runs.
			if (t < BATCH) {
				for (var j = 0u; j < LANES; j++) {
					var v = 0u;
					for (var q = 0u; q < 3u; q++) {
						let s = 3u * j + q;
						if (s < NSUB && (mask >> s & 1u) != 0u) { v = v + (1u << (10u * q)); }
					}
					b_cnt[t * LANES + j] = v;
				}
			}
			for (var w = t; w < NSUB * BATCH / 4u; w += 256u) { atomicStore(&b_list[w], 0u); }
			workgroupBarrier();

			// inclusive scan of the packed counters over the batch
			for (var off = 1u; off < BATCH; off = off << 1u) {
				var x0 = 0u; var x1 = 0u; var x2 = 0u; var x3 = 0u; var x4 = 0u; var x5 = 0u;
				if (t >= off && t < BATCH) {
					let o = (t - off) * LANES;
					x0 = b_cnt[o];
					if (LANES > 1u) { x1 = b_cnt[o + 1u]; }
					if (LANES > 2u) { x2 = b_cnt[o + 2u]; }
					if (LANES > 3u) { x3 = b_cnt[o + 3u]; }
					if (LANES > 4u) { x4 = b_cnt[o + 4u]; }
					if (LANES > 5u) { x5 = b_cnt[o + 5u]; }
				}
				workgroupBarrier();
				if (t < BATCH) {
					let m = t * LANES;
					b_cnt[m] += x0;
					if (LANES > 1u) { b_cnt[m + 1u] += x1; }
					if (LANES > 2u) { b_cnt[m + 2u] += x2; }
					if (LANES > 3u) { b_cnt[m + 3u] += x3; }
					if (LANES > 4u) { b_cnt[m + 4u] += x4; }
					if (LANES > 5u) { b_cnt[m + 5u] += x5; }
				}
				workgroupBarrier();
			}

			// place entry t in the lists of its sub-tiles; the last entry's sums are the lengths
			if (t < BATCH) {
				for (var s = 0u; s < NSUB; s++) {
					let lane = s / 3u;
					let sh = 10u * (s % 3u);
					let incl = (b_cnt[t * LANES + lane] >> sh) & 1023u;
					if ((mask >> s & 1u) != 0u) {
						let at = s * BATCH + incl - 1u;
						atomicOr(&b_list[at / 4u], t << (8u * (at % 4u)));
					}
					if (t == BATCH - 1u) { b_len[s] = incl; }
				}
			}
		}
		workgroupBarrier();

		if (!done) {
			if (NSUB > 1u) {
				let n_sub = b_len[sub];
				for (var i = 0u; i < n_sub; i++) {
					let at = sub * BATCH + i;
					let k = (atomicLoad(&b_list[at / 4u]) >> (8u * (at % 4u))) & 255u;
					let a0 = ct.a; // [count]
					ct = blend_one(k, pc, ct);
					// [count] a kept fragment lowers T by at least 1/255 of it (T >= 1e-4 here)
					n_walked += 1u; if (ct.a != a0) { n_blended += 1u; } // [count]
					if (ct.a < 1e-4) {
						done = true;
						atomicAdd(&done_count, 1u);
						break;
					}
				}
			} else {
				for (var k = 0u; k < cnt; k++) {
					let a0 = ct.a; // [count]
					ct = blend_one(k, pc, ct);
					n_walked += 1u; if (ct.a != a0) { n_blended += 1u; } // [count]
					if (ct.a < 1e-4) {
						done = true;
						atomicAdd(&done_count, 1u);
						break;
					}
				}
			}
		}
		workgroupBarrier();
		if (t == 0u) { done_now = atomicLoad(&done_count); }
		if (workgroupUniformLoad(&done_now) >= 256u) { break; }
		hi = start;
	}
	stats_flush(t, n_loaded, n_walked, n_blended, select(0u, 1u, inside && ct.a < 1e-4)); // [count]
	if (inside) {
		textureStore(out_image, vec2<i32>(i32(px), i32(py)), vec4<f32>(ct.rgb + ct.a * TP.background.rgb, 1.0));
	}
}
`

BLIT_WGSL :: `
@group(0) @binding(0) var image: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
	// one triangle over the whole target
	let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
	return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
	return textureLoad(image, vec2<i32>(pos.xy), 0);
}
`

// The raster kernels one run can time against each other (--raster, --sweep):
// how many entries a batch holds in workgroup memory, and the side of the
// sub-tiles that get an ordered list each (16: no lists).
Raster_Variant :: enum {
	B256_S4, // the default: 16 lists of 4 x 4 pixels, as built on 13 Dec
	B128_S4,
	B64_S4,
	B256_S8, // 4 lists of 8 x 8
	B128_S8,
	B64_S8,
	B256_All, // no lists: every thread walks the whole batch (before 13 Dec)
	B128_All,
	B64_All,
}

Raster_Shape :: struct {
	name:  string,
	batch: u32,
	subw:  u32,
}

RASTER_SHAPES := [Raster_Variant]Raster_Shape {
	.B256_S4  = {"b256s4", 256, 4},
	.B128_S4  = {"b128s4", 128, 4},
	.B64_S4   = {"b64s4", 64, 4},
	.B256_S8  = {"b256s8", 256, 8},
	.B128_S8  = {"b128s8", 128, 8},
	.B64_S8   = {"b64s8", 64, 8},
	.B256_All = {"b256all", 256, 16},
	.B128_All = {"b128all", 128, 16},
	.B64_All  = {"b64all", 64, 16},
}

// Workgroup memory the raster declares, bytes: the batch (centre, conic,
// box, colour: 36 bytes an entry), the packed counters, the lists, their
// lengths and four words.
raster_shared_bytes :: proc(v: Raster_Variant) -> int {
	sh := RASTER_SHAPES[v]
	b := int(sh.batch)
	nsub := int((16 / sh.subw) * (16 / sh.subw))
	lanes := (nsub + 2) / 3
	return b * 36 + b * lanes * 4 + nsub * b + nsub * 4 + 16
}

raster_variant_by_name :: proc(name: string) -> (Raster_Variant, bool) {
	for sh, v in RASTER_SHAPES do if sh.name == name do return v, true
	return {}, false
}

// Where binning gets each splat's tiles from (--bin, --sweep).
Bin_Variant :: enum {
	Count,  // count_tiles works out each splat's box again
	Folded, // the default: the project pass stored them (rects): 8 bytes read, no maths
}

// The counting build's additions. Counts are 64 bits in two words each
// (lo, hi): a frame of the orbit view can walk more than 2^32 entries.
// Order: loaded, walked, blended, opaque (cpu.Raster_Counts).
STATS_WGSL :: `
@group(0) @binding(12) var<storage, read_write> counts: array<atomic<u32>, 8>;
var<workgroup> s_sum: array<atomic<u32>, 4>;

fn count_add(i: u32, v: u32) {
	if (v == 0u) { return; }
	let old = atomicAdd(&counts[2u * i], v);
	if (old + v < old) { atomicAdd(&counts[2u * i + 1u], 1u); } // carry
}

fn stats_flush(t: u32, loaded: u32, walked: u32, blended: u32, opaque: u32) {
	if (t < 4u) { atomicStore(&s_sum[t], 0u); }
	workgroupBarrier();
	atomicAdd(&s_sum[0], loaded);
	atomicAdd(&s_sum[1], walked);
	atomicAdd(&s_sum[2], blended);
	atomicAdd(&s_sum[3], opaque);
	workgroupBarrier();
	if (t < 4u) { count_add(t, atomicLoad(&s_sum[t])); }
}
`

tiles_wgsl :: proc(v: Raster_Variant, stats := false, allocator := context.temp_allocator) -> string {
	sh := RASTER_SHAPES[v]
	t, _ := strings.replace_all(TILES_WGSL, "{{BATCH}}", fmt.tprint(sh.batch), allocator)
	t, _ = strings.replace_all(t, "{{SUBW}}", fmt.tprint(sh.subw), allocator)
	t, _ = strings.replace_all(t, "{{STATS_CODE}}", STATS_WGSL if stats else "", allocator)
	if stats do return t
	// the timed build: without the [count] lines
	b := strings.builder_make(0, len(t), allocator)
	rest := t
	for line in strings.split_lines_iterator(&rest) {
		if strings.contains(line, "[count]") do continue
		strings.write_string(&b, line)
		strings.write_byte(&b, '\n')
	}
	return strings.to_string(b)
}

Tile_Params :: struct {
	screen:     [2]f32,
	tiles_x:    u32,
	tiles_y:    u32,
	capacity:   u32,
	n_max:      u32,
	_a, _b:     u32,
	background: [4]f32,
}
#assert(size_of(Tile_Params) == 48)

Tiles :: struct {
	w, h:             u32,
	view:             [2]u32, // of them in use, from the top left corner (tiles_view)
	tiles_x, tiles_y: u32,
	capacity:         u32,
	n_max:            u32,
	params:           wgpu.Buffer,
	offsets:          wgpu.Buffer,
	pair_args:        wgpu.Buffer,
	pair_keys:        wgpu.Buffer,
	pair_vals:        wgpu.Buffer,
	ranges:           wgpu.Buffer,
	image:            wgpu.Texture,
	image_view:       wgpu.TextureView,
	scan:             Scan,
	sort:             Sort,
	module:           wgpu.ShaderModule, // built with the default variant
	bgl:              wgpu.BindGroupLayout,
	pl:               wgpu.PipelineLayout,
	count_tiles, finish_count, emit, find_ranges, raster: wgpu.ComputePipeline,
	count_folded, emit_folded: wgpu.ComputePipeline,
	// the raster variants compiled (raster is the one in use)
	variants:         bit_set[Raster_Variant],
	raster_modules:   [Raster_Variant]wgpu.ShaderModule,
	rasters:          [Raster_Variant]wgpu.ComputePipeline,
	variant:          Raster_Variant,
	bin:              Bin_Variant,
	project:          ^Project, // its count, and the kernel that makes workgroups of it
	// the counting build of every variant compiled (--stats, --check)
	stats:            bool,
	stats_modules:    [Raster_Variant]wgpu.ShaderModule,
	stats_rasters:    [Raster_Variant]wgpu.ComputePipeline,
	counts:           wgpu.Buffer, // 8 words: loaded, walked, blended, opaque, 64 bits each
	group_emit:       wgpu.BindGroup, // pair buffers as emitted
	group_sorted:     wgpu.BindGroup, // pair buffers as sorted (the sort's output)
	blit_module:      wgpu.ShaderModule,
	blit:             wgpu.RenderPipeline,
	blit_bgl:         wgpu.BindGroupLayout,
	blit_group:       wgpu.BindGroup,
}

tiles_init :: proc(g: ^gpu.Device, p: ^Project, depth_sorted: wgpu.Buffer, w, h: u32, variants: bit_set[Raster_Variant] = {.B256_S4}, stats := false) -> (tl: Tiles, ok: bool) {
	tl.w, tl.h = w, h
	tl.project = p
	tl.tiles_x = (w + cpu.TILE - 1) / cpu.TILE
	tl.tiles_y = (h + cpu.TILE - 1) / cpu.TILE
	tl.n_max = p.count
	// 0071: Brush's footprint has no 1024 px cap, so a splat by the camera
	// can cover the whole screen: four times the pairs (the inside check
	// view wants 2.2 times; the game camera is orthographic and wants none)
	per := u64(PAIRS_PER_SPLAT) * (4 if cpu.footprint == .Brush else 1)
	tl.capacity = u32(min(max(u64(p.count) * per, PAIRS_LEAST), g.limits.maxStorageBufferBindingSize / 4, u64(max(u32))))
	n := u64(tl.n_max)
	cap_ := u64(tl.capacity)

	tl.view = {w, h}
	tl.params = wgpu.DeviceCreateBuffer(g.device, &{label = "tile params", usage = {.Uniform, .CopyDst}, size = size_of(Tile_Params)})
	params := tiles_params(tl)
	wgpu.QueueWriteBuffer(g.queue, tl.params, 0, &params, size_of(params))
	tl.offsets = wgpu.DeviceCreateBuffer(g.device, &{label = "tile offsets", usage = {.Storage}, size = n * 4})
	tl.pair_args = wgpu.DeviceCreateBuffer(g.device, &{label = "pair args", usage = {.Storage, .CopySrc}, size = 16})
	tl.pair_keys = wgpu.DeviceCreateBuffer(g.device, &{label = "pair keys", usage = {.Storage, .CopySrc}, size = cap_ * 4})
	tl.pair_vals = wgpu.DeviceCreateBuffer(g.device, &{label = "pair values", usage = {.Storage, .CopySrc}, size = cap_ * 4})
	n_tiles := tl.tiles_x * tl.tiles_y
	tl.ranges = wgpu.DeviceCreateBuffer(g.device, &{label = "tile ranges", usage = {.Storage, .CopyDst, .CopySrc}, size = u64(n_tiles) * 8})
	tl.counts = wgpu.DeviceCreateBuffer(g.device, &{label = "fragment counts", usage = {.Storage, .CopySrc, .CopyDst}, size = COUNTS_BYTES})
	tl.image = wgpu.DeviceCreateTexture(g.device, &{
		label = "splat image", usage = {.StorageBinding, .TextureBinding, .CopySrc, .CopyDst}, dimension = ._2D,
		size = {w, h, 1}, format = .RGBA8Unorm, mipLevelCount = 1, sampleCount = 1,
	})
	tl.image_view = wgpu.TextureCreateView(tl.image, nil)

	scan_ok, sort_ok: bool
	tl.scan, scan_ok = scan_init(g, tl.offsets, tl.n_max)
	if !scan_ok do return tl, false
	// as few bits as the tile count needs, in whole digits: 3600 tiles at
	// 1280 x 720 are 12 bits, three passes
	tile_bits := max(int(32 - bits.count_leading_zeros(n_tiles - 1)), SORT_DIGIT_BITS)
	tile_bits = (tile_bits + SORT_DIGIT_BITS - 1) / SORT_DIGIT_BITS * SORT_DIGIT_BITS
	tl.sort, sort_ok = sort_init(g, "tile sort", tl.capacity, tl.pair_keys, tl.pair_vals, tl.pair_args, tile_bits)
	if !sort_ok do return tl, false

	tl.module = wgpu.DeviceCreateShaderModule(g.device, &{label = "tiles.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = tiles_wgsl(.B256_S4)}})
	buf :: proc(binding: u32, kind: wgpu.BufferBindingType) -> wgpu.BindGroupLayoutEntry {
		return {binding = binding, visibility = {.Compute}, buffer = {type = kind}}
	}
	entries := [13]wgpu.BindGroupLayoutEntry{
		buf(0, .Uniform), buf(1, .ReadOnlyStorage), buf(2, .ReadOnlyStorage), buf(3, .ReadOnlyStorage),
		buf(4, .Storage), buf(5, .ReadOnlyStorage), buf(6, .Storage), buf(7, .Storage), buf(8, .Storage), buf(9, .Storage),
		{binding = 10, visibility = {.Compute}, storageTexture = {access = .WriteOnly, format = .RGBA8Unorm, viewDimension = ._2D}},
		buf(11, .ReadOnlyStorage),
		buf(12, .Storage), // the counting build only
	}
	tl.bgl = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "tiles", entryCount = len(entries), entries = &entries[0]})
	tl.pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "tiles", bindGroupLayoutCount = 1, bindGroupLayouts = &tl.bgl})
	compute :: proc(g: ^gpu.Device, tl: ^Tiles, module: wgpu.ShaderModule, entry: string) -> wgpu.ComputePipeline {
		return wgpu.DeviceCreateComputePipeline(g.device, &{label = entry, layout = tl.pl, compute = {module = module, entryPoint = entry}})
	}
	tl.count_tiles = compute(g, &tl, tl.module, "count_tiles")
	tl.count_folded = compute(g, &tl, tl.module, "count_folded")
	tl.finish_count = compute(g, &tl, tl.module, "finish_count")
	tl.emit = compute(g, &tl, tl.module, "emit")
	tl.emit_folded = compute(g, &tl, tl.module, "emit_folded")
	tl.find_ranges = compute(g, &tl, tl.module, "find_ranges")
	if tl.count_tiles == nil || tl.count_folded == nil || tl.finish_count == nil || tl.emit == nil || tl.emit_folded == nil || tl.find_ranges == nil {
		fmt.eprintln("tiles: no pipeline (the error is printed above)")
		return tl, false
	}
	// each raster variant from its own text; the default one's is tl.module
	tl.variants = variants | {.B256_S4}
	for v in tl.variants {
		module := tl.module
		if v != .B256_S4 {
			tl.raster_modules[v] = wgpu.DeviceCreateShaderModule(g.device, &{label = "tiles.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = tiles_wgsl(v)}})
			module = tl.raster_modules[v]
		}
		tl.rasters[v] = compute(g, &tl, module, "raster")
		if tl.rasters[v] == nil {
			fmt.eprintfln("tiles: no raster pipeline for %s (the error is printed above)", RASTER_SHAPES[v].name)
			return tl, false
		}
	}
	tl.raster = tl.rasters[.B256_S4]
	tl.stats = stats
	if stats do for v in tl.variants {
		tl.stats_modules[v] = wgpu.DeviceCreateShaderModule(g.device, &{label = "tiles.wgsl (counting)", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = tiles_wgsl(v, stats = true)}})
		tl.stats_rasters[v] = compute(g, &tl, tl.stats_modules[v], "raster")
		if tl.stats_rasters[v] == nil {
			fmt.eprintfln("tiles: no counting raster pipeline for %s (the error is printed above)", RASTER_SHAPES[v].name)
			return tl, false
		}
	}
	group :: proc(g: ^gpu.Device, tl: ^Tiles, p: ^Project, order, keys, vals: wgpu.Buffer) -> wgpu.BindGroup {
		n := u64(tl.n_max)
		c := u64(tl.capacity)
		e := [13]wgpu.BindGroupEntry{
			{binding = 0, buffer = tl.params, size = size_of(Tile_Params)},
			{binding = 1, buffer = p.args, size = 16},
			{binding = 2, buffer = p.projected, size = n * size_of(cpu.Projected)},
			{binding = 3, buffer = order, size = n * 4},
			{binding = 4, buffer = tl.offsets, size = n * 4},
			{binding = 5, buffer = tl.scan.total, size = 4},
			{binding = 6, buffer = tl.pair_args, size = 16},
			{binding = 7, buffer = keys, size = c * 4},
			{binding = 8, buffer = vals, size = c * 4},
			{binding = 9, buffer = tl.ranges, size = u64(tl.tiles_x * tl.tiles_y) * 8},
			{binding = 10, textureView = tl.image_view},
			{binding = 11, buffer = p.rects, size = n * 8},
			{binding = 12, buffer = tl.counts, size = COUNTS_BYTES},
		}
		return wgpu.DeviceCreateBindGroup(g.device, &{label = "tiles", layout = tl.bgl, entryCount = len(e), entries = &e[0]})
	}
	tl.group_emit = group(g, &tl, p, depth_sorted, tl.pair_keys, tl.pair_vals)
	tl.group_sorted = group(g, &tl, p, depth_sorted, tl.sort.out_keys, tl.sort.out_vals)

	tl.blit_module = wgpu.DeviceCreateShaderModule(g.device, &{label = "blit.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = BLIT_WGSL}})
	tl.blit = wgpu.DeviceCreateRenderPipeline(g.device, &{
		label = "blit",
		vertex = {module = tl.blit_module, entryPoint = "vs_main"},
		fragment = &{
			module = tl.blit_module, entryPoint = "fs_main", targetCount = 1,
			targets = &wgpu.ColorTargetState{format = g.config.format, writeMask = wgpu.ColorWriteMaskFlags_All},
		},
		primitive = {topology = .TriangleList},
		depthStencil = &{format = DEPTH_FORMAT, depthWriteEnabled = .False, depthCompare = .Always, stencilFront = {compare = .Always}, stencilBack = {compare = .Always}},
		multisample = {count = 1, mask = 0xFFFFFFFF},
	})
	if tl.blit == nil {
		fmt.eprintln("tiles: no blit pipeline (the error is printed above)")
		return tl, false
	}
	tl.blit_bgl = wgpu.RenderPipelineGetBindGroupLayout(tl.blit, 0)
	be := wgpu.BindGroupEntry{binding = 0, textureView = tl.image_view}
	tl.blit_group = wgpu.DeviceCreateBindGroup(g.device, &{label = "blit", layout = tl.blit_bgl, entryCount = 1, entries = &be})
	return tl, true
}

// Recreated when the image changes size (the window's for the orbit camera,
// the art target's for the game camera): the tile grid, the image and the
// sort's key width follow it.
// variants: the raster variants to have compiled; the choice in use
// (variant, bin) survives a rebuild.
// stats: also compile the counting build of each variant (tiles_count).
tiles_ensure :: proc(g: ^gpu.Device, tl: ^Tiles, p: ^Project, depth_sorted: wgpu.Buffer, w, h: u32, variants: bit_set[Raster_Variant] = {.B256_S4}, stats := false) -> bool {
	if tl.raster != nil && tl.w == w && tl.h == h && variants <= tl.variants && (tl.stats || !stats) do return true
	variant, bin := tl.variant, tl.bin
	tiles_destroy(tl)
	ok: bool
	tl^, ok = tiles_init(g, p, depth_sorted, w, h, variants, stats)
	if ok do tiles_choose(tl, variant, bin)
	return ok
}

// Draws only w x h pixels of the image from now on, for a frame that has to be
// quick: nothing is made anew.
tiles_view :: proc(g: ^gpu.Device, tl: ^Tiles, w, h: u32) {
	to := [2]u32{min(w, tl.w), min(h, tl.h)}
	if tl.view == to do return
	tl.view = to
	params := tiles_params(tl^)
	wgpu.QueueWriteBuffer(g.queue, tl.params, 0, &params, size_of(params))
}

@(private = "file")
tiles_params :: proc(tl: Tiles) -> Tile_Params {
	bg := BACKGROUND
	t := (tl.view + cpu.TILE - 1) / cpu.TILE
	return {
		screen = {f32(tl.view.x), f32(tl.view.y)}, tiles_x = t.x, tiles_y = t.y, capacity = tl.capacity, n_max = tl.n_max,
		background = {f32(bg.r) / 255, f32(bg.g) / 255, f32(bg.b) / 255, 1},
	}
}

// The raster and binning a frame uses; the raster must have been compiled.
tiles_choose :: proc(tl: ^Tiles, variant: Raster_Variant, bin: Bin_Variant) {
	assert(variant in tl.variants, "raster variant not compiled")
	tl.variant, tl.bin = variant, bin
	tl.raster = tl.rasters[variant]
}

// Binning, the tile sort and the raster, each a compute pass timed on its own.
// Count and emit run over the sorted splats only: the project pass's
// reproject_args turns the count into workgroups (p.dispatch), read here as
// indirect arguments. The scan still runs over every slot.
tiles_encode :: proc(tl: ^Tiles, enc: wgpu.CommandEncoder, timer: ^Gpu_Timer) {
	p := tl.project
	bin := wgpu.CommandEncoderBeginComputePass(enc, &{label = "bin", timestampWrites = timer_writes(timer, .Bin)})
	wgpu.ComputePassEncoderSetBindGroup(bin, 0, p.args_group)
	wgpu.ComputePassEncoderSetPipeline(bin, p.reproject_args)
	wgpu.ComputePassEncoderDispatchWorkgroups(bin, 1, 1, 1)
	wgpu.ComputePassEncoderSetBindGroup(bin, 0, tl.group_emit)
	folded := tl.bin == .Folded
	wgpu.ComputePassEncoderSetPipeline(bin, tl.count_folded if folded else tl.count_tiles)
	wgpu.ComputePassEncoderDispatchWorkgroupsIndirect(bin, p.dispatch, 0)
	scan_record(&tl.scan, bin)
	wgpu.ComputePassEncoderSetBindGroup(bin, 0, tl.group_emit)
	wgpu.ComputePassEncoderSetPipeline(bin, tl.finish_count)
	wgpu.ComputePassEncoderDispatchWorkgroups(bin, 1, 1, 1)
	wgpu.ComputePassEncoderSetPipeline(bin, tl.emit_folded if folded else tl.emit)
	wgpu.ComputePassEncoderDispatchWorkgroupsIndirect(bin, p.dispatch, 0)
	wgpu.ComputePassEncoderEnd(bin)
	wgpu.ComputePassEncoderRelease(bin)

	ts := wgpu.CommandEncoderBeginComputePass(enc, &{label = "tile sort", timestampWrites = timer_writes(timer, .Tile_Sort)})
	sort_record(&tl.sort, ts)
	wgpu.ComputePassEncoderEnd(ts)
	wgpu.ComputePassEncoderRelease(ts)

	wgpu.CommandEncoderClearBuffer(enc, tl.ranges, 0, u64(tl.tiles_x * tl.tiles_y) * 8)
	ra := wgpu.CommandEncoderBeginComputePass(enc, &{label = "raster", timestampWrites = timer_writes(timer, .Raster)})
	px, py := gpu.dispatch_2d(tl.capacity, 256)
	wgpu.ComputePassEncoderSetBindGroup(ra, 0, tl.group_sorted)
	wgpu.ComputePassEncoderSetPipeline(ra, tl.find_ranges)
	wgpu.ComputePassEncoderDispatchWorkgroups(ra, px, py, 1)
	wgpu.ComputePassEncoderSetPipeline(ra, tl.raster)
	wgpu.ComputePassEncoderDispatchWorkgroups(ra, (tl.view.x + cpu.TILE - 1) / cpu.TILE, (tl.view.y + cpu.TILE - 1) / cpu.TILE, 1)
	wgpu.ComputePassEncoderEnd(ra)
	wgpu.ComputePassEncoderRelease(ra)
}

tiles_blit :: proc(tl: ^Tiles, pass: wgpu.RenderPassEncoder) {
	wgpu.RenderPassEncoderSetPipeline(pass, tl.blit)
	wgpu.RenderPassEncoderSetBindGroup(pass, 0, tl.blit_group)
	wgpu.RenderPassEncoderDraw(pass, 3, 1, 0, 0)
}

COUNTS_BYTES :: 32
// --check: the most a count may differ from cpu.raster_counts, relative
COUNTS_TOLERANCE :: 1e-4

// The fragment count (--stats, --check): the counting build of `variant` run
// once over the pairs the last tiles_encode left (binned, sorted, ranged),
// read back with the pair count. It draws the same image again; nothing is
// timed. Counts are per frame: what the raster of that frame did.
tiles_count :: proc(g: ^gpu.Device, tl: ^Tiles, variant: Raster_Variant) -> (n: cpu.Raster_Counts, pairs: u32, ok: bool) {
	assert(tl.stats && variant in tl.variants, "the counting raster was not compiled")
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "counts readback", usage = {.MapRead, .CopyDst}, size = COUNTS_BYTES + 16})
	defer gpu.release_buffer(rb)
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	wgpu.CommandEncoderClearBuffer(enc, tl.counts, 0, COUNTS_BYTES)
	ra := wgpu.CommandEncoderBeginComputePass(enc, &{label = "raster (counting)"})
	wgpu.ComputePassEncoderSetBindGroup(ra, 0, tl.group_sorted)
	wgpu.ComputePassEncoderSetPipeline(ra, tl.stats_rasters[variant])
	wgpu.ComputePassEncoderDispatchWorkgroups(ra, tl.tiles_x, tl.tiles_y, 1)
	wgpu.ComputePassEncoderEnd(ra)
	wgpu.ComputePassEncoderRelease(ra)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, tl.counts, 0, rb, 0, COUNTS_BYTES)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, tl.pair_args, 0, rb, COUNTS_BYTES, 16)
	cmd := wgpu.CommandEncoderFinish(enc, nil)
	wgpu.QueueSubmit(g.queue, {cmd})
	wgpu.CommandBufferRelease(cmd)
	wgpu.CommandEncoderRelease(enc)

	mapped := false
	wgpu.BufferMapAsync(rb, {.Read}, 0, COUNTS_BYTES + 16, {mode = .AllowProcessEvents, callback = proc "c" (status: wgpu.MapAsyncStatus, message: string, ud1, ud2: rawptr) {
		(^bool)(ud1)^ = status == .Success
	}, userdata1 = &mapped})
	wgpu.DevicePoll(g.device, true)
	wgpu.InstanceProcessEvents(g.instance)
	if !mapped {
		fmt.eprintln("tiles count: readback failed")
		return {}, 0, false
	}
	bytes := wgpu.BufferGetConstMappedRange(rb, 0, COUNTS_BYTES + 16)
	w := ([^]u32)(&bytes[0])[:8]
	word64 :: proc(w: []u32, i: int) -> u64 {return u64(w[2 * i]) | u64(w[2 * i + 1]) << 32}
	n = {loaded = word64(w, 0), walked = word64(w, 1), blended = word64(w, 2), opaque = word64(w, 3)}
	pairs = ([^]u32)(&bytes[COUNTS_BYTES])[2] // wanted, as the check prints it
	wgpu.BufferUnmap(rb)
	return n, pairs, true
}

// --stats: every tile's list length in the last frame, from `ranges` (an
// empty tile's range is 0, 0). In `allocator`.
tiles_lengths :: proc(g: ^gpu.Device, tl: ^Tiles, allocator := context.allocator) -> (lengths: []u32, ok: bool) {
	n_tiles := int(tl.tiles_x * tl.tiles_y)
	size := u64(n_tiles) * 8
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "ranges readback", usage = {.MapRead, .CopyDst}, size = size})
	defer gpu.release_buffer(rb)
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, tl.ranges, 0, rb, 0, size)
	cmd := wgpu.CommandEncoderFinish(enc, nil)
	wgpu.QueueSubmit(g.queue, {cmd})
	wgpu.CommandBufferRelease(cmd)
	wgpu.CommandEncoderRelease(enc)
	mapped := false
	wgpu.BufferMapAsync(rb, {.Read}, 0, uint(size), {mode = .AllowProcessEvents, callback = proc "c" (status: wgpu.MapAsyncStatus, message: string, ud1, ud2: rawptr) {
		(^bool)(ud1)^ = status == .Success
	}, userdata1 = &mapped})
	wgpu.DevicePoll(g.device, true)
	wgpu.InstanceProcessEvents(g.instance)
	if !mapped {
		fmt.eprintln("tiles lengths: readback failed")
		return nil, false
	}
	bytes := wgpu.BufferGetConstMappedRange(rb, 0, uint(size))
	r := ([^]u32)(&bytes[0])[:2 * n_tiles]
	lengths = make([]u32, n_tiles, allocator)
	for t in 0 ..< n_tiles do lengths[t] = r[2 * t + 1] - r[2 * t]
	wgpu.BufferUnmap(rb)
	return lengths, true
}

tiles_destroy :: proc(tl: ^Tiles) {
	if tl.module == nil && tl.params == nil do return
	scan_destroy(&tl.scan)
	sort_destroy(&tl.sort)
	for gr in ([]wgpu.BindGroup{tl.group_emit, tl.group_sorted, tl.blit_group}) do if gr != nil do wgpu.BindGroupRelease(gr)
	for pp in ([]wgpu.ComputePipeline{tl.count_tiles, tl.count_folded, tl.finish_count, tl.emit, tl.emit_folded, tl.find_ranges}) do if pp != nil do wgpu.ComputePipelineRelease(pp)
	for pp in tl.rasters do if pp != nil do wgpu.ComputePipelineRelease(pp)
	for m in tl.raster_modules do if m != nil do wgpu.ShaderModuleRelease(m)
	for pp in tl.stats_rasters do if pp != nil do wgpu.ComputePipelineRelease(pp)
	for m in tl.stats_modules do if m != nil do wgpu.ShaderModuleRelease(m)
	if tl.blit != nil do wgpu.RenderPipelineRelease(tl.blit)
	if tl.blit_bgl != nil do wgpu.BindGroupLayoutRelease(tl.blit_bgl)
	if tl.pl != nil do wgpu.PipelineLayoutRelease(tl.pl)
	if tl.bgl != nil do wgpu.BindGroupLayoutRelease(tl.bgl)
	if tl.module != nil do wgpu.ShaderModuleRelease(tl.module)
	if tl.blit_module != nil do wgpu.ShaderModuleRelease(tl.blit_module)
	if tl.image_view != nil do wgpu.TextureViewRelease(tl.image_view)
	if tl.image != nil {
		wgpu.TextureDestroy(tl.image)
		wgpu.TextureRelease(tl.image)
	}
	for b in ([]wgpu.Buffer{tl.params, tl.offsets, tl.pair_args, tl.pair_keys, tl.pair_vals, tl.ranges, tl.counts}) do gpu.release_buffer(b)
	tl^ = {}
}

Combo :: struct {
	variant: Raster_Variant,
	bin:     Bin_Variant,
}

// What tiles_check's variants share: the readback's layout, the reference
// image and splats the first one leaves, and the tallies.
@(private = "file")
Tiles_Check :: struct {
	g:            ^gpu.Device,
	p:            ^Project,
	s:            ^Sort,
	tl:           ^Tiles,
	cam:          cpu.Project_Camera,
	name:         string,
	reproject:    bool,
	n:            u64,
	row:          u64,
	off_order:    u64,
	off_proj:     u64,
	off_img:      u64,
	off_pairs:    u64,
	size:         u64,
	rb:           wgpu.Buffer,
	want:         []u8,
	poison:       []u8,
	ref_order:    []u32,
	ref_proj:     []cpu.Projected,
	all_ok:       bool,
	counts_n:     int,
	counts_worst: f64,
	counts_bad:   [dynamic]string,
	rest_n:       int,
	rest_worst:   int,
	rest_over:    int,
	rest_bad:     [dynamic]string,
}

// --check: render one frame with the tiles for `cam`, read back the image,
// the depth order and the projected splats, and draw the same frame with
// cpu.raster_reference (far to near over every quad, no tiles). Both are the
// soft draw; they should differ only by rounding and by the early stop.
// reproject: the game camera's frame between re-sorts: no project pass and
// no sort, the reproject kernel on what the last ones left (see game_check).
//
// Then every other raster variant compiled, and the folded binning, is run
// on the same projected and sorted splats and compared with the same
// reference: one line for the variant in use, one for the rest.
//
// With the counting build compiled (tl.stats), each one's fragment counts
// are compared with cpu.raster_counts for its batch and sub-tiles, the same
// way: a line for the variant in use, one for the rest.
tiles_check :: proc(g: ^gpu.Device, p: ^Project, s: ^Sort, tl: ^Tiles, cam: cpu.Project_Camera, name := "tiles", reproject := false) -> bool {
	n := u64(p.count)
	row := (u64(tl.w) * 4 + 255) / 256 * 256 // bytesPerRow must be a multiple of 256
	img_bytes := row * u64(tl.h)
	off_order := u64(16)
	off_proj := off_order + n * 4
	off_img := (off_proj + n * size_of(cpu.Projected) + 255) / 256 * 256
	off_pairs := off_img + img_bytes
	size := off_pairs + 16
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "tiles check readback", usage = {.MapRead, .CopyDst}, size = size})
	defer gpu.release_buffer(rb)

	in_use := Combo{tl.variant, tl.bin}
	defer tiles_choose(tl, in_use.variant, in_use.bin)
	combos := make([dynamic]Combo, context.temp_allocator)
	append(&combos, in_use)
	for v in tl.variants do if v != in_use.variant do append(&combos, Combo{v, in_use.bin})
	other_bin := Bin_Variant.Folded if in_use.bin == .Count else .Count
	append(&combos, Combo{in_use.variant, other_bin})

	want: []u8
	defer delete(want)
	// Magenta written over the image before each variant draws: a pixel it
	// leaves unwritten shows as one, instead of keeping the last variant's.
	poison := make([]u8, int(tl.w * tl.h) * 4, context.temp_allocator)
	for k in 0 ..< int(tl.w * tl.h) do poison[k * 4], poison[k * 4 + 2], poison[k * 4 + 3] = 255, 255, 255
	// the frame's splats, kept for the counts' reference
	ref_order: []u32
	ref_proj: []cpu.Projected
	defer delete(ref_order)
	defer delete(ref_proj)
	all_ok := true
	counts_n, counts_worst := 0, 0.0
	counts_bad := make([dynamic]string, context.temp_allocator)
	rest_n, rest_worst, rest_over := 0, 0, 0
	rest_bad := make([dynamic]string, context.temp_allocator)
	tc := Tiles_Check{g = g, p = p, s = s, tl = tl, cam = cam, name = name, reproject = reproject, n = n, row = row, off_order = off_order, off_proj = off_proj, off_img = off_img, off_pairs = off_pairs, size = size, rb = rb, want = want, poison = poison, ref_order = ref_order, ref_proj = ref_proj, all_ok = all_ok, counts_n = counts_n, counts_worst = counts_worst, counts_bad = counts_bad, rest_n = rest_n, rest_worst = rest_worst, rest_over = rest_over, rest_bad = rest_bad}
	for combo, ci in combos do tiles_check_combo(&tc, combo, ci) or_return
	want = tc.want
	ref_order = tc.ref_order
	ref_proj = tc.ref_proj
	if tc.rest_n > 0 {
		check.line(
			"check %-8s %d more variants on the same splats  |  worst max %d/255, worst %.3f%% of channels over 2/255  |  %s%s",
			name, tc.rest_n, tc.rest_worst, 100 * f64(tc.rest_over) / f64(int(tl.w * tl.h) * 3),
			"ok" if len(tc.rest_bad) == 0 else "MISMATCH: ", strings.join(tc.rest_bad[:], " ", context.temp_allocator),
		)
	}
	if tc.counts_n > 0 {
		check.line(
			"check %-8s counts of %d more variants vs cpu.raster_counts  |  worst %.1e  |  %s%s",
			name, tc.counts_n, tc.counts_worst, "ok" if len(tc.counts_bad) == 0 else "MISMATCH: ", strings.join(tc.counts_bad[:], " ", context.temp_allocator),
		)
	}
	return tc.all_ok
}

// One raster variant and binning: drawn over magenta, its image against the
// first's (or the CPU's), its counts and the rest; false if a readback failed.
@(private = "file")
tiles_check_combo :: proc(tc: ^Tiles_Check, combo: Combo, ci: int) -> bool {
	tiles_choose(tc.tl, combo.variant, combo.bin)
	wgpu.QueueWriteTexture(tc.g.queue, &{texture = tc.tl.image, aspect = .All}, raw_data(tc.poison), uint(len(tc.poison)), &{bytesPerRow = tc.tl.w * 4, rowsPerImage = tc.tl.h}, &{tc.tl.w, tc.tl.h, 1})
	enc := wgpu.DeviceCreateCommandEncoder(tc.g.device, nil)
	if ci == 0 {
		if tc.reproject {
			project_set_camera(tc.g, tc.p, tc.cam, write_src = true, reset = false)
			reproject_encode(tc.p, enc, nil)
		} else {
			project_set_camera(tc.g, tc.p, tc.cam, write_src = false)
			project_encode(tc.p, enc, nil)
			sort_encode(tc.s, enc, nil)
		}
	}
	tiles_encode(tc.tl, enc, nil)
	if ci == 0 {
		wgpu.CommandEncoderCopyBufferToBuffer(enc, tc.p.args, 0, tc.rb, 0, 16)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, tc.s.out_vals, 0, tc.rb, tc.off_order, tc.n * 4)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, tc.p.projected, 0, tc.rb, tc.off_proj, tc.n * size_of(cpu.Projected))
	}
	wgpu.CommandEncoderCopyTextureToBuffer(enc,
		&{texture = tc.tl.image, aspect = .All},
		&{layout = {offset = tc.off_img, bytesPerRow = u32(tc.row), rowsPerImage = tc.tl.h}, buffer = tc.rb},
		&{tc.tl.w, tc.tl.h, 1},
	)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, tc.tl.pair_args, 0, tc.rb, tc.off_pairs, 16)
	cmd := wgpu.CommandEncoderFinish(enc, nil)
	wgpu.QueueSubmit(tc.g.queue, {cmd})
	wgpu.CommandBufferRelease(cmd)
	wgpu.CommandEncoderRelease(enc)

	mapped := false
	wgpu.BufferMapAsync(tc.rb, {.Read}, 0, uint(tc.size), {mode = .AllowProcessEvents, callback = proc "c" (status: wgpu.MapAsyncStatus, message: string, ud1, ud2: rawptr) {
		(^bool)(ud1)^ = status == .Success
	}, userdata1 = &mapped})
	wgpu.DevicePoll(tc.g.device, true)
	wgpu.InstanceProcessEvents(tc.g.instance)
	if !mapped {
		fmt.eprintln("tiles check: readback failed")
		return false
	}
	bytes := wgpu.BufferGetConstMappedRange(tc.rb, 0, uint(tc.size))
	count := int((^u32)(&bytes[VISIBLE_OFFSET])^)
	pairs := ([^]u32)(&bytes[tc.off_pairs])[:4]
	if ci == 0 {
		order := ([^]u32)(&bytes[tc.off_order])[:count]
		proj := ([^]cpu.Projected)(&bytes[tc.off_proj])[:tc.n]
		bg := BACKGROUND
		tc.want = cpu.raster_reference(proj, order, int(tc.tl.w), int(tc.tl.h), {f32(bg.r), f32(bg.g), f32(bg.b)} / 255)
		if tc.tl.stats {
			tc.ref_order = make([]u32, count)
			tc.ref_proj = make([]cpu.Projected, tc.n)
			copy(tc.ref_order, order)
			copy(tc.ref_proj, proj)
		}
	}

	max_diff, over2, sum := 0, 0, 0
	for y in 0 ..< int(tc.tl.h) do for x in 0 ..< int(tc.tl.w) {
		gi := u64(tc.off_img) + u64(y) * tc.row + u64(x) * 4
		for k in 0 ..< 3 {
			d := abs(int(bytes[gi + u64(k)]) - int(tc.want[(y * int(tc.tl.w) + x) * 4 + k]))
			max_diff = max(max_diff, d)
			sum += d
			if d > 2 do over2 += 1
		}
	}
	pairs_wanted, pairs_fit := pairs[2], pairs[1]
	wgpu.BufferUnmap(tc.rb)

	px := int(tc.tl.w * tc.tl.h) * 3
	ok := pairs_wanted <= pairs_fit && over2 <= px / 1000 && max_diff <= 24
	tc.all_ok &&= ok
	if ci == 0 {
		check.line(
			"check %-8s %-8s %-6s %d splats, %d pairs (%.2f a splat, capacity %d)%s  |  image vs CPU reference: max %d/255, mean %.3f, %.3f%% of channels over 2/255  |  %s",
			tc.name, RASTER_SHAPES[combo.variant].name, "folded" if combo.bin == .Folded else "count", count, pairs_wanted, f64(pairs_wanted) / max(f64(count), 1), tc.tl.capacity,
			"  OVERFLOW" if pairs_wanted > pairs_fit else "",
			max_diff, f64(sum) / f64(px), 100 * f64(over2) / f64(px), "ok" if ok else "MISMATCH",
		)
	} else {
		tc.rest_n += 1
		tc.rest_worst = max(tc.rest_worst, max_diff)
		tc.rest_over = max(tc.rest_over, over2)
		if !ok do append(&tc.rest_bad, fmt.tprintf("%s/%s", RASTER_SHAPES[combo.variant].name, "folded" if combo.bin == .Folded else "count"))
	}

	if !tc.tl.stats do return true
	got, _, got_ok := tiles_count(tc.g, tc.tl, combo.variant)
	if !got_ok do return false
	sh := RASTER_SHAPES[combo.variant]
	ref := cpu.raster_counts(tc.ref_proj, tc.ref_order, int(tc.tl.w), int(tc.tl.h), int(sh.batch), int(sh.subw))
	// Relative differences. The GPU's exp and unpack round differently
	// from the CPU's, so a pixel can turn opaque one entry earlier or
	// later, and a tile's last batch move by one; a broken count is off
	// by whole pixels' or tiles' worth.
	rel :: proc(a, b: u64) -> f64 {return abs(f64(a) - f64(b)) / max(f64(b), 1)}
	worst := max(rel(got.loaded, ref.loaded), rel(got.walked, ref.walked), rel(got.blended, ref.blended), rel(got.opaque, ref.opaque))
	c_ok := worst <= COUNTS_TOLERANCE
	tc.all_ok &&= c_ok
	if ci == 0 {
		px := f64(tc.tl.w * tc.tl.h)
		check.line(
			"check %-8s %-8s counts  loaded %d (cpu %+d), walked %d (%+d), blended %d (%+d), opaque px %d (%+d)  |  %.1f walked, %.1f blended a px  |  worst %.1e  |  %s",
			tc.name, sh.name, got.loaded, i64(got.loaded) - i64(ref.loaded), got.walked, i64(got.walked) - i64(ref.walked),
			got.blended, i64(got.blended) - i64(ref.blended), got.opaque, i64(got.opaque) - i64(ref.opaque),
			f64(got.walked) / px, f64(got.blended) / px, worst, "ok" if c_ok else "MISMATCH",
		)
	} else {
		tc.counts_n += 1
		tc.counts_worst = max(tc.counts_worst, worst)
		if !c_ok do append(&tc.counts_bad, fmt.tprintf("%s/%s", sh.name, "folded" if combo.bin == .Folded else "count"))
	}
	return true
}
