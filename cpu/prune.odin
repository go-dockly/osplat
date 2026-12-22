package cpu

// Pruning at load, to measure what fewer splats buy before deciding how to
// make them fewer for good:
//
//   crop      keep the splats whose footprint (x, z) is inside a polygon, at
//             any height: the cut around the property that sandtable's
//             captures were given in an editor, without exporting a file.
//             The polygon is in the viewer's frame (RUB, as sandtable's
//             levels), picked in the game camera with K (see main.odin).
//   keep F    of what is left, keep the share F that contributes most:
//             opacity times the splat's footprint, the product of its two
//             largest scales. The faint and the small go first.
//
//   clean     drop the floaters, as the collector's align-ply does: a splat
//             fainter than --min-opacity, or whose longest axis is over
//             --max-size metres (the blobs that stand in for sky and far
//             background), or higher than --below: the sky over a roof is
//             often neither faint nor large. Before keep.
//
// All compact the array in place and keep the splats' order.

import "core:math"
import "core:slice"
import "core:strconv"
import "core:strings"

// Even-odd rule on (x, z). Points exactly on an edge may fall either way.
inside_footprint :: proc(poly: [][2]f32, x, z: f32) -> bool {
	inside := false
	n := len(poly)
	for i, j := 0, n - 1; i < n; j, i = i, i + 1 {
		a, b := poly[i], poly[j]
		if (a.y > z) != (b.y > z) {
			cross_x := a.x + (z - a.y) * (b.x - a.x) / (b.y - a.y)
			if x < cross_x do inside = !inside
		}
	}
	return inside
}

// Keeps the splats inside the polygon; returns the kept part of `splats`.
crop :: proc(splats: []Packed_Splat, poly: [][2]f32) -> []Packed_Splat {
	if len(poly) < 3 do return splats
	kept := 0
	for s in splats {
		if inside_footprint(poly, s.pos.x, s.pos.z) {
			splats[kept] = s
			kept += 1
		}
	}
	return splats[:kept]
}

// What --min-opacity, --max-size and --below drop; 0: no limit, for the
// height unless capped.
Clean :: struct {
	min_opacity: f32, // 0 to 1
	max_size:    f32, // metres, a splat's longest axis (1 sigma)
	below:       f32, // y, metres; the splats' centres
	capped:      bool, // below counts
}

clean_active :: proc(c: Clean) -> bool {
	return c.min_opacity > 0 || c.max_size > 0 || c.capped
}

clean_faint :: proc(c: Clean, s: Packed_Splat) -> bool {
	return c.min_opacity > 0 && f32(s.rgba >> 24) / 255 < c.min_opacity
}

clean_large :: proc(c: Clean, s: Packed_Splat) -> bool {
	return c.max_size > 0 && max(f32(s.scale[0]), f32(s.scale[1]), f32(s.scale[2])) > c.max_size
}

clean_high :: proc(c: Clean, s: Packed_Splat) -> bool {
	return c.capped && s.pos.y > c.below
}

clean_drops :: proc(c: Clean, s: Packed_Splat) -> bool {
	return clean_faint(c, s) || clean_large(c, s) || clean_high(c, s)
}

// Drops the floaters in place; how many were too faint, of the rest too
// large, and of the rest too high.
clean :: proc(splats: []Packed_Splat, c: Clean) -> (kept: []Packed_Splat, faint, large, high: int) {
	k := 0
	for s in splats {
		if clean_faint(c, s) do faint += 1
		else if clean_large(c, s) do large += 1
		else if clean_high(c, s) do high += 1
		else {
			splats[k] = s
			k += 1
		}
	}
	return splats[:k], faint, large, high
}

// The middle opacity and longest axis of the splats: limits that drop about
// half, for --check.
clean_medians :: proc(splats: []Packed_Splat) -> (opacity, size: f32) {
	if len(splats) == 0 do return
	v := make([]f32, len(splats))
	defer delete(v)
	for s, i in splats do v[i] = f32(s.rgba >> 24) / 255
	slice.sort(v)
	opacity = v[len(v) / 2]
	for s, i in splats do v[i] = max(f32(s.scale[0]), f32(s.scale[1]), f32(s.scale[2]))
	slice.sort(v)
	return opacity, v[len(v) / 2]
}

// How much a splat shows: opacity times the area of its footprint, up to π.
importance :: proc(s: Packed_Splat) -> f32 {
	a, b, c := f32(s.scale[0]), f32(s.scale[1]), f32(s.scale[2])
	smallest := min(a, b, c)
	// the two largest of three: their product is the total over the smallest
	two := a * b * c / smallest if smallest > 0 else max(a * b, b * c, a * c)
	return f32(s.rgba >> 24) / 255 * two
}

// Keeps exactly ceil(fraction × n) splats, those of the highest importance,
// in their order. Returns the kept part and the smallest importance kept.
keep_most :: proc(splats: []Packed_Splat, fraction: f32) -> (kept: []Packed_Splat, threshold: f32) {
	scores := make([]f32, len(splats))
	defer delete(scores)
	for s, i in splats do scores[i] = importance(s)
	mask: []bool
	mask, threshold = keep_mask(scores, fraction)
	defer delete(mask)
	k := 0
	for s, i in splats do if mask[i] {
		splats[k] = s
		k += 1
	}
	return splats[:k], threshold
}

// keep_most's choice as a mask over the scores: exactly ceil(fraction × n)
// true, the highest, ties taken in order. The export (cpu/export.odin) makes
// the same choice, so a pruned file holds the splats the viewer showed.
keep_mask :: proc(scores: []f32, fraction: f32, allocator := context.allocator) -> (mask: []bool, threshold: f32) {
	n := len(scores)
	mask = make([]bool, n, allocator)
	// ceil, forgiving the f32's rounding: 0.4 as an f32 is 0.40000001, and
	// 0.4 of 2000 is 800, not 801
	want := min(n, int(math.ceil(f64(fraction) * f64(n) - 1e-7 * f64(n))))
	if want >= n || n == 0 {
		for &m in mask do m = true
		return mask, 0
	}
	if want <= 0 do return mask, max(f32)
	sorted := slice.clone(scores)
	defer delete(sorted)
	slice.sort(sorted)
	threshold = sorted[n - want]
	above := 0
	for v in scores do if v > threshold do above += 1
	ties := want - above // splats at exactly the threshold that still fit
	for v, i in scores {
		if v > threshold || (v == threshold && ties > 0) {
			if v == threshold do ties -= 1
			mask[i] = true
		}
	}
	return mask, threshold
}

// The height under most of the cloud: the q quantile of y over every 8th
// splat. The ground plane that K picks on.
height_quantile :: proc(splats: []Packed_Splat, q: f32) -> f32 {
	if len(splats) == 0 do return 0
	ys := make([dynamic]f32, 0, len(splats) / 8 + 1)
	defer delete(ys)
	for i := 0; i < len(splats); i += 8 do append(&ys, splats[i].pos.y)
	slice.sort(ys[:])
	return ys[int(q * f32(len(ys) - 1) + 0.5)]
}

// "x,z;x,z;x,z..." as K prints it: at least three points.
parse_footprint :: proc(s: string, allocator := context.allocator) -> (poly: [][2]f32, ok: bool) {
	parts := strings.split(s, ";", context.temp_allocator)
	out := make([dynamic][2]f32, 0, len(parts), allocator)
	for part in parts {
		p := strings.trim_space(part)
		if p == "" do continue
		xz := strings.split(p, ",", context.temp_allocator)
		if len(xz) != 2 {
			delete(out)
			return nil, false
		}
		x, xok := strconv.parse_f32(strings.trim_space(xz[0]))
		z, zok := strconv.parse_f32(strings.trim_space(xz[1]))
		if !xok || !zok {
			delete(out)
			return nil, false
		}
		append(&out, [2]f32{x, z})
	}
	if len(out) < 3 {
		delete(out)
		return nil, false
	}
	return out[:], true
}
