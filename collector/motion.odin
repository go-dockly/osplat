package collector

import "core:encoding/base64"
import "core:math"

// Thumbnails are stretched to 16:9 whatever the source aspect: they are only
// compared with each other, and a fixed size keeps alignment simple.
THUMB_W :: 64
THUMB_H :: 36

@(private)
encode_thumb :: proc(g: Gray) -> string {
	raw := make([]u8, len(g.px))
	defer delete(raw)
	for p, i in g.px do raw[i] = u8(clamp(math.round(f64(p)), 0, 255))
	return base64.encode(raw) or_else ""
}

// A thumbnail at three sizes: coarse for the wide shift search, fine to
// refine it, tiny for the cheap duplicate pre-check. Each is normalised to
// zero mean and unit deviation, so a brighter or flatter copy of a view still
// compares as the same view.
@(private)
View :: struct {
	fine, coarse, tiny: Gray,
}

@(private)
decode_view :: proc(thumb: string) -> (v: View, err: Error) {
	raw, derr := base64.decode(thumb)
	if derr != nil do return v, fail("thumbnail: %v", derr)
	defer delete(raw)
	if len(raw) != THUMB_W * THUMB_H do return v, fail("thumbnail has the wrong size (re-run analyze --force)")
	g := Gray{THUMB_W, THUMB_H, make([]f32, len(raw))}
	for b, i in raw do g.px[i] = f32(b)
	// Smooth before comparing: at 64x36, foliage and rubble are close to
	// noise, and a sub-pixel move would read as a change of view.
	smooth(g)
	smooth(g)
	v = {g, resize_gray(g, THUMB_W / 2, THUMB_H / 2), resize_gray(g, THUMB_W / 4, THUMB_H / 4)}
	normalise(v.fine)
	normalise(v.coarse)
	normalise(v.tiny)
	return
}

// A [1 2 1] binomial blur, edges clamped.
@(private)
smooth :: proc(g: Gray) {
	tmp := make([]f32, len(g.px))
	defer delete(tmp)
	for y in 0 ..< g.h {
		r := g.px[y * g.w:][:g.w]
		for x in 0 ..< g.w do tmp[y * g.w + x] = (r[max(x - 1, 0)] + 2 * r[x] + r[min(x + 1, g.w - 1)]) / 4
	}
	for y in 0 ..< g.h {
		up, down := max(y - 1, 0) * g.w, min(y + 1, g.h - 1) * g.w
		for x in 0 ..< g.w do g.px[y * g.w + x] = (tmp[up + x] + 2 * tmp[y * g.w + x] + tmp[down + x]) / 4
	}
}

@(private)
normalise :: proc(g: Gray) {
	sum, sum2: f64
	for p in g.px {
		sum += f64(p)
		sum2 += f64(p) * f64(p)
	}
	n := f64(len(g.px))
	mean := sum / n
	// A flat frame has nothing to normalise; leave it flat rather than
	// blowing compression noise up into texture.
	std := max(deviation(sum, sum2, n), 4)
	for &p in g.px do p = f32((f64(p) - mean) / std)
}

// How one view relates to another after the best global shift.
@(private)
Motion :: struct {
	// Camera motion as a share of the frame: positive dx, the camera moved
	// right (the picture slid left); positive dy, it moved down.
	dx, dy:   f64,
	// 1 - overlap of the two frames at that shift.
	shift:    f64,
	// The mean difference left after aligning, in units of the thumbnail's
	// deviation: ~0 the same view, ~1.1 unrelated pictures. Forward flight,
	// zoom, turning and parallax show up here, not in shift.
	residual: f64,
}

// Bounds the search: below this much overlap a match is too small to trust,
// and the frames count as unrelated anyway.
@(private)
MIN_OVERLAP :: 0.45

@(private)
motion :: proc(a, b: View) -> Motion {
	reach :: 0.35
	_, sx, sy := best_shift(a.coarse, b.coarse, 0, 0, int(reach * f64(a.coarse.w)), int(reach * f64(a.coarse.h)))
	residual, fx, fy := best_shift(a.fine, b.fine, 2 * sx, 2 * sy, 2, 2)
	if math.is_inf(residual) do return {shift = 1, residual = 2}
	dx, dy := f64(fx) / f64(a.fine.w), f64(fy) / f64(a.fine.h)
	return {dx, dy, 1 - (1 - abs(dx)) * (1 - abs(dy)), residual}
}

// A cheap lower-bound-ish check on 16x9 thumbnails with small shifts, to skip
// full alignment of pairs that are clearly different.
@(private)
quick_residual :: proc(a, b: View) -> f64 {
	best, _, _ := best_shift(a.tiny, b.tiny, 0, 0, 2, 1)
	return best
}

// The shift within rx, ry of cx, cy that leaves the least difference;
// infinite when none overlaps enough.
@(private)
best_shift :: proc(a, b: Gray, cx, cy, rx, ry: int) -> (best: f64, x, y: int) {
	best, x, y = math.INF_F64, cx, cy
	for sy in cy - ry ..= cy + ry {
		for sx in cx - rx ..= cx + rx {
			if d, ok := difference(a, b, sx, sy); ok && d < best do best, x, y = d, sx, sy
		}
	}
	return
}

// The mean absolute difference where a(x, y) meets b(x - sx, y - sy).
@(private)
difference :: proc(a, b: Gray, sx, sy: int) -> (mean: f64, ok: bool) {
	x0, x1 := max(0, sx), min(a.w, a.w + sx)
	y0, y1 := max(0, sy), min(a.h, a.h + sy)
	area := (x1 - x0) * (y1 - y0)
	if area < int(MIN_OVERLAP * f64(a.w * a.h)) do return 0, false
	sum: f32
	for y in y0 ..< y1 {
		rb := b.px[(y - sy) * b.w + x0 - sx:][:x1 - x0]
		for p, i in a.px[y * a.w + x0:][:x1 - x0] do sum += abs(p - rb[i])
	}
	return f64(sum) / f64(area), true
}
