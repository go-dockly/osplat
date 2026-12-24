package collector

import "core:math"
import "core:strings"

import stbi "vendor:stb/image"

// Frames are measured at a common height so scores compare across sources:
// a 4K original and a 720p re-upload of the same view should get similar
// sharpness, which full-resolution Laplacians would not give.
WORK_HEIGHT :: 360

// The per-frame numbers select decides on. All are cheap, classical measures;
// nothing here needs a model.
Metrics :: struct {
	sharpness:  f64,     // variance of the Laplacian at WORK_HEIGHT
	brightness: f64,     // mean luma, 0-255
	contrast:   f64,     // luma standard deviation
	clipped:    f64,     // share of pixels crushed (<8) or blown (>247)
	flat:       f64,     // share of 8x8 blocks with almost no texture (sky, title cards, fades)
	thumb:      string,  // THUMB_W x THUMB_H luma, base64; select aligns these (motion.odin)
	histogram:  [16]f64, // luma histogram, sums to 1
}

@(private)
Gray :: struct {
	w, h: int,
	px:   []f32, // 0-255
}

@(private)
measure_file :: proc(path: string) -> (m: Metrics, err: Error) {
	x, y, channels: i32
	cpath := strings.clone_to_cstring(path)
	defer delete(cpath)
	// one channel of a JPEG is its luma plane as it is stored
	px := stbi.load(cpath, &x, &y, &channels, 1)
	if px == nil do return m, fail("%s", stbi.failure_reason())
	defer stbi.image_free(px)
	g := Gray{int(x), int(y), make([]f32, int(x) * int(y))}
	defer delete(g.px)
	for &p, i in g.px do p = f32(px[i])
	return measure(g)
}

@(private)
measure :: proc(g: Gray) -> (m: Metrics, err: Error) {
	if g.w < 16 || g.h < 16 do return m, fail("image too small")
	h := min(WORK_HEIGHT, g.h)
	w := int(math.round(f64(g.w) * f64(h) / f64(g.h)))
	small := resize_gray(g, w, h)
	defer delete(small.px)
	m.sharpness = laplacian_variance(small)
	m.brightness, m.contrast, m.clipped, m.histogram = tone(small)
	m.flat = flat_share(small, 8, 3)
	thumb := resize_gray(small, THUMB_W, THUMB_H)
	defer delete(thumb.px)
	m.thumb = encode_thumb(thumb)
	return
}

// An area average: each source pixel lands in exactly one target pixel. Good
// enough for shrinking, which is all it is used for. Always a copy.
@(private)
resize_gray :: proc(g: Gray, w, h: int) -> Gray {
	out := Gray{w, h, make([]f32, w * h)}
	if w == g.w && h == g.h {
		copy(out.px, g.px)
		return out
	}
	count := make([]f32, w * h)
	defer delete(count)
	for y in 0 ..< g.h {
		row := y * h / g.h * w
		for x in 0 ..< g.w {
			i := row + x * w / g.w
			out.px[i] += g.px[y * g.w + x]
			count[i] += 1
		}
	}
	for &p, i in out.px do if count[i] > 0 do p /= count[i]
	return out
}

@(private)
laplacian_variance :: proc(g: Gray) -> f64 {
	sum, sum2: f64
	n := 0
	for y in 1 ..< g.h - 1 {
		for x in 1 ..< g.w - 1 {
			i := y * g.w + x
			l := f64(g.px[i - 1] + g.px[i + 1] + g.px[i - g.w] + g.px[i + g.w] - 4 * g.px[i])
			sum += l
			sum2 += l * l
			n += 1
		}
	}
	mean := sum / f64(n)
	return sum2 / f64(n) - mean * mean
}

@(private)
deviation :: proc(sum, sum2, n: f64) -> f64 {
	mean := sum / n
	return math.sqrt(max(0, sum2 / n - mean * mean))
}

@(private)
tone :: proc(g: Gray) -> (mean, std, clipped: f64, histogram: [16]f64) {
	sum, sum2: f64
	clip := 0
	for p in g.px {
		v := f64(p)
		sum += v
		sum2 += v * v
		if p < 8 || p > 247 do clip += 1
		histogram[min(int(p) / 16, 15)] += 1
	}
	n := f64(len(g.px))
	for &h in histogram do h /= n
	return sum / n, deviation(sum, sum2, n), f64(clip) / n, histogram
}

// The share of size x size blocks whose standard deviation is below limit.
// Sky, haze, fades and title-card backgrounds are flat; they give COLMAP
// nothing to match.
@(private)
flat_share :: proc(g: Gray, size: int, limit: f64) -> f64 {
	flat, total := 0, 0
	for by := 0; by + size <= g.h; by += size {
		for bx := 0; bx + size <= g.w; bx += size {
			sum, sum2: f64
			for y in by ..< by + size {
				for p in g.px[y * g.w + bx:][:size] {
					v := f64(p)
					sum += v
					sum2 += v * v
				}
			}
			if deviation(sum, sum2, f64(size * size)) < limit do flat += 1
			total += 1
		}
	}
	return f64(flat) / f64(total) if total > 0 else 0
}

// The L1 distance of two histograms, 0-2.
@(private)
hist_distance :: proc(a, b: [16]f64) -> (d: f64) {
	for i in 0 ..< len(a) do d += abs(a[i] - b[i])
	return
}
