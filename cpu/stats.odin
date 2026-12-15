package cpu

// Frame-time statistics, computed the way sandtable's --bench does
// (app/bench.odin: sort, then index round(q * (n - 1))) so the two programs'
// p50 / p95 / p99 can be put side by side in the hand-over's table.

import "core:slice"

Summary :: struct {
	frames:   int,
	mean_ms:  f64,
	mean_fps: f64,
	p50_ms:   f64,
	p95_ms:   f64,
	p99_ms:   f64,
	max_ms:   f64,
}

summarize :: proc(ms: []f64) -> (s: Summary) {
	if len(ms) == 0 do return
	sorted := slice.clone(ms, context.temp_allocator)
	slice.sort(sorted)
	sum := 0.0
	for v in ms do sum += v
	s.frames = len(ms)
	s.mean_ms = sum / f64(len(ms))
	s.mean_fps = 1000 / s.mean_ms if s.mean_ms > 0 else 0
	s.p50_ms = quantile(sorted, 0.5)
	s.p95_ms = quantile(sorted, 0.95)
	s.p99_ms = quantile(sorted, 0.99)
	s.max_ms = sorted[len(sorted) - 1]
	return
}

// `sorted` ascending. sandtable's q().
quantile :: proc(sorted: []f64, q: f64) -> f64 {
	if len(sorted) == 0 do return 0
	return sorted[min(int(q * f64(len(sorted) - 1) + 0.5), len(sorted) - 1)]
}

// A rolling window for the live readout: the title should show the last
// half second, not the whole run.
Rolling :: struct {
	buf:  [256]f64,
	n:    int, // filled so far, up to len(buf)
	next: int,
}

rolling_push :: proc(r: ^Rolling, ms: f64) {
	r.buf[r.next] = ms
	r.next = (r.next + 1) % len(r.buf)
	r.n = min(r.n + 1, len(r.buf))
}

rolling_clear :: proc(r: ^Rolling) {
	r.n, r.next = 0, 0
}

rolling_summary :: proc(r: ^Rolling) -> Summary {
	return summarize(r.buf[:r.n])
}

// How a frame's tile pairs spread over the tiles (--stats): list lengths
// over every tile, empty ones included, and the share of all pairs in the
// heaviest 1% of tiles (at least one tile).
Tile_Spread :: struct {
	tiles, used:             int,
	mean:                    f64,
	p50, p90, p99, max:      int,
	top_n:                   int,
	top_share:               f64,
}

tile_spread :: proc(lengths: []u32) -> (d: Tile_Spread) {
	d.tiles = len(lengths)
	if d.tiles == 0 do return
	sorted := slice.clone(lengths, context.temp_allocator)
	slice.sort(sorted)
	total := 0
	for l in sorted {
		total += int(l)
		if l > 0 do d.used += 1
	}
	d.mean = f64(total) / f64(d.tiles)
	at :: proc(s: []u32, q: f64) -> int {return int(s[min(int(q * f64(len(s))), len(s) - 1)])}
	d.p50, d.p90, d.p99 = at(sorted, 0.5), at(sorted, 0.9), at(sorted, 0.99)
	d.max = int(sorted[len(sorted) - 1])
	d.top_n = max((d.tiles + 99) / 100, 1)
	top := 0
	for l in sorted[len(sorted) - d.top_n:] do top += int(l)
	d.top_share = f64(top) / f64(max(total, 1))
	return
}
