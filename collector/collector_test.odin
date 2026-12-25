package collector

import "core:fmt"
import "core:log"
import "core:math"
import "core:math/rand"
import "core:os"
import "core:slice"
import "core:strings"
import "core:testing"
import "core:time"

// Deterministic value noise at a few octaves: terrain-like detail at every
// scale, so shifts and blur behave as on real footage.
@(private = "file")
texture :: proc(w, h: int, seed: u64) -> Gray {
	state := rand.create(seed)
	gen := rand.default_random_generator(&state)
	acc := Gray{w, h, make([]f32, w * h)}
	for cell in ([]int{97, 41, 17, 7, 3}) {
		gw, gh := w / cell + 2, h / cell + 2
		grid := make([]f32, gw * gh)
		defer delete(grid)
		for &g in grid do g = rand.float32(gen)
		for y in 0 ..< h {
			y0 := y / cell
			ty := f32(y % cell) / f32(cell)
			for x in 0 ..< w {
				x0 := x / cell
				tx := f32(x % cell) / f32(cell)
				a := math.lerp(grid[y0 * gw + x0], grid[y0 * gw + x0 + 1], tx)
				b := math.lerp(grid[(y0 + 1) * gw + x0], grid[(y0 + 1) * gw + x0 + 1], tx)
				acc.px[y * w + x] += math.lerp(a, b, ty) * f32(cell)
			}
		}
	}
	lo, hi := acc.px[0], acc.px[0]
	for v in acc.px do lo, hi = min(lo, v), max(hi, v)
	for &v in acc.px do v = math.floor(20 + 215 * (v - lo) / (hi - lo))
	return acc
}

@(private = "file")
crop :: proc(src: Gray, x, y, w, h: int) -> Gray {
	out := Gray{w, h, make([]f32, w * h)}
	for row in 0 ..< h do copy(out.px[row * w:][:w], src.px[(y + row) * src.w + x:][:w])
	return out
}

@(private = "file")
box_blur :: proc(src: Gray, r: int) -> Gray {
	out := Gray{src.w, src.h, make([]f32, len(src.px))}
	for y in 0 ..< src.h do for x in 0 ..< src.w {
		sum: f32
		n := 0
		for yy in max(y - r, 0) ..= min(y + r, src.h - 1) do for xx in max(x - r, 0) ..= min(x + r, src.w - 1) {
			sum += src.px[yy * src.w + xx]
			n += 1
		}
		out.px[y * src.w + x] = math.floor(sum / f32(n))
	}
	return out
}

@(private = "file")
uniform :: proc(w, h: int, v: f32) -> Gray {
	out := Gray{w, h, make([]f32, w * h)}
	for &p in out.px do p = v
	return out
}

@(private = "file")
scored :: proc(t: ^testing.T, g: Gray) -> Metrics {
	m, err := measure(g)
	testing.expect(t, err == nil, why(err))
	return m
}

@(private = "file")
seen :: proc(t: ^testing.T, g: Gray) -> View {
	v, err := decode_view(scored(t, g).thumb)
	testing.expect(t, err == nil, why(err))
	return v
}

@(test)
scores_of_a_frame :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	land := texture(1280, 720, 1)
	sharp, blurred := scored(t, land), scored(t, box_blur(land, 3))
	testing.expectf(t, blurred.sharpness <= 0.5 * sharp.sharpness, "blur should halve sharpness: %v, %v", sharp.sharpness, blurred.sharpness)
	testing.expect(t, sharp.flat <= 0.2, "texture counted as flat")
	sky := scored(t, uniform(1280, 720, 180))
	testing.expect(t, sky.flat >= 0.99 && sky.sharpness <= 1)
	black := scored(t, uniform(640, 360, 2))
	testing.expect(t, black.brightness <= 3 && black.clipped >= 0.99)
	total: f64
	for h in sharp.histogram do total += h
	testing.expect(t, abs(total - 1) < 1e-9)

	// The same view at 4K and 720p must score alike: that is what measuring
	// at WORK_HEIGHT is for.
	big := texture(2560, 1440, 2)
	a, b := scored(t, big), scored(t, resize_gray(big, 1280, 720))
	testing.expectf(t, a.sharpness / b.sharpness > 0.8 && a.sharpness / b.sharpness < 1.25, "4K %v, 720p %v", a.sharpness, b.sharpness)
	_, err := measure(uniform(15, 100, 0))
	testing.expect(t, err != nil, "too small")
}

@(test)
how_far_a_view_moved :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	land := texture(1800, 1000, 3)
	base := seen(t, crop(land, 200, 100, 1280, 720))
	for c in ([][2]int{{0, 0}, {64, 0}, {-128, 36}, {256, -72}, {0, 144}}) {
		m := motion(base, seen(t, crop(land, 200 + c[0], 100 + c[1], 1280, 720)))
		// A crop further right is a camera moved right. One fine thumbnail
		// pixel is 20 source px, the tolerance.
		x, y := f64(c[0]) / 1280, f64(c[1]) / 720
		testing.expectf(t, abs(m.dx - x) <= 1.0 / THUMB_W && abs(m.dy - y) <= 1.0 / THUMB_H, "%v: %v", c, m)
		testing.expectf(t, m.residual <= 0.3, "%v: %v after aligning the same picture", c, m)
	}
	other := motion(base, seen(t, crop(texture(1800, 1000, 4), 200, 100, 1280, 720)))
	testing.expectf(t, other.residual >= 0.6, "unrelated pictures aligned: %v", other)
}

@(test)
the_shift_is_exact :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	land := texture(80, 60, 15)
	a := crop(land, 10, 10, 40, 30)
	for s in ([][2]int{{0, 0}, {3, 0}, {-4, 2}, {5, -3}}) {
		b := crop(land, 10 + s[0], 10 + s[1], 40, 30)
		d, ok := difference(a, b, s[0], s[1])
		testing.expectf(t, ok && d == 0, "%v: %v", s, d)
		best, x, y := best_shift(a, b, 0, 0, 6, 6)
		testing.expectf(t, best == 0 && x == s[0] && y == s[1], "%v: found %d, %d", s, x, y)
	}
	_, ok := difference(a, a, 30, 0)
	testing.expect(t, !ok, "too little overlap to trust")
}

@(test)
cuts_in_scdets_log :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	// a "cut" at 0 is the first frame
	cuts := parse_cuts(`[scdet @ 0x5631] lavfi.scd.score: 17.230, lavfi.scd.time: 0
frame=    0 fps=0.0 q=-0.0 size=       0kB time=00:00:00.00 bitrate=N/A speed=   0x    [scdet @ 0x5631] lavfi.scd.score: 34.896, lavfi.scd.time: 6
[scdet @ 0x5631] lavfi.scd.score: 42.475, lavfi.scd.time: 8.0333
[scdet @ 0x5631] lavfi.scd.score: 12.0, lavfi.scd.time: 8.0333
`)
	testing.expect_value(t, fmt.tprint(cuts), "[6000, 8033]")
}

// A dataset in memory: frames of each source in order, measured, with the
// manifest and analysis select reads.
@(private = "file")
Flight :: struct {
	manifest: Manifest,
	scores:   [dynamic]Frame_Analysis,
}

@(private = "file")
film :: proc(t: ^testing.T, f: ^Flight, source: string, g: Gray) {
	n := 0
	for r in f.manifest.frames do if r.source == source do n += 1
	path := fmt.aprintf("images/%s_%06d.jpg", source, n)
	append(&f.manifest.frames, Frame_Record{path = path, source = source, category = "aerial", timestamp_ms = i64(n) * 500, frame = n, width = g.w, height = g.h})
	a := Frame_Analysis{path = path}
	m := scored(t, g)
	a.sharpness, a.brightness, a.contrast, a.clipped, a.flat, a.thumb, a.histogram = m.sharpness, m.brightness, m.contrast, m.clipped, m.flat, m.thumb, m.histogram
	append(&f.scores, a)
}

@(private = "file")
choose :: proc(f: ^Flight, sources: ..Source_Record) -> Selection {
	for s in sources do append(&f.manifest.sources, s)
	return select_frames(f.manifest, {frames = f.scores[:]}, DEFAULT_SETTINGS)
}

@(private = "file")
cut_at :: proc(name: string, cuts: ..i64) -> Source_Record {
	return {path = name, width = 1280, height = 720, cuts_ms = slice.clone(cuts), cuts_detected = true}
}

// "0:K 0:sim 1:dar": each frame's shot, and K or why not
@(private = "file")
decisions :: proc(sel: Selection, source: string) -> string {
	b := strings.builder_make()
	for d in sel.decisions do if d.source == source do fmt.sbprintf(&b, "%d:%s ", d.shot, "K" if d.keep else d.reason[:3])
	return strings.to_string(b)
}

@(test)
a_flight_is_thinned_out :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	land := texture(2400, 1000, 5)
	f: Flight
	// Shot 0: a pan, 64 px (5%) a sample, with one blurred sample in it.
	for i in 0 ..< 12 {
		g := crop(land, 40 + 64 * i, 140, 1280, 720)
		film(t, &f, "a", box_blur(g, 4) if i == 5 else g)
	}
	// Then a hover: six identical samples of the pan's end.
	for _ in 0 ..< 6 do film(t, &f, "a", crop(land, 40 + 64 * 11, 140, 1280, 720))
	// Shot 1 (after a cut): a fade to black, then sky.
	for v in ([]f32{3, 3, 190}) do film(t, &f, "a", uniform(1280, 720, v))
	sel := choose(&f, cut_at("a", 9000))
	got := decisions(sel, "a")
	d := sel.decisions
	testing.expect_value(t, d[5].reason, BLUR)
	testing.expect(t, d[18].shot == 1 && d[18].reason == DARK && d[19].reason == DARK && d[20].reason == FLAT, got)
	// 12 pan samples, 55% of a frame in all: a keyframe every ~20% gives 3-4.
	// The hover adds nothing: its frames repeat the pan's last view.
	testing.expect(t, sel.kept >= 3 && sel.kept <= 5, got)
	hover := 0
	for h in d[12:18] do if h.keep do hover += 1
	testing.expect(t, hover <= 1, got)
	for x in d {
		if x.reason == SIMILAR {
			better := false
			for k in d do better ||= k.path == x.ref && k.keep && k.sharpness >= x.sharpness
			testing.expectf(t, better, "%s: stood in for by %q, which is not kept or not sharper", x.path, x.ref)
		}
		testing.expect(t, x.warn == "", x.warn)
	}
	testing.expect_value(t, sel.sources[0].shots, 2)
	total := sel.kept
	for r in REASONS do total += sel.reasons[r]
	testing.expect_value(t, total, 21)
}

@(test)
jumps_and_a_view_filmed_twice :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	land := texture(3000, 1000, 6)
	f: Flight
	// Source a jumps 40% between samples: too little overlap.
	for i in 0 ..< 4 do film(t, &f, "a", crop(land, 40 + 512 * i, 140, 1280, 720))
	// Source b re-films a's first view, brighter.
	brighter := crop(land, 40, 140, 1280, 720)
	for &p in brighter.px do p = min(255, p + 25)
	film(t, &f, "b", brighter)
	film(t, &f, "b", crop(texture(1600, 900, 7), 0, 0, 1280, 720))
	sel := choose(&f, cut_at("a"), cut_at("b"))
	testing.expect_value(t, sel.sources[0].gaps, 3)
	// Equal pixels and similar sharpness: whichever of the pair wins, exactly
	// one of a's first frame and b's re-film is a duplicate of the other.
	testing.expect(t, (sel.decisions[0].reason == DUPLICATE) != (sel.decisions[4].reason == DUPLICATE), decisions(sel, "b"))
	testing.expect_value(t, sel.decisions[5].reason, "")
}

@(test)
cuts_without_scdet :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	f: Flight
	land, dark := texture(1800, 900, 8), texture(1800, 900, 9)
	for &p in dark.px do p = math.floor(p / 3)
	for i in 0 ..< 3 do film(t, &f, "a", crop(land, 40 * i, 0, 1280, 720))
	for i in 0 ..< 3 do film(t, &f, "a", crop(dark, 40 * i, 0, 1280, 720))
	sel := choose(&f, Source_Record{path = "a"}) // an old manifest
	testing.expect(t, sel.sources[0].cuts_from == "frames" && sel.sources[0].shots == 2 && sel.decisions[3].shot == 1, decisions(sel, "a"))
}

@(test)
the_way_back_adds_nothing :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	land := texture(2600, 1000, 10)
	f: Flight
	// One shot, out and back over the same ground, 64 px a sample.
	for i in 0 ..= 18 do film(t, &f, "a", crop(land, 40 + 64 * i, 140, 1280, 720))
	for i := 17; i >= 0; i -= 1 do film(t, &f, "a", crop(land, 40 + 64 * i, 140, 1280, 720))
	sel := choose(&f, cut_at("a"))
	out, back := 0, 0
	for d, i in sel.decisions do if d.keep {
		if i <= 18 do out += 1
		else do back += 1
	}
	// At most the keyframes next to the turn (exempt as neighbours) survive.
	testing.expect(t, out >= 4 && back <= 2, decisions(sel, "a"))
}

@(test)
a_frame_at_a_cut_joins_its_own_side :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	f: Flight
	for seed in ([]u64{11, 12}) {
		land := texture(1800, 900, seed)
		for i in 0 ..< 4 do film(t, &f, "a", crop(land, 30 * i, 0, 1280, 720))
	}
	// scdet's time lands a little after the nominal time of the first new
	// frame (2000 ms), so that frame starts out in the old shot.
	sel := choose(&f, cut_at("a", 2070))
	testing.expect(t, sel.decisions[4].shot == 1 && sel.decisions[3].shot == 0, decisions(sel, "a"))
}

// Ten samples of crisp detail, then ten of soft, hazy content (as when the
// camera turns from the truss to distant slopes). The soft stretch is content,
// not motion blur, and must not be rejected.
@(test)
blur_is_judged_nearby :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	f: Flight
	crisp, soft := texture(2000, 900, 13), box_blur(texture(2000, 900, 14), 3)
	for i in 0 ..< 10 do film(t, &f, "a", crop(crisp, 40 * i, 0, 1280, 720))
	for i in 0 ..< 10 do film(t, &f, "a", crop(soft, 40 * i, 0, 1280, 720))
	sel := choose(&f, cut_at("a"))
	testing.expect(t, sel.reasons[BLUR] == 0, decisions(sel, "a"))
}

@(test)
the_sheet_is_safe_and_whole :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	sel := Selection{generated_at = "2026-12-24T02:45:00Z", frames = 2, kept = 1}
	sel.reasons[SIMILAR] = 1
	append(&sel.sources, Source_Summary{path = `<b>"a" & 'b'.mp4`, shots = 1, frames = 2, kept = 1})
	append(&sel.decisions, Decision{path = "images/a.jpg", source = `<b>"a" & 'b'.mp4`, keep = true, timestamp_ms = 61250})
	append(&sel.decisions, Decision{path = "images/b.jpg", source = `<b>"a" & 'b'.mp4`, reason = SIMILAR, ref = "images/a.jpg"})
	html := sheet_html(sel)
	testing.expect(t, strings.contains(html, "<h2>&lt;b&gt;&#34;a&#34; &amp; &#39;b&#39;.mp4</h2>"))
	testing.expect(t, strings.contains(html, "generated 2026-12-24 02:45 UTC") && strings.contains(html, "#0 1:01.2"))
	testing.expect_value(t, strings.count(html, "<figure class="), 2)
	testing.expect(t, strings.contains(html, `<figure class="similar"`) && strings.contains(html, "similar → images/a.jpg"))
	testing.expect(t, !strings.contains(html, "%!"), "a format went wrong")
}

// ---- files

@(private)
has_ffmpeg :: proc() -> bool {
	_, _, err := capture("ffmpeg", "-version")
	if err != nil do log.warn("no ffmpeg: this test did nothing")
	return err == nil
}

// Fresh and empty; the caller removes it.
@(private)
test_dir :: proc(t: ^testing.T) -> string {
	dir, err := os.make_directory_temp("", "osplat-test-*", context.allocator)
	testing.expect(t, err == nil)
	return dir
}

@(private)
put :: proc(t: ^testing.T, path, text: string) {
	testing.expect(t, make_dir(os.dir(path)) == nil)
	testing.expect(t, write_text(path, text) == nil)
}

@(test)
videos_are_found_but_not_history :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	dir := test_dir(t)
	defer os.remove_all(dir)
	for name in ([]string{"b.MOV", "drone/a.mp4", "Historical/old.mp4", "notes.txt", "a.jpg"}) do put(t, join(dir, name), "")
	names :: proc(v: []Video) -> string {
		out := make([dynamic]string)
		for x in v do append(&out, x.rel)
		return strings.join(out[:], " ")
	}
	videos, err := find_videos(dir)
	testing.expect(t, err == nil && names(videos) == "b.MOV drone/a.mp4", names(videos))
	videos, _ = find_videos(strings.concatenate({dir, "/"}), historical = true)
	testing.expect_value(t, names(videos), "Historical/old.mp4 b.MOV drone/a.mp4")
	videos, _ = find_videos(dir, recursive = false)
	testing.expect_value(t, names(videos), "b.MOV")
	videos, _ = find_videos(join(dir, "drone/a.mp4"))
	testing.expect_value(t, names(videos), "a.mp4")
	_, err = find_videos(join(dir, "notes.txt"))
	testing.expect(t, err != nil)
	_, err = find_videos(join(dir, "nowhere"))
	testing.expect(t, err != nil)
}

// These name the images of every dataset there is: another name for the same
// video would extract it a second time.
@(test)
names_of_sources_stay :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	testing.expect_value(t, source_id("DJI_0003.MP4"), "dji_0003_c25b27e3")
	testing.expect_value(t, source_id("drone/DJI_0003.MP4"), "dji_0003_078375c7")
	testing.expect_value(t, source_id("--.mp4"), "video_7fb844d9")
	testing.expect_value(t, infer_category("Drone/x/a.mp4"), "aerial")
	testing.expect_value(t, infer_category("x/walk/a.mp4"), "ground")
	testing.expect_value(t, infer_category("drone.mp4"), "unspecified")
}

@(test)
a_video_gone_is_pruned_when_asked :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	dir := test_dir(t)
	defer os.remove_all(dir)
	// ground/clip.mp4 was extracted once; now only aerial/ has a clip.mp4
	old := fmt.aprintf("%s/%s_000000.jpg", dir, source_id("ground/clip.mp4"))
	keep := fmt.aprintf("%s/%s_000000.jpg", dir, source_id("aerial/clip.mp4"))
	put(t, old, "x")
	put(t, keep, "x")
	m: Manifest
	for name in ([]string{"ground/clip.mp4", "aerial/clip.mp4"}) {
		append(&m.sources, Source_Record{path = name})
		append(&m.frames, Frame_Record{source = name})
	}
	videos := []Video{{"", "aerial/clip.mp4"}}
	testing.expect(t, report_missing(&m, videos, dir, false) == nil)
	testing.expect(t, len(m.sources) == 2 && os.exists(old), "without --prune nothing changes")
	testing.expect(t, report_missing(&m, videos, dir, true) == nil)
	testing.expect(t, len(m.sources) == 1 && m.sources[0].path == "aerial/clip.mp4" && len(m.frames) == 1)
	testing.expect(t, !os.exists(old) && os.exists(keep))
}

// A dataset made from home/videos and asked for as home once a clip was
// added: the old video is the same one, not a second. One that is only
// somewhere else (another folder, two candidates) is left, with a warning.
@(test)
the_same_video_from_another_folder :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	Case :: struct {
		had:  string,
		now:  []string,
		kept: bool,
	}
	for c in ([]Case {
		{"a.mp4", {"videos/a.mp4", "videos/c.mp4"}, false},
		{"videos/a.mp4", {"a.mp4"}, false},
		{"aerial/a.mp4", {"ground/a.mp4"}, true},
		{"a.mp4", {"aerial/a.mp4", "ground/a.mp4"}, true},
		{"a.mp4", {"videos/ba.mp4"}, true},
	}) {
		dir := test_dir(t)
		defer os.remove_all(dir)
		frame := fmt.aprintf("%s/%s_000000.jpg", dir, source_id(c.had))
		put(t, frame, "x")
		m: Manifest
		append(&m.sources, Source_Record{path = c.had})
		append(&m.frames, Frame_Record{source = c.had})
		videos := make([dynamic]Video)
		for v in c.now do append(&videos, Video{"", v})
		testing.expect(t, report_missing(&m, videos[:], dir, false) == nil)
		kept := len(m.sources) == 1 && len(m.frames) == 1 && os.exists(frame)
		testing.expectf(t, kept == c.kept, "%s, now %v: kept %v", c.had, c.now, kept)
	}
}

// A finished dataset is ready whatever interval it was sampled at; a video
// added or a reconstruction cut short is not.
@(test)
when_a_dataset_is_ready :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	dir := test_dir(t)
	defer os.remove_all(dir)
	videos, ds := join(dir, "in"), join(dir, "ds")
	put(t, join(videos, "a.mp4"), "")
	testing.expect_value(t, dataset_status(videos, ds), "new dataset")
	m := Manifest{interval = "123ms"}
	append(&m.sources, Source_Record{path = "a.mp4"})
	put(t, join(ds, "recon/undistorted/sparse/0/images.txt"), "")
	testing.expect(t, write_json(join(ds, "manifest.json"), m) == nil)
	testing.expect(t, write_json(join(ds, "recon/report.json"), Reconstruct_Report{}) == nil)
	testing.expect(t, write_json(join(ds, "recon/state.json"), Reconstruct_State{mapping = "x"}) == nil)
	testing.expect_value(t, dataset_status(videos, ds), "no finished reconstruction")
	testing.expect(t, write_json(join(ds, "recon/state.json"), Reconstruct_State{mapping = "x", undistort = "y"}) == nil)
	for input in ([]string{videos, join(videos, "a.mp4"), dir}) do testing.expect_value(t, dataset_status(input, ds), "ready")
	testing.expect_value(t, why_extract(videos, ds, 250 * time.Millisecond), "sampled at 123ms, want 250ms")
	testing.expect_value(t, why_extract(videos, ds, 123 * time.Millisecond), "")
	put(t, join(videos, "b.mp4"), "")
	testing.expect_value(t, dataset_status(videos, ds), "1 new video(s)")
	testing.expect_value(t, why_extract(videos, ds, 123 * time.Millisecond), "1 new video(s)")
}

@(test)
durations_as_the_manifest_has_them :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	for text in ([]string{"250ms", "500ms", "1.5s", "1s", "1m30s", "125ms", "12.5ms", "1h0m0s"}) {
		d, ok := parse_duration(text)
		testing.expect(t, ok && fmt.tprint(d) == text, text)
	}
	d, ok := parse_duration("0.25s")
	testing.expect(t, ok && fmt.tprint(d) == "250ms")
	for text in ([]string{"", "250", "ms", "1x", "1..5s", "-1s"}) {
		_, ok = parse_duration(text)
		testing.expect(t, !ok, text)
	}
}

@(test)
flags_over_the_defaults :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	testing.expect_value(t, command({"select"}), 1)
	testing.expect_value(t, command({"select", "--nope"}), 1)
	testing.expect_value(t, command({"nope"}), 2)
}

// The whole of extract, analyze and select on a real video, when ffmpeg is
// there to make one.
@(test)
from_a_video_to_its_keyframes :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	if !has_ffmpeg() do return
	dir := test_dir(t)
	defer os.remove_all(dir)
	put(t, join(dir, "in/drone/DJI_0001.SRT"), DJI_OLD)
	_, _, err := capture("ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=12:d=3", "-c:v", "mpeg4", "-q:v", "2", join(dir, "in/drone/DJI_0001.MP4"))
	testing.expect(t, err == nil, why(err))
	ds := join(dir, "ds")
	e := extract_defaults()
	e.input, e.output, e.interval = join(dir, "in"), ds, "250ms"
	for _ in 0 ..< 2 { // a second time replaces the first
		err = extract(e)
		testing.expect(t, err == nil, why(err))
	}
	m, merr := read_manifest(ds)
	testing.expect(t, merr == nil && len(m.sources) == 1 && len(m.frames) == 12, why(merr))
	tel := m.sources[0].telemetry.? or_else {}
	testing.expect(t, tel.f_number == 1.7 && tel.from == "DJI_0001.SRT" && m.sources[0].category == "aerial")
	testing.expect(t, m.frames[11].timestamp_ms == 2750 && m.frames[11].width == 640 && os.exists(join(ds, m.frames[11].path)))
	a := analyze_defaults()
	a.dataset = ds
	err = analyze(a)
	testing.expect(t, err == nil, why(err))
	s := select_defaults()
	s.dataset = ds
	err = select(s)
	testing.expect(t, err == nil, why(err))
	names, nerr := read_selected(join(ds, "selected.txt"))
	testing.expect(t, nerr == nil && len(names) > 0 && os.exists(join(ds, "sheet.html")))
}

@(test)
the_mesh_in_the_report :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	log := `train: after  held out (2 photos) opaque, as an engine draws it: PSNR 9.10 dB, SSIM 0.2000  |  brightness fitted 9.9 dB  |  soft, as trained: 9.2 dB, 0.21
train: inside the scene (62% of the held-out photos, where the splats are solid) opaque: PSNR 17.85 dB, SSIM 0.6120
export: 5123 triangles, 9000 vertices -> /x/scene.glb`
	testing.expect_value(t, mesh_line(log), "mesh: 5123 triangles: 17.85 dB, SSIM 0.6120 on the held-out photos where the scene is")
	testing.expect_value(t, mesh_line("triangles: none is left at step 3"), "")
}
