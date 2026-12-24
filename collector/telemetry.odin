package collector

import "core:fmt"
import "core:os"
import "core:slice"
import "core:strings"

// Drone telemetry: DJI writes one subtitle entry per second (older models,
// "F/1.7, SS 190.06, ISO 100, ... GPS (lon, lat, n), D 10.90m, H 0.20m") or
// per frame (newer, "[iso: 100] [shutter: 1/400.0] [fnum: 1.7]
// [focal_len: 24.00] [latitude: ..] [rel_alt: ..]"), either as a mov_text
// stream inside the MP4 or as an .SRT beside it.
//
// Only a summary is kept, in the manifest: what identifies the camera
// (aperture, 35 mm-equivalent focal length, resolution), whether digital
// zoom was used (it changes the focal length mid-shot), and the height band
// flown. Coordinates are left out unless --keep-gps: these datasets live in
// a public repository, and a home flight's GPS is the home's address.

Telemetry :: struct {
	format:           string, // "dji"
	from:             string, // "stream" or the .srt file name
	samples:          int,
	f_number:         f64,
	focal_35mm:       f64, // only newer DJI models write it; 0: not known
	digital_zoom_max: f64,
	iso_median:       f64,
	shutter_median:   f64, // 1/x seconds
	height_min_m:     Maybe(f64) `json:"height_min_m,omitempty"`, // relative to take-off
	height_max_m:     Maybe(f64) `json:"height_max_m,omitempty"`,
	has_gps:          bool,
	// Height above take-off over time, for scaling the model to metres
	// (align.odin). Heights only: they say nothing about where the flight was.
	heights:          []Height_Sample `json:"heights,omitempty"`,
	latitude:         Maybe(f64) `json:"latitude,omitempty"`, // --keep-gps only
	longitude:        Maybe(f64) `json:"longitude,omitempty"`,
}

Height_Sample :: struct {
	ms: i64, // video time at the entry's start
	m:  f64,
}

// One subtitle entry; a field it did not have is nil.
@(private)
Sample :: struct {
	start_ms:                                 Maybe(i64),
	fnum, shutter, iso, dzoom, focal, height: Maybe(f64),
	gps:                                      Maybe([2]f64), // latitude, longitude
}

Telemetry_Options :: struct {
	input:    string `usage:"the video, or directory, extract was run on"`,
	dataset:  string `usage:"dataset directory"`,
	keep_gps: bool `usage:"store the median position (left out by default: datasets are public)"`,
	ffmpeg:   string `usage:"ffmpeg executable"`,
	ffprobe:  string `usage:"ffprobe executable"`,
}

telemetry_defaults :: proc() -> Telemetry_Options {
	return {ffmpeg = "ffmpeg", ffprobe = "ffprobe"}
}

refresh_telemetry :: proc(o: Telemetry_Options) -> Error {
	if o.input == "" || o.dataset == "" do return fail("--input and --dataset are required")
	m := read_manifest(o.dataset) or_return
	dir := o.input
	if os.is_file(dir) do dir = os.dir(dir) // one video: its record is by its name
	for &src in m.sources {
		video := join(dir, src.path)
		if !os.exists(video) {
			fmt.eprintfln("%s: not under %s", src.path, dir)
			continue
		}
		t, err := read_telemetry(o.ffmpeg, o.ffprobe, video, o.keep_gps)
		if err != nil {
			fmt.eprintfln("%s: %s", src.path, why(err))
			continue
		}
		src.telemetry = t
		fmt.printfln("%s: %s", src.path, telemetry_line(t))
	}
	return write_json(join(o.dataset, "manifest.json"), m)
}

// nil without an error for a video without telemetry.
@(private)
read_telemetry :: proc(ffmpeg, ffprobe, video: string, keep_gps: bool) -> (t: Maybe(Telemetry), err: Error) {
	text, from := telemetry_text(ffmpeg, ffprobe, video) or_return
	samples := parse_dji(text)
	if len(samples) == 0 do return nil, nil
	sum := summarise(samples, keep_gps)
	sum.from = from
	return sum, nil
}

// An .SRT beside the video (DJI's "video captions") first, then the first
// subtitle stream in the file.
@(private)
telemetry_text :: proc(ffmpeg, ffprobe, video: string) -> (text, from: string, err: Error) {
	base := strings.trim_suffix(video, os.ext(video))
	for ext in ([]string{".SRT", ".srt"}) {
		path := strings.concatenate({base, ext})
		if data, rerr := os.read_entire_file(path, context.allocator); rerr == nil do return string(data), os.base(path), nil
	}
	streams, _ := capture(ffprobe, "-v", "error", "-select_streams", "s", "-show_entries", "stream=index", "-of", "csv=p=0", video) or_return
	if strings.trim_space(streams) == "" do return "", "", nil
	out, _ := capture(ffmpeg, "-hide_banner", "-loglevel", "error", "-i", video, "-map", "0:s:0", "-f", "srt", "-") or_return
	return out, "stream", nil
}

// One sample per SRT entry that carries any camera field; other subtitles (a
// title, a timestamp) are skipped.
@(private)
parse_dji :: proc(text: string) -> []Sample {
	out: [dynamic]Sample
	rest, _ := strings.replace_all(text, "\r\n", "\n")
	for block in strings.split_iterator(&rest, "\n\n") {
		body := without_tags(block)
		defer delete(body)
		s: Sample
		if v, ok := dji_field(body, "f/", "fnum"); ok do s.fnum = v / 100 if v >= 20 else v // Phantom-era "fnum: 280" is f/2.8
		if v, ok := dji_field(body, "ss ", "shutter", "1/"); ok do s.shutter = v
		if v, ok := dji_field(body, "iso ", "iso"); ok do s.iso = v
		if v, ok := dji_field(body, "dzoom ", "dzoom_ratio"); ok do s.dzoom = v / 10000 if v >= 100 else v // "dzoom_ratio: 10000" is 1.0x
		if v, ok := dji_field(body, "", "focal_len"); ok do s.focal = v / 10 if v >= 100 else v // "focal_len: 240" is 24 mm
		// Position and height alone do not make a sample.
		found := s.fnum != nil || s.shutter != nil || s.iso != nil || s.dzoom != nil || s.focal != nil
		if !found do continue
		s.gps = dji_position(body)
		if v, ok := dji_field(body, "h ", "rel_alt"); ok do s.height = v
		s.start_ms = srt_start(block)
		append(&out, s)
	}
	return out[:]
}

// Without <font ..> and the like, in lower case: DJI's spelling varies.
@(private)
without_tags :: proc(text: string) -> string {
	b := strings.builder_make(context.temp_allocator)
	rest := text
	for {
		open := strings.index_byte(rest, '<')
		close := strings.index_byte(rest[max(open, 0):], '>')
		if open < 0 || close < 0 do break
		strings.write_string(&b, rest[:open])
		strings.write_byte(&b, ' ')
		rest = rest[open + close + 1:]
	}
	strings.write_string(&b, rest)
	return strings.to_lower(strings.to_string(b))
}

// The old format's `word` ("iso 100"), standing on its own, or the new one's
// `key` ("[iso: 100]"), its value after `before` if given. The word ends with
// what must come before the number.
@(private)
dji_field :: proc(body, word, key: string, before := "") -> (x: f64, ok: bool) {
	if word != "" {
		rest := body
		for skip_past(&rest, word) {
			at := len(body) - len(rest) - len(word)
			if at > 0 && is_word(body[at - 1]) do continue
			signed := word == "h " // below take-off
			if word == "f/" && !(len(rest) > 0 && (rest[0] == '.' || rest[0] >= '0' && rest[0] <= '9')) do continue
			if x, ok = take_number(&rest, signed); ok do return
		}
	}
	rest := body
	for skip_past(&rest, "[") {
		r := rest
		// rel_alt shares its bracket with abs_alt: a key is only the first
		if !take_literal(&r, key) do continue
		r = strings.trim_left_space(r)
		if !take_literal(&r, ":") do continue
		r = strings.trim_left_space(r)
		if !take_literal(&r, before) do continue
		if x, ok = take_number(&r, true); ok do return
	}
	return 0, false
}

@(private)
is_word :: proc(c: u8) -> bool {
	return c == '_' || c >= '0' && c <= '9' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z'
}

// Latitude and longitude; nil at 0, 0, which is written before there is a fix.
@(private)
dji_position :: proc(body: string) -> Maybe([2]f64) {
	rest := body
	for skip_past(&rest, "gps") {
		at := len(body) - len(rest) - len("gps")
		if at > 0 && is_word(body[at - 1]) do continue
		r := strings.trim_left_space(rest)
		take_literal(&r, "(") or_continue
		// the old format is (longitude, latitude, satellites)
		lon := take_number(&r, true) or_continue
		r = strings.trim_left_space(r)
		take_literal(&r, ",") or_continue
		lat := take_number(&r, true) or_continue
		return [2]f64{lat, lon} if lat != 0 || lon != 0 else nil
	}
	lat, lat_ok := dji_field(body, "", "latitude")
	lon, lon_ok := dji_field(body, "", "longitude")
	if !lon_ok do lon, lon_ok = dji_field(body, "", "longtitude") // DJI spells it both ways
	if !lat_ok || !lon_ok || lat == 0 && lon == 0 do return nil
	return [2]f64{lat, lon}
}

// "00:01:02,500 -->" in ms.
@(private)
srt_start :: proc(block: string) -> Maybe(i64) {
	arrow := strings.index(block, "-->")
	if arrow < 0 do return nil
	line := block[strings.last_index_byte(block[:arrow], '\n') + 1:arrow]
	n: [3]int
	for &v, i in n {
		ok: bool
		if v, ok = take_int(&line); !ok do return nil
		if i < 2 && !take_literal(&line, ":") do return nil
	}
	if !take_literal(&line, ",") && !take_literal(&line, ".") do return nil
	ms, scale := 0, 100
	for c in transmute([]u8)line {
		if c < '0' || c > '9' do break
		ms += int(c - '0') * scale
		scale /= 10
	}
	return i64(((n[0] * 60 + n[1]) * 60 + n[2]) * 1000 + ms)
}

@(private)
summarise :: proc(samples: []Sample, keep_gps: bool) -> Telemetry {
	t := Telemetry{format = "dji", samples = len(samples)}
	values: [6][dynamic]f64
	lats, lons: [dynamic]f64
	defer {
		for v in values do delete(v)
		delete(lats)
		delete(lons)
	}
	heights: [dynamic]Height_Sample
	for s in samples {
		for v, i in ([5]Maybe(f64){s.fnum, s.focal, s.iso, s.shutter, s.dzoom}) do if x := v.? or_else 0; x > 0 do append(&values[i], x)
		if h, ok := s.height.?; ok {
			append(&values[5], h)
			if ms, timed := s.start_ms.?; timed do append(&heights, Height_Sample{ms, h})
		}
		if p, ok := s.gps.?; ok {
			append(&lats, p[0])
			append(&lons, p[1])
		}
	}
	for v in values do slice.sort(v[:])
	t.f_number, t.focal_35mm, t.iso_median, t.shutter_median = middle(values[0][:]), middle(values[1][:]), middle(values[2][:]), middle(values[3][:])
	if z := values[4]; len(z) > 0 do t.digital_zoom_max = z[len(z) - 1]
	if h := values[5]; len(h) > 0 do t.height_min_m, t.height_max_m = h[0], h[len(h) - 1]
	t.heights = heights[:]
	t.has_gps = len(lats) > 0
	if t.has_gps && keep_gps {
		slice.sort(lats[:])
		slice.sort(lons[:])
		t.latitude, t.longitude = middle(lats[:]), middle(lons[:])
	}
	return t
}

// The median of what is sorted already; 0 of nothing.
@(private)
middle :: proc(sorted: []f64) -> f64 {
	return sorted[len(sorted) / 2] if len(sorted) > 0 else 0
}

@(private)
telemetry_line :: proc(telemetry: Maybe(Telemetry)) -> string {
	t, ok := telemetry.?
	if !ok do return "no telemetry"
	b := strings.builder_make()
	fmt.sbprintf(&b, "%s telemetry (%s, %d samples)", t.format, t.from, t.samples)
	if t.f_number > 0 do fmt.sbprintf(&b, ", f/%.1f", t.f_number)
	if t.focal_35mm > 0 do fmt.sbprintf(&b, ", %.0f mm equiv.", t.focal_35mm)
	if t.digital_zoom_max > 1.001 do fmt.sbprintf(&b, ", digital zoom up to %.1fx", t.digital_zoom_max)
	if lo, has := t.height_min_m.?; has do fmt.sbprintf(&b, ", height %.1f–%.1f m", lo, t.height_max_m.? or_else lo)
	if t.shutter_median > 0 do fmt.sbprintf(&b, ", shutter 1/%.0f", t.shutter_median)
	return strings.to_string(b)
}
