package collector

import "core:fmt"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:time"

import "../progress"

Extract_Options :: struct {
	input:              string `usage:"a video, or a directory of them"`,
	output:             string `usage:"output dataset directory"`,
	// Dense on purpose: select picks keyframes by how far the view moved, so
	// over-sampling costs disk, not dataset quality.
	interval:           string `usage:"frame sampling interval (default 500ms)"`,
	cuts:               bool `usage:"detect shot cuts with ffmpeg's scdet, a second decode pass (on; --cuts=false: off)"`,
	cut_threshold:      f64 `usage:"scdet threshold, 0-100; lower finds more cuts (default 10)"`,
	category:           string `usage:"category for every video (default: from folder names)"`,
	include_historical: bool `usage:"include historical footage"`,
	recursive:          bool `usage:"walk input recursively (on)"`,
	keep_gps:           bool `usage:"store the telemetry's median position (left out by default: datasets are public)"`,
	prune:              bool `usage:"remove manifest sources, and their frames, whose video is not under --input"`,
	ffmpeg:             string `usage:"ffmpeg executable"`,
	ffprobe:            string `usage:"ffprobe executable"`,
	quality:            int `usage:"JPEG quality, 1 best to 31 worst (default 2)"`,
}

extract_defaults :: proc() -> Extract_Options {
	return {interval = "500ms", cuts = true, cut_threshold = 10, recursive = true, ffmpeg = "ffmpeg", ffprobe = "ffprobe", quality = 2}
}

Probe_Stream :: struct {
	codec_type:     string,
	codec_name:     string,
	width:          int,
	height:         int,
	avg_frame_rate: string,
}

Probe :: struct {
	streams: []Probe_Stream,
	format:  struct {
		duration: string,
	},
}

extract :: proc(o: Extract_Options) -> Error {
	if o.input == "" || o.output == "" do return fail("--input and --output are required")
	interval, iok := parse_duration(o.interval)
	if !iok do return fail("--interval %s: want a duration, such as 250ms", o.interval)
	if interval <= 0 do return fail("--interval must be greater than zero")
	if o.quality < 1 || o.quality > 31 do return fail("--quality must be between 1 and 31")
	for program in ([]string{o.ffmpeg, o.ffprobe}) {
		if _, _, err := capture(program, "-version"); err != nil do return err
	}
	videos := find_videos(o.input, o.include_historical, o.recursive) or_return
	if len(videos) == 0 do return fail("no supported video files found under %s", o.input)

	image_dir := join(o.output, "images")
	make_dir(image_dir) or_return
	manifest_path := join(o.output, "manifest.json")
	m: Manifest
	// none is a new dataset, but one that cannot be read is not overwritten
	if os.exists(manifest_path) do read_json(manifest_path, &m) or_return
	m.version = 1
	m.generated_at = now()
	m.interval = fmt.aprint(interval)
	report_missing(&m, videos, image_dir, o.prune) or_return

	fps := fmt.aprintf("%.8f", 1 / time.duration_seconds(interval))
	fmt.printfln("Found %d video(s); sampling at %v (%s fps)", len(videos), interval, fps)

	failed := 0
	for v, i in videos {
		category := o.category if o.category != "" else infer_category(v.rel)
		fmt.printfln("[%d/%d] %s [%s]", i + 1, len(videos), v.rel, category)
		progress.count("frames", i, len(videos))
		duration, stream, perr := probe_video(o.ffprobe, v.path)
		if perr != nil {
			fmt.eprintfln("  probe failed: %s", why(perr))
			failed += 1
			continue
		}

		// a shorter re-run must not leave stale images behind
		id := source_id(v.rel)
		for old in source_images(image_dir, id) do os.remove(join(image_dir, old))
		remove_source(&m, v.rel)

		_, errs, ferr := capture(o.ffmpeg,
			"-hide_banner", "-loglevel", "error", "-y",
			"-i", v.path,
			"-map", "0:v:0",
			"-an", "-sn", "-dn",
			"-vf", fmt.tprintf("fps=%s", fps),
			"-q:v", fmt.tprint(o.quality),
			"-start_number", "0",
			fmt.tprintf("%s/%s_%%06d.jpg", image_dir, id),
		)
		if ferr != nil {
			fmt.eprintfln("  extraction failed: %s\n%s", why(ferr), strings.trim_space(errs))
			failed += 1
			continue
		}

		images := source_images(image_dir, id)
		source := Source_Record {
			path = v.rel, category = category, duration_seconds = duration,
			width = stream.width, height = stream.height, codec = stream.codec_name,
			frame_rate = stream.avg_frame_rate, frames_extracted = len(images),
		}
		if o.cuts {
			// a failure is not fatal: select falls back to cuts found between frames
			if cuts, cerr := detect_cuts(o.ffmpeg, v.path, o.cut_threshold); cerr != nil {
				fmt.eprintfln("  cut detection failed: %s", why(cerr))
			} else {
				source.cuts_ms, source.cuts_detected = cuts, true
				fmt.printfln("  %d cut(s)", len(cuts))
			}
		}
		if t, terr := read_telemetry(o.ffmpeg, o.ffprobe, v.path, o.keep_gps); terr != nil {
			fmt.eprintfln("  telemetry: %s", why(terr))
		} else if t != nil {
			source.telemetry = t
			fmt.printfln("  %s", telemetry_line(t))
		}
		append(&m.sources, source)

		// FFmpeg starts numbering at zero: the index is the nominal sample
		// number, not the encoded frame's.
		for name, k in images do append(&m.frames, Frame_Record {
			path = join("images", name), source = v.rel, category = category,
			timestamp_ms = i64(time.Duration(k) * interval / time.Millisecond), frame = k,
			width = stream.width, height = stream.height, codec = stream.codec_name,
		})
		fmt.printfln("  extracted %d frame(s)", len(images))
	}

	slice.sort_by(m.sources[:], proc(a, b: Source_Record) -> bool {return a.path < b.path})
	slice.sort_by(m.frames[:], proc(a, b: Frame_Record) -> bool {return a.path < b.path})
	write_json(manifest_path, m) or_return

	total := 0
	for s in m.sources do total += s.frames_extracted
	fmt.printfln("\nDone: %d succeeded, %d failed; %d frame(s) in dataset", len(videos) - failed, failed, total)
	fmt.printfln("COLMAP images: %s\nManifest:      %s", image_dir, manifest_path)
	if failed > 0 do return fail("%d video(s) failed; see messages above", failed)
	return nil
}

// A source's images, by name.
@(private)
source_images :: proc(image_dir, id: string) -> []string {
	entries, _ := os.read_all_directory_by_path(image_dir, context.temp_allocator)
	prefix := strings.concatenate({id, "_"}, context.temp_allocator)
	out: [dynamic]string
	for e in entries do if strings.has_prefix(e.name, prefix) && strings.has_suffix(e.name, ".jpg") do append(&out, strings.clone(e.name))
	slice.sort(out[:])
	return out[:]
}

// Manifest sources with no video among these: moved or renamed videos (which
// extract would otherwise add a second time) or videos deleted on purpose.
// Without prune it only warns, because running extract on one subfolder into a
// shared dataset is legitimate. The same video seen from another folder is
// replaced without asking.
@(private)
report_missing :: proc(m: ^Manifest, videos: []Video, image_dir: string, prune: bool) -> Error {
	remove :: proc(m: ^Manifest, image_dir, path: string) -> (n: int, err: Error) {
		for name in source_images(image_dir, source_id(path)) {
			f := join(image_dir, name)
			if rerr := os.remove(f); rerr != nil do return n, fail("%s: %v", f, rerr)
			n += 1
		}
		remove_source(m, path)
		return
	}
	missing: [dynamic]string
	for s in m.sources {
		present := false
		for v in videos do present ||= v.rel == s.path
		if !present do append(&missing, s.path)
	}
	warned := false
	for path in missing {
		// a dataset made from home/videos and now asked for as home, or the
		// other way: the same video, a.mp4 or videos/a.mp4. It is extracted
		// again under its new name in this run, so its old frames go, or it
		// counts twice.
		if now_at, ok := same_seen_from(path, videos); ok {
			remove(m, image_dir, path) or_return
			fmt.printfln("%s is %s now", path, now_at)
			continue
		}
		hint := ""
		for v in videos do if os.base(v.rel) == os.base(path) do hint = fmt.tprintf(" (moved to %s?)", v.rel)
		if !prune {
			fmt.eprintfln("warning: %s is in the manifest but not under --input%s", path, hint)
			warned = true
			continue
		}
		n := remove(m, image_dir, path) or_return
		fmt.printfln("pruned %s%s: %d frame(s) removed", path, hint, n)
	}
	if warned do fmt.eprintln("  re-run with --prune to remove them and their frames")
	return nil
}

// The one video that is path seen from a folder further up or down: one ends
// in the other, folder by folder.
@(private)
same_seen_from :: proc(path: string, videos: []Video) -> (found: string, ok: bool) {
	for v in videos {
		if !strings.has_suffix(v.rel, fmt.tprintf("/%s", path)) && !strings.has_suffix(path, fmt.tprintf("/%s", v.rel)) do continue
		if found != "" do return "", false
		found = v.rel
	}
	return found, found != ""
}

@(private)
probe_video :: proc(ffprobe, path: string) -> (duration: f64, video: Probe_Stream, err: Error) {
	out, _ := capture(ffprobe, "-v", "error", "-show_entries",
		"format=duration:stream=codec_type,codec_name,width,height,avg_frame_rate",
		"-of", "json", path) or_return
	p: Probe
	if jerr := json_from(out, &p); jerr != nil do return 0, {}, jerr
	for s in p.streams do if s.codec_type == "video" {
		duration, _ = strconv.parse_f64(p.format.duration)
		return duration, s, nil
	}
	return 0, {}, fail("no video stream found")
}

// Runs scdet over every frame of the video (the sampled JPEGs are too far
// apart to tell a cut from a fast pan): cut times in ms.
@(private)
detect_cuts :: proc(ffmpeg, path: string, threshold: f64) -> (cuts: []i64, err: Error) {
	_, log := capture(ffmpeg, "-hide_banner", "-nostats", "-i", path,
		"-map", "0:v:0", "-an", "-sn", "-dn",
		"-vf", fmt.tprintf("scdet=threshold=%s", shortest(threshold)),
		"-f", "null", "-") or_return
	return parse_cuts(log), nil
}

@(private)
parse_cuts :: proc(log: string) -> []i64 {
	cuts: [dynamic]i64
	rest := log
	for skip_past(&rest, "lavfi.scd.time:") {
		sec := take_number(&rest) or_continue
		if sec <= 0 do continue // a "cut" at 0 is just the first frame
		ms := i64(sec * 1000 + 0.5)
		if len(cuts) > 0 && cuts[len(cuts) - 1] >= ms do continue
		append(&cuts, ms)
	}
	return cuts[:]
}

@(private)
infer_category :: proc(rel: string) -> string {
	parts := strings.split(rel, "/", context.temp_allocator)
	for part in parts[:len(parts) - 1] {
		switch strings.to_lower(part, context.temp_allocator) {
		case "aerial", "drone":                  return "aerial"
		case "ground", "pov", "walk":            return "ground"
		case "railway", "rail", "train":         return "railway"
		case "historical", "history", "archive": return "historical"
		}
	}
	return "unspecified"
}

// What a source's images are named after: its name, and a hash of its path,
// since two folders may each hold a DJI_0001.MP4.
source_id :: proc(rel: string) -> string {
	base := os.base(rel)
	base = strings.trim_suffix(base, os.ext(base))
	b := strings.builder_make()
	gap := false
	for r in strings.to_lower(base, context.temp_allocator) {
		switch r {
		case 'a' ..= 'z', '0' ..= '9':
			if gap && strings.builder_len(b) > 0 do strings.write_byte(&b, '_')
			strings.write_rune(&b, r)
			gap = false
		case:
			gap = true
		}
	}
	if strings.builder_len(b) == 0 do strings.write_string(&b, "video")
	return fmt.aprintf("%s_%s", strings.to_string(b), short_hash(rel, 4))
}
