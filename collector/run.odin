package collector

import "core:fmt"
import "core:os"
import "core:time"

import "../progress"

// run is the whole pipeline in one command, each step skipped or cached
// when its input has not changed:
//
//	extract      only if the dataset lacks a video or was sampled at another interval
//	telemetry    refreshed for datasets extracted before extract read it
//	analyze      cached per frame
//	select       always (about a second)
//	reconstruct  stages skipped by fingerprint (reconstruct.odin)

Run_Options :: struct {
	input:          string `usage:"a video, or a directory of them"`,
	dataset:        string `usage:"dataset directory"`,
	interval:       string `usage:"frame sampling interval (default 250ms: drone footage turns fast)"`,
	category:       string `usage:"category for every video (default: from folder names)"`,
	reextract:      bool `usage:"extract even if the dataset looks current"`,
	keep_gps:       bool `usage:"store the telemetry's median position"`,
	out:            string `usage:"reconstruction directory (default <dataset>/recon)"`,
	colmap:         string `usage:"colmap executable, 4.0 or later"`,
	mapper:         string `usage:"global, incremental or auto (default)"`,
	min_registered: f64 `usage:"auto: share of images the global model must hold (default 0.9)"`,
	matcher:        string `usage:"sequential (default), loops (also other clips and revisits) or exhaustive (every pair)"`,
	vocab_tree:     string `usage:"loops: COLMAP vocabulary tree file (default: COLMAP downloads its own)"`,
	overlap:        int `usage:"sequential matching overlap (default 20)"`,
	cameras:        string `usage:"camera cache (default cameras.json)"`,
	camera_model:   string `usage:"force a COLMAP camera model"`,
	camera_params:  string `usage:"with --camera-model"`,
	learn:          bool `usage:"store a well-calibrated camera in --cameras (on; --learn=false: off)"`,
	force:          bool `usage:"redo every reconstruction stage"`,
	align:          bool `usage:"turn the model upright and into metres (on; --align=false: off)"`,
}

run_defaults :: proc() -> Run_Options {
	r := reconstruct_defaults()
	return {
		interval = "250ms", colmap = r.colmap, mapper = r.mapper, min_registered = r.min_registered, matcher = r.matcher,
		overlap = r.overlap, cameras = r.cameras, learn = r.learn, align = r.align,
	}
}

run :: proc(o: Run_Options) -> Error {
	if o.input == "" || o.dataset == "" do return fail("--input and --dataset are required")
	interval, ok := parse_duration(o.interval)
	if !ok do return fail("--interval %s: want a duration, such as 250ms", o.interval)
	step :: proc(format: string, args: ..any) {fmt.printfln("\n== %s", fmt.tprintf(format, ..args))}

	if stale := why_extract(o.input, o.dataset, interval); o.reextract || stale != "" {
		step("extract (%s)", stale if stale != "" else "--reextract")
		e := extract_defaults()
		e.input, e.output, e.interval, e.category, e.keep_gps = o.input, o.dataset, o.interval, o.category, o.keep_gps
		extract(e) or_return
	} else {
		step("extract: current, skipped; refreshing telemetry")
		t := telemetry_defaults()
		t.input, t.dataset, t.keep_gps = o.input, o.dataset, o.keep_gps
		refresh_telemetry(t) or_return
	}
	step("analyze")
	a := analyze_defaults()
	a.dataset = o.dataset
	analyze(a) or_return
	step("select")
	progress.count("select", 0, 0)
	s := select_defaults()
	s.dataset = o.dataset
	select(s) or_return
	step("reconstruct")
	_ = reconstruct({
		o.dataset, o.out, o.colmap, o.mapper, o.min_registered, o.matcher, o.vocab_tree, o.overlap,
		o.cameras, o.camera_model, o.camera_params, o.learn, o.force, o.align,
	}) or_return
	return nil
}

// Why extract would not produce what is already there: the same videos,
// sampled at the same interval. "": it would.
@(private)
why_extract :: proc(input, dataset: string, interval: time.Duration) -> string {
	if !os.exists(join(dataset, "manifest.json")) do return "new dataset"
	m, err := read_manifest(dataset)
	if err != nil do return why(err)
	if want := fmt.aprint(interval); m.interval != want do return fmt.aprintf("sampled at %s, want %s", m.interval, want)
	videos, _ := find_videos(input)
	missing := 0
	for v in videos {
		have := false
		for s in m.sources do have ||= s.path == v.rel
		if !have do missing += 1
	}
	return fmt.aprintf("%d new video(s)", missing) if missing > 0 else ""
}

// "ready" when the dataset holds a finished model of these videos, else what
// is missing. osplat make asks before it prepares: a model made with other
// settings (a denser interval, another matcher) is kept, not made again with
// run's defaults.
dataset_status :: proc(input, dataset: string) -> string {
	m, err := read_manifest(dataset)
	if err != nil do return "new dataset"
	// By name, not path: a dataset made from home/videos is the same one asked
	// for as home, and calling its videos new would make its reconstruction again.
	videos, _ := find_videos(input)
	missing := 0
	for v in videos {
		have := false
		for s in m.sources do have ||= os.base(s.path) == os.base(v.rel)
		if !have do missing += 1
	}
	if missing > 0 do return fmt.aprintf("%d new video(s)", missing)
	recon := join(dataset, "recon")
	state: Reconstruct_State
	if read_json(join(recon, "state.json"), &state) != nil || state.undistort == "" ||
	   !os.exists(join(recon, "undistorted/sparse/0/images.txt")) || !os.exists(join(recon, "report.json")) {
		return "no finished reconstruction"
	}
	return "ready"
}
