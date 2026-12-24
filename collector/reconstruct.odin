package collector

import "core:fmt"
import "core:os"
import "core:slice"
import "core:strings"

// reconstruct turns a selection into a COLMAP model a splat trainer can
// load, the way the first dry run on missions/home was done by hand:
//
//	features  feature_extractor on selected.txt, one camera, focal prior
//	matching  sequential_matcher (video frames are ordered)
//	mapping   global_mapper; if it falls apart into pieces (auto), the
//	          slower incremental mapper as well, and the better model wins
//	align     up and metres from the cameras and the drone's telemetry
//	          (align.odin), applied with model_transformer
//	undistort image_undistorter: splat trainers assume a pinhole camera
//	          and do not undo lens distortion
//	learn     the calibrated camera goes into cameras.json for next time
//
// Stages remember their inputs in <out>/state.json and are skipped when
// nothing changed, so re-running after a failure or a select tweak only
// redoes what has to be redone.

Reconstruct_State :: struct {
	features:     string `json:"features,omitempty"`,
	// The camera prior the features were made with. When this dataset's own
	// run refined the camera in cameras.json, the next run keeps this one: a
	// refinement of the same flight is no reason to match again.
	prior_model:  string `json:"prior_model,omitempty"`,
	prior_params: []f64 `json:"prior_params,omitempty"`,
	mapping:      string `json:"mapping,omitempty"`,
	undistort:    string `json:"undistort,omitempty"`,
}

Reconstruct_Report :: struct {
	generated_at:     string,
	colmap:           string,
	images:           int,
	prior:            Prior,
	mapper:           string, // the one whose model was kept
	models:           [dynamic]Model_Stats, // every model, all mappers, best first
	best:             Model_Stats,
	registered_share: f64,
	camera:           Maybe(Camera) `json:"camera,omitempty"`, // calibrated
	alignment:        Maybe(Alignment) `json:"alignment,omitempty"`,
	output:           string, // the trainer's input
	advice:           [dynamic]string `json:"advice,omitempty"`,
}

Reconstruct_Options :: struct {
	dataset:        string `usage:"dataset directory (after select)"`,
	out:            string `usage:"output directory (default <dataset>/recon)"`,
	colmap:         string `usage:"colmap executable, 4.0 or later"`,
	mapper:         string `usage:"global, incremental, or auto (default): global, then incremental if global registers too few"`,
	min_registered: f64 `usage:"auto: share of images the global model must hold (default 0.9)"`,
	matcher:        string `usage:"sequential (default; neighbours only), loops (also the most similar frames anywhere: joins clips and revisits in minutes) or exhaustive (every pair: hours for many frames)"`,
	vocab_tree:     string `usage:"loops: COLMAP vocabulary tree file (default: COLMAP downloads its own)"`,
	overlap:        int `usage:"sequential matching: neighbours each frame is matched with (default 20)"`,
	cameras:        string `usage:"cache of calibrated cameras, read and updated (default cameras.json)"`,
	camera_model:   string `usage:"force a COLMAP camera model, e.g. SIMPLE_RADIAL"`,
	camera_params:  string `usage:"with --camera-model, e.g. 1408,960,540,0.03"`,
	learn:          bool `usage:"store a well-calibrated camera in --cameras (on; --learn=false: off)"`,
	force:          bool `usage:"redo every stage"`,
	align:          bool `usage:"turn the model upright and into metres, which needs drone telemetry (on; --align=false: off)"`,
}

reconstruct_defaults :: proc() -> Reconstruct_Options {
	return {
		colmap = "colmap", mapper = "auto", min_registered = 0.9, matcher = "sequential",
		overlap = 20, cameras = "cameras.json", learn = true, align = true,
	}
}

reconstruct :: proc(options: Reconstruct_Options) -> (rep: Reconstruct_Report, err: Error) {
	o := options
	if o.dataset == "" do return rep, fail("--dataset is required")
	if o.out == "" do o.out = join(o.dataset, "recon")
	if !slice.contains([]string{"auto", "global", "incremental"}, o.mapper) do return rep, fail("--mapper %s: want auto, global or incremental", o.mapper)
	if !slice.contains([]string{"sequential", "loops", "exhaustive"}, o.matcher) do return rep, fail("--matcher %s: want sequential, loops or exhaustive", o.matcher)
	c := Colmap{o.colmap, join(o.out, "logs")}
	rep.colmap = colmap_version(c)
	if rep.colmap == "" do return rep, fail("cannot run %s (brew install colmap)", o.colmap)

	manifest := read_manifest(o.dataset) or_return
	selected := read_selected(join(o.dataset, "selected.txt")) or_return
	rep.images = len(selected)
	cache := read_camera_cache(o.cameras) or_return
	prior := resolve_prior(manifest, selected, cache, o.camera_model, o.camera_params) or_return

	state_path := join(o.out, "state.json")
	state: Reconstruct_State
	if !o.force && os.exists(state_path) do if read_json(state_path, &state) != nil do state = {}
	if o.camera_model == "" && prior.key != "" && state.prior_model != "" && same_dataset(cache[prior.key].learned_from, o.dataset) {
		prior.model, prior.params = state.prior_model, state.prior_params
		prior.from = fmt.aprintf("%s; kept as this dataset's last run used it", prior.from)
	}
	rep.prior = prior
	fmt.printfln("%s\n%d images; camera: %s", rep.colmap, len(selected), describe_prior(prior))
	for w in prior.warnings do fmt.printfln("warning: %s", w)
	make_dir(o.out) or_return

	images, sparse := join(o.dataset, "images"), join(o.out, "sparse")
	db, undistorted := join(o.out, "database.db"), join(o.out, "undistorted")

	// features + matching: one fingerprint, because new features invalidate
	// every match in the database.
	matching := o.matcher
	if o.matcher != "exhaustive" do matching = fmt.aprintf("%s%d", matching, o.overlap)
	if o.matcher == "loops" do matching = strings.concatenate({matching, o.vocab_tree})
	features_key := fingerprint(strings.join(selected, "\n"), prior.model, format_params(prior.params), fmt.aprint(prior.single_camera), matching)
	if state.features != features_key || !os.exists(db) {
		state = {}
		for suffix in ([]string{"", "-wal", "-shm"}) do os.remove(strings.concatenate({db, suffix}))
		os.remove_all(sparse)
		os.remove_all(undistorted)
		args := make([dynamic]string)
		append(&args, "feature_extractor", "--database_path", db, "--image_path", images, "--image_list_path", join(o.dataset, "selected.txt"))
		if prior.single_camera do append(&args, "--ImageReader.single_camera", "1")
		if prior.model != "" do append(&args, "--ImageReader.camera_model", prior.model, "--ImageReader.camera_params", format_params(prior.params))
		colmap_run(c, "features", ..args[:]) or_return

		clear(&args)
		if o.matcher == "exhaustive" do append(&args, "exhaustive_matcher", "--database_path", db)
		else do append(&args, "sequential_matcher", "--database_path", db, "--SequentialMatching.overlap", fmt.aprint(o.overlap))
		if o.matcher == "loops" {
			// Every 10th frame is also matched with the 50 frames that look
			// most like it, wherever they are: other clips, returns to a
			// place. COLMAP 3.12+ downloads and caches its vocabulary tree.
			append(&args, "--SequentialMatching.loop_detection", "1")
			if o.vocab_tree != "" do append(&args, "--SequentialMatching.vocab_tree_path", o.vocab_tree)
		}
		colmap_run(c, "matching", ..args[:]) or_return
		state = {features = features_key, prior_model = prior.model, prior_params = prior.params}
		write_json(state_path, state) or_return
	} else {
		stage_line("features", "unchanged, skipped")
		if state.prior_model == "" && prior.model != "" {
			// a state from before the prior was recorded: the fingerprint
			// matched, so this is the prior the features were made with
			state.prior_model, state.prior_params = prior.model, prior.params
			write_json(state_path, state) or_return
		}
	}

	mapping_key := fingerprint(features_key, o.mapper, shortest(o.min_registered))
	if state.mapping != mapping_key || !os.exists(sparse) {
		state.undistort = ""
		os.remove_all(sparse)
		os.remove_all(undistorted)
		map_models(c, o, db, images, sparse, len(selected)) or_return
		state.mapping = mapping_key
		write_json(state_path, state) or_return
	} else {
		stage_line("mapping", "unchanged, skipped")
	}

	for kind in ([]string{"global", "incremental"}) {
		dir := join(sparse, kind)
		if !os.exists(dir) do continue
		models := colmap_models(c, dir) or_return
		append(&rep.models, ..models)
	}
	if len(rep.models) == 0 do return rep, fail("no model: COLMAP registered nothing; see %s", c.log_dir)
	sort_models(rep.models[:])
	rep.best = rep.models[0]
	rep.mapper = os.base(os.dir(rep.best.path))
	rep.registered_share = f64(rep.best.registered) / f64(len(selected))

	// The chosen model as text: its camera, and the poses align reads.
	calibrated := join(o.out, "calibrated")
	os.remove_all(calibrated)
	copy_model(rep.best.path, calibrated) or_return
	colmap_to_text(c, "calibrated", calibrated) or_return
	if text, terr := read_text(join(calibrated, "cameras.txt")); terr == nil {
		if cameras, cerr := parse_cameras(text); cerr == nil && len(cameras) > 0 do rep.camera = cameras[0]
	}

	train_input := rep.best.path
	sim3_path := join(o.out, "aligned.sim3")
	align_key := "unaligned"
	if o.align {
		if a, aerr := compute_alignment(calibrated, manifest); aerr != nil {
			stage_line("align", "skipped: %s", why(aerr))
			os.remove(sim3_path)
		} else {
			// The transform goes into the fingerprint with all its digits,
			// and the last ones depend on the processor and the compiler:
			// not reason enough to undistort, and then train, again.
			if before, berr := read_sim3(sim3_path); berr == nil && same_sim3(before, a.sim3) do a.sim3 = before
			rep.alignment = a
			align_key = sim3_text(a.sim3)
			stage_line("align", "%s", alignment_line(a))
			write_text(sim3_path, strings.concatenate({align_key, "\n"})) or_return
			train_input = join(sparse, "aligned")
		}
	} else {
		os.remove(sim3_path)
	}

	undistort_key := fingerprint(mapping_key, align_key)
	if state.undistort != undistort_key || !os.exists(undistorted) {
		os.remove_all(undistorted)
		if train_input != rep.best.path {
			os.remove_all(train_input)
			make_dir(train_input) or_return
			colmap_run(c, "align", "model_transformer", "--input_path", rep.best.path, "--output_path", train_input, "--transform_path", sim3_path) or_return
		}
		colmap_run(c, "undistort", "image_undistorter", "--image_path", images, "--input_path", train_input, "--output_path", undistorted, "--output_type", "COLMAP") or_return
		trainer_layout(c, undistorted) or_return
		state.undistort = undistort_key
		write_json(state_path, state) or_return
	} else {
		stage_line("undistort", "unchanged, skipped")
	}
	rep.output = undistorted

	rep.advice = advise(rep, manifest, o)
	if camera, ok := rep.camera.?; ok && o.learn && prior.key != "" && rep.registered_share >= 0.8 && rep.best.reprojection_px > 0 && rep.best.reprojection_px < 1.5 {
		cache[prior.key] = {
			camera.model, camera.width, camera.height, camera.params, o.dataset,
			rep.best.registered, len(selected), rep.best.reprojection_px, now(),
		}
		write_json(o.cameras, cache) or_return
		stage_line("learned", "%q -> %s", prior.key, o.cameras)
	}

	rep.generated_at = now()
	write_json(join(o.out, "report.json"), rep) or_return
	print_reconstruction(rep)
	return rep, nil
}

// Whether the folder a camera was learned from is this one. It is written
// relative to where the collector ran, so missions/home and
// ../commandos_missions/missions/home are the same: one ends with the other.
// Taking them for two would redo features, matching and mapping.
@(private)
same_dataset :: proc(learned, dataset: string) -> bool {
	norm :: proc(path: string) -> string {
		p := os.clean_path(path, context.temp_allocator) or_else path
		p, _ = strings.replace_all(p, "\\", "/", context.temp_allocator)
		for strings.has_prefix(p, "../") do p = p[3:]
		return strings.concatenate({"/", strings.trim_prefix(p, "/")}, context.temp_allocator)
	}
	if learned == "" do return false
	a, b := norm(learned), norm(dataset)
	whole := b
	if !os.is_absolute_path(dataset) {
		if wd, err := os.get_working_directory(context.temp_allocator); err == nil do whole = norm(join(wd, dataset))
	}
	return a == whole || strings.has_suffix(whole, a) || strings.has_suffix(a, b)
}

// Runs the mapper(s) into sparse/global and sparse/incremental.
@(private)
map_models :: proc(c: Colmap, o: Reconstruct_Options, db, images, sparse: string, n: int) -> Error {
	run :: proc(c: Colmap, kind, command, db, images, sparse: string, n: int) -> (share: f64, err: Error) {
		dir := join(sparse, kind)
		make_dir(dir) or_return
		run_err := colmap_run(c, kind, command, "--database_path", db, "--image_path", images, "--output_path", dir)
		models := colmap_models(c, dir) or_return
		if run_err != nil {
			// global_mapper exits with an error when one small piece
			// fails, after writing the others: keep what it wrote.
			if len(models) == 0 do return 0, run_err
			stage_line("", "%s exited with an error after writing %d model(s); keeping them", command, len(models))
		}
		if len(models) == 0 do return 0, nil
		stage_line("", "%d/%d images in the largest of %d model(s)", models[0].registered, n, len(models))
		return f64(models[0].registered) / f64(n), nil
	}
	if o.mapper != "incremental" {
		share, err := run(c, "global", "global_mapper", db, images, sparse, n)
		if o.mapper == "global" && (err != nil || share > 0) || err == nil && share >= o.min_registered && share > 0 do return err
		if err != nil do stage_line("", "global mapper failed, trying the incremental mapper")
		else if share > 0 do stage_line("", "under %.0f%%: trying the incremental mapper too (slower)", o.min_registered * 100)
	}
	_, err := run(c, "incremental", "mapper", db, images, sparse, n)
	return err
}

// The layout splat trainers (Brush, gsplat, nerfstudio) look for: images/ and
// sparse/0/ as text. image_undistorter writes the model straight into sparse/.
@(private)
trainer_layout :: proc(c: Colmap, undistorted: string) -> Error {
	sparse := join(undistorted, "sparse")
	model := join(sparse, "0")
	make_dir(model) or_return
	entries, err := os.read_all_directory_by_path(sparse, context.allocator)
	if err != nil do return fail("%s: %v", sparse, err)
	for e in entries do if e.type != .Directory {
		if rerr := os.rename(join(sparse, e.name), join(model, e.name)); rerr != nil do return fail("%s: %v", e.name, rerr)
	}
	// The undistorter's scripts for dense reconstruction are not needed.
	os.remove_all(join(undistorted, "stereo"))
	for name in ([]string{"run-colmap-geometric.sh", "run-colmap-photometric.sh"}) do os.remove(join(undistorted, name))
	return colmap_to_text(c, "layout", model)
}

@(private)
copy_model :: proc(from, to: string) -> Error {
	make_dir(to) or_return
	entries, err := os.read_all_directory_by_path(from, context.allocator)
	if err != nil do return fail("%s: %v", from, err)
	for e in entries do if e.type != .Directory {
		if cerr := os.copy_file(join(to, e.name), join(from, e.name)); cerr != nil do return fail("%s: %v", e.name, cerr)
	}
	return nil
}

// What to change when the result is weak, most useful first.
@(private)
advise :: proc(rep: Reconstruct_Report, m: Manifest, o: Reconstruct_Options) -> [dynamic]string {
	out: [dynamic]string
	if rep.registered_share < o.min_registered {
		pieces := 0
		for model in rep.models do if os.base(os.dir(model.path)) == rep.mapper do pieces += 1
		denser := "a shorter --interval"
		if d, ok := parse_duration(m.interval); ok && d > 0 do denser = fmt.aprintf("--interval %v", d / 2)
		then: string
		switch o.matcher {
		case "sequential": then = fmt.aprintf(": try --matcher loops, which also matches other clips and views the flight returns to; or extract denser (%s)", denser)
		case "loops":      then = fmt.aprintf(": try --matcher exhaustive (every pair: slow, but misses nothing); or extract denser (%s)", denser)
		case:              then = fmt.aprintf(", even matching every pair: some stretches of the flight share no view with the rest; extract denser (%s) or capture them again", denser)
		}
		append(&out, fmt.aprintf("only %.0f%% of the images are in the largest model (%d model(s) from the %s mapper)%s", rep.registered_share * 100, pieces, rep.mapper, then))
	}
	if rep.prior.model == "" && rep.prior.single_camera do append(&out, "no focal length was known: pass --camera-model/--camera-params, or let a good run fill cameras.json")
	if rep.best.reprojection_px > 1.5 do append(&out, fmt.aprintf("reprojection error %.2f px is high: rolling shutter or stabilisation warp; capture with stabilisation off and slower motion", rep.best.reprojection_px))
	for s in m.sources {
		t := s.telemetry.? or_continue
		lo := t.height_min_m.? or_continue
		hi := t.height_max_m.? or_continue
		if hi - lo < 3 do append(&out, fmt.aprintf("%s was flown within %.1f m of height: add orbits at other heights for surfaces seen from above and below", s.path, hi - lo))
	}
	return out
}

@(private)
print_reconstruction :: proc(rep: Reconstruct_Report) {
	fmt.printfln("\nModel: %d/%d images (%.0f%%), %d points, %.2f px, %s mapper",
		rep.best.registered, rep.images, rep.registered_share * 100, rep.best.points, rep.best.reprojection_px, rep.mapper)
	if len(rep.models) > 1 {
		sizes := make([dynamic]string)
		for m in rep.models[1:] do append(&sizes, fmt.aprint(m.registered))
		fmt.printfln("Also: %d smaller model(s) with %s images (not used)", len(rep.models) - 1, strings.join(sizes[:], ", "))
	}
	if c, ok := rep.camera.?; ok do fmt.printfln("Camera: %s %dx%d %s", c.model, c.width, c.height, format_params(c.params))
	for a in rep.advice do fmt.printfln("advice: %s", a)
	a, aligned := rep.alignment.?
	if aligned do fmt.printfln("Aligned: %s", alignment_line(a))
	fmt.printfln("\nTrain on: %s (osplat make does)\nReport:   %s", rep.output, join(os.dir(rep.output), "report.json"))
	if aligned {
		fmt.printfln("Flight radius: %.1f %s (90%% of cameras within it)", a.flight_radius_p90, "m" if a.metric else "units")
		if a.metric do fmt.println("Upright and in metres already: a splat trained on it needs no aligning.")
	}
}

@(private)
read_selected :: proc(path: string) -> (names: []string, err: Error) {
	text, terr := read_text(path)
	if terr != nil do return nil, fail("no selection (run select first): %s", why(terr))
	out: [dynamic]string
	rest := text
	for line in strings.split_lines_iterator(&rest) do if name := strings.trim_space(line); name != "" do append(&out, name)
	if len(out) == 0 do return nil, fail("%s is empty", path)
	return out[:], nil
}
