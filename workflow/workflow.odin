package workflow

// osplat make VIDEO: a drone video in, a splat of the place out.
//
//   1 prepare  the collector (collector/): sharp frames from the video,
//              COLMAP's cameras, the model turned upright and into metres
//              from the drone's telemetry, photos undistorted
//   2 train    osplat on those photos, from COLMAP's points or a capture
//   3 clean    floaters dropped, cropped to what the flight circled
//   4 report   what the capture gave, and what to fly again
//   5 view     the tour round it
//
// Every step runs as its own process (this program again),
// with the same flags anyone can give by hand; the command is printed. What
// is finished is skipped when nothing it was made from has changed, and
// training goes on from its last save, so the same command again is always
// the way to go on.
//
// WORK holds everything between the video and the result: the collector's
// dataset (images/, recon/) and train/ (scene.ply, its log and saved state).
// For a folder of videos it is that folder, for one video VIDEO_osplat
// beside it, unless --work says.

import "core:encoding/json"
import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:strconv"
import "core:strings"

import "../collector"
import "../progress"

STEPS :: 30000       // from COLMAP's points
STEPS_START :: 5000  // from a capture (--start)
BAKE_REPAIR :: 1000
RADIUS :: 1.2        // the crop, times the flight's radius
MIN_OPACITY :: 0.05
MAX_SIZE :: 2.0      // metres; without a scale, MAX_SIZE_SHARE of the crop's radius
MAX_SIZE_SHARE :: 0.05
ATTACHED :: 0.75     // metres: what hangs free of the scene goes (cpu.clean_attached)
ATTACHED_SHARE :: 0.02

Options :: struct {
	input:    string,
	out:      string, // OUT.ply
	work:     string,
	start:    string, // --start: a capture to train on instead of COLMAP's points
	steps:    int,
	radius:   f64,    // --radius: metres; -1: from the flight; 0: no crop
	matcher:  string,
	interval: string,
	colmap:   string,
	redo:     bool,   // --redo: prepare again even if a finished model is there
	no_view:  bool,
	train:    []string, // after --: more flags for the training
}

usage :: proc() {
	fmt.eprintln(`usage: osplat make VIDEO_OR_FOLDER [flags] [-- training flags]
  a drone video, or a folder of them, to a splat: sharp frames, COLMAP, upright and in metres, trained,
  floaters dropped, cropped to what the flight circled, shown. Run the same command again to go on after
  a break: finished steps are skipped, training continues from its last save.
  --out OUT.ply     the result, default NAME.ply here; also OUT_baked.ply (base colour only, for
                    sandtable) and OUT_report.md (what to fly again)
  --work DIR        where frames, cameras and training go (default: the folder of videos itself, or VIDEO_osplat)
  --steps N         training steps, default 30000 (5000 with --start); 7000 for a quick look
  --start FILE.ply  train this capture on (a Brush export of the same recon/undistorted) instead of starting
                    from COLMAP's points: 3DGS-MCMC, its floaters moved to where they are needed
  --radius M        crop to M metres round the centre; default 1.2 times the flight's radius, 0: no crop
  --matcher NAME    COLMAP's: sequential (default), loops (several clips, or places the flight returns to) or
                    exhaustive (every pair, slow)
  --interval T      sampling of the video, default 250ms
  --colmap BIN      the colmap to run
  --redo            go through the preparation again (only what changed is made again)
  --no-view         do not open the viewer at the end
needs ffmpeg and colmap 4 (brew install ffmpeg colmap)`)
}

parse :: proc(args: []string) -> (o: Options, ok: bool) {
	o = {radius = -1, colmap = "colmap"}
	for i := 0; i < len(args); i += 1 {
		a := args[i]
		if a == "--" {
			o.train = args[i + 1:]
			break
		}
		value :: proc(args: []string, i: ^int) -> (string, bool) {
			if i^ + 1 >= len(args) || strings.has_prefix(args[i^ + 1], "--") {
				fmt.eprintfln("make: %s needs a value", args[i^])
				return "", false
			}
			i^ += 1
			return args[i^], true
		}
		switch a {
		case "--out":      o.out = value(args, &i) or_return
		case "--work":     o.work = value(args, &i) or_return
		case "--start":    o.start = value(args, &i) or_return
		case "--matcher":  o.matcher = value(args, &i) or_return
		case "--interval": o.interval = value(args, &i) or_return
		case "--colmap":   o.colmap = value(args, &i) or_return
		case "--redo":     o.redo = true
		case "--no-view":  o.no_view = true
		case "--steps":
			v := value(args, &i) or_return
			n, nok := strconv.parse_int(v)
			if !nok || n < 1 {
				fmt.eprintfln("make: --steps %s: want a number of steps", v)
				return
			}
			o.steps = n
		case "--radius":
			v := value(args, &i) or_return
			r, rok := strconv.parse_f64(v)
			if !rok || r < 0 {
				fmt.eprintfln("make: --radius %s: want metres, or 0 for no crop", v)
				return
			}
			o.radius = r
		case:
			if strings.has_prefix(a, "-") {
				fmt.eprintfln("make: no flag %s (training flags go after --)", a)
				return
			}
			if o.input != "" {
				fmt.eprintfln("make: one video or folder, not %s and %s", o.input, a)
				return
			}
			o.input = a
		}
	}
	if o.input == "" {
		fmt.eprintln("make: which video, or folder of videos?")
		return
	}
	if o.steps == 0 do o.steps = STEPS_START if o.start != "" else STEPS
	return o, true
}

// What the names default to: OUT and WORK from the input's name.
place :: proc(o: ^Options, is_dir: bool) {
	clean := strings.trim_right(o.input, "/")
	name := filepath.base(clean)
	if !is_dir do name = filepath.stem(name)
	if o.out == "" do o.out = fmt.aprintf("%s.ply", name)
	if o.work == "" do o.work = strings.clone(clean) if is_dir else fmt.aprintf("%s_osplat", strings.trim_suffix(clean, filepath.ext(clean)))
}

// OUT.ply to OUT<suffix>
beside :: proc(path, suffix: string) -> string {
	return fmt.aprintf("%s%s", strings.trim_suffix(path, filepath.ext(path)), suffix)
}

// What the collector's report says that the crop needs.
Recon :: struct {
	alignment: Maybe(Alignment) `json:"alignment"`,
}
Alignment :: struct {
	metric: bool `json:"metric"`,
	radius: f64  `json:"flight_radius_p90"`,
}

// The clean-up's flags: the floaters, the blobs, and the crop round the
// origin, which the collector puts where the cameras look.
clean_flags :: proc(r: Recon, radius: f64) -> (flags: []string, cut: string) {
	out := make([dynamic]string)
	append(&out, "--min-opacity", fmt.aprintf("%g", MIN_OPACITY))
	a, aligned := r.alignment.?
	m := radius
	if m < 0 do m = RADIUS * a.radius if aligned else 0
	if aligned && a.metric do append(&out, "--max-size", fmt.aprintf("%g", MAX_SIZE), "--attached", fmt.aprintf("%g", ATTACHED))
	else if m > 0 do append(&out, "--max-size", fmt.aprintf("%.4g", MAX_SIZE_SHARE * m), "--attached", fmt.aprintf("%.4g", ATTACHED_SHARE * m))
	if m > 0 {
		cut = fmt.aprintf("ellipse,0,0,%.4g,%.4g,0", m, m)
		append(&out, "--cut", cut)
	}
	return out[:], cut
}

// How the result is shown: the tour round what was cropped to, from where
// the drone flew: what the photos saw is what the splat holds. With the
// photos at hand, to ask which show a spot (W).
view_flags :: proc(r: Recon, cut, work: string) -> []string {
	out := make([dynamic]string)
	append(&out, "--tour", "--photos", work)
	if cut != "" do append(&out, "--cut", cut)
	if a, aligned := r.alignment.?; aligned && a.radius > 0 do append(&out, "--tour-radius", fmt.aprintf("%.4g", a.radius))
	return out[:]
}

// The training's flags. More flags may replace the SH's.
train_flags :: proc(o: Options, model, scene: string) -> []string {
	out := make([dynamic]string)
	append(&out, "--colmap", model)
	if o.start != "" do append(&out, "--recipe", "mcmc", o.start)
	else do append(&out, "--from-points")
	append(&out, "--train", fmt.aprint(o.steps), "--export", scene)
	own_sh := false
	for f in o.train do if f == "--sh-degree" do own_sh = true
	if !own_sh do append(&out, "--sh-degree", "3", "--bake-repair", fmt.aprint(BAKE_REPAIR))
	append(&out, ..o.train)
	return out[:]
}

make_scene :: proc(args: []string) -> int {
	if len(args) == 0 || args[0] == "--help" || args[0] == "-h" {
		usage()
		return 0 if len(args) > 0 else 2
	}
	o, ok := parse(args)
	if !ok do return 2
	info, serr := os.stat(o.input, context.allocator)
	if serr != nil {
		fmt.eprintfln("make: %s: %v", o.input, serr)
		return 1
	}
	place(&o, info.type == .Directory)
	if filepath.ext(o.out) != ".ply" {
		fmt.eprintfln("make: --out %s: want a .ply", o.out)
		return 2
	}
	if o.start != "" && !os.exists(o.start) {
		fmt.eprintfln("make: --start %s: no such file", o.start)
		return 1
	}
	// asked for by a GUI, which stops it all with one signal to the group
	if progress.on() do own_group()
	self, xerr := os.get_executable_path(context.allocator)
	if xerr != nil {
		fmt.eprintfln("make: where is osplat? %v", xerr)
		return 1
	}
	// what COLMAP learned of the cameras: in the repository, for the next
	// place; without it (osplat installed on its own), in WORK
	cameras := fmt.aprintf("%s/collector/cameras.json", filepath.dir(self))
	if !os.is_dir(filepath.dir(cameras)) do cameras = fmt.aprintf("%s/cameras.json", o.work)

	recon := fmt.aprintf("%s/recon", o.work)
	model := fmt.aprintf("%s/undistorted", recon)
	fmt.printfln("make: %s -> %s   (everything between in %s)", o.input, o.out, o.work)

	// ---- 1 prepare
	step(1, "photos and cameras")
	status := collector.dataset_status(o.input, o.work)
	if status == "ready" && !o.redo {
		fmt.printfln("done before, kept: %s (--redo goes through it again)", model)
	} else {
		if status != "ready" do fmt.println(status)
		if !can_run("ffmpeg", "-version") || !can_run("ffprobe", "-version") || !can_run(o.colmap, "-h") do return 1
		cmd := make([dynamic]string)
		append(&cmd, self, "collector", "run", "--input", o.input, "--dataset", o.work, "--colmap", o.colmap, "--cameras", cameras)
		if o.matcher != "" do append(&cmd, "--matcher", o.matcher)
		if o.interval != "" do append(&cmd, "--interval", o.interval)
		if !run(cmd[:]) do return failed("the preparation")
	}

	// ---- 2 train
	step(2, "training")
	dir := fmt.aprintf("%s/train", o.work)
	scene := fmt.aprintf("%s/scene.ply", dir)
	log := fmt.aprintf("%s/train.log", dir)
	if err := os.make_directory_all(dir); err != nil && !os.exists(dir) {
		fmt.eprintfln("make: %s: %v", dir, err)
		return 1
	}
	flags := train_flags(o, model, scene)
	stamp_path := fmt.aprintf("%s/made_with.txt", dir)
	want := stamp(flags, fmt.aprintf("%s/sparse/0/images.txt", model), o.start, hold_out_file(o.train))
	had, _ := os.read_entire_file(stamp_path, context.allocator)
	same := string(had) == want
	saved := fmt.aprintf("%s/scene.resume", dir)
	// scene.ply alone does not say so: the baked one is written after it
	done := fmt.aprintf("%s/done", dir)
	if same && os.exists(scene) && os.exists(done) {
		fmt.printfln("done before, kept: %s", scene)
	} else {
		cmd := make([dynamic]string)
		append(&cmd, self)
		append(&cmd, ..flags)
		going_on := same && os.exists(saved)
		if going_on {
			fmt.println("going on from the last save")
			append(&cmd, "--resume")
		} else {
			put_aside(dir)
			if err := os.write_entire_file(stamp_path, want); err != nil {
				fmt.eprintfln("make: %s: %v", stamp_path, err)
				return 1
			}
		}
		if !run_logged(cmd[:], log, going_on) do return failed("the training")
		if err := os.write_entire_file(done, ""); err != nil do fmt.eprintfln("make: %s: %v", done, err)
	}

	// ---- 3 clean
	step(3, "floaters and crop")
	progress.say({stage = "clean"})
	rec: Recon
	if data, err := os.read_entire_file(fmt.aprintf("%s/report.json", recon), context.allocator); err == nil {
		if jerr := json.unmarshal(data, &rec); jerr != nil do fmt.eprintfln("make: %s/report.json: %v: not cropped", recon, jerr)
	}
	cflags, cut := clean_flags(rec, o.radius)
	if cut == "" do fmt.println("no crop: the flight's centre and radius are not known, or --radius 0")
	for pair in ([][2]string{{scene, o.out}, {beside(scene, "_baked.ply"), beside(o.out, "_baked.ply")}}) {
		if !os.exists(pair[0]) do continue
		cmd := make([dynamic]string)
		append(&cmd, self)
		append(&cmd, ..cflags)
		append(&cmd, "--export", pair[1], pair[0])
		if !run(cmd[:]) do return failed("the clean-up")
	}

	// ---- 4 report
	step(4, "report")
	progress.say({stage = "report"})
	report := beside(o.out, "_report.md")
	run({self, "collector", "report", "--dataset", o.work, "--log", log, "--out", report}) // a report missing is no reason to fail
	fmt.printfln("\nmake: done: %s   (%s; %s for sandtable)", o.out, report, beside(o.out, "_baked.ply"))

	// ---- 5 view
	view := view_flags(rec, cut, o.work)
	progress.say({stage = "done", path = o.out, view = view})
	if !o.no_view {
		step(5, "view (Esc quits)")
		cmd := make([dynamic]string)
		append(&cmd, self)
		append(&cmd, ..view)
		append(&cmd, o.out)
		run(cmd[:])
	}
	return 0
}

// What a training was made with: its flags and what they point at. Another
// stamp is another training.
@(private)
stamp :: proc(flags: []string, files: ..string) -> string {
	b := strings.builder_make()
	for f in flags do fmt.sbprintf(&b, "%s\n", f)
	for p in files do if p != "" {
		st, err := os.stat(p, context.allocator)
		if err == nil do fmt.sbprintf(&b, "%s: %d bytes, %d\n", p, st.size, st.modification_time._nsec)
	}
	return strings.to_string(b)
}

// The list of photos held out, whose lines may change while its name does not; "": none.
@(private)
hold_out_file :: proc(train: []string) -> string {
	for f, i in train do if f == "--hold-out" && i + 1 < len(train) do return train[i + 1]
	return ""
}

// Hours of training are not overwritten because a flag changed: the last
// scene goes to train/previous, over the one before it.
@(private)
put_aside :: proc(dir: string) {
	prev := fmt.aprintf("%s/previous", dir)
	moved := false
	for name in ([]string{"scene.ply", "scene_baked.ply", "scene.resume", "train.log", "made_with.txt", "done"}) {
		from := fmt.aprintf("%s/%s", dir, name)
		if !os.exists(from) do continue
		os.make_directory_all(prev)
		if os.rename(from, fmt.aprintf("%s/%s", prev, name)) == nil do moved = true
	}
	if moved do fmt.printfln("made with other settings before: that training is kept in %s", prev)
}
