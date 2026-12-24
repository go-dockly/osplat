#+build !windows
package collector

import "core:fmt"
import "core:os"
import "core:slice"
import "core:strings"
import "core:testing"

// The positions here are made up; tests never use a real flight's.
@(private)
DJI_OLD :: `1
00:00:00,000 --> 00:00:01,000
F/1.7, SS 190.06, ISO 100, EV 0, DZOOM 1.000, GPS (10.0001, 50.0002, 23), D 10.90m, H 0.20m, H.S 0.00m/s, V.S -0.00m/s


2
00:00:01,000 --> 00:00:02,000
F/1.7, SS 183.98, ISO 100, EV 0, DZOOM 1.000, GPS (10.0001, 50.0002, 23), D 10.89m, H 1.70m, H.S 0.00m/s, V.S -0.00m/s

3
00:00:02,000 --> 00:00:03,000
F/1.7, SS 183.98, ISO 200, EV 0, DZOOM 1.000, GPS (10.0003, 50.0004, 23), D 10.85m, H 2.10m, H.S 0.00m/s, V.S -0.00m/s
`

@(private = "file")
DJI_NEW :: "1\r\n00:00:00,000 --> 00:00:00,033\r\n<font size=\"28\">FrameCnt: 1, DiffTime: 33ms\r\n2024-05-06 12:00:00.123\r\n" +
	"[iso: 110] [shutter: 1/400.0] [fnum: 2.8] [ev: 0] [color_md: default] [focal_len: 24.00] [dzoom_ratio: 10000, delta:0] " +
	"[latitude: 50.000100] [longtitude: 10.000200] [rel_alt: 30.500 abs_alt: 120.2] [ct: 5500] </font>\r\n\r\n" +
	"2\r\n00:00:00,033 --> 00:00:00,066\r\n<font size=\"28\">FrameCnt: 2\r\n" +
	"[iso: 110] [shutter: 1/400.0] [fnum: 280] [focal_len: 240] [dzoom_ratio: 20000, delta:0] " +
	"[latitude: 50.000100] [longtitude: 10.000200] [rel_alt: -4.000 abs_alt: 131.7] </font>\r\n"

@(test)
older_djis_captions :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	s := parse_dji(DJI_OLD)
	testing.expect_value(t, len(s), 3)
	testing.expectf(t, s[0].fnum == 1.7 && s[0].shutter == 190.06 && s[0].iso == 100 && s[0].dzoom == 1 && s[0].focal == nil, "%v", s[0])
	testing.expect(t, s[0].gps == [2]f64{50.0002, 10.0001}, "GPS is longitude first")
	testing.expect(t, s[1].height == 1.7 && s[1].start_ms == 1000)
	sum := summarise(s, false)
	testing.expectf(t, sum.f_number == 1.7 && sum.focal_35mm == 0 && sum.has_gps && sum.latitude == nil, "%v", sum)
	testing.expect(t, sum.height_min_m == 0.2 && sum.height_max_m == 2.1 && len(sum.heights) == 3)
	testing.expect(t, summarise(s, true).latitude == 50.0002, "--keep-gps lost the position")
}

@(test)
newer_djis_captions :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	s := parse_dji(DJI_NEW)
	testing.expect_value(t, len(s), 2)
	testing.expectf(t, s[0].fnum == 2.8 && s[0].focal == 24 && s[0].shutter == 400 && s[0].iso == 110 && s[0].dzoom == 1, "%v", s[0])
	testing.expectf(t, s[1].fnum == 2.8 && s[1].focal == 24 && s[1].dzoom == 2, "%v", s[1])
	testing.expect(t, s[0].gps == [2]f64{50.0001, 10.0002} && s[0].height == 30.5 && s[1].height == -4 && s[1].start_ms == 33)
	sum := summarise(s, false)
	testing.expect(t, sum.digital_zoom_max == 2 && sum.focal_35mm == 24)
	testing.expect(t, len(parse_dji("1\n00:00:00,000 --> 00:00:02,000\nHello there\n")) == 0, "a plain subtitle")
	testing.expect(t, len(parse_dji("")) == 0)
}

// The old format in an MP4 as mov_text, the way the Mini writes it, read back
// through ffmpeg; an .SRT beside the video wins over it.
@(test)
captions_inside_the_video :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	if !has_ffmpeg() do return
	dir := test_dir(t)
	defer os.remove_all(dir)
	put(t, join(dir, "in.srt"), DJI_OLD)
	video := join(dir, "DJI_0001.MP4")
	_, _, err := capture("ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=gray:s=64x36:d=3",
		"-i", join(dir, "in.srt"), "-map", "0", "-map", "1", "-c:v", "mpeg4", "-c:s", "mov_text", video)
	testing.expect(t, err == nil, why(err))
	tel, terr := read_telemetry("ffmpeg", "ffprobe", video, false)
	got := tel.? or_else {}
	testing.expectf(t, terr == nil && got.from == "stream" && got.samples == 3 && got.f_number == 1.7, "%v %v", got, terr)
	put(t, join(dir, "DJI_0001.SRT"), DJI_NEW)
	tel, _ = read_telemetry("ffmpeg", "ffprobe", video, false)
	got = tel.? or_else {}
	testing.expectf(t, got.from == "DJI_0001.SRT" && got.f_number == 2.8, "%v", got)
}

// ---- the camera COLMAP starts from

@(private = "file")
mini :: proc(path: string) -> Source_Record {
	return {path = path, width = 1920, height = 1080, telemetry = Telemetry{format = "dji", f_number = 1.7}}
}

@(private = "file")
prior_of :: proc(sources: []Source_Record, cache: Camera_Cache, model := "", params := "") -> (Prior, Error) {
	m: Manifest
	selected := make([dynamic]string)
	for s in sources {
		append(&m.sources, s)
		name := fmt.aprintf("%s_000000.jpg", source_id(s.path))
		append(&m.frames, Frame_Record{path = fmt.aprintf("images/%s", name), source = s.path})
		append(&selected, name)
	}
	return resolve_prior(m, selected[:], cache, model, params)
}

@(test)
the_starting_camera :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	one := []Source_Record{mini("DJI_0003.MP4")}
	p, err := prior_of(one, nil)
	testing.expect(t, err == nil, why(err))
	testing.expect(t, p.single_camera && p.key == "dji f/1.7 1920x1080" && p.model == "SIMPLE_RADIAL" && strings.contains(p.from, "DJI default"), p.from)
	testing.expect(t, slice.equal(p.params, []f64{1280, 960, 540, 0}), "24 mm equivalent over 36 mm at 1920 px")

	cache: Camera_Cache
	cache["dji f/1.7 1920x1080"] = {model = "SIMPLE_RADIAL", width = 1920, height = 1080, params = slice.clone([]f64{1407.66, 960, 540, 0.0328}), learned_from = "missions/home", registered = 363, images = 418, reprojection_px = 0.73}
	p, _ = prior_of(one, cache)
	testing.expect(t, p.params[0] == 1407.66 && strings.contains(p.from, "missions/home"), p.from)
	cache["dji f/1.7 1920x1080"] = {model = "SIMPLE_RADIAL", width = 3840, height = 1080, params = slice.clone([]f64{2815, 1920, 540, 0})}
	p, _ = prior_of(one, cache)
	testing.expect(t, p.params[0] == 1280, "used a cache entry of another size")

	// Two flights of the same drone and mode share a camera, others do not.
	p, _ = prior_of({mini("DJI_0003.MP4"), mini("DJI_0004.MP4")}, nil)
	testing.expect(t, p.single_camera && p.model != "")
	p, _ = prior_of({mini("DJI_0003.MP4"), {path = "aerial/youtube.mp4", width = 1280, height = 720}}, nil)
	testing.expect(t, !p.single_camera && p.model == "" && len(p.warnings) > 0)

	plain := []Source_Record{{path = "clip.mp4", width = 1920, height = 1080}}
	p, _ = prior_of(plain, nil, "OPENCV", "1408,1408,960,540,0.03,0,0,0")
	testing.expect(t, p.model == "OPENCV" && len(p.params) == 8 && p.from == "command line")
	_, err = prior_of(plain, nil, "OPENCV")
	testing.expect(t, err != nil, "model without params accepted")
	p, _ = prior_of(plain, nil)
	testing.expect(t, p.model == "" && strings.contains(p.from, "guesses"), p.from)
}

// ---- what COLMAP says

@(test)
colmaps_output :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	s, err := parse_model_stats(`I20261212 17:40:15.712576 model.cc:434] Rigs: 1
I20261212 17:40:15.713045 model.cc:440] Registered images: 363
I20261212 17:40:15.713048 model.cc:442] Points: 48536
I20261212 17:40:15.713049 model.cc:443] Observations: 195026
I20261212 17:40:15.713064 model.cc:445] Mean track length: 4.018172
I20261212 17:40:15.713079 model.cc:450] Mean reprojection error: 0.732446px`)
	testing.expect(t, err == nil, why(err))
	testing.expectf(t, s == {"", 363, 48536, 0.732446, 4.018172}, "%v", s)
	c, cerr := parse_cameras("# Camera list\n# Number of cameras: 1\n1 SIMPLE_RADIAL 1920 1080 1407.6649779045974 960 540 0.032804325119524573\n")
	testing.expect(t, cerr == nil && len(c) == 1 && c[0].model == "SIMPLE_RADIAL" && c[0].width == 1920 && slice.equal(c[0].params, []f64{1407.6649779045974, 960, 540, 0.032804325119524573}))
	_, cerr = parse_cameras("1 SIMPLE_RADIAL 1920\n")
	testing.expect(t, cerr != nil)

	Case :: struct {
		line:        string,
		done, total: int,
		text:        string,
	}
	for x in ([]Case {
		{"I pairing.cc:562] Processing image [416/418]", 416, 418, "416/418"},
		{"I pairing.cc:301] Processing block [3/9, 7/9]", 25, 81, "block 25/81 (31%)"},
		{"I feature_extractor.cc:257] Processed file [12/418]", 12, 418, "12/418"},
		{"[12] [a/b] Processing block [1/1, 1/2] in 1 s", 1, 2, "block 1/2 (50%)"},
	}) {
		n, ok := colmap_count(x.line)
		testing.expectf(t, ok && n.done == x.done && n.total == x.total && count_text(n) == x.text, "%s: %v", x.line, n)
	}
	testing.expect_value(t, last_line("one\ntwo: no such file\n\n"), "two: no such file")
	_, ok := colmap_count("I model.cc:440] Registered images: 363")
	testing.expect(t, !ok)
}

// state.json's fingerprints of the datasets there are, made by the collector
// that was in Go: another text for the same number would match and map again.
@(test)
fingerprints_stay :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	testing.expect_value(t, format_params({1412.0001666533303, 960, 540, 0.03569426999427425}), "1412.000167,960,540,0.03569426999")
	testing.expect_value(t, format_params({1e-7, 1e10, 0}), "1e-07,1e+10,0")
	testing.expect_value(t, shortest(0.9), "0.9")
	testing.expect_value(t, shortest(0.30000000000000004), "0.30000000000000004")
	testing.expect_value(t, fingerprint("a.jpg\nb.jpg", "SIMPLE_RADIAL", "1280,960,540,0", "true", "sequential20"), "ff571ed0f57631f5")
}

// ---- the stages, against a colmap that only pretends

// Stands in for colmap 4: each command writes what the real one would and
// appends its name to calls.log. A model's size comes from a "registered" file
// in it, which model_analyzer reports. What it is told to do is in files
// beside it, not the environment: tests run side by side.
@(private = "file")
FAKE_COLMAP :: `#!/bin/sh
D=$(dirname "$0")
cmd="$1"; shift
echo "$cmd" >> "$D/calls.log"
arg() { key="$1"; shift; while [ $# -gt 0 ]; do if [ "$1" = "$key" ]; then echo "$2"; return; fi; shift; done; }
model() { mkdir -p "$1"; echo "$2" > "$1/registered"; : > "$1/cameras.bin"; : > "$1/images.bin"; : > "$1/points3D.bin"; }
case "$cmd" in
  -h) echo "COLMAP 4.2.1 (fake)";;
  feature_extractor)
    echo "$@" > "$D/extractor.args"; : > "$(arg --database_path "$@")";;
  sequential_matcher|exhaustive_matcher) echo "$@" > "$D/matcher.args"; echo "Processing image [1/4]"; [ ! -f "$D/broken" ] || { echo "no matches today" >&2; exit 3; };;
  global_mapper)
    out=$(arg --output_path "$@")
    model "$out/0" "$(cat "$D/global")"; model "$out/1" 3
    echo "E global_pipeline.cc:190] Global mapping failed"; exit 1;;
  mapper)
    out=$(arg --output_path "$@"); model "$out/0" "$(cat "$D/incremental")";;
  model_analyzer)
    p=$(arg --path "$@"); n=$(cat "$p/registered")
    echo "I model.cc:440] Registered images: $n" >&2
    echo "I model.cc:442] Points: 1000" >&2
    echo "I model.cc:450] Mean reprojection error: 0.7px" >&2;;
  image_undistorter)
    arg --input_path "$@" > "$D/undistort.input"
    out=$(arg --output_path "$@"); mkdir -p "$out/images" "$out/sparse" "$out/stereo"
    cp "$(arg --input_path "$@")"/*.bin "$out/sparse/"; : > "$out/run-colmap-geometric.sh";;
  model_converter)
    out=$(arg --output_path "$@"); mkdir -p "$out"
    printf '# Camera list\n1 SIMPLE_RADIAL 1920 1080 1407.5 960 540 0.033\n' > "$out/cameras.txt"
    if [ -f "$D/images.txt" ]; then cp "$D/images.txt" "$out/images.txt"; else : > "$out/images.txt"; fi
    : > "$out/points3D.txt";;
  model_transformer)
    out=$(arg --output_path "$@"); mkdir -p "$out"; cp "$(arg --input_path "$@")"/*.bin "$out/"
    cp "$(arg --transform_path "$@")" "$D/transform.used";;
  *) echo "unknown command $cmd" >&2; exit 2;;
esac
`

// A folder with that colmap and a selected dataset; what a mapper registers.
@(private = "file")
fake_dataset :: proc(t: ^testing.T, m: Manifest, global, incremental: int) -> (dir: string, o: Reconstruct_Options) {
	dir = test_dir(t)
	put(t, join(dir, "colmap"), FAKE_COLMAP)
	testing.expect(t, os.chmod(join(dir, "colmap"), os.perm(0o755)) == nil)
	put(t, join(dir, "global"), fmt.aprint(global))
	put(t, join(dir, "incremental"), fmt.aprint(incremental))
	list := strings.builder_make()
	for f in m.frames do fmt.sbprintln(&list, image_name(f.path))
	put(t, join(dir, "dataset/selected.txt"), strings.to_string(list))
	testing.expect(t, make_dir(join(dir, "dataset/images")) == nil)
	testing.expect(t, write_json(join(dir, "dataset/manifest.json"), m) == nil)
	o = reconstruct_defaults()
	o.dataset, o.colmap, o.cameras = join(dir, "dataset"), join(dir, "colmap"), join(dir, "cameras.json")
	return
}

@(private = "file")
ten_frames :: proc() -> (m: Manifest) {
	src := mini("DJI_0003.MP4")
	tel := src.telemetry.? or_else {}
	tel.height_min_m, tel.height_max_m = 0.1, 1.9
	src.telemetry = tel
	append(&m.sources, src)
	for i in 0 ..< 10 do append(&m.frames, Frame_Record{path = fmt.aprintf("images/dji_0003_x_%c.jpg", 'a' + rune(i)), source = src.path})
	return
}

// The stages run since the last call, without those that only read.
@(private = "file")
calls :: proc(dir: string) -> string {
	path := join(dir, "calls.log")
	text, _ := read_text(path)
	os.remove(path)
	out := make([dynamic]string)
	for c in strings.fields(text) do if c != "-h" && c != "model_analyzer" && c != "model_converter" do append(&out, c)
	return strings.join(out[:], " ")
}

@(private = "file")
again :: proc(t: ^testing.T, dir: string, o: Reconstruct_Options, want: string) -> Reconstruct_Report {
	rep, err := reconstruct(o)
	testing.expect(t, err == nil, why(err))
	testing.expect_value(t, calls(dir), want)
	return rep
}

@(test)
falls_back_and_learns :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	dir, o := fake_dataset(t, ten_frames(), 7, 10) // 70%: under --min-registered
	defer os.remove_all(dir)
	ALL :: "feature_extractor sequential_matcher global_mapper mapper image_undistorter"
	rep := again(t, dir, o, ALL)
	args, _ := read_text(join(dir, "extractor.args"))
	testing.expect(t, strings.contains(args, "--ImageReader.camera_params 1280,960,540,0") && strings.contains(args, "--ImageReader.single_camera 1"), args)
	testing.expect(t, rep.mapper == "incremental" && rep.best.registered == 10 && rep.registered_share == 1 && len(rep.models) == 3)
	model := join(o.dataset, "recon/undistorted/sparse/0")
	testing.expect(t, os.exists(join(model, "cameras.txt")) && !os.exists(join(model, "cameras.bin")), "not a text model in sparse/0")
	testing.expect(t, !os.exists(join(o.dataset, "recon/undistorted/stereo")) && !os.exists(join(o.dataset, "recon/undistorted/run-colmap-geometric.sh")))
	camera := rep.camera.? or_else {}
	testing.expect(t, len(camera.params) == 4 && camera.params[0] == 1407.5)
	testing.expect(t, strings.contains(strings.join(rep.advice[:], "\n"), "within 1.8 m of height"))

	// The next run starts from the calibrated camera, but a refinement learned
	// from this very dataset does not make it match again.
	cache, err := read_camera_cache(o.cameras)
	testing.expect(t, err == nil && cache["dji f/1.7 1920x1080"].params[0] == 1407.5, why(err))
	rep = again(t, dir, o, "")
	testing.expect(t, rep.prior.params[0] == 1280 && strings.contains(rep.prior.from, "kept"), rep.prior.from)
	// --force starts over from the learned camera
	o.force = true
	again(t, dir, o, ALL)
	args, _ = read_text(join(dir, "extractor.args"))
	testing.expect(t, strings.contains(args, "camera_params 1407.5,"), args)
	// a new selection redoes it; of two images the global mapper's 7 are enough
	o.force = false
	put(t, join(o.dataset, "selected.txt"), "dji_0003_x_a.jpg\ndji_0003_x_b.jpg\n")
	again(t, dir, o, "feature_extractor sequential_matcher global_mapper image_undistorter")
}

@(test)
one_mapper_when_it_holds_enough :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	dir, o := fake_dataset(t, ten_frames(), 10, 10)
	defer os.remove_all(dir)
	o.learn = false
	rep := again(t, dir, o, "feature_extractor sequential_matcher global_mapper image_undistorter")
	testing.expect_value(t, rep.mapper, "global")
	testing.expect(t, !os.exists(o.cameras), "--learn=false wrote cameras.json")
	// another way to match makes it match again
	o.matcher = "exhaustive"
	again(t, dir, o, "feature_extractor exhaustive_matcher global_mapper image_undistorter")
	o.matcher = "loops"
	again(t, dir, o, "feature_extractor sequential_matcher global_mapper image_undistorter")
	o.vocab_tree = "/trees/v.bin"
	again(t, dir, o, "feature_extractor sequential_matcher global_mapper image_undistorter")
	args, _ := read_text(join(dir, "matcher.args"))
	testing.expect(t, strings.contains(args, "--SequentialMatching.loop_detection 1") && strings.contains(args, "vocab_tree_path /trees/v.bin"), args)
	// another mapper maps again, on the same matches
	o.mapper = "incremental"
	again(t, dir, o, "mapper image_undistorter")
	for bad in ([]string{"pairs", ""}) {
		o.matcher = bad
		_, err := reconstruct(o)
		testing.expect(t, err != nil, "unknown matcher accepted")
	}
}

@(test)
a_stage_that_fails_says_why :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	dir, o := fake_dataset(t, ten_frames(), 10, 10)
	defer os.remove_all(dir)
	put(t, join(dir, "broken"), "")
	_, err := reconstruct(o)
	testing.expect(t, strings.contains(why(err), "exit code 3") && strings.contains(why(err), "no matches today"), why(err))
	log, _ := read_text(join(o.dataset, "recon/logs/matching.log"))
	testing.expect(t, strings.has_prefix(log, "$ ") && strings.contains(log, "Processing image [1/4]"), log)
	calls(dir)
	os.remove(join(dir, "broken"))
	again(t, dir, o, "feature_extractor sequential_matcher global_mapper image_undistorter")
	o.colmap = join(dir, "nowhere")
	_, err = reconstruct(o)
	testing.expect(t, strings.contains(why(err), "cannot run"), why(err))
}

@(test)
the_model_is_aligned_once :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	images, m, _ := synthetic_flight(60, true, 3, proc(i: int) -> f64 {return 2 + f64(i) / 5}) // climbing 0.8 m/s
	dir, o := fake_dataset(t, m, 60, 60)
	defer os.remove_all(dir)
	put(t, join(dir, "images.txt"), images)
	rep := again(t, dir, o, "feature_extractor sequential_matcher global_mapper model_transformer image_undistorter")
	a := rep.alignment.? or_else {}
	testing.expectf(t, a.metric && abs(a.sim3.scale - 3) <= 0.05, "%v", a)
	used, _ := read_text(join(dir, "transform.used"))
	testing.expect_value(t, strings.trim_space(used), sim3_text(a.sim3))
	in_path, _ := read_text(join(dir, "undistort.input"))
	testing.expect_value(t, os.base(strings.trim_space(in_path)), "aligned")
	again(t, dir, o, "")

	// The same alignment as another processor rounded it (Go on an M-series
	// Mac): the last digits are not worth undistorting and training again.
	other := a.sim3
	other.scale += 1e-14
	other.translation[2] -= 3e-13
	testing.expect(t, sim3_text(other) != sim3_text(a.sim3))
	recon := join(o.dataset, "recon")
	put(t, join(recon, "aligned.sim3"), strings.concatenate({sim3_text(other), "\n"}))
	state: Reconstruct_State
	testing.expect(t, read_json(join(recon, "state.json"), &state) == nil)
	state.undistort = fingerprint(state.mapping, sim3_text(other))
	testing.expect(t, write_json(join(recon, "state.json"), state) == nil)
	again(t, dir, o, "")

	o.align = false
	again(t, dir, o, "image_undistorter")
	testing.expect(t, !os.exists(join(recon, "aligned.sim3")), "left behind for an unaligned model")
}

@(test)
the_same_dataset_by_another_path :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	wd, _ := os.get_working_directory(context.temp_allocator)
	Case :: struct {
		learned, dataset: string,
		same:             bool,
	}
	for c in ([]Case {
		{"missions/home", "missions/home", true},
		{"missions/home", "../commandos_missions/missions/home", true}, // run from osplat
		{"missions/home", "/Users/x/odin/commandos_missions/missions/home/", true},
		{"../commandos_missions/missions/home", "missions/home", true},
		{join(wd, "home"), "home", true},
		{"missions/home", "missions/tirpitz", false},
		{"missions/home", "../missions/newhome", false},
		{"home", "missions/newhome", false},
		{"", "missions/home", false},
	}) {
		testing.expectf(t, same_dataset(c.learned, c.dataset) == c.same, "%s, %s", c.learned, c.dataset)
	}
}

// ---- the report

// It names the stretch COLMAP lost and the blurred one, by the time in the
// video, and takes the scores from the log.
@(test)
what_to_fly_again :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	dir := test_dir(t)
	defer os.remove_all(dir)
	sel: Selection
	images := strings.builder_make()
	for i in 0 ..< 40 {
		name := fmt.aprintf("a_%02d.jpg", i)
		d := Decision{path = fmt.aprintf("images/%s", name), source = "DJI.MP4", timestamp_ms = i64(60000 + 1000 * i), keep = i < 30 || i >= 36 || i == 32} // one sharp among the blurred
		if !d.keep do d.reason = BLUR
		append(&sel.decisions, d)
		if d.keep && (i < 10 || i > 14) do fmt.sbprintf(&images, "1 1 0 0 0 0 0 0 1 %s\n\n", name)
	}
	sel.reasons[BLUR] = 5
	testing.expect(t, make_dir(join(dir, "recon")) == nil)
	testing.expect(t, write_json(join(dir, "selection.json"), sel) == nil)
	testing.expect(t, write_json(join(dir, "recon/report.json"), Reconstruct_Report {
		images = 35, registered_share = 0.86, best = {registered = 30, reprojection_px = 0.7},
		alignment = Alignment{metric = true, flight_radius_p90 = 37, cameras = 30, level_cameras = 20},
	}) == nil)
	put(t, join(dir, "recon/calibrated/images.txt"), strings.to_string(images))
	log := join(dir, "train.log")
	// as train/photos_train.odin prints them
	put(t, log, `photos: 30 in x (y) at 1920 x 1080 (24 to train, 4 held out: every 8th by name; 2 badly posed left out)
train: before held out (4 photos) PSNR 9.00 dB, SSIM 0.1000  |  brightness fitted 9.50 dB
train: after  held out PSNR 21.50 dB (+12.50), SSIM 0.7000 (+0.6000)  |  brightness fitted 22.25 dB (+12.75)
train: repair held out PSNR 20.10 dB (+11.10), SSIM 0.6500 (+0.5500)
`)
	text, err := capture_report(dir, log)
	testing.expect(t, err == nil, why(err))
	for want in ([]string {
		"DJI.MP4 1:10 to 1:14: COLMAP could not place 5 photos", "DJI.MP4 1:30 to 1:35: 5 blurred",
		"21.50 dB, SSIM 0.7000, 22.25 dB with each photo's brightness taken out (full colour)", "baked file: 20.10 dB, SSIM 0.6500\n",
		"30 photos: 24 trained on, 4 held out to score, 2 left out as badly placed", "flight radius 37.0 m", "10 of 30 cameras came out tilted",
	}) {
		testing.expectf(t, strings.contains(text, want), "no %q in\n%s", want, text)
	}
	_, err = capture_report(join(dir, "nowhere"), "")
	testing.expect(t, err != nil)
}
