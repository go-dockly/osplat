package main

// osplat: a Gaussian-splat viewer and trainer on wgpu (see README.md).
//
// main runs the stages in order; each one either exits or hands on to the
// next:
//
//   options.odin    the flags, and which go together (resolve_options)
//   checks.odin     --check: COLMAP's cameras first, the GPU stages later
//   load.odin       the .ply, .spz or COLMAP points, pruned
//   training.odin   training on photos, or repairing what --keep left
//
// The work itself is in the packages: viewer (the window: input, the loop,
// the run's summary), spz (.spz files, and --export's copy), render (the viewer's passes), train
// (training on the GPU), ../owgpu/gpu (the device), check (--check's output) and cpu
// (the f64 references and everything that needs no GPU).

import "core:fmt"
import "core:os"

import "vendor:glfw"

import "check"
import "collector"
import "cpu"
import "../owgpu/gpu"
import "render"
import "spz"
import "train"
import "viewer"
import "workflow"

// One storage buffer of all 8.54 M splats at 32 bytes each. WebGPU's default
// binding of 128 MiB does not hold it; the device asks for the adapter's most.
SPLAT_BUFFER_BYTES :: u64(8_540_000 * 32)

main :: proc() {
	// the whole way from a video, each step this program again
	if len(os.args) > 1 && os.args[1] == "make" do os.exit(workflow.make_scene(os.args[2:]))
	if len(os.args) > 1 && os.args[1] == "collector" do os.exit(collector.command(os.args[2:]))
	if len(os.args) > 1 && os.args[1] == "sky" {
		again := len(os.args) == 4 && os.args[3] == "--again"
		if len(os.args) != 3 && !again {
			fmt.eprintln("usage: osplat sky DIR [--again]   DIR: the folder of the videos, after osplat make")
			os.exit(2)
		}
		os.exit(0 if train.sky_command(os.args[2], again) else 1)
	}
	opts, ok := parse_options(os.args[1:])
	if opts.help {
		usage()
		os.exit(0)
	}
	if !ok {
		usage()
		os.exit(2)
	}
	check.verbose = opts.verbose
	check.print_setup = opts.check == {} || opts.verbose
	if !resolve_options(&opts) do os.exit(2)

	// The photos' cameras: a CPU check, before any file or window. --colmap
	// with --check adds it; --check colmap alone needs no cloud.
	if opts.colmap != "" && opts.check != {} do opts.check += {.Colmap}
	if .Colmap in opts.check {
		if opts.colmap == "" {
			fmt.eprintln("osplat: --check colmap needs --colmap DIR")
			os.exit(2)
		}
		check.begin()
		check.done("colmap", train.colmap_check(opts.colmap))
		if opts.check == {.Colmap} {
			os.exit(0 if check_summary(opts.check) else 1)
		}
	}

	// Load first: a bad file should fail before a window opens, and the
	// window should not sit frozen for the seconds a big file takes.
	// --export reads the source itself: no load, no window (not with --train:
	// then it writes the trained splats)
	if opts.export != "" && opts.train < 0 {
		if opts.cut.kind == .None && opts.crop == nil && !cpu.clean_active(opts.clean) && opts.keep >= 1 && opts.sky == "" {
			fmt.eprintln("export: give what to keep with --cut, --crop, --min-opacity, --max-size, --below, --keep or --sky")
			os.exit(1)
		}
		marks: []cpu.Marks
		if opts.sky != "" {
			src := load_source(opts)
			floating, sky_ok := train.sky_floating(opts.sky, src.cloud)
			if !sky_ok do os.exit(1)
			marks = make([]cpu.Marks, len(src.cloud))
			for i in floating do marks[i] = {.Deleted}
		}
		if !spz.export_cut(opts.path, opts.export, {cut = opts.cut, crop = opts.crop, clean = opts.clean, keep = opts.keep, marks = marks}) do os.exit(1)
		os.exit(0)
	}

	src := load_source(opts)

	// before the window too: the first time this takes minutes
	if opts.sky != "" && opts.path != "" && opts.train < 0 && opts.check == {} {
		sky_ok: bool
		if opts.floating, sky_ok = train.sky_floating(opts.sky, src.cloud); !sky_ok do os.exit(1)
		opts.sky_looked = true
	}

	if !glfw.Init() {
		fmt.eprintln("glfw: init failed")
		os.exit(1)
	}
	check.on_done = proc() {glfw.PollEvents()} // the window's events, between checks
	defer glfw.Terminate()

	glfw.WindowHint(glfw.CLIENT_API, glfw.NO_API) // wgpu owns the surface, no GL context
	// checks only: no window to show (the checks draw into their own buffers)
	checks_only := opts.check != {} && opts.seconds == 0 && opts.sweep == 0
	if checks_only || opts.train >= 0 || opts.video != "" do glfw.WindowHint(glfw.VISIBLE, glfw.FALSE)
	window := glfw.CreateWindow(opts.width, opts.height, "osplat", nil, nil)
	if window == nil {
		fmt.eprintln("glfw: no window")
		os.exit(1)
	}
	defer glfw.DestroyWindow(window)
	viewer.install_input(window)

	g, gpu_ok := gpu.init(window, {vsync = opts.vsync, verbose = check.print_setup, storage_bytes = SPLAT_BUFFER_BYTES}, viewer.surface_size(window, opts.hidpi || opts.gui))
	if !gpu_ok do os.exit(1)
	defer gpu.destroy(&g)

	vw: viewer.Viewer
	scene_ok: bool
	vw.scene, scene_ok = render.grid_init(&g)
	if !scene_ok do os.exit(1)
	defer viewer.destroy(&vw)

	if opts.colmap != "" && opts.train >= 0 && len(src.cloud) > 0 do judge_or_train_on_photos(&g, src, opts)
	if opts.train >= 0 && len(src.cloud) > 0 do repair_and_show(&g, &src, opts, window)

	if !viewer.init(&g, &vw, src.cloud, src.scene, opts) do os.exit(1)
	if opts.check != {} && vw.splats.count > 0 {
		all_ok := run_checks(&g, &vw, src, opts)
		if checks_only do os.exit(0 if all_ok else 1)
	}
	delete(src.sh)
	src.sh = nil
	cpu.mesh_file_destroy(&src.mesh)
	// the GPU has its copy; ours is for click to remove. What was just trained
	// is not what is in the file, so there is nothing to remove it from
	defer delete(src.cloud_alloc if src.cloud_alloc != nil else src.cloud)
	shown := src.cloud if opts.path != "" && opts.train < 0 else nil

	if opts.photos == "" do opts.photos = opts.sky // the same folder
	if !viewer.app_init(&g, window, src, opts) do os.exit(1)
	defer viewer.app_destroy()
	if !viewer.run(&g, &vw, window, shown, src, opts) do os.exit(1)
}
