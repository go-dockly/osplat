package main

// osplat: a Gaussian-splat viewer and trainer on wgpu (see README.md).
//
// Window, device, frame loop, a frame-time readout, a .ply loaded, packed
// and uploaded to one storage buffer, and two cameras: sandtable's free
// orbit camera, drawn at the window's size, and its orthographic game
// camera, drawn into the art target and scaled up over the window, with the
// projected and sorted splats kept between re-sorts as sandtable keeps its
// order (game.odin, cpu/game.odin).

import "core:fmt"
import "core:os"
import "core:strconv"
import "core:slice"
import "core:strings"
import "core:time"

import "vendor:glfw"
import "vendor:wgpu"

import "cpu"
import "spz"

// sandtable's clear colour (app/main.odin BACKGROUND), so screenshots match.
BACKGROUND :: [4]u8{16, 14, 20, 255}

// How often the window title's readout refreshes, and how long the start is
// left out of the exit summary (shader compiles, first surface acquire).
READOUT_EVERY :: 500 * time.Millisecond
WARM_UP :: time.Second

// What the render pass draws of the splats. Comparing frame times between
// the modes measures the draw when the GPU's own render-pass timestamps
// cannot be trusted (see project.odin, on_timer_mapped).
Draw_Mode :: enum {
	Tiles,     // the compute tile rasteriser (tiles.odin), soft only
	Gaussians, // the hardware draw: one quad per visible splat
	Points,    // one point per splat, all of them (the step 2 stand-in)
	None,      // project only
}

Camera_Kind :: enum {
	Orbit, // sandtable's free camera, perspective, at the window's size
	Game,  // sandtable's game camera, orthographic, at the art target's size
}

Options :: struct {
	width, height: i32,
	vsync:         bool,
	hidpi:         bool,
	seconds:       f64, // > 0: quit after this long and print the summary
	path:          string, // the .ply; none: the grid alone
	check:         Check_Groups, // compare these GPU stages with their CPU references at start (check.odin)
	verbose:       bool,   // every check's detail lines, and the set-up lines
	draw:          Draw_Mode,
	crisp:         bool,
	no_sort:       bool,   // draw in the project pass's order, to measure the sort
	camera:        Camera_Kind,
	art:           [2]i32, // the game camera's art target, art pixels
	ss:            i32,    // and its supersampling
	view:          Maybe(Stored_View), // a sandtable level's "view"
	turn:          f32,    // game camera: degrees a second it turns by itself
	cut:           cpu.Cut,  // --cut: a rectangle or ellipse on the ground to keep (B draws one)
	export:        string,   // --export: write the cut's records of the source to this .ply and quit
	crop:          [][2]f32, // footprint (x, z) to keep, at least 3 points; nil: all
	keep:          f32,      // share of the most important splats kept, 0 < keep <= 1
	colmap:        string,   // --colmap: a COLMAP text model of the photos (cpu/colmap.odin)
	photo_size:    int,      // --photo-size: the photos' long side for training (photos.odin)
	photo_lr:      f64,      // --photo-lr: every Adam rate of training on photos times this (default 1)
	photo_exposure: bool,    // --photo-exposure: per-photo gain and offset in training on photos
	photo_bake_sh: bool,     // --photo-bake-sh: the SH averaged over the training cameras, as base colour
	photo_sh:      bool,     // --photo-sh: judge with the .ply's view-dependent colour too
	photo_dump:    string,   // --photo-dump: write the worst, median and best photo here
	photo_renders: string,   // --photo-renders: write every held-out photo's render here, as Brush's eval draws
	from_points:   bool,     // --from-points: train from COLMAP's points3D.txt, densifying (cpu/brush.odin, cpu/mcmc.odin)
	max_splats:    int,      // --max-splats: the cap of --from-points (default cpu.BRUSH_MAX_SPLATS, or MCMC_MAX_SPLATS)
	sh_degree:     int,      // --sh-degree: SH trained beside the colour, baked into it at export (0059)
	recipe:        cpu.Recipe, // --recipe: --from-points' training recipe, brush (default since 0066) or mcmc
	recipe_set:    bool,
	min_scale:     f64,      // --min-scale-factor: Brush's 3D filter (0067); -1: Brush's 0.1
	bake_repair:   int,      // --bake-repair: steps on the base colour after the SH bake (0068)
	all_photos:    bool,     // --all-photos: the held-out photos train too (0069)
	lod:           Lod_Options, // --lod-*: Brush's splat-count reduction after training (0075)
	mcmc_opacity_reg: f64,   // --mcmc-opacity-reg: -1 for cpu.MCMC_OPACITY_REG
	mcmc_noise_lr: f64,      // --mcmc-noise-lr: -1 for cpu.MCMC_NOISE_LR
	train:         int,      // --train: steps of repair against the capture before --keep (train_run.odin); -1: none
	raster:        Raster_Variant, // the tile raster's batch and sub-tiles
	bin:           Bin_Variant,    // where binning gets each splat's tiles
	sweep:         f64,            // > 0: time every raster variant and binning for this long each, then quit
	stats:         bool,           // count what the raster did in the last frame (tiles_count)
}

MCMC_MAX_SPLATS :: 3_000_000 // --recipe mcmc's cap (Brush's is cpu.BRUSH_MAX_SPLATS)

// How long each sweep phase settles (pipeline switch, readbacks of the
// phase before) before it is recorded.
SWEEP_SETTLE :: 0.5

Sweep_Phase :: struct {
	variant: Raster_Variant,
	bin:     Bin_Variant,
}

// sandtable's level.json "view": { "target": [x, y, z], "azimuth": a, "viewHeight": h }
Stored_View :: struct {
	target:      cpu.Vec3,
	azimuth:     f32,
	view_height: f32,
}

usage :: proc() {
	fmt.eprintln(`usage: osplat [flags] [cloud.ply | cloud.spz]
  --size WxH     window size in points, default 1280x720
  --vsync        cap at the display's refresh (default: uncapped, to measure)
  --hidpi        render at the Retina resolution (default: one pixel per point, as sandtable)
  --seconds S    quit after S seconds and print the frame-time summary
  --check [G,..] compare GPU stages with their CPU references, print one line each, then quit (keep
                 running with --seconds); groups: step, fit, sh and floor (the default), trainproj, train, lod,
                 tiles, view, all; colmap (with --colmap, needs no cloud); a failing check prints its details
                 and the exit code is 1
  --verbose      every check's detail lines, and the set-up lines --check leaves out
  --draw MODE    tiles (default), gaussians, points or none: what is drawn of the splats
  --crisp        start in sandtable's crisp mode (opaque ellipses, depth tested)
  --footprint F  the viewer's splat size: sandtable (default: 3σ, 0.5 to 1024 px, as the game draws) or
                 brush (where alpha falls to 1/255, no cap: as Brush and training draw); --check view and
                 tiles check either
  --no-sort      skip the sort: soft splats blend in the wrong order, but the sort's cost shows by difference
  --camera KIND  orbit (default) or game: sandtable's orthographic game camera (V switches)
  --art WxH      the game camera's art target in art pixels, default 448x256
  --ss N         and its supersampling, default 2: the splats are drawn at 896x512
  --view X,Y,Z,AZ,H  the game camera's start: a sandtable level's "view" (target, azimuth, viewHeight)
  --turn DEG     the game camera turns DEG degrees a second by itself (sandtable's bench turns 6)
  --cut "KIND,CX,CZ,A,B,ANGLE"  keep the splats inside this rect or ellipse on the ground (B in the game camera draws one and prints this)
  --export OUT     with --cut, --crop or --keep: write what they keep to OUT.ply (the source's records byte for byte) or OUT.spz (and OUT.ply beside it) and quit
  --crop "X,Z;X,Z;X,Z..."  keep the splats whose footprint is inside this polygon
  --keep F       then keep the share F (0..1] that shows most: opacity times footprint
  --train N      repair what --keep left: N steps against renders of the capture before --keep
                 from 96 views (every 8th held out to judge it), then open the viewer on the
                 trained splats; with --export, write them (a 3DGS .ply, or .spz) and quit;
                 with --colmap, train on the photos instead (needs --export; see --colmap)
  --colmap DIR   the photos' COLMAP model (text, pinhole: the collector's recon/undistorted, or its
                 sparse/0); with --check, check that our cameras see its points where COLMAP did;
                 with --train 0, judge the cloud against the held-out photos (every 8th by name);
                 with --train N, train N steps on the rest: every splat draws, those inside --cut
                 train (the rest frozen), and --export writes the cut's (photos_train.odin)
  --photo-size N the photos' long side for training, default 1920 (Brush's --max-resolution)
  --photo-lr X   training on photos: every Adam rate (the position's whole schedule too) times X, default 1
  --photo-bake-sh  with --colmap: each splat's base colour becomes its SH colour (the .ply's) averaged
                 over the training photos' cameras that see it, before judging or training
  --photo-exposure  training on photos: each photo's gain and offset per channel, fitted every step;
                 the scores use none (sandtable draws without one)
  --photo-sh     with --train 0: also judge with the .ply's view-dependent colour (SH 1 to 3)
  --photo-dump DIR  with --train 0: write the worst, median and best photo, render beside photo
  --photo-renders DIR  with --train 0: write every held-out photo's render (and with --photo-sh its SH
                 render, NAME_sh.png) from the .ply's f32 fields on black, as Brush's eval draws,
                 to set beside Brush's eval renders
  --from-points  with --colmap and --train N, no cloud: start from COLMAP's points3D.txt and densify
                 (--recipe) up to --max-splats; the whole scene trains, --export writes it all
                 (cut it afterwards: --cut ... --export with the trained file)
  --max-splats N --from-points' cap, default 10000000 (Brush's; 3000000 with --recipe mcmc)
  --recipe NAME  --from-points' recipe: brush (Brush's, the default since 0066: rates, start, noise,
                 refine, background, Adam-mini for the SH; the README's "Brush's recipe") or mcmc
                 (gsplat's 3DGS-MCMC, 0052)
  --min-scale-factor X  --recipe brush: the Mip-Splatting 3D filter, each splat's axes floored at
                 sqrt(X) px of the nearest training camera; default 0.1 (Brush's), 0: off
  --all-photos   with --colmap --train: the held-out photos train too, for a mission's final file
                 (their scores are then training scores)
  --bake-repair N  with --sh-degree: after the bake, N more steps on the base colour and opacity
                 alone against the photos (geometry frozen), to win back what the bake loses
  --lod-levels N   with --from-points --recipe brush: after training, N times cut the splats by Brush's
                 sensitivity score (lod.rs: log det of Σ J Jᵀ over the training photos, J the L1 loss's
                 gradient of position and log scale) and repair, as Brush's --lod-levels (0075); each level
                 before its cut is written to OUT_lodK.ply (not baked); OUT is the last
  --lod-keep F     the share kept a level, default 0.5 (Brush's --lod-decimation-keep 50)
  --lod-splats N   instead: one cut straight to N splats (the game's count), held at N through the repair
  --lod-refine-steps N  repair steps a level, default 5000 (Brush's); growth off, refine on, as Brush
  --lod-score S    sensitivity (default, Brush's) or footprint (--keep's opacity x footprint): the cut's score
  --sh-degree N  with --colmap --train: SH up to degree N (1 to 3) trained beside the colour (one degree
                 more every 1,000 steps), baked into base colour at --export; scored before and after the bake
  --mcmc-opacity-reg X  --from-points' opacity regulariser, default 0.01 (0: none)
  --mcmc-noise-lr X     --from-points' position noise, default 5e5 (0: none)
  --raster NAME  the tile raster: b256s4 (default), b128s4, b64s4, b256s8, b128s8, b64s8, b256all, b128all, b64all
  --bin MODE     folded (default: the project pass stored each splat's tiles) or count (binning works them out)
  --sweep S      tiles mode: time every raster variant, then the other binning, S seconds each, print a table and quit
  --stats        tiles mode: at the end, count the entries the raster loaded and walked and the fragments it blended
                 in the last frame, and divide the run's raster time by them (with --sweep: for every variant)`)
}

parse_options :: proc(args: []string) -> (o: Options, ok: bool) {
	o = {width = 1280, height = 720, art = cpu.DEFAULT_ART, ss = cpu.DEFAULT_SS, keep = 1, bin = .Folded, train = -1}
	o.mcmc_opacity_reg, o.mcmc_noise_lr = -1, -1 // the defaults: cpu.mcmc_default's
	o.min_scale = -1 // 0067: Brush's 0.1 with --recipe brush
	// A refusal names the flag and the value it took: the usage alone did
	// not say which, and an empty shell variable makes a flag take the next
	// flag as its value (--view $V --sweep 3 with V unset).
	i, flag := 0, -1 // flag: where the flag being read starts; -1: said already, or help
	defer if !ok && flag >= 0 {
		if i == flag {
			fmt.eprintfln("osplat: %s needs a value", args[flag])
		} else {
			fmt.eprintfln("osplat: %s cannot take %q%s", args[flag], args[i], " (an empty shell variable before it?)" if strings.has_prefix(args[i], "--") else "")
		}
	}
	for ; i < len(args); i += 1 {
		flag = i
		a := args[i]
		next :: proc(args: []string, i: ^int) -> (string, bool) {
			if i^ + 1 >= len(args) do return "", false
			i^ += 1
			return args[i^], true
		}
		switch a {
		case "--vsync":
			o.vsync = true
		case "--hidpi":
			o.hidpi = true
		case "--check":
			// an optional list of groups; without one, CHECK_DEFAULT
			o.check = CHECK_DEFAULT
			if i + 1 < len(args) {
				v := args[i + 1]
				if gs, gok := parse_check_groups(v); gok {
					o.check = gs
					i += 1
				} else if !strings.has_prefix(v, "-") && !strings.contains_any(v, "/.") {
					fmt.eprintfln("osplat: --check: %q is not a group (step, fit, sh, floor, lod, trainproj, train, tiles, view, colmap, all; comma-separated)", v)
					flag = -1
					return o, false
				}
			}
		case "--verbose":
			o.verbose = true
		case "--crisp":
			o.crisp = true
		case "--footprint":
			v := next(args, &i) or_return
			switch v {
			case "sandtable": cpu.footprint = .Sandtable
			case "brush":     cpu.footprint = .Brush
			case:             return o, false
			}
		case "--no-sort":
			o.no_sort = true
		case "--draw":
			v := next(args, &i) or_return
			switch v {
			case "tiles":     o.draw = .Tiles
			case "gaussians": o.draw = .Gaussians
			case "points":    o.draw = .Points
			case "none":      o.draw = .None
			case:             return o, false
			}
		case "--size":
			v := next(args, &i) or_return
			parts := strings.split(v, "x", context.temp_allocator)
			if len(parts) != 2 do return o, false
			w, wok := strconv.parse_int(parts[0])
			h, hok := strconv.parse_int(parts[1])
			if !wok || !hok || w <= 0 || h <= 0 do return o, false
			o.width, o.height = i32(w), i32(h)
		case "--seconds":
			v := next(args, &i) or_return
			o.seconds = strconv.parse_f64(v) or_return
		case "--camera":
			v := next(args, &i) or_return
			switch v {
			case "orbit": o.camera = .Orbit
			case "game":  o.camera = .Game
			case:         return o, false
			}
		case "--art":
			v := next(args, &i) or_return
			parts := strings.split(v, "x", context.temp_allocator)
			if len(parts) != 2 do return o, false
			w, wok := strconv.parse_int(parts[0])
			h, hok := strconv.parse_int(parts[1])
			if !wok || !hok || w <= 0 || h <= 0 || w > 4096 || h > 4096 do return o, false
			o.art = {i32(w), i32(h)}
		case "--ss":
			v := next(args, &i) or_return
			n, nok := strconv.parse_int(v)
			if !nok || n < 1 || n > 4 do return o, false
			o.ss = i32(n)
		case "--view":
			v := next(args, &i) or_return
			parts := strings.split(v, ",", context.temp_allocator)
			if len(parts) != 5 do return o, false
			f: [5]f32
			for part, k in parts {
				x, xok := strconv.parse_f32(strings.trim_space(part))
				if !xok do return o, false
				f[k] = x
			}
			if f[4] <= 0 do return o, false
			o.view = Stored_View{target = {f[0], f[1], f[2]}, azimuth = f[3], view_height = f[4]}
		case "--turn":
			v := next(args, &i) or_return
			o.turn = strconv.parse_f32(v) or_return
		case "--raster":
			v := next(args, &i) or_return
			o.raster = raster_variant_by_name(v) or_return
		case "--bin":
			v := next(args, &i) or_return
			switch v {
			case "count":  o.bin = .Count
			case "folded": o.bin = .Folded
			case:          return o, false
			}
		case "--stats":
			o.stats = true
		case "--sweep":
			v := next(args, &i) or_return
			o.sweep = strconv.parse_f64(v) or_return
			if o.sweep <= SWEEP_SETTLE do return o, false
		case "--cut":
			v := next(args, &i) or_return
			o.cut = cpu.parse_cut(v) or_return
		case "--export":
			o.export = next(args, &i) or_return
			lower := strings.to_lower(o.export, context.temp_allocator)
			if !strings.has_suffix(lower, ".ply") && !strings.has_suffix(lower, ".spz") do return o, false
		case "--crop":
			v := next(args, &i) or_return
			o.crop = cpu.parse_footprint(v) or_return
		case "--keep":
			v := next(args, &i) or_return
			o.keep = strconv.parse_f32(v) or_return
			if !(o.keep > 0 && o.keep <= 1) do return o, false
		case "--colmap":
			o.colmap = next(args, &i) or_return
			if strings.has_prefix(o.colmap, "--") {
				// an empty $C: the next flag would be read as the folder (0065)
				fmt.eprintfln("--colmap wants a folder, not the flag %s (an empty shell variable?)", o.colmap)
				return o, false
			}
		case "--photo-sh":
			o.photo_sh = true
		case "--photo-dump":
			o.photo_dump = next(args, &i) or_return
		case "--photo-renders":
			o.photo_renders = next(args, &i) or_return
		case "--photo-size":
			v := next(args, &i) or_return
			o.photo_size = strconv.parse_int(v) or_return
			if o.photo_size < 16 do return o, false
		case "--photo-bake-sh":
			o.photo_bake_sh = true
		case "--photo-exposure":
			o.photo_exposure = true
		case "--from-points":
			o.from_points = true
		case "--mcmc-opacity-reg":
			v := next(args, &i) or_return
			o.mcmc_opacity_reg = strconv.parse_f64(v) or_return
			if o.mcmc_opacity_reg < 0 do return o, false
		case "--mcmc-noise-lr":
			v := next(args, &i) or_return
			o.mcmc_noise_lr = strconv.parse_f64(v) or_return
			if o.mcmc_noise_lr < 0 do return o, false
		case "--recipe":
			v := next(args, &i) or_return
			switch v {
			case "mcmc": o.recipe = .Mcmc
			case "brush": o.recipe = .Brush
			case: return o, false
			}
			o.recipe_set = true
		case "--all-photos":
			o.all_photos = true
		case "--bake-repair":
			v := next(args, &i) or_return
			o.bake_repair = strconv.parse_int(v) or_return
			if o.bake_repair < 0 do return o, false
		case "--lod-levels":
			v := next(args, &i) or_return
			o.lod.levels = strconv.parse_int(v) or_return
			if o.lod.levels < 0 do return o, false
		case "--lod-keep":
			v := next(args, &i) or_return
			o.lod.keep = strconv.parse_f64(v) or_return
			if !(o.lod.keep > 0 && o.lod.keep < 1) do return o, false
		case "--lod-splats":
			v := next(args, &i) or_return
			o.lod.splats = strconv.parse_int(v) or_return
			if o.lod.splats < 1 do return o, false
		case "--lod-refine-steps":
			v := next(args, &i) or_return
			o.lod.refine_steps = strconv.parse_int(v) or_return
			o.lod.refine_set = true
			if o.lod.refine_steps < 0 do return o, false
		case "--lod-score":
			v := next(args, &i) or_return
			switch v {
			case "sensitivity": o.lod.score = .Sensitivity
			case "footprint":   o.lod.score = .Footprint
			case:               return o, false
			}
		case "--min-scale-factor":
			v := next(args, &i) or_return
			o.min_scale = strconv.parse_f64(v) or_return
			if o.min_scale < 0 do return o, false
		case "--sh-degree":
			v := next(args, &i) or_return
			o.sh_degree = strconv.parse_int(v) or_return
			if o.sh_degree < 0 || o.sh_degree > 3 do return o, false
		case "--max-splats":
			v := next(args, &i) or_return
			o.max_splats = strconv.parse_int(v) or_return
			if o.max_splats < 1 do return o, false
		case "--photo-lr":
			v := next(args, &i) or_return
			o.photo_lr = strconv.parse_f64(v) or_return
			if !(o.photo_lr > 0) do return o, false
		case "--train":
			v := next(args, &i) or_return
			o.train = strconv.parse_int(v) or_return
			if o.train < 0 do return o, false
		case "-h", "--help":
			flag = -1
			return o, false
		case:
			if len(a) > 0 && a[0] == '-' || o.path != "" {
				fmt.eprintfln("unknown flag or second file %q", a)
				flag = -1
				return o, false
			}
			o.path = a
		}
	}
	return o, true
}

// Input gathered by GLFW callbacks between frames.
Input :: struct {
	scroll_x: f32, // a sideways two-finger swipe: turns the game camera
	scroll_y: f32,
	switch_camera: bool, // V
	turn_steps: int,     // Left / Right: the game camera turns 90° a step
	select:     bool,    // B: the game camera's cut, drawn with the mouse
	shape:      bool,    // O: rectangle / ellipse
	apply:      bool,    // Enter: drop what is outside the cut, or stop
	clear:      bool,    // Backspace: no cut
	contain:    bool,    // I: whole splats only
	export:     bool,    // X: write the cut to <source>_cut.ply
	top_steps:    int,   // Up / Down: the cut's top, a quarter metre a step
	bottom_steps: int,   // with Shift: its bottom
	resized:  bool,
	reset:    bool,
	grid:     bool, // G toggles it
	cycle:    bool, // P: next draw mode
	crisp:    bool, // C toggles it
}
input := Input{grid = true}

main :: proc() {
	opts, ok := parse_options(os.args[1:])
	if !ok {
		usage()
		os.exit(2)
	}
	check_verbose = opts.verbose
	print_setup = opts.check == {} || opts.verbose
	// --colmap --train N: training on the photos keeps every splat (the cut
	// says which train) and must write what it trained
	photo_training := opts.colmap != "" && opts.train > 0 && opts.check == {}
	if opts.all_photos && !photo_training {
		fmt.eprintln("photos: --all-photos goes with --colmap DIR and --train N")
		os.exit(2)
	}
	if opts.lod.splats > 0 && opts.lod.levels == 0 do opts.lod.levels = 1
	if opts.lod.levels > 0 {
		if !photo_training || !opts.from_points || (opts.recipe_set && opts.recipe != .Brush) { // brush is the default (0066, below)
			fmt.eprintln("photos: --lod-levels and --lod-splats cut what Brush's recipe trained: they go with --colmap DIR --from-points --recipe brush --train N")
			os.exit(2)
		}
		if opts.lod.splats > 0 && opts.lod.levels != 1 {
			fmt.eprintln("photos: --lod-splats makes one cut: give it without --lod-levels, or --lod-levels 1")
			os.exit(2)
		}
		if opts.lod.keep == 0 do opts.lod.keep = 0.5
		if opts.lod.refine_steps == 0 && !opts.lod.refine_set do opts.lod.refine_steps = 5000
	}
	if opts.bake_repair > 0 && (!photo_training || opts.sh_degree == 0) {
		fmt.eprintln("photos: --bake-repair repairs the SH bake: it goes with --colmap DIR, --train N and --sh-degree N")
		os.exit(2)
	}
	if opts.from_points {
		if !photo_training || opts.path != "" {
			fmt.eprintln("photos: --from-points trains from COLMAP's points: it goes with --colmap DIR and --train N, and no cloud file")
			os.exit(2)
		}
		if opts.cut.kind != .None || opts.photo_bake_sh || opts.photo_exposure {
			fmt.eprintln("photos: --from-points trains the whole scene: no --cut (cut the trained file afterwards), --photo-bake-sh or --photo-exposure")
			os.exit(2)
		}
		if !opts.recipe_set do opts.recipe = .Brush // 0066: Brush's recipe is the default
		if opts.max_splats == 0 do opts.max_splats = cpu.BRUSH_MAX_SPLATS if opts.recipe == .Brush else MCMC_MAX_SPLATS
		if opts.min_scale >= 0 && opts.recipe != .Brush {
			fmt.eprintln("photos: --min-scale-factor is --recipe brush's 3D filter")
			os.exit(2)
		}
		if opts.min_scale < 0 do opts.min_scale = cpu.BRUSH_MIN_SCALE_FACTOR
	} else if opts.min_scale >= 0 {
		fmt.eprintln("photos: --min-scale-factor is --from-points' (--recipe brush)")
		os.exit(2)
	} else if opts.recipe_set {
		fmt.eprintln("photos: --recipe is --from-points' recipe")
		os.exit(2)
	} else if opts.max_splats > 0 {
		fmt.eprintln("photos: --max-splats is --from-points' cap")
		os.exit(2)
	}
	if photo_training {
		if opts.keep < 1 || opts.crop != nil {
			fmt.eprintln("photos: --keep and --crop do not go with training on photos: --cut says which splats train, and every splat draws")
			os.exit(2)
		}
		if opts.export == "" {
			fmt.eprintln("photos: training on photos needs --export OUT.ply (or .spz): the cut's trained splats are written there")
			os.exit(2)
		}
		if opts.photo_sh || opts.photo_dump != "" || opts.photo_renders != "" {
			fmt.eprintln("photos: --photo-sh, --photo-dump and --photo-renders go with --train 0")
			os.exit(2)
		}
	} else if opts.photo_bake_sh && opts.colmap == "" {
		fmt.eprintln("photos: --photo-bake-sh goes with --colmap")
		os.exit(2)
	} else if opts.photo_exposure || opts.photo_lr > 0 {
		fmt.eprintln("photos: --photo-exposure and --photo-lr go with --colmap and --train N")
		os.exit(2)
	}

	// The photos' cameras: a CPU check, before any file or window. --colmap
	// with --check adds it; --check colmap alone needs no cloud.
	if opts.colmap != "" && opts.check != {} do opts.check += {.Colmap}
	if .Colmap in opts.check {
		if opts.colmap == "" {
			fmt.eprintln("osplat: --check colmap needs --colmap DIR")
			os.exit(2)
		}
		check_begin()
		check_done("colmap", colmap_check(opts.colmap))
		if opts.check == {.Colmap} {
			os.exit(0 if check_summary(opts.check) else 1)
		}
	}

	// Load first: a bad file should fail before a window opens, and the
	// window should not sit frozen for the seconds a big file takes.
	// --export reads the source itself: no load, no window (not with --train:
	// then it writes the trained splats)
	if opts.export != "" && opts.train < 0 {
		if opts.cut.kind == .None && opts.crop == nil && opts.keep >= 1 {
			fmt.eprintln("export: give what to keep with --cut, --crop or --keep")
			os.exit(1)
		}
		if !export_cut(opts.path, opts.export, {cut = opts.cut, crop = opts.crop, keep = opts.keep}) do os.exit(1)
		os.exit(0)
	}

	cloud: []cpu.Packed_Splat
	cloud_alloc: []cpu.Packed_Splat // what to free, when pruning took a part of it
	train_full: []cpu.Packed_Splat  // --train: the splats before --keep
	info: cpu.Load_Info
	ground_y: f32 // the ground plane the cut is drawn on: the 5th percentile of height
	default_heights := [2]f32{-1, 10}
	source_is_ply := true
	if opts.from_points {
		// COLMAP's points as the starting splats (cpu/mcmc.odin)
		t0 := time.tick_now()
		model, err := cpu.read_colmap(opts.colmap)
		if err != "" {
			fmt.eprintfln("photos: %s", err)
			os.exit(1)
		}
		if len(model.points) == 0 {
			fmt.eprintfln("photos: %s has no points in points3D.txt", model.dir)
			os.exit(1)
		}
		if opts.recipe == .Brush {
			cloud = cpu.brush_points_to_splats(model.points, opts.max_splats)
		} else {
			cloud = cpu.points_to_splats(model.points, opts.max_splats)
		}
		cloud_alloc = cloud
		info.center, info.extent = cpu.robust_bounds(cloud, 0.02, 0.98)
		source_is_ply = false
		if opts.recipe == .Brush {
			fmt.printfln(
				"points: %d of COLMAP's %d points as splats, Brush's start (opacity %.2f, half the mean distance to the 2 nearest, %.0e m to %.2f of the points' %.0f%% box); %.1f s",
				len(cloud), len(model.points), cpu.BRUSH_INIT_OPACITY, cpu.BRUSH_INIT_SCALE_MIN, cpu.BRUSH_INIT_SCALE_BOX, 100 * cpu.BRUSH_INIT_PERCENTILE, time.duration_seconds(time.tick_since(t0)),
			)
		} else {
			fmt.printfln(
				"points: %d of COLMAP's %d points as splats (opacity %.2f, %.2f times the rms distance to the 3 nearest); %.1f s",
				len(cloud), len(model.points), cpu.MCMC_INIT_OPACITY, cpu.MCMC_INIT_SCALE, time.duration_seconds(time.tick_since(t0)),
			)
		}
		fmt.printfln("bounds: centre %.2f, extent %.2f m (2nd-98th percentile, RUB)", info.center, info.extent)
		cpu.colmap_free(model)
	} else if opts.path != "" {
		source_is_ply = file_is_ply(opts.path)
		if source_is_ply {
			err: cpu.Ply_Error
			detail: string
			cloud, info, err, detail = cpu.load_ply(opts.path)
			if err != .None {
				fmt.eprintfln("%s: %v %s", opts.path, err, detail)
				os.exit(1)
			}
			h := info.header
			fmt.printfln(
				"load: %d splats in the file, %d properties (%d bytes each), %d kept; dropped %d transparent, %d not finite; %.2f s (%.0f MB/s)",
				h.count, h.properties, h.stride, info.kept, info.dropped[.Transparent], info.dropped[.Not_Finite],
				info.seconds, f64(info.file_bytes) / 1e6 / max(info.seconds, 1e-9),
			)
		} else {
			// .spz through ospz, as sandtable loads it (spz/spz.odin)
			sinfo: spz.Spz_Info
			err: string
			cloud, sinfo, err = spz.load_spz(opts.path)
			if err != "" {
				fmt.eprintfln("%s: %s", opts.path, err)
				os.exit(1)
			}
			info = sinfo.load
			fmt.printfln(
				"load: %d splats in the .spz (version %d, SH degree %d, %.0f MB), %d kept; dropped %d transparent, %d not finite; %.2f s",
				sinfo.points, sinfo.version, sinfo.sh_degree, f64(info.file_bytes) / 1e6, info.kept, info.dropped[.Transparent], info.dropped[.Not_Finite], info.seconds,
			)
		}
		if print_setup do fmt.printfln("bounds: centre %.2f, extent %.2f m (2nd-98th percentile, RUB)", info.center, info.extent)

		// Pruning, in place: the crop, then the share kept. The framing
		// follows what is left.
		if !photo_training && (opts.cut.kind != .None || opts.crop != nil || opts.keep < 1) {
			before := len(cloud)
			full := cloud // the allocation, to free
			kept := cloud
			if opts.cut.kind != .None {
				kept = cpu.cut_splats(kept, opts.cut)
				fmt.printfln(
					"cut: %d of %d splats inside the %s%s (%.1f%%)", len(kept), before, "ellipse" if opts.cut.kind == .Ellipse else "rectangle",
					fmt.tprintf("%s%s", fmt.tprintf(", y %.2f to %.2f", opts.cut.bottom, opts.cut.top) if opts.cut.heights else "", ", whole splats" if opts.cut.contain else ""),
					100 * f64(len(kept)) / f64(max(before, 1)),
				)
			}
			if opts.crop != nil do kept = cpu.crop(kept, opts.crop)
			cropped := len(kept)
			// --train draws its targets from what --keep is about to compact away
			if opts.train >= 0 && opts.keep < 1 do train_full = slice.clone(kept)
			threshold: f32
			if opts.keep < 1 do kept, threshold = cpu.keep_most(kept, opts.keep)
			cloud = kept
			cloud_alloc = full
			info.center, info.extent = cpu.robust_bounds(cloud, 0.02, 0.98)
			fmt.printf("prune: %d splats", before)
			if opts.cut.kind != .None do fmt.printf(" before the cut")
			if opts.crop != nil do fmt.printf(", %d inside the %d-point crop (%.1f%%)", cropped, len(opts.crop), 100 * f64(cropped) / f64(max(before, 1)))
			if opts.keep < 1 do fmt.printf(", %d kept of those at --keep %.3g (importance >= %.3g)", len(cloud), opts.keep, threshold)
			fmt.printfln("  |  %.2f M left (%.1f%%)", f64(len(cloud)) / 1e6, 100 * f64(len(cloud)) / f64(max(before, 1)))
			if print_setup do fmt.printfln("bounds: centre %.2f, extent %.2f m after pruning", info.center, info.extent)
			if len(cloud) == 0 {
				fmt.eprintln("prune: nothing left")
				os.exit(1)
			}
		}
		ground_y = cpu.height_quantile(cloud, 0.05)
		// a new cut's heights: from half a metre under the ground to a metre
		// over the 95th percentile, then the arrows
		default_heights = {ground_y - 0.5, cpu.height_quantile(cloud, 0.95) + 1}
	}

	if !glfw.Init() {
		fmt.eprintln("glfw: init failed")
		os.exit(1)
	}
	glfw_ready = true
	defer glfw.Terminate()

	glfw.WindowHint(glfw.CLIENT_API, glfw.NO_API) // wgpu owns the surface, no GL context
	// checks only: no window to show (the checks draw into their own buffers)
	checks_only := opts.check != {} && opts.seconds == 0 && opts.sweep == 0
	if checks_only || opts.train >= 0 do glfw.WindowHint(glfw.VISIBLE, glfw.FALSE)
	window := glfw.CreateWindow(opts.width, opts.height, "osplat", nil, nil)
	if window == nil {
		fmt.eprintln("glfw: no window")
		os.exit(1)
	}
	defer glfw.DestroyWindow(window)

	glfw.SetFramebufferSizeCallback(window, proc "c" (w: glfw.WindowHandle, width, height: i32) {input.resized = true})
	glfw.SetScrollCallback(window, proc "c" (w: glfw.WindowHandle, dx, dy: f64) {
		input.scroll_x += f32(dx)
		input.scroll_y += f32(dy)
	})
	glfw.SetKeyCallback(window, proc "c" (w: glfw.WindowHandle, key, scancode, action, mods: i32) {
		// the cut's heights follow a held arrow
		if (key == glfw.KEY_UP || key == glfw.KEY_DOWN) && (action == glfw.PRESS || action == glfw.REPEAT) {
			step := 1 if key == glfw.KEY_UP else -1
			if mods & glfw.MOD_SHIFT != 0 do input.bottom_steps += step
			else do input.top_steps += step
			return
		}
		if action != glfw.PRESS do return
		switch key {
		case glfw.KEY_ESCAPE, glfw.KEY_Q:
			glfw.SetWindowShouldClose(w, true)
		case glfw.KEY_R:
			input.reset = true
		case glfw.KEY_G:
			input.grid = !input.grid
		case glfw.KEY_P:
			input.cycle = true
		case glfw.KEY_C:
			input.crisp = !input.crisp
		case glfw.KEY_V:
			input.switch_camera = true
		case glfw.KEY_B:
			input.select = true
		case glfw.KEY_O:
			input.shape = true
		case glfw.KEY_ENTER, glfw.KEY_KP_ENTER:
			input.apply = true
		case glfw.KEY_BACKSPACE, glfw.KEY_DELETE:
			input.clear = true
		case glfw.KEY_I:
			input.contain = true
		case glfw.KEY_X:
			input.export = true
		case glfw.KEY_LEFT:
			input.turn_steps -= 1
		case glfw.KEY_RIGHT:
			input.turn_steps += 1
		}
	})

	g, gpu_ok := gpu_init(window, {vsync = opts.vsync}, surface_size(window, opts.hidpi))
	if !gpu_ok do os.exit(1)
	defer gpu_destroy(&g)

	scene, scene_ok := grid_init(&g)
	if !scene_ok do os.exit(1)
	defer grid_destroy(&scene)

	// --colmap with --train 0: the cloud against the photos (photos.odin);
	// with --train N, trained on them (photos_train.odin)
	if opts.colmap != "" && opts.train >= 0 && len(cloud) > 0 {
		size := opts.photo_size if opts.photo_size > 0 else PHOTO_SIZE_DEFAULT
		if opts.photo_bake_sh && !source_is_ply {
			fmt.eprintln("photos: --photo-bake-sh reads the view-dependent colour from a .ply")
			os.exit(2)
		}
		bake := opts.path if opts.photo_bake_sh else ""
		if opts.train > 0 {
			os.exit(0 if photo_train(&g, cloud, opts.colmap, size, info.extent, opts.train, opts.cut, opts.export, opts.photo_lr if opts.photo_lr > 0 else 1, opts.photo_exposure, bake, opts.max_splats, opts.mcmc_opacity_reg, opts.mcmc_noise_lr, opts.sh_degree, opts.recipe, max(opts.min_scale, 0), opts.bake_repair, opts.all_photos, opts.path if source_is_ply else "", opts.lod) else 1)
		}
		if opts.photo_sh && !source_is_ply {
			fmt.eprintln("photos: --photo-sh reads the view-dependent colour from a .ply")
			os.exit(2)
		}
		os.exit(0 if photo_judge(&g, cloud, opts.colmap, size, info.extent, opts.path if opts.photo_sh else "", opts.photo_dump, bake, opts.photo_renders, opts.path if source_is_ply else "") else 1)
	}

	// --train: repair the kept splats, then write them (--export) or show them
	if opts.train >= 0 && len(cloud) > 0 {
		full := train_full if train_full != nil else cloud
		if train_full == nil do fmt.println("train: nothing pruned, so the targets are these splats themselves")
		art := [2]f32{f32(opts.art.x * opts.ss), f32(opts.art.y * opts.ss)}
		trained, train_ok := train_run(&g, full, cloud, art, opts.train, opts.view)
		delete(train_full)
		train_full = nil
		if !train_ok do os.exit(1)
		defer delete(trained)
		if opts.export != "" {
			if !export_trained(trained, opts.export) do os.exit(1)
			os.exit(0)
		}
		// as the loader packs a record: a splat trained under 1/255 opacity is dropped
		k := 0
		for p in trained {
			packed, drop := cpu.pack_splat(cpu.raw_from_train(train_splat_64(p)))
			if drop != .Kept do continue
			cloud[k] = packed
			k += 1
		}
		fmt.printfln("train: the viewer shows the %d trained splats (%d faded under 1/255 and left out)", k, len(cloud) - k)
		cloud = cloud[:k]
		glfw.ShowWindow(window)
	}

	splats: Splats
	if len(cloud) > 0 {
		splats_ok: bool
		splats, splats_ok = splats_init(&g, cloud, scene.uniforms)
		if !splats_ok do os.exit(1)
	}
	defer splats_destroy(&splats)

	project: Project
	if splats.count > 0 {
		project_ok: bool
		project, project_ok = project_init(&g, &splats)
		if !project_ok do os.exit(1)
	}
	defer project_destroy(&project)

	sorter: Sort
	if project.pipeline != nil && !opts.no_sort {
		sort_ok: bool
		sorter, sort_ok = sort_init(&g, "depth sort", project.count, project.keys, project.values, project.args, cpu.DEPTH_KEY_BITS)
		if !sort_ok do os.exit(1)
	}
	defer sort_destroy(&sorter)

	draw: Draw
	if project.pipeline != nil {
		draw_ok: bool
		draw, draw_ok = draw_init(&g, &project)
		if !draw_ok do os.exit(1)
	}
	defer draw_destroy(&draw)
	depth: Depth
	defer depth_destroy(&depth)
	art: Art_Target
	defer art_destroy(&art)
	upscale, upscale_ok := upscale_init(&g)
	if !upscale_ok do os.exit(1)
	defer upscale_destroy(&upscale)
	art_px := [2]f32{f32(opts.art.x * opts.ss), f32(opts.art.y * opts.ss)}
	// the raster variants to compile: all of them to check or sweep them
	want_variants := bit_set[Raster_Variant]{opts.raster}
	if opts.check & {.Tiles, .Train} != {} || opts.sweep > 0 do want_variants = ~bit_set[Raster_Variant]{}
	// the counting build of each of them: to check it, or to count with it
	want_stats := opts.check & {.Tiles, .Train} != {} || opts.stats
	tiles: Tiles
	defer tiles_destroy(&tiles)
	mode := opts.draw
	input.crisp = opts.crisp
	// with a cloud the grid starts hidden: in tiles mode it is drawn over the image
	input.grid = splats.count == 0

	timer: Gpu_Timer
	timer_init(&g, &timer)
	defer timer_destroy(&timer)

	if opts.check != {} && splats.count > 0 {
		C := opts.check
		check_begin()
		cams, names := check_cameras(info.center, info.extent, {f32(g.config.width), f32(g.config.height)})
		// The game camera, zoomed in to about sandtable's zoom-in end so the
		// margin has splats to keep, and a frame of it between re-sorts
		// (turned 2°, panned).
		gc := cpu.game_frame(info.center, info.extent)
		gc.view_height *= 0.3
		win := [2]f32{f32(g.config.width), f32(g.config.height)}
		at := cpu.game_camera(gc, art_px, win, info.extent)
		moved := gc
		cpu.game_turn(&moved, 2)
		cpu.game_pan(&moved, 30, -15, win.y)
		half := cpu.game_half_size(gc, art_px, win)
		assert(!cpu.game_needs_sort(cpu.game_sorted_now(gc, half), moved, half), "the check's second camera must not need a re-sort")
		now := cpu.game_camera(moved, art_px, win, info.extent)

		if .View in C {
			check_done("view projection orbit, inside, ortho", project_check(&g, &project, cloud, cams[:], names[:]))
			// orbit: every splat visible; inside: a fraction, so blocks past the count are exercised
			if sorter.scatter != nil do for c, ci in cams[:2] {
				check_done(fmt.tprintf("view sort %s", names[ci]), sort_check(&g, &project, &sorter, c))
			}
		}
		// the tiles at the window's size, for the orbit and the inside view;
		// training's blend on each frame just drawn, inside with a lower
		// clamp, which the synthetic scene's opacities do not reach at 0.999
		if C & {.Tiles, .Train} != {} && sorter.scatter != nil {
			if !tiles_ensure(&g, &tiles, &project, sorter.out_vals, g.config.width, g.config.height, want_variants, want_stats) do os.exit(1)
			tiles_choose(&tiles, opts.raster, opts.bin)
			for c, ci in cams[:2] {
				cc := c
				cc.screen = {f32(g.config.width), f32(g.config.height)}
				check_done(fmt.tprintf("tiles %s", names[ci]), tiles_check(&g, &project, &sorter, &tiles, cc))
				if .Train in C do check_done(fmt.tprintf("train %s", names[ci]), train_check(&g, &project, &sorter, &tiles, names[ci], f32(cpu.ALPHA_MAX_TRAIN) if ci == 0 else 0.9))
			}
		}
		if .View in C {
			check_done("view projection game", project_check(&g, &project, cloud, {at}, {"game"}))
		}
		// training's projection and its backward, splat by splat
		if .Trainproj in C {
			check_done("trainproj orbit, inside, ortho, game", train_project_check(&g, cloud, {cams[0], cams[1], cams[2], at}, {names[0], names[1], names[2], "game"}))
		}
		if .Floor in C {
			check_done("floor orbit, inside, game", train_project_check(&g, cloud, {cams[0], cams[1], at}, {names[0], names[1], "game"}, floors = true))
		}
		// a whole training step on the GPU against cpu.train_step: the orbit and
		// inside views at the window's size (inside with the lower clamp, as
		// check train), the game camera at the art size
		if .Step in C {
			step_cams := [3]cpu.Project_Camera{cams[0], cams[1], at}
			for &c in step_cams[:2] do c.screen = {f32(g.config.width), f32(g.config.height)}
			step_names := [3]string{names[0], names[1], "game"}
			for c, ci in step_cams {
				check_done(fmt.tprintf("step %s", step_names[ci]), train_step_check(&g, cloud, c, step_names[ci], 0.9 if ci == 1 else f32(cpu.ALPHA_MAX_TRAIN)))
			}
		}
		// the loss, Adam and a short fit, at half the window's size
		if .Fit in C {
			fit_cams, fit_names := check_cameras(info.center, info.extent, {f32(g.config.width / 2), f32(g.config.height / 2)})
			check_done("fit", train_fit_check(&g, cloud, fit_cams[:], fit_names[:], info.extent))
		}
		if .Lod in C {
			check_done("lod", train_lod_check(&g, cloud, info.center, info.extent, {f32(g.config.width / 2), f32(g.config.height / 2)}))
		}
		if .Sh in C {
			sh_cams, _ := check_cameras(info.center, info.extent, {f32(g.config.width / 2), f32(g.config.height / 2)})
			check_done("sh", train_sh_check(&g, cloud, sh_cams[1])) // inside: many culled
		}
		if .View in C {
			// the cut, live in the project pass: an ellipse round the middle
			cut_cam := at
			cut_cam.cut = {
				kind = .Ellipse, centre = {info.center.x, info.center.z}, half = {info.extent * 0.2, info.extent * 0.12}, angle = 30,
				heights = true, bottom = info.center.y - 0.08 * info.extent, top = info.center.y + 0.08 * info.extent,
			}
			whole_cam := cut_cam
			whole_cam.cut.contain = true
			check_done("view projection cut, whole", project_check(&g, &project, cloud, {cut_cam, whole_cam}, {"cut", "whole"}))
		}
		// the reproject kernel; the game's tiles are drawn from what it leaves
		if C & {.View, .Tiles, .Train} != {} {
			check_done("view reproject", game_check(&g, &project, &sorter, cloud, at, now))
		}
		if C & {.Tiles, .Train} != {} && sorter.scatter != nil {
			if !tiles_ensure(&g, &tiles, &project, sorter.out_vals, u32(art_px.x), u32(art_px.y), want_variants, want_stats) do os.exit(1)
			tiles_choose(&tiles, opts.raster, opts.bin)
			check_done("tiles game", tiles_check(&g, &project, &sorter, &tiles, now, "game", reproject = true))
			if .Train in C do check_done("train game", train_check(&g, &project, &sorter, &tiles, "game"))
		}
		all_ok := check_summary(C)
		if checks_only do os.exit(0 if all_ok else 1)
	}
	delete(cloud_alloc if cloud_alloc != nil else cloud) // the GPU has its copy

	// Frame the cloud as sandtable's frame_camera does; with no cloud, a
	// 10 m scene around the origin.
	center, extent := cpu.Vec3{}, f32(10)
	if splats.count > 0 do center, extent = info.center, info.extent
	cam := cpu.orbit_frame(center, extent)
	// The game camera's start: framed as sandtable's iso_frame, or a level's view.
	game_start :: proc(center: cpu.Vec3, extent: f32, view: Maybe(Stored_View)) -> cpu.Game {
		c := cpu.game_frame(center, extent)
		if v, ok := view.?; ok do c = cpu.game_with_view(c, v.target, v.azimuth, v.view_height)
		return c
	}
	game := game_start(center, extent, opts.view)
	camera := opts.camera
	sorted_view: cpu.Game_Sorted // the view the cached splats were sorted for
	game_frames, game_resorts := 0, 0 // after the warm-up
	// The cut (cpu/cut.odin): `sel` is being drawn (B), `applied` is dropped
	// live by the project pass (Enter). A --cut was applied at load and is
	// shown as an outline.
	selecting := false
	sel := opts.cut
	shape := cpu.Cut_Kind.Rect if opts.cut.kind != .Ellipse else .Ellipse
	applied: cpu.Cut
	// the bottom and top a new cut gets: the last ones set
	heights := default_heights
	if opts.cut.heights do heights = {opts.cut.bottom, opts.cut.top}
	drag: cpu.Cut_Drag
	dragging, was_left := false, false
	// --sweep: every raster variant with the binning asked for, then the
	// variant asked for with the other binning
	sweep_phases := make([dynamic]Sweep_Phase)
	defer delete(sweep_phases)
	if opts.sweep > 0 {
		for v in Raster_Variant do append(&sweep_phases, Sweep_Phase{v, opts.bin})
		append(&sweep_phases, Sweep_Phase{opts.raster, .Folded if opts.bin == .Count else .Count})
	}
	sweep_frames := make([][dynamic]f64, len(sweep_phases))
	defer {
		for &f in sweep_frames do delete(f)
		delete(sweep_frames)
	}
	sweep_phase := -1 // this frame's phase, or -1
	sweep_settled := false
	last_loop := time.tick_now()

	frames_ms := make([dynamic]f64, 0, 1 << 16)
	defer delete(frames_ms)
	recent: cpu.Rolling

	start := time.tick_now()
	// Frame time is the interval between presents. A frame the surface did
	// not give a texture for (window hidden, minimised, mid-resize) is not a
	// frame: counting it once made an idle loop read as 51,000 fps.
	last_present: time.Tick
	skipped: Skipped
	last_readout := start
	last_cursor: [2]f64
	last_cursor.x, last_cursor.y = glfw.GetCursorPos(window)

	for !glfw.WindowShouldClose(window) {
		free_all(context.temp_allocator)
		glfw.PollEvents()

		// ---- timing: wall clock between frame starts, as sandtable's bench ----
		now := time.tick_now()
		if opts.seconds > 0 && time.duration_seconds(time.tick_diff(start, now)) >= opts.seconds {
			glfw.SetWindowShouldClose(window, true)
		}
		// --sweep: which phase this frame is in, after the warm-up
		sweep_phase, sweep_settled = -1, false
		if len(sweep_phases) > 0 && mode == .Tiles {
			since := time.duration_seconds(time.tick_diff(start, now)) - time.duration_seconds(WARM_UP)
			if since >= 0 {
				ph := int(since / opts.sweep)
				if ph >= len(sweep_phases) {
					glfw.SetWindowShouldClose(window, true)
				} else {
					sweep_phase = ph
					sweep_settled = since - f64(ph) * opts.sweep >= SWEEP_SETTLE
				}
			}
		}

		// ---- input --------------------------------------------------------
		if input.resized {
			input.resized = false
			gpu_resize(&g, surface_size(window, opts.hidpi))
		}
		dt := f32(time.duration_seconds(time.tick_diff(last_loop, now)))
		last_loop = now
		cx, cy := glfw.GetCursorPos(window)
		dx, dy := f32(cx - last_cursor.x), f32(cy - last_cursor.y)
		last_cursor = {cx, cy}
		left := glfw.GetMouseButton(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
		switch camera {
		case .Orbit:
			if left do cpu.orbit_drag(&cam, dx, dy)
			if input.scroll_y != 0 do cpu.orbit_zoom(&cam, input.scroll_y)
		case .Game:
			// sandtable's iso_update: shift + left, right or middle drag pans,
			// left drag turns; cursor moves are in window points, as is the
			// height the pan scales by
			shift := glfw.GetKey(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS || glfw.GetKey(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
			pan := (shift && left) || glfw.GetMouseButton(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS || glfw.GetMouseButton(window, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS
			win_w, win_h := glfw.GetWindowSize(window)
			win_pts := [2]f32{f32(win_w), f32(win_h)}
			ground :: proc(game: cpu.Game, cursor, win, art_px: [2]f32, ground_y: f32) -> [2]f32 {
				p := cpu.game_ground_at(game, cursor, win, art_px, ground_y)
				return {p.x, p.z}
			}
			cursor := [2]f32{f32(cx), f32(cy)}
			if pan {
				cpu.game_pan(&game, dx, dy, f32(win_h))
			} else if selecting && left {
				// B: a press starts drawing, moving or resizing the cut (6
				// points from the outline count as on it), a drag carries it.
				// All on the bottom's plane, where its outline is drawn.
				plane := heights.x
				if sel.kind != .None do plane = cut_plane(sel, ground_y)
				p := ground(game, cursor, win_pts, art_px, plane)
				if !was_left {
					tol := 6 * game.view_height / f32(win_h)
					drag = cpu.cut_drag_begin(&sel, p, tol, shape, game.azimuth)
					if drag.edit == .New {
						// a new cut is a box between the heights set last;
						// begin again on its own plane
						sel.heights, sel.bottom, sel.top = true, heights.x, heights.y
						if plane != heights.x {
							sel = {}
							drag = cpu.cut_drag_begin(&sel, ground(game, cursor, win_pts, art_px, heights.x), tol, shape, game.azimuth)
							sel.heights, sel.bottom, sel.top = true, heights.x, heights.y
						}
						drag.before = sel
					}
					dragging = true
				} else if dragging {
					cpu.cut_drag_update(&sel, drag, p)
				}
			} else if left {
				cpu.game_drag_turn(&game, dx)
			}
			if !left do dragging = false
			cpu.game_wheel(&game, input.scroll_x, input.scroll_y)
			if input.turn_steps != 0 do cpu.game_turn(&game, 90 * f32(input.turn_steps))
			if input.select {
				selecting = !selecting
				fmt.println("select: on. Left drag draws a cut on the ground (along the view), inside moves it, its outline resizes it; Up/Down its top, Shift+Up/Down its bottom; I whole splats only; O rectangle/ellipse, Enter applies, X exports the applied cut, Backspace clears, B leaves" if selecting else "select: off")
			}
			if input.shape {
				shape = .Ellipse if shape == .Rect else .Rect
				if sel.kind != .None do sel.kind = shape
			}
			if input.clear do sel = {}
			if input.contain && sel.kind != .None {
				sel.contain = !sel.contain
				fmt.printfln("cut: %s (Enter applies)", "whole splats only: a splat's visible extent must fit inside" if sel.contain else "by the splat's centre")
			}
			if input.export {
				// X: what is on screen: the cut applied live, and --cut,
				// --crop and --keep if the file was pruned at load
				if applied.kind == .None && opts.cut.kind == .None && opts.crop == nil && opts.keep >= 1 {
					fmt.println("export: nothing cut or pruned (B, draw, Enter; or --cut, --crop, --keep)")
				} else {
					// <source>_cut.ply and .spz from a .ply, _cut.spz from a .spz
					base := cpu.export_path(opts.path)
					spz_out := fmt.tprintf("%s.spz", strings.trim_suffix(base, ".ply"))
					if !source_is_ply {
						trimmed := strings.trim_suffix(strings.trim_suffix(opts.path, ".spz"), ".SPZ")
						spz_out = fmt.tprintf("%s_cut.spz", trimmed)
					}
					export_cut(opts.path, spz_out, {cut = opts.cut, crop = opts.crop, keep = opts.keep, live = applied})
				}
			}
			if selecting && sel.kind != .None && (input.top_steps != 0 || input.bottom_steps != 0) {
				if !sel.heights do sel.heights, sel.bottom, sel.top = true, heights.x, heights.y
				cpu.cut_move_height(&sel, true, 0.25 * f32(input.top_steps))
				cpu.cut_move_height(&sel, false, 0.25 * f32(input.bottom_steps))
				heights = {sel.bottom, sel.top}
			}
			if input.apply {
				// Enter: apply the cut drawn, or, if it is the one applied, stop
				if sel.kind != .None && sel != applied {
					applied = sel
					fmt.printfln("cut: applied live (the project pass drops what is outside)  |  to load only this: --cut \"%s\"", cpu.format_cut(applied))
				} else if applied.kind != .None {
					applied = {}
					fmt.println("cut: off")
				}
				sorted_view = {} // the sorted splats were chosen with the other cut
			}
			if opts.turn != 0 do cpu.game_turn(&game, opts.turn * dt)
		}
		if (input.select || input.apply) && camera != .Game do fmt.println("cut: B and Enter work in the game camera (V)")
		was_left = left
		input.scroll_x, input.scroll_y, input.turn_steps = 0, 0, 0
		input.select, input.shape, input.apply, input.clear = false, false, false, false
		input.contain, input.export = false, false
		input.top_steps, input.bottom_steps = 0, 0
		if input.cycle || input.switch_camera {
			if input.cycle do mode = Draw_Mode((int(mode) + 1) % len(Draw_Mode))
			if input.switch_camera do camera = .Game if camera == .Orbit else .Orbit
			input.cycle, input.switch_camera = false, false
			// a mode that skipped the sort, or the other camera, left no order to keep
			sorted_view = {}
			// the readout's half-second window would mix two modes
			cpu.rolling_clear(&recent)
			for &r in timer.recent do cpu.rolling_clear(&r)
		}
		if input.reset {
			input.reset = false
			cam = cpu.orbit_frame(center, extent)
			game = game_start(center, extent, opts.view)
		}

		// ---- readout ------------------------------------------------------
		if time.tick_diff(last_readout, now) >= READOUT_EVERY {
			last_readout = now
			s := cpu.rolling_summary(&recent)
			cpu.rolling_clear(&recent)
			// GPU time of each pass that ran in the last half second
			gpu_parts := make([dynamic]string, context.temp_allocator)
			for which in Timed {
				r := cpu.rolling_summary(&timer.recent[which])
				if r.frames > 0 do append(&gpu_parts, fmt.tprintf("%s %.2f", TIMED_NAMES[which], r.mean_ms))
				cpu.rolling_clear(&timer.recent[which])
			}
			cam_part := "orbit"
			if camera == .Game do cam_part = fmt.tprintf("game az %.0f h %.3g, %dx%d px", game.azimuth, game.view_height, i32(art_px.x), i32(art_px.y))
			if camera == .Game && selecting {
				if sel.kind == .None {
					cam_part = fmt.tprintf("%s  |  SELECT %v: drag on the ground", cam_part, shape)
				} else {
					cam_part = fmt.tprintf(
						"%s  |  SELECT %v %.1f x %.1f m, y %.2f to %.2f%s: Up/Down top, Shift bottom, I whole splats, Enter applies, X exports, B done",
						cam_part, sel.kind, 2 * sel.half.x, 2 * sel.half.y, sel.bottom, sel.top, ", whole splats" if sel.contain else "",
					)
				}
			}
			if camera == .Game && applied.kind != .None do cam_part = fmt.tprintf("%s  |  CUT", cam_part)
			title := fmt.ctprintf(
				"osplat  %.0f fps  %.2f ms  p95 %.2f  |  %s  %v%s  |  gpu ms: %s  |  %.1f M pairs  |  %.2f of %.2f M %s  |  %dx%d %v  %v  |  %d errors",
				s.mean_fps, s.mean_ms, s.p95_ms, cam_part, mode, " crisp" if input.crisp && mode == .Gaussians else "", strings.join(gpu_parts[:], "  ", context.temp_allocator),
				f64(timer.pairs) / 1e6, f64(timer.visible) / 1e6, f64(splats.count) / 1e6, "sorted" if camera == .Game else "visible",
				g.config.width, g.config.height, g.config.presentMode, g.backend, gpu_errors,
			)
			glfw.SetWindowTitle(window, title)
		}

		// ---- frame --------------------------------------------------------
		w, h := f32(g.config.width), f32(g.config.height)
		pcam: cpu.Project_Camera
		resort := true // game camera: project and sort; otherwise reproject what was sorted
		switch camera {
		case .Orbit:
			near, far := cpu.clip_planes(extent, false, 0)
			pcam = {
				view   = cpu.orbit_view(cam),
				proj   = cpu.perspective(cam.fovy_deg, w / h, near, far),
				screen = {w, h},
				near   = near,
				far    = far,
			}
			depth_ensure(&g, &depth, g.config.width, g.config.height)
		case .Game:
			pcam = cpu.game_camera(game, art_px, {w, h}, extent)
			pcam.cut = applied
			half := cpu.game_half_size(game, art_px, {w, h})
			resort = cpu.game_needs_sort(sorted_view, game, half)
			if resort do sorted_view = cpu.game_sorted_now(game, half)
			art_ensure(&g, &art, u32(art_px.x), u32(art_px.y))
		}
		timer.record = time.tick_diff(start, now) > WARM_UP
		if camera == .Game && timer.record {
			game_frames += 1
			if resort do game_resorts += 1
		}
		if project.pipeline != nil do project_set_camera(&g, &project, pcam, write_src = camera == .Game, reset = resort)
		if draw.soft != nil do draw_set_frame(&g, &draw, pcam.screen)
		if mode == .Tiles && sorter.scatter != nil {
			if !tiles_ensure(&g, &tiles, &project, sorter.out_vals, u32(pcam.screen.x), u32(pcam.screen.y), want_variants, want_stats) do os.exit(1)
			if sweep_phase >= 0 {
				tiles_choose(&tiles, sweep_phases[sweep_phase].variant, sweep_phases[sweep_phase].bin)
			} else {
				tiles_choose(&tiles, opts.raster, opts.bin)
			}
		}
		timer.tag = sweep_phase if sweep_settled else -1
		// the tiles' image is copied into the art target like the hardware's
		// draws, so the art target is always what goes over the window
		if camera == .Game {
			// the cut over the picture: filled while drawing, else its outline
			shown, look := sel, u32(0)
			if selecting {
				look = 2
			} else if applied.kind != .None {
				shown, look = applied, 1
			} else if opts.cut.kind != .None {
				shown, look = opts.cut, 1
			}
			overlay := cut_overlay(shown, look, game, {w, h}, art_px, ground_y)
			upscale_set(&g, &upscale, art.color_view, art.w, art.h, {w, h}, overlay)
		}
		timer_begin_frame(&timer)
		wgpu.InstanceProcessEvents(g.instance) // fires the timing readbacks' callbacks
		frame := Frame{mode = mode, crisp = input.crisp, view_proj = pcam.proj * pcam.view, game = camera == .Game, resort = resort}
		switch render_frame(&g, &scene, &splats, &project, &sorter, &tiles, &draw, &depth, &art, &upscale, &timer, frame, window, opts.hidpi) {
		case .Presented:
			t := time.tick_now()
			if last_present != {} {
				dt_ms := time.duration_milliseconds(time.tick_diff(last_present, t))
				if time.tick_diff(start, t) > WARM_UP do append(&frames_ms, dt_ms)
				if sweep_phase >= 0 && sweep_settled do append(&sweep_frames[sweep_phase], dt_ms)
				cpu.rolling_push(&recent, dt_ms)
			}
			last_present = t
		case .Occluded:
			skipped.occluded += 1
			last_present = {} // the gap is not a frame time
			time.sleep(10 * time.Millisecond) // nothing to draw: do not spin
		case .Reconfigured:
			skipped.reconfigured += 1
			last_present = {}
		}
	}

	s := cpu.summarize(frames_ms[:])
	fmt.printfln(
		"summary: %d frames after %v warm-up  mean %.2f ms (%.0f fps)  p50 %.2f  p95 %.2f  p99 %.2f  max %.2f  |  %dx%d px, %v, %v  |  %d wgpu errors  |  skipped: %d hidden, %d surface reconfigured",
		s.frames, WARM_UP, s.mean_ms, s.mean_fps, s.p50_ms, s.p95_ms, s.p99_ms, s.max_ms,
		g.config.width, g.config.height, g.config.presentMode, g.backend, gpu_errors,
		skipped.occluded, skipped.reconfigured,
	)
	if timer.queries != nil {
		variant_part := ""
		if mode == .Tiles do variant_part = fmt.tprintf(" (%s, %s binning)", RASTER_SHAPES[tiles.variant].name, "folded" if tiles.bin == .Folded else "count")
		fmt.printfln("gpu: %v%s%s at the end, %.2f M visible, %.2f M tile pairs", mode, " crisp" if input.crisp && mode == .Gaussians else "", variant_part, f64(timer.visible) / 1e6, f64(timer.pairs) / 1e6)
		for which in Timed {
			a := cpu.summarize(timer.all[which][:])
			if a.frames == 0 && timer.invalid[which] == 0 do continue
			fmt.printfln(
				"gpu %-10s %5d timed (%d invalid)  mean %6.2f ms  p50 %6.2f  p95 %6.2f  max %6.2f",
				TIMED_NAMES[which], a.frames, timer.invalid[which], a.mean_ms, a.p50_ms, a.p95_ms, a.max_ms,
			)
		}
	}
	if len(sweep_phases) > 0 {
		fmt.printfln(
			"sweep: %d phases of %.3g s, the first %.1f s of each left out  |  %v camera, %dx%d px",
			len(sweep_phases), opts.sweep, SWEEP_SETTLE, camera, u32(art_px.x) if camera == .Game else g.config.width, u32(art_px.y) if camera == .Game else g.config.height,
		)
		fmt.println("sweep raster    bin      wg mem   frames  frame ms   p95  raster ms  bin ms")
		for ph, k in sweep_phases {
			f := cpu.summarize(sweep_frames[k][:])
			sums: [Timed]f64
			counts: [Timed]int
			for tt in timer.tagged do if tt.tag == k {
				sums[tt.which] += tt.ms
				counts[tt.which] += 1
			}
			mean :: proc(sum: f64, n: int) -> f64 {return sum / f64(n) if n > 0 else 0}
			fmt.printfln(
				"sweep %-9s %-7s %5.1f kB  %6d  %8.2f  %5.1f  %9.2f  %6.2f",
				RASTER_SHAPES[ph.variant].name, "folded" if ph.bin == .Folded else "count", f64(raster_shared_bytes(ph.variant)) / 1024,
				f.frames, f.mean_ms, f.p95_ms, mean(sums[.Raster], counts[.Raster]), mean(sums[.Bin], counts[.Bin]),
			)
		}
	}
	if opts.stats do print_stats(&g, &tiles, mode, sweep_phases[:], &timer)
	if game_frames > 0 {
		_, scale := cpu.cover({f32(g.config.width), f32(g.config.height)}, art_px)
		fmt.printfln(
			"game: art %dx%d at ss %d (%dx%d px, x%.2f over the window)  |  %d re-sorts in %d frames (one every %.1f)  |  at the end: --view %.4g,%.4g,%.4g,%.4g,%.4g",
			opts.art.x, opts.art.y, opts.ss, i32(art_px.x), i32(art_px.y), scale, game_resorts, game_frames, f64(game_frames) / f64(max(game_resorts, 1)),
			game.target.x, game.target.y, game.target.z, game.azimuth, game.view_height,
		)
	}
	if skipped.occluded > 0 {
		fmt.println("note: the window was hidden or covered for part of the run; macOS gives no frames then, and those times are not in the summary")
	}
	wgpu.DevicePoll(g.device, true) // let in-flight work finish before releasing
}

// --stats: what the raster did in the last frame (tiles_count), and the
// run's mean raster time divided by it. The counts are of one frame, the
// time is the mean of every frame timed: the same thing for a still camera,
// an approximation with --turn. The raster time includes find_ranges, a
// small share. With --sweep, one row per phase, each with its own variant's
// counts and that phase's raster time.
print_stats :: proc(g: ^Gpu, tl: ^Tiles, mode: Draw_Mode, phases: []Sweep_Phase, timer: ^Gpu_Timer) {
	if mode != .Tiles || tl.raster == nil || !tl.stats {
		fmt.println("stats: only the tiles mode is counted, and the run ended in another (P)")
		return
	}
	// how the pairs spread over the tiles: a long list runs its batches one
	// after another in one workgroup, perhaps while the rest of the GPU idles
	if lengths, ok := tiles_lengths(g, tl, context.temp_allocator); ok {
		d := cpu.tile_spread(lengths)
		fmt.printfln(
			"stats tiles: %d tiles, %d with pairs  |  pairs a tile: mean %.0f, p50 %d, p90 %d, p99 %d, max %d (%.1f x the mean, %d batches of 256)  |  the heaviest 1%% (%d tiles) hold %.1f%% of the pairs",
			d.tiles, d.used, d.mean, d.p50, d.p90, d.p99, d.max, f64(d.max) / max(d.mean, 1), (d.max + 255) / 256, d.top_n, 100 * d.top_share,
		)
	}
	px := f64(tl.w * tl.h)
	ns :: proc(ms: f64, n: u64) -> f64 {return ms * 1e6 / f64(n) if n > 0 && ms > 0 else 0}
	if len(phases) == 0 {
		n, pairs, ok := tiles_count(g, tl, tl.variant)
		if !ok do return
		fmt.printfln(
			"stats: %s (%s binning), %dx%d px, the last frame: %.2f M pairs  |  loaded %.2f M (%.2f a pair)  |  walked %.2f M (%.1f a px, %.1f a loaded)  |  blended %.2f M (%.1f a px, %.0f%% of walked)  |  opaque %.1f%% of px",
			RASTER_SHAPES[tl.variant].name, "folded" if tl.bin == .Folded else "count", tl.w, tl.h, f64(pairs) / 1e6,
			f64(n.loaded) / 1e6, f64(n.loaded) / max(f64(pairs), 1),
			f64(n.walked) / 1e6, f64(n.walked) / px, f64(n.walked) / max(f64(n.loaded), 1),
			f64(n.blended) / 1e6, f64(n.blended) / px, 100 * f64(n.blended) / max(f64(n.walked), 1),
			100 * f64(n.opaque) / px,
		)
		if timer.queries == nil {
			fmt.println("stats: no timestamp queries, so no time per entry")
			return
		}
		r := cpu.summarize(timer.all[.Raster][:])
		fmt.printfln(
			"stats: raster %.2f ms (mean of %d frames): %.2f ns a loaded entry, %.3f ns a walked, %.3f ns a blended",
			r.mean_ms, r.frames, ns(r.mean_ms, n.loaded), ns(r.mean_ms, n.walked), ns(r.mean_ms, n.blended),
		)
		return
	}
	// --sweep: counts per variant (binning does not change them), times per phase
	counted: [Raster_Variant]Maybe(cpu.Raster_Counts)
	pairs: u32
	fmt.printfln("stats: %dx%d px, the last frame's pairs; counts per variant, the raster time of each sweep phase", tl.w, tl.h)
	fmt.println("stats raster    bin      loaded M  walked/px  blended/px  raster ms  ns/loaded  ns/walked  ns/blended")
	for ph, k in phases {
		if counted[ph.variant] == nil {
			n, p, ok := tiles_count(g, tl, ph.variant)
			if !ok do return
			counted[ph.variant], pairs = n, p
		}
		n := counted[ph.variant].?
		sum, cnt := 0.0, 0
		for tt in timer.tagged do if tt.tag == k && tt.which == .Raster {
			sum += tt.ms
			cnt += 1
		}
		ms := sum / f64(cnt) if cnt > 0 else 0
		fmt.printfln(
			"stats %-9s %-7s %9.2f  %9.1f  %10.1f  %9.2f  %9.2f  %9.3f  %10.3f",
			RASTER_SHAPES[ph.variant].name, "folded" if ph.bin == .Folded else "count",
			f64(n.loaded) / 1e6, f64(n.walked) / px, f64(n.blended) / px, ms, ns(ms, n.loaded), ns(ms, n.walked), ns(ms, n.blended),
		)
	}
	fmt.printfln("stats: %.2f M pairs in the last frame", f64(pairs) / 1e6)
}

// The size the surface renders at. sandtable is raylib on OpenGL without
// HIGHDPI, so a 1280 x 720 window there is 1280 x 720 pixels, scaled up by the
// compositor on a Retina screen. GLFW's COCOA_RETINA_FRAMEBUFFER hint cannot
// give the same here: it only applies to OpenGL views, and GetFramebufferSize
// reports the backing pixels (2560 x 1440) whatever it says. With Metal the
// drawable is the size the surface is configured to, and Core Animation
// stretches it over the window, so configuring it at the window's size in
// points gives raylib's behaviour. Resizes and moves to another display both
// arrive through the framebuffer-size callback and come back here.
surface_size :: proc(window: glfw.WindowHandle, hidpi: bool) -> (w, h: i32) {
	if hidpi do return glfw.GetFramebufferSize(window)
	return glfw.GetWindowSize(window)
}

Skipped :: struct {
	occluded:     int, // the window was hidden, minimised or fully covered
	reconfigured: int, // the surface was out of date (resize, display change)
}

Frame_Result :: enum {
	Presented,
	Occluded,
	Reconfigured,
}

// What a frame draws and how.
Frame :: struct {
	mode:      Draw_Mode,
	crisp:     bool,
	view_proj: cpu.Mat4,
	game:      bool, // into the art target, then scaled up over the window
	resort:    bool, // game camera: project and sort; otherwise reproject the cached splats
}

render_frame :: proc(g: ^Gpu, scene: ^Grid, splats: ^Splats, project: ^Project, sorter: ^Sort, tiles: ^Tiles, draw: ^Draw, depth: ^Depth, art: ^Art_Target, upscale: ^Upscale, timer: ^Gpu_Timer, f: Frame, window: glfw.WindowHandle, hidpi: bool) -> Frame_Result {
	mode, crisp := f.mode, f.crisp
	st := wgpu.SurfaceGetCurrentTexture(g.surface)
	switch st.status {
	case .SuccessOptimal, .SuccessSuboptimal:
	case .Timeout, .Outdated, .Lost:
		// The surface changed under us (resize, display switch): reconfigure,
		// skip this frame.
		if st.texture != nil do wgpu.TextureRelease(st.texture)
		gpu_resize(g, surface_size(window, hidpi))
		return .Reconfigured
	case .Occluded:
		return .Occluded
	case .Error:
		fmt.panicf("wgpu: could not get the surface texture: %v", st.status)
	}
	defer wgpu.TextureRelease(st.texture)

	target := wgpu.TextureCreateView(st.texture, nil)
	defer wgpu.TextureViewRelease(target)

	vp := f.view_proj
	wgpu.QueueWriteBuffer(g.queue, scene.uniforms, 0, &vp, size_of(vp))

	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	defer wgpu.CommandEncoderRelease(enc)

	project_all := !f.game || f.resort
	if project.pipeline != nil {
		if project_all do project_encode(project, enc, timer)
		else do reproject_encode(project, enc, timer)
	}
	// back to front for the blend; points draw every splat and need no order
	if project_all && sorter.scatter != nil && (mode == .Gaussians || mode == .Tiles) do sort_encode(sorter, enc, timer)
	if mode == .Tiles && tiles.raster != nil do tiles_encode(tiles, enc, timer)

	// the orbit camera draws on the surface; the game camera into the art
	// target, which a second pass lays over the window
	color_view, depth_view := target, depth.view
	if f.game do color_view, depth_view = art.color_view, art.depth.view
	bg := BACKGROUND
	pass := wgpu.CommandEncoderBeginRenderPass(enc, &{
		timestampWrites = timer_writes(timer, .Draw),
		depthStencilAttachment = &wgpu.RenderPassDepthStencilAttachment{
			view = depth_view,
			depthLoadOp = .Clear,
			depthStoreOp = .Discard,
			depthClearValue = 1,
		},
		colorAttachmentCount = 1,
		colorAttachments = &wgpu.RenderPassColorAttachment{
			view       = color_view,
			loadOp     = .Clear,
			storeOp    = .Store,
			depthSlice = wgpu.DEPTH_SLICE_UNDEFINED,
			clearValue = {f64(bg.r) / 255, f64(bg.g) / 255, f64(bg.b) / 255, 1},
		},
	})
	// the tiles' image first, then the grid over it
	if mode == .Tiles && tiles.blit != nil do tiles_blit(tiles, pass)
	if input.grid do grid_draw(scene, pass)
	switch mode {
	case .Tiles:
	case .Gaussians: draw_encode(draw, pass, crisp)
	case .Points:    splats_draw(splats, pass)
	case .None:
	}
	wgpu.RenderPassEncoderEnd(pass)
	wgpu.RenderPassEncoderRelease(pass)
	if f.game {
		up := wgpu.CommandEncoderBeginRenderPass(enc, &{
			colorAttachmentCount = 1,
			colorAttachments = &wgpu.RenderPassColorAttachment{
				view       = target,
				loadOp     = .Clear,
				storeOp    = .Store,
				depthSlice = wgpu.DEPTH_SLICE_UNDEFINED,
				clearValue = {f64(bg.r) / 255, f64(bg.g) / 255, f64(bg.b) / 255, 1},
			},
		})
		upscale_draw(upscale, up)
		wgpu.RenderPassEncoderEnd(up)
		wgpu.RenderPassEncoderRelease(up)
	}
	timer_encode(timer, enc, project.args, tiles.pair_args if mode == .Tiles else nil)

	cmd := wgpu.CommandEncoderFinish(enc, nil)
	defer wgpu.CommandBufferRelease(cmd)
	wgpu.QueueSubmit(g.queue, {cmd})
	timer_after_submit(timer)
	wgpu.SurfacePresent(g.surface)
	return .Presented
}

// --train with --export: the trained splats as a 3DGS .ply (SH degree 0);
// for a .spz, that .ply beside it converted by ospz.
export_trained :: proc(trained: []Train_Splat_32, dst: string) -> bool {
	lower := strings.to_lower(dst, context.temp_allocator)
	want_spz := strings.has_suffix(lower, ".spz")
	ply := dst
	if want_spz do ply = fmt.tprintf("%s.ply", strings.trim_suffix(strings.trim_suffix(dst, ".spz"), ".SPZ"))
	s64 := make([]cpu.Train_Splat, len(trained))
	defer delete(s64)
	for p, i in trained do s64[i] = train_splat_64(p)
	if err := cpu.write_train_ply(ply, s64); err != "" {
		fmt.eprintfln("export: %s: %s", ply, err)
		return false
	}
	fmt.printfln("export: %d trained splats -> %s", len(trained), os.get_absolute_path(ply, context.temp_allocator) or_else ply)
	if want_spz {
		n, serr := spz.ply_to_spz(ply, dst)
		if serr != "" {
			fmt.eprintfln("export: %s", serr)
			return false
		}
		fmt.printfln("export: %d points -> %s", n, os.get_absolute_path(dst, context.temp_allocator) or_else dst)
	}
	return true
}

// Writes what the viewer keeps of the source (cut, crop, keep, the live cut)
// to `dst`: a .ply copies the source's records (cpu.export_ply) and, for a
// .spz, ospz converts that .ply as its cli does; a .spz source is written
// as a .spz (spz.export_spz).
export_cut :: proc(src, dst: string, filter: cpu.Export_Filter) -> bool {
	lower := strings.to_lower(dst, context.temp_allocator)
	want_spz := strings.has_suffix(lower, ".spz")
	abs :: proc(p: string) -> string {return os.get_absolute_path(p, context.temp_allocator) or_else p}
	if !file_is_ply(src) {
		if !want_spz {
			fmt.eprintln("export: a .spz source exports as .spz")
			return false
		}
		fmt.printfln("export: reading %s again for every attribute...", src)
		t0 := time.tick_now()
		kept, total, err := spz.export_spz(src, dst, filter)
		if err != "" {
			fmt.eprintfln("export: %s", err)
			return false
		}
		fmt.printfln("export: %d of %d splats (%.1f%%) in %.1f s -> %s", kept, total, 100 * f64(kept) / f64(max(total, 1)), time.duration_seconds(time.tick_since(t0)), abs(dst))
		return true
	}
	ply := dst
	if want_spz do ply = fmt.tprintf("%s.ply", strings.trim_suffix(strings.trim_suffix(dst, ".spz"), ".SPZ"))
	fmt.printfln("export: reading %s again for the full records...", src)
	info, err := cpu.export_ply(src, ply, filter)
	if err != "" {
		fmt.eprintfln("export: %s", err)
		return false
	}
	fmt.printfln(
		"export: %d of %d records (%.1f%%), %.2f GB in %.1f s -> %s",
		info.kept, info.total, 100 * f64(info.kept) / f64(max(info.total, 1)), f64(info.bytes) / 1e9, info.seconds, abs(ply),
	)
	if want_spz {
		fmt.println("export: converting to .spz with ospz...")
		t0 := time.tick_now()
		n, serr := spz.ply_to_spz(ply, dst)
		if serr != "" {
			fmt.eprintfln("export: %s", serr)
			return false
		}
		fmt.printfln("export: %d points in %.1f s -> %s", n, time.duration_seconds(time.tick_since(t0)), abs(dst))
	}
	return true
}

// The format by the first bytes, not the name: "ply" or anything else (.spz).
file_is_ply :: proc(path: string) -> bool {
	f, err := os.open(path)
	if err != nil do return true // and the .ply loader says what is wrong
	defer os.close(f)
	head: [3]u8
	n, _ := os.read(f, head[:])
	return spz.is_ply(head[:n]) || n < 3
}
