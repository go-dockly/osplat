package main

// The command line: the flags, what they default to, and which go together.

import "core:fmt"
import "core:strconv"
import "core:strings"

import "cpu"
import "render"
import "train"
import "viewer"

Options :: struct {
	using view_opts: viewer.Options, // what is shown and how (viewer/viewer.odin)
	width, height: i32,
	vsync:         bool,
	check:         Check_Groups, // compare these GPU stages with their CPU references at start (checks.odin)
	verbose:       bool,   // every check's detail lines, and the set-up lines
	export:        string,   // --export: write the cut's records of the source to this .ply and quit
	sky:           string,   // --sky: the photos' folder; what floats before their open sky (train/sky.odin)
	colmap:        string,   // --colmap: a COLMAP text model of the photos (cpu/colmap.odin)
	photo_size:    int,      // --photo-size: the photos' long side for training (train/photos.odin)
	photo_lr:      f64,      // --photo-lr: every Adam rate of training on photos times this (default 1)
	photo_exposure: bool,    // --photo-exposure: per-photo gain and offset in training on photos
	photo_poses:   bool,     // --photo-poses: training corrects each photo's camera (cpu/pose.odin)
	photo_solid:   bool,     // --photo-solid: light stopped off a line of sight's surface has a price (cpu/blend.odin)
	photo_solid_price: f64,  // --photo-solid-price F; 0: cpu.SOLID_PRICE
	photo_sky:     bool,     // --photo-sky: training keeps the photos' open sky empty (train/sky.odin)
	photo_exposure_from: int, // --photo-exposure-from: after this many steps
	hold_out:      cpu.Hold_Out, // --hold-out, --hold-out-video: these photos, not every 8th
	photo_bake_sh: bool,     // --photo-bake-sh: the SH averaged over the training cameras, as base colour
	photo_sh:      bool,     // --photo-sh: judge with the .ply's view-dependent colour too
	photo_dump:    string,   // --photo-dump: write the worst, median and best photo here
	photo_renders: string,   // --photo-renders: write every held-out photo's render here, as Brush's eval draws
	from_points:   bool,     // --from-points: train from COLMAP's points3D.txt, densifying (cpu/brush.odin, cpu/mcmc.odin)
	max_splats:    int,      // --max-splats: the cap of --from-points (default cpu.BRUSH_MAX_SPLATS, or MCMC_MAX_SPLATS)
	max_splats_set: bool,    // given: kept as given; the default is lowered to what the device binds
	sh_degree:     int,      // --sh-degree: SH trained beside the colour and written with it (0059)
	recipe:        cpu.Recipe, // --recipe: how splats densify; --from-points: brush (default since 0066) or mcmc; a capture: mcmc
	recipe_set:    bool,
	tri_mend:      string,   // --tri-mend: a finished mesh of the scene, to close its holes
	tri_around:    int,      // --tri-around: with it, so many a photo from round what the photo shows
	tri_between:   int,      // --tri-between: with it, so many pictures a photo from cameras between the photos'
	tri_copy:      bool,     // --tri-copy: triangles trained on pictures of the splats they start from
	tri_samples:   int,      // --tri-samples: a pixel each way at the end of --recipe triangles; 0: 2
	min_scale:     f64,      // --min-scale-factor: Brush's 3D filter (0067); -1: Brush's 0.1
	bake:          bool,     // --bake: OUT_baked.ply too, the SH averaged into the base colour
	bake_repair:   int,      // --bake-repair: steps on the base colour after the SH bake (0068)
	all_photos:    bool,     // --all-photos: the held-out photos train too (0069)
	save_every:    int,      // --save-every: OUT.resume every N training steps (0: train.PHOTO_SCORE_EVERY)
	resume:        bool,     // --resume: go on from OUT.resume
	lod:           train.Lod_Options, // --lod-*: Brush's splat-count reduction after training (0075)
	mcmc_opacity_reg: f64,   // --mcmc-opacity-reg: -1 for cpu.MCMC_OPACITY_REG
	mcmc_noise_lr: f64,      // --mcmc-noise-lr: -1 for cpu.MCMC_NOISE_LR
	train:         int,      // --train: steps of repair against the capture before --keep (train.repair.odin); -1: none
	no_gui:        bool,           // --no-gui: keys and mouse only, in a build with the interface
	help:          bool,           // -h, --help: the usage, and exit 0
}

MCMC_MAX_SPLATS :: 3_000_000 // --recipe mcmc's cap (Brush's is cpu.BRUSH_MAX_SPLATS)

usage :: proc() {
	fmt.eprintln(`usage: osplat [flags] [cloud.ply | cloud.spz]
       osplat make VIDEO_OR_FOLDER   a drone video to a finished splat & a mesh for games, in one go (osplat make --help)
       osplat collector COMMAND      its first step alone: frames & cameras (osplat collector help)
  --size WxH     window size in points, default 1280x720
  --vsync        cap at the display's refresh (default: uncapped, to measure)
  --hidpi        render at the Retina resolution (default: one pixel per point)
  --no-gui       leave out the interface of a build with -define:GUI=true, for the frame times in the title;
                 --seconds, --sweep and --check leave it out by themselves (F1 hides it)
  --seconds S    quit after S seconds and print the frame-time summary
  --check [G,..] compare GPU stages with their CPU references, print one line each, then quit (keep
                 running with --seconds); groups: step, fit, sh and floor (the default), trainproj, train, lod,
                 tiles, view, all; colmap (with --colmap, needs no cloud); a failing check prints its details
                 and the exit code is 1
  --verbose      every check's detail lines, and the set-up lines --check leaves out
  --draw MODE    tiles (default), gaussians, points or none: what is drawn of the splats; mesh: --mesh's triangles
  --mesh OUT.glb  triangles that --recipe triangles wrote, loaded beside the splats for comparison: M switches between
                 the two. OUT.glb in place of FILE shows it alone
  --mesh-samples N  a pixel, 1 or 4 (default)
  --crisp        start in sandtable's crisp mode (opaque ellipses, depth tested)
  --footprint F  the viewer's splat size: sandtable (default: 3σ, 0.5 to 1024 px, as the game draws) or
                 brush (where alpha falls to 1/255, no cap: as Brush and training draw); --check view and
                 tiles check either
  --no-sh        draw the base colour only, as sandtable does; without it a file with SH is drawn with its
                 colour as each angle sees it (H switches; never in the game camera)
  --no-sort      skip the sort: soft splats blend in the wrong order, but the sort's cost shows by difference
  --camera KIND  orbit (default) or game: sandtable's orthographic game camera (V switches)
  --art WxH      the game camera's art target in art pixels, default 448x256
  --ss N         and its supersampling, default 2: the splats are drawn at 896x512
  --view X,Y,Z,AZ,H  the game camera's start: a sandtable level's "view" (target, azimuth, viewHeight)
  --turn DEG     the game camera turns DEG degrees a second by itself (sandtable's bench turns 6)
  --tour         a screen saver: the orbit camera flies round the scene by itself, on an oval round
                 the --cut (or the scene's bounds), its speed, distance, height and aim drifting
                 slowly so no lap is the same; a drag or the wheel takes over, and it goes on after
                 12 s untouched; T stops and starts it. Turns on --vsync
  --tour-lap S   seconds a lap, default 36
  --video OUT.mp4  write a film & quit: --film's, or a round of the tour. Needs ffmpeg. What --cut, --min-opacity,
                 --max-size, --below & --draw show is what is filmed
  --film FILE.json  the camera's views, one after the other, as the window makes & keeps them (NAME_film.json beside
                 the splat); without --video it is played, or gone on with in the interface
  --video-size WxH  pixels, both even; default the film's own, 1920x1080
  --video-fps N  frames a second, default the film's own, 30
  --steady-fps N with the interface: while something moves, detail gives way so that it keeps N frames a second, default
                 30; what stands still, & every film, has all of it. 0: always all of it
  --tour-radius M  fly M metres from the middle instead of round the cut: a drone's own radius shows a place best
  --cut "KIND,CX,CZ,A,B,ANGLE"  keep the splats inside this rect or ellipse on the ground (B in the game camera draws one and prints this)
  --export OUT     with --cut, --crop, --min-opacity, --max-size, --below, --attached or --keep: write what they keep to OUT.ply (the source's records byte for byte) or OUT.spz (and OUT.ply beside it) and quit
  --crop "X,Z;X,Z;X,Z..."  keep the splats whose footprint is inside this polygon
  --min-opacity O  drop the floaters: splats fainter than O (0 to 1); 0.05 for sandtable
  --max-size M   drop splats longer than M metres: the blobs that stand in for sky; 2 for sandtable
  --below Y      drop splats higher than Y metres (y, from where the scene's origin is): the sky over a roof
  --attached M   then drop what hangs free in the air: keep the largest piece, over gaps under M metres;
                 0.75 for a house and garden
  --sky DIR      find what floats where the photos show open sky; DIR is the folder of the videos. Lit up in
                 the window to be deleted (Backspace) & saved (X); with --export, left out. Then also:
                 osplat sky DIR   only find the sky in the photos (recon/undistorted/sky, a grey picture each,
                                  that can be painted over) and make a sheet to look at; --again: anew
  --photos DIR   W in the window, then a click: which photos show that spot, how straight & from how many
                 places, & a sheet of it cut out of them (recon/undistorted/spot.jpg): was a wall with holes
                 filmed too little? DIR as for --sky, which brings it along
  --keep F       then keep the share F (0..1] that shows most: opacity times footprint
  --train N      repair what --keep left: N steps against renders of the capture before --keep
                 from 96 views (every 8th held out to judge it), then open the viewer on the
                 trained splats; with --export, write them (a 3DGS .ply, or .spz) and quit;
                 with --colmap, train on the photos instead (needs --export; see --colmap)
  --colmap DIR   the photos' COLMAP model (text, pinhole: the collector's recon/undistorted, or its
                 sparse/0); with --check, check that our cameras see its points where COLMAP did;
                 with --train 0, judge the cloud against the held-out photos (every 8th by name);
                 with --train N, train N steps on the rest: every splat draws, those inside --cut
                 train (the rest frozen), and --export writes the cut's (train/photos_train.odin)
  --photo-size N the photos' long side for training, default 1920 (Brush's --max-resolution)
  --photo-lr X   training on photos: every Adam rate (the position's whole schedule too) times X, default 1
  --photo-bake-sh  with --colmap: each splat's base colour becomes its SH colour (the .ply's) averaged
                 over the training photos' cameras that see it, before judging or training
  --photo-exposure  training on photos: each photo's gain and offset per channel, fitted every step;
                 the splats carry the photos' mean brightness, not each photo's own
  --photo-poses  training on photos: each photo's camera is corrected a little while the splats train;
                 COLMAP's are good to about a pixel, & that pixel blurs tiles & bricks
  --photo-solid  training on photos, an experiment: light stopped off a wall's surface has a price, to make
                 walls & roofs solid. On a real house it made the holes in seldom-photographed walls worse
  --photo-solid-price F  how much light stopped off the surface costs (default 0.05): more is more solid,
                 & finer things suffer
  --photo-sky    no splats where the photos show open sky (found as by osplat sky): haze over a roof is
                 often sky that training has built out of splats
  --photo-exposure-from N  only after N steps, once the render has the photos' brightness; default 0:
                 on a test flight it made no difference
  --hold-out FILE  the photos named in FILE, one a line, are never trained on and judge the result,
                 instead of every 8th by name
  --hold-out-video NAME  a whole pass, such as DJI_0004: how the splat looks from where nobody flew.
                 To compare settings; a model to keep trains on every pass
  --photo-sh     with --train 0: also judge with the .ply's view-dependent colour (SH 1 to 3)
  --photo-dump DIR  with --train 0: write the worst, median and best photo, render beside photo
  --photo-renders DIR  with --train 0: write every held-out photo's render (and with --photo-sh its SH
                 render, NAME_sh.png) from the .ply's f32 fields on black, as Brush's eval draws,
                 to set beside Brush's eval renders
  --from-points  with --colmap and --train N, no cloud: start from COLMAP's points3D.txt and densify
                 (--recipe) up to --max-splats; the whole scene trains, --export writes it all
                 (cut it afterwards: --cut ... --export with the trained file)
  --max-splats N --from-points' cap, default 10000000 (Brush's; 3000000 with --recipe mcmc), lowered to
                 what the device binds in one buffer (64 bytes a splat, 180 with --sh-degree)
  --recipe NAME  --from-points: brush (Brush's, the default since 0066: rates, start, noise,
                 refine, background, Adam-mini for the SH; docs/training.md) or mcmc
                 (gsplat's 3DGS-MCMC, 0052). With a capture instead: mcmc, the splats the photos
                 do not need fade and move to where they are needed; the whole capture trains, its
                 count kept unless --max-splats is more
                 Or triangles: no splats but a mesh of coloured triangles, soft at first and opaque at
                 the end, for an engine to draw as it is (docs/triangles.md). They start from a trained
                 SCENE.ply, the better way, or with --from-points from COLMAP's points. --export takes
                 OUT.glb or OUT.ply (a mesh), --max-splats is the most triangles (default 3000000), and
                 --photo-renders DIR writes the held-out photos beside what an engine draws
  --tri-copy     --recipe triangles, from SCENE.ply: train on the splats as the photos' cameras see them, not on the
                 photos. For what shone in the sun: a triangle has one colour, & photos that disagree make shards of
                 it. Base colour only is read: of a scene with SH take the baked file. No --photo-exposure
  --tri-between N  with --tri-copy: & on N more pictures a photo, of the splats from between it & a neighbour &
                 a little further back. For views the photos do not have. Twice the pictures want twice the steps
  --tri-around N  the same from round what each photo shows: beside it, higher, further away, where one who looks at
                 the model stands. The better of the two
  --tri-mend IN.glb  with --tri-copy: no training, only close the holes of a mesh made of this SCENE.ply before:
                 where one sees through it & the splats have a surface. Minutes, where a training takes an hour
  --tri-samples N  --recipe triangles: N x N samples a pixel by the end of the run, 1, 2 (default) or 4: as the
                 engine's anti-aliasing. 4 costs memory & time (16 samples a pixel)
  --min-scale-factor X  --recipe brush: the Mip-Splatting 3D filter, each splat's axes floored at
                 sqrt(X) px of the nearest training camera; default 0.1 (Brush's), 0: off
  --all-photos   with --colmap --train: the held-out photos train too, for a mission's final file
                 (their scores are then training scores)
  --save-every N  training on photos: every N steps (default 5000, with the scores) write OUT.resume,
                 the whole training state, so a run that breaks off can go on (--resume); removed at the end
  --resume       go on from OUT.resume: the same command line as the run that wrote it, plus --resume;
                 the steps already trained are not trained again (train/resume.odin)
  --bake         with --sh-degree: also write OUT_baked.ply, the SH averaged into the base colour over the
                 training cameras, for sandtable, which draws no SH
  --bake-repair N  --bake, then N more steps on the base colour and opacity
                 alone against the photos (geometry frozen), to win back what the bake loses
  --lod-levels N   with --from-points --recipe brush: after training, N times cut the splats by Brush's
                 sensitivity score (lod.rs: log det of Σ J Jᵀ over the training photos, J the L1 loss's
                 gradient of position and log scale) and repair, as Brush's --lod-levels (0075); each level
                 before its cut is written to OUT_lodK.ply; OUT is the last
  --lod-keep F     the share kept a level, default 0.5 (Brush's --lod-decimation-keep 50)
  --lod-splats N   instead: one cut straight to N splats (the game's count), held at N through the repair
  --lod-refine-steps N  repair steps a level, default 5000 (Brush's); growth off, refine on, as Brush
  --lod-score S    sensitivity (default, Brush's) or footprint (--keep's opacity x footprint): the cut's score
  --sh-degree N  with --colmap --train: SH up to degree N (1 to 3) trained beside the colour (one degree
                 more every 1,000 steps) and written with it (f_rest); a capture's own SH is where it starts
  --mcmc-opacity-reg X  the mcmc recipe's opacity regulariser, default 0.01 (0: none)
  --mcmc-noise-lr X     the mcmc recipe's position noise, default 5e5 (0: none)
  --raster NAME  the tile raster: b256s4 (default), b128s4, b64s4, b256s8, b128s8, b64s8, b256all, b128all, b64all
  --bin MODE     folded (default: the project pass stored each splat's tiles) or count (binning works them out)
  --sweep S      tiles mode: time every raster variant, then the other binning, S seconds each, print a table and quit
  --stats        tiles mode: at the end, count the entries the raster loaded and walked and the fragments it blended
                 in the last frame, and divide the run's raster time by them (with --sweep: for every variant)`)
}

// "1280x720"
@(private = "file")
parse_size :: proc(v: string) -> (w, h: int, ok: bool) {
	parts := strings.split(v, "x", context.temp_allocator)
	if len(parts) != 2 do return
	w = strconv.parse_int(parts[0]) or_return
	h = strconv.parse_int(parts[1]) or_return
	return w, h, w > 0 && h > 0
}

parse_options :: proc(args: []string) -> (o: Options, ok: bool) {
	o = {width = 1280, height = 720, art = cpu.DEFAULT_ART, ss = cpu.DEFAULT_SS, keep = 1, bin = .Folded, train = -1, steady_fps = cpu.STEADY_FPS}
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
		case "--no-gui":
			o.no_gui = true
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
		case "--no-sh":
			o.no_sh = true
		case "--no-sort":
			o.no_sort = true
		case "--draw":
			v := next(args, &i) or_return
			switch v {
			case "tiles":     o.draw = .Tiles
			case "gaussians": o.draw = .Gaussians
			case "points":    o.draw = .Points
			case "mesh":      o.draw = .Mesh
			case "none":      o.draw = .None
			case:             return o, false
			}
		case "--mesh":
			o.mesh = next(args, &i) or_return
		case "--mesh-samples":
			v := next(args, &i) or_return
			o.mesh_samples = strconv.parse_int(v) or_return
			if o.mesh_samples != 1 && o.mesh_samples != 4 do return o, false // what every WebGPU device has
		case "--size":
			v := next(args, &i) or_return
			w, h := parse_size(v) or_return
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
			o.view = render.Stored_View{target = {f[0], f[1], f[2]}, azimuth = f[3], view_height = f[4]}
		case "--turn":
			v := next(args, &i) or_return
			o.turn = strconv.parse_f32(v) or_return
		case "--tour":
			o.tour = true
		case "--tour-lap":
			v := next(args, &i) or_return
			o.tour_lap = strconv.parse_f32(v) or_return
			if o.tour_lap < 5 do return o, false
		case "--tour-radius":
			v := next(args, &i) or_return
			o.tour_radius = strconv.parse_f32(v) or_return
			if !(o.tour_radius > 0) do return o, false
		case "--film":
			o.film = next(args, &i) or_return
		case "--video":
			o.video = next(args, &i) or_return
		case "--video-size":
			v := next(args, &i) or_return
			w, h := parse_size(v) or_return
			// even, as video wants it
			if w < 16 || h < 16 || w > 8192 || h > 8192 || w % 2 != 0 || h % 2 != 0 do return o, false
			o.video_size = {w, h}
		case "--steady-fps":
			v := next(args, &i) or_return
			o.steady_fps = strconv.parse_f32(v) or_return
			if !(o.steady_fps >= 0 && o.steady_fps <= 240) do return o, false
		case "--video-fps":
			v := next(args, &i) or_return
			o.video_fps = strconv.parse_int(v) or_return
			if o.video_fps < 1 || o.video_fps > 240 do return o, false
		case "--raster":
			v := next(args, &i) or_return
			o.raster = render.raster_variant_by_name(v) or_return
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
			if o.sweep <= viewer.SWEEP_SETTLE do return o, false
		case "--cut":
			v := next(args, &i) or_return
			o.cut = cpu.parse_cut(v) or_return
		case "--export":
			o.export = next(args, &i) or_return
			lower := strings.to_lower(o.export, context.temp_allocator)
			if !strings.has_suffix(lower, ".ply") && !strings.has_suffix(lower, ".spz") && !strings.has_suffix(lower, ".glb") do return o, false
		case "--crop":
			v := next(args, &i) or_return
			o.crop = cpu.parse_footprint(v) or_return
		case "--keep":
			v := next(args, &i) or_return
			o.keep = strconv.parse_f32(v) or_return
			if !(o.keep > 0 && o.keep <= 1) do return o, false
		case "--min-opacity":
			v := next(args, &i) or_return
			o.clean.min_opacity = strconv.parse_f32(v) or_return
			if !(o.clean.min_opacity >= 0 && o.clean.min_opacity < 1) do return o, false
		case "--max-size":
			v := next(args, &i) or_return
			o.clean.max_size = strconv.parse_f32(v) or_return
			if !(o.clean.max_size > 0) do return o, false
		case "--attached":
			v := next(args, &i) or_return
			o.clean.attached = strconv.parse_f32(v) or_return
			if !(o.clean.attached > 0) do return o, false
		case "--below":
			v := next(args, &i) or_return
			o.clean.below = strconv.parse_f32(v) or_return
			o.clean.capped = true
		case "--sky":
			o.sky = next(args, &i) or_return
		case "--photos":
			o.photos = next(args, &i) or_return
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
		case "--photo-poses":
			o.photo_poses = true
		case "--photo-solid":
			o.photo_solid = true
		case "--photo-solid-price":
			v := next(args, &i) or_return
			o.photo_solid_price = strconv.parse_f64(v) or_return
			if !(o.photo_solid_price > 0) do return o, false
		case "--photo-sky":
			o.photo_sky = true
		case "--photo-exposure-from":
			v := next(args, &i) or_return
			o.photo_exposure_from = strconv.parse_int(v) or_return
			if o.photo_exposure_from < 0 do return o, false
		case "--hold-out":
			o.hold_out.file = next(args, &i) or_return
		case "--hold-out-video":
			o.hold_out.video = next(args, &i) or_return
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
			case "triangles": o.recipe = .Triangles
			case: return o, false
			}
			o.recipe_set = true
		case "--tri-copy":
			o.tri_copy = true
		case "--tri-mend":
			o.tri_mend = next(args, &i) or_return
		case "--tri-around":
			v := next(args, &i) or_return
			o.tri_around = strconv.parse_int(v) or_return
			if o.tri_around < 0 || o.tri_around > 8 do return o, false
		case "--tri-between":
			v := next(args, &i) or_return
			o.tri_between = strconv.parse_int(v) or_return
			if o.tri_between < 0 || o.tri_between > 8 do return o, false
		case "--tri-samples":
			v := next(args, &i) or_return
			o.tri_samples = strconv.parse_int(v) or_return
			if o.tri_samples != 1 && o.tri_samples != 2 && o.tri_samples != 4 do return o, false
		case "--all-photos":
			o.all_photos = true
		case "--resume":
			o.resume = true
		case "--save-every":
			v := next(args, &i) or_return
			o.save_every = strconv.parse_int(v) or_return
			if o.save_every < 1 do return o, false
		case "--bake":
			o.bake = true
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
			o.max_splats_set = true
		case "--photo-lr":
			v := next(args, &i) or_return
			o.photo_lr = strconv.parse_f64(v) or_return
			if !(o.photo_lr > 0) do return o, false
		case "--train":
			v := next(args, &i) or_return
			o.train = strconv.parse_int(v) or_return
			if o.train < 0 do return o, false
		case "-h", "--help":
			o.help = true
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

// --colmap --train N: training on the photos keeps every splat (the cut
// says which train) and must write what it trained
is_photo_training :: proc(o: Options) -> bool {
	return o.colmap != "" && o.train > 0 && o.check == {}
}

// --recipe triangles: what it needs, and what of the splats' it has not.
resolve_triangles :: proc(o: ^Options) -> bool {
	if !is_photo_training(o^) || o.from_points == (o.path != "") {
		fmt.eprintln("triangles: --recipe triangles goes with --colmap DIR, --train N and a trained SCENE.ply to start from, or --from-points")
		return false
	}
	if o.path != "" && !strings.has_suffix(strings.to_lower(o.path, context.temp_allocator), ".ply") {
		fmt.eprintfln("triangles: they start from a .ply of splats, not %s", o.path)
		return false
	}
	if o.path != "" && (o.keep < 1 || o.crop != nil || cpu.clean_active(o.clean)) {
		fmt.eprintln("triangles: --keep, --crop, --min-opacity, --max-size, --below and --attached do not go with --recipe triangles: write the cleaned scene first (--export), then start from that")
		return false
	}
	if o.tri_mend != "" && (!o.tri_copy || !strings.has_suffix(strings.to_lower(o.tri_mend, context.temp_allocator), ".glb") || o.tri_mend == o.export) {
		fmt.eprintln("triangles: --tri-mend IN.glb goes with --tri-copy & the SCENE.ply it was made of, and --export to another file")
		return false
	}
	if o.path == o.export {
		fmt.eprintln("triangles: --export would write over the scene they start from")
		return false
	}
	if lower := strings.to_lower(o.export, context.temp_allocator); !strings.has_suffix(lower, ".glb") && !strings.has_suffix(lower, ".ply") {
		fmt.eprintln("triangles: --recipe triangles writes a mesh: --export OUT.glb (or OUT.ply)")
		return false
	}
	if o.sh_degree > 0 || o.bake || o.bake_repair > 0 || o.lod.levels > 0 || o.lod.splats > 0 || o.resume || o.save_every > 0 || o.min_scale >= 0 || o.photo_lr > 0 || o.photo_exposure_from > 0 || o.photo_poses || o.photo_solid || o.photo_bake_sh || o.cut.kind != .None {
		fmt.eprintln("triangles: not with --recipe triangles (yet): --sh-degree, --bake, --lod-*, --resume, --save-every, --min-scale-factor, --photo-lr, --photo-exposure-from, --photo-poses, --photo-solid, --cut")
		return false
	}
	if (o.tri_between > 0 || o.tri_around > 0) && !o.tri_copy {
		fmt.eprintln("triangles: --tri-between N & --tri-around N draw the splats from where no photo was taken: they go with --tri-copy")
		return false
	}
	if o.tri_copy && (o.path == "" || o.photo_exposure) {
		fmt.eprintln("triangles: --tri-copy trains on pictures of the splats they start from: it needs a SCENE.ply, and has no exposure to fit (no --photo-exposure)")
		return false
	}
	if o.tri_samples == 0 do o.tri_samples = 2
	return true
}

// The flags that only go with others, refused with a line saying which, and
// the defaults that depend on other flags; false if the flags cannot run.
resolve_options :: proc(o: ^Options) -> bool {
	if o.tri_mend != "" && o.train <= 0 do o.train = 1 // it is not trained, but looked at as at the end of a training
	photo_training := is_photo_training(o^)
	if strings.has_suffix(strings.to_lower(o.path, context.temp_allocator), ".glb") && o.mesh == "" && !(o.recipe_set && o.recipe == .Triangles) {
		o.mesh, o.path = o.path, ""
	}
	if o.mesh == "" && (o.draw == .Mesh || o.mesh_samples > 0) {
		fmt.eprintln("mesh: --draw mesh and --mesh-samples go with a mesh: OUT.glb, or SCENE.ply --mesh OUT.glb")
		return false
	}
	if o.mesh != "" {
		if o.train >= 0 || o.export != "" || o.check != {} || o.colmap != "" {
			fmt.eprintln("mesh: a .glb is only looked at: not with --train, --export, --colmap or --check")
			return false
		}
		if o.path == "" {
			if o.cut.kind != .None || o.crop != nil || cpu.clean_active(o.clean) || o.keep < 1 || o.sky != "" || o.photos != "" || o.sweep > 0 || o.stats || (o.draw != .Tiles && o.draw != .Mesh) {
				fmt.eprintln("mesh: with a .glb alone there are no splats to cut, clean, sweep or draw: give SCENE.ply --mesh OUT.glb")
				return false
			}
			o.draw = .Mesh
		}
		if o.mesh_samples == 0 do o.mesh_samples = 4
	}
	if (o.tour_lap > 0 || o.tour_radius > 0) && !o.tour && (o.video == "" || o.film != "") {
		fmt.eprintln("tour: --tour-lap and --tour-radius go with --tour, or with --video for a round of it")
		return false
	}
	if o.tour {
		if o.camera == .Game {
			fmt.eprintln("tour: --tour flies the orbit camera, not --camera game")
			return false
		}
		if o.seconds == 0 do o.vsync = true // a screen saver: no tearing, no fan at full tilt; timed, as fast as it goes
	}
	if o.film != "" || o.video != "" {
		if o.path == "" && o.mesh == "" || o.train >= 0 || o.export != "" || o.check != {} || o.sweep > 0 {
			fmt.eprintln("film: --film and --video go with a finished splat or mesh to look at: not with --train, --export or --check")
			return false
		}
		if o.camera == .Game || o.tour || o.video != "" && o.seconds > 0 {
			fmt.eprintln("film: a film flies the orbit camera by itself: not with --camera game or --tour, and --video not with --seconds")
			return false
		}
		if o.video != "" && !strings.has_suffix(strings.to_lower(o.video, context.temp_allocator), ".mp4") {
			fmt.eprintln("film: --video writes OUT.mp4")
			return false
		}
	}
	if (o.video_size != {} || o.video_fps > 0) && o.video == "" {
		fmt.eprintln("film: --video-size and --video-fps go with --video OUT.mp4")
		return false
	}
	if o.video != "" do o.no_gui = true
	o.gui = viewer.GUI && !o.no_gui && o.check == {} && o.train < 0 && o.seconds == 0 && o.sweep == 0
	if o.gui do o.vsync = true // as many frames as are seen
	if o.all_photos && !photo_training {
		fmt.eprintln("photos: --all-photos goes with --colmap DIR and --train N")
		return false
	}
	if o.hold_out != {} && (o.colmap == "" || o.train < 0 || o.check != {}) {
		fmt.eprintln("photos: --hold-out and --hold-out-video go with --colmap DIR and --train N")
		return false
	}
	if o.hold_out != {} && o.all_photos {
		fmt.eprintln("photos: --all-photos trains on every photo: not with --hold-out or --hold-out-video")
		return false
	}
	if o.photo_sky && (o.colmap == "" || o.train <= 0 || o.check != {}) {
		fmt.eprintln("photos: --photo-sky goes with --colmap DIR and --train N; --sky DIR clears the sky of a finished file")
		return false
	}
	if o.photo_solid_price > 0 && !o.photo_solid {
		fmt.eprintln("photos: --photo-solid-price goes with --photo-solid")
		return false
	}
	if o.photo_solid && (o.colmap == "" || o.train <= 0 || o.check != {}) {
		fmt.eprintln("photos: --photo-solid goes with --colmap DIR and --train N")
		return false
	}
	if o.photo_poses && (o.colmap == "" || o.train <= 0 || o.check != {}) {
		fmt.eprintln("photos: --photo-poses goes with --colmap DIR and --train N")
		return false
	}
	if o.photo_exposure_from > 0 && (!o.photo_exposure || o.photo_exposure_from >= o.train) {
		fmt.eprintln("photos: --photo-exposure-from N goes with --photo-exposure, with N under --train's steps")
		return false
	}
	triangles := o.recipe_set && o.recipe == .Triangles
	if !triangles && (o.tri_samples > 0 || o.tri_copy || o.tri_mend != "" || o.tri_between > 0 || o.tri_around > 0 || strings.has_suffix(strings.to_lower(o.export, context.temp_allocator), ".glb")) {
		fmt.eprintln("photos: --tri-samples, --tri-copy, --tri-mend, --tri-between, --tri-around and --export OUT.glb go with --recipe triangles")
		return false
	}
	if triangles do return resolve_triangles(o)
	if o.lod.splats > 0 && o.lod.levels == 0 do o.lod.levels = 1
	if o.lod.levels > 0 {
		if !photo_training || !o.from_points || (o.recipe_set && o.recipe != .Brush) { // brush is the default (0066, below)
			fmt.eprintln("photos: --lod-levels and --lod-splats cut what Brush's recipe trained: they go with --colmap DIR --from-points --recipe brush --train N")
			return false
		}
		if o.lod.splats > 0 && o.lod.levels != 1 {
			fmt.eprintln("photos: --lod-splats makes one cut: give it without --lod-levels, or --lod-levels 1")
			return false
		}
		if o.lod.keep == 0 do o.lod.keep = 0.5
		if o.lod.refine_steps == 0 && !o.lod.refine_set do o.lod.refine_steps = 5000
	}
	if (o.resume || o.save_every > 0) && (!photo_training || o.train <= 0) {
		fmt.eprintln("photos: --resume and --save-every go with training on photos: --colmap DIR, --train N and --export OUT")
		return false
	}
	if (o.bake || o.bake_repair > 0) && (!photo_training || o.sh_degree == 0) {
		fmt.eprintln("photos: --bake and --bake-repair write the SH baked into the base colour: they go with --colmap DIR, --train N and --sh-degree N")
		return false
	}
	if o.from_points {
		if !photo_training || o.path != "" {
			fmt.eprintln("photos: --from-points trains from COLMAP's points: it goes with --colmap DIR and --train N, and no cloud file")
			return false
		}
		if o.cut.kind != .None || o.photo_bake_sh {
			fmt.eprintln("photos: --from-points trains the whole scene: no --cut (cut the trained file afterwards) or --photo-bake-sh")
			return false
		}
		if !o.recipe_set do o.recipe = .Brush // 0066: Brush's recipe is the default
		if o.max_splats == 0 do o.max_splats = cpu.BRUSH_MAX_SPLATS if o.recipe == .Brush else MCMC_MAX_SPLATS
		if o.min_scale >= 0 && o.recipe != .Brush {
			fmt.eprintln("photos: --min-scale-factor is --recipe brush's 3D filter")
			return false
		}
		if o.min_scale < 0 do o.min_scale = cpu.BRUSH_MIN_SCALE_FACTOR
	} else if o.min_scale >= 0 {
		fmt.eprintln("photos: --min-scale-factor is --from-points' (--recipe brush)")
		return false
	} else if o.recipe_set {
		if !photo_training || o.path == "" {
			fmt.eprintln("photos: --recipe goes with training on photos: --colmap DIR --train N, with --from-points or a capture")
			return false
		}
		if o.recipe == .Brush {
			fmt.eprintln("photos: Brush's recipe starts from COLMAP's points (--from-points); a capture trains on with --recipe mcmc, or without --recipe (no splat moved or added)")
			return false
		}
		if o.cut.kind != .None {
			fmt.eprintln("photos: --recipe mcmc trains the whole capture: no --cut (cut the trained file afterwards)")
			return false
		}
	} else if o.max_splats > 0 {
		fmt.eprintln("photos: --max-splats is the cap of --from-points or --recipe mcmc")
		return false
	}
	if photo_training {
		if o.keep < 1 || o.crop != nil || cpu.clean_active(o.clean) {
			fmt.eprintln("photos: --keep, --crop, --min-opacity, --max-size, --below and --attached do not go with training on photos: --cut says which splats train, and every splat draws")
			return false
		}
		if o.export == "" {
			fmt.eprintln("photos: training on photos needs --export OUT.ply (or .spz): the cut's trained splats are written there")
			return false
		}
		if o.photo_sh || o.photo_dump != "" || o.photo_renders != "" {
			fmt.eprintln("photos: --photo-sh, --photo-dump and --photo-renders go with --train 0")
			return false
		}
	} else if o.photo_bake_sh && o.colmap == "" {
		fmt.eprintln("photos: --photo-bake-sh goes with --colmap")
		return false
	} else if o.photo_exposure || o.photo_lr > 0 {
		fmt.eprintln("photos: --photo-exposure and --photo-lr go with --colmap and --train N")
		return false
	}
	return true
}
