package main

// --check's groups and its output. A check prints its detail lines through
// check.line and, if it has one, a short summary through check.headline;
// check.done then prints the summary (or "ok") when the check passed, and
// every detail line when it failed or with --verbose. At the end
// check_summary prints one line and the exit code says whether all passed.

import "core:fmt"
import "core:os"
import "core:strings"

import "check"
import "cpu"
import "../owgpu/gpu"
import "render"
import "train"
import "viewer"

Check_Group :: enum {
	View,      // project pass (orbit, inside, ortho, game margin, cut, whole), depth sort, reproject
	Tiles,     // the tile raster, every variant, and its counts (orbit, inside, game)
	Train,     // training's blend on the tiles' frames (runs the tiles too)
	Trainproj, // training's projection and its backward
	Step,      // a whole training step against cpu.train_step, timed per pass
	Fit,       // the loss and Adam against the CPU's, and a short fit whose loss must fall
	Sh,        // the SH trained beside the colour (0059) against cpu/sh_train.odin
	Floor,     // 0067: the projection and its backward through Brush's 3D filter (a floor per splat)
	Lod,       // 0075: Brush's sensitivity score (H = Σ J Jᵀ, log det) against cpu/lod.odin
	Tri,       // triangles (--recipe triangles): a step against cpu/tri.odin
	Colmap,    // --colmap's photos: COLMAP's points through our view and projection, against where COLMAP saw them (CPU only)
}
Check_Groups :: bit_set[Check_Group]

CHECK_GROUP_NAMES := [Check_Group]string {
	.View      = "view",
	.Tiles     = "tiles",
	.Train     = "train",
	.Trainproj = "trainproj",
	.Step      = "step",
	.Fit       = "fit",
	.Sh        = "sh",
	.Floor     = "floor",
	.Lod       = "lod",
	.Tri       = "tri",
	.Colmap    = "colmap",
}

// What a bare --check runs: the training step end to end and the fit (loss,
// Adam, the loss falling), the stages the work is on. The others are named to
// find which stage a failing step breaks, or after a change to the viewer's
// shaders.
CHECK_DEFAULT :: Check_Groups{.Step, .Fit, .Sh, .Floor}

// What "all" runs: every group that needs no more than the capture. colmap
// needs --colmap, and joins any --check when that is given.
CHECK_ALL :: ~Check_Groups{} - {.Colmap}

// "step,train", or "all"; false if any name is not a group
parse_check_groups :: proc(s: string) -> (groups: Check_Groups, ok: bool) {
	if s == "" do return {}, false
	for name in strings.split(s, ",", context.temp_allocator) {
		if name == "all" {
			groups += CHECK_ALL
			continue
		}
		found := false
		for g in Check_Group do if CHECK_GROUP_NAMES[g] == name {
			groups += {g}
			found = true
		}
		if !found do return {}, false
	}
	return groups, true
}

// One line for the whole run; true if every check passed.
check_summary :: proc(groups: Check_Groups) -> bool {
	names := make([dynamic]string, context.temp_allocator)
	for g in Check_Group do if g in groups do append(&names, CHECK_GROUP_NAMES[g])
	return check.summary(strings.join(names[:], ", ", context.temp_allocator))
}

// --check with a cloud: each group asked for, GPU against CPU, on cameras
// framed round the cloud; true if all passed.
run_checks :: proc(g: ^gpu.Device, vw: ^viewer.Viewer, src: Source, opts: Options) -> bool {
	art_px := viewer.art_px_of(opts)
	C := opts.check
	check.begin()
	cams, names := render.check_cameras(src.info.center, src.info.extent, {f32(g.config.width), f32(g.config.height)})
	// The game camera, zoomed in to about sandtable's zoom-in end so the
	// margin has splats to keep, and a frame of it between re-sorts
	// (turned 2°, panned).
	gc := cpu.game_frame(src.info.center, src.info.extent)
	gc.view_height *= 0.3
	win := [2]f32{f32(g.config.width), f32(g.config.height)}
	at := cpu.game_camera(gc, art_px, win, src.info.extent)
	moved := gc
	cpu.game_turn(&moved, 2)
	cpu.game_pan(&moved, 30, -15, win.y)
	half := cpu.game_half_size(gc, art_px, win)
	assert(!cpu.game_needs_sort(cpu.game_sorted_now(gc, half), moved, half), "the check's second camera must not need a re-sort")
	now := cpu.game_camera(moved, art_px, win, src.info.extent)

	if .View in C {
		check.done("view projection orbit, inside, ortho", render.project_check(g, &vw.project, src.cloud, cams[:], names[:]))
		if src.sh != nil && vw.splats.sh_degree > 0 do check.done("view SH orbit, inside", render.project_check(g, &vw.project, src.cloud, cams[:2], names[:2], src.sh))
		// orbit: every splat visible; inside: a fraction, so blocks past the count are exercised
		if vw.sorter.scatter != nil do for c, ci in cams[:2] {
			check.done(fmt.tprintf("view sort %s", names[ci]), render.sort_check(g, &vw.project, &vw.sorter, c))
		}
	}
	// the tiles at the window's size, for the orbit and the inside view;
	// training's blend on each frame just drawn, inside with a lower
	// clamp, which the synthetic scene's opacities do not reach at 0.999
	if C & {.Tiles, .Train} != {} && vw.sorter.scatter != nil {
		if !render.tiles_ensure(g, &vw.tiles, &vw.project, vw.sorter.out_vals, g.config.width, g.config.height, vw.want_variants, vw.want_stats) do os.exit(1)
		render.tiles_choose(&vw.tiles, opts.raster, opts.bin)
		for c, ci in cams[:2] {
			cc := c
			cc.screen = {f32(g.config.width), f32(g.config.height)}
			check.done(fmt.tprintf("tiles %s", names[ci]), render.tiles_check(g, &vw.project, &vw.sorter, &vw.tiles, cc))
			if .Train in C do check.done(fmt.tprintf("train %s", names[ci]), train.blend_check(g, &vw.project, &vw.sorter, &vw.tiles, names[ci], f32(cpu.ALPHA_MAX_TRAIN) if ci == 0 else 0.9))
		}
	}
	if .View in C {
		check.done("view projection game", render.project_check(g, &vw.project, src.cloud, {at}, {"game"}))
	}
	// training's projection and its backward, splat by splat
	if .Trainproj in C {
		check.done("trainproj orbit, inside, ortho, game", train.project_check(g, src.cloud, {cams[0], cams[1], cams[2], at}, {names[0], names[1], names[2], "game"}))
	}
	if .Floor in C {
		check.done("floor orbit, inside, game", train.project_check(g, src.cloud, {cams[0], cams[1], at}, {names[0], names[1], "game"}, floors = true))
	}
	// a whole training step on the GPU against cpu.train_step: the orbit and
	// inside views at the window's size (inside with the lower clamp, as
	// check train), the game camera at the art size
	if .Step in C {
		step_cams := [3]cpu.Project_Camera{cams[0], cams[1], at}
		for &c in step_cams[:2] do c.screen = {f32(g.config.width), f32(g.config.height)}
		step_names := [3]string{names[0], names[1], "game"}
		for c, ci in step_cams {
			check.done(fmt.tprintf("step %s", step_names[ci]), train.step_check(g, src.cloud, c, step_names[ci], 0.9 if ci == 1 else f32(cpu.ALPHA_MAX_TRAIN)))
		}
	}
	// the loss, Adam and a short fit, at half the window's size
	if .Fit in C {
		fit_cams, fit_names := render.check_cameras(src.info.center, src.info.extent, {f32(g.config.width / 2), f32(g.config.height / 2)})
		check.done("fit", train.fit_check(g, src.cloud, fit_cams[:], fit_names[:], src.info.extent))
	}
	if .Lod in C {
		check.done("lod", train.lod_check(g, src.cloud, src.info.center, src.info.extent, {f32(g.config.width / 2), f32(g.config.height / 2)}))
	}
	if .Tri in C {
		tri_cams, tri_names := render.check_cameras(src.info.center, src.info.extent, {f32(g.config.width / 2), f32(g.config.height / 2)})
		check.done("tri", train.tri_check(g, src.cloud, tri_cams[:], tri_names[:]))
	}
	if .Sh in C {
		sh_cams, _ := render.check_cameras(src.info.center, src.info.extent, {f32(g.config.width / 2), f32(g.config.height / 2)})
		check.done("sh", train.sh_check(g, src.cloud, sh_cams[1])) // inside: many culled
	}
	if .View in C {
		// the cut, live in the project pass: an ellipse round the middle
		cut_cam := at
		cut_cam.cut = {
			kind = .Ellipse, centre = {src.info.center.x, src.info.center.z}, half = {src.info.extent * 0.2, src.info.extent * 0.12}, angle = 30,
			heights = true, bottom = src.info.center.y - 0.08 * src.info.extent, top = src.info.center.y + 0.08 * src.info.extent,
		}
		whole_cam := cut_cam
		whole_cam.cut.contain = true
		check.done("view projection cut, whole", render.project_check(g, &vw.project, src.cloud, {cut_cam, whole_cam}, {"cut", "whole"}))
		// the floaters hidden live, by each limit alone: the median splat's
		faint_cam, large_cam, high_cam := cams[0], cams[0], cams[0]
		high_cam.clean = {below = src.info.center.y, capped = true}
		faint_cam.clean.min_opacity, large_cam.clean.max_size = cpu.clean_medians(src.cloud)
		// what a click selected and deleted (cpu/pick.odin), with the view's colour where there is one
		marks := make([]cpu.Marks, len(src.cloud))
		defer delete(marks)
		for &m, i in marks do m = {.Deleted} if i % 7 == 0 else {.Selected, .Before} if i % 5 == 0 else {}
		check.done("view projection marks", render.project_check(g, &vw.project, src.cloud, {cams[0], cams[1], at}, {"marks", "marks in", "marks top"}, src.sh if vw.splats.sh_degree > 0 else nil, marks))
		check.done("view projection clean", render.project_check(g, &vw.project, src.cloud, {faint_cam, large_cam, high_cam}, {"faint", "large", "high"}))
	}
	// the reproject kernel; the game's tiles are drawn from what it leaves
	if C & {.View, .Tiles, .Train} != {} {
		check.done("view reproject", render.game_check(g, &vw.project, &vw.sorter, src.cloud, at, now))
	}
	if C & {.Tiles, .Train} != {} && vw.sorter.scatter != nil {
		if !render.tiles_ensure(g, &vw.tiles, &vw.project, vw.sorter.out_vals, u32(art_px.x), u32(art_px.y), vw.want_variants, vw.want_stats) do os.exit(1)
		render.tiles_choose(&vw.tiles, opts.raster, opts.bin)
		check.done("tiles game", render.tiles_check(g, &vw.project, &vw.sorter, &vw.tiles, now, "game", reproject = true))
		if .Train in C do check.done("train game", train.blend_check(g, &vw.project, &vw.sorter, &vw.tiles, "game"))
	}
	return check_summary(C)
}
