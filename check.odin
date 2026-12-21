package main

// --check's groups and its output. A check prints its detail lines through
// check_line and, if it has one, a short summary through check_headline;
// check_done then prints the summary (or "ok") when the check passed, and
// every detail line when it failed or with --verbose. At the end
// check_summary prints one line and the exit code says whether all passed.

import "core:fmt"
import "core:strings"
import "core:time"

import "vendor:glfw"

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

@(private = "file")
check_state: struct {
	lines:     [dynamic]string,
	headlines: [dynamic]string,
	run:       int,
	failed:    [dynamic]string,
	start:     time.Tick,
}

check_verbose: bool
// check_done lets the window's events through once glfw is up; the colmap
// check runs before it is
glfw_ready: bool
// the set-up lines (bounds, limits, surface, upload): left out under
// --check without --verbose
print_setup := true

// a detail line: printed when the check fails, or with --verbose
check_line :: proc(format: string, args: ..any) {
	append(&check_state.lines, strings.clone(fmt.tprintf(format, ..args)))
}

// the check's summary, printed whether it passes or not (it replaces the
// plain "ok" line)
check_headline :: proc(format: string, args: ..any) {
	append(&check_state.headlines, strings.clone(fmt.tprintf(format, ..args)))
}

check_begin :: proc() {
	if check_state.run == 0 && len(check_state.failed) == 0 do check_state.start = time.tick_now()
}

// Ends one check: label names it in the plain line ("view orbit, inside").
// Also lets the window's events through, so a long run of checks does not
// look hung.
check_done :: proc(label: string, ok: bool) {
	check_state.run += 1
	if !ok do append(&check_state.failed, strings.clone(label))
	if check_verbose || !ok {
		for l in check_state.lines do fmt.println(l)
	}
	if len(check_state.headlines) > 0 {
		for l in check_state.headlines do fmt.println(l)
	} else if ok && !check_verbose {
		fmt.printfln("check %-38s ok", label)
	}
	if !ok do fmt.eprintfln("check: %s does not match its CPU reference", label)
	for l in check_state.lines do delete(l)
	for l in check_state.headlines do delete(l)
	clear(&check_state.lines)
	clear(&check_state.headlines)
	if glfw_ready do glfw.PollEvents()
}

// One line for the whole run; true if every check passed.
check_summary :: proc(groups: Check_Groups) -> bool {
	names := make([dynamic]string, context.temp_allocator)
	for g in Check_Group do if g in groups do append(&names, CHECK_GROUP_NAMES[g])
	secs := time.duration_seconds(time.tick_since(check_state.start))
	if len(check_state.failed) == 0 {
		fmt.printfln("check: all %d ok (%s) in %.0f s", check_state.run, strings.join(names[:], ", ", context.temp_allocator), secs)
		return true
	}
	fmt.printfln(
		"check: %d of %d FAILED (%s) in %.0f s: %s",
		len(check_state.failed), check_state.run, strings.join(names[:], ", ", context.temp_allocator), secs,
		strings.join(check_state.failed[:], "; ", context.temp_allocator),
	)
	return false
}
