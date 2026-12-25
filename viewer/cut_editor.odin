package viewer

// The cut drawn in the game camera (cpu/cut.odin): B starts and stops
// selecting, a left drag draws, moves or resizes the cut, Enter applies it
// live in the project pass, X exports what is shown. A --cut was applied at
// load and is shown as an outline.

import "core:fmt"
import "core:path/filepath"
import "core:strings"

import "../cpu"
import "../render"
import "../spz"

Cut_Editor :: struct {
	selecting: bool,
	sel:       cpu.Cut,      // the cut being drawn (B)
	shape:     cpu.Cut_Kind, // what a new one is (O)
	applied:   cpu.Cut,      // dropped live by the project pass (Enter)
	heights:   [2]f32,       // the bottom and top a new cut gets: the last ones set
	drag:      cpu.Cut_Drag,
	dragging:  bool,
	clean:     cpu.Clean,    // the floaters hidden live (the interface)
	changed:   bool,         // what is hidden was changed from outside: the sorted splats are stale
	said:      string,       // what the last export came to, for the interface to show and free
}

cut_editor_init :: proc(opts: Options, scene: Scene) -> (ed: Cut_Editor) {
	ed.sel = opts.cut
	ed.shape = .Rect if opts.cut.kind != .Ellipse else .Ellipse
	ed.heights = scene.default_heights
	if opts.cut.heights do ed.heights = {opts.cut.bottom, opts.cut.top}
	return
}

// The left button held while selecting: a press (`pressed`) starts drawing,
// moving or resizing the cut (6 points from the outline count as on it), a
// drag carries it. All on the bottom's plane, where its outline is drawn.
cut_editor_drag :: proc(ed: ^Cut_Editor, game: cpu.Game, cursor, win_pts, art_px: [2]f32, ground_y: f32, pressed: bool) {
	ground :: proc(game: cpu.Game, cursor, win, art_px: [2]f32, ground_y: f32) -> [2]f32 {
		p := cpu.game_ground_at(game, cursor, win, art_px, ground_y)
		return {p.x, p.z}
	}
	plane := ed.heights.x
	if ed.sel.kind != .None do plane = render.cut_plane(ed.sel, ground_y)
	p := ground(game, cursor, win_pts, art_px, plane)
	if pressed {
		tol := 6 * game.view_height / win_pts.y
		ed.drag = cpu.cut_drag_begin(&ed.sel, p, tol, ed.shape, game.azimuth)
		if ed.drag.edit == .New {
			// a new cut is a box between the heights set last; begin again on
			// its own plane
			ed.sel.heights, ed.sel.bottom, ed.sel.top = true, ed.heights.x, ed.heights.y
			if plane != ed.heights.x {
				ed.sel = {}
				ed.drag = cpu.cut_drag_begin(&ed.sel, ground(game, cursor, win_pts, art_px, ed.heights.x), tol, ed.shape, game.azimuth)
				ed.sel.heights, ed.sel.bottom, ed.sel.top = true, ed.heights.x, ed.heights.y
			}
			ed.drag.before = ed.sel
		}
		ed.dragging = true
	} else if ed.dragging {
		cpu.cut_drag_update(&ed.sel, ed.drag, p)
	}
}

// This frame's keys for the cut (B, O, Backspace, I, Up and Down, Enter); X
// is the loop's, for both cameras.
// True after Enter: the cut applied may have changed, so the splats sorted
// for the other one are stale.
cut_editor_keys :: proc(ed: ^Cut_Editor, opts: Options, scene: Scene) -> (resort: bool) {
	if input.select {
		ed.selecting = !ed.selecting
		fmt.println("select: on. Left drag draws a cut on the ground (along the view), inside moves it, its outline resizes it; Up/Down its top, Shift+Up/Down its bottom; I whole splats only; O rectangle/ellipse, Enter applies, X exports the applied cut, Backspace clears, B leaves" if ed.selecting else "select: off")
	}
	if input.shape {
		ed.shape = .Ellipse if ed.shape == .Rect else .Rect
		if ed.sel.kind != .None do ed.sel.kind = ed.shape
	}
	if input.clear do ed.sel = {}
	if input.contain && ed.sel.kind != .None {
		ed.sel.contain = !ed.sel.contain
		fmt.printfln("cut: %s (Enter applies)", "whole splats only: a splat's visible extent must fit inside" if ed.sel.contain else "by the splat's centre")
	}
	if ed.selecting && ed.sel.kind != .None && (input.top_steps != 0 || input.bottom_steps != 0) {
		if !ed.sel.heights do ed.sel.heights, ed.sel.bottom, ed.sel.top = true, ed.heights.x, ed.heights.y
		cpu.cut_move_height(&ed.sel, true, 0.25 * f32(input.top_steps))
		cpu.cut_move_height(&ed.sel, false, 0.25 * f32(input.bottom_steps))
		ed.heights = {ed.sel.bottom, ed.sel.top}
	}
	if input.apply {
		// Enter: apply the cut drawn, or, if it is the one applied, stop
		if ed.sel.kind != .None && ed.sel != ed.applied {
			ed.applied = ed.sel
			fmt.printfln("cut: applied live (the project pass drops what is outside)  |  to load only this: --cut \"%s\"", cpu.format_cut(ed.applied))
		} else if ed.applied.kind != .None {
			ed.applied = {}
			fmt.println("cut: off")
		}
		resort = true
	}
	return
}

// X: what is on screen: without what was deleted by hand (eraser.odin), the cut applied live, and --cut, --crop and --keep
// if the file was pruned at load. <source>_cut.ply and .spz from a .ply,
// _cut.spz from a .spz. share: of all that, the most important, 1: everything.
cut_editor_export :: proc(ed: Cut_Editor, opts: Options, scene: Scene, er: Eraser, share: f32) -> (said: string, ok: bool) {
	if er.deleted == 0 && ed.applied.kind == .None && !cpu.clean_active(ed.clean) && opts.cut.kind == .None && opts.crop == nil && !cpu.clean_active(opts.clean) && opts.keep >= 1 && share >= 1 {
		fmt.println("export: nothing cut, deleted or pruned (B, draw, Enter; E, click, Backspace; or --cut, --crop, --keep)")
		return strings.clone("Nothing is hidden yet: there is nothing to save."), false
	}
	base := cpu.export_path(opts.path)
	spz_out := fmt.tprintf("%s.spz", strings.trim_suffix(base, ".ply"))
	if !scene.is_ply {
		trimmed := strings.trim_suffix(strings.trim_suffix(opts.path, ".spz"), ".SPZ")
		spz_out = fmt.tprintf("%s_cut.spz", trimmed)
	}
	if !spz.export_cut(opts.path, spz_out, {cut = opts.cut, crop = opts.crop, clean = opts.clean, keep = opts.keep, live = ed.applied, live_clean = ed.clean, marks = eraser_marks(er), share = share}) {
		return strings.clone("It could not be saved: the terminal says why."), false
	}
	return fmt.aprintf("Saved beside the original as %s%s.", filepath.base(spz_out), " and .ply" if scene.is_ply else ""), true
}

// The drawn cut's bottom and top at these heights, as near as they may come
// to each other.
cut_editor_heights :: proc(ed: ^Cut_Editor, bottom, top: f32) {
	if !ed.sel.heights do ed.sel.heights, ed.sel.bottom, ed.sel.top = true, ed.heights.x, ed.heights.y
	cpu.cut_move_height(&ed.sel, true, top - ed.sel.top)
	cpu.cut_move_height(&ed.sel, false, bottom - ed.sel.bottom)
	ed.heights = {ed.sel.bottom, ed.sel.top}
}

// The cut over the picture and how: filled while drawing (2), else the cut
// applied or the --cut as an outline (1).
cut_editor_overlay :: proc(ed: Cut_Editor, opts: Options) -> (shown: cpu.Cut, look: u32) {
	shown = ed.sel
	if ed.selecting {
		look = 2
	} else if ed.applied.kind != .None {
		shown, look = ed.applied, 1
	} else if opts.cut.kind != .None {
		shown, look = opts.cut, 1
	}
	return
}

// The title's words for the cut: what is being drawn and whether one is
// applied; "" when neither.
cut_editor_status :: proc(ed: Cut_Editor) -> string {
	s := ""
	if ed.selecting {
		if ed.sel.kind == .None {
			s = fmt.tprintf("  |  SELECT %v: drag on the ground", ed.shape)
		} else {
			s = fmt.tprintf(
				"  |  SELECT %v %.1f x %.1f m, y %.2f to %.2f%s: Up/Down top, Shift bottom, I whole splats, Enter applies, X exports, B done",
				ed.sel.kind, 2 * ed.sel.half.x, 2 * ed.sel.half.y, ed.sel.bottom, ed.sel.top, ", whole splats" if ed.sel.contain else "",
			)
		}
	}
	if ed.applied.kind != .None do s = fmt.tprintf("%s  |  CUT", s)
	return s
}
