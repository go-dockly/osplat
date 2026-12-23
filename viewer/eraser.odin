package viewer

// Click to remove (E, or the interface): a click selects a floater and what
// hangs together with it (cpu/pick.odin), Backspace deletes it, Cmd+Z brings
// the last deletion back, X saves what is left to a new file. In the orbit
// camera only; a drag still turns it.
//
// The splats stay in memory for this, and a byte of marks for each, which
// the project pass gets a copy of.

import "core:fmt"
import "core:time"

import "../cpu"
import "../../owgpu/gpu"
import "../render"

CLICK_SLOP :: 4        // points the mouse may move and still have clicked
ERASE_UNLIKE :: 0.1    // the colours taken at first (cpu.colour_distance)
ERASE_UNLIKE_MAX :: 0.5
ERASE_FAR :: 0.1       // the reach at first, of the scene's extent
ERASE_FAR_MAX :: 0.5
ERASE_MOST :: 0.04     // of all splats: a selection stops there rather than swallow the house

Eraser :: struct {
	on:       bool,
	cloud:    []cpu.Packed_Splat, // nil: not to be had (splats just trained are in no file yet)
	marks:    []cpu.Marks,        // made at the first E
	floating: []u32,              // --sky: what floats before open sky
	unlike:   f32,
	far:      f32, // metres
	far_max:  f32,
	selected: int,
	deleted:  int,
	undo:     [dynamic][]u32, // what each deletion took
	hits:     int,            // clicks and slider moves, for the times printed
	last:     struct {        // the last click, for the sliders and for a second one on the same spot
		ok:   bool,
		seed: int,
		depth: f32,
		take: bool, // Alt
		at:   [2]f32,
		view: cpu.Mat4,
	},
	stale:    bool,   // marks changed: the project pass wants them
	unsaved:  bool,
	warned:   bool,   // that they are
	note:     string, // what the last click came to, for the title and the interface
}

eraser_init :: proc(cloud: []cpu.Packed_Splat, extent: f32, floating: []u32) -> Eraser {
	return {cloud = cloud, floating = floating, unlike = ERASE_UNLIKE, far = ERASE_FAR * extent, far_max = ERASE_FAR_MAX * extent}
}

eraser_destroy :: proc(er: ^Eraser) {
	for u in er.undo do delete(u)
	delete(er.undo)
	delete(er.marks)
	delete(er.note)
	er^ = {}
}

@(private)
eraser_say :: proc(er: ^Eraser, format: string, args: ..any) {
	delete(er.note)
	er.note = fmt.aprintf(format, ..args)
	if er.note != "" do fmt.printfln("remove: %s", er.note)
}

eraser_switch :: proc(er: ^Eraser, on: bool) {
	if on == er.on do return
	if on && er.cloud == nil {
		fmt.println("remove: there is no file behind these splats: save them first, then open the file")
		return
	}
	er.on = on
	if on {
		if er.marks == nil do er.marks = make([]cpu.Marks, len(er.cloud))
		eraser_say(er, "")
		fmt.println("remove: on. Click a floater (again on the same spot: what is in front of it), Shift adds, Alt takes away; Left/Right how alike in colour, Up/Down how far; Backspace deletes, Cmd+Z or Ctrl+Z undoes, X saves what is left, Esc clears, E leaves")
	} else {
		eraser_clear(er)
		fmt.println("remove: off")
	}
}

eraser_clear :: proc(er: ^Eraser) {
	er.last = {}
	eraser_say(er, "")
	if er.selected == 0 do return
	for &m in er.marks do m -= {.Selected, .Before}
	er.selected = 0
	er.stale = true
}

// S, and at the start with --sky: everything that floats before open sky,
// selected in one go, to look at and delete, add to or take from.
eraser_sky :: proc(er: ^Eraser, cut: cpu.Cut, clean: cpu.Clean) -> bool {
	if len(er.floating) == 0 {
		fmt.println("remove: nothing is known to float before the sky (open the file with --sky DIR, the folder of the videos)")
		return false
	}
	eraser_switch(er, true)
	if !er.on do return false
	eraser_clear(er)
	for i in er.floating do if !cpu.hidden(er.cloud[i], er.marks[i], cut, clean) do er.marks[i] += {.Selected}
	eraser_count(er)
	er.stale = true
	eraser_say(er, "Lit up: %d splats that float before open sky." if er.selected > 0 else "Nothing floats before the sky any more.", ..([]any{er.selected} if er.selected > 0 else nil))
	return true
}

// px: the click in the picture drawn for cam, whose cut and clean are what
// is hidden. The strongest splat there and what hangs together with it; the
// same spot again: the strongest nearer than the last.
eraser_click :: proc(er: ^Eraser, cam: cpu.Project_Camera, px: [2]f32, shift, alt: bool) {
	t0 := time.tick_now()
	hits := cpu.pick_at(er.cloud, er.marks, cam, px)
	d := px - er.last.at
	again := er.last.ok && max(abs(d.x), abs(d.y)) <= CLICK_SLOP && cam.view == er.last.view && alt == er.last.take
	hit: cpu.Pick_Hit
	ok: bool
	if again {
		from := cpu.Pick_From.Selected if alt else .Unselected
		hit, ok = cpu.pick_strongest(hits, er.marks, from, er.last.depth - er.far / cpu.GROW_CELLS)
	}
	in_front := ok
	if !ok do hit, ok = cpu.pick_strongest(hits, er.marks, .Selected if alt else .Unselected if shift else .All)
	if !ok {
		if shift || alt {
			eraser_say(er, "Nothing more there to %s.", "take away" if alt else "add")
		} else {
			eraser_clear(er)
			eraser_say(er, "Nothing there.")
		}
		return
	}
	if shift || alt {
		for &m in er.marks do if .Selected in m do m += {.Before}
		else do m -= {.Before}
	} else {
		for &m in er.marks do m -= {.Before}
	}
	er.last = {ok = true, seed = hit.index, depth = hit.depth, take = alt, at = px, view = cam.view}
	eraser_grow(er, cam.cut, cam.clean, t0)
	if again && !in_front do eraser_say(er, "Nothing further in front: from the back again.")
}

// The last click's selection anew: after it, or with other sliders.
eraser_grow :: proc(er: ^Eraser, cut: cpu.Cut, clean: cpu.Clean, t0: time.Tick) {
	if !er.last.ok do return
	g := cpu.grow(er.cloud, er.marks, cut, clean, er.last.seed, er.unlike, er.far, max(int(ERASE_MOST * f32(len(er.cloud))), 2000))
	defer delete(g.list)
	for &m in er.marks do if .Before in m do m += {.Selected}
	else do m -= {.Selected}
	for i in g.list {
		if er.last.take do er.marks[i] -= {.Selected}
		else do er.marks[i] += {.Selected}
	}
	eraser_count(er)
	er.stale = true
	ms := time.duration_milliseconds(time.tick_since(t0))
	switch {
	case g.stopped: eraser_say(er, "Stopped: too much for a floater. Try a smaller reach, or colours more alike.")
	case g.edge:    eraser_say(er, "There may be more of it, further away.")
	case:           eraser_say(er, "")
	}
	fmt.printfln("remove: %d splats selected (this click %d), %.1f m from the camera, colours %.0f%% alike, up to %.2f m away; %.0f ms", er.selected, len(g.list), er.last.depth, eraser_alike(er^), er.far, ms)
}

@(private)
eraser_count :: proc(er: ^Eraser) {
	er.selected = 0
	for m in er.marks do if .Selected in m do er.selected += 1
}

// "How alike", as people see it: 100% is the very same colour.
eraser_alike :: proc(er: Eraser) -> f32 {
	return 100 * (1 - er.unlike)
}

eraser_set :: proc(er: ^Eraser, alike, far: f32, cut: cpu.Cut, clean: cpu.Clean) {
	was := [2]f32{er.unlike, er.far}
	er.unlike = clamp(1 - alike / 100, 0.01, ERASE_UNLIKE_MAX)
	er.far = clamp(far, er.far_max / 500, er.far_max)
	if was != {er.unlike, er.far} do eraser_grow(er, cut, clean, time.tick_now())
}

// Selected and on screen: what a cut or the haze limits hid since stays.
eraser_delete :: proc(er: ^Eraser, cut: cpu.Cut, clean: cpu.Clean) {
	if er.selected == 0 do return
	gone := make([dynamic]u32, 0, er.selected)
	for &m, i in er.marks do if .Selected in m && !cpu.hidden(er.cloud[i], m, cut, clean) {
		m = {.Deleted}
		append(&gone, u32(i))
	}
	eraser_clear(er)
	if len(gone) == 0 {
		delete(gone)
		return
	}
	append(&er.undo, gone[:])
	er.deleted += len(gone)
	er.stale, er.unsaved, er.warned = true, true, false
	fmt.printfln("remove: %d splats deleted, %d in all (Cmd+Z brings them back, X saves what is left)", len(gone), er.deleted)
}

eraser_undo :: proc(er: ^Eraser) {
	back, some := pop_safe(&er.undo)
	if !some {
		eraser_say(er, "Nothing to undo.")
		return
	}
	defer delete(back)
	eraser_clear(er)
	for i in back do er.marks[i] = {}
	er.deleted -= len(back)
	er.stale, er.unsaved, er.warned = true, er.deleted > 0, false
	fmt.printfln("remove: %d splats are back, %d still deleted", len(back), er.deleted)
}

// The deleted, for an export; nil: none.
eraser_marks :: proc(er: Eraser) -> []cpu.Marks {
	return er.marks if er.deleted > 0 else nil
}

// Hands changed marks to the project pass; true if there were any, so what
// was sorted before is stale.
eraser_sync :: proc(g: ^gpu.Device, p: ^render.Project, er: ^Eraser) -> bool {
	if !er.stale do return false
	er.stale = false
	render.project_set_marks(g, p, er.marks if er.selected > 0 || er.deleted > 0 else nil)
	return true
}

// This frame's keys while it is on; Backspace and the arrows are the cut's
// in the game camera.
eraser_keys :: proc(er: ^Eraser, cut: cpu.Cut, clean: cpu.Clean) {
	if input.turn_steps != 0 || input.top_steps != 0 {
		far := er.far
		for _ in 0 ..< abs(input.top_steps) do far = far * 1.25 if input.top_steps > 0 else far / 1.25
		eraser_set(er, eraser_alike(er^) + f32(input.turn_steps), far, cut, clean)
	}
	if input.clear do eraser_delete(er, cut, clean)
	if input.undo do eraser_undo(er)
}

// The title's words for it; "" when off.
eraser_status :: proc(er: Eraser) -> string {
	if !er.on do return fmt.tprintf("  |  %d DELETED, X saves", er.deleted) if er.unsaved else ""
	if er.selected == 0 do return fmt.tprintf("  |  REMOVE: click a floater%s%s", ", X saves" if er.unsaved else "", fmt.tprintf("  |  %s", er.note) if er.note != "" else "")
	return fmt.tprintf("  |  REMOVE %d selected, %.0f%% alike, %.2f m: Backspace deletes%s", er.selected, eraser_alike(er), er.far, fmt.tprintf("  |  %s", er.note) if er.note != "" else "")
}
