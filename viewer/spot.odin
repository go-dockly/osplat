package viewer

// Which photos show this spot (W, or the interface): a click asks cpu/spot.odin
// how often, how straight and from how many places it was photographed, and
// train/spot.odin cuts it out of the best photos. For a hole in a wall: is it
// for want of photos, and what to film? In the orbit camera, as click to
// remove; one of the two at a time.

import "core:fmt"
import "core:time"

import "../cpu"
import "../train"

Spotter :: struct {
	on:     bool,
	dir:    string, // --photos: the folder of the videos; "": not given
	loaded: bool,
	sp:     train.Spot_Photos,
	note:   string, // what the last click came to
}

spotter_destroy :: proc(st: ^Spotter) {
	if st.loaded do train.spot_photos_destroy(&st.sp)
	delete(st.note)
	st^ = {}
}

@(private)
spotter_say :: proc(st: ^Spotter, format: string, args: ..any) {
	delete(st.note)
	st.note = fmt.aprintf(format, ..args)
}

spotter_switch :: proc(st: ^Spotter, on, any_splats: bool) {
	if on == st.on do return
	if !on {
		st.on = false
		fmt.println("spot: off")
		return
	}
	if st.dir == "" || !any_splats {
		fmt.println("spot: open a file with --photos DIR, the folder of its videos, to ask which photos show a spot")
		return
	}
	if !st.loaded {
		ok: bool
		if st.sp, ok = train.spot_photos_init(st.dir); !ok {
			spotter_say(st, "The photos could not be read.")
			return
		}
		st.loaded = true
	}
	st.on = true
	spotter_say(st, "")
	fmt.printfln("spot: on, %d photos. Click where you want to know which of them show it; a drag still turns; W leaves", len(st.sp.photos))
}

spotter_click :: proc(st: ^Spotter, cloud: []cpu.Packed_Splat, marks: []cpu.Marks, cam: cpu.Project_Camera, px: [2]f32) {
	t0 := time.tick_now()
	spot, ok := cpu.spot_find(cloud, marks, cam, px)
	if !ok {
		spotter_say(st, "Nothing there.")
		return
	}
	views := cpu.spot_views(cloud, marks, spot, st.sp.photos, context.temp_allocator)
	s := cpu.spot_sum(views)
	seen, advice := cpu.spot_says(s, context.temp_allocator)
	spotter_say(st, "%s %s", seen, advice)

	fmt.printfln("spot: at %.2f %.2f %.2f%s", spot.at.x, spot.at.y, spot.at.z, fmt.tprintf(": a hole, the click went %.1f m behind the surface round it; asked is that surface", spot.hole) if spot.hole > 0 else "")
	fmt.printfln("spot:   %s", st.note)
	if s.shown > 0 {
		fmt.printfln("spot:   of %d photos %d show it, in %d more something is in the way; the straightest %.0f degrees off, the nearest %.1f m away", s.photos, s.shown, s.hidden, s.straight, s.nearest)
		if s.good > 0 && spot.flat do fmt.printfln("spot:   of the %d places, seen from before it: %d to the left, %d to the right, %d above, %d below", s.places, s.left, s.right, s.above, s.below)
	}
	order := train.spot_sheet_order(views)
	for k, n in order {
		v := views[k]
		fmt.printfln("spot:   %2d  %s  %s", n + 1, train.spot_photo_name(&st.sp, k), fmt.tprintf("%.0f degrees off, %.1f m", v.angle, v.distance) if v.shown == .Shown else "something is in the way")
	}
	if path, made := train.spot_sheet(&st.sp, views, order); made {
		fmt.printfln("spot:   the spot in these photos (green: shown, red: something is in the way): %s", path)
		delete(path)
	}
	fmt.printfln("spot:   %.1f s", time.duration_seconds(time.tick_since(t0)))
}

// The title's words for it; "" when off.
spotter_status :: proc(st: Spotter) -> string {
	if !st.on do return ""
	return fmt.tprintf("  |  WHO SHOWS IT: %s", st.note if st.note != "" else "click a spot")
}
