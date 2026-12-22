package train

// osplat sky DIR: where each photo shows open sky (cpu/sky.odin), as a grey
// PNG a photo in sky/ beside the photos' images/: white sky, grey its edge,
// black the rest. They can be looked at and painted over; masks that are
// there are kept, so those of another program do too, under the same names.

import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:strings"
import "core:sync"
import "core:thread"
import "core:time"

import stbi "vendor:stb/image"

import "../cpu"

SKY_SHEET :: 24 // photos on the sheet to look at

// The masks' folder: sky/ beside images/.
sky_dir :: proc(ps: ^Photo_Set, allocator := context.temp_allocator) -> string {
	return fmt.aprintf("%s/sky", filepath.dir(ps.images), allocator = allocator)
}

@(private = "file")
sky_path :: proc(dir, name: string) -> cstring {
	return fmt.ctprintf("%s/%s.png", dir, strings.trim_suffix(name, filepath.ext(name)))
}

// A mask made, or painted over, since its photo was: the photos of another
// preparation can have the same names.
@(private = "file")
sky_newer :: proc(mask, photo: string) -> bool {
	m, merr := os.stat(mask, context.temp_allocator)
	p, perr := os.stat(photo, context.temp_allocator)
	return merr == nil && perr == nil && m.modification_time._nsec >= p.modification_time._nsec
}

// The masks of a model's photos, made where they are missing (all, with redo).
sky_make :: proc(ps: ^Photo_Set, redo: bool) -> bool {
	t0 := time.tick_now()
	dir := sky_dir(ps)
	if err := os.make_directory_all(dir); err != nil && !os.exists(dir) {
		fmt.eprintfln("sky: %s: %v", dir, err)
		return false
	}
	Work :: struct {
		ps:                   ^Photo_Set,
		dir:                  string,
		redo:                 bool,
		next, made, failed:   int,
		with_sky:             int,
		solid:                cpu.Sky_Solid,
		net:                  cpu.Sky_Net,
	}
	net, net_ok := cpu.sky_net_init()
	assert(net_ok) // it is part of the program
	defer cpu.sky_net_destroy(&net)
	work := Work{ps = ps, dir = dir, redo = redo, solid = cpu.sky_solid(ps.model), net = net}
	defer delete(work.solid.points)
	threads := make([]^thread.Thread, clamp(os.get_processor_core_count(), 1, 16))
	defer delete(threads)
	for &t in threads do t = thread.create_and_start_with_poly_data(&work, proc(w: ^Work) {
		for {
			k := sync.atomic_add(&w.next, 1)
			if k >= len(w.ps.order) do return
			defer free_all(context.temp_allocator)
			i := w.ps.order[k]
			im := w.ps.model.images[i]
			path := sky_path(w.dir, im.name)
			if !w.redo && sky_newer(string(path), fmt.tprintf("%s/%s", w.ps.images, im.name)) do continue
			os.make_directory_all(filepath.dir(string(path)))
			rgb, ok := photo_load_rgb8(w.ps, i)
			if !ok {
				sync.atomic_add(&w.failed, 1)
				continue
			}
			defer delete(rgb)
			cam := cpu.sky_camera(w.ps.model, im, w.ps.w, w.ps.h)
			sure := cpu.sky_net_run(w.net, rgb, w.ps.w, w.ps.h)
			defer delete(sure)
			mask, share := cpu.sky_find(rgb, w.ps.w, w.ps.h, cam, cpu.sky_points(w.solid, cam, w.ps.w, w.ps.h), sure)
			defer delete(mask)
			if stbi.write_png(path, i32(w.ps.w), i32(w.ps.h), 1, raw_data(mask), i32(w.ps.w)) == 0 do sync.atomic_add(&w.failed, 1)
			sync.atomic_add(&w.made, 1)
			if share > 0.002 do sync.atomic_add(&w.with_sky, 1)
		}
	})
	for t in threads {
		thread.join(t)
		thread.destroy(t)
	}
	if work.failed > 0 {
		fmt.eprintfln("sky: %d masks could not be made in %s", work.failed, dir)
		return false
	}
	if work.made > 0 do fmt.printfln("sky: %d of %d photos show sky; masks in %s; %.1f s", work.with_sky, work.made, dir, time.duration_seconds(time.tick_since(t0)))
	return true
}

// The photo set at the masks' size, from the model's folder, the collector's
// recon/ or the whole mission's.
sky_photos :: proc(dir: string) -> (ps: Photo_Set, ok: bool) {
	for sub in ([]string{"", "/undistorted", "/recon/undistorted"}) {
		d := fmt.tprintf("%s%s", strings.trim_right(dir, "/"), sub)
		if os.exists(fmt.tprintf("%s/cameras.txt", d)) || os.exists(fmt.tprintf("%s/sparse/0/cameras.txt", d)) do return photo_set_init(d, cpu.SKY_SIZE, {})
	}
	fmt.eprintfln("sky: %s: no photos with cameras there: give the folder of the videos, or its recon/undistorted", dir)
	return
}

// The masks for a set at another size, where they are missing.
sky_make_for :: proc(ps: ^Photo_Set) -> bool {
	small := photo_set_init(ps.model.dir, cpu.SKY_SIZE, {}) or_return
	defer photo_set_destroy(&small)
	return sky_make(&small, false)
}

// Every photo's mask, by the model's images; those of badly posed photos and
// with no sky in them are left empty. The caller deletes both.
sky_load :: proc(ps: ^Photo_Set) -> (views: []cpu.Sky_View, ok: bool) {
	dir := sky_dir(ps)
	views = make([]cpu.Sky_View, len(ps.model.images))
	for im, i in ps.model.images {
		if ps.off[i] do continue
		path := sky_path(dir, im.name)
		x, y, ch: i32
		px := stbi.load(path, &x, &y, &ch, 1)
		if px == nil {
			fmt.eprintfln("sky: %s: could not read it", path)
			return views, false
		}
		defer stbi.image_free(px)
		mask := px[:int(x) * int(y)]
		some := false
		for v in mask do if v != cpu.SKY_NONE {
			some = true
			break
		}
		if !some do continue
		own := make([]u8, len(mask))
		// painted by hand or by another program: any grey in between is edge
		for v, k in mask do own[k] = cpu.SKY_YES if v > 250 else cpu.SKY_NONE if v < 5 else cpu.SKY_EDGE_VALUE
		views[i] = cpu.sky_view(ps.model, im, int(x), int(y), own)
	}
	return views, true
}

sky_free :: proc(views: []cpu.Sky_View) {
	for v in views do delete(v.mask)
	delete(views)
}

// osplat --sky DIR: which of the splats float before open sky (cpu.sky_floats).
// The masks are made if they are not there. The list is the caller's.
sky_floating :: proc(dir: string, splats: []cpu.Packed_Splat) -> (list: []u32, ok: bool) {
	ps := sky_photos(dir) or_return
	defer photo_set_destroy(&ps)
	sky_make(&ps, false) or_return
	t0 := time.tick_now()
	all := sky_load(&ps) or_return
	defer sky_free(all)
	views := make([dynamic]cpu.Sky_View, 0, len(all))
	defer delete(views)
	for v in all do if v.mask != nil do append(&views, v)
	Work :: struct {
		splats: []cpu.Packed_Splat,
		views:  []cpu.Sky_View,
		floats: []bool,
		next:   int,
	}
	work := Work{splats = splats, views = views[:], floats = make([]bool, len(splats))}
	defer delete(work.floats)
	threads := make([]^thread.Thread, clamp(os.get_processor_core_count(), 1, 16))
	defer delete(threads)
	for &t in threads do t = thread.create_and_start_with_poly_data(&work, proc(w: ^Work) {
		CHUNK :: 8192
		for {
			lo := sync.atomic_add(&w.next, CHUNK)
			if lo >= len(w.splats) do return
			for i in lo ..< min(lo + CHUNK, len(w.splats)) do w.floats[i] = cpu.sky_floats(w.views, w.splats[i])
		}
	})
	for t in threads {
		thread.join(t)
		thread.destroy(t)
	}
	n := 0
	for f in work.floats do n += int(f)
	list = make([]u32, n)
	n = 0
	for f, i in work.floats do if f {
		list[n] = u32(i)
		n += 1
	}
	fmt.printfln("sky: %d of %d splats float before open sky (%d of %d photos show some); %.1f s", n, len(splats), len(views), len(all), time.duration_seconds(time.tick_since(t0)))
	return list, true
}

// osplat sky DIR: the masks, and a sheet of some to look at.
sky_command :: proc(dir: string, redo: bool) -> bool {
	ps := sky_photos(dir) or_return
	defer photo_set_destroy(&ps)
	sky_make(&ps, redo) or_return
	views := sky_load(&ps) or_return
	defer sky_free(views)
	some := make([dynamic]int, context.temp_allocator)
	for i in ps.order do if views[i].mask != nil do append(&some, i)
	if len(some) == 0 {
		fmt.println("sky: no photo shows any")
		return true
	}
	COLS :: 4
	n := min(SKY_SHEET, len(some))
	w, h := ps.w, ps.h
	rows := (n + COLS - 1) / COLS
	sheet := make([]u8, COLS * w * rows * h * 3)
	defer delete(sheet)
	for k in 0 ..< n {
		i := some[k * len(some) / n]
		v := views[i]
		rgb := photo_load_rgb8(&ps, i) or_continue
		defer delete(rgb)
		for y in 0 ..< h do for x in 0 ..< w {
			at := 3 * ((k / COLS * h + y) * COLS * w + k % COLS * w + x)
			copy(sheet[at:at + 3], rgb[3 * (y * w + x):][:3])
			switch v.mask[y * v.h / h * v.w + x * v.w / w] {
			case cpu.SKY_YES:        for c, j in ([3]int{255, 0, 200}) do sheet[at + j] = u8((int(sheet[at + j]) + 2 * c) / 3)
			case cpu.SKY_EDGE_VALUE: sheet[at], sheet[at + 1], sheet[at + 2] = 255, 220, 0
			}
		}
	}
	path := fmt.ctprintf("%s/sky_sheet.jpg", filepath.dir(sky_dir(&ps)))
	if stbi.write_jpg(path, i32(COLS * w), i32(rows * h), 3, raw_data(sheet), 85) == 0 {
		fmt.eprintfln("sky: could not write %s", path)
		return false
	}
	fmt.printfln("sky: %d of them to look at, what was taken for sky in pink: %s", n, path)
	return true
}
