package train

// Which photos show a spot (cpu/spot.odin): the photos behind the question,
// read when it is first asked, and a sheet with the spot cut out of the best
// of them, to see with one's own eyes.

import "core:fmt"
import "core:math"
import "core:os"
import "core:path/filepath"
import "core:sync"
import "core:thread"

import stbi "vendor:stb/image"

import "../cpu"

Spot_Photos :: struct {
	ps:     Photo_Set,
	photos: []cpu.Spot_Photo, // by name, without those COLMAP posed badly
}

SPOT_COLS :: 4
SPOT_TILES :: 12
SPOT_TILE :: 480   // pixels
SPOT_ROUND_M :: 3.0 // metres of the surface across a tile

// dir: as for --sky.
spot_photos_init :: proc(dir: string) -> (sp: Spot_Photos, ok: bool) {
	sp.ps = sky_photos(dir) or_return
	list := make([dynamic]cpu.Spot_Photo, 0, len(sp.ps.order))
	for i in sp.ps.order {
		if sp.ps.off[i] do continue
		im := sp.ps.model.images[i]
		append(&list, cpu.spot_photo(cpu.colmap_view_f64(im), cpu.colmap_camera(sp.ps.model, im.camera_id)^, i))
	}
	sp.photos = list[:]
	return sp, true
}

spot_photos_destroy :: proc(sp: ^Spot_Photos) {
	photo_set_destroy(&sp.ps)
	delete(sp.photos)
	sp^ = {}
}

spot_photo_name :: proc(sp: ^Spot_Photos, photo: int) -> string {
	return sp.ps.model.images[sp.photos[photo].image].name
}

// The photos of the sheet, in its order: of those that show the spot the
// straightest from each place, then more of the same, then those where
// something is in the way.
spot_sheet_order :: proc(views: []cpu.Spot_View, allocator := context.temp_allocator) -> []int {
	out := make([dynamic]int, allocator)
	best := cpu.spot_best(views, context.temp_allocator)
	seen := make(map[int]bool, context.temp_allocator)
	for k in best do if views[k].place not_in seen {
		seen[views[k].place] = true
		append(&out, k)
	}
	firsts := len(out)
	more: for k in best {
		for f in out[:firsts] do if f == k do continue more
		append(&out, k)
	}
	for v, k in views do if v.shown == .Hidden do append(&out, k)
	return out[:min(len(out), SPOT_TILES)]
}

// undistorted/spot.jpg: a piece of each photo with the spot in its middle, as
// large on the ground in all of them. Framed green: it shows it; red:
// something is in the way.
spot_sheet :: proc(sp: ^Spot_Photos, views: []cpu.Spot_View, order: []int) -> (path: string, ok: bool) {
	if len(order) == 0 do return
	T :: SPOT_TILE
	cols := min(SPOT_COLS, len(order))
	rows := (len(order) + cols - 1) / cols
	Work :: struct {
		sp:     ^Spot_Photos,
		views:  []cpu.Spot_View,
		order:  []int,
		sheet:  []u8,
		cols:   int,
		next:   int,
		failed: int,
	}
	work := Work{sp = sp, views = views, order = order, sheet = make([]u8, cols * T * rows * T * 3), cols = cols}
	defer delete(work.sheet)
	threads := make([]^thread.Thread, clamp(os.get_processor_core_count(), 1, len(order)))
	defer delete(threads)
	for &t in threads do t = thread.create_and_start_with_poly_data(&work, proc(w: ^Work) {
		defer free_all(context.temp_allocator)
		for {
			k := sync.atomic_add(&w.next, 1)
			if k >= len(w.order) do return
			v := w.views[w.order[k]]
			p := w.sp.photos[w.order[k]]
			x, y, ch: i32
			px := stbi.load(fmt.ctprintf("%s/%s", w.sp.ps.images, spot_photo_name(w.sp, w.order[k])), &x, &y, &ch, 3)
			if px == nil {
				sync.atomic_add(&w.failed, 1)
				continue
			}
			defer stbi.image_free(px)
			// the photo's pixels a tile's pixel stands for; the photo may be
			// larger or smaller than its camera says
			scale := f64(x) / f64(p.w)
			step := SPOT_ROUND_M * p.fx / v.depth * scale / T
			box := max(1, int(math.ceil(step)))
			for ty in 0 ..< T do for tx in 0 ..< T {
				out := w.sheet[3 * ((k / w.cols * T + ty) * w.cols * T + k % w.cols * T + tx):][:3]
				edge := min(tx, ty, T - 1 - tx, T - 1 - ty)
				rx, ry := f64(tx) - T / 2, f64(ty) - T / 2
				r := math.sqrt(rx * rx + ry * ry)
				switch {
				case edge < 6:           out[0], out[1], out[2] = 60, 190, 60
					if v.shown == .Hidden do out[0], out[1] = 210, 50
				case r > 28 && r < 31:   out[0], out[1], out[2] = 255, 0, 200
				case:
					sum: [3]int
					n := 0
					for by in 0 ..< box do for bx in 0 ..< box {
						sx := int(math.floor(v.px.x * scale + (rx + (f64(bx) + 0.5) / f64(box)) * step))
						sy := int(math.floor(v.px.y * scale + (ry + (f64(by) + 0.5) / f64(box)) * step))
						if sx < 0 || sy < 0 || sx >= int(x) || sy >= int(y) do continue
						n += 1
						for c in 0 ..< 3 do sum[c] += int(px[3 * (sy * int(x) + sx) + c])
					}
					if n > 0 do for c in 0 ..< 3 do out[c] = u8(sum[c] / n)
				}
			}
		}
	})
	for t in threads {
		thread.join(t)
		thread.destroy(t)
	}
	path = fmt.aprintf("%s/spot.jpg", filepath.dir(sp.ps.images))
	if work.failed == len(order) || stbi.write_jpg(fmt.ctprintf("%s", path), i32(cols * T), i32(rows * T), 3, raw_data(work.sheet), 88) == 0 {
		fmt.eprintfln("spot: could not make %s", path)
		delete(path)
		return "", false
	}
	return path, true
}
