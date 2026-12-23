package train

// --colmap with --train 0: the capture judged against the photos (next step
// 2, stage 6). Every held-out photo's camera (cpu/colmap.odin) renders the
// loaded splats through training's step, and the render is compared with the
// photo: PSNR and SSIM as --train's. This is the baseline training on photos
// must beat, and it tells which capture lines up with the photos: the right
// one scores in the twenties of dB, one in another frame scores like noise.
//
// Photos are the collector's undistorted ones (images/ beside sparse/), scaled
// so the long side is --photo-size (1920, Brush's --max-resolution default)
// in sRGB-correct steps (stb_image_resize2). Every 8th by name is held out,
// as `brush-splat --eval-split-every 8` holds out every 8th, or a whole pass or
// a list (cpu/hold_out.odin); photos COLMAP
// posed badly (cpu.COLMAP_OFF_PX) are left out. (Held out means kept for
// judging, not discarded: training uses the rest, and a last run may use all.)
//
// Diagnostics, for a score lower than the capture's trainer would give:
//   --photo-sh    also judge with the .ply's view-dependent colour (SH degrees
//                 1 to 3, cpu/sh.odin), worked out per photo on the CPU: the
//                 capture as its trainer drew it, against the base colour
//                 alone, as sandtable draws it
//   --photo-dump  write the worst, median and best photo as one PNG each:
//                 the render (and the render with SH), then the photo
// and every run counts the splats in view that the far plane culls.

import "core:fmt"
import "core:math"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"
import "core:sync"
import "core:thread"
import "core:time"

import stbi "vendor:stb/image"
import "vendor:wgpu"

import "../cpu"
import "../check"
import "../../owgpu/gpu"
import "../render"

PHOTO_SIZE_DEFAULT :: 1920
PHOTO_HOLD_OUT :: cpu.HOLD_OUT_EVERY

Photo_Set :: struct {
	model:     cpu.Colmap_Model,
	images:    string,  // the photos' folder
	w, h:      int,     // the size they are trained at
	order:     []int,   // model.images by name
	held:      []bool,  // per image: held out
	how:       string,  // which are held out, for the log
	off:       []bool,  // per image: badly posed, left out
	poses:     []cpu.Pose, // --photo-poses: per image, how far its camera is from COLMAP's; nil: as COLMAP's
	n_held:    int,
	n_used:    int,
	n_off:     int,
}

// The photos' folder: images/ beside the model's sparse/ (the collector's
// undistorted/), or beside the model itself.
@(private = "file")
find_images :: proc(m: cpu.Colmap_Model) -> (string, bool) {
	first := m.images[0].name
	for up in ([]string{"../..", "..", "."}) {
		dir, _ := filepath.clean(fmt.tprintf("%s/%s/images", m.dir, up), context.temp_allocator)
		if os.exists(fmt.tprintf("%s/%s", dir, first)) do return strings.clone(dir), true
	}
	return "", false
}

photo_set_init :: proc(dir: string, long_side: int, hold: cpu.Hold_Out) -> (ps: Photo_Set, ok: bool) {
	err: string
	ps.model, err = cpu.read_colmap(dir)
	if err != "" {
		fmt.eprintfln("photos: %s", err)
		return ps, false
	}
	m := ps.model
	c0 := m.cameras[0]
	for c in m.cameras {
		if c.width != c0.width || c.height != c0.height {
			fmt.eprintfln("photos: cameras %d and %d differ in size (%dx%d, %dx%d): training takes one size", c0.id, c.id, c0.width, c0.height, c.width, c.height)
			return ps, false
		}
	}
	s := min(1, f64(long_side) / f64(max(c0.width, c0.height)))
	ps.w = max(1, int(math.round(f64(c0.width) * s)))
	ps.h = max(1, int(math.round(f64(c0.height) * s)))

	found: bool
	ps.images, found = find_images(m)
	if !found {
		fmt.eprintfln("photos: no %s in an images/ folder beside %s or its parents", m.images[0].name, m.dir)
		return ps, false
	}

	n := len(m.images)
	ps.order = make([]int, n)
	for i in 0 ..< n do ps.order[i] = i
	sort_by_name(ps.order, m.images)

	names := make([]string, n, context.temp_allocator)
	for i, k in ps.order do names[k] = m.images[i].name
	listed: []string
	if hold.file != "" {
		data, ferr := os.read_entire_file(hold.file, context.temp_allocator)
		if ferr != nil {
			fmt.eprintfln("photos: --hold-out %s: %v", hold.file, ferr)
			return ps, false
		}
		listed = strings.split_lines(string(data), context.temp_allocator)
	}
	held, herr := cpu.hold_out(names, listed, hold.video, context.temp_allocator)
	if herr != "" {
		fmt.eprintfln("photos: %s", herr)
		return ps, false
	}
	switch {
	case hold.file != "" && hold.video != "": ps.how = fmt.aprintf("those in %s and the pass %s", hold.file, hold.video)
	case hold.file != "":                     ps.how = fmt.aprintf("those in %s", hold.file)
	case hold.video != "":                    ps.how = fmt.aprintf("the pass %s", hold.video)
	case:                                     ps.how = fmt.aprintf("every %dth by name", PHOTO_HOLD_OUT)
	}

	errs := make([]f64, n, context.temp_allocator)
	cpu.colmap_reprojection(m, cpu.colmap_view, errs)
	ps.held = make([]bool, n)
	ps.off = make([]bool, n)
	for i, k in ps.order {
		ps.off[i] = errs[i] > cpu.COLMAP_OFF_PX
		ps.held[i] = held[k]
		if ps.off[i] {
			ps.n_off += 1
		} else if ps.held[i] {
			ps.n_held += 1
		} else {
			ps.n_used += 1
		}
	}
	return ps, true
}

@(private = "file")
sort_by_name :: proc(order: []int, images: []cpu.Colmap_Image) {
	// insertion sort keeps it free of a closure over images; 676 photos
	for i in 1 ..< len(order) {
		j := i
		for j > 0 && images[order[j - 1]].name > images[order[j]].name {
			order[j - 1], order[j] = order[j], order[j - 1]
			j -= 1
		}
	}
}

photo_set_destroy :: proc(ps: ^Photo_Set) {
	cpu.colmap_free(ps.model)
	delete(ps.images)
	delete(ps.order)
	delete(ps.held)
	delete(ps.how)
	delete(ps.off)
	delete(ps.poses)
}

// Photo i at the set's size, as training's targets hold it: RGBA f32, 0..1,
// alpha 1. The caller deletes it.
photo_load :: proc(ps: ^Photo_Set, i: int) -> (px: [][4]f32, ok: bool) {
	rgb := photo_load_rgb8(ps, i) or_return
	defer delete(rgb)
	px = make([][4]f32, ps.w * ps.h)
	photo_to_target(rgb, px)
	return px, true
}

// Photo i at the set's size as 8-bit RGB (train/photos_train.odin keeps these).
// Safe to call from several threads. The caller deletes it.
photo_load_rgb8 :: proc(ps: ^Photo_Set, i: int) -> (rgb: []u8, ok: bool) {
	path := fmt.ctprintf("%s/%s", ps.images, ps.model.images[i].name)
	x, y, ch: i32
	src := stbi.load(path, &x, &y, &ch, 3)
	if src == nil {
		fmt.eprintfln("photos: %s: could not read it", path)
		return nil, false
	}
	defer stbi.image_free(src)
	cam := cpu.colmap_camera(ps.model, ps.model.images[i].camera_id)
	if int(x) != cam.width || int(y) != cam.height {
		fmt.eprintfln("photos: %s is %d x %d, its camera %d x %d", path, x, y, cam.width, cam.height)
		return nil, false
	}
	rgb = make([]u8, ps.w * ps.h * 3)
	if ps.w != int(x) || ps.h != int(y) {
		if stbi.resize_uint8_srgb(src, i64(x), i64(y), 0, raw_data(rgb), i64(ps.w), i64(ps.h), 0, .RGB) == nil {
			fmt.eprintfln("photos: %s: resize failed", path)
			delete(rgb)
			return nil, false
		}
	} else {
		copy(rgb, src[:len(rgb)])
	}
	return rgb, true
}

// 8-bit RGB to the targets' RGBA f32, alpha 1
photo_to_target :: proc(rgb: []u8, px: [][4]f32) {
	for k in 0 ..< len(px) {
		px[k] = {f32(rgb[3 * k]) / 255, f32(rgb[3 * k + 1]) / 255, f32(rgb[3 * k + 2]) / 255, 1}
	}
}

// Where the photo shows open sky into its target's w (fit_set_sky): 0 sky, 0.5
// its edge, 1 the rest. The mask is smaller than the photo.
photo_sky_to_target :: proc(sky: cpu.Sky_View, w, h: int, px: [][4]f32) {
	if sky.mask == nil do return // all 1 already
	for y in 0 ..< h {
		row := sky.mask[y * sky.h / h * sky.w:][:sky.w]
		for x in 0 ..< w do px[y * w + x].a = photo_sky_w(row[x * sky.w / w])
	}
}

photo_sky_w :: #force_inline proc(v: u8) -> f32 {
	return 0 if v == cpu.SKY_YES else 1 if v == cpu.SKY_NONE else 0.5
}

// Photo i's camera at the set's size.
photo_camera :: proc(ps: ^Photo_Set, i: int, extent: f32) -> cpu.Project_Camera {
	im := ps.model.images[i]
	cam := cpu.colmap_camera(ps.model, im.camera_id)^
	near, far := cpu.clip_planes(extent, false, 0)
	v := photo_view(ps, i)
	view: cpu.Mat4
	for r in 0 ..< 4 do for c in 0 ..< 4 do view[r, c] = f32(v[r, c])
	return {
		view   = view,
		proj   = cpu.colmap_proj(cam, ps.w, ps.h, near, far),
		screen = {f32(ps.w), f32(ps.h)},
		near   = near,
		far    = far,
	}
}

// --photo-renders: step_init's background, black as Brush's eval
@(private = "file")
black: bool

// --photo-renders: the render st.tb.image holds as DIR/<photo's stem><tag>.png
@(private = "file")
write_render :: proc(g: ^gpu.Device, st: ^Step, ps: ^Photo_Set, dir, name, tag: string) {
	rgb, ok := render_rgb8(g, st)
	if !ok do return
	defer delete(rgb)
	path := fmt.ctprintf("%s/%s%s.png", dir, filepath.stem(filepath.base(name)), tag)
	if stbi.write_png(path, i32(ps.w), i32(ps.h), 3, raw_data(rgb), auto_cast (ps.w * 3)) == 0 {
		fmt.eprintfln("photos: could not write %s", path)
	}
}

// The render st.tb.image holds (after eval), as 8-bit RGB.
@(private = "file")
render_rgb8 :: proc(g: ^gpu.Device, st: ^Step) -> (rgb: []u8, ok: bool) {
	px := u64(st.w * st.h)
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "photo render readback", usage = {.MapRead, .CopyDst}, size = px * 16})
	defer gpu.release_buffer(rb)
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, st.tb.image, 0, rb, 0, px * 16)
	gpu.submit_wait(g, enc)
	if !gpu.map_wait(g, rb, px * 16) do return nil, false
	img := wgpu.BufferGetConstMappedRangeSlice(rb, 0, uint(px), [4]f32)
	rgb = make([]u8, px * 3)
	for p, i in img do for c in 0 ..< 3 do rgb[3 * i + c] = u8(clamp(math.round(p[c] * 255), 0, 255))
	wgpu.BufferUnmap(rb)
	return rgb, true
}

// Splats in view of the camera that the far plane (or the near) culls.
@(private = "file")
count_clipped :: proc(splats: []cpu.Packed_Splat, cam: cpu.Project_Camera) -> (beyond_far, before_near: int, deepest: f32) {
	for s in splats do clipped_one(s.pos, cam, &beyond_far, &before_near, &deepest)
	return
}

// One splat's centre against the camera's planes, if it is in view.
clipped_one :: #force_inline proc(pos: [3]f32, cam: cpu.Project_Camera, beyond_far, before_near: ^int, deepest: ^f32) {
	v, p := cam.view, cam.proj
	t := v * [4]f32{pos.x, pos.y, pos.z, 1}
	if t.z >= 0 do return
	d := -t.z
	x := (p[0, 0] * t.x + p[0, 2] * t.z) / d
	y := (p[1, 1] * t.y + p[1, 2] * t.z) / d
	if abs(x) > 1 || abs(y) > 1 do return
	deepest^ = max(deepest^, d)
	if d > cam.far do beyond_far^ += 1
	else if d < cam.near do before_near^ += 1
}

// 0074: training culls a splat past the far plane, Brush none (its
// project_forward culls only z < 0.01 m), and before the near plane, which
// is Brush's 0.01 m only for an extent up to 2 m. How many of the trained
// splats the planes cull in view of the held-out photos, a photo, and the
// deepest in view: a far count over 0 on a mission says to drop the far cull.
photo_clip_line :: proc(g: ^gpu.Device, st: ^Step, ps: ^Photo_Set, idx: []int, extent: f32) -> bool {
	live := int(st.tp.live)
	params := make([]Splat_32, live)
	defer delete(params)
	gpu.read_rows(g, st.tp.params, params) or_return
	far_total, near_total: int
	deepest: f32
	for i in idx {
		cam := photo_camera(ps, i, extent)
		for p in params do if p.opacity_logit > PHOTO_FROZEN_LOGIT do clipped_one(p.pos, cam, &far_total, &near_total, &deepest)
	}
	near, far := cpu.clip_planes(extent, false, 0)
	fmt.printfln(
		"train:   clip planes %.2f .. %.0f m (Brush's: 0.01 m .. none): of the trained splats, %.1f a held-out photo in view beyond far, %.1f before near; the deepest in view %.0f m",
		near, far, f64(far_total) / f64(max(len(idx), 1)), f64(near_total) / f64(max(len(idx), 1)), deepest,
	)
	return true
}

// The splats against every held-out photo; true if every photo was judged.
// sh_path: the .ply to take view-dependent colour from ("" for none);
// dump_dir: where to write the worst, median and best photo ("" for none).
// --photo-bake-sh: every splat's base colour (in params) becomes its SH
// colour averaged over the cameras of about PHOTO_BAKE_CAMERAS training
// photos, evenly spaced by name (all of them if fewer), that have it in view
// (cpu.sh_bake_range), the .ply at path read again for its SH, in threads.
PHOTO_BAKE_CAMERAS :: 64

photo_bake_sh :: proc(ps: ^Photo_Set, path: string, extent: f32, params: []Splat_32) -> bool {
	t0 := time.tick_now()
	sh, err := cpu.load_ply_sh(path)
	if err != "" {
		fmt.eprintfln("photos: --photo-bake-sh: %s: %s", path, err)
		return false
	}
	defer cpu.sh_destroy(sh)
	n := len(params)
	if len(sh.pos) != n {
		fmt.eprintfln("photos: --photo-bake-sh: %d splats with SH, %d loaded: give the .ply unpruned (no --keep or --crop; with --train 0 no --cut)", len(sh.pos), n)
		return false
	}
	cams: [dynamic]cpu.Project_Camera
	defer delete(cams)
	every := max(1, ps.n_used / PHOTO_BAKE_CAMERAS)
	k := 0
	for i in ps.order {
		if ps.held[i] || ps.off[i] do continue
		if k % every == 0 do append(&cams, photo_camera(ps, i, extent))
		k += 1
	}
	rgb := make([][3]f32, n)
	defer delete(rgb)
	Work :: struct {
		sh:     cpu.Sh_Set,
		cams:   []cpu.Project_Camera,
		rgb:    [][3]f32,
		next:   int,
		unseen: int,
	}
	w := Work{sh = sh, cams = cams[:], rgb = rgb}
	worker :: proc(w: ^Work) {
		CHUNK :: 16384
		for {
			lo := sync.atomic_add(&w.next, CHUNK)
			if lo >= len(w.rgb) do return
			u := cpu.sh_bake_range(w.sh, w.cams, lo, min(lo + CHUNK, len(w.rgb)), w.rgb)
			free_all(context.temp_allocator)
			sync.atomic_add(&w.unseen, u)
		}
	}
	threads := make([]^thread.Thread, clamp(os.get_processor_core_count(), 1, 16))
	defer delete(threads)
	for &t in threads do t = thread.create_and_start_with_poly_data(&w, worker)
	for t in threads {
		thread.join(t)
		thread.destroy(t)
	}
	moved: [3]f64
	for &p, i in params {
		for c in 0 ..< 3 do moved[c] += f64(rgb[i][c]) - f64(p.colour[c])
		p.colour = rgb[i]
	}
	moved /= f64(n)
	fmt.printfln(
		"photos: SH (degree %d) baked into base colour over %d training cameras: %d splats in none's view (colour from their mean position); mean change %+.4f %+.4f %+.4f; %.1f s",
		sh.degree, len(cams), w.unseen, moved[0], moved[1], moved[2], time.duration_seconds(time.tick_since(t0)),
	)
	return true
}

// photo_judge's flags, as the command line gives them (see the usage).
Photo_Judge_Options :: struct {
	colmap_dir:  string, // the COLMAP text model
	long_side:   int,    // the photos' long side, px
	hold_out:    cpu.Hold_Out, // --hold-out, --hold-out-video
	sh_path:     string, // the .ply whose SH to judge with too (--photo-sh)
	dump_dir:    string, // --photo-dump
	bake_path:   string, // the .ply whose SH become the base colour (--photo-bake-sh); "": none
	renders_dir: string, // --photo-renders
	ply_path:    string, // the source .ply, if it is one
}

// photo_judge's state: the photos, the splats and their SH, the step, and
// each photo's scores.
@(private = "file")
Photo_Judge :: struct {
	g:              ^gpu.Device,
	splats:         []cpu.Packed_Splat,
	extent:         f32,
	o:              Photo_Judge_Options,
	ps:             Photo_Set,
	m:              ^cpu.Colmap_Model,
	n:              int,
	params:         []Splat_32,
	sh:             cpu.Sh_Set,
	sh_params:      []Splat_32,
	sh_rgb:         [][3]f32,
	st:             Step,
	grown:          int,
	px:             u64,
	target:         wgpu.Buffer,
	far_total:      int,
	near_total:     int,
	in_view_photos: int,
	deepest:        f32,
	judged:         [dynamic]Judged,
	load_s:         f64,
	judge_s:        f64,
	pairs:          int,
	t0:             time.Tick,
	psnr:           f64,
	ssim:           f64,
	sh_psnr:        f64,
	sh_ssim:        f64,
	worst:          Judged,
	best:           Judged,
}

@(private = "file")
photo_judge_destroy :: proc(pj: ^Photo_Judge) {
	if pj.o.sh_path != "" {
		cpu.sh_destroy(pj.sh)
		delete(pj.sh_params)
		delete(pj.sh_rgb)
	}
	gpu.release_buffer(pj.target)
	step_destroy(&pj.st)
	delete(pj.params)
	photo_set_destroy(&pj.ps)
}

photo_judge :: proc(g: ^gpu.Device, splats: []cpu.Packed_Splat, extent: f32, o: Photo_Judge_Options) -> bool {
	pj_state := Photo_Judge{g = g, splats = splats, extent = extent, o = o}
	pj := &pj_state
	defer photo_judge_destroy(pj)
	if !pj.g.has_float_atomics {
		fmt.eprintln("photos: the adapter has no f32 atomics")
		return false
	}
	ok: bool
	pj.ps, ok = photo_set_init(pj.o.colmap_dir, pj.o.long_side, pj.o.hold_out)
	if !ok do return false
	pj.m = &pj.ps.model
	fmt.printfln(
		"photos: %d in %s at %d x %d (%d to train, %d held out: %s; %d badly posed left out)",
		len(pj.m.images), pj.ps.images, pj.ps.w, pj.ps.h, pj.ps.n_used, pj.ps.n_held, pj.ps.how, pj.ps.n_off,
	)

	pj.n = len(pj.splats)
	if pj.n * 64 > int(pj.g.limits.maxStorageBufferBindingSize) {
		fmt.eprintfln("photos: %d splats need %d MiB in one binding; the adapter binds %d MiB", pj.n, pj.n * 64 >> 20, pj.g.limits.maxStorageBufferBindingSize >> 20)
		return false
	}
	pj.params = make([]Splat_32, pj.n)
	for s, i in pj.splats do pj.params[i] = splat_32(cpu.train_splat_from_packed(s))
	// --photo-renders: the .ply's own f32 fields (0073's loader), not the
	// viewer's packing (8-bit colour clamped to [0, 1], 16-bit scale and
	// rotation), so the renders are the file's and can be set beside Brush's
	if pj.o.renders_dir != "" && pj.o.ply_path != "" {
		c, err := cpu.load_ply_train(pj.o.ply_path)
		if err != "" {
			fmt.eprintfln("photos: --photo-renders: %s: %s; judging the packed copy", pj.o.ply_path, err)
		} else if len(c.splats) != pj.n {
			fmt.eprintfln("photos: --photo-renders: %s holds %d splats, %d loaded; judging the packed copy", pj.o.ply_path, len(c.splats), pj.n)
			cpu.train_capture_destroy(&c)
		} else {
			for s, i in c.splats do pj.params[i] = splat_32(s)
			cpu.train_capture_destroy(&c)
			fmt.println("photos: --photo-renders: judging the .ply's f32 fields, on black as Brush's eval")
		}
	}
	if pj.o.bake_path != "" && !photo_bake_sh(&pj.ps, pj.o.bake_path, pj.extent, pj.params) do return false

	photo_judge_sh(pj) or_return
	black = pj.o.renders_dir != ""
	if pj.o.renders_dir != "" do os.make_directory_all(pj.o.renders_dir)
	pj.st = photo_step_init(pj.g, &pj.ps, pj.params, 0) or_return
	pj.grown = 0
	pj.px = u64(pj.ps.w * pj.ps.h)
	pj.target = wgpu.DeviceCreateBuffer(pj.g.device, &{label = "photo target", usage = {.Storage, .CopySrc, .CopyDst}, size = pj.px * 16})

	photo_judge_photos(pj) or_return
	photo_judge_summary(pj) or_return
	photo_judge_dump(pj) or_return
	return len(pj.judged) == pj.ps.n_held
}

// --photo-sh: the .ply's SH, and each splat's base colour beside them.
@(private = "file")
photo_judge_sh :: proc(pj: ^Photo_Judge) -> bool {
	if pj.o.sh_path != "" {
		tl := time.tick_now()
		err: string
		pj.sh, err = cpu.load_ply_sh(pj.o.sh_path)
		if err != "" {
			fmt.eprintfln("photos: --photo-sh: %s: %s", pj.o.sh_path, err)
			return false
		}
		if len(pj.sh.pos) != pj.n {
			fmt.eprintfln("photos: --photo-sh: %d splats with SH, %d loaded: give the .ply unpruned (no --keep, --cut or --crop)", len(pj.sh.pos), pj.n)
			cpu.sh_destroy(pj.sh)
			return false
		}
		pj.sh_params = make([]Splat_32, pj.n)
		pj.sh_rgb = make([][3]f32, pj.n)
		copy(pj.sh_params, pj.params)
		fmt.printfln("photos: SH degree %d for %d splats read in %.1f s", pj.sh.degree, pj.n, time.duration_seconds(time.tick_since(tl)))
	}
	return true
}

// Each held-out photo rendered and judged: PSNR and SSIM, the splats in
// view, near and far.
@(private = "file")
photo_judge_photos :: proc(pj: ^Photo_Judge) -> bool {
	pj.judged = make([dynamic]Judged, context.temp_allocator)
	pj.pairs = 0
	pj.t0 = time.tick_now()
	for i in pj.ps.order {
		if !pj.ps.held[i] || pj.ps.off[i] do continue
		tl := time.tick_now()
		photo := photo_load(&pj.ps, i) or_continue
		wgpu.QueueWriteBuffer(pj.g.queue, pj.target, 0, raw_data(photo), uint(pj.px * 16))
		delete(photo)
		pj.load_s += time.duration_seconds(time.tick_since(tl))
		tj := time.tick_now()
		cam := photo_camera(&pj.ps, i, pj.extent)
		e := eval(pj.g, &pj.st, pj.target, {cam}, {0}, true)
		if e.pairs > int(pj.st.capacity) && pj.st.capacity < u32(pj.g.limits.maxStorageBufferBindingSize / 4) {
			// a quarter more than this photo wants, for the photos still to come
			want := u32(min(u64(e.pairs) * 5 / 4, u64(max(u32))))
			step_destroy(&pj.st)
			pj.st = photo_step_init(pj.g, &pj.ps, pj.params, want) or_return
			pj.grown += 1
			e = eval(pj.g, &pj.st, pj.target, {cam}, {0}, true)
		}
		j := Judged{i = i, psnr = e.psnr, ssim = e.ssim, fitted = e.fitted}
		if pj.o.renders_dir != "" do write_render(pj.g, &pj.st, &pj.ps, pj.o.renders_dir, pj.m.images[i].name, "")
		if pj.o.sh_path != "" {
			photo_judge_sh_upload(pj.g, &pj.st, &pj.ps, i, pj.sh, pj.sh_params, pj.sh_rgb)
			es := eval(pj.g, &pj.st, pj.target, {cam}, {0}, true)
			j.sh_psnr, j.sh_ssim, j.sh_fitted = es.psnr, es.ssim, es.fitted
			if pj.o.renders_dir != "" do write_render(pj.g, &pj.st, &pj.ps, pj.o.renders_dir, pj.m.images[i].name, "_sh")
			pj.pairs = max(pj.pairs, es.pairs)
			photo_judge_dc_upload(pj.g, &pj.st, pj.params)
		}
		pj.judge_s += time.duration_seconds(time.tick_since(tj))
		pj.pairs = max(pj.pairs, e.pairs)
		n_far, n_near, deepest_now := count_clipped(pj.splats, cam)
		pj.far_total += n_far
		pj.near_total += n_near
		pj.deepest = max(pj.deepest, deepest_now)
		pj.in_view_photos += 1
		if e.views == 1 do append(&pj.judged, j)
		if check.verbose {
			if pj.o.sh_path != "" {
				fmt.printfln("photos: %s  PSNR %.2f dB, SSIM %.4f  |  with SH %.2f dB, %.4f  |  %d beyond far", pj.m.images[i].name, e.psnr, e.ssim, j.sh_psnr, j.sh_ssim, n_far)
			} else {
				fmt.printfln("photos: %s  PSNR %.2f dB, SSIM %.4f  |  %d beyond far", pj.m.images[i].name, e.psnr, e.ssim, n_far)
			}
		}
	}
	return true
}

// The mean scores, the worst and best photo, and the camera's planes.
@(private = "file")
photo_judge_summary :: proc(pj: ^Photo_Judge) -> bool {
	if len(pj.judged) == 0 {
		fmt.eprintln("photos: no photo judged")
		return false
	}
	if pj.pairs > int(pj.st.capacity) {
		fmt.eprintfln("photos: a photo wants %d tile pairs, over the capacity %d: the scores are of clipped renders", pj.pairs, pj.st.capacity)
	}
	for j in pj.judged {
		pj.psnr += j.psnr
		pj.ssim += j.ssim
		pj.sh_psnr += j.sh_psnr
		pj.sh_ssim += j.sh_ssim
	}
	nj := f64(len(pj.judged))
	fitted, sh_fitted: f64
	for j in pj.judged {
		fitted += j.fitted / nj
		sh_fitted += j.sh_fitted / nj
	}
	pj.psnr, pj.ssim, pj.sh_psnr, pj.sh_ssim = pj.psnr / nj, pj.ssim / nj, pj.sh_psnr / nj, pj.sh_ssim / nj
	slice.sort_by(pj.judged[:], proc(a, b: Judged) -> bool { return a.psnr < b.psnr })
	pj.worst, pj.best = pj.judged[0], pj.judged[len(pj.judged) - 1]
	fmt.printfln(
		"photos: %d splats against %d held-out photos: PSNR %.2f dB, SSIM %.4f  |  brightness fitted %.2f dB  |  worst %s %.2f dB, best %s %.2f dB",
		pj.n, len(pj.judged), pj.psnr, pj.ssim, fitted, pj.m.images[pj.worst.i].name, pj.worst.psnr, pj.m.images[pj.best.i].name, pj.best.psnr,
	)
	if pj.o.sh_path != "" {
		fmt.printfln("photos: with the .ply's view-dependent colour (SH degree %d), as its trainer drew it: PSNR %.2f dB (%+.2f), SSIM %.4f (%+.4f)  |  brightness fitted %.2f dB", pj.sh.degree, pj.sh_psnr, pj.sh_psnr - pj.psnr, pj.sh_ssim, pj.sh_ssim - pj.ssim, sh_fitted)
	}
	near, far := cpu.clip_planes(pj.extent, false, 0)
	fmt.printfln(
		"photos: clip planes %.2f .. %.0f m: in view and culled, %.0f splats a photo beyond far, %.0f before near; the deepest in view %.0f m",
		near, far, f64(pj.far_total) / f64(max(pj.in_view_photos, 1)), f64(pj.near_total) / f64(max(pj.in_view_photos, 1)), pj.deepest,
	)
	fmt.printfln(
		"photos: %.1f s: loading %.0f ms a photo, render and judge %.0f ms (SSIM on the CPU); at most %d tile pairs (capacity %d, grown %d times)",
		time.duration_seconds(time.tick_since(pj.t0)), 1000 * pj.load_s / f64(len(pj.judged)), 1000 * pj.judge_s / f64(len(pj.judged)), pj.pairs, pj.st.capacity, pj.grown,
	)
	return true
}

// --photo-dump: the worst and best photos beside their renders.
@(private = "file")
photo_judge_dump :: proc(pj: ^Photo_Judge) -> bool {
	if pj.o.dump_dir != "" {
		os.make_directory_all(pj.o.dump_dir)
		picks := [3]Judged{pj.worst, pj.judged[len(pj.judged) / 2], pj.best}
		tags := [3]string{"worst", "median", "best"}
		for pk, r in picks {
			photo, pok := photo_load(&pj.ps, pk.i)
			if !pok do continue
			wgpu.QueueWriteBuffer(pj.g.queue, pj.target, 0, raw_data(photo), uint(pj.px * 16))
			cam := photo_camera(&pj.ps, pk.i, pj.extent)
			panels := make([dynamic][]u8, context.temp_allocator)
			eval(pj.g, &pj.st, pj.target, {cam}, {0}, false)
			if rgb, rok := render_rgb8(pj.g, &pj.st); rok do append(&panels, rgb)
			if pj.o.sh_path != "" {
				photo_judge_sh_upload(pj.g, &pj.st, &pj.ps, pk.i, pj.sh, pj.sh_params, pj.sh_rgb)
				eval(pj.g, &pj.st, pj.target, {cam}, {0}, false)
				if rgb, rok := render_rgb8(pj.g, &pj.st); rok do append(&panels, rgb)
				photo_judge_dc_upload(pj.g, &pj.st, pj.params)
			}
			ph := make([]u8, pj.px * 3)
			for p, k in photo do for c in 0 ..< 3 do ph[3 * k + c] = u8(clamp(math.round(p[c] * 255), 0, 255))
			append(&panels, ph)
			delete(photo)
			// side by side, one row per image row
			k := len(panels)
			out := make([]u8, int(pj.px) * 3 * k)
			row := pj.ps.w * 3
			for y in 0 ..< pj.ps.h do for pi in 0 ..< k {
				copy(out[(y * k + pi) * row:][:row], panels[pi][y * row:][:row])
			}
			path := fmt.ctprintf("%s/%s_%s.png", pj.o.dump_dir, tags[r], filepath.stem(pj.m.images[pk.i].name))
			// the stride is i32 or ptrdiff_t, by Odin version
			if stbi.write_png(path, i32(pj.ps.w * k), i32(pj.ps.h), 3, raw_data(out), auto_cast (row * k)) == 0 {
				fmt.eprintfln("photos: could not write %s", path)
			} else {
				fmt.printfln("photos: wrote %s (%s)", path, "render, render with SH, photo" if pj.o.sh_path != "" else "render, photo")
			}
			delete(out)
			for p in panels do delete(p)
		}
	}
	return true
}

// The SH render of photo i: its colours from its camera, into the step.
// The step's parameters hold the base colours again after dc_params.
@(private = "file")
photo_judge_sh_upload :: proc(g: ^gpu.Device, st: ^Step, ps: ^Photo_Set, i: int, sh: cpu.Sh_Set, sh_params: []Splat_32, sh_rgb: [][3]f32) {
	c := cpu.colmap_camera_position(ps.model.images[i]) // RUB
	cpu.sh_colours(sh, {f32(c.x), f32(-c.y), f32(-c.z)}, sh_rgb)
	for &p, k in sh_params do p.colour = sh_rgb[k]
	wgpu.QueueWriteBuffer(g.queue, st.tp.params, 0, raw_data(sh_params), uint(len(sh_params) * 64))
}

@(private = "file")
photo_judge_dc_upload :: proc(g: ^gpu.Device, st: ^Step, params: []Splat_32) {
	wgpu.QueueWriteBuffer(g.queue, st.tp.params, 0, raw_data(params), uint(len(params) * 64))
}

// The step's tile pairs grow to the most a photo wants: a low drone
// photo of a dense capture wants more than step_capacity's share
// per splat, and a clipped render would be judged.
@(private = "file")
photo_step_init :: proc(g: ^gpu.Device, ps: ^Photo_Set, params: []Splat_32, pairs: u32) -> (st: Step, ok: bool) {
	st = step_init(g, u32(len(params)), u32(ps.w), u32(ps.h), pairs) or_return
	wgpu.QueueWriteBuffer(g.queue, st.tp.params, 0, raw_data(params), uint(len(params) * 64))
	bg8 := render.BACKGROUND
	bg := [3]f32{f32(bg8.r), f32(bg8.g), f32(bg8.b)} / 255
	if black do bg = {} // --photo-renders: Brush's eval draws on black
	blend_set(g, &st.tb, bg, cpu.ALPHA_MAX_TRAIN)
	return st, true
}

@(private = "file")
Judged :: struct {
	i:              int,
	psnr, ssim:     f64,
	sh_psnr, sh_ssim: f64,
	fitted, sh_fitted: f64, // PSNR, each photo's brightness fitted
}
