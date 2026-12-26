package train

// SCENE.ply (or --from-points) --colmap DIR --recipe triangles --train N
// --export OUT.glb: a mesh of coloured triangles trained on the photos (cpu/tri.odin, train/tri.odin)
// that ends opaque, for an engine to draw as it is.
//
// The photos are train/photos.odin's, held out as for the splats. A step takes a
// photo: the loss's L1 and SSIM, Adam on the vertices, the window a little
// harder than the step before (cpu.tri_sigma). Every 60th of the run, or once all
// photos had their turn if that takes longer (cpu.tri_every), the mesh is
// read back, pruned and subdivided (cpu.tri_refine), each triangle taken a little
// nearer to solid or to gone (cpu.tri_sharpen) and, from three fifths of the run,
// what is left made solid (cpu.tri_floor). From two thirds of
// the run the picture has several samples a pixel, as an engine's anti-aliasing:
// a hard side with one sample a pixel has no slope to learn from. At the end
// what no photo shows half a pixel of is dropped.
//
// Two scores on the held-out photos. "soft" is the picture that was trained.
// "opaque" is what a z-buffer makes of the exported mesh, and the one that
// counts: early in a run it is far below the other, at its end they must meet.
//
// --photo-sky, as for the splats (train/sky.odin, fit_set_sky): where a photo
// shows open sky any triangle costs loss, and fades before the opacity's floor
// rises; the sky is left out of the scores. A triangle opaque in the sky is
// worse than a splat there: nothing shows through it.
//
// The buffers are made anew when the mesh outgrows them, the samples change or a
// photo wants more tile pairs than they hold.

import "core:fmt"
import "core:math"
import "core:math/linalg"
import "core:math/rand"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:time"

import stbi "vendor:stb/image"
import "vendor:wgpu"

import "../cpu"
import "../../owgpu/gpu"
import "../progress"
import "../render"

TRI_MOST :: 3_000_000           // triangles, unless --max-splats says
TRI_SAMPLES_FROM :: 20000       // of cpu.TRI_STEPS: more than one sample a pixel
TRI_SAMPLES_FULL_FROM :: 25000  // all of --tri-samples
TRI_ROOM :: 1.5                 // times what is needed, when buffers are made
TRI_LOG_LINES :: 30
TRI_OPEN_MOST :: 0.1            // of the background, where the exposure is fitted
TRI_COPY_OPEN :: 0.5            // --tri-copy: where the splats let this much light through there is nothing
TRI_AROUND_TURN :: 0.8          // --tri-around: radians round what a photo shows, either way
TRI_AROUND_LIFT :: 0.7          // & up; down, a third of it
TRI_BETWEEN_OF :: 8             // --tri-between: one of its so many nearest neighbours
TRI_BETWEEN_BACK :: 0.25        // of the flight's radius, the furthest back
TRI_CLOSE_ROUNDS :: 2            // --tri-copy: looks for holes when training is over
TRI_COPY_UNSURE :: 0.1          // & where this much, it is not said

Tri_Train_Options :: struct {
	colmap_dir: string,
	long_side:  int,
	steps:      int,
	splats:     string, // a trained .ply to start from; "": COLMAP's points
	export:     string, // OUT.glb or OUT.ply
	most:       int,    // triangles; 0: TRI_MOST
	samples:    int,    // a pixel each way, at the end: 1, 2 or 4
	exposure:   bool,
	sky:        bool,   // --photo-sky
	copy:       bool,   // --tri-copy: trained on pictures of `splats`, not on the photos
	around:     int,    // --tri-around: & on this many a photo from round what it shows
	mend:       string, // --tri-mend: a finished mesh; no training, only its holes are closed
	between:    int,    // --tri-between: & on this many a photo from where none was taken
	hold_out:   cpu.Hold_Out,
	all_photos: bool,
	renders:    string, // a folder for the held-out photos beside the opaque picture; "": none
}

@(private = "file")
Tri_Score :: struct {
	psnr, ssim, fitted: f64,
	photos:             int,
	sky:                f64, // of the open sky, the share the triangles cover; mean over the photos that show any
	sky_photos:         int,
	in_psnr, in_ssim:   f64, // where the splats are solid, if asked for
	in_photos:          int,
	in_share:           f64, // of the pixels
}

@(private = "file")
Tri_Run :: struct {
	g:       ^gpu.Device,
	o:       Tri_Train_Options,
	extent:  f32,
	ps:      Photo_Set,
	used:    [dynamic]int,
	held:    [dynamic]int,
	rgb:     [][]u8,
	sky:     []cpu.Sky_View, // --photo-sky: where each photo shows open sky; nil: not asked for
	extra:   []cpu.Project_Camera, // --tri-between: their cameras; in used, rgb & open they come after the photos
	open:    []cpu.Sky_View, // --tri-copy: where the splats show nothing solid, in the photos trained on & those held out
	splats:  []Splat_32, // --tri-copy: what it is copied from
	radius:  f64,
	mesh:    cpu.Tri_Mesh,
	most:    int,
	st:      Tri_Step,
	made:    bool, // st is
	pairs:   int,  // the most a photo wanted since the last refine
	clipped: int,  // steps whose photo wanted more than there was room for
	look:    cpu.Tri_Look,
	log:     wgpu.Buffer, // per step since the last refine: the loss, and the pair args
	loss:    f64,
	losses:  int,
}

@(private = "file")
tri_run_destroy :: proc(run: ^Tri_Run) {
	if run.made do tri_step_destroy(&run.st)
	gpu.release_buffer(run.log)
	cpu.tri_mesh_destroy(&run.mesh)
	sky_free(run.sky)
	sky_free(run.open)
	for r in run.rgb do delete(r)
	delete(run.rgb)
	delete(run.used)
	delete(run.held)
	delete(run.extra)
	delete(run.splats)
	photo_set_destroy(&run.ps)
}

tri_train :: proc(g: ^gpu.Device, extent: f32, o: Tri_Train_Options) -> bool {
	if !g.has_float_atomics {
		fmt.eprintln("triangles: the adapter has no f32 atomics")
		return false
	}
	run_state := Tri_Run{g = g, o = o, extent = extent}
	run := &run_state
	defer tri_run_destroy(run)
	tri_run_photos(run) or_return
	return tri_run_mend(run) if o.mend != "" else tri_run_train(run)
}

@(private = "file")
tri_run_photos :: proc(run: ^Tri_Run) -> bool {
	run.ps = photo_set_init(run.o.colmap_dir, run.o.long_side, run.o.hold_out) or_return
	ps := &run.ps
	fmt.printfln(
		"photos: %d in %s at %d x %d (%d to train, %d held out: %s; %d badly posed left out)",
		len(ps.model.images), ps.images, ps.w, ps.h, ps.n_used, ps.n_held, ps.how, ps.n_off,
	)
	for i in ps.order do if !ps.off[i] do append(&run.held if ps.held[i] else &run.used, i)
	if n := len(run.held); n > PHOTO_SCORE_MOST {
		for k in 0 ..< PHOTO_SCORE_MOST do run.held[k] = run.held[k * n / PHOTO_SCORE_MOST]
		resize(&run.held, PHOTO_SCORE_MOST)
	}
	if len(run.used) == 0 || len(run.held) == 0 {
		fmt.eprintln("photos: training needs photos to train on and held-out photos to judge")
		return false
	}
	mean: [3]f64
	for i in run.used do mean += cpu.colmap_camera_position(ps.model.images[i])
	mean /= f64(len(run.used))
	for i in run.used do run.radius = max(run.radius, 1.1 * linalg.length(cpu.colmap_camera_position(ps.model.images[i]) - mean))
	run.rgb = make([][]u8, len(ps.model.images))
	all := slice.concatenate([][]int{run.used[:], run.held[:]})
	defer delete(all)
	t0 := time.tick_now()
	if !photo_cache_load(ps, all, run.rgb) {
		fmt.eprintln("photos: a photo could not be read (above)")
		return false
	}
	fmt.printfln("photos: %d decoded in %.1f s", len(all), time.duration_seconds(time.tick_since(t0)))
	if run.o.sky {
		sky_make_for(ps) or_return
		run.sky = sky_load(ps) or_return
		n := 0
		for v in run.sky do if v.mask != nil do n += 1
		fmt.printfln("photos: open sky is kept empty (--photo-sky): %d of %d photos show some; it is left out of their scores", n, len(run.sky))
	}
	if run.o.all_photos {
		append(&run.used, ..run.held[:])
		fmt.println("photos: --all-photos: the held-out ones train too, so their scores are not held out")
	}

	run.most = min(run.o.most if run.o.most > 0 else TRI_MOST, tri_cap(run.g))
	if run.o.splats != "" {
		c, err := cpu.load_ply_train(run.o.splats)
		if err != "" {
			fmt.eprintfln("triangles: %s: %s", run.o.splats, err)
			return false
		}
		defer cpu.train_capture_destroy(&c)
		if run.o.mend != "" {
			f, ferr := cpu.mesh_file_read(run.o.mend)
			defer cpu.mesh_file_destroy(&f)
			if ferr != "" {
				fmt.eprintfln("triangles: %s: %s", run.o.mend, ferr)
				return false
			}
			run.mesh = cpu.tri_from_file(f)
			fmt.printfln("triangles: the %d of %s; only its holes are closed, nothing is trained", len(run.mesh.index), run.o.mend)
			return tri_run_copy(run, c.splats)
		}
		run.mesh = cpu.tri_from_splats(c.splats, run.most)
		fmt.printfln("triangles: %d of the %d splats of %s as triangles, those of opacity %.1f and more; at most %d triangles", len(run.mesh.index), len(c.splats), run.o.splats, cpu.TRI_SPLAT_LEAST, run.most)
		if len(run.mesh.index) == 0 {
			fmt.eprintln("triangles: no splat to start from")
			return false
		}
		return !run.o.copy || tri_run_copy(run, c.splats)
	}
	run.mesh = cpu.tri_from_points(ps.model.points, max(run.most / 2, 1))
	fmt.printfln(
		"triangles: %d of COLMAP's %d points as triangles in their surface (opacity %.2f); at most %d triangles%s",
		len(run.mesh.index), len(ps.model.points), cpu.TRI_INIT_OPACITY, run.most, ", what the adapter binds" if run.most == tri_cap(run.g) else "",
	)
	return len(run.mesh.index) > 0
}

// Photo i's camera, or past the photos that of a picture nobody took.
@(private = "file")
tri_run_camera :: proc(run: ^Tri_Run, i: int) -> cpu.Project_Camera {
	n := len(run.ps.model.images)
	return photo_camera(&run.ps, i, run.extent) if i < n else run.extra[i - n]
}

// Cameras from which nothing was photographed, for each photo to train on so many.
// --tri-between: somewhere between it & one of its neighbours, & up to
// TRI_BETWEEN_BACK of the flight's radius further back. --tri-around: looking at
// something the photo shows from up to TRI_AROUND_TURN beside it, higher or a
// little lower, 0.7 to 2 times as far away: where one who looks at the model
// stands. A gap that opens only from there no photo shows. Their pictures are the
// splats', as all are, without what is nearer than any photo was taken from (or
// half the way to what they look at): there the splats have their fog.
@(private = "file")
tri_run_between :: proc(run: ^Tri_Run, seed: u64) {
	photos := len(run.used) - len(run.extra)
	views := make([]cpu.Mat4, photos)
	defer delete(views)
	for i, k in run.used[:photos] do views[k] = photo_camera(&run.ps, i, run.extent).view
	eyes := make([]cpu.Vec3, photos)
	defer delete(eyes)
	up: cpu.Vec3 // the photos' own, together: a model need not stand upright
	for v, k in views {
		eyes[k] = cpu.view_eye(v)
		up += {v[1, 0], v[1, 1], v[1, 2]}
	}
	rng := rand.create(seed)
	gen := rand.default_random_generator(&rng)
	for &e, j in run.extra {
		k := j % photos
		e = photo_camera(&run.ps, run.used[k], run.extent)
		o := cpu.view_neighbour(views, k, TRI_BETWEEN_OF, rand.int_max(TRI_BETWEEN_OF, gen))
		back := rand.float32(gen) * TRI_BETWEEN_BACK * f32(run.radius)
		e.view = cpu.view_between(views[k], views[o], rand.float32_range(0.2, 0.8, gen), back)
		// what is nearer than it went back is behind where photos were taken from:
		// no photo shows it, & the splats have their fog there
		e.near = max(e.near, back)
		if j >= photos * run.o.between do if target, found := tri_run_target_of(run.splats, e, views[k], 2 * f32(run.radius), gen); found {
			e.view = cpu.view_around(eyes[k], target, up, rand.float32_range(-1, 1, gen) * TRI_AROUND_TURN, rand.float32_range(-0.3, 1, gen) * TRI_AROUND_LIFT, rand.float32_range(0.7, 2, gen))
			eye := cpu.view_eye(e.view)
			clear := 0.5 * linalg.length(target - eye)
			for o in eyes do clear = min(clear, linalg.length(o - eye))
			e.near = max(photo_camera(&run.ps, run.used[k], run.extent).near, clear)
		}
		cam := cpu.colmap_camera(run.ps.model, run.ps.model.images[run.used[k]].camera_id)^
		e.proj = cpu.colmap_proj(cam, run.ps.w, run.ps.h, e.near, e.far)
	}
}

// Something solid in the middle of what a camera sees, no further than `far`.
@(private = "file")
tri_run_target_of :: proc(splats: []Splat_32, cam: cpu.Project_Camera, view: cpu.Mat4, far: f32, gen: rand.Generator) -> (at: cpu.Vec3, ok: bool) {
	for _ in 0 ..< 2000 {
		s := splats[rand.int_max(len(splats), gen)]
		if s.opacity_logit < 0 do continue
		p := cpu.Vec3(s.pos)
		t := view * [4]f32{p.x, p.y, p.z, 1}
		if t.z > -cam.near || t.z < -far do continue
		c := cam.proj * t
		if abs(c.x) < 0.6 * c.w && abs(c.y) < 0.6 * c.w do return p, true
	}
	return
}

// Photo i as the loss's target, with where it shows sky.
@(private = "file")
tri_run_target :: proc(run: ^Tri_Run, i: int, tgt: [][4]f32) {
	photo_to_target(run.rgb[i], tgt)
	if run.open != nil && run.open[i].mask != nil do photo_sky_to_target(run.open[i], run.ps.w, run.ps.h, tgt)
	else if run.sky != nil && i < len(run.sky) do photo_sky_to_target(run.sky[i], run.ps.w, run.ps.h, tgt)
}

// --tri-copy: in place of every photo trained on, the splats from its camera. A
// triangle has one colour, a photo what the sun did that moment: where a roof
// shone it is brown in one & white in the next, no triangle does for both, & they
// came out as shards. The splats' base colour is one a place, in all pictures,
// & so is their brightness. Where they let most of the light through is open, as
// the sky is; where some, nobody knows. Where they are solid that goes before a
// sky mask, which now & then takes a white wall for sky. The held-out photos
// stay photos. Tried: photos where they agree with the splats, for their detail;
// the shards came back.
@(private = "file")
tri_run_copy :: proc(run: ^Tri_Run, splats: []cpu.Train_Splat) -> bool {
	g := run.g
	px := run.ps.w * run.ps.h
	photos, n := len(run.used), len(run.ps.model.images)
	if len(splats) * 64 > int(photo_binding_limit(g)) {
		fmt.eprintfln("triangles: --tri-copy: %d splats need %d MiB in one binding; the adapter binds %d MiB", len(splats), len(splats) * 64 >> 20, photo_binding_limit(g) >> 20)
		return false
	}
	run.splats = make([]Splat_32, len(splats))
	for s, i in splats do run.splats[i] = splat_32(s)
	if k := photos * (run.o.between + run.o.around); k > 0 {
		run.extra = make([]cpu.Project_Camera, k)
		rgb := make([][]u8, n + k)
		copy(rgb, run.rgb)
		for &x in rgb[n:] do x = make([]u8, 3 * px)
		delete(run.rgb)
		run.rgb = rgb
		for j in 0 ..< k do append(&run.used, n + j)
		tri_run_between(run, 23)
	}
	run.open = make([]cpu.Sky_View, len(run.rgb))
	for i in run.used do run.open[i] = {w = run.ps.w, h = run.ps.h, mask = make([]u8, px)}
	held := make([dynamic]int, 0, len(run.held)) // but for those that --all-photos trains on too
	defer delete(held)
	for i in run.held do if run.open[i].mask == nil {
		run.open[i] = {w = run.ps.w, h = run.ps.h, mask = make([]u8, px)}
		append(&held, i)
	}
	st := photo_step_init(g, &run.ps, run.splats, 0) or_return
	defer step_destroy(&st)
	t0 := time.tick_now()
	tri_run_draw(run, &st, held[:], photos_stay = true) or_return
	open, unsure := tri_run_draw(run, &st, run.used[:]) or_return
	all := f64(len(run.used) * px)
	fmt.printfln(
		"triangles: --tri-copy: trained on the splats as the %d photos' cameras see them%s, drawn in %.1f s  |  %.1f%% of that open, %.1f%% neither open nor solid & left out",
		photos, fmt.tprintf(" & %d from where no photo was taken", len(run.extra)) if len(run.extra) > 0 else "", time.duration_seconds(time.tick_since(t0)), 100 * f64(open) / all, 100 * f64(unsure) / all,
	)
	return true
}

// The splats from picture i's camera, into got: colours, or depths (blend_set).
// st is made anew if they want more tile pairs than it has.
@(private = "file")
tri_run_look :: proc(run: ^Tri_Run, st: ^Step, i: int, depths: bool, got: [][4]f32) -> bool {
	g := run.g
	bg8 := render.BACKGROUND
	args: [4]u32
	for {
		blend_set(g, &st.tb, [3]f32{f32(bg8.r), f32(bg8.g), f32(bg8.b)} / 255, cpu.ALPHA_MAX_TRAIN, depths = depths)
		project_set_camera(g, &st.tp, tri_run_camera(run, i))
		enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
		step_encode(st, enc, nil, true)
		gpu.submit_wait(g, enc)
		gpu.read_rows(g, st.pair_args, args[:]) or_return
		if args[2] <= st.capacity || st.capacity >= u32(photo_binding_limit(g) / 4) do break
		want := u32(min(u64(args[2]) * 5 / 4, u64(max(u32)))) // & some for the photos still to come
		step_destroy(st)
		st^ = photo_step_init(g, &run.ps, run.splats, want) or_return
	}
	return gpu.read_rows(g, st.tb.image, got)
}

// The splats as the pictures `which` see them, into run.rgb & run.open; how many
// pixels are open, & how many neither that nor solid. photos_stay: only into
// run.open, for the score of what is held out.
@(private = "file")
tri_run_draw :: proc(run: ^Tri_Run, st: ^Step, which: []int, photos_stay := false) -> (open, unsure: int, ok: bool) {
	w, h := run.ps.w, run.ps.h
	bg8 := render.BACKGROUND
	bg := [3]f32{f32(bg8.r), f32(bg8.g), f32(bg8.b)} / 255
	got := make([][4]f32, w * h)
	defer delete(got)
	for i, n in which {
		tri_run_look(run, st, i, false, got) or_return
		mask := run.open[i].mask
		for p, k in got {
			T := clamp(p.a, 0, 1)
			mask[k] = cpu.SKY_NONE
			if T > TRI_COPY_UNSURE {
				mask[k] = cpu.SKY_YES if T > TRI_COPY_OPEN else cpu.SKY_EDGE_VALUE
				open += int(T > TRI_COPY_OPEN)
				unsure += int(T <= TRI_COPY_OPEN)
			}
			if !photos_stay do for c in 0 ..< 3 do run.rgb[i][3 * k + c] = u8(clamp((p[c] - T * bg[c]) / max(1 - T, 1e-3), 0, 1) * 255 + 0.5)
		}
		if sky := run.sky[i] if run.sky != nil && i < len(run.sky) else {}; sky.mask != nil {
			for y in 0 ..< h do for x in 0 ..< w {
				if sky.mask[y * sky.h / h * sky.w + x * sky.w / w] == cpu.SKY_YES && mask[y * w + x] != cpu.SKY_NONE do mask[y * w + x] = cpu.SKY_YES
			}
		}
		progress.count("copy", n + 1, len(which))
	}
	return open, unsure, true
}

// Holes closed (cpu/tri_fill.odin), in every picture trained on. Those nobody
// took are taken anew first, from other places: a hole they showed so far had
// its chance, & one that they did not show is found only from elsewhere.
@(private = "file")
tri_run_fill :: proc(run: ^Tri_Run, s: int, closing := false) -> bool {
	g := run.g
	t0 := time.tick_now()
	st := photo_step_init(g, &run.ps, run.splats, 0) or_return
	defer step_destroy(&st)
	photos := len(run.used) - len(run.extra)
	if len(run.extra) > 0 {
		tri_run_between(run, u64(s))
		tri_run_draw(run, &st, run.used[photos:]) or_return
	}
	px := run.ps.w * run.ps.h
	splats, drawn := make([][4]f32, px), make([][4]f32, px)
	defer delete(splats)
	defer delete(drawn)
	all, own: cpu.Tri_Fill_Stats // own: from where the photos were taken, the same places each time
	look := run.look
	look.background = {}
	first := len(run.mesh.index)
	filled: cpu.Tri_Filled
	defer delete(filled)
	near := make([]cpu.Tri_Near, len(run.used))
	defer {
		for n in near do delete(n.px)
		delete(near)
	}
	for i, k in run.used {
		tri_run_look(run, &st, i, true, splats) or_return
		tri_set(g, &run.st, tri_run_camera(run, i), look, depths = true)
		enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
		tri_encode(&run.st, enc, .Opaque)
		gpu.submit_wait(g, enc)
		gpu.read_rows(g, run.st.image, drawn) or_return
		fs := cpu.tri_fill(&run.mesh, &filled, k, cpu.tri_camera(tri_run_camera(run, i)), run.ps.w, run.ps.h, splats, drawn, run.rgb[i], closing)
		near[k] = cpu.tri_near(cpu.tri_camera(tri_run_camera(run, i)), run.ps.w, run.ps.h, splats, drawn, run.rgb[i])
		all = {all.solid + fs.solid, all.open + fs.open, all.thick + fs.thick, all.tris + fs.tris}
		if k < photos do own = {solid = own.solid + fs.solid, open = own.open + fs.open}
		progress.count("holes", k + 1, len(run.used))
	}
	why := cpu.tri_fill_judge(&run.mesh, first, near, photos, closing)
	if len(run.mesh.index) > max(run.most, first) do resize(&run.mesh.index, max(run.most, first))
	put := len(run.mesh.index) - first
	cpu.tri_drop_unused(&run.mesh)
	cpu.tri_reach(&run.mesh)
	fmt.printfln(
		"train: %s: holes in %.2f%% of what the splats have solid (%.3f%% from the photos' places), & in %.2f%% where they are too thick to put one, over %d pictures%s; %d triangles put there of %d, %d went for want of photos that show a surface there, %d for what they hid, %d for doing no good; in %.0f s",
		"training is over" if closing else fmt.tprintf("step %5d", s), 100 * f64(all.open) / f64(max(all.solid, 1)), 100 * f64(own.open) / f64(max(own.solid, 1)), 100 * f64(all.thick) / f64(max(all.solid, 1)), len(run.used), " (those nobody took taken anew)" if len(run.extra) > 0 else "", put, all.tris, why.unsure, why.hides, why.no_good, time.duration_seconds(time.tick_since(t0)),
	)
	return tri_run_buffers(run, tri_samples_at(run, s + 1))
}

@(private = "file")
tri_samples_at :: proc(run: ^Tri_Run, s: int) -> int {
	x := s * cpu.TRI_STEPS / run.o.steps
	if x < TRI_SAMPLES_FROM do return 1
	return run.o.samples if x >= TRI_SAMPLES_FULL_FROM else min(2, run.o.samples)
}

// The buffers for the mesh as it is, with room, and ss samples; the mesh in
// them. Those there are stay if they do.
@(private = "file")
tri_run_buffers :: proc(run: ^Tri_Run, ss: int) -> bool {
	nt, nv := len(run.mesh.index), len(run.mesh.verts)
	// more samples: the same triangles over more tiles
	pairs := run.pairs
	if run.made && ss != int(run.st.ss) do pairs = pairs * ss * ss / int(run.st.ss * run.st.ss)
	if run.made && nt <= int(run.st.cap_tris) && nv <= int(run.st.cap_verts) && ss == int(run.st.ss) && f64(pairs) * 1.1 <= f64(run.st.capacity) {
		tri_upload(run.g, &run.st, run.mesh)
		return true
	}
	exposure: [][8]f32
	defer delete(exposure)
	if run.made {
		if run.o.exposure {
			exposure = make([][8]f32, run.st.fit.slots + 1)
			gpu.read_rows(run.g, run.st.fit.exposure, exposure) or_return
		}
		tri_step_destroy(&run.st)
	}
	run.made = true
	room := int(photo_binding_limit(run.g))
	ct := min(int(TRI_ROOM * f64(nt)) + 1024, max(run.most, nt))
	cv := min(int(TRI_ROOM * f64(nv)) + 1024, room / 32)
	cp := min(max(int(TRI_ROOM * f64(pairs)), 12 * ct, 1 << 18), room / 4)
	if ss * ss * run.ps.w * run.ps.h * 16 > room {
		fmt.eprintfln("triangles: %d x %d samples a pixel at %d x %d are more than the adapter binds: fewer --tri-samples, or a smaller --photo-size", ss, ss, run.ps.w, run.ps.h)
		return false
	}
	run.st = tri_step_init(run.g, u32(ct), u32(cv), u32(run.ps.w), u32(run.ps.h), u32(ss), u32(cp), len(run.ps.model.images) if run.o.exposure else 0) or_return
	if run.o.exposure do fit_set_open_most(run.g, &run.st.fit, TRI_OPEN_MOST)
	if exposure != nil do wgpu.QueueWriteBuffer(run.g.queue, run.st.fit.exposure, 0, raw_data(exposure), uint(len(exposure) * 32))
	tri_upload(run.g, &run.st, run.mesh)
	return true
}

@(private = "file")
TRI_BACKGROUND := [3]f64{f64(render.BACKGROUND.r), f64(render.BACKGROUND.g), f64(render.BACKGROUND.b)} / 255

@(private = "file")
tri_run_train :: proc(run: ^Tri_Run) -> bool {
	g, steps := run.g, run.o.steps
	every := cpu.tri_every(steps, len(run.used))
	if passes := steps / len(run.used); passes < 12 do fmt.printfln("train: %d steps are %d passes over the photos, and the mesh is refined after each: at least 12 (%d steps), better 50, make a good one", steps, passes, 12 * len(run.used))
	run.log = wgpu.DeviceCreateBuffer(g.device, &{label = "tri log", usage = {.MapRead, .CopyDst}, size = u64(every) * 32})
	sigma := cpu.TRI_SIGMA_SPLATS if run.o.splats != "" else 1.0
	run.look = {alpha_max = cpu.ALPHA_MAX_TRAIN, sigma = sigma}
	tri_run_buffers(run, 1) or_return
	rng := rand.create(11)
	gen := rand.default_random_generator(&rng)
	order := slice.clone(run.used[:])
	defer delete(order)
	rand.shuffle(order, gen) // once: so any len(order) steps on end are all the photos, a refine's record of them
	px := run.ps.w * run.ps.h
	tgt := make([][4]f32, px)
	defer delete(tgt)
	tri_run_target(run, order[0], tgt)
	fmt.printfln(
		"train: %d steps on %d photos, cameras' radius %.2f m; a refine every %d steps, growing to step %d, opaque by step %d, up to %d x %d samples a pixel from step %d; position rate at first %.3f of a triangle",
		steps, len(run.used), run.radius, every, steps * cpu.TRI_GROW_UNTIL / cpu.TRI_STEPS, steps * cpu.TRI_SOLID_UNTIL / cpu.TRI_STEPS, run.o.samples, run.o.samples,
		steps * TRI_SAMPLES_FROM / cpu.TRI_STEPS, cpu.TRI_LR_POSITION,
	)
	tri_report(run, "before") or_return
	t0 := time.tick_now()
	scoring: f64
	sums: cpu.Tri_Refine_Stats
	log_every := max(steps / TRI_LOG_LINES / every, 1) * every
	for s in 1 ..= steps {
		i := order[(s - 1) % len(order)]
		run.look.sigma = cpu.tri_sigma(s, steps, sigma)
		// any colour, another every step: what is left open must cost something in
		// front of a dark ground too. Over the splats' near black it did not, and
		// the ground went
		bg, sky: [3]f32
		for &c in bg do c = rand.float32(gen)
		run.look.background = {f64(bg.r), f64(bg.g), f64(bg.b)}
		if run.sky != nil || run.open != nil {
			for &c in sky do c = rand.float32(gen)
			fit_set_sky(g, &run.st.fit, true, bg, sky)
		}
		wgpu.QueueWriteBuffer(g.queue, run.st.fit.target, 0, raw_data(tgt), uint(px * 16))
		tri_set(g, &run.st, tri_run_camera(run, i), run.look, i, cpu.TRI_SEEN, sky)
		tri_set_adam(g, &run.st, cpu.tri_lr_position(s, steps), cpu.TRI_LR_LOGIT, cpu.tri_lr_colour(s, steps))
		if run.o.exposure do fit_set_exposure(g, &run.st.fit, i + 1)
		enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
		tri_encode(&run.st, enc, .Train)
		at := u64((s - 1) % every) * 32
		wgpu.CommandEncoderCopyBufferToBuffer(enc, run.st.fit.loss_out, 0, run.log, at, 4)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, run.st.pair_args, 0, run.log, at + 16, 16)
		gpu.submit_wait(g, enc)
		// the next photo while the GPU runs this step
		if s < steps do tri_run_target(run, order[s % len(order)], tgt)
		wgpu.DevicePoll(g.device, true)
		progress.count("mesh", s, steps)

		if s % every == 0 || s == steps do tri_run_read_log(run, (s - 1) % every + 1) or_return
		if cpu.tri_refine_due(s, steps, len(run.used)) {
			rs := tri_run_refine(run, s, gen) or_return
			sums = {sums.faint + rs.faint, sums.unseen + rs.unseen, sums.large + rs.large, sums.lone + rs.lone, sums.split + rs.split, rs.tris, rs.verts}
			if rs.tris == 0 {
				fmt.eprintfln("triangles: none is left at step %d", s)
				return false
			}
			if x := s * cpu.TRI_STEPS / steps; run.splats != nil && x >= cpu.TRI_SOLID_UNTIL && x < cpu.TRI_FILL_UNTIL {
				tri_run_fill(run, s) or_return
				tri_run_target(run, order[s % len(order)], tgt) // it can be another picture now
			}
		}
		if s % log_every == 0 || s == steps {
			el := time.duration_seconds(time.tick_since(t0)) - scoring
			fmt.printfln(
				"train: step %5d/%d  loss %.5f (mean of the last %d)  |  %d triangles, %d vertices; since the last line %d faint, %d unseen, %d large and %d of one photo gone, %d made four  |  sigma %.3f, opacity from %.2f  |  %.0f s, %.0f ms a step",
				s, steps, run.loss / f64(max(run.losses, 1)), run.losses, len(run.mesh.index), len(run.mesh.verts), sums.faint, sums.unseen, sums.large, sums.lone, sums.split,
				run.look.sigma, run.look.floor, el, 1000 * el / f64(s),
			)
			run.loss, run.losses = 0, 0
			sums = {}
		}
		if s % PHOTO_SCORE_EVERY == 0 && s < steps {
			ts := time.tick_now()
			tri_report(run, fmt.tprintf("step %d", s)) or_return
			scoring += time.duration_seconds(time.tick_since(ts))
		}
	}
	secs := time.duration_seconds(time.tick_since(t0)) - scoring
	tri_run_finish(run) or_return
	if run.splats != nil do tri_run_close(run) or_return
	tri_report(run, "after ", run.o.renders, true) or_return
	fmt.printfln("train: %d steps in %.1f s (%.1f ms a step, the refines in it, the scores not)", steps, secs, 1000 * secs / f64(steps))
	if run.clipped > 0 do fmt.eprintfln("train: %d steps wanted more tile pairs than there was room for: their pictures were clipped", run.clipped)
	return tri_run_export(run)
}

@(private = "file")
tri_run_export :: proc(run: ^Tri_Run) -> bool {
	if err := cpu.tri_export(run.mesh, run.o.export); err != "" {
		fmt.eprintfln("export: %s: %s", run.o.export, err)
		return false
	}
	fmt.printfln("export: %d triangles, %d vertices -> %s", len(run.mesh.index), len(run.mesh.verts), os.get_absolute_path(run.o.export, context.temp_allocator) or_else run.o.export)
	return true
}

@(private = "file")
tri_run_read_log :: proc(run: ^Tri_Run, k: int) -> bool {
	size := u64(k) * 32
	gpu.map_wait(run.g, run.log, size) or_return
	rows := wgpu.BufferGetConstMappedRangeSlice(run.log, 0, uint(k), [8]u32)
	run.pairs = 0
	for r in rows {
		run.loss += f64(transmute(f32)r[0])
		run.losses += 1
		run.pairs = max(run.pairs, int(r[6]))
		if r[6] > run.st.capacity do run.clipped += 1
	}
	wgpu.BufferUnmap(run.log)
	return true
}

@(private = "file")
tri_run_refine :: proc(run: ^Tri_Run, s: int, gen: rand.Generator) -> (rs: cpu.Tri_Refine_Stats, ok: bool) {
	steps := run.o.steps
	x := s * cpu.TRI_STEPS / steps
	weight, size, seen := tri_download(run.g, &run.st, &run.mesh) or_return
	defer delete(weight)
	defer delete(seen)
	defer delete(size)
	next := cpu.tri_floor(s, steps)
	solid := run.look.floor == 0 && next > 0 // from here on
	rs = cpu.tri_refine(&run.mesh, weight, size, seen, {
		prune     = x > cpu.TRI_PRUNE_FROM,
		under     = cpu.tri_prune_under(s, steps),
		share     = cpu.tri_prune_share(steps, len(run.used)),
		faint     = 0.5 if solid else cpu.TRI_FAINT,
		faint_share = 0.5,
		faint_keep = cpu.TRI_SOLID_KEEP if solid else 0,
		sharpen   = cpu.tri_sharpen(s, steps, len(run.used)),
		size_most = cpu.TRI_SIZE_MOST * f64(max(run.ps.w, run.ps.h)),
		grow      = cpu.tri_grow(s, steps, len(run.used)),
		cap_tris  = run.most,
		cap_verts = int(photo_binding_limit(run.g) / 32),
		floor     = run.look.floor,
		next      = next,
	}, gen)
	run.look.floor = next
	if rs.tris == 0 do return rs, true
	return rs, tri_run_buffers(run, tri_samples_at(run, s + 1))
}

// Every training photo looked at once more; what none shows TRI_PRUNE_LAST of a
// pixel of goes, and what only one shows.
@(private = "file")
tri_run_finish :: proc(run: ^Tri_Run) -> bool {
	tri_clear_record(run.g, &run.st)
	run.look.background = TRI_BACKGROUND
	for i in run.used {
		tri_set(run.g, &run.st, tri_run_camera(run, i), run.look, i, cpu.TRI_SEEN)
		enc := wgpu.DeviceCreateCommandEncoder(run.g.device, nil)
		tri_encode(&run.st, enc, .Record)
		gpu.submit_wait(run.g, enc, true)
	}
	weight, size, seen := tri_download(run.g, &run.st, &run.mesh) or_return
	defer delete(weight)
	defer delete(seen)
	defer delete(size)
	rs := cpu.tri_refine(&run.mesh, weight, size, seen, {prune = true, under = cpu.TRI_PRUNE_LAST, share = 1, faint_share = 1, size_most = math.F64_MAX, floor = run.look.floor, next = run.look.floor}, {})
	fmt.printfln("train: at the end %d triangles that no photo shows or only one does went, %d are left", rs.unseen + rs.faint + rs.lone, rs.tris)
	if rs.tris == 0 do return false
	return tri_run_buffers(run, int(run.st.ss))
}

// What opened since the last refine that looked (cpu/tri_fill.odin, closing).
@(private = "file")
tri_run_close :: proc(run: ^Tri_Run) -> bool {
	for n in 1 ..= TRI_CLOSE_ROUNDS do tri_run_fill(run, run.o.steps + n, true) or_return
	return true
}

// --tri-mend: as at the end of a training, without one.
@(private = "file")
tri_run_mend :: proc(run: ^Tri_Run) -> bool {
	run.look = {alpha_max = cpu.ALPHA_MAX_TRAIN, sigma = cpu.tri_sigma(1, 1, cpu.TRI_SIGMA_SPLATS), floor = cpu.TRI_FLOOR_END, background = TRI_BACKGROUND}
	tri_run_buffers(run, run.o.samples) or_return
	tri_report(run, "before", "", true) or_return
	tri_run_close(run) or_return
	tri_report(run, "after ", run.o.renders, true) or_return
	return tri_run_export(run)
}

// The held-out photos, soft and opaque.
@(private = "file")
tri_report :: proc(run: ^Tri_Run, when_: string, renders := "", last := false) -> bool {
	// neither goes into the record: what a held-out photo shows of a triangle must
	// not decide whether it is kept
	soft := tri_score(run, .Look, "") or_return
	hard := tri_score(run, .Opaque, renders, last && run.open != nil) or_return
	fmt.printfln(
		"train: %s held out (%d photos) opaque, as an engine draws it: PSNR %.2f dB, SSIM %.4f  |  brightness fitted %.2f dB  |  soft, as trained: %.2f dB, %.4f%s",
		when_, hard.photos, hard.psnr, hard.ssim, hard.fitted, soft.psnr, soft.ssim,
		fmt.tprintf("  |  triangles cover %.1f%% of the open sky", 100 * hard.sky) if hard.sky_photos > 0 else "",
	)
	// of a scene that was cropped the photos show more than there is to draw
	if hard.in_photos > 0 do fmt.printfln("train: inside the scene (%.0f%% of the held-out photos, where the splats are solid) opaque: PSNR %.2f dB, SSIM %.4f", 100 * hard.in_share, hard.in_psnr, hard.in_ssim)
	return true
}

@(private = "file")
tri_score :: proc(run: ^Tri_Run, what: Tri_Encode, renders: string, inside := false) -> (sc: Tri_Score, ok: bool) {
	w, h := run.ps.w, run.ps.h
	px := w * h
	got := make([][4]f32, px)
	img, tgt := make([][3]f64, px), make([][3]f64, px)
	defer delete(got)
	defer delete(img)
	defer delete(tgt)
	look := run.look
	look.background = TRI_BACKGROUND
	if renders != "" do os.make_directory_all(renders)
	for i in run.held {
		tri_set(run.g, &run.st, tri_run_camera(run, i), look)
		enc := wgpu.DeviceCreateCommandEncoder(run.g.device, nil)
		tri_encode(&run.st, enc, what)
		gpu.submit_wait(run.g, enc)
		gpu.read_rows(run.g, run.st.image, got) or_return
		// the sky and its edge black in both, as photo_score has them, and in
		// no mean; the photo's own pixels
		view := run.sky[i] if run.sky != nil else {}
		se, covered: f64
		n_sky := 0
		own_x, own_y := make([dynamic][3]f64, 0, px), make([dynamic][3]f64, 0, px)
		defer delete(own_x)
		defer delete(own_y)
		for k in 0 ..< px {
			img[k], tgt[k] = {}, {}
			if view.mask != nil {
				if v := photo_sky_w(view.mask[k / w * view.h / h * view.w + k % w * view.w / w]); v < 1 {
					if v == 0 {
						n_sky += 1
						covered += 1 - f64(got[k].a)
					}
					continue
				}
			}
			for c in 0 ..< 3 {
				img[k][c] = clamp(f64(got[k][c]), 0, 1)
				tgt[k][c] = f64(run.rgb[i][3 * k + c]) / 255
				se += (img[k][c] - tgt[k][c]) * (img[k][c] - tgt[k][c])
			}
			append(&own_x, img[k])
			append(&own_y, tgt[k])
		}
		sc.psnr += 10 * math.log10(1 / max(se / f64(3 * max(len(own_x), 1)), 1e-12))
		sc.ssim += cpu.loss_l1_ssim(img, tgt, w, h).ssim
		if len(own_x) > 0 do sc.fitted += cpu.psnr_fitted(own_x[:], own_y[:])
		sc.photos += 1
		if inside do tri_score_inside(run, i, img, tgt, &sc)
		if n_sky > 0 {
			sc.sky += covered / f64(n_sky)
			sc.sky_photos += 1
		}
		if renders != "" {
			out := make([]u8, px * 6)
			defer delete(out)
			for y in 0 ..< h do for x in 0 ..< w do for c in 0 ..< 3 {
				out[3 * (2 * y * w + x) + c] = u8(clamp(got[y * w + x][c], 0, 1) * 255 + 0.5)
				out[3 * (2 * y * w + w + x) + c] = run.rgb[i][3 * (y * w + x) + c]
			}
			path := fmt.ctprintf("%s/%s.png", renders, filepath.stem(filepath.base(run.ps.model.images[i].name)))
			if stbi.write_png(path, i32(2 * w), i32(h), 3, raw_data(out), auto_cast (6 * w)) == 0 do fmt.eprintfln("photos: could not write %s", path)
		}
	}
	n := f64(sc.photos)
	sc.psnr, sc.ssim, sc.fitted = sc.psnr / n, sc.ssim / n, sc.fitted / n
	if sc.sky_photos > 0 do sc.sky /= f64(sc.sky_photos)
	if m := f64(sc.in_photos); m > 0 do sc.in_psnr, sc.in_ssim, sc.in_share = sc.in_psnr / m, sc.in_ssim / m, sc.in_share / m
	return sc, true
}

// The same picture where the splats the mesh is of are solid (run.open), into
// sc.in_*; img and tgt are not kept. The rest is made black in both, where SSIM
// is 1, and that is taken out of its mean again.
@(private = "file")
tri_score_inside :: proc(run: ^Tri_Run, i: int, img, tgt: [][3]f64, sc: ^Tri_Score) {
	mask := run.open[i].mask
	if mask == nil do return
	se: f64
	n := 0
	for k in 0 ..< len(img) {
		if mask[k] != cpu.SKY_NONE {
			img[k], tgt[k] = {}, {}
			continue
		}
		d := img[k] - tgt[k]
		se += d.r * d.r + d.g * d.g + d.b * d.b
		n += 1
	}
	if n < len(img) / 100 do return // hardly in this photo
	share := f64(n) / f64(len(img))
	sc.in_psnr += 10 * math.log10(1 / max(se / f64(3 * n), 1e-12))
	sc.in_ssim += 1 - (1 - cpu.loss_l1_ssim(img, tgt, run.ps.w, run.ps.h).ssim) / share
	sc.in_share += share
	sc.in_photos += 1
}
