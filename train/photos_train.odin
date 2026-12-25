package train

// --colmap DIR --train N (N > 0) --export OUT: the capture trained on the
// photos (stage 6, next step 3). Every splat of the file draws; those inside
// --cut train and the rest stay frozen (fit_freeze: Adam skips them),
// so the neighbours the photos see still cover and colour them. Only the
// splats inside the cut are written, with base colour only (sandtable draws
// no SH; with --sh-degree their SH too). Which splats train is fixed at the start: one that moves out of
// the cut still trains and is still written.
//
// The photos are train/photos.odin's: every 8th by name held out, the badly posed
// left out, the rest trained on, one a step, shuffled every round. All of
// them are decoded once, in threads, at the training size as 8-bit RGB (a
// 4K JPEG takes about as long to decode and scale as a step); a step turns
// the next photo into the loss's f32 target while the GPU runs this one.
//
// The capture is already trained (Brush, 30,000 steps), so the position's
// rate falls log-linearly from 1.6e-5 to 1.6e-6 times the cameras' radius,
// the tail of 3DGS's schedule; 3DGS's radius is 1.1 times the farthest
// training camera from their mean. The other rates are 3DGS's. --photo-lr
// scales them all, the position's schedule too.
//
// The held-out photos are scored before, every PHOTO_SCORE_EVERY steps (when
// the cut is also written beside the export, OUT_5000.ply and so on, as
// Brush keeps its exports) and after:
// PSNR and SSIM over the whole photo, and PSNR over the pixels the cut's own
// splats cover (at least half, drawn with every frozen splat transparent,
// once at the start): the frozen neighbours cap the whole photo's gain, and
// the cut is what sandtable gets. Every 8th training photo (PHOTO_PROBE) is
// scored beside them, whole photo only: the gap between the two says
// whether training fits the scene or each photo.
//
// --photo-exposure: each training photo's gain and offset per channel,
// fitted every step it is drawn to the render (fit_set_exposure) and
// used relative to the photos' mean, so the splats need not bend to one
// photo's brightness but still carry what the photos share. The held-out and
// training-photo scores use none: sandtable draws without one. The log gives
// their spread over the photos seen.
//
// --from-points (max_splats > 0): the splats come from COLMAP's points
// (cpu.points_to_splats) and densify by 3DGS-MCMC (cpu/mcmc.odin). Every
// buffer holds max_splats; the first `live` draw and train. Adam runs only on
// the splats a view sees, with MCMC's regularisers and its noise on the
// nearly transparent; every MCMC_REFINE_EVERY steps from MCMC_REFINE_START to
// 5/6 of the run, the parameters and Adam's moments are read back, the dead
// moved onto live splats picked by opacity and the live grown by 5% up to the
// cap (cpu.mcmc_refine), and written back. No cut: the whole scene trains and
// is written. The position's rate is 3DGS's whole schedule, 1.6e-4 to 1.6e-6
// times the cameras' radius.
//
// --recipe mcmc with a capture (max_splats > 0, not from_points): the same
// densification on splats that are already trained. The regularisers fade
// what the photos do not need, floaters first, and every refine moves the
// splats that died (opacity at or under 0.005) onto live ones, where the
// scene is. The position keeps a trained capture's slow schedule, and the
// noise with it. The count stays the capture's unless --max-splats asks for
// more.
//
// What is written with --sh-degree N: OUT.ply holds the base colour as
// trained and the SH beside it, as Brush's export; the checkpoints and LOD
// levels too. --bake (or --bake-repair N) also writes OUT_baked.ply, the SH
// averaged into the base colour, for sandtable, which draws no SH.

import "core:fmt"
import "core:math"
import "core:math/linalg"
import "core:math/rand"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:sync"
import "core:thread"
import "core:time"

import "vendor:wgpu"

import "../cpu"
import "../../owgpu/gpu"
import "../progress"
import "../render"

PHOTO_LR_POSITION_START :: 1.6e-5 // times the cameras' radius
PHOTO_LR_POSITION_END :: 1.6e-6
PHOTO_SCORE_EVERY :: 5000
PHOTO_PAIRS_HEADROOM :: 1.25 // over the most tile pairs a photo wants at the start: splats grow
PHOTO_FROZEN_LOGIT :: -30    // a frozen splat's opacity for the cut's cover: drawn as nothing
PHOTO_COVER :: 0.5           // a pixel is the cut's where its splats cover this much
PHOTO_PROBE :: 4             // of every PHOTO_HOLD_OUT training photos by name, this one is scored too
PHOTO_MCMC_LR_POSITION_START :: 1.6e-4 // --from-points: 3DGS's schedule from the start
PHOTO_MCMC_PAIRS_PER_SPLAT :: 6        // --from-points: tile pairs held per splat of the cap (home's capture wants 2.8)
PHOTO_SCORE_MOST :: 96                 // of a pass or a list held out, this many are scored, evenly spaced: a score of all of them takes minutes
PHOTO_REFINE_LOG_EVERY :: 10           // refines between log lines

// 0075, --lod-*: Brush's splat-count reduction after training (cpu/lod.odin)
Lod_Score :: enum {
	Sensitivity, // Brush's (lod.rs, PUP 3D-GS)
	Footprint,   // --keep's: opacity times footprint
}

Lod_Options :: struct {
	levels:       int, // cuts; 0: none
	keep:         f64, // the share a level keeps
	splats:       int, // > 0: one cut to this count, held there through the repair
	refine_steps: int, // repair steps a level
	refine_set:   bool,
	score:        Lod_Score,
}

Photo_Score :: struct {
	psnr, ssim: f64, // the whole photo, mean over the photos
	fitted:     f64, // PSNR of the whole photo, its brightness fitted (cpu.psnr_fitted)
	psnr_cut:   f64, // the cut's pixels, mean over the photos that show any
	photos:     int,
	cut_photos: int,
	sky:        f64, // of the light of the open sky, the share the splats hold back; mean over the photos that show any
	sky_photos: int,
	pairs:      int, // the most tile pairs a photo wanted
}

// Decodes the photos in list into rgb (indexed by image), in threads.
@(private)
photo_cache_load :: proc(ps: ^Photo_Set, list: []int, rgb: [][]u8) -> bool {
	Work :: struct {
		ps:     ^Photo_Set,
		list:   []int,
		rgb:    [][]u8,
		next:   int,
		failed: bool,
	}
	w := Work{ps = ps, list = list, rgb = rgb}
	worker :: proc(w: ^Work) {
		for {
			k := sync.atomic_add(&w.next, 1)
			if k >= len(w.list) do return
			i := w.list[k]
			px, ok := photo_load_rgb8(w.ps, i)
			if !ok {
				sync.atomic_store(&w.failed, true)
				continue
			}
			w.rgb[i] = px
		}
	}
	nt := clamp(os.get_processor_core_count(), 1, 16)
	threads := make([]^thread.Thread, nt)
	defer delete(threads)
	for &t in threads do t = thread.create_and_start_with_poly_data(&w, worker)
	for t in threads {
		thread.join(t)
		thread.destroy(t)
	}
	return !w.failed
}

// The step's splats against the photos in idx. masks (per image, nil for
// none): the cut's pixels. sky (per image, nil for none): what a photo shows of
// it and its edge is left out of the scores, and how much is drawn before it
// is counted.
@(private = "file")
photo_score :: proc(g: ^gpu.Device, st: ^Step, ps: ^Photo_Set, idx: []int, rgb: [][]u8, masks: [][]u8, extent: f32, sky: []cpu.Sky_View = nil) -> (sc: Photo_Score) {
	px := int(st.w * st.h)
	size := u64(px) * 16 + 16
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "photo score readback", usage = {.MapRead, .CopyDst}, size = size})
	defer gpu.release_buffer(rb)
	img := make([][3]f64, px)
	tgt := make([][3]f64, px)
	out := make([]bool, px)
	defer delete(img)
	defer delete(tgt)
	defer delete(out)
	for i in idx {
		project_set_camera(g, &st.tp, photo_camera(ps, i, extent))
		enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
		step_encode(st, enc, nil, true)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, st.tb.image, 0, rb, 0, u64(px) * 16)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, st.pair_args, 0, rb, u64(px) * 16, 16)
		gpu.submit_wait(g, enc)
		if !gpu.map_wait(g, rb, size) do continue
		bytes := wgpu.BufferGetConstMappedRange(rb, 0, uint(size))
		a := ([^][4]f32)(&bytes[0])[:px]
		sc.pairs = max(sc.pairs, int(([^]u32)(&bytes[px * 16])[2]))
		p := rgb[i]
		se, se_cut: f64
		n_cut, n_sky, n_out := 0, 0, 0
		before_sky: f64
		m := masks[i] if masks != nil else nil
		view := sky[i] if sky != nil else {}
		for k in 0 ..< px {
			if view.mask != nil {
				w := photo_sky_w(view.mask[k / int(st.w) * view.h / int(st.h) * view.w + k % int(st.w) * view.w / int(st.w)])
				if w == 0 {
					n_sky += 1
					before_sky += 1 - f64(a[k].a)
				}
				out[k] = w < 1
				if out[k] {
					img[k], tgt[k] = {}, {}
					n_out += 1
					continue
				}
			}
			e: f64
			for c in 0 ..< 3 {
				img[k][c] = clamp(f64(a[k][c]), 0, 1) // as the photo: a render over 1 shows as 1
				tgt[k][c] = f64(p[3 * k + c]) / 255
				d := img[k][c] - tgt[k][c]
				e += d * d
			}
			se += e
			if m != nil && m[k] != 0 {
				se_cut += e
				n_cut += 1
			}
		}
		wgpu.BufferUnmap(rb)
		own := max(px - n_out, 1) // the photo without its sky
		sc.psnr += 10 * math.log10(1 / max(se / f64(3 * own), 1e-12))
		sc.ssim += cpu.loss_l1_ssim(img, tgt, int(st.w), int(st.h)).ssim
		if n_out > 0 { // the sky, black in both, is not to be fitted
			j := 0
			for k in 0 ..< px do if !out[k] {
				img[j], tgt[j] = img[k], tgt[k]
				j += 1
			}
		}
		sc.fitted += cpu.psnr_fitted(img[:own], tgt[:own])
		if n_sky > 0 {
			sc.sky += before_sky / f64(n_sky)
			sc.sky_photos += 1
		}
		sc.photos += 1
		if n_cut > 0 {
			sc.psnr_cut += 10 * math.log10(1 / max(se_cut / f64(3 * n_cut), 1e-12))
			sc.cut_photos += 1
		}
	}
	if sc.photos > 0 {
		sc.psnr /= f64(sc.photos)
		sc.ssim /= f64(sc.photos)
		sc.fitted /= f64(sc.photos)
	}
	if sc.sky_photos > 0 do sc.sky /= f64(sc.sky_photos)
	if sc.cut_photos > 0 do sc.psnr_cut /= f64(sc.cut_photos)
	return
}

// OUT.ply's checkpoint at step s: OUT_s.ply
@(private = "file")
checkpoint_path :: proc(export: string, s: int) -> string {
	ext := filepath.ext(export)
	return fmt.tprintf("%s_%d%s", export[:len(export) - len(ext)], s, ext)
}

// OUT.ply's baked twin: OUT_baked.ply
@(private = "file")
baked_path :: proc(export: string) -> string {
	ext := filepath.ext(export)
	return fmt.tprintf("%s_baked%s", export[:len(export) - len(ext)], ext)
}

PHOTO_PLACE_LR :: 2e-4
PHOTO_PLACE_STEPS :: 40 // --photo-poses: a held-out photo's, before it is first judged; a quarter of them each time after

// OUT.ply's cameras: OUT_images.txt
@(private = "file")
poses_path :: proc(export: string) -> string {
	ext := filepath.ext(export)
	return fmt.tprintf("%s_images.txt", export[:len(export) - len(ext)])
}

// photo_train's flags, as the command line gives them (see the usage); the
// caller sets every field.
Photo_Train_Options :: struct {
	colmap_dir:       string,      // the COLMAP text model
	long_side:        int,         // the photos' long side, px
	steps:            int,         // --train N
	cut:              cpu.Cut,     // which splats train; none: all
	export:           string,      // OUT.ply or OUT.spz
	lr_scale:         f64,         // every Adam rate times this; 1: as trained
	exposure:         bool,        // --photo-exposure: a gain and offset per photo
	exposure_from:    int,         // --photo-exposure-from: after this many steps
	solid:            f64,         // --photo-solid: its price (cpu/blend.odin); 0: none
	poses:            bool,        // --photo-poses: each photo's camera corrected (cpu/pose.odin)
	hold_out:         cpu.Hold_Out, // --hold-out, --hold-out-video
	sky:              bool,        // --photo-sky: open sky is kept empty (train/sky.odin)
	bake_path:        string,      // the .ply whose SH become the base colour (--photo-bake-sh); "": none
	from_points:      bool,        // the splats are COLMAP's points, not a capture
	max_splats:       int,         // > 0: densify up to this (--from-points, or --recipe mcmc on a capture)
	opacity_reg:      f64,         // -1: the recipe's default
	noise_lr:         f64,         // -1: the recipe's default
	sh_degree:        int,         // --sh-degree: SH trained beside the colour, 0: none
	recipe:           cpu.Recipe,  // the recipe that densifies
	min_scale_factor: f64,         // --recipe brush's 3D filter; 0: off
	bake:             bool,        // --bake: OUT_baked.ply too, the SH averaged into the base colour
	bake_repair:      int,         // --bake-repair: steps after the SH bake (implies bake)
	all_photos:       bool,        // --all-photos: the held-out photos train too
	capture:          string,      // the source .ply, if it is one
	lod:              Lod_Options, // --lod-*: cuts after training
	save_every:       int,         // --save-every: OUT.resume every this many steps; 0: PHOTO_SCORE_EVERY
	resume:           bool,        // --resume: go on from OUT.resume (train/resume.odin)
}

// photo_train's state, from the photos to the last write. Its stages
// (photo_run_*) fill it in order; photo_run_destroy frees what they made.
// (Package-wide for train/resume.odin, which saves and restores it.)
@(private)
Photo_Run :: struct {
	g:      ^gpu.Device,
	o:      Photo_Train_Options,
	splats: []cpu.Packed_Splat,
	extent: f32,

	// the photos
	ps:                 Photo_Set,
	m:                  ^cpu.Colmap_Model,
	used, held, probe:  [dynamic]int,       // train on, held out and scored, the training score's
	all:                []int,              // used then held
	rgb:                [][]u8,             // each photo, decoded once
	sky:                []cpu.Sky_View,     // --photo-sky: where each shows open sky; nil: not asked for
	radius:             f64,                // 1.1 times the farthest training camera from their mean
	order:              []int,              // used, shuffled each pass
	tgt:                [][4]f32,           // the next step's target
	step_photo:         []i32,              // the photo each step trained on (0057)

	// the splats
	mcmc, brush, mini:  bool,               // densifies; Brush's recipe; its Adam-mini over SH
	live, n, n_train:   int,                // drawn, slots (the cap), training
	frozen:             []bool,
	params:             []Splat_32,
	cap_sh:             []f32,              // a .ply capture's SH, training's layout, or nil
	cap_degree:         int,
	bg:                 [3]f32,
	w, h:               u32,
	px:                 int,

	// the GPU
	st:                 Step,
	shs:                Sh,
	rfr:                Refine,
	pose:               Pose_Sum,
	f:                  Fit,
	masks:              [][]u8,             // the cut's pixels in each held-out photo
	adam:               cpu.Adam,
	lr0, lr1:           f64,                // the position's rate at the first and last step
	seen:               []bool,             // the photos stepped on, for the exposure line
	erb, lrb:           wgpu.Buffer,        // exposure and step-log readbacks
	log_every:          int,
	lsize:              u64,

	// Brush's recipe
	median_size:        f64,
	box_centre, box_extent: [3]f64,         // the prune's box, from the last refine
	bref:               cpu.Brush_Refine,
	bsum:               cpu.Brush_Refine_Stats,
	brefines, brefines_logged: int,
	bref_ms:            f64,
	floors:             cpu.Floor_Cameras,  // the 3D filter's cameras
	floor_factor:       f64,
	floor_on:           bool,               // the splats carry a floor now: from the first refine to 90%

	// 3DGS-MCMC's refine
	refines, refines_logged: int,
	rsum:               cpu.Refine_Stats,
	refine_ms:          f64,
	sh_moves:           cpu.Refine_Moves,

	// generators: the photos' order is the context's (rng, set by photo_train)
	rng, refine_rng, bg_rng: rand.Default_Random_State,
	refine_gen, bg_gen: rand.Generator,

	// the run's results
	clipped:            int,                // steps that wanted more tile pairs than the capacity
	nf_last:            cpu.Nonfinite,
	nf_reported:        bool,
	before, tbefore:    Photo_Score,
	after, tafter:      Photo_Score,
	full, tfull:        Photo_Score,        // the LOD level before
	t1:                 time.Tick,
	secs:               f64,
}

@(private = "file")
photo_run_destroy :: proc(run: ^Photo_Run) {
	cpu.refine_moves_destroy(&run.sh_moves)
	delete(run.step_photo)
	delete(run.tgt)
	delete(run.order)
	gpu.release_buffer(run.lrb)
	gpu.release_buffer(run.erb)
	delete(run.seen)
	pose_sum_destroy(&run.pose)
	fit_destroy(&run.f)
	cpu.brush_floor_cameras_destroy(&run.floors)
	cpu.brush_refine_destroy(&run.bref)
	for mk in run.masks do delete(mk)
	delete(run.masks)
	if run.st.refine != nil do refine_destroy(&run.rfr)
	if run.o.sh_degree > 0 do sh_destroy(&run.shs)
	step_destroy(&run.st)
	delete(run.cap_sh)
	delete(run.params)
	delete(run.all)
	sky_free(run.sky)
	for r in run.rgb do delete(r)
	delete(run.rgb)
	delete(run.frozen)
	delete(run.probe)
	delete(run.held)
	delete(run.used)
	photo_set_destroy(&run.ps)
}

photo_train :: proc(g: ^gpu.Device, splats: []cpu.Packed_Splat, extent: f32, o: Photo_Train_Options) -> bool {
	if !g.has_float_atomics {
		fmt.eprintln("photos: the adapter has no f32 atomics")
		return false
	}
	run_state := Photo_Run{g = g, o = o, splats = splats, extent = extent}
	run := &run_state
	defer photo_run_destroy(run)
	photo_run_photos(run) or_return
	photo_run_params(run) or_return
	photo_run_step(run) or_return
	photo_run_masks(run) or_return
	if !run.o.resume do photo_run_score_before(run) or_return // a resume has the saved scores
	photo_run_optimizer(run) or_return
	// every rand call from here on draws from this stream: the order of the
	// photos, shuffled each pass
	run.rng = rand.create(11)
	context.random_generator = rand.default_random_generator(&run.rng)
	photo_run_begin(run)
	run.t1 = time.tick_now()
	first := 0
	if run.o.resume do first = resume_load(run) or_return
	photo_run_train(run, first) or_return
	run.secs = time.duration_seconds(time.tick_since(run.t1))
	if run.brush do blend_set(run.g, &run.st.tb, run.bg, cpu.ALPHA_MAX_TRAIN)
	photo_run_place_held(run) or_return
	run.after = photo_score(run.g, &run.st, &run.ps, run.held[:], run.rgb, run.masks, run.extent, run.sky)
	run.tafter = photo_score(run.g, &run.st, &run.ps, run.probe[:], run.rgb, nil, run.extent, run.sky)
	photo_report("after ", run.after, run.tafter, &run.before, &run.tbefore, run.masks != nil)
	progress.say({stage = "score", done = run.o.steps, total = run.o.steps, score = photo_score_said(run.after)})
	photo_clip_line(run.g, &run.st, &run.ps, run.held[:], run.extent) or_return
	if run.o.lod.levels > 0 do photo_run_lod(run) or_return
	fmt.printfln("train: %d steps in %.1f s (%.1f ms a step, scoring and the log included)", run.o.steps, run.secs, 1000 * run.secs / f64(run.o.steps))
	if run.clipped > 0 do fmt.eprintfln("train: %d steps wanted more tile pairs than the capacity %d: their images were clipped", run.clipped, run.st.capacity)
	if run.mcmc do fmt.printfln("train: %d live splats of the cap %d", run.st.tp.live, run.n)
	photo_nonfinite_log(run.g, &run.f, &run.ps, run.step_photo, run.extent, &run.nf_last, &run.nf_reported, true)
	photo_write(run, run.o.export) or_return
	if run.o.poses do photo_poses_write(&run.ps, poses_path(run.o.export)) or_return
	if run.st.sh != nil && (run.o.bake || run.o.bake_repair > 0) {
		photo_run_bake(run) or_return
		run.st.sh = nil // in the base colour now
		photo_write(run, baked_path(run.o.export)) or_return
	}
	// done: nothing left to resume
	if rp := resume_path(run.o.export); os.exists(rp) && os.remove(rp) == nil do fmt.printfln("train: %s removed: the run is done", rp)
	return true
}

// The bytes a splat takes in the largest of training's per-splat buffers:
// 64 (its parameters, and their gradients, m and v), or with SH its
// SH_TRAIN_FLOATS coefficients (180). Each buffer is one binding.
photo_splat_bytes :: proc(sh_degree: int) -> int {
	return max(64, int(sh_bytes(1))) if sh_degree > 0 else 64
}

// What one buffer may hold and bind on this device.
photo_binding_limit :: proc(g: ^gpu.Device) -> u64 {
	return min(g.limits.maxStorageBufferBindingSize, g.limits.maxBufferSize)
}

// The most splats training's buffers hold on this device: --from-points'
// default cap is lowered to this (lavapipe binds 128 MiB: 2.1 M splats,
// 745 K with SH), where Brush's 10 M would need 610 MiB.
photo_splat_cap :: proc(g: ^gpu.Device, sh_degree: int) -> int {
	return int(photo_binding_limit(g) / u64(photo_splat_bytes(sh_degree)))
}

// The photos: the set, which train, which are held out and which probe the
// training score; which splats train; the cameras' radius; every photo
// decoded once.
@(private = "file")
photo_run_photos :: proc(run: ^Photo_Run) -> bool {
	ok: bool
	run.ps, ok = photo_set_init(run.o.colmap_dir, run.o.long_side, run.o.hold_out)
	if !ok do return false
	run.m = &run.ps.model
	fmt.printfln(
		"photos: %d in %s at %d x %d (%d to train, %d held out: %s; %d badly posed left out)",
		len(run.m.images), run.ps.images, run.ps.w, run.ps.h, run.ps.n_used, run.ps.n_held, run.ps.how, run.ps.n_off,
	)
	run.mcmc = run.o.max_splats > 0
	run.live = len(run.splats)
	// n: the buffers' splats; with --from-points the cap
	run.n = max(run.o.max_splats, run.live) if run.mcmc else run.live
	if run.n > photo_splat_cap(run.g, run.o.sh_degree) {
		fmt.eprintfln(
			"photos: %d splats need %d MiB in one binding; the adapter binds %d MiB, %d splats (--max-splats)",
			run.n, run.n * photo_splat_bytes(run.o.sh_degree) >> 20, photo_binding_limit(run.g) >> 20, photo_splat_cap(run.g, run.o.sh_degree),
		)
		return false
	}
	fmt.printfln("photos: the adapter binds %d MiB in one buffer; %d splats take %d MiB", run.g.limits.maxStorageBufferBindingSize >> 20, run.n, run.n * 64 >> 20)
	for i in run.ps.order {
		if run.ps.off[i] do continue
		append(&run.held if run.ps.held[i] else &run.used, i)
	}
	if n := len(run.held); n > PHOTO_SCORE_MOST && run.o.hold_out != {} {
		for k in 0 ..< PHOTO_SCORE_MOST do run.held[k] = run.held[k * n / PHOTO_SCORE_MOST]
		resize(&run.held, PHOTO_SCORE_MOST)
		fmt.printfln("photos: of the %d held out, %d evenly spaced are scored", n, PHOTO_SCORE_MOST)
	}
	for i, k in run.used do if k % PHOTO_HOLD_OUT == PHOTO_PROBE do append(&run.probe, i)
	if len(run.used) == 0 || len(run.held) == 0 {
		fmt.eprintln("photos: training needs photos to train on and held-out photos to judge")
		return false
	}

	// what trains: the cut's splats
	run.frozen = make([]bool, run.n)
	run.n_train = 0
	for s, k in run.splats {
		run.frozen[k] = !run.mcmc && !cpu.inside_cut_splat(run.o.cut, s)
		if !run.frozen[k] do run.n_train += 1
	}
	if run.mcmc do run.n_train = run.n // the slots past the live: not frozen, not yet drawn
	if run.n_train == 0 {
		fmt.eprintln("photos: no splat inside the cut")
		return false
	}
	if run.mcmc {
		from := "from COLMAP's points" if run.o.from_points else "of the capture"
		if run.n > run.live do fmt.printfln("photos: %d splats %s train, densifying up to %d (%s)", run.live, from, run.n, "Brush's recipe" if run.o.recipe == .Brush else "3DGS-MCMC")
		else do fmt.printfln("photos: all %d splats %s train, the dead moved to where they are needed, none added (3DGS-MCMC; --max-splats N adds)", run.live, from)
	} else if run.n_train < run.n {
		fmt.printfln("photos: %d of %d splats inside the cut train (%.1f%%); the rest draw, frozen", run.n_train, run.n, 100 * f64(run.n_train) / f64(run.n))
	} else {
		fmt.printfln("photos: all %d splats train (no --cut)", run.n)
	}

	// 3DGS's radius: 1.1 times the farthest training camera from their mean
	mean: [3]f64
	for i in run.used do mean += cpu.colmap_camera_position(run.m.images[i])
	mean /= f64(len(run.used))
	for i in run.used do run.radius = max(run.radius, linalg.length(cpu.colmap_camera_position(run.m.images[i]) - mean))
	run.radius *= 1.1

	// the photos, decoded once
	tl := time.tick_now()
	run.rgb = make([][]u8, len(run.m.images))
	run.all = slice.concatenate([][]int{run.used[:], run.held[:]})
	if !photo_cache_load(&run.ps, run.all, run.rgb) {
		fmt.eprintln("photos: a photo could not be read (above)")
		return false
	}
	fmt.printfln(
		"photos: %d decoded in %.1f s, %.2f GB as 8-bit RGB",
		len(run.all), time.duration_seconds(time.tick_since(tl)), f64(len(run.all) * run.ps.w * run.ps.h * 3) / 1e9,
	)
	if run.o.sky {
		sky_make_for(&run.ps) or_return // where they are missing
		run.sky = sky_load(&run.ps) or_return
		n := 0
		for v in run.sky do if v.mask != nil do n += 1
		fmt.printfln("photos: open sky is kept empty (--photo-sky): %d of %d photos show some; it is left out of their scores", n, len(run.sky))
	}
	// 0069, --all-photos: the held-out photos train too, as Brush's export of a
	// mission trained on every photo; they are still scored, as a training score
	if run.o.all_photos {
		append(&run.used, ..run.held[:])
		fmt.printfln("photos: --all-photos: all %d good photos train; the %d \"held out\" below train too, so their scores are not held out", len(run.used), len(run.held))
	}
	return true
}

// The splats as training holds them: from the packing, or a .ply capture's
// f32 fields and SH; the free slots past them; --photo-bake-sh.
@(private = "file")
photo_run_params :: proc(run: ^Photo_Run) -> bool {
	run.params = make([]Splat_32, run.n)
	for s, i in run.splats do run.params[i] = splat_32(cpu.train_splat_from_packed(s))
	// 0073: a capture from a .ply trains from its f32 fields and its SH, not
	// from the viewer's 32-byte packing (8-bit colour and opacity, 16-bit
	// scale and rotation, no SH)
	run.cap_degree = 0
	if run.o.capture != "" {
		c, err := cpu.load_ply_train(run.o.capture)
		if err != "" {
			fmt.eprintfln("photos: %s: %s", run.o.capture, err)
			return false
		}
		if len(c.splats) != run.live {
			fmt.eprintfln("photos: %s holds %d splats, %d loaded: training from the packed copy", run.o.capture, len(c.splats), run.live)
			cpu.train_capture_destroy(&c)
		} else {
			for s, i in c.splats do run.params[i] = splat_32(s)
			run.cap_sh, run.cap_degree = c.rest, c.degree
			delete(c.splats)
			fmt.printfln(
				"photos: the capture trains from its .ply's f32 fields (0073), not the 8-bit packing%s",
				fmt.tprintf(", with its SH of degree %d", run.cap_degree) if run.cap_degree > 0 && run.o.sh_degree > 0 else (fmt.tprintf("; its SH (degree %d) dropped: no --sh-degree", run.cap_degree) if run.cap_degree > 0 else ""),
			)
		}
	}
	// the slots past the live: never drawn, until a refine copies a splat there
	for i in run.live ..< run.n do run.params[i] = {rot = {0, 0, 0, 1}, opacity_logit = PHOTO_FROZEN_LOGIT}
	if run.o.bake_path != "" && !photo_bake_sh(&run.ps, run.o.bake_path, run.extent, run.params) do return false
	bg8 := render.BACKGROUND
	run.bg = [3]f32{f32(bg8.r), f32(bg8.g), f32(bg8.b)} / 255
	run.w, run.h = u32(run.ps.w), u32(run.ps.h)
	run.px = int(run.w * run.h)
	return true
}

// The training step, sized for the most tile pairs a photo wants (with
// --from-points, for the cap); SH beside it; Brush's refine record.
@(private = "file")
photo_run_step :: proc(run: ^Photo_Run) -> bool {
	// Tile pairs: the most any photo wants now, with headroom, from one
	// forward pass per photo (a step past its capacity draws a clipped image;
	// the log says if one did).
	capacity: u32
	if run.o.from_points {
		limit := run.g.limits.maxStorageBufferBindingSize / 4
		capacity = u32(min(u64(run.n) * PHOTO_MCMC_PAIRS_PER_SPLAT, limit, u64(max(u32))))
		fmt.printfln("photos: tile pairs: capacity %d (%d per splat of the cap, binding limit %d)", capacity, PHOTO_MCMC_PAIRS_PER_SPLAT, limit)
	} else {
		t0 := time.tick_now()
		st0 := step_init(run.g, u32(run.n), run.w, run.h) or_return
		defer step_destroy(&st0)
		wgpu.QueueWriteBuffer(run.g.queue, st0.tp.params, 0, raw_data(run.params), uint(run.n * 64))
		blend_set(run.g, &st0.tb, run.bg, cpu.ALPHA_MAX_TRAIN)
		prb := wgpu.DeviceCreateBuffer(run.g.device, &{label = "photo pairs", usage = {.MapRead, .CopyDst}, size = u64(len(run.all)) * 16})
		defer gpu.release_buffer(prb)
		for i, k in run.all {
			project_set_camera(run.g, &st0.tp, photo_camera(&run.ps, i, run.extent))
			enc := wgpu.DeviceCreateCommandEncoder(run.g.device, nil)
			step_encode(&st0, enc, nil, true)
			wgpu.CommandEncoderCopyBufferToBuffer(enc, st0.pair_args, 0, prb, u64(k) * 16, 16)
			gpu.submit_wait(run.g, enc, true)
		}
		most := 0
		if !gpu.map_wait(run.g, prb, u64(len(run.all)) * 16) do return false
		pa := wgpu.BufferGetConstMappedRangeSlice(prb, 0, uint(len(run.all)) * 4, u32)
		for k in 0 ..< len(run.all) do most = max(most, int(pa[k * 4 + 2]))
		wgpu.BufferUnmap(prb)
		limit := run.g.limits.maxStorageBufferBindingSize / 4
		// room for the splats --recipe mcmc may add
		grow := f64(run.n) / f64(max(run.live, 1))
		capacity = u32(min(u64(f64(most) * PHOTO_PAIRS_HEADROOM * grow), limit, u64(max(u32))))
		fmt.printfln("photos: at most %d tile pairs a photo; capacity %d (%.2fx, binding limit %d); %.1f s", most, capacity, PHOTO_PAIRS_HEADROOM * grow, limit, time.duration_seconds(time.tick_since(t0)))
	}

	run.st = step_init(run.g, u32(run.n), run.w, run.h, capacity) or_return
	run.st.tp.live = u32(run.live)
	blend_set(run.g, &run.st.tb, run.bg, cpu.ALPHA_MAX_TRAIN)
	// 0059: SH beside the colour, baked into it at the end
	if run.o.sh_degree > 0 {
		run.shs = sh_init(run.g, &run.st.tp, run.o.sh_degree) or_return
		run.st.sh = &run.shs
		if run.cap_sh != nil {
			// 0073: the capture's SH as the start, up to --sh-degree
			k := cpu.sh_train_coeffs(min(run.o.sh_degree, run.cap_degree))
			for i in 0 ..< run.live do for j in 3 * k ..< cpu.SH_TRAIN_FLOATS do run.cap_sh[i * cpu.SH_TRAIN_FLOATS + j] = 0
			wgpu.QueueWriteBuffer(run.g.queue, run.shs.sh, 0, raw_data(run.cap_sh), uint(len(run.cap_sh) * 4))
			// the scores before training draw it too
			sh_set_step(run.g, run.st.sh, run.st.tp.live, min(run.o.sh_degree, run.cap_degree), 0, cpu.adam_default(1), 1, false)
		}
	}
	// 0062, --recipe brush: Brush's refine record, logged at the refine lines
	// (its refine, which acts on it, is 0063)
	if run.mcmc && run.o.recipe == .Brush {
		run.rfr = refine_init(run.g, &run.st) or_return
		run.st.refine = &run.rfr
	}
	return true
}

// With a cut: the pixels its own splats cover in each held-out photo, the
// frozen made transparent; the splats as they are written back after.
@(private = "file")
photo_run_masks :: proc(run: ^Photo_Run) -> bool {
	// the cut's pixels in each held-out photo: frozen splats transparent
	if run.n_train < run.n {
		mp := slice.clone(run.params)
		defer delete(mp)
		for &p, k in mp do if run.frozen[k] do p.opacity_logit = PHOTO_FROZEN_LOGIT
		wgpu.QueueWriteBuffer(run.g.queue, run.st.tp.params, 0, raw_data(mp), uint(run.n * 64))
		run.masks = make([][]u8, len(run.m.images))
		rb := wgpu.DeviceCreateBuffer(run.g.device, &{label = "photo cover readback", usage = {.MapRead, .CopyDst}, size = u64(run.px) * 16})
		defer gpu.release_buffer(rb)
		cover: f64
		for i in run.held {
			project_set_camera(run.g, &run.st.tp, photo_camera(&run.ps, i, run.extent))
			enc := wgpu.DeviceCreateCommandEncoder(run.g.device, nil)
			step_encode(&run.st, enc, nil, true)
			wgpu.CommandEncoderCopyBufferToBuffer(enc, run.st.tb.image, 0, rb, 0, u64(run.px) * 16)
			gpu.submit_wait(run.g, enc)
			if !gpu.map_wait(run.g, rb, u64(run.px) * 16) do return false
			a := wgpu.BufferGetConstMappedRangeSlice(rb, 0, uint(run.px), [4]f32)
			mk := make([]u8, run.px)
			c := 0
			for k in 0 ..< run.px do if 1 - a[k].a >= PHOTO_COVER {
				mk[k] = 1
				c += 1
			}
			wgpu.BufferUnmap(rb)
			run.masks[i] = mk
			cover += f64(c) / f64(run.px)
		}
		fmt.printfln("photos: the cut's own splats cover %.1f%% of the held-out photos (at least %.0f%% of a pixel)", 100 * cover / f64(len(run.held)), 100 * PHOTO_COVER)
	}
	wgpu.QueueWriteBuffer(run.g.queue, run.st.tp.params, 0, raw_data(run.params), uint(run.n * 64))
	return true
}

// The scores before training; false if a photo wants more tile pairs than
// the capacity.
@(private = "file")
photo_run_score_before :: proc(run: ^Photo_Run) -> bool {
	ts := time.tick_now()
	run.before = photo_score(run.g, &run.st, &run.ps, run.held[:], run.rgb, run.masks, run.extent, run.sky)
	run.tbefore = photo_score(run.g, &run.st, &run.ps, run.probe[:], run.rgb, nil, run.extent, run.sky)
	photo_report("before", run.before, run.tbefore, nil, nil, run.masks != nil)
	progress.say({stage = "score", total = run.o.steps, score = photo_score_said(run.before)})
	fmt.printfln("photos: scoring %d photos takes %.1f s", len(run.held) + len(run.probe), time.duration_seconds(time.tick_since(ts)))
	if max(run.before.pairs, run.tbefore.pairs) > int(run.st.capacity) {
		fmt.eprintfln("photos: a scored photo wants %d tile pairs, over the capacity %d", max(run.before.pairs, run.tbefore.pairs), run.st.capacity)
		return false
	}
	return true
}

// The recipe's rates and Adam, the fit (loss, exposure, MCMC or Brush's
// noise), the 3D filter's cameras, the step log's buffer.
@(private = "file")
photo_run_optimizer :: proc(run: ^Photo_Run) -> bool {
	// 0060, --recipe brush: Brush's rates, the position's on the splats' own
	// 80% box (again after every refine), exponential over the run
	run.brush = run.mcmc && run.o.recipe == .Brush
	run.brefines, run.brefines_logged = 0, 0
	if run.brush {
		pos := make([][3]f32, run.live)
		defer delete(pos)
		for p, i in run.params[:run.live] do pos[i] = p.pos
		run.box_centre, run.box_extent = cpu.brush_bounds(pos, cpu.BRUSH_BOUND_PERCENTILE)
		run.median_size = cpu.brush_median_size(run.box_extent)
	}
	// 0067, --recipe brush: the Mip-Splatting 3D filter's cameras, every
	// training photo's centre and its focal at the photos' native size
	run.floor_factor = run.o.min_scale_factor if run.brush else 0
	run.floor_on = false // whether the splats carry a floor now: from the first refine to 90%
	if run.floor_factor > 0 {
		centres := make([][3]f64, len(run.used))
		defer delete(centres)
		focals := make([]f64, len(run.used))
		defer delete(focals)
		for i, k in run.used {
			centres[k] = cpu.colmap_camera_position(run.m.images[i])
			for c in run.m.cameras do if c.id == run.m.images[i].camera_id do focals[k] = c.fx
		}
		run.floors = cpu.brush_floor_cameras(centres, focals)
	}
	run.adam = cpu.brush_adam(run.median_size) if run.brush else cpu.adam_default(run.radius)
	// 0065: with SH, Brush's Adam-mini steps the colour with the bands
	// (train_sh's sh_adam_mini); the main Adam leaves it
	run.mini = run.brush && run.st.sh != nil
	if run.mini {
		run.adam.lr_colour = 0
		sh_set_mini(run.st.sh, cpu.BRUSH_LR_COEFFS_DC * run.o.lr_scale)
	}
	// a capture's base colour under its SH may be outside [0, 1]
	run.adam.free_colour = !run.brush && run.st.sh != nil && !run.o.from_points
	run.adam.lr_log_scale *= run.o.lr_scale
	run.adam.lr_rotation *= run.o.lr_scale
	run.adam.lr_opacity *= run.o.lr_scale
	run.adam.lr_colour *= run.o.lr_scale
	run.lr0 = (PHOTO_MCMC_LR_POSITION_START if run.o.from_points else PHOTO_LR_POSITION_START) * run.radius * run.o.lr_scale
	run.lr1 = PHOTO_LR_POSITION_END * run.radius * run.o.lr_scale
	if run.brush {
		run.lr0 = cpu.brush_lr_position(1, run.o.steps, run.median_size) * run.o.lr_scale
		run.lr1 = cpu.brush_lr_position(run.o.steps, run.o.steps, run.median_size) * run.o.lr_scale // at today's size; it follows the box
	}
	run.adam.lr_position = run.lr0
	run.f = fit_init(run.g, &run.st, run.adam, len(run.m.images) if run.o.exposure else 0) or_return
	run.f.live = u32(run.live)
	if run.mcmc {
		run.f.mcmc = cpu.mcmc_default(run.radius, 17)
		if run.brush {
			run.f.mcmc.visible_only = false // Brush's Adam steps every splat, the culled with a zero gradient
			// 0061: Brush's noise, no regularisers (the --mcmc-* flags still
			// set them, for experiments)
			run.f.mcmc.brush_noise = true
			run.f.mcmc.noise_lr = cpu.BRUSH_NOISE_WEIGHT
			run.f.mcmc.noise_clamp = run.median_size
			run.f.mcmc.opacity_reg = 0
			run.f.mcmc.scale_reg = 0
		}
		if run.o.opacity_reg >= 0 do run.f.mcmc.opacity_reg = run.o.opacity_reg
		if run.o.noise_lr >= 0 do run.f.mcmc.noise_lr = run.o.noise_lr
	}
	fit_freeze(run.g, &run.f, run.frozen)
	{
		enc := wgpu.DeviceCreateCommandEncoder(run.g.device, nil)
		fit_reset(enc, &run.f)
		gpu.submit_wait(run.g, enc)
	}
	fmt.printfln(
		"train: %d steps on %d photos, cameras' radius %.2f m, rates x%.3g: position %.2e to %.2e, log scale %.1e, rotation %.1e, opacity %.1e, colour %.1e; scores every %d steps, with %s written; %s at the end",
		run.o.steps, len(run.used), run.radius, run.o.lr_scale, run.lr0, run.lr1, run.adam.lr_log_scale, run.adam.lr_rotation, run.adam.lr_opacity, run.adam.lr_colour, PHOTO_SCORE_EVERY, checkpoint_path(run.o.export, PHOTO_SCORE_EVERY), run.o.export,
	)

	if run.o.exposure do fmt.printfln("train: per-photo exposure: gain and offset per channel fitted every step to the render (pulled toward 1 and 0 by %.3g)%s; what is written and scored has none", cpu.EXPOSURE_RIDGE, fmt.tprintf(", from step %d on", run.o.exposure_from + 1) if run.o.exposure_from > 0 else "")
	run.seen = make([]bool, len(run.m.images))
	if run.o.exposure do run.erb = wgpu.DeviceCreateBuffer(run.g.device, &{label = "photo exposure readback", usage = {.MapRead, .CopyDst}, size = u64(run.f.slots) * 32})

	if run.o.poses {
		photo_poses_init(&run.ps, run.radius)
		run.pose = pose_sum_init(run.g, &run.st.tp) or_return
		fmt.printfln("train: cameras corrected from step %d on: a turn and a shift a photo, by at most %.1e a step, falling to a hundredth", int(cpu.POSE_FROM * f64(run.o.steps)) + 1, cpu.pose_rate_start(run.o.steps, len(run.used)))
	}

	run.log_every = max(50, run.o.steps / 30)
	run.lsize = u64(run.log_every) * 20
	run.lrb = wgpu.DeviceCreateBuffer(run.g.device, &{label = "photo train log", usage = {.MapRead, .CopyDst}, size = run.lsize})
	return true
}

// The photos' order (from the context's generator, photo_train's) and the
// first target, the refines' generators, and what the run will do, said.
@(private = "file")
photo_run_begin :: proc(run: ^Photo_Run) {
	run.order = slice.clone(run.used[:])
	rand.shuffle(run.order)
	run.tgt = make([][4]f32, run.px)
	photo_run_target(run, run.order[0])
	run.clipped = 0
	// --from-points: the refines' generator and their log's sums
	run.refine_rng = rand.create(13)
	run.refine_gen = rand.default_random_generator(&run.refine_rng)
	// 0064, Brush: a background of black plus noise every step
	run.bg_rng = rand.create(29)
	run.bg_gen = rand.default_random_generator(&run.bg_rng)
	if run.brush do fmt.printfln(
		"train: Brush's recipe (0060: rates, schedule, start, every splat through Adam; 0061: its noise, x%.0f, no regularisers; 0063: its refine every %d steps to %.0f%% of the run, growth to step %d, cap %d; 0064: a background of black + U(-%.2f, %.2f) a step, scored on the viewer's): the splats' %.0f%% box's median size %.2f m (cameras' radius %.2f m), position %.2e of it at step 1 to %.2e at the end",
		run.f.mcmc.noise_lr, cpu.BRUSH_REFINE_EVERY, 100 * cpu.BRUSH_REFINE_UNTIL, cpu.brush_growth_stop(run.o.steps), run.n, cpu.BRUSH_BACKGROUND_NOISE, cpu.BRUSH_BACKGROUND_NOISE, 100 * cpu.BRUSH_BOUND_PERCENTILE, run.median_size, run.radius, cpu.BRUSH_LR_MEAN, cpu.BRUSH_LR_MEAN_END,
	)
	if run.floor_factor > 0 do fmt.printfln(
		"train: Brush's Mip-Splatting 3D filter (0067): each splat's axes floored at sqrt(%.2g) = %.2f px of the nearest of %d training cameras (focal %.0f px at the photos' native size), its opacity thinned to match; taken at every refine to %.0f%% of the run, then folded in; folded into the exported files",
		run.floor_factor, math.sqrt(run.floor_factor), len(run.used), run.floors.groups[0].focal if len(run.floors.groups) > 0 else 0, 100 * cpu.BRUSH_FLOOR_UNTIL,
	)
	else if run.brush do fmt.println("train: Brush's Mip-Splatting 3D filter off (--min-scale-factor 0)")
	if run.mcmc && !run.brush do fmt.printfln(
		"train: 3DGS-MCMC: Adam only where a photo sees, opacity and scale regularisers %.2g and %.2g, noise x%.0e, in a world of radius 1 as gsplat's (ours %.1f m); refine every %d steps from %d to %d: the dead (opacity <= %.3f) moved, %.0f%% added up to %d",
		run.f.mcmc.opacity_reg, run.f.mcmc.scale_reg, run.f.mcmc.noise_lr, run.radius, cpu.MCMC_REFINE_EVERY, cpu.MCMC_REFINE_START, cpu.mcmc_refine_stop(run.o.steps), cpu.MCMC_MIN_OPACITY, 100 * cpu.MCMC_GROW, run.n,
	)
	// 0057: which photo each step trained on, for the replay of Adam's first
	// non-finite gradient; the counts at the last log
	run.step_photo = make([]i32, run.o.steps)
	run.nf_reported = false
	if run.mini {
		fmt.printfln(
			"train: SH up to degree %d from step 1 (Brush's), Adam-mini: one v a splat over the base colour and the bands; the base colour at %.2e of SH's DC (%.2e in RGB), the bands at %.2e; written with the splats",
			run.o.sh_degree, cpu.BRUSH_LR_COEFFS_DC * run.o.lr_scale, run.st.sh.lr_base, cpu.brush_lr_sh_rest() * run.o.lr_scale,
		)
	} else if run.st.sh != nil {
		fmt.printfln(
			"train: SH up to degree %d (one more every %d steps, from 0), at the colour's rate x%.3g; written with the splats",
			run.o.sh_degree, cpu.SH_TRAIN_UP_EVERY, cpu.SH_TRAIN_LR_SHARE,
		)
	}
}

// Photo i as the loss's target, with where it shows sky.
@(private)
photo_run_target :: proc(run: ^Photo_Run, i: int) {
	photo_to_target(run.rgb[i], run.tgt)
	if run.sky != nil do photo_sky_to_target(run.sky[i], int(run.w), int(run.h), run.tgt)
}

// A step's background: Brush's noise, or the viewer's; behind the sky any
// colour, another every step (fit_set_sky).
@(private = "file")
photo_run_background :: proc(run: ^Photo_Run) {
	bg := cpu.brush_background(run.bg_gen) if run.brush else run.bg
	run.st.tb.solid = f32(run.o.solid)
	defer run.st.tb.solid = 0 // the scores' passes have none
	if run.sky == nil {
		if run.brush || run.o.solid > 0 do blend_set(run.g, &run.st.tb, bg, cpu.ALPHA_MAX_TRAIN)
		return
	}
	sky: [3]f32
	for &c in sky do c = rand.float32(run.bg_gen)
	blend_set(run.g, &run.st.tb, bg, cpu.ALPHA_MAX_TRAIN, sky)
	fit_set_sky(run.g, &run.f, true, bg, sky)
}

// Step s on its photo; the next photo's target made while the GPU runs it.
// The step's slot in the log buffer.
@(private = "file")
photo_run_step_once :: proc(run: ^Photo_Run, s: int) -> (r: u64) {
	i := run.order[s % len(run.order)]
	run.step_photo[s] = i32(i)
	t := f64(s) / f64(max(run.o.steps - 1, 1))
	run.f.adam_cfg.lr_position = math.exp((1 - t) * math.ln(run.lr0) + t * math.ln(run.lr1))
	if run.brush {
		run.f.adam_cfg.lr_position = cpu.brush_lr_position(s + 1, run.o.steps, run.median_size) * run.o.lr_scale
		run.f.mcmc.noise_clamp = run.median_size // the box after the last refine
	}
	wgpu.QueueWriteBuffer(run.g.queue, run.f.target, 0, raw_data(run.tgt), uint(run.px * 16))
	project_set_camera(run.g, &run.st.tp, photo_camera(&run.ps, i, run.extent))
	photo_run_background(run)
	fit_set_step(run.g, &run.f, s + 1)
	if run.st.sh != nil {
		// Brush: every band from step 1, at its own rate
		// a capture's own SH draws at its degree from step 1 (0073)
		deg := run.o.sh_degree if run.brush else max(cpu.sh_train_degree_at(run.o.sh_degree, s + 1), min(run.o.sh_degree, run.cap_degree if run.cap_sh != nil else 0))
		lr_sh := cpu.brush_lr_sh_rest() * run.o.lr_scale if run.brush else run.f.adam_cfg.lr_colour * cpu.SH_TRAIN_LR_SHARE
		sh_set_step(run.g, run.st.sh, run.st.tp.live, deg, lr_sh, run.f.adam_cfg, s + 1, run.f.mcmc.visible_only)
	}
	if run.o.exposure && s >= run.o.exposure_from {
		fit_set_exposure(run.g, &run.f, i + 1)
		run.seen[i] = true
	}
	pose_lr := cpu.pose_rate(s, run.o.steps, len(run.used)) if run.o.poses else 0
	run.st.pose = &run.pose if pose_lr > 0 else nil
	enc := wgpu.DeviceCreateCommandEncoder(run.g.device, nil)
	step_encode(&run.st, enc, &run.f)
	run.st.pose = nil
	r = u64(s % run.log_every)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, run.f.loss_out, 0, run.lrb, r * 4, 4)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, run.st.pair_args, 0, run.lrb, u64(run.log_every) * 4 + r * 16, 16)
	gpu.submit_wait(run.g, enc)
	// the next photo while the GPU runs this step
	if (s + 1) % len(run.order) == 0 do rand.shuffle(run.order)
	if s + 1 < run.o.steps do photo_run_target(run, run.order[(s + 1) % len(run.order)])
	wgpu.DevicePoll(run.g.device, true)
	if pose_lr > 0 do if g, ok := pose_sum_read(run.g, &run.pose); ok {
		cpu.pose_step(&run.ps.poses[i], photo_view(&run.ps, i), g, pose_lr)
		if (s + 1) % len(run.order) == 0 do photo_poses_settle(&run.ps, run.used[:])
	}
	return
}

// The log's line every log_every steps: the mean loss since the last, the
// most tile pairs a photo wanted.
@(private = "file")
photo_run_log :: proc(run: ^Photo_Run, s: int, r: u64) {
	k := int(r) + 1
	if gpu.map_wait(run.g, run.lrb, run.lsize) {
		ls := wgpu.BufferGetConstMappedRangeSlice(run.lrb, 0, uint(run.log_every) * 5, u32)
		sum: f64
		most := 0
		for j in 0 ..< k {
			sum += f64(transmute(f32)ls[j])
			want := int(ls[run.log_every + j * 4 + 2])
			most = max(most, want)
			if want > int(run.st.capacity) do run.clipped += 1
		}
		wgpu.BufferUnmap(run.lrb)
		el := time.duration_seconds(time.tick_since(run.t1))
		fmt.printfln(
			"train: step %5d/%d  loss %.5f (mean of the last %d)  |  position rate %.2e  |  pairs up to %d of %d  |  %.0f s, %.0f ms a step, %.1f min to go",
			s + 1, run.o.steps, sum / f64(k), k, run.f.adam_cfg.lr_position, most, run.st.capacity, el, 1000 * el / f64(s + 1), el / f64(s + 1) * f64(run.o.steps - s - 1) / 60,
		)
	}
}

// 0063: Brush's refine after the step Brush calls iter s, and its log line
// every PHOTO_REFINE_LOG_EVERY refines.
@(private = "file")
photo_run_brush_refine :: proc(run: ^Photo_Run, s: int) -> bool {
	// 0063: Brush's refine after the step Brush calls iter s
	tr := time.tick_now()
	cpu.refine_moves_clear(&run.sh_moves)
	if (run.brefines + 1) % PHOTO_REFINE_LOG_EVERY == 0 do photo_record_line(run.g, run.st.refine, int(run.st.tp.live)) or_return
	fl: Floor_Stats
	bs := photo_brush_refine(run.g, &run.st, &run.f, &run.bref, s, run.o.steps, run.box_centre, run.box_extent, run.refine_gen, &run.sh_moves if run.st.sh != nil else nil, &run.floors, run.floor_factor, &fl) or_return
	if run.floor_factor > 0 {
		if run.floor_on && !fl.taken do fmt.printfln("train:   3D filter: at step %d the floor is folded in for good (from %.0f%% of the run it is not taken again)", s + 1, 100 * cpu.BRUSH_FLOOR_UNTIL)
		run.floor_on = fl.taken
	}
	if run.st.sh != nil do sh_apply_moves(run.g, run.st.sh, &run.sh_moves, run.st.tp.live)
	run.box_centre, run.box_extent, run.median_size = photo_brush_box(run.g, &run.st, &run.bref) or_return
	run.bref_ms += 1000 * time.duration_seconds(time.tick_since(tr))
	run.brefines += 1
	run.bsum.pruned += bs.pruned
	for k in 0 ..< 4 do run.bsum.pruned_by[k] += bs.pruned_by[k]
	run.bsum.replaced += bs.replaced
	run.bsum.oversized += bs.oversized
	run.bsum.grown += bs.grown
	if run.brefines % PHOTO_REFINE_LOG_EVERY == 0 || !cpu.brush_refine_due(s + cpu.BRUSH_REFINE_EVERY, run.o.steps) {
		nr := run.brefines - run.brefines_logged
		names := cpu.BRUSH_PRUNE_NAMES
		fmt.printfln(
			"train: refine (Brush) at step %d: %d splats (%d slots, %d free) of the cap %d  |  the last %d refines: pruned %d (%s %d, %s %d, %s %d, %s %d), replaced %d, oversized split %d, grown %d; this one: %d over the threshold  |  box %.2f m, position rate %.2e  |  %.0f ms a refine",
			s + 1, bs.splats, bs.live, bs.free, run.n, nr, run.bsum.pruned, names[0], run.bsum.pruned_by[0], names[1], run.bsum.pruned_by[1], names[2], run.bsum.pruned_by[2], names[3], run.bsum.pruned_by[3],
			run.bsum.replaced, run.bsum.oversized, run.bsum.grown, bs.over_threshold, run.median_size, run.f.adam_cfg.lr_position, run.bref_ms / f64(nr),
		)
		if fl.taken do fmt.printfln(
			"train:   3D filter: floor 10/50/90%% %.2f %.2f %.2f mm  |  it widens %.1f%% of the splats' smallest axis by 10%% or more, thins %.1f%% to half their opacity or less  |  %.0f ms",
			1000 * fl.q10, 1000 * fl.q50, 1000 * fl.q90, 100 * fl.widened, 100 * fl.thinned, fl.ms,
		)
		photo_nonfinite_log(run.g, &run.f, &run.ps, run.step_photo, run.extent, &run.nf_last, &run.nf_reported, false)
		run.brefines_logged = run.brefines
		run.bsum = {}
		run.bref_ms = 0
	}
	return true
}

// 3DGS-MCMC's refine after step s, and its log lines every
// PHOTO_REFINE_LOG_EVERY refines.
@(private = "file")
photo_run_mcmc_refine :: proc(run: ^Photo_Run, s: int) -> bool {
	tr := time.tick_now()
	cpu.refine_moves_clear(&run.sh_moves)
	if run.st.refine != nil {
		// the record since the last refine, before the refine moves splats
		if (run.refines + 1) % PHOTO_REFINE_LOG_EVERY == 0 do photo_record_line(run.g, run.st.refine, int(run.st.tp.live)) or_return
		renc := wgpu.DeviceCreateCommandEncoder(run.g.device, nil)
		refine_reset(run.st.refine, renc)
		gpu.submit_wait(run.g, renc)
	}
	rs := photo_refine(run.g, &run.st, &run.f, run.refine_gen, &run.sh_moves if run.st.sh != nil else nil, &run.median_size if run.brush else nil) or_return
	if run.st.sh != nil do sh_apply_moves(run.g, run.st.sh, &run.sh_moves, run.st.tp.live)
	run.refine_ms += 1000 * time.duration_seconds(time.tick_since(tr))
	run.refines += 1
	cpu.refine_stats_add(&run.rsum, rs)
	if run.refines % PHOTO_REFINE_LOG_EVERY == 0 || s + 1 == cpu.mcmc_refine_stop(run.o.steps) / cpu.MCMC_REFINE_EVERY * cpu.MCMC_REFINE_EVERY {
		nr := run.refines - run.refines_logged
		fmt.printfln(
			"train: refine at step %d: %d live of %d  |  the last %d refines: %d dead moved (%.0f%% of the live a refine), %d added  |  %.0f ms a refine",
			s + 1, rs.live, run.n, nr, run.rsum.dead, 100 * f64(run.rsum.dead) / f64(nr) / f64(max(rs.live_before, 1)), run.rsum.added, run.refine_ms / f64(nr),
		)
		if run.brush do fmt.printfln("train:   Brush's box: median size %.2f m, position rate %.2e", run.median_size, run.f.adam_cfg.lr_position)
		fmt.printfln(
			"train:   why: of the dead, %.0f%% never updated since made, %.0f%% at the floor (0.005: made dead)  |  made %d, %.0f%% under opacity 0.01; %d sources picked over %d times (most %d)  |  live opacity 10/50/90%%: %.4f %.4f %.4f",
			100 * f64(run.rsum.dead_untouched) / f64(max(run.rsum.dead, 1)), 100 * f64(run.rsum.dead_floor) / f64(max(run.rsum.dead, 1)), run.rsum.born, 100 * f64(run.rsum.born_low) / f64(max(run.rsum.born, 1)),
			run.rsum.clamped, cpu.MCMC_N_MAX - 1, run.rsum.max_picks, rs.o10, rs.o50, rs.o90,
		)
		photo_nonfinite_log(run.g, &run.f, &run.ps, run.step_photo, run.extent, &run.nf_last, &run.nf_reported, false)
		if run.rsum.broken > 0 {
			names := cpu.BROKEN_NAMES
			fmt.printf("train:   broken (not finite, moved like the dead): %d; by part:", run.rsum.broken)
			for k in 0 ..< 6 do if run.rsum.broken_by[k] > 0 do fmt.printf(" %s %d", names[k], run.rsum.broken_by[k])
			fmt.println()
		}
		run.refines_logged = run.refines
		run.rsum = {}
		run.refine_ms = 0
	}
	return true
}

// The training steps from `first` (0, or a resume's), each with its log line,
// refine, checkpoint and saved state as due.
@(private = "file")
photo_run_train :: proc(run: ^Photo_Run, first: int) -> bool {
	save_every := run.o.save_every if run.o.save_every > 0 else PHOTO_SCORE_EVERY
	for s in first ..< run.o.steps {
		r := photo_run_step_once(run, s)
		progress.count("train", s + 1, run.o.steps)
		if (s + 1) % run.log_every == 0 || s == run.o.steps - 1 do photo_run_log(run, s, r)
		if run.brush && cpu.brush_refine_due(s, run.o.steps) do photo_run_brush_refine(run, s) or_return
		if run.mcmc && !run.brush && cpu.mcmc_refine_due(s + 1, run.o.steps) do photo_run_mcmc_refine(run, s) or_return
		if run.o.exposure && ((s + 1) % PHOTO_SCORE_EVERY == 0 || s == run.o.steps - 1) do photo_exposure_line(run.g, &run.f, run.erb, run.seen)
		if run.o.poses && ((s + 1) % PHOTO_SCORE_EVERY == 0 || s == run.o.steps - 1) do photo_poses_line(&run.ps, run.used[:])
		if (s + 1) % PHOTO_SCORE_EVERY == 0 && s + 1 < run.o.steps {
			if run.brush do blend_set(run.g, &run.st.tb, run.bg, cpu.ALPHA_MAX_TRAIN) // scored on the viewer's background, as before
			photo_run_place_held(run) or_return
			sc := photo_score(run.g, &run.st, &run.ps, run.held[:], run.rgb, run.masks, run.extent, run.sky)
			tc := photo_score(run.g, &run.st, &run.ps, run.probe[:], run.rgb, nil, run.extent, run.sky)
			photo_report(fmt.tprintf("step %d", s + 1), sc, tc, &run.before, &run.tbefore, run.masks != nil)
			if !photo_write(run, checkpoint_path(run.o.export, s + 1)) do return false
			progress.say({stage = "checkpoint", done = s + 1, total = run.o.steps, score = photo_score_said(sc), path = checkpoint_path(run.o.export, s + 1)})
		}
		// after the step's refine and checkpoint: what the next step starts from
		if (s + 1) % save_every == 0 && s + 1 < run.o.steps && !resume_save(run, s + 1) do return false
	}
	return true
}

// One LOD level: the splats written as level-1, scored, cut to the target,
// repaired, scored again against the level before; false (and ok) when
// nothing is left to cut.
@(private = "file")
photo_run_lod_level :: proc(run: ^Photo_Run, level: int) -> (more, ok: bool) {
	splats_now := int(run.st.tp.live) - len(run.bref.free)
	target := min(run.o.lod.splats, splats_now) if run.o.lod.splats > 0 else cpu.lod_target(splats_now, run.o.lod.keep)
	if target >= splats_now {
		fmt.printfln("train: lod %d: %d splats, at or under the target %d: nothing to cut", level, splats_now, target)
		return false, true
	}
	if !photo_write(run, lod_path(run.o.export, level - 1)) do return false, false
	fmt.printfln("train: lod %d/%d: level %d written to %s", level, run.o.lod.levels, level - 1, lod_path(run.o.export, level - 1))
	tsc := time.tick_now()
	sens, sok := photo_lod_scores(run.g, &run.st, &run.f, &run.ps, run.used[:], run.rgb, run.extent, run.tgt, run.sky)
	if !sok do return false, false
	defer delete(sens)
	score_s := time.duration_seconds(time.tick_since(tsc))
	// the splats, not the free slots: free ones are never kept
	nl := int(run.st.tp.live)
	is_free := make([]bool, nl)
	defer delete(is_free)
	for k in run.bref.free do is_free[k] = true
	recs := make([]cpu.Record, nl)
	defer delete(recs)
	gpu.read_rows(run.g, run.st.tp.params, recs) or_return
	slots := make([dynamic]int, 0, splats_now)
	defer delete(slots)
	for i in 0 ..< nl do if !is_free[i] do append(&slots, i)
	s_sens := make([]f32, len(slots))
	defer delete(s_sens)
	s_foot := make([]f32, len(slots))
	defer delete(s_foot)
	n_inf := 0
	for i, k in slots {
		s_sens[k] = sens[i]
		s_foot[k] = cpu.lod_footprint(recs[i])
		if math.is_inf(sens[i], -1) do n_inf += 1
	}
	m_sens := cpu.lod_keep_mask(s_sens, target)
	defer delete(m_sens)
	m_foot := cpu.lod_keep_mask(s_foot, target)
	defer delete(m_foot)
	chosen := m_sens if run.o.lod.score == .Sensitivity else m_foot
	keep := make([]bool, nl)
	defer delete(keep)
	for i, k in slots do keep[i] = chosen[k]
	fin := make([dynamic]f32, 0, len(s_sens))
	defer delete(fin)
	for v in s_sens do if !math.is_inf(v, -1) do append(&fin, v)
	slice.sort(fin[:])
	q :: proc(v: []f32, p: f64) -> f32 {return v[min(len(v) - 1, int(p * f64(len(v))))] if len(v) > 0 else 0}
	fmt.printfln(
		"train: lod %d/%d: %d splats scored over %d photos in %.1f s (L1, black background)  |  log det 10/50/90%%: %.1f %.1f %.1f, -inf (no photo pins it in all 6 axes) %d  |  cut to %d (%.1f%%) by the %s score; the two scores' cuts share %.1f%%",
		level, run.o.lod.levels, splats_now, len(run.used), score_s, q(fin[:], 0.1), q(fin[:], 0.5), q(fin[:], 0.9), n_inf, target, 100 * f64(target) / f64(splats_now),
		"sensitivity" if run.o.lod.score == .Sensitivity else "footprint", 100 * cpu.lod_overlap(m_sens, m_foot),
	)
	kept := photo_lod_cut(run.g, &run.st, &run.f, &run.bref, keep) or_return
	run.box_centre, run.box_extent, run.median_size = photo_brush_box(run.g, &run.st, &run.bref) or_return
	blend_set(run.g, &run.st.tb, run.bg, cpu.ALPHA_MAX_TRAIN)
	cs := photo_score(run.g, &run.st, &run.ps, run.held[:], run.rgb, run.masks, run.extent, run.sky)
	tcs := photo_score(run.g, &run.st, &run.ps, run.probe[:], run.rgb, nil, run.extent, run.sky)
	photo_report(fmt.tprintf("lod %d cut", level), cs, tcs, &run.full, &run.tfull, run.masks != nil)

	rr_sum, rr_n := photo_run_lod_repair(run, level) or_return
	cap := run.o.lod.splats if run.o.lod.splats > 0 else 0
	if rr_n > 0 do fmt.printfln(
		"train: lod %d repair: %d refines: pruned %d, replaced %d, oversized split %d, grown %d (none: growth stops with the run)  |  %d splats now (cut to %d%s)",
		level, rr_n, rr_sum.pruned, rr_sum.replaced, rr_sum.oversized, rr_sum.grown, rr_sum.splats, kept, ", held there" if cap > 0 else "",
	)
	blend_set(run.g, &run.st.tb, run.bg, cpu.ALPHA_MAX_TRAIN)
	run.after = photo_score(run.g, &run.st, &run.ps, run.held[:], run.rgb, run.masks, run.extent, run.sky)
	run.tafter = photo_score(run.g, &run.st, &run.ps, run.probe[:], run.rgb, nil, run.extent, run.sky)
	photo_report(fmt.tprintf("lod %d repaired", level), run.after, run.tafter, &run.full, &run.tfull, run.masks != nil)
	fmt.printfln("train: lod %d: held out %+.2f dB the cut, %+.2f the repair, %+.2f against the full %d splats", level, cs.psnr - run.full.psnr, run.after.psnr - cs.psnr, run.after.psnr - run.full.psnr, splats_now)
	run.full, run.tfull = run.after, run.tafter
	return true, true
}

// A level's repair: --lod-refine-steps as by a new Brush trainer, Brush's
// refine every 200 steps; the refines' sums.
@(private = "file")
photo_run_lod_repair :: proc(run: ^Photo_Run, level: int) -> (rr_sum: cpu.Brush_Refine_Stats, rr_n: int, ok: bool) {
	cap := run.o.lod.splats if run.o.lod.splats > 0 else 0
	t2 := time.tick_now()
	for r in 0 ..< run.o.lod.refine_steps {
		s := run.o.steps + (level - 1) * run.o.lod.refine_steps + r // Brush's global iter
		i := run.order[s % len(run.order)]
		photo_run_target(run, i)
		wgpu.QueueWriteBuffer(run.g.queue, run.f.target, 0, raw_data(run.tgt), uint(run.px * 16))
		project_set_camera(run.g, &run.st.tp, photo_camera(&run.ps, i, run.extent))
		photo_run_background(run)
		run.f.adam_cfg.lr_position = cpu.brush_lr_position(r + 1, run.o.steps, run.median_size) * run.o.lr_scale
		run.f.mcmc.noise_clamp = run.median_size
		fit_set_step(run.g, &run.f, r + 1)
		if run.st.sh != nil do sh_set_step(run.g, run.st.sh, run.st.tp.live, run.o.sh_degree, cpu.brush_lr_sh_rest() * run.o.lr_scale, run.f.adam_cfg, r + 1, run.f.mcmc.visible_only)
		if run.o.exposure do fit_set_exposure(run.g, &run.f, i + 1)
		re := wgpu.DeviceCreateCommandEncoder(run.g.device, nil)
		step_encode(&run.st, re, &run.f)
		lr := u64(r % run.log_every)
		wgpu.CommandEncoderCopyBufferToBuffer(re, run.f.loss_out, 0, run.lrb, lr * 4, 4)
		gpu.submit_wait(run.g, re)
		if (s + 1) % len(run.order) == 0 do rand.shuffle(run.order)
		if (r + 1) % run.log_every == 0 || r == run.o.lod.refine_steps - 1 {
			nk := int(lr) + 1
			if gpu.map_wait(run.g, run.lrb, run.lsize) {
				ls := wgpu.BufferGetConstMappedRangeSlice(run.lrb, 0, uint(nk), f32)
				sum: f64
				for x in ls do sum += f64(x)
				wgpu.BufferUnmap(run.lrb)
				el := time.duration_seconds(time.tick_since(t2))
				fmt.printfln("train: lod %d repair %5d/%d  loss %.5f (mean of the last %d)  |  position rate %.2e  |  %.0f s, %.0f ms a step", level, r + 1, run.o.lod.refine_steps, sum / f64(nk), nk, run.f.adam_cfg.lr_position, el, 1000 * el / f64(r + 1))
			}
		}
		if cpu.brush_refine_due(r, run.o.lod.refine_steps) {
			cpu.refine_moves_clear(&run.sh_moves)
			fl: Floor_Stats
			bs := photo_brush_refine(run.g, &run.st, &run.f, &run.bref, s, run.o.steps, run.box_centre, run.box_extent, run.refine_gen, &run.sh_moves if run.st.sh != nil else nil, &run.floors, run.floor_factor, &fl, cap) or_return
			if run.st.sh != nil do sh_apply_moves(run.g, run.st.sh, &run.sh_moves, run.st.tp.live)
			run.box_centre, run.box_extent, run.median_size = photo_brush_box(run.g, &run.st, &run.bref) or_return
			rr_n += 1
			rr_sum.pruned += bs.pruned
			rr_sum.replaced += bs.replaced
			rr_sum.oversized += bs.oversized
			rr_sum.grown += bs.grown
			rr_sum.splats = bs.splats
		}
	}
	return rr_sum, rr_n, true
}

// 0075, --lod-levels / --lod-splats: Brush's splat-count reduction
// (lod.rs, train_stream.rs's LOD phase). Each level: the splats as they
// are written to OUT_lodK.ply, scored over the training photos, cut to
// the target, and trained on for --lod-refine-steps as by a new Brush
// trainer: Adam's moments and its step, the position's schedule (from
// step 1, decaying at the run's rate) and the box from the kept; the
// refine every 200 steps to 95% of the level, given the global step, so
// no growth, no opacity decay and no 3D filter taken (cpu.brush_refine
// past the run). The background noise and the position noise go on.
// Not ported: --lod-image-scale (Brush's default halves the photos each
// level; here they stay at the training size). --lod-splats holds the
// count at N through the repair (Brush lets an oversized split add up to
// --max-splats).
@(private = "file")
photo_run_lod :: proc(run: ^Photo_Run) -> bool {
	run.full, run.tfull = run.after, run.tafter
	for level in 1 ..= run.o.lod.levels {
		more := photo_run_lod_level(run, level) or_return
		if !more do break
	}
	return true
}

// SH baked into the base colour, as sandtable draws, and scored; then
// --bake-repair.
@(private = "file")
photo_run_bake :: proc(run: ^Photo_Run) -> bool {
	// the bake: what sandtable draws, scored again
	nl := int(run.st.tp.live)
	size := u64(nl) * 64
	prb := wgpu.DeviceCreateBuffer(run.g.device, &{label = "bake params readback", usage = {.MapRead, .CopyDst}, size = size})
	defer gpu.release_buffer(prb)
	enc := wgpu.DeviceCreateCommandEncoder(run.g.device, nil)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, run.st.tp.params, 0, prb, 0, size)
	gpu.submit_wait(run.g, enc)
	if !gpu.map_wait(run.g, prb, size) do return false
	pr := slice.clone(wgpu.BufferGetConstMappedRangeSlice(prb, 0, uint(nl), Splat_32))
	defer delete(pr)
	wgpu.BufferUnmap(prb)
	cams: [dynamic]cpu.Project_Camera
	defer delete(cams)
	every := max(1, run.ps.n_used / PHOTO_BAKE_CAMERAS)
	k := 0
	for i in run.ps.order {
		if run.ps.held[i] || run.ps.off[i] do continue
		if k % every == 0 do append(&cams, photo_camera(&run.ps, i, run.extent))
		k += 1
	}
	if !sh_bake(run.g, run.st.sh, pr, cams[:], run.o.sh_degree) do return false
	wgpu.QueueWriteBuffer(run.g.queue, run.st.tp.params, 0, raw_data(pr), uint(size))
	sh_set_step(run.g, run.st.sh, run.st.tp.live, 0, 0, run.f.adam_cfg, run.o.steps, false)
	baked := photo_score(run.g, &run.st, &run.ps, run.held[:], run.rgb, run.masks, run.extent, run.sky)
	tbaked := photo_score(run.g, &run.st, &run.ps, run.probe[:], run.rgb, nil, run.extent, run.sky)
	photo_report("baked ", baked, tbaked, &run.before, &run.tbefore, run.masks != nil)
	if run.o.bake_repair > 0 do photo_run_bake_repair(run, baked)
	return true
}

@(private = "file")
photo_run_bake_repair :: proc(run: ^Photo_Run, baked: Photo_Score) {
	// 0068: the bake repaired. sandtable draws base colour only, and
	// the bake (each splat's SH averaged over cameras) costs about 2 dB
	// on home; training the base colour and opacity against the photos
	// with the SH gone wins part of it back. Geometry frozen (position,
	// scale and rotation at rate 0), no noise, no refine; the step goes
	// on counting for Adam's bias correction.
	run.st.sh = nil
	run.f.adam_cfg.free_colour = false // drawn without bands: what 8 bits hold
	run.f.adam_cfg.lr_position, run.f.adam_cfg.lr_log_scale, run.f.adam_cfg.lr_rotation = 0, 0, 0
	if run.mini do run.f.adam_cfg.lr_colour = cpu.BRUSH_LR_COEFFS_DC * cpu.SH_C0_64 * run.o.lr_scale // Adam-mini had it
	run.f.mcmc.noise_lr = 0
	fmt.printfln(
		"train: bake repair (0068): %d steps on the base colour (rate %.2e) and opacity (%.2e), position, scale and rotation frozen, no noise or refine",
		run.o.bake_repair, run.f.adam_cfg.lr_colour, run.f.adam_cfg.lr_opacity,
	)
	t2 := time.tick_now()
	for rr in 0 ..< run.o.bake_repair {
		s := run.o.steps + rr
		i := run.order[s % len(run.order)]
		photo_run_target(run, i)
		wgpu.QueueWriteBuffer(run.g.queue, run.f.target, 0, raw_data(run.tgt), uint(run.px * 16))
		project_set_camera(run.g, &run.st.tp, photo_camera(&run.ps, i, run.extent))
		photo_run_background(run)
		fit_set_step(run.g, &run.f, s + 1)
		if run.o.exposure do fit_set_exposure(run.g, &run.f, i + 1)
		re := wgpu.DeviceCreateCommandEncoder(run.g.device, nil)
		step_encode(&run.st, re, &run.f)
		r := u64(rr % run.log_every)
		wgpu.CommandEncoderCopyBufferToBuffer(re, run.f.loss_out, 0, run.lrb, r * 4, 4)
		gpu.submit_wait(run.g, re)
		if (s + 1) % len(run.order) == 0 do rand.shuffle(run.order)
		progress.count("repair", rr + 1, run.o.bake_repair)
		if (rr + 1) % run.log_every == 0 || rr == run.o.bake_repair - 1 {
			nk := int(r) + 1
			if gpu.map_wait(run.g, run.lrb, run.lsize) {
				ls := wgpu.BufferGetConstMappedRangeSlice(run.lrb, 0, uint(nk), f32)
				sum: f64
				for x in ls do sum += f64(x)
				wgpu.BufferUnmap(run.lrb)
				el := time.duration_seconds(time.tick_since(t2))
				fmt.printfln("train: repair %5d/%d  loss %.5f (mean of the last %d)  |  %.0f s, %.0f ms a step", rr + 1, run.o.bake_repair, sum / f64(nk), nk, el, 1000 * el / f64(rr + 1))
			}
		}
	}
	if run.brush do blend_set(run.g, &run.st.tb, run.bg, cpu.ALPHA_MAX_TRAIN)
	rep := photo_score(run.g, &run.st, &run.ps, run.held[:], run.rgb, run.masks, run.extent, run.sky)
	trep := photo_score(run.g, &run.st, &run.ps, run.probe[:], run.rgb, nil, run.extent, run.sky)
	photo_report("repair", rep, trep, &run.before, &run.tbefore, run.masks != nil)
	fmt.printfln("train:   the bake repair: held out %+.2f dB against the bake, %+.2f against SH drawn", rep.psnr - baked.psnr, rep.psnr - run.after.psnr)
}

@(private = "file")
photo_sky_words :: proc(s: Photo_Score) -> string {
	return fmt.tprintf("  |  splats cover %.1f%% of the open sky", 100 * s.sky) if s.sky_photos > 0 else ""
}

// For a progress event: 0, no score, rather than what JSON cannot say.
@(private = "file")
photo_score_said :: proc(s: Photo_Score) -> f64 {
	return s.psnr if s.photos > 0 && s.psnr - s.psnr == 0 else 0
}

@(private = "file")
photo_report :: proc(when_: string, s, t: Photo_Score, before, tbefore: ^Photo_Score, has_cut: bool) {
	if before == nil {
		fmt.printfln(
			"train: %s held out (%d photos) PSNR %.2f dB, SSIM %.4f  |  brightness fitted %.2f dB%s%s",
			when_, s.photos, s.psnr, s.ssim, s.fitted, photo_sky_words(s), fmt.tprintf("  |  the cut's pixels (%d photos) PSNR %.2f dB", s.cut_photos, s.psnr_cut) if has_cut else "",
		)
		fmt.printfln("train: %s training photos (%d, every %dth) PSNR %.2f dB, SSIM %.4f", when_, t.photos, PHOTO_HOLD_OUT, t.psnr, t.ssim)
	} else {
		fmt.printfln(
			"train: %s held out PSNR %.2f dB (%+.2f), SSIM %.4f (%+.4f)  |  brightness fitted %.2f dB (%+.2f)%s%s",
			when_, s.psnr, s.psnr - before.psnr, s.ssim, s.ssim - before.ssim, s.fitted, s.fitted - before.fitted, photo_sky_words(s),
			fmt.tprintf("  |  the cut's pixels PSNR %.2f dB (%+.2f)", s.psnr_cut, s.psnr_cut - before.psnr_cut) if has_cut else "",
		)
		fmt.printfln(
			"train: %s training photos PSNR %.2f dB (%+.2f), SSIM %.4f (%+.4f)  |  over held out: %+.2f dB, SSIM %+.4f",
			when_, t.psnr, t.psnr - tbefore.psnr, t.ssim, t.ssim - tbefore.ssim, t.psnr - s.psnr, t.ssim - s.ssim,
		)
	}
}

// The trained splats (the cut's, not the free slots) written to path, with
// their SH if they have any.
@(private = "file")
photo_write :: proc(run: ^Photo_Run, path: string) -> bool {
	FL :: cpu.SH_TRAIN_FLOATS
	n := int(run.st.tp.live)
	out := make([]Splat_32, n)
	defer delete(out)
	gpu.read_rows(run.g, run.st.tp.params, out) or_return
	rest: []f32
	defer delete(rest)
	if run.st.sh != nil do rest = sh_read(run.g, run.st.sh.sh, u32(n)) or_return
	j := 0
	for k in 0 ..< n {
		p := out[k]
		if run.frozen[k] || p.opacity_logit <= cpu.BRUSH_FREE_LOGIT + 1 do continue // 0063: a free slot
		cpu.brush_floor_fold((^cpu.Record)(&p)) // 0067: the file holds plain splats that draw the same
		out[j] = p
		if rest != nil && j != k do copy(rest[j * FL:][:FL], rest[k * FL:][:FL])
		j += 1
	}
	return export_trained(out[:j], path, rest[:j * FL] if rest != nil else nil, run.o.sh_degree if rest != nil else 0)
}

// the spread of the photos' exposures so far: mean gain and offset over the channels
@(private = "file")
photo_exposure_line :: proc(g: ^gpu.Device, f: ^Fit, erb: wgpu.Buffer, seen: []bool) {
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, f.exposure, 0, erb, 0, u64(f.slots) * 32)
	gpu.submit_wait(g, enc)
	if !gpu.map_wait(g, erb, u64(f.slots) * 32) do return
	e := wgpu.BufferGetConstMappedRangeSlice(erb, 0, uint(f.slots), [2][4]f32)
	gains, offs: [dynamic]f64
	defer delete(gains)
	defer delete(offs)
	for sn, i in seen do if sn {
		append(&gains, f64(e[i + 1][0].x + e[i + 1][0].y + e[i + 1][0].z) / 3)
		append(&offs, f64(e[i + 1][1].x + e[i + 1][1].y + e[i + 1][1].z) / 3)
	}
	wgpu.BufferUnmap(erb)
	if len(gains) == 0 do return
	mg, mo: f64
	for v in gains do mg += v
	for v in offs do mo += v
	mg /= f64(len(gains))
	mo /= f64(len(offs))
	slice.sort(gains[:])
	slice.sort(offs[:])
	q :: proc(v: []f64, p: f64) -> f64 {return v[int(p * f64(len(v) - 1))]}
	fmt.printfln(
		"train: exposure over %d photos, as fitted: gain %.3f %.3f %.3f %.3f %.3f, offset %+.3f %+.3f %+.3f %+.3f %+.3f (min, 10%%, median, 90%%, max)  |  their mean, which the loss takes out: gain %.3f, offset %+.3f",
		len(gains), q(gains[:], 0), q(gains[:], 0.1), q(gains[:], 0.5), q(gains[:], 0.9), q(gains[:], 1),
		q(offs[:], 0), q(offs[:], 0.1), q(offs[:], 0.5), q(offs[:], 0.9), q(offs[:], 1), mg, mo,
	)
}

@(private = "file")
photo_nonfinite_log :: proc(g: ^gpu.Device, f: ^Fit, ps: ^Photo_Set, step_photo: []i32, extent: f32, last: ^cpu.Nonfinite, reported: ^bool, final: bool) {
	nf, ok := fit_nonfinite(g, f)
	if !ok do return
	if nf.skips != last.skips || nf.made != last.made {
		parts := cpu.NONFINITE_PARTS
		fmt.printf("train:   nonfinite: %d splat-steps skipped by Adam since the last line; by part:", nf.skips - last.skips)
		for k in 0 ..< 5 do if nf.by_part[k] != last.by_part[k] do fmt.printf(" %s %d", parts[k], nf.by_part[k] - last.by_part[k])
		fmt.printfln("  |  %d made not finite by the update or the noise", nf.made - last.made)
	}
	if (!reported^ && (nf.first != nil || nf.first_made != nil)) || final {
		cam: Maybe(cpu.Project_Camera)
		if a, has := nf.first.?; has && a.step >= 1 && int(a.step) <= len(step_photo) {
			cam = photo_camera(ps, int(step_photo[a.step - 1]), extent)
		}
		if final || nf.first != nil || nf.first_made != nil {
			fmt.println(cpu.nonfinite_report(nf, cam))
			reported^ = true
		}
	}
	last^ = nf
}

// OUT.ply's level k: OUT_lodK.ply
@(private = "file")
lod_path :: proc(export: string, k: int) -> string {
	ext := filepath.ext(export)
	return fmt.tprintf("%s_lod%d%s", export[:len(export) - len(ext)], k, ext)
}

// 0062: what Brush's refine would see in the record (cpu/brush.odin): the
// share of the live seen since the last refine, the weight's quantiles over
// those, how many pass Brush's growth threshold (and the quarter of them it
// would grow), and how many are wider than half the image
photo_record_line :: proc(g: ^gpu.Device, r: ^Refine, live: int) -> bool {
	size := u64(max(live, 1)) * 16
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "record readback", usage = {.MapRead, .CopyDst}, size = size})
	defer gpu.release_buffer(rb)
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, r.record, 0, rb, 0, size)
	gpu.submit_wait(g, enc)
	if !gpu.map_wait(g, rb, size) do return false
	rec := wgpu.BufferGetConstMappedRangeSlice(rb, 0, uint(live), [4]f32)
	w := make([dynamic]f32, 0, live)
	defer delete(w)
	over, wide := 0, 0
	for v in rec do if v.y > 0 {
		append(&w, v.x)
		if v.x > cpu.BRUSH_GROWTH_THRESHOLD do over += 1
		if v.z > cpu.BRUSH_SPLIT_SCREEN do wide += 1
	}
	wgpu.BufferUnmap(rb)
	slice.sort(w[:])
	q :: proc(w: []f32, p: f64) -> f32 {return w[min(len(w) - 1, int(p * f64(len(w))))] if len(w) > 0 else 0}
	fmt.printfln(
		"train:   Brush's record: %d of %d live seen  |  weight 50/90/99%%: %.2e %.2e %.2e  |  over %.4f: %d (would grow %d)  |  wider than %.1f of the image: %d",
		len(w), live, q(w[:], 0.5), q(w[:], 0.9), q(w[:], 0.99), cpu.BRUSH_GROWTH_THRESHOLD, over, int(math.round(f64(over) * cpu.BRUSH_GROWTH_FRACTION)), cpu.BRUSH_SPLIT_SCREEN, wide,
	)
	return true
}

// 0063: one refine of --recipe brush (cpu.brush_refine): the live splats'
// parameters, Adam's moments and the refine record read back, refined with
// room for a child per splat (at most the cap), written back; the record
// cleared. The live count follows.
@(private = "file")
photo_brush_refine :: proc(g: ^gpu.Device, st: ^Step, f: ^Fit, br: ^cpu.Brush_Refine, iter, steps: int, box_centre, box_extent: [3]f64, gen: rand.Generator, moves: ^cpu.Refine_Moves, floors: ^cpu.Floor_Cameras, floor_factor: f64, fl: ^Floor_Stats, cap := 0) -> (bs: cpu.Brush_Refine_Stats, ok: bool) {
	live := int(st.tp.live)
	n := int(st.n)
	if cap > 0 do n = min(n, max(cap, live)) // 0075, --lod-splats: the count held
	room := min(n, 2 * live)
	recs := make([]cpu.Record, 3 * room)
	defer delete(recs)
	p, m, v := recs[:room], recs[room:][:room], recs[2 * room:][:room]
	// a readback a buffer: at Brush's cap one of three would be 2 GB
	srcs := [3]wgpu.Buffer{st.tp.params, f.m, f.v}
	for b, k in srcs {
		into := ([][]cpu.Record{p, m, v})[k]
		gpu.read_rows(g, b, into[:live]) or_return
	}
	rec := make([][4]f32, live)
	defer delete(rec)
	gpu.read_rows(g, st.refine.record, rec) or_return
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	refine_reset(st.refine, enc)
	gpu.submit_wait(g, enc)
	// 0067: Brush refines the splats with the floor folded in, then takes it
	// again from where they are now (to 90% of the run)
	for &r in p[:live] do cpu.brush_floor_fold(&r)
	bs = cpu.brush_refine(br, p, m, v, rec, live, n, iter, steps, box_centre, box_extent, gen, moves)
	if floor_factor > 0 && cpu.brush_floor_due(iter, steps) do fl^ = photo_floors(floors, p[:bs.live], br.free[:], floor_factor)
	wgpu.QueueWriteBuffer(g.queue, st.tp.params, 0, raw_data(p), uint(bs.live * 64))
	wgpu.QueueWriteBuffer(g.queue, f.m, 0, raw_data(m), uint(bs.live * 64))
	wgpu.QueueWriteBuffer(g.queue, f.v, 0, raw_data(v), uint(bs.live * 64))
	st.tp.live = u32(bs.live)
	f.live = u32(bs.live)
	return bs, true
}

// 0067: what the refine's new floors came to: their quantiles (metres), the
// time, and (0068) what they do to the splats they were taken for: the share
// whose smallest axis they widen by 10% or more (f over 0.46 s), and the
// share whose opacity they thin by half or more (Π s / s' at most 0.5). Each
// refine folds the old floor in first, so every axis is at least the old
// floor: a count of axes under the floor (0067's) reads 0.
Floor_Stats :: struct {
	taken:            bool,
	q10, q50, q90:    f64,
	widened, thinned: f64,
	ms:               f64,
}

// 0067: every splat's 3D-filter floor (cpu.brush_floor) into its record's
// pad, in threads; the free slots get none
@(private = "file")
photo_floors :: proc(fc: ^cpu.Floor_Cameras, p: []cpu.Record, free: []int, factor: f64) -> (fs: Floor_Stats) {
	t0 := time.tick_now()
	Work :: struct {
		fc:     ^cpu.Floor_Cameras,
		p:      []cpu.Record,
		factor: f64,
		next:   int,
	}
	w := Work{fc = fc, p = p, factor = factor}
	worker :: proc(w: ^Work) {
		CHUNK :: 65536
		for {
			lo := sync.atomic_add(&w.next, CHUNK)
			if lo >= len(w.p) do return
			for &r in w.p[lo:min(lo + CHUNK, len(w.p))] {
				r[cpu.R_FLOOR] = f32(cpu.brush_floor(w.fc, {f64(r[cpu.R_POS]), f64(r[cpu.R_POS + 1]), f64(r[cpu.R_POS + 2])}, w.factor))
			}
		}
	}
	threads := make([]^thread.Thread, clamp(os.get_processor_core_count(), 1, 16))
	defer delete(threads)
	for &t in threads do t = thread.create_and_start_with_poly_data(&w, worker)
	for t in threads {
		thread.join(t)
		thread.destroy(t)
	}
	for k in free do p[k][cpu.R_FLOOR] = 0
	is_free := make([]bool, len(p))
	defer delete(is_free)
	for k in free do is_free[k] = true
	fv := make([dynamic]f32, 0, len(p))
	defer delete(fv)
	widened, thinned := 0, 0
	for r, i in p do if !is_free[i] {
		f := f64(r[cpu.R_FLOOR])
		append(&fv, r[cpu.R_FLOOR])
		if !(f > 0) do continue
		coef := 1.0
		smallest := math.F64_MAX
		for j in 0 ..< 3 {
			sj := math.exp(f64(r[cpu.R_LOG_SCALE + j]))
			smallest = min(smallest, sj)
			coef *= sj / math.sqrt(sj * sj + f * f)
		}
		if math.sqrt(smallest * smallest + f * f) >= 1.1 * smallest do widened += 1
		if coef <= 0.5 do thinned += 1
	}
	slice.sort(fv[:])
	q :: proc(v: []f32, x: f64) -> f64 {return f64(v[min(len(v) - 1, int(x * f64(len(v))))]) if len(v) > 0 else 0}
	return {taken = true, q10 = q(fv[:], 0.1), q50 = q(fv[:], 0.5), q90 = q(fv[:], 0.9), widened = f64(widened) / f64(max(len(fv), 1)), thinned = f64(thinned) / f64(max(len(fv), 1)), ms = 1000 * time.duration_seconds(time.tick_since(t0))}
}

// 0063: Brush's box again after a refine, over the splats (not the free
// slots): centre, half sides and the median size
@(private = "file")
photo_brush_box :: proc(g: ^gpu.Device, st: ^Step, br: ^cpu.Brush_Refine) -> (centre, extent: [3]f64, median: f64, ok: bool) {
	live := int(st.tp.live)
	size := u64(live) * 64
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "brush box readback", usage = {.MapRead, .CopyDst}, size = size})
	defer gpu.release_buffer(rb)
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, st.tp.params, 0, rb, 0, size)
	gpu.submit_wait(g, enc)
	if !gpu.map_wait(g, rb, size) do return
	ps := wgpu.BufferGetConstMappedRangeSlice(rb, 0, uint(live), cpu.Record)
	free := make([]bool, live)
	defer delete(free)
	for k in br.free do free[k] = true
	pos := make([dynamic][3]f32, 0, live)
	defer delete(pos)
	for r, i in ps do if !free[i] do append(&pos, [3]f32{r[cpu.R_POS], r[cpu.R_POS + 1], r[cpu.R_POS + 2]})
	wgpu.BufferUnmap(rb)
	centre, extent = cpu.brush_bounds(pos[:], cpu.BRUSH_BOUND_PERCENTILE)
	return centre, extent, cpu.brush_median_size(extent), true
}

// One refine of --from-points (cpu.mcmc_refine): the live splats' parameters
// and Adam's moments read back, with room for the 5% it adds, refined and
// written back; the live count follows.
@(private = "file")
photo_refine :: proc(g: ^gpu.Device, st: ^Step, f: ^Fit, gen: rand.Generator, moves: ^cpu.Refine_Moves = nil, median_size: ^f64 = nil) -> (rs: cpu.Refine_Stats, ok: bool) {
	live := int(st.tp.live)
	n := int(st.n)
	k := min(n, live + live / 20 + 2) // the live and all a refine adds
	recs := make([]cpu.Record, 3 * k)
	defer delete(recs)
	p, m, v := recs[:k], recs[k:][:k], recs[2 * k:][:k]
	// a readback a buffer: at 9 M splats the three together are 1.7 GB
	gpu.read_rows(g, st.tp.params, p[:live]) or_return
	gpu.read_rows(g, f.m, m[:live]) or_return
	gpu.read_rows(g, f.v, v[:live]) or_return
	rs = cpu.mcmc_refine(p, m, v, live, n, gen, moves)
	assert(rs.live <= k)
	if median_size != nil {
		// 0060, Brush: the box again, over the live after the refine
		pos := make([][3]f32, rs.live)
		defer delete(pos)
		for r, i in p[:rs.live] do pos[i] = {r[cpu.R_POS], r[cpu.R_POS + 1], r[cpu.R_POS + 2]}
		_, ext := cpu.brush_bounds(pos, cpu.BRUSH_BOUND_PERCENTILE)
		median_size^ = cpu.brush_median_size(ext)
	}
	wgpu.QueueWriteBuffer(g.queue, st.tp.params, 0, raw_data(p), uint(rs.live * 64))
	wgpu.QueueWriteBuffer(g.queue, f.m, 0, raw_data(m), uint(rs.live * 64))
	wgpu.QueueWriteBuffer(g.queue, f.v, 0, raw_data(v), uint(rs.live * 64))
	st.tp.live = u32(rs.live)
	f.live = u32(rs.live)
	return rs, true
}

// --photo-poses: the held-out photos' cameras lined up with the splats as they
// are now, before they are judged. The corrected cameras and the splats may
// have moved together by a hair, which blurs nothing, and a held-out photo's
// own pose is COLMAP's, off by as much as the others' were: uncorrected, the
// score would be of that. The splats learn nothing from it. Photos that train
// too (--all-photos) have been placed already.
@(private = "file")
photo_run_place_held :: proc(run: ^Photo_Run) -> bool {
	if !run.o.poses do return true
	slot, refine := run.f.lp.exp_slot, run.st.refine
	run.st.refine, run.st.pose = nil, &run.pose
	run.f.lp.exp_slot = 0
	defer {
		run.st.refine, run.st.pose = refine, nil
		run.f.lp.exp_slot = slot
		wgpu.QueueWriteBuffer(run.g.queue, run.f.loss_params, 0, &run.f.lp, size_of(run.f.lp))
	}
	blend_set(run.g, &run.st.tb, run.bg, cpu.ALPHA_MAX_TRAIN, run.bg)
	fit_set_sky(run.g, &run.f, run.sky != nil, run.bg, run.bg)
	tgt := make([][4]f32, run.px)
	defer delete(tgt)
	for i in run.held {
		if slice.contains(run.used[:], i) do continue
		photo_to_target(run.rgb[i], tgt)
		if run.sky != nil do photo_sky_to_target(run.sky[i], int(run.w), int(run.h), tgt)
		wgpu.QueueWriteBuffer(run.g.queue, run.f.target, 0, raw_data(tgt), uint(run.px * 16))
		p := &run.ps.poses[i]
		n := PHOTO_PLACE_STEPS if p.steps == 0 else PHOTO_PLACE_STEPS / 4
		p.m, p.v, p.steps = {}, {}, 0
		for k in 0 ..< n {
			project_set_camera(run.g, &run.st.tp, photo_camera(&run.ps, i, run.extent))
			enc := wgpu.DeviceCreateCommandEncoder(run.g.device, nil)
			step_encode(&run.st, enc, &run.f, adam = false)
			gpu.submit_wait(run.g, enc)
			g := pose_sum_read(run.g, &run.pose) or_return
			t := f64(k) / f64(n)
			cpu.pose_step(p, photo_view(&run.ps, i), g, PHOTO_PLACE_LR * math.pow(0.05, t))
		}
	}
	return true
}

// 0075: Brush's sensitivity score of the live splats (train/lod.odin): one
// step a training photo, plain L1 (the loss's lambda 0), no exposure, the
// background black, no Adam, the refine record left alone
@(private = "file")
photo_lod_scores :: proc(g: ^gpu.Device, st: ^Step, f: ^Fit, ps: ^Photo_Set, used: []int, rgb: [][]u8, extent: f32, tgt: [][4]f32, sky: []cpu.Sky_View) -> (scores: []f32, ok: bool) {
	l := lod_init(g, st, st.tp.live) or_return
	defer lod_destroy(&l)
	lambda, slot := f.lp.lambda, f.lp.exp_slot
	refine := st.refine
	f.lp.lambda, f.lp.exp_slot = 0, 0
	wgpu.QueueWriteBuffer(g.queue, f.loss_params, 0, &f.lp, size_of(f.lp))
	st.refine = nil
	defer {
		f.lp.lambda, f.lp.exp_slot = lambda, slot
		wgpu.QueueWriteBuffer(g.queue, f.loss_params, 0, &f.lp, size_of(f.lp))
		st.refine = refine
	}
	blend_set(g, &st.tb, {0, 0, 0}, cpu.ALPHA_MAX_TRAIN)
	if sky != nil do fit_set_sky(g, f, true, {0, 0, 0}, {0, 0, 0})
	px := int(st.w * st.h)
	for i in used {
		photo_to_target(rgb[i], tgt)
		if sky != nil do photo_sky_to_target(sky[i], int(st.w), int(st.h), tgt)
		wgpu.QueueWriteBuffer(g.queue, f.target, 0, raw_data(tgt), uint(px * 16))
		project_set_camera(g, &st.tp, photo_camera(ps, i, extent))
		enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
		step_encode(st, enc, f, adam = false)
		lod_encode_accumulate(&l, enc)
		gpu.submit_wait(g, enc)
	}
	return lod_read_scores(g, &l)
}

// 0075: the live splats compacted to those keep marks, in their order, with
// their SH; Adam's moments (and the SH's) cleared, the refine record cleared,
// no free slot left: a new trainer on the kept, as Brush's after its cut
@(private = "file")
photo_lod_cut :: proc(g: ^gpu.Device, st: ^Step, f: ^Fit, br: ^cpu.Brush_Refine, keep: []bool) -> (kept: int, ok: bool) {
	live := int(st.tp.live)
	assert(len(keep) == live)
	p := make([]Splat_32, live)
	defer delete(p)
	gpu.read_rows(g, st.tp.params, p) or_return
	for i in 0 ..< live do if keep[i] {
		p[kept] = p[i]
		kept += 1
	}
	if kept > 0 do wgpu.QueueWriteBuffer(g.queue, st.tp.params, 0, raw_data(p), uint(kept * 64))
	FL :: cpu.SH_TRAIN_FLOATS
	if st.sh != nil {
		sh := make([]f32, live * FL)
		defer delete(sh)
		gpu.read_rows(g, st.sh.sh, sh) or_return
		k := 0
		for i in 0 ..< live do if keep[i] {
			copy(sh[k * FL:][:FL], sh[i * FL:][:FL])
			k += 1
		}
		if kept > 0 do wgpu.QueueWriteBuffer(g.queue, st.sh.sh, 0, raw_data(sh), uint(kept * FL * 4))
	}
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	fit_reset(enc, f)
	if st.sh != nil {
		size := sh_bytes(st.sh.n)
		wgpu.CommandEncoderClearBuffer(enc, st.sh.m, 0, size)
		wgpu.CommandEncoderClearBuffer(enc, st.sh.v, 0, size)
	}
	if st.refine != nil do refine_reset(st.refine, enc)
	gpu.submit_wait(g, enc)
	clear(&br.free)
	st.tp.live = u32(kept)
	f.live = u32(kept)
	return kept, true
}
