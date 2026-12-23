package train

// --train N: prune and repair. Targets are rendered from the capture before
// --keep (after --cut and --crop) for cpu.train_views' 96 views at the game
// camera's art size, round sandtable's --view or the capture's middle; the kept splats are then trained against them for N
// steps (step_encode with a Fit: loss and Adam), each step one
// training view, the views shuffled every round. The position's rate falls
// from 3DGS's 1.6e-4 to 1.6e-6 times the extent, log-linearly over the run,
// as 3DGS's schedule does over its 30,000. Every 8th view is held out: PSNR
// and SSIM on those, against the full capture, before and after say whether
// the repair worked. --train 0 only judges.
//
// Densification is not done: the pruned splats move, turn, grow and fade,
// but none are added.

import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:slice"
import "core:time"

import "vendor:wgpu"

import "../cpu"
import "../../owgpu/gpu"
import "../render"

LR_FINAL :: 1.6e-6 // the position's last rate, times the extent

Eval :: struct {
	psnr:  f64, // mean over the views, dB
	ssim:  f64, // mean over the views; 0 if not asked for
	fitted: f64, // PSNR with each view's brightness fitted (cpu.psnr_fitted); 0 without ssim
	views: int,
	pairs: int, // the most tile pairs a view wanted
}

// The step's splats for each view in idx against their targets: PSNR (and
// SSIM, from cpu.loss_l1_ssim) per view, averaged. Also train/photos.odin's, one
// photo at a time.
eval :: proc(g: ^gpu.Device, st: ^Step, targets: wgpu.Buffer, views: []cpu.Project_Camera, idx: []int, ssim: bool) -> (e: Eval) {
	px := int(st.w * st.h)
	size := u64(px) * 32 + 16
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "train eval readback", usage = {.MapRead, .CopyDst}, size = size})
	defer gpu.release_buffer(rb)
	img := make([][3]f64, px)
	tgt := make([][3]f64, px)
	defer delete(img)
	defer delete(tgt)
	for k in idx {
		project_set_camera(g, &st.tp, views[k])
		enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
		step_encode(st, enc, nil, true)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, st.tb.image, 0, rb, 0, u64(px) * 16)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, targets, u64(k) * u64(px) * 16, rb, u64(px) * 16, u64(px) * 16)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, st.pair_args, 0, rb, u64(px) * 32, 16)
		gpu.submit_wait(g, enc)
		if !gpu.map_wait(g, rb, size) do continue
		bytes := wgpu.BufferGetConstMappedRange(rb, 0, uint(size))
		a := ([^][4]f32)(&bytes[0])[:px]
		b := ([^][4]f32)(&bytes[px * 16])[:px]
		e.pairs = max(e.pairs, int(([^]u32)(&bytes[px * 32])[2]))
		se: f64
		for i in 0 ..< px {
			for c in 0 ..< 3 {
				img[i][c] = clamp(f64(a[i][c]), 0, 1) // as the photo: a render over 1 shows as 1
				tgt[i][c] = f64(b[i][c])
				d := img[i][c] - tgt[i][c]
				se += d * d
			}
		}
		wgpu.BufferUnmap(rb)
		mse := max(se / f64(3 * px), 1e-12)
		e.psnr += 10 * math.log10(1 / mse)
		if ssim {
			e.ssim += cpu.loss_l1_ssim(img, tgt, int(st.w), int(st.h)).ssim
			e.fitted += cpu.psnr_fitted(img, tgt)
		}
		e.views += 1
	}
	if e.views > 0 {
		e.psnr /= f64(e.views)
		e.ssim /= f64(e.views)
		e.fitted /= f64(e.views)
	}
	return
}

// repair's state: the views and their targets, the step and fit.
@(private = "file")
Repair :: struct {
	g:       ^gpu.Device,
	full:    []cpu.Packed_Splat,
	pruned:  []cpu.Packed_Splat,
	screen:  [2]f32,
	steps:   int,
	view:    Maybe(render.Stored_View),
	extent:  f32,
	views:   []cpu.Project_Camera,
	w:       u32,
	h:       u32,
	px:      u64,
	K:       int,
	held:    [dynamic]int,
	used:    [dynamic]int,
	bg:      [3]f32,
	targets: wgpu.Buffer,
	n:       int,
	st:      Step,
	lr0:     f64,
	lr1:     f64,
	f:       Fit,
	before:  [2]Eval,
	size:    u64,
}

@(private = "file")
repair_destroy :: proc(rp: ^Repair) {
	fit_destroy(&rp.f)
	step_destroy(&rp.st)
	gpu.release_buffer(rp.targets)
	delete(rp.used)
	delete(rp.held)
}

// full: what the targets are drawn from; pruned: what is trained. Returns
// the trained parameters.
repair :: proc(g: ^gpu.Device, full, pruned: []cpu.Packed_Splat, screen: [2]f32, steps: int, view: Maybe(render.Stored_View)) -> (trained: []Splat_32, ok: bool) {
	rp_state := Repair{g = g, full = full, pruned = pruned, screen = screen, steps = steps, view = view}
	rp := &rp_state
	defer repair_destroy(rp)
	if !rp.g.has_float_atomics {
		fmt.eprintln("train: the adapter has no f32 atomics")
		return nil, false
	}
	limit := int(rp.g.limits.maxStorageBufferBindingSize / 64)
	if len(rp.full) > limit || len(rp.pruned) > limit {
		fmt.eprintfln("train: %d splats need %d MiB in one binding; the adapter binds %d MiB", max(len(rp.full), len(rp.pruned)), max(len(rp.full), len(rp.pruned)) * 64 >> 20, rp.g.limits.maxStorageBufferBindingSize >> 20)
		return nil, false
	}
	repair_views(rp) or_return
	repair_targets(rp) or_return
	repair_setup(rp) or_return
	repair_steps(rp) or_return
	// the parameters, back
	rp.size = u64(rp.n) * 64
	rb := wgpu.DeviceCreateBuffer(rp.g.device, &{label = "train params readback", usage = {.MapRead, .CopyDst}, size = rp.size})
	defer gpu.release_buffer(rb)
	{
		enc := wgpu.DeviceCreateCommandEncoder(rp.g.device, nil)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, rp.st.tp.params, 0, rb, 0, rp.size)
		gpu.submit_wait(rp.g, enc)
	}
	if !gpu.map_wait(rp.g, rb, rp.size) do return nil, false
	trained = slice.clone(wgpu.BufferGetConstMappedRangeSlice(rb, 0, uint(rp.n), Splat_32))
	wgpu.BufferUnmap(rb)
	return trained, true
}

// The views: round sandtable's view, or the middle of the capture; which
// train and which are held out.
@(private = "file")
repair_views :: proc(rp: ^Repair) -> bool {
	// The region the views frame: sandtable's view when given (its target;
	// its height H, cpu.train_views' game heights 0.6, 1 and 1.6 H); else the
	// middle quartiles of the full capture, twice their extent. Not the
	// viewer's 2nd to 98th percentiles: a capture with its surroundings
	// spans 95 m round a 0.9 m lizard there, and views from outside see
	// only the large far splats, which --keep keeps too.
	center: cpu.Vec3
	if v, has := rp.view.?; has {
		center, rp.extent = v.target, v.view_height / 0.85
	} else {
		center, rp.extent = cpu.robust_bounds(rp.full, 0.25, 0.75)
		rp.extent *= 2
	}
	fmt.printfln("train: views round [%.2f, %.2f, %.2f], extent %.2f m%s", center.x, center.y, center.z, rp.extent, " (from --view)" if rp.view != nil else " (twice the middle quartiles)")
	_views, names := cpu.train_views(center, rp.extent, rp.screen, context.temp_allocator)
	rp.views = _views
	_ = names
	rp.w, rp.h = u32(rp.screen.x), u32(rp.screen.y)
	rp.px = u64(rp.w * rp.h)
	rp.K = len(rp.views)
	for k in 0 ..< rp.K do append(&rp.held if k % cpu.TRAIN_VIEW_HOLD_OUT == cpu.TRAIN_VIEW_HOLD_OUT - 1 else &rp.used, k)
	fmt.printfln(
		"train: %d splats against %d, %d views at %d x %d (%d to train, %d held out), %d steps",
		len(rp.pruned), len(rp.full), rp.K, rp.w, rp.h, len(rp.used), len(rp.held), rp.steps,
	)
	bg8 := render.BACKGROUND
	rp.bg = [3]f32{f32(bg8.r), f32(bg8.g), f32(bg8.b)} / 255
	return true
}

// Each view's target, drawn from the full capture.
@(private = "file")
repair_targets :: proc(rp: ^Repair) -> bool {
	// the targets, from the full capture
	t0 := time.tick_now()
	rp.targets = wgpu.DeviceCreateBuffer(rp.g.device, &{label = "train targets", usage = {.Storage, .CopySrc, .CopyDst}, size = u64(rp.K) * rp.px * 16})
	target_pairs := 0
	{
		sf := step_init(rp.g, u32(len(rp.full)), rp.w, rp.h) or_return
		defer step_destroy(&sf)
		p := repair_to_params(rp.full)
		wgpu.QueueWriteBuffer(rp.g.queue, sf.tp.params, 0, raw_data(p), uint(len(p) * 64))
		delete(p)
		blend_set(rp.g, &sf.tb, rp.bg, cpu.ALPHA_MAX_TRAIN)
		pairs_rb := wgpu.DeviceCreateBuffer(rp.g.device, &{label = "train target pairs", usage = {.MapRead, .CopyDst}, size = u64(rp.K) * 16})
		defer gpu.release_buffer(pairs_rb)
		for v, k in rp.views {
			project_set_camera(rp.g, &sf.tp, v)
			enc := wgpu.DeviceCreateCommandEncoder(rp.g.device, nil)
			step_encode(&sf, enc, nil, true)
			wgpu.CommandEncoderCopyBufferToBuffer(enc, sf.tb.image, 0, rp.targets, u64(k) * rp.px * 16, rp.px * 16)
			wgpu.CommandEncoderCopyBufferToBuffer(enc, sf.pair_args, 0, pairs_rb, u64(k) * 16, 16)
			gpu.submit_wait(rp.g, enc)
		}
		if gpu.map_wait(rp.g, pairs_rb, u64(rp.K) * 16) {
			pa := wgpu.BufferGetConstMappedRangeSlice(pairs_rb, 0, uint(rp.K) * 4, u32)
			for k in 0 ..< rp.K do target_pairs = max(target_pairs, int(pa[k * 4 + 2]))
			wgpu.BufferUnmap(pairs_rb)
		}
		if target_pairs > int(sf.capacity) {
			fmt.eprintfln("train: a target view wants %d tile pairs, over the capacity %d", target_pairs, sf.capacity)
			return false
		}
	}
	fmt.printfln("train: %d targets drawn in %.1f s (at most %d tile pairs)", rp.K, time.duration_seconds(time.tick_since(t0)), target_pairs)
	return true
}

// The step and fit on the pruned splats, and the scores before.
@(private = "file")
repair_setup :: proc(rp: ^Repair) -> bool {
	// the pruned splats, trained
	rp.n = len(rp.pruned)
	rp.st = step_init(rp.g, u32(rp.n), rp.w, rp.h) or_return
	adam := cpu.adam_default(f64(rp.extent))
	rp.lr0 = adam.lr_position
	rp.lr1 = LR_FINAL * f64(rp.extent)
	rp.f = fit_init(rp.g, &rp.st, adam) or_return
	{
		p := repair_to_params(rp.pruned)
		wgpu.QueueWriteBuffer(rp.g.queue, rp.st.tp.params, 0, raw_data(p), uint(rp.n * 64))
		delete(p)
	}
	blend_set(rp.g, &rp.st.tb, rp.bg, cpu.ALPHA_MAX_TRAIN)
	{
		enc := wgpu.DeviceCreateCommandEncoder(rp.g.device, nil)
		fit_reset(enc, &rp.f)
		gpu.submit_wait(rp.g, enc)
	}

	rp.before = [2]Eval{eval(rp.g, &rp.st, rp.targets, rp.views, rp.held[:], true), eval(rp.g, &rp.st, rp.targets, rp.views, rp.used[:], false)}
	repair_report("before", rp.before[0], rp.before[1], nil)
	if max(rp.before[0].pairs, rp.before[1].pairs) > int(rp.st.capacity) {
		fmt.eprintfln("train: a view wants %d tile pairs, over the capacity %d", max(rp.before[0].pairs, rp.before[1].pairs), rp.st.capacity)
		return false
	}
	return true
}

// The training steps, with the scores after.
@(private = "file")
repair_steps :: proc(rp: ^Repair) -> bool {
	if rp.steps > 0 {
		log_every := max(50, rp.steps / 15)
		lrb := wgpu.DeviceCreateBuffer(rp.g.device, &{label = "train losses", usage = {.MapRead, .CopyDst}, size = u64(log_every) * 4})
		defer gpu.release_buffer(lrb)
		rng := rand.create(11)
		context.random_generator = rand.default_random_generator(&rng)
		order := slice.clone(rp.used[:])
		defer delete(order)
		rand.shuffle(order)
		t1 := time.tick_now()
		for s in 0 ..< rp.steps {
			if s > 0 && s % len(order) == 0 do rand.shuffle(order)
			k := order[s % len(order)]
			t := f64(s) / f64(max(rp.steps - 1, 1))
			rp.f.adam_cfg.lr_position = math.exp((1 - t) * math.ln(rp.lr0) + t * math.ln(rp.lr1))
			project_set_camera(rp.g, &rp.st.tp, rp.views[k])
			fit_set_step(rp.g, &rp.f, s + 1)
			enc := wgpu.DeviceCreateCommandEncoder(rp.g.device, nil)
			fit_target(enc, rp.targets, &rp.f, k)
			step_encode(&rp.st, enc, &rp.f)
			wgpu.CommandEncoderCopyBufferToBuffer(enc, rp.f.loss_out, 0, lrb, u64(s % log_every) * 4, 4)
			gpu.submit_wait(rp.g, enc)
			if (s + 1) % log_every == 0 || s == rp.steps - 1 {
				m := s % log_every + 1
				if gpu.map_wait(rp.g, lrb, u64(log_every) * 4) {
					ls := wgpu.BufferGetConstMappedRangeSlice(lrb, 0, uint(log_every), f32)
					sum: f64
					for i in 0 ..< m do sum += f64(ls[i])
					wgpu.BufferUnmap(lrb)
					fmt.printfln(
						"train: step %5d/%d  loss %.5f (mean of the last %d)  |  position rate %.2e  |  %.1f s",
						s + 1, rp.steps, sum / f64(m), m, rp.f.adam_cfg.lr_position, time.duration_seconds(time.tick_since(t1)),
					)
				}
			}
		}
		secs := time.duration_seconds(time.tick_since(t1))
		after := [2]Eval{eval(rp.g, &rp.st, rp.targets, rp.views, rp.held[:], true), eval(rp.g, &rp.st, rp.targets, rp.views, rp.used[:], false)}
		repair_report("after ", after[0], after[1], &rp.before)
		fmt.printfln("train: %d steps in %.1f s (%.1f ms a step, readbacks for the log included)", rp.steps, secs, 1000 * secs / f64(rp.steps))
	}
	return true
}

@(private = "file")
repair_to_params :: proc(src: []cpu.Packed_Splat) -> []Splat_32 {
	p := make([]Splat_32, len(src))
	for s, i in src do p[i] = splat_32(cpu.train_splat_from_packed(s))
	return p
}

@(private = "file")
repair_report :: proc(when_: string, held, used: Eval, before: ^[2]Eval) {
	if before == nil {
		fmt.printfln(
			"train: %s held out (%d views) PSNR %.2f dB, SSIM %.4f  |  training views (%d) PSNR %.2f dB",
			when_, held.views, held.psnr, held.ssim, used.views, used.psnr,
		)
	} else {
		fmt.printfln(
			"train: %s held out PSNR %.2f dB (%+.2f), SSIM %.4f (%+.4f)  |  training views PSNR %.2f dB (%+.2f)",
			when_, held.psnr, held.psnr - before[0].psnr, held.ssim, held.ssim - before[0].ssim, used.psnr, used.psnr - before[1].psnr,
		)
	}
}
