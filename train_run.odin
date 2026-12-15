package main

// --train N: prune and repair. Targets are rendered from the capture before
// --keep (after --cut and --crop) for cpu.train_views' 96 views at the game
// camera's art size, round sandtable's --view or the capture's middle; the kept splats are then trained against them for N
// steps (train_step_encode with a Train_Fit: loss and Adam), each step one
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

import "cpu"

TRAIN_LR_FINAL :: 1.6e-6 // the position's last rate, times the extent

Train_Eval :: struct {
	psnr:  f64, // mean over the views, dB
	ssim:  f64, // mean over the views; 0 if not asked for
	views: int,
	pairs: int, // the most tile pairs a view wanted
}

submit_wait :: proc(g: ^Gpu, enc: wgpu.CommandEncoder, wait := false) {
	c := wgpu.CommandEncoderFinish(enc, nil)
	wgpu.QueueSubmit(g.queue, {c})
	wgpu.CommandBufferRelease(c)
	wgpu.CommandEncoderRelease(enc)
	if wait do wgpu.DevicePoll(g.device, true)
}

// The step's splats for each view in idx against their targets: PSNR (and
// SSIM, from cpu.loss_l1_ssim) per view, averaged. Also photos.odin's, one
// photo at a time.
train_eval :: proc(g: ^Gpu, st: ^Train_Step_Gpu, targets: wgpu.Buffer, views: []cpu.Project_Camera, idx: []int, ssim: bool) -> (e: Train_Eval) {
	px := int(st.w * st.h)
	size := u64(px) * 32 + 16
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "train eval readback", usage = {.MapRead, .CopyDst}, size = size})
	defer release_buffer(rb)
	img := make([][3]f64, px)
	tgt := make([][3]f64, px)
	defer delete(img)
	defer delete(tgt)
	for k in idx {
		train_project_set_camera(g, &st.tp, views[k])
		enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
		train_step_encode(st, enc, nil, true)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, st.tb.image, 0, rb, 0, u64(px) * 16)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, targets, u64(k) * u64(px) * 16, rb, u64(px) * 16, u64(px) * 16)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, st.pair_args, 0, rb, u64(px) * 32, 16)
		submit_wait(g, enc)
		if !map_wait(g, rb, size) do continue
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
		if ssim do e.ssim += cpu.loss_l1_ssim(img, tgt, int(st.w), int(st.h)).ssim
		e.views += 1
	}
	if e.views > 0 {
		e.psnr /= f64(e.views)
		e.ssim /= f64(e.views)
	}
	return
}

// full: what the targets are drawn from; pruned: what is trained. Returns
// the trained parameters.
train_run :: proc(g: ^Gpu, full, pruned: []cpu.Packed_Splat, screen: [2]f32, steps: int, view: Maybe(Stored_View)) -> (trained: []Train_Splat_32, ok: bool) {
	if !g.has_float_atomics {
		fmt.eprintln("train: the adapter has no f32 atomics")
		return nil, false
	}
	limit := int(g.limits.maxStorageBufferBindingSize / 64)
	if len(full) > limit || len(pruned) > limit {
		fmt.eprintfln("train: %d splats need %d MiB in one binding; the adapter binds %d MiB", max(len(full), len(pruned)), max(len(full), len(pruned)) * 64 >> 20, g.limits.maxStorageBufferBindingSize >> 20)
		return nil, false
	}
	// The region the views frame: sandtable's view when given (its target;
	// its height H, cpu.train_views' game heights 0.6, 1 and 1.6 H); else the
	// middle quartiles of the full capture, twice their extent. Not the
	// viewer's 2nd to 98th percentiles: a capture with its surroundings
	// spans 95 m round a 0.9 m lizard there, and views from outside see
	// only the large far splats, which --keep keeps too.
	center: cpu.Vec3
	extent: f32
	if v, has := view.?; has {
		center, extent = v.target, v.view_height / 0.85
	} else {
		center, extent = cpu.robust_bounds(full, 0.25, 0.75)
		extent *= 2
	}
	fmt.printfln("train: views round [%.2f, %.2f, %.2f], extent %.2f m%s", center.x, center.y, center.z, extent, " (from --view)" if view != nil else " (twice the middle quartiles)")
	views, names := cpu.train_views(center, extent, screen, context.temp_allocator)
	_ = names
	w, h := u32(screen.x), u32(screen.y)
	px := u64(w * h)
	K := len(views)
	held, used: [dynamic]int
	defer delete(held)
	defer delete(used)
	for k in 0 ..< K do append(&held if k % cpu.TRAIN_VIEW_HOLD_OUT == cpu.TRAIN_VIEW_HOLD_OUT - 1 else &used, k)
	fmt.printfln(
		"train: %d splats against %d, %d views at %d x %d (%d to train, %d held out), %d steps",
		len(pruned), len(full), K, w, h, len(used), len(held), steps,
	)
	bg8 := BACKGROUND
	bg := [3]f32{f32(bg8.r), f32(bg8.g), f32(bg8.b)} / 255
	to_params :: proc(src: []cpu.Packed_Splat) -> []Train_Splat_32 {
		p := make([]Train_Splat_32, len(src))
		for s, i in src do p[i] = train_splat_32(cpu.train_splat_from_packed(s))
		return p
	}

	// the targets, from the full capture
	t0 := time.tick_now()
	targets := wgpu.DeviceCreateBuffer(g.device, &{label = "train targets", usage = {.Storage, .CopySrc, .CopyDst}, size = u64(K) * px * 16})
	defer release_buffer(targets)
	target_pairs := 0
	{
		sf := train_step_init(g, u32(len(full)), w, h) or_return
		defer train_step_destroy(&sf)
		p := to_params(full)
		wgpu.QueueWriteBuffer(g.queue, sf.tp.params, 0, raw_data(p), uint(len(p) * 64))
		delete(p)
		train_blend_set(g, &sf.tb, bg, cpu.ALPHA_MAX_TRAIN)
		pairs_rb := wgpu.DeviceCreateBuffer(g.device, &{label = "train target pairs", usage = {.MapRead, .CopyDst}, size = u64(K) * 16})
		defer release_buffer(pairs_rb)
		for v, k in views {
			train_project_set_camera(g, &sf.tp, v)
			enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
			train_step_encode(&sf, enc, nil, true)
			wgpu.CommandEncoderCopyBufferToBuffer(enc, sf.tb.image, 0, targets, u64(k) * px * 16, px * 16)
			wgpu.CommandEncoderCopyBufferToBuffer(enc, sf.pair_args, 0, pairs_rb, u64(k) * 16, 16)
			submit_wait(g, enc)
		}
		if map_wait(g, pairs_rb, u64(K) * 16) {
			pa := wgpu.BufferGetConstMappedRangeSlice(pairs_rb, 0, uint(K) * 4, u32)
			for k in 0 ..< K do target_pairs = max(target_pairs, int(pa[k * 4 + 2]))
			wgpu.BufferUnmap(pairs_rb)
		}
		if target_pairs > int(sf.capacity) {
			fmt.eprintfln("train: a target view wants %d tile pairs, over the capacity %d", target_pairs, sf.capacity)
			return nil, false
		}
	}
	fmt.printfln("train: %d targets drawn in %.1f s (at most %d tile pairs)", K, time.duration_seconds(time.tick_since(t0)), target_pairs)

	// the pruned splats, trained
	n := len(pruned)
	st := train_step_init(g, u32(n), w, h) or_return
	defer train_step_destroy(&st)
	adam := cpu.adam_default(f64(extent))
	lr0 := adam.lr_position
	lr1 := TRAIN_LR_FINAL * f64(extent)
	f := train_fit_init(g, &st, adam) or_return
	defer train_fit_destroy(&f)
	{
		p := to_params(pruned)
		wgpu.QueueWriteBuffer(g.queue, st.tp.params, 0, raw_data(p), uint(n * 64))
		delete(p)
	}
	train_blend_set(g, &st.tb, bg, cpu.ALPHA_MAX_TRAIN)
	{
		enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
		train_fit_reset(enc, &f)
		submit_wait(g, enc)
	}

	report :: proc(when_: string, held, used: Train_Eval, before: ^[2]Train_Eval) {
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
	before := [2]Train_Eval{train_eval(g, &st, targets, views, held[:], true), train_eval(g, &st, targets, views, used[:], false)}
	report("before", before[0], before[1], nil)
	if max(before[0].pairs, before[1].pairs) > int(st.capacity) {
		fmt.eprintfln("train: a view wants %d tile pairs, over the capacity %d", max(before[0].pairs, before[1].pairs), st.capacity)
		return nil, false
	}

	if steps > 0 {
		log_every := max(50, steps / 15)
		lrb := wgpu.DeviceCreateBuffer(g.device, &{label = "train losses", usage = {.MapRead, .CopyDst}, size = u64(log_every) * 4})
		defer release_buffer(lrb)
		rng := rand.create(11)
		context.random_generator = rand.default_random_generator(&rng)
		order := slice.clone(used[:])
		defer delete(order)
		rand.shuffle(order)
		t1 := time.tick_now()
		for s in 0 ..< steps {
			if s > 0 && s % len(order) == 0 do rand.shuffle(order)
			k := order[s % len(order)]
			t := f64(s) / f64(max(steps - 1, 1))
			f.adam_cfg.lr_position = math.exp((1 - t) * math.ln(lr0) + t * math.ln(lr1))
			train_project_set_camera(g, &st.tp, views[k])
			train_fit_set_step(g, &f, s + 1)
			enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
			train_fit_target(enc, targets, &f, k)
			train_step_encode(&st, enc, &f)
			wgpu.CommandEncoderCopyBufferToBuffer(enc, f.loss_out, 0, lrb, u64(s % log_every) * 4, 4)
			submit_wait(g, enc)
			if (s + 1) % log_every == 0 || s == steps - 1 {
				m := s % log_every + 1
				if map_wait(g, lrb, u64(log_every) * 4) {
					ls := wgpu.BufferGetConstMappedRangeSlice(lrb, 0, uint(log_every), f32)
					sum: f64
					for i in 0 ..< m do sum += f64(ls[i])
					wgpu.BufferUnmap(lrb)
					fmt.printfln(
						"train: step %5d/%d  loss %.5f (mean of the last %d)  |  position rate %.2e  |  %.1f s",
						s + 1, steps, sum / f64(m), m, f.adam_cfg.lr_position, time.duration_seconds(time.tick_since(t1)),
					)
				}
			}
		}
		secs := time.duration_seconds(time.tick_since(t1))
		after := [2]Train_Eval{train_eval(g, &st, targets, views, held[:], true), train_eval(g, &st, targets, views, used[:], false)}
		report("after ", after[0], after[1], &before)
		fmt.printfln("train: %d steps in %.1f s (%.1f ms a step, readbacks for the log included)", steps, secs, 1000 * secs / f64(steps))
	}

	// the parameters, back
	size := u64(n) * 64
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "train params readback", usage = {.MapRead, .CopyDst}, size = size})
	defer release_buffer(rb)
	{
		enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, st.tp.params, 0, rb, 0, size)
		submit_wait(g, enc)
	}
	if !map_wait(g, rb, size) do return nil, false
	trained = slice.clone(wgpu.BufferGetConstMappedRangeSlice(rb, 0, uint(n), Train_Splat_32))
	wgpu.BufferUnmap(rb)
	return trained, true
}
