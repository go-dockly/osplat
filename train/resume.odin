package train

// --save-every N and --resume: training on photos picks up where a run that
// broke off (a flat battery, a crash, Ctrl-C) last saved, as if it had not
// stopped.
//
// Every --save-every steps (default PHOTO_SCORE_EVERY, with the scores and
// OUT_s.ply) photo_run_train writes OUT.resume: everything a step reads that
// an earlier step wrote. On the GPU: the live splats' parameters, Adam's m
// and v, the SH and their m and v, Brush's refine record, the photos'
// exposures and the non-finite counts. On the CPU: the cameras' corrections, the step, the live count,
// Brush's free slots, the box and median size the rates follow, whether the
// 3D filter is on, the photos' order and the three generators (the photos'
// order, the refines', the background's), the scores before training, the
// log's sums. Everything else (the photos, the masks, the frozen splats, the
// rates' schedule, the 3D filter's cameras) the run makes again from the same
// flags. The file is written beside the export and renamed into place, so a
// run that stops while writing leaves the last whole one.
//
// --resume (the same command line, plus --resume) reads OUT.resume after the
// set-up and goes on from its step. The flags that shape training (the
// fingerprint: --train N, the recipe, the cap, the photos and their size, the
// cut, the rates, ...) must be those it was written with; the --lod-* and
// --bake stages after training may differ. The scores before
// training are the saved ones (not taken again). When the run ends and its
// export is written, OUT.resume is removed.
//
// Steps are not bit for bit the same as an unbroken run's: the blend's f32
// atomicAdd sums in the order the GPU runs, so two unbroken runs differ in the
// last bits too. A resumed run is one more such run (testdata/run.sh checks
// that it saves back to the same bytes and lands where an unbroken run does).

import "core:fmt"
import "core:hash"
import "core:math/rand"
import "core:mem"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:time"

import "vendor:wgpu"

import "../cpu"
import "../../owgpu/gpu"

RESUME_MAGIC :: "osplat resume\n\x00\x00"
RESUME_VERSION :: 2
RESUME_CHUNK :: 64 << 20 // a GPU buffer goes through the file in pieces of this

// OUT.ply's resume state: OUT.resume
resume_path :: proc(export: string) -> string {
	ext := filepath.ext(export)
	return fmt.tprintf("%s.resume", export[:len(export) - len(ext)])
}

// Plain data saved as it lies in memory; the sizes go in the header, so a
// file from a build whose structs differ is refused, not misread.
@(private = "file")
Resume_Header :: struct {
	magic:          [16]u8,
	version:        u32,
	sizes:          [8]u32,
	step:           i64, // steps done; the next is this
	steps:          i64, // --train N
	n, live:        i64, // the buffers' splats (the cap) and the live
	sh_floats:      i64, // a splat's SH floats on the GPU; 0: no SH
	record:         b8,  // Brush's refine record
	floor_on:       b8,
	nf_reported:    b8,
	exposure_bytes: i64,
	n_order:        i64,
	n_free:         i64,
	n_images:       i64,
	fingerprint:    i64, // its bytes follow the header
	elapsed:        f64, // seconds trained before
	box_centre:     [3]f64,
	box_extent:     [3]f64,
	median_size:    f64,
	brefines, brefines_logged, refines, refines_logged, clipped: i64,
	bref_ms, refine_ms: f64,
	bsum:           cpu.Brush_Refine_Stats,
	rsum:           cpu.Refine_Stats,
	nf_last:        cpu.Nonfinite,
	before, tbefore: Photo_Score,
	rng, refine_rng, bg_rng: rand.Default_Random_State,
}

@(private = "file")
resume_sizes :: proc() -> [8]u32 {
	return {
		size_of(Resume_Header), size_of(cpu.Brush_Refine_Stats), size_of(cpu.Refine_Stats), size_of(cpu.Nonfinite) + size_of(cpu.Pose),
		size_of(Photo_Score), size_of(rand.Default_Random_State), size_of(Splat_32), cpu.NONFINITE_BYTES,
	}
}

// The flags that shape training, as one line: a resume must match it.
@(private = "file")
resume_fingerprint :: proc(run: ^Photo_Run) -> string {
	o := run.o
	held := hash.fnv64a(slice.reinterpret([]u8, run.ps.held)) // which photos: another split is another training
	sky: u64 // and which sky: masks painted over are another
	for v in run.sky do sky = sky * 1099511628211 + hash.fnv64a(v.mask)
	return fmt.tprintf(
		"steps=%d recipe=%v densify=%v cap=%d live0=%d train=%d sh=%d colmap=%s size=%dx%d images=%d cut=%v lr=%g exposure=%v from %d poses=%v solid=%v held=%x sky=%x bake=%s opacity_reg=%g noise_lr=%g min_scale=%g all_photos=%v capture=%s",
		o.steps, o.recipe, run.mcmc, run.n, len(run.splats), run.n_train, o.sh_degree, o.colmap_dir, run.w, run.h, len(run.m.images),
		o.cut, o.lr_scale, o.exposure, o.exposure_from if o.exposure else 0, o.poses, o.solid, held, sky, o.bake_path, o.opacity_reg, o.noise_lr, o.min_scale_factor, o.all_photos, o.capture,
	)
}

@(private = "file")
write_bytes :: proc(f: ^os.File, b: []u8) -> bool {
	if len(b) == 0 do return true
	n, err := os.write(f, b)
	return err == nil && n == len(b)
}

@(private = "file")
read_bytes :: proc(f: ^os.File, b: []u8) -> bool {
	if len(b) == 0 do return true
	n, err := os.read_full(f, b)
	return err == nil && n == len(b)
}

@(private = "file")
write_slice :: proc(f: ^os.File, s: $T/[]$E) -> bool {
	return write_bytes(f, mem.slice_to_bytes(s))
}

@(private = "file")
read_slice :: proc(f: ^os.File, s: $T/[]$E) -> bool {
	return read_bytes(f, mem.slice_to_bytes(s))
}

// size bytes of a GPU buffer to the file, a chunk at a time
@(private = "file")
write_gpu :: proc(g: ^gpu.Device, f: ^os.File, b: wgpu.Buffer, size: u64) -> bool {
	if size == 0 do return true
	chunk := min(size, RESUME_CHUNK)
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "resume readback", usage = {.MapRead, .CopyDst}, size = chunk})
	defer gpu.release_buffer(rb)
	for off: u64 = 0; off < size; off += chunk {
		k := min(chunk, size - off)
		enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
		wgpu.CommandEncoderCopyBufferToBuffer(enc, b, off, rb, 0, k)
		gpu.submit_wait(g, enc)
		if !gpu.map_wait(g, rb, k) do return false
		bytes := wgpu.BufferGetConstMappedRangeSlice(rb, 0, uint(k), u8)
		ok := write_bytes(f, bytes)
		wgpu.BufferUnmap(rb)
		if !ok do return false
	}
	return true
}

// size bytes from the file into a GPU buffer, a chunk at a time
@(private = "file")
read_gpu :: proc(g: ^gpu.Device, f: ^os.File, b: wgpu.Buffer, size: u64) -> bool {
	if size == 0 do return true
	buf := make([]u8, min(size, RESUME_CHUNK))
	defer delete(buf)
	for off: u64 = 0; off < size; off += u64(len(buf)) {
		k := min(u64(len(buf)), size - off)
		if !read_bytes(f, buf[:k]) do return false
		wgpu.QueueWriteBuffer(g.queue, b, off, raw_data(buf), uint(k))
		gpu.submit_wait(g, wgpu.DeviceCreateCommandEncoder(g.device, nil)) // one chunk in flight
	}
	return true
}

// The run's state after `step` steps, to OUT.resume (through OUT.resume.tmp).
resume_save :: proc(run: ^Photo_Run, step: int) -> bool {
	t0 := time.tick_now()
	path := resume_path(run.o.export)
	tmp := fmt.tprintf("%s.tmp", path)
	fp := resume_fingerprint(run)
	live := int(run.st.tp.live)
	h := Resume_Header {
		version         = RESUME_VERSION,
		sizes           = resume_sizes(),
		step            = i64(step),
		steps           = i64(run.o.steps),
		n               = i64(run.n),
		live            = i64(live),
		sh_floats       = cpu.SH_TRAIN_FLOATS if run.st.sh != nil else 0,
		record          = b8(run.st.refine != nil),
		floor_on        = b8(run.floor_on),
		nf_reported     = b8(run.nf_reported),
		exposure_bytes  = i64(run.f.slots) * 32 if run.o.exposure else 0,
		n_order         = i64(len(run.order)),
		n_free          = i64(len(run.bref.free)),
		n_images        = i64(len(run.seen)),
		fingerprint     = i64(len(fp)),
		elapsed         = time.duration_seconds(time.tick_since(run.t1)),
		box_centre      = run.box_centre,
		box_extent      = run.box_extent,
		median_size     = run.median_size,
		brefines        = i64(run.brefines),
		brefines_logged = i64(run.brefines_logged),
		refines         = i64(run.refines),
		refines_logged  = i64(run.refines_logged),
		clipped         = i64(run.clipped),
		bref_ms         = run.bref_ms,
		refine_ms       = run.refine_ms,
		bsum            = run.bsum,
		rsum            = run.rsum,
		nf_last         = run.nf_last,
		before          = run.before,
		tbefore         = run.tbefore,
		rng             = run.rng,
		refine_rng      = run.refine_rng,
		bg_rng          = run.bg_rng,
	}
	copy(h.magic[:], RESUME_MAGIC)
	f, err := os.create(tmp)
	if err != nil {
		fmt.eprintfln("train: %s: %v", tmp, err)
		return false
	}
	ok := write_bytes(f, mem.ptr_to_bytes(&h)) && write_bytes(f, transmute([]u8)fp)
	order := make([]i64, len(run.order))
	defer delete(order)
	for v, k in run.order do order[k] = i64(v)
	free := make([]i64, len(run.bref.free))
	defer delete(free)
	for v, k in run.bref.free do free[k] = i64(v)
	ok = ok && write_slice(f, order) && write_slice(f, free) && write_slice(f, run.step_photo[:step]) && write_slice(f, run.seen)
	nl := u64(live)
	ok = ok && write_gpu(run.g, f, run.st.tp.params, nl * 64) && write_gpu(run.g, f, run.f.m, nl * 64) && write_gpu(run.g, f, run.f.v, nl * 64)
	if run.st.refine != nil do ok = ok && write_gpu(run.g, f, run.st.refine.record, nl * 16)
	if run.st.sh != nil {
		sz := sh_bytes(u32(live))
		ok = ok && write_gpu(run.g, f, run.st.sh.sh, sz) && write_gpu(run.g, f, run.st.sh.m, sz) && write_gpu(run.g, f, run.st.sh.v, sz)
	}
	ok = ok && write_gpu(run.g, f, run.f.exposure, u64(h.exposure_bytes)) && write_gpu(run.g, f, run.f.bad, cpu.NONFINITE_BYTES) && write_slice(f, run.ps.poses)
	if os.close(f) != nil do ok = false
	if !ok {
		fmt.eprintfln("train: writing %s failed; the last whole %s is kept", tmp, path)
		os.remove(tmp)
		return false
	}
	if rerr := os.rename(tmp, path); rerr != nil {
		fmt.eprintfln("train: %s to %s: %v", tmp, path, rerr)
		return false
	}
	fmt.printfln("train: step %d saved to %s (%d live splats; %.1f s); --resume goes on from here", step, path, live, time.duration_seconds(time.tick_since(t0)))
	return true
}

// After the set-up, the state OUT.resume holds put back; the step to go on
// from. False, said, if there is none or it was written for other flags.
resume_load :: proc(run: ^Photo_Run) -> (step: int, ok: bool) {
	path := resume_path(run.o.export)
	f, err := os.open(path)
	if err != nil {
		fmt.eprintfln("train: --resume: %s: %v (a run saves it every --save-every steps)", path, err)
		return
	}
	defer os.close(f)
	h: Resume_Header
	if !read_bytes(f, mem.ptr_to_bytes(&h)) || string(h.magic[:len(RESUME_MAGIC)]) != RESUME_MAGIC {
		fmt.eprintfln("train: --resume: %s is not a resume file", path)
		return
	}
	if h.version != RESUME_VERSION || h.sizes != resume_sizes() {
		fmt.eprintfln("train: --resume: %s was written by another build of osplat (version %d, sizes %v; this one %d, %v)", path, h.version, h.sizes, RESUME_VERSION, resume_sizes())
		return
	}
	fp_saved := make([]u8, h.fingerprint)
	defer delete(fp_saved)
	if !read_bytes(f, fp_saved) do return
	fp := resume_fingerprint(run)
	if string(fp_saved) != fp {
		fmt.eprintfln("train: --resume: %s was written for other flags; give the ones it was written with\n  saved: %s\n  now:   %s", path, string(fp_saved), fp)
		return
	}
	sh_floats := i64(cpu.SH_TRAIN_FLOATS) if run.st.sh != nil else 0
	exposure_bytes := i64(run.f.slots) * 32 if run.o.exposure else 0
	if h.n != i64(run.n) || h.live > h.n || h.step <= 0 || h.step >= h.steps || h.sh_floats != sh_floats || h.record != b8(run.st.refine != nil) ||
	   h.exposure_bytes != exposure_bytes || h.n_order != i64(len(run.order)) || h.n_images != i64(len(run.seen)) || h.n_free > h.live {
		fmt.eprintfln("train: --resume: %s does not fit this run (step %d of %d, %d of %d splats)", path, h.step, h.steps, h.live, h.n)
		return
	}
	step = int(h.step)
	order := make([]i64, h.n_order)
	defer delete(order)
	free := make([]i64, h.n_free)
	defer delete(free)
	if !read_slice(f, order) || !read_slice(f, free) || !read_slice(f, run.step_photo[:step]) || !read_slice(f, run.seen) {
		fmt.eprintfln("train: --resume: %s is cut short", path)
		return
	}
	for v, k in order do run.order[k] = int(v)
	clear(&run.bref.free)
	for v in free do append(&run.bref.free, int(v))
	nl := u64(h.live)
	ok = read_gpu(run.g, f, run.st.tp.params, nl * 64) && read_gpu(run.g, f, run.f.m, nl * 64) && read_gpu(run.g, f, run.f.v, nl * 64)
	if run.st.refine != nil do ok = ok && read_gpu(run.g, f, run.st.refine.record, nl * 16)
	if run.st.sh != nil {
		sz := sh_bytes(u32(nl))
		ok = ok && read_gpu(run.g, f, run.st.sh.sh, sz) && read_gpu(run.g, f, run.st.sh.m, sz) && read_gpu(run.g, f, run.st.sh.v, sz)
	}
	ok = ok && read_gpu(run.g, f, run.f.exposure, u64(h.exposure_bytes)) && read_gpu(run.g, f, run.f.bad, cpu.NONFINITE_BYTES) && read_slice(f, run.ps.poses)
	if !ok {
		fmt.eprintfln("train: --resume: %s is cut short", path)
		return
	}
	// the slots past the live as the set-up left them: never drawn
	run.st.tp.live = u32(h.live)
	run.f.live = u32(h.live)
	run.floor_on = bool(h.floor_on)
	run.nf_reported = bool(h.nf_reported)
	run.box_centre, run.box_extent, run.median_size = h.box_centre, h.box_extent, h.median_size
	run.brefines, run.brefines_logged = int(h.brefines), int(h.brefines_logged)
	run.refines, run.refines_logged = int(h.refines), int(h.refines_logged)
	run.clipped = int(h.clipped)
	run.bref_ms, run.refine_ms = h.bref_ms, h.refine_ms
	run.bsum, run.rsum, run.nf_last = h.bsum, h.rsum, h.nf_last
	run.before, run.tbefore = h.before, h.tbefore
	// in place: the generators point at these
	run.rng, run.refine_rng, run.bg_rng = h.rng, h.refine_rng, h.bg_rng
	run.t1 = time.tick_add(time.tick_now(), -time.Duration(h.elapsed * f64(time.Second)))
	photo_run_target(run, run.order[step % len(run.order)])
	fmt.printfln("train: resumed from %s: step %d of %d, %d live splats (%.0f s trained before)", path, step, h.steps, h.live, h.elapsed)
	return step, true
}
