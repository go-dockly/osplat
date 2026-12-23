package viewer

// What a viewer run measures and says: the frame times, the --sweep
// schedule, the window title's readout, and the summary at the end.

import "core:fmt"
import "core:strings"
import "core:time"

import "../cpu"
import "../../owgpu/gpu"
import "../render"

// How long each sweep phase settles (pipeline switch, readbacks of the
// phase before) before it is recorded.
SWEEP_SETTLE :: 0.5

Sweep_Phase :: struct {
	variant: render.Raster_Variant,
	bin:     render.Bin_Variant,
}

// --sweep: every raster variant with the binning asked for, then the
// variant asked for with the other binning, opts.sweep seconds each.
Sweep :: struct {
	phases:  [dynamic]Sweep_Phase,
	frames:  [][dynamic]f64, // each phase's frame times, once settled
	phase:   int,            // this frame's phase, or -1
	settled: bool,           // past the phase's first SWEEP_SETTLE seconds
}

sweep_init :: proc(opts: Options) -> (sw: Sweep) {
	sw.phases = make([dynamic]Sweep_Phase)
	if opts.sweep > 0 {
		for v in render.Raster_Variant do append(&sw.phases, Sweep_Phase{v, opts.bin})
		append(&sw.phases, Sweep_Phase{opts.raster, .Folded if opts.bin == .Count else .Count})
	}
	sw.frames = make([][dynamic]f64, len(sw.phases))
	sw.phase = -1
	return
}

sweep_destroy :: proc(sw: ^Sweep) {
	for &f in sw.frames do delete(f)
	delete(sw.frames)
	delete(sw.phases)
}

// Which phase this frame is in, `since` seconds after the start (the
// warm-up left out first); true once the last phase is over.
sweep_update :: proc(sw: ^Sweep, since: f64, mode: Draw_Mode, opts: Options) -> (done: bool) {
	sw.phase, sw.settled = -1, false
	if len(sw.phases) == 0 || mode != .Tiles do return false
	t := since - time.duration_seconds(WARM_UP)
	if t < 0 do return false
	ph := int(t / opts.sweep)
	if ph >= len(sw.phases) do return true
	sw.phase = ph
	sw.settled = t - f64(ph) * opts.sweep >= SWEEP_SETTLE
	return false
}

// Frame time is the interval between presents. A frame the surface did not
// give a texture for (window hidden, minimised, mid-resize) is not a frame:
// counting it once made an idle loop read as 51,000 fps.
Frame_Stats :: struct {
	frames_ms:    [dynamic]f64, // after the warm-up
	recent:       cpu.Rolling,  // since the last readout
	last_present: time.Tick,
	skipped:      Skipped,
	game_frames:  int, // after the warm-up
	game_resorts: int,
}

frame_stats_init :: proc() -> Frame_Stats {
	return {frames_ms = make([dynamic]f64, 0, 1 << 16)}
}

frame_stats_destroy :: proc(fs: ^Frame_Stats) {
	delete(fs.frames_ms)
}

// What the frame came to: a presented frame's time since the last one, or
// a gap that is not a frame time.
frame_stats_record :: proc(fs: ^Frame_Stats, result: Frame_Result, start: time.Tick, sw: ^Sweep) {
	switch result {
	case .Presented:
		t := time.tick_now()
		if fs.last_present != {} {
			dt_ms := time.duration_milliseconds(time.tick_diff(fs.last_present, t))
			if time.tick_diff(start, t) > WARM_UP do append(&fs.frames_ms, dt_ms)
			if sw.phase >= 0 && sw.settled do append(&sw.frames[sw.phase], dt_ms)
			cpu.rolling_push(&fs.recent, dt_ms)
		}
		fs.last_present = t
	case .Occluded:
		fs.skipped.occluded += 1
		fs.last_present = {}
		time.sleep(10 * time.Millisecond) // nothing to draw: do not spin
	case .Reconfigured:
		fs.skipped.reconfigured += 1
		fs.last_present = {}
	}
}

// The window title: the last half second's frame times and GPU times per
// pass (both windows start again), the camera and the cut, the counts.
window_title :: proc(g: ^gpu.Device, vw: ^Viewer, fs: ^Frame_Stats, mode: Draw_Mode, camera: Camera_Kind, game: cpu.Game, art_px: [2]f32, ed: Cut_Editor, er: Eraser, spotter: Spotter) -> cstring {
	s := cpu.rolling_summary(&fs.recent)
	cpu.rolling_clear(&fs.recent)
	gpu_parts := make([dynamic]string, context.temp_allocator)
	for which in render.Timed {
		r := cpu.rolling_summary(&vw.timer.recent[which])
		if r.frames > 0 do append(&gpu_parts, fmt.tprintf("%s %.2f", render.TIMED_NAMES[which], r.mean_ms))
		cpu.rolling_clear(&vw.timer.recent[which])
	}
	cam_part := fmt.tprintf("orbit SH %d", vw.project.sh_degree) if vw.project.sh_on else "orbit"
	if camera == .Game do cam_part = fmt.tprintf("game az %.0f h %.3g, %dx%d px%s", game.azimuth, game.view_height, i32(art_px.x), i32(art_px.y), cut_editor_status(ed))
	cam_part = fmt.tprintf("%s%s%s", cam_part, eraser_status(er), spotter_status(spotter))
	if mode == .Mesh do return fmt.ctprintf(
		"osplat  %.0f fps  %.2f ms  p95 %.2f  |  %s  mesh  |  gpu ms: %s  |  %.2f M triangles, %d samples a pixel  |  %dx%d %v  %v  |  %d errors",
		s.mean_fps, s.mean_ms, s.p95_ms, cam_part, strings.join(gpu_parts[:], "  ", context.temp_allocator), f64(vw.mesh.tris) / 1e6, vw.mesh.samples,
		g.config.width, g.config.height, g.config.presentMode, g.backend, gpu.errors,
	)
	return fmt.ctprintf(
		"osplat  %.0f fps  %.2f ms  p95 %.2f  |  %s  %v%s  |  gpu ms: %s  |  %.1f M pairs  |  %.2f of %.2f M %s  |  %dx%d %v  %v  |  %d errors",
		s.mean_fps, s.mean_ms, s.p95_ms, cam_part, mode, " crisp" if input.crisp && mode == .Gaussians else "", strings.join(gpu_parts[:], "  ", context.temp_allocator),
		f64(vw.timer.pairs) / 1e6, f64(vw.timer.visible) / 1e6, f64(vw.splats.count) / 1e6, "sorted" if camera == .Game else "visible",
		g.config.width, g.config.height, g.config.presentMode, g.backend, gpu.errors,
	)
}

// The run's summary: frame times, GPU times per pass, the sweep's table,
// --stats, the game camera's re-sorts and where it ended.
print_summary :: proc(g: ^gpu.Device, vw: ^Viewer, fs: ^Frame_Stats, sw: ^Sweep, mode: Draw_Mode, camera: Camera_Kind, game: cpu.Game, art_px: [2]f32, opts: Options) {
	s := cpu.summarize(fs.frames_ms[:])
	fmt.printfln(
		"summary: %d frames after %v warm-up  mean %.2f ms (%.0f fps)  p50 %.2f  p95 %.2f  p99 %.2f  max %.2f  |  %dx%d px, %v, %v  |  %d wgpu errors  |  skipped: %d hidden, %d surface reconfigured",
		s.frames, WARM_UP, s.mean_ms, s.mean_fps, s.p50_ms, s.p95_ms, s.p99_ms, s.max_ms,
		g.config.width, g.config.height, g.config.presentMode, g.backend, gpu.errors,
		fs.skipped.occluded, fs.skipped.reconfigured,
	)
	if vw.timer.queries != nil {
		variant_part := ""
		if mode == .Tiles do variant_part = fmt.tprintf(" (%s, %s binning)", render.RASTER_SHAPES[vw.tiles.variant].name, "folded" if vw.tiles.bin == .Folded else "count")
		if mode == .Mesh do fmt.printfln("gpu: mesh at the end, %.2f M triangles, %d samples a pixel", f64(vw.mesh.tris) / 1e6, vw.mesh.samples)
		else do fmt.printfln("gpu: %v%s%s at the end, %.2f M visible, %.2f M tile pairs", mode, " crisp" if input.crisp && mode == .Gaussians else "", variant_part, f64(vw.timer.visible) / 1e6, f64(vw.timer.pairs) / 1e6)
		for which in render.Timed {
			a := cpu.summarize(vw.timer.all[which][:])
			if a.frames == 0 && vw.timer.invalid[which] == 0 do continue
			fmt.printfln(
				"gpu %-10s %5d timed (%d invalid)  mean %6.2f ms  p50 %6.2f  p95 %6.2f  max %6.2f",
				render.TIMED_NAMES[which], a.frames, vw.timer.invalid[which], a.mean_ms, a.p50_ms, a.p95_ms, a.max_ms,
			)
		}
	}
	if len(sw.phases) > 0 {
		fmt.printfln(
			"sweep: %d phases of %.3g s, the first %.1f s of each left out  |  %v camera, %dx%d px",
			len(sw.phases), opts.sweep, SWEEP_SETTLE, camera, u32(art_px.x) if camera == .Game else g.config.width, u32(art_px.y) if camera == .Game else g.config.height,
		)
		fmt.println("sweep raster    bin      wg mem   frames  frame ms   p95  raster ms  bin ms")
		for ph, k in sw.phases {
			f := cpu.summarize(sw.frames[k][:])
			sums: [render.Timed]f64
			counts: [render.Timed]int
			for tt in vw.timer.tagged do if tt.tag == k {
				sums[tt.which] += tt.ms
				counts[tt.which] += 1
			}
			mean :: proc(sum: f64, n: int) -> f64 {return sum / f64(n) if n > 0 else 0}
			fmt.printfln(
				"sweep %-9s %-7s %5.1f kB  %6d  %8.2f  %5.1f  %9.2f  %6.2f",
				render.RASTER_SHAPES[ph.variant].name, "folded" if ph.bin == .Folded else "count", f64(render.raster_shared_bytes(ph.variant)) / 1024,
				f.frames, f.mean_ms, f.p95_ms, mean(sums[.Raster], counts[.Raster]), mean(sums[.Bin], counts[.Bin]),
			)
		}
	}
	if opts.stats do print_stats(g, &vw.tiles, mode, sw.phases[:], &vw.timer)
	if fs.game_frames > 0 {
		_, scale := cpu.cover({f32(g.config.width), f32(g.config.height)}, art_px)
		fmt.printfln(
			"game: art %dx%d at ss %d (%dx%d px, x%.2f over the window)  |  %d re-sorts in %d frames (one every %.1f)  |  at the end: --view %.4g,%.4g,%.4g,%.4g,%.4g",
			opts.art.x, opts.art.y, opts.ss, i32(art_px.x), i32(art_px.y), scale, fs.game_resorts, fs.game_frames, f64(fs.game_frames) / f64(max(fs.game_resorts, 1)),
			game.target.x, game.target.y, game.target.z, game.azimuth, game.view_height,
		)
	}
	if fs.skipped.occluded > 0 {
		fmt.println("note: the window was hidden or covered for part of the run; macOS gives no frames then, and those times are not in the summary")
	}
}

// --stats: what the raster did in the last frame (tiles_count), and the
// run's mean raster time divided by it. The counts are of one frame, the
// time is the mean of every frame timed: the same thing for a still camera,
// an approximation with --turn. The raster time includes find_ranges, a
// small share. With --sweep, one row per phase, each with its own variant's
// counts and that phase's raster time.
print_stats :: proc(g: ^gpu.Device, tl: ^render.Tiles, mode: Draw_Mode, phases: []Sweep_Phase, timer: ^render.Gpu_Timer) {
	if mode != .Tiles || tl.raster == nil || !tl.stats {
		fmt.println("stats: only the tiles mode is counted, and the run ended in another (P)")
		return
	}
	// how the pairs spread over the tiles: a long list runs its batches one
	// after another in one workgroup, perhaps while the rest of the GPU idles
	if lengths, ok := render.tiles_lengths(g, tl, context.temp_allocator); ok {
		d := cpu.tile_spread(lengths)
		fmt.printfln(
			"stats tiles: %d tiles, %d with pairs  |  pairs a tile: mean %.0f, p50 %d, p90 %d, p99 %d, max %d (%.1f x the mean, %d batches of 256)  |  the heaviest 1%% (%d tiles) hold %.1f%% of the pairs",
			d.tiles, d.used, d.mean, d.p50, d.p90, d.p99, d.max, f64(d.max) / max(d.mean, 1), (d.max + 255) / 256, d.top_n, 100 * d.top_share,
		)
	}
	px := f64(tl.w * tl.h)
	ns :: proc(ms: f64, n: u64) -> f64 {return ms * 1e6 / f64(n) if n > 0 && ms > 0 else 0}
	if len(phases) == 0 {
		n, pairs, ok := render.tiles_count(g, tl, tl.variant)
		if !ok do return
		fmt.printfln(
			"stats: %s (%s binning), %dx%d px, the last frame: %.2f M pairs  |  loaded %.2f M (%.2f a pair)  |  walked %.2f M (%.1f a px, %.1f a loaded)  |  blended %.2f M (%.1f a px, %.0f%% of walked)  |  opaque %.1f%% of px",
			render.RASTER_SHAPES[tl.variant].name, "folded" if tl.bin == .Folded else "count", tl.w, tl.h, f64(pairs) / 1e6,
			f64(n.loaded) / 1e6, f64(n.loaded) / max(f64(pairs), 1),
			f64(n.walked) / 1e6, f64(n.walked) / px, f64(n.walked) / max(f64(n.loaded), 1),
			f64(n.blended) / 1e6, f64(n.blended) / px, 100 * f64(n.blended) / max(f64(n.walked), 1),
			100 * f64(n.opaque) / px,
		)
		if timer.queries == nil {
			fmt.println("stats: no timestamp queries, so no time per entry")
			return
		}
		r := cpu.summarize(timer.all[.Raster][:])
		fmt.printfln(
			"stats: raster %.2f ms (mean of %d frames): %.2f ns a loaded entry, %.3f ns a walked, %.3f ns a blended",
			r.mean_ms, r.frames, ns(r.mean_ms, n.loaded), ns(r.mean_ms, n.walked), ns(r.mean_ms, n.blended),
		)
		return
	}
	// --sweep: counts per variant (binning does not change them), times per phase
	counted: [render.Raster_Variant]Maybe(cpu.Raster_Counts)
	pairs: u32
	fmt.printfln("stats: %dx%d px, the last frame's pairs; counts per variant, the raster time of each sweep phase", tl.w, tl.h)
	fmt.println("stats raster    bin      loaded M  walked/px  blended/px  raster ms  ns/loaded  ns/walked  ns/blended")
	for ph, k in phases {
		if counted[ph.variant] == nil {
			n, p, ok := render.tiles_count(g, tl, ph.variant)
			if !ok do return
			counted[ph.variant], pairs = n, p
		}
		n := counted[ph.variant].?
		sum, cnt := 0.0, 0
		for tt in timer.tagged do if tt.tag == k && tt.which == .Raster {
			sum += tt.ms
			cnt += 1
		}
		ms := sum / f64(cnt) if cnt > 0 else 0
		fmt.printfln(
			"stats %-9s %-7s %9.2f  %9.1f  %10.1f  %9.2f  %9.2f  %9.3f  %10.3f",
			render.RASTER_SHAPES[ph.variant].name, "folded" if ph.bin == .Folded else "count",
			f64(n.loaded) / 1e6, f64(n.walked) / px, f64(n.blended) / px, ms, ns(ms, n.loaded), ns(ms, n.walked), ns(ms, n.blended),
		)
	}
	fmt.printfln("stats: %.2f M pairs in the last frame", f64(pairs) / 1e6)
}
