package render

import "vendor:wgpu"

import "../cpu"
import "../../owgpu/gpu"

// ---------------------------------------------------------------------------
// GPU timing: a pair of timestamp queries around each pass, resolved and
// copied into one of a few small readback buffers with the visible count and
// the tile pairs wanted, mapped a frame or two later. A frame never waits for
// its own times; when every buffer is still in flight, that frame is simply
// not timed. Only passes that ran in a frame are read from it, so a pass a
// mode skips cannot leave a stale time behind.
// ---------------------------------------------------------------------------

Timed :: enum {
	Project,
	Reproject, // the game camera between re-sorts
	Sort,      // depth sort
	Bin,       // tiles: count, scan, emit
	Tile_Sort, // tiles: the pairs by tile
	Raster,    // tiles: ranges and the per-tile blend
	Draw,      // the render pass (hardware splats or the blit, and the grid)
}

TIMED_NAMES := [Timed]string {
	.Project   = "project",
	.Reproject = "reproject",
	.Sort      = "sort",
	.Bin       = "bin",
	.Tile_Sort = "tile sort",
	.Raster    = "raster",
	.Draw      = "draw",
}

TIMER_QUERIES :: 2 * len(Timed)
TIMER_RING :: 4
READBACK_BYTES :: (TIMER_QUERIES * 8 + 8 + 15) / 16 * 16 // ticks, visible count, pairs wanted

Timer_Slot :: struct {
	buffer:  wgpu.Buffer,
	pending: bool,
	ran:     bit_set[Timed],
	tag:     int, // the timer's tag when this frame was encoded
	timer:   ^Gpu_Timer,
}

// A time recorded under a tag (--sweep: the phase), so a readback arriving
// a frame or two late still counts for the phase that ran it.
Tagged_Time :: struct {
	tag:   int,
	which: Timed,
	ms:    f64,
}

Gpu_Timer :: struct {
	queries:   wgpu.QuerySet,
	resolve:   wgpu.Buffer,
	slots:     [TIMER_RING]Timer_Slot,
	period_ns: f32,
	use_slot:  int, // -1: this frame is not timed
	ran:       bit_set[Timed], // passes encoded this frame
	writes:    [Timed]wgpu.PassTimestampWrites,
	record:    bool, // past the warm-up
	ms:        [Timed]f64,
	all:       [Timed][dynamic]f64,
	recent:    [Timed]cpu.Rolling,
	invalid:   [Timed]int, // samples whose end was not after their begin
	visible:   u32,
	pairs:     u32, // tile pairs wanted in the last timed frame
	tag:       int, // set per frame; < 0: not tagged
	tagged:    [dynamic]Tagged_Time,
}

timer_init :: proc(g: ^gpu.Device, t: ^Gpu_Timer) {
	t.use_slot = -1
	t.tag = -1
	if !g.has_timestamps do return
	t.queries = wgpu.DeviceCreateQuerySet(g.device, &{label = "pass times", type = .Timestamp, count = TIMER_QUERIES})
	t.resolve = wgpu.DeviceCreateBuffer(g.device, &{label = "timestamp resolve", usage = {.QueryResolve, .CopySrc}, size = TIMER_QUERIES * 8})
	for &s in t.slots {
		s.buffer = wgpu.DeviceCreateBuffer(g.device, &{label = "timestamp readback", usage = {.MapRead, .CopyDst}, size = READBACK_BYTES})
		s.timer = t
	}
	t.period_ns = wgpu.QueueGetTimestampPeriod(g.queue)
}

// The timestampWrites for a pass about to be encoded, or nil without
// timestamps. Marks the pass as run this frame.
timer_writes :: proc(t: ^Gpu_Timer, which: Timed) -> ^wgpu.PassTimestampWrites {
	if t == nil || t.queries == nil do return nil
	t.ran += {which}
	t.writes[which] = {querySet = t.queries, beginningOfPassWriteIndex = u32(2 * int(which)), endOfPassWriteIndex = u32(2 * int(which) + 1)}
	return &t.writes[which]
}

timer_begin_frame :: proc(t: ^Gpu_Timer) {
	t.ran = {}
}

// After the passes: resolve the queries and copy them, with the counts, to
// a free readback buffer.
timer_encode :: proc(t: ^Gpu_Timer, enc: wgpu.CommandEncoder, args: wgpu.Buffer, pair_args: wgpu.Buffer = nil) {
	t.use_slot = -1
	if t.queries == nil do return
	for s, i in t.slots do if !s.pending {
		t.use_slot = i
		break
	}
	if t.use_slot < 0 do return
	wgpu.CommandEncoderResolveQuerySet(enc, t.queries, 0, TIMER_QUERIES, t.resolve, 0)
	dst := t.slots[t.use_slot].buffer
	wgpu.CommandEncoderCopyBufferToBuffer(enc, t.resolve, 0, dst, 0, TIMER_QUERIES * 8)
	if args != nil do wgpu.CommandEncoderCopyBufferToBuffer(enc, args, VISIBLE_OFFSET, dst, TIMER_QUERIES * 8, 4)
	if pair_args != nil do wgpu.CommandEncoderCopyBufferToBuffer(enc, pair_args, 8, dst, TIMER_QUERIES * 8 + 4, 4)
	t.slots[t.use_slot].ran = t.ran
	t.slots[t.use_slot].tag = t.tag
}

// After the submit: ask for the buffer; the callback fills in the times.
timer_after_submit :: proc(t: ^Gpu_Timer) {
	if t.use_slot < 0 do return
	s := &t.slots[t.use_slot]
	s.pending = true
	wgpu.BufferMapAsync(s.buffer, {.Read}, 0, READBACK_BYTES, {mode = .AllowProcessEvents, callback = on_timer_mapped, userdata1 = s})
}

@(private = "file")
on_timer_mapped :: proc "c" (status: wgpu.MapAsyncStatus, message: string, ud1, ud2: rawptr) {
	s := (^Timer_Slot)(ud1)
	t := s.timer
	defer s.pending = false
	if status != .Success do return
	context = gpu.main_ctx
	data := wgpu.BufferGetConstMappedRangeSlice(s.buffer, 0, READBACK_BYTES / 4, u32)
	ticks: [TIMER_QUERIES]u64
	for k in 0 ..< TIMER_QUERIES do ticks[k] = u64(data[2 * k]) | u64(data[2 * k + 1]) << 32
	t.visible = data[2 * TIMER_QUERIES]
	if .Bin in s.ran do t.pairs = data[2 * TIMER_QUERIES + 1]
	wgpu.BufferUnmap(s.buffer)

	// On the M4 Pro the render pass's pair came back with end <= begin in
	// most frames; such a pair is not a time. It is counted, not recorded
	// as 0, which is what once made the draw read p50 0.00 ms.
	for which in s.ran {
		a, b := ticks[2 * int(which)], ticks[2 * int(which) + 1]
		if b > a {
			t.ms[which] = f64(b - a) * f64(t.period_ns) / 1e6
			cpu.rolling_push(&t.recent[which], t.ms[which])
			if t.record do append(&t.all[which], t.ms[which])
			if s.tag >= 0 do append(&t.tagged, Tagged_Time{s.tag, which, t.ms[which]})
		} else if t.record {
			t.invalid[which] += 1
		}
	}
}

timer_destroy :: proc(t: ^Gpu_Timer) {
	for &s in t.slots do gpu.release_buffer(s.buffer)
	gpu.release_buffer(t.resolve)
	if t.queries != nil do wgpu.QuerySetRelease(t.queries)
	for &a in t.all do delete(a)
	delete(t.tagged)
	t^ = {}
}
