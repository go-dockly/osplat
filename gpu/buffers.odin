package gpu

// Small helpers every pass uses: submit, map and read back, release, and
// the 2D dispatch that folds past 65,535 workgroups.

import "vendor:wgpu"

submit_wait :: proc(g: ^Device, enc: wgpu.CommandEncoder, wait := false) {
	c := wgpu.CommandEncoderFinish(enc, nil)
	wgpu.QueueSubmit(g.queue, {c})
	wgpu.CommandBufferRelease(c)
	wgpu.CommandEncoderRelease(enc)
	if wait do wgpu.DevicePoll(g.device, true)
}

// Maps a readback buffer and waits; false if it failed.
map_wait :: proc(g: ^Device, rb: wgpu.Buffer, size: u64) -> bool {
	mapped := false
	wgpu.BufferMapAsync(rb, {.Read}, 0, uint(size), {mode = .AllowProcessEvents, callback = proc "c" (status: wgpu.MapAsyncStatus, message: string, ud1, ud2: rawptr) {
		(^bool)(ud1)^ = status == .Success
	}, userdata1 = &mapped})
	wgpu.DevicePoll(g.device, true)
	wgpu.InstanceProcessEvents(g.instance)
	return mapped
}

// the first len(into) rows of a buffer, read back
read_rows :: proc(g: ^Device, b: wgpu.Buffer, into: $T/[]$E) -> bool {
	size := u64(len(into) * size_of(E))
	if size == 0 do return true
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "rows readback", usage = {.MapRead, .CopyDst}, size = size})
	defer release_buffer(rb)
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, b, 0, rb, 0, size)
	submit_wait(g, enc)
	if !map_wait(g, rb, size) do return false
	copy(into, wgpu.BufferGetConstMappedRangeSlice(rb, 0, uint(len(into)), E))
	wgpu.BufferUnmap(rb)
	return true
}

release_buffer :: proc(b: wgpu.Buffer) {
	if b == nil do return
	wgpu.BufferDestroy(b)
	wgpu.BufferRelease(b)
}

// Workgroups for n threads, folded into y past the 65,535 a dimension allows.
dispatch_2d :: proc(n: u32, wg: u32) -> (x, y: u32) {
	groups := (n + wg - 1) / wg
	x = min(groups, 65535)
	y = (groups + x - 1) / x if x > 0 else 0
	return
}
