package main

// GPU radix sort of (key, value) pairs (plan step 4): least significant digit
// first, 4 bits a pass, stable, so its result equals cpu.radix_sort_pairs
// entry for entry. No subgroup operations (an optional WebGPU feature) and no
// 64-bit atomics (WGSL has none). Keys are cpu.depth_key's 16 bits: four
// passes. Each pass is three kernels over blocks of 4096 keys, 16 per thread,
// each thread's 16 consecutive:
//   histogram  per block, how many keys have each of the 16 digits
//              -> hist[digit * blocks + block]
//   scan       exclusive prefix sum over hist: hist[d * blocks + b] is now
//              where block b's keys with digit d start in the output
//   scatter    each thread counts its 16 keys per digit into a 16 x 256
//              table in workgroup memory; one exclusive scan of that table,
//              digit-major, gives every thread the block-local position of
//              its first key of each digit, and walking its keys in order
//              keeps them stable. About 20 barriers per 4096 keys.
// Version 1 used 8-bit digits and sorted each 256-key block with eight
// one-bit splits: 64 barriers per 256 keys and a histogram of 8.5 M entries;
// on the M4 Pro it took 28.5 ms for 8.53 M pairs.
// The number of pairs is read on the GPU from the draw arguments the project
// pass counted into, so nothing waits for the CPU; the kernels are dispatched
// for the most there can be and blocks past the count do nothing.

import "core:fmt"

import "vendor:wgpu"

import "cpu"

SORT_WG :: 256
SORT_KPT :: 16                     // keys per thread
SORT_BLOCK :: SORT_WG * SORT_KPT   // keys per workgroup
SORT_DIGIT_BITS :: 4
SORT_BINS :: 1 << SORT_DIGIT_BITS
SORT_PASSES :: cpu.DEPTH_KEY_BITS / SORT_DIGIT_BITS // 4: even, so the result ends where it started
#assert(SORT_PASSES % 2 == 0)

SORT_WGSL :: `
const KPT: u32 = 16u;
const BLOCK: u32 = 4096u;
const BINS: u32 = 16u;

struct Sort_Params {
	shift: u32,
	blocks: u32,
	_a: u32,
	_b: u32,
}
@group(0) @binding(0) var<uniform> SP: Sort_Params;
@group(0) @binding(1) var<storage, read> draw_args: array<u32>; // [1] = number of pairs
@group(0) @binding(2) var<storage, read> keys_in: array<u32>;
@group(0) @binding(3) var<storage, read> vals_in: array<u32>;
@group(0) @binding(4) var<storage, read_write> hist: array<u32>;
@group(0) @binding(5) var<storage, read_write> keys_out: array<u32>;
@group(0) @binding(6) var<storage, read_write> vals_out: array<u32>;

var<workgroup> counts: array<atomic<u32>, 16>;
var<workgroup> table: array<u32, 4096>; // [digit * 256 + thread]
var<workgroup> tsum: array<u32, 256>;
var<workgroup> s_n: u32;

fn block_index(wid: vec3<u32>, nwg: vec3<u32>) -> u32 {
	return wid.x + wid.y * nwg.x;
}

fn digit_of(key: u32) -> u32 {
	return (key >> SP.shift) & (BINS - 1u);
}

@compute @workgroup_size(256)
fn histogram(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let b = block_index(wid, nwg);
	if (b >= SP.blocks) { return; }
	if (t < BINS) { atomicStore(&counts[t], 0u); }
	workgroupBarrier();
	let n = draw_args[1];
	var c: array<u32, 16>;
	let base = b * BLOCK + t * KPT;
	for (var k = 0u; k < KPT; k++) {
		let i = base + k;
		if (i < n) {
			let d = digit_of(keys_in[i]);
			c[d] = c[d] + 1u;
		}
	}
	for (var d = 0u; d < BINS; d++) {
		if (c[d] != 0u) { atomicAdd(&counts[d], c[d]); }
	}
	workgroupBarrier();
	if (t < BINS) { hist[t * SP.blocks + b] = atomicLoad(&counts[t]); }
}

@compute @workgroup_size(256)
fn scatter(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let b = block_index(wid, nwg);
	if (b >= SP.blocks) { return; }
	// Blocks past the count have nothing to move: leave before the barriers.
	// The kernels are dispatched for the most pairs there can be (the tile
	// pairs' capacity is 2.4x what the orbit view uses), and these blocks
	// cost as much as full ones otherwise. The count goes through workgroup
	// memory so the exit is uniform across the workgroup.
	if (t == 0u) { s_n = draw_args[1]; }
	let n = workgroupUniformLoad(&s_n);
	if (b * BLOCK >= n) { return; }
	let base = b * BLOCK + t * KPT;

	// this thread's keys per digit
	var c: array<u32, 16>;
	for (var k = 0u; k < KPT; k++) {
		let i = base + k;
		if (i < n) {
			let d = digit_of(keys_in[i]);
			c[d] = c[d] + 1u;
		}
	}
	for (var d = 0u; d < BINS; d++) { table[d * 256u + t] = c[d]; }
	workgroupBarrier();

	// Exclusive scan of the 4096-entry table, digit-major: thread t scans
	// entries [16t, 16t + 16) in order, then the 256 thread totals are
	// scanned, then each thread adds what came before it.
	var local: array<u32, 16>;
	var run = 0u;
	for (var j = 0u; j < 16u; j++) {
		local[j] = run;
		run = run + table[t * 16u + j];
	}
	tsum[t] = run;
	workgroupBarrier();
	for (var off = 1u; off < 256u; off = off << 1u) {
		var x = 0u;
		if (t >= off) { x = tsum[t - off]; }
		workgroupBarrier();
		tsum[t] = tsum[t] + x;
		workgroupBarrier();
	}
	let before = tsum[t] - run;
	for (var j = 0u; j < 16u; j++) { table[t * 16u + j] = local[j] + before; }
	workgroupBarrier();

	// table[d * 256 + t]: block-local position of thread t's first key of
	// digit d; table[d * 256]: where digit d starts in the block.
	var next: array<u32, 16>;
	for (var d = 0u; d < BINS; d++) {
		next[d] = hist[d * SP.blocks + b] + table[d * 256u + t] - table[d * 256u];
	}
	for (var k = 0u; k < KPT; k++) {
		let i = base + k;
		if (i < n) {
			let key = keys_in[i];
			let d = digit_of(key);
			let dst = next[d];
			next[d] = dst + 1u;
			keys_out[dst] = key;
			vals_out[dst] = vals_in[i];
		}
	}
}
`


Sort :: struct {
	n_max:     u32,
	bits:      int,
	passes:    int,
	blocks:    u32,
	keys_tmp:  wgpu.Buffer,
	vals_tmp:  wgpu.Buffer,
	hist:      wgpu.Buffer,
	params:    [dynamic]wgpu.Buffer,
	module:    wgpu.ShaderModule,
	bgl:       wgpu.BindGroupLayout,
	pl:        wgpu.PipelineLayout,
	histogram: wgpu.ComputePipeline,
	scatter:   wgpu.ComputePipeline,
	groups:    [dynamic]wgpu.BindGroup,
	scan:      Scan,
	// where the sorted pairs end up: keys / vals for an even number of
	// passes, the scratch buffers for an odd one
	out_keys:  wgpu.Buffer,
	out_vals:  wgpu.Buffer,
}

// Sorts up to n_max (key, value) pairs on the low `bits` bits of the key (a
// multiple of SORT_DIGIT_BITS). The number of pairs is read on the GPU from
// word 1 of `count` (the draw arguments' instance count, or the same layout).
sort_init :: proc(g: ^Gpu, label: string, n_max: u32, keys, vals, count: wgpu.Buffer, bits: int) -> (s: Sort, ok: bool) {
	assert(bits % SORT_DIGIT_BITS == 0 && bits > 0 && bits <= 32)
	s.n_max = n_max
	s.bits = bits
	s.passes = bits / SORT_DIGIT_BITS
	s.blocks = (s.n_max + SORT_BLOCK - 1) / SORT_BLOCK
	n := u64(s.n_max)
	s.keys_tmp = wgpu.DeviceCreateBuffer(g.device, &{label = "sort keys tmp", usage = {.Storage, .CopySrc}, size = n * 4})
	s.vals_tmp = wgpu.DeviceCreateBuffer(g.device, &{label = "sort values tmp", usage = {.Storage, .CopySrc}, size = n * 4})
	hist_len := SORT_BINS * s.blocks
	s.hist = wgpu.DeviceCreateBuffer(g.device, &{label = "sort histogram", usage = {.Storage}, size = u64(hist_len) * 4})

	s.module = wgpu.DeviceCreateShaderModule(g.device, &{label = "sort.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = SORT_WGSL}})
	storage :: proc(binding: u32, read_only: bool) -> wgpu.BindGroupLayoutEntry {
		return {binding = binding, visibility = {.Compute}, buffer = {type = .ReadOnlyStorage if read_only else .Storage}}
	}
	entries := [7]wgpu.BindGroupLayoutEntry{
		{binding = 0, visibility = {.Compute}, buffer = {type = .Uniform}},
		storage(1, true), storage(2, true), storage(3, true),
		storage(4, false), storage(5, false), storage(6, false),
	}
	s.bgl = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "sort", entryCount = len(entries), entries = &entries[0]})
	s.pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "sort", bindGroupLayoutCount = 1, bindGroupLayouts = &s.bgl})
	s.histogram = wgpu.DeviceCreateComputePipeline(g.device, &{label = "histogram", layout = s.pl, compute = {module = s.module, entryPoint = "histogram"}})
	s.scatter = wgpu.DeviceCreateComputePipeline(g.device, &{label = "scatter", layout = s.pl, compute = {module = s.module, entryPoint = "scatter"}})
	if s.histogram == nil || s.scatter == nil {
		fmt.eprintln("sort: no pipeline (the error is printed above)")
		return s, false
	}

	// Ping-pong: keys -> tmp -> keys -> ...
	for pass in 0 ..< s.passes {
		params := [4]u32{u32(pass * SORT_DIGIT_BITS), s.blocks, 0, 0}
		pb := wgpu.DeviceCreateBuffer(g.device, &{label = "sort params", usage = {.Uniform, .CopyDst}, size = 16})
		wgpu.QueueWriteBuffer(g.queue, pb, 0, &params, 16)
		append(&s.params, pb)
		ik, iv, ok_, ov := keys, vals, s.keys_tmp, s.vals_tmp
		if pass % 2 == 1 do ik, iv, ok_, ov = s.keys_tmp, s.vals_tmp, keys, vals
		be := [7]wgpu.BindGroupEntry{
			{binding = 0, buffer = pb, size = 16},
			{binding = 1, buffer = count, size = 16},
			{binding = 2, buffer = ik, size = n * 4},
			{binding = 3, buffer = iv, size = n * 4},
			{binding = 4, buffer = s.hist, size = u64(hist_len) * 4},
			{binding = 5, buffer = ok_, size = n * 4},
			{binding = 6, buffer = ov, size = n * 4},
		}
		append(&s.groups, wgpu.DeviceCreateBindGroup(g.device, &{label = label, layout = s.bgl, entryCount = len(be), entries = &be[0]}))
	}
	s.out_keys, s.out_vals = keys, vals
	if s.passes % 2 == 1 do s.out_keys, s.out_vals = s.keys_tmp, s.vals_tmp

	scan_ok: bool
	s.scan, scan_ok = scan_init(g, s.hist, hist_len)
	if !scan_ok do return s, false
	return s, true
}

// Records every pass into `pass`. Each dispatch sees the previous ones'
// writes (WebGPU synchronises storage between dispatches).
sort_record :: proc(s: ^Sort, pass: wgpu.ComputePassEncoder) {
	bx, by := dispatch_2d(s.blocks * SORT_WG, SORT_WG)
	for i in 0 ..< s.passes {
		wgpu.ComputePassEncoderSetPipeline(pass, s.histogram)
		wgpu.ComputePassEncoderSetBindGroup(pass, 0, s.groups[i])
		wgpu.ComputePassEncoderDispatchWorkgroups(pass, bx, by, 1)
		scan_record(&s.scan, pass)
		wgpu.ComputePassEncoderSetPipeline(pass, s.scatter)
		wgpu.ComputePassEncoderSetBindGroup(pass, 0, s.groups[i])
		wgpu.ComputePassEncoderDispatchWorkgroups(pass, bx, by, 1)
	}
}

// The depth sort in a compute pass of its own, timed as "sort".
sort_encode :: proc(s: ^Sort, enc: wgpu.CommandEncoder, timer: ^Gpu_Timer) {
	desc := wgpu.ComputePassDescriptor{label = "sort", timestampWrites = timer_writes(timer, .Sort)}
	pass := wgpu.CommandEncoderBeginComputePass(enc, &desc)
	sort_record(s, pass)
	wgpu.ComputePassEncoderEnd(pass)
	wgpu.ComputePassEncoderRelease(pass)
}

release_buffer :: proc(b: wgpu.Buffer) {
	if b == nil do return
	wgpu.BufferDestroy(b)
	wgpu.BufferRelease(b)
}

sort_destroy :: proc(s: ^Sort) {
	scan_destroy(&s.scan)
	for gr in s.groups do wgpu.BindGroupRelease(gr)
	for pb in s.params do release_buffer(pb)
	delete(s.groups)
	delete(s.params)
	if s.histogram != nil do wgpu.ComputePipelineRelease(s.histogram)
	if s.scatter != nil do wgpu.ComputePipelineRelease(s.scatter)
	if s.pl != nil do wgpu.PipelineLayoutRelease(s.pl)
	if s.bgl != nil do wgpu.BindGroupLayoutRelease(s.bgl)
	if s.module != nil do wgpu.ShaderModuleRelease(s.module)
	release_buffer(s.keys_tmp)
	release_buffer(s.vals_tmp)
	release_buffer(s.hist)
	s^ = {}
}

// --check: project with the orbit camera, read the pairs before and after the
// sort, sort the "before" with cpu.radix_sort_pairs and compare entry for
// entry. A stable radix sort has one right answer, so any difference is a bug.
sort_check :: proc(g: ^Gpu, p: ^Project, s: ^Sort, cam: cpu.Project_Camera) -> bool {
	n := u64(p.count)
	size := 16 + 4 * n * 4 // args, then keys and values before, keys and values after
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "sort check readback", usage = {.MapRead, .CopyDst}, size = size})
	defer {
		wgpu.BufferDestroy(rb)
		wgpu.BufferRelease(rb)
	}
	project_set_camera(g, p, cam, write_src = false)
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	project_encode(p, enc, nil)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, p.args, 0, rb, 0, 16)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, p.keys, 0, rb, 16, n * 4)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, p.values, 0, rb, 16 + n * 4, n * 4)
	sort_encode(s, enc, nil)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, s.out_keys, 0, rb, 16 + 2 * n * 4, n * 4)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, s.out_vals, 0, rb, 16 + 3 * n * 4, n * 4)
	cmd := wgpu.CommandEncoderFinish(enc, nil)
	wgpu.QueueSubmit(g.queue, {cmd})
	wgpu.CommandBufferRelease(cmd)
	wgpu.CommandEncoderRelease(enc)

	mapped := false
	wgpu.BufferMapAsync(rb, {.Read}, 0, uint(size), {mode = .AllowProcessEvents, callback = proc "c" (status: wgpu.MapAsyncStatus, message: string, ud1, ud2: rawptr) {
		(^bool)(ud1)^ = status == .Success
	}, userdata1 = &mapped})
	wgpu.DevicePoll(g.device, true)
	wgpu.InstanceProcessEvents(g.instance)
	if !mapped {
		fmt.eprintln("sort check: readback failed")
		return false
	}
	defer wgpu.BufferUnmap(rb)
	words := wgpu.BufferGetConstMappedRangeSlice(rb, 0, uint(size / 4), u32)
	count := int(words[VISIBLE_OFFSET / 4])
	o := 4
	keys_before := make([]u32, count)
	vals_before := make([]u32, count)
	defer delete(keys_before)
	defer delete(vals_before)
	copy(keys_before, words[o:][:count])
	copy(vals_before, words[o + int(n):][:count])
	keys_after := words[o + 2 * int(n):][:count]
	vals_after := words[o + 3 * int(n):][:count]

	tk := make([]u32, count)
	tv := make([]u32, count)
	defer delete(tk)
	defer delete(tv)
	cpu.radix_sort_pairs(keys_before, vals_before, tk, tv, s.bits)

	wrong, first_wrong := 0, -1
	for i in 0 ..< count {
		if keys_after[i] != keys_before[i] || vals_after[i] != vals_before[i] {
			if first_wrong < 0 do first_wrong = i
			wrong += 1
		}
	}
	ordered := true
	for i in 1 ..< count do if keys_after[i - 1] > keys_after[i] {
		ordered = false
		break
	}
	ok := wrong == 0 && ordered
	fmt.printfln(
		"check sort     %d pairs  |  %d differ from the CPU's stable radix sort%s  |  keys ascending (back to front): %v  |  %s",
		count, wrong, fmt.tprintf(" (first at %d)", first_wrong) if wrong > 0 else "", ordered, "ok" if ok else "MISMATCH",
	)
	return ok
}
