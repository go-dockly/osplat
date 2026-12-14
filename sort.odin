package main

// GPU radix sort of (key, value) pairs (plan step 4): least significant digit
// first, 8 bits a pass, stable, so its result equals cpu.radix_sort_pairs
// entry for entry. No subgroup operations (an optional WebGPU feature) and no
// 64-bit atomics (WGSL has none). Each pass is three kernels over blocks of
// 256 keys:
//   histogram  per block, how many of its keys have each digit
//              -> hist[digit * blocks + block]
//   scan       exclusive prefix sum over hist, in levels of 512: now
//              hist[d * blocks + b] is where block b's keys with digit d start
//   scatter    each block sorts its 256 keys by digit, stably, with eight
//              one-bit splits in workgroup memory, then writes each key to
//              its start + its rank among the block's keys with that digit
// The number of pairs is read on the GPU from the draw arguments the project
// pass counted into, so nothing waits for the CPU; the kernels are dispatched
// for the most there can be and blocks past the count do nothing.

import "core:fmt"

import "vendor:wgpu"

import "cpu"

SORT_WG :: 256
SCAN_BLOCK :: 512 // elements a scan workgroup handles

SORT_WGSL :: `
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

var<workgroup> counts: array<atomic<u32>, 256>;
var<workgroup> s_key: array<u32, 256>;
var<workgroup> s_val: array<u32, 256>;
var<workgroup> s_dig: array<u32, 256>;
var<workgroup> s_scan: array<u32, 256>;
var<workgroup> s_start: array<u32, 256>;

fn block_index(wid: vec3<u32>, nwg: vec3<u32>) -> u32 {
	return wid.x + wid.y * nwg.x;
}

@compute @workgroup_size(256)
fn histogram(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let b = block_index(wid, nwg);
	if (b >= SP.blocks) { return; }
	atomicStore(&counts[t], 0u);
	workgroupBarrier();
	let i = b * 256u + t;
	if (i < draw_args[1]) {
		atomicAdd(&counts[(keys_in[i] >> SP.shift) & 255u], 1u);
	}
	workgroupBarrier();
	hist[t * SP.blocks + b] = atomicLoad(&counts[t]);
}

@compute @workgroup_size(256)
fn scatter(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let b = block_index(wid, nwg);
	if (b >= SP.blocks) { return; }
	let n = draw_args[1];
	let first = b * 256u;
	let i = first + t;
	let valid = i < n;
	var key = 0xffffffffu;
	var val = 0u;
	if (valid) {
		key = keys_in[i];
		val = vals_in[i];
	}
	// Past the count: digit 255. Those slots are the block's last, so after
	// a stable sort they stay last, behind every real key.
	s_key[t] = key;
	s_val[t] = val;
	s_dig[t] = select(255u, (key >> SP.shift) & 255u, valid);

	// Stable sort of the block by digit: one split per digit bit, zeros
	// before ones, each keeping its order.
	for (var bit = 0u; bit < 8u; bit++) {
		workgroupBarrier();
		let k = s_key[t];
		let v = s_val[t];
		let d = s_dig[t];
		let one = (d >> bit) & 1u;
		s_scan[t] = 1u - one;
		workgroupBarrier();
		for (var off = 1u; off < 256u; off = off << 1u) {
			var x = 0u;
			if (t >= off) { x = s_scan[t - off]; }
			workgroupBarrier();
			s_scan[t] = s_scan[t] + x;
			workgroupBarrier();
		}
		let zeros_through = s_scan[t];   // inclusive
		let zeros = s_scan[255];
		let zeros_before = zeros_through - (1u - one);
		var dst = zeros_before;
		if (one == 1u) { dst = zeros + (t - zeros_before); }
		workgroupBarrier();
		s_key[dst] = k;
		s_val[dst] = v;
		s_dig[dst] = d;
	}
	workgroupBarrier();
	let k = s_key[t];
	let v = s_val[t];
	let d = s_dig[t];
	if (t == 0u || s_dig[t - 1u] != d) { s_start[d] = t; }
	workgroupBarrier();
	var real = 0u;
	if (n > first) { real = min(256u, n - first); }
	if (t < real) {
		let dst = hist[d * SP.blocks + b] + (t - s_start[d]);
		keys_out[dst] = k;
		vals_out[dst] = v;
	}
}
`

SCAN_WGSL :: `
struct Scan_Params {
	len: u32,
	_a: u32,
	_b: u32,
	_c: u32,
}
@group(0) @binding(0) var<uniform> SC: Scan_Params;
@group(0) @binding(1) var<storage, read_write> data: array<u32>;
@group(0) @binding(2) var<storage, read_write> sums: array<u32>;

var<workgroup> tmp: array<u32, 512>;

// Exclusive scan of each 512-element block (Blelloch); the block's total
// goes to sums[block] for the next level.
@compute @workgroup_size(256)
fn scan_block(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let b = wid.x + wid.y * nwg.x;
	if (b * 512u >= SC.len) { return; }
	let i0 = b * 512u + 2u * t;
	let i1 = i0 + 1u;
	tmp[2u * t] = select(0u, data[i0], i0 < SC.len);
	tmp[2u * t + 1u] = select(0u, data[i1], i1 < SC.len);
	var offset = 1u;
	for (var d = 256u; d > 0u; d = d >> 1u) {
		workgroupBarrier();
		if (t < d) {
			let ai = offset * (2u * t + 1u) - 1u;
			let bi = offset * (2u * t + 2u) - 1u;
			tmp[bi] = tmp[bi] + tmp[ai];
		}
		offset = offset * 2u;
	}
	workgroupBarrier();
	if (t == 0u) {
		sums[b] = tmp[511];
		tmp[511] = 0u;
	}
	for (var d = 1u; d < 512u; d = d * 2u) {
		offset = offset >> 1u;
		workgroupBarrier();
		if (t < d) {
			let ai = offset * (2u * t + 1u) - 1u;
			let bi = offset * (2u * t + 2u) - 1u;
			let x = tmp[ai];
			tmp[ai] = tmp[bi];
			tmp[bi] = tmp[bi] + x;
		}
	}
	workgroupBarrier();
	if (i0 < SC.len) { data[i0] = tmp[2u * t]; }
	if (i1 < SC.len) { data[i1] = tmp[2u * t + 1u]; }
}

// Adds each block's offset, from the scanned level above.
@compute @workgroup_size(256)
fn scan_add(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let b = wid.x + wid.y * nwg.x;
	if (b * 512u >= SC.len) { return; }
	let add = sums[b];
	let i0 = b * 512u + 2u * t;
	let i1 = i0 + 1u;
	if (i0 < SC.len) { data[i0] = data[i0] + add; }
	if (i1 < SC.len) { data[i1] = data[i1] + add; }
}
`

SORT_PASSES :: 4 // 32-bit keys, 8 bits a pass; even, so the result ends where it started

Scan_Level :: struct {
	data:   wgpu.Buffer, // level 0 is the histogram
	len:    u32,
	params: wgpu.Buffer,
	group:  wgpu.BindGroup, // data + the next level's buffer as sums
}

Sort :: struct {
	n_max:      u32,
	blocks:     u32,
	keys_tmp:   wgpu.Buffer,
	vals_tmp:   wgpu.Buffer,
	hist:       wgpu.Buffer,
	params:     [SORT_PASSES]wgpu.Buffer,
	sort_mod:   wgpu.ShaderModule,
	scan_mod:   wgpu.ShaderModule,
	sort_bgl:   wgpu.BindGroupLayout,
	scan_bgl:   wgpu.BindGroupLayout,
	sort_pl:    wgpu.PipelineLayout,
	scan_pl:    wgpu.PipelineLayout,
	histogram:  wgpu.ComputePipeline,
	scatter:    wgpu.ComputePipeline,
	scan_block: wgpu.ComputePipeline,
	scan_add:   wgpu.ComputePipeline,
	groups:     [SORT_PASSES]wgpu.BindGroup,
	levels:     [dynamic]Scan_Level,
	top_sums:   wgpu.Buffer, // the last level's single total, unused
}

// Sorts p.keys / p.values in place, by the count in p.args.
sort_init :: proc(g: ^Gpu, p: ^Project) -> (s: Sort, ok: bool) {
	s.n_max = p.count
	s.blocks = (s.n_max + SORT_WG - 1) / SORT_WG
	n := u64(s.n_max)
	s.keys_tmp = wgpu.DeviceCreateBuffer(g.device, &{label = "sort keys tmp", usage = {.Storage}, size = n * 4})
	s.vals_tmp = wgpu.DeviceCreateBuffer(g.device, &{label = "sort values tmp", usage = {.Storage}, size = n * 4})
	hist_len := 256 * s.blocks
	s.hist = wgpu.DeviceCreateBuffer(g.device, &{label = "sort histogram", usage = {.Storage}, size = u64(hist_len) * 4})

	s.sort_mod = wgpu.DeviceCreateShaderModule(g.device, &{label = "sort.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = SORT_WGSL}})
	s.scan_mod = wgpu.DeviceCreateShaderModule(g.device, &{label = "scan.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = SCAN_WGSL}})

	storage :: proc(binding: u32, read_only: bool) -> wgpu.BindGroupLayoutEntry {
		return {binding = binding, visibility = {.Compute}, buffer = {type = .ReadOnlyStorage if read_only else .Storage}}
	}
	sort_entries := [7]wgpu.BindGroupLayoutEntry{
		{binding = 0, visibility = {.Compute}, buffer = {type = .Uniform}},
		storage(1, true), storage(2, true), storage(3, true),
		storage(4, false), storage(5, false), storage(6, false),
	}
	s.sort_bgl = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "sort", entryCount = len(sort_entries), entries = &sort_entries[0]})
	s.sort_pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "sort", bindGroupLayoutCount = 1, bindGroupLayouts = &s.sort_bgl})
	scan_entries := [3]wgpu.BindGroupLayoutEntry{
		{binding = 0, visibility = {.Compute}, buffer = {type = .Uniform}},
		storage(1, false), storage(2, false),
	}
	s.scan_bgl = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "scan", entryCount = len(scan_entries), entries = &scan_entries[0]})
	s.scan_pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "scan", bindGroupLayoutCount = 1, bindGroupLayouts = &s.scan_bgl})

	compute :: proc(g: ^Gpu, layout: wgpu.PipelineLayout, module: wgpu.ShaderModule, entry: string) -> wgpu.ComputePipeline {
		return wgpu.DeviceCreateComputePipeline(g.device, &{label = entry, layout = layout, compute = {module = module, entryPoint = entry}})
	}
	s.histogram = compute(g, s.sort_pl, s.sort_mod, "histogram")
	s.scatter = compute(g, s.sort_pl, s.sort_mod, "scatter")
	s.scan_block = compute(g, s.scan_pl, s.scan_mod, "scan_block")
	s.scan_add = compute(g, s.scan_pl, s.scan_mod, "scan_add")
	if s.histogram == nil || s.scatter == nil || s.scan_block == nil || s.scan_add == nil {
		fmt.eprintln("sort: no pipeline (the error is printed above)")
		return s, false
	}

	// Four passes, ping-ponging: keys -> tmp -> keys -> tmp -> keys.
	for pass in 0 ..< SORT_PASSES {
		params := [4]u32{u32(pass * 8), s.blocks, 0, 0}
		s.params[pass] = wgpu.DeviceCreateBuffer(g.device, &{label = "sort params", usage = {.Uniform, .CopyDst}, size = 16})
		wgpu.QueueWriteBuffer(g.queue, s.params[pass], 0, &params, 16)
		ik, iv, ok_, ov := p.keys, p.values, s.keys_tmp, s.vals_tmp
		if pass % 2 == 1 do ik, iv, ok_, ov = s.keys_tmp, s.vals_tmp, p.keys, p.values
		entries := [7]wgpu.BindGroupEntry{
			{binding = 0, buffer = s.params[pass], size = 16},
			{binding = 1, buffer = p.args, size = 16},
			{binding = 2, buffer = ik, size = n * 4},
			{binding = 3, buffer = iv, size = n * 4},
			{binding = 4, buffer = s.hist, size = u64(hist_len) * 4},
			{binding = 5, buffer = ok_, size = n * 4},
			{binding = 6, buffer = ov, size = n * 4},
		}
		s.groups[pass] = wgpu.DeviceCreateBindGroup(g.device, &{label = "sort pass", layout = s.sort_bgl, entryCount = len(entries), entries = &entries[0]})
	}

	// Scan levels: the histogram, then one total per 512 until one block is left.
	data, length := s.hist, hist_len
	for {
		sums_len := (length + SCAN_BLOCK - 1) / SCAN_BLOCK
		sums := wgpu.DeviceCreateBuffer(g.device, &{label = "scan sums", usage = {.Storage}, size = u64(max(sums_len, 1)) * 4})
		lv := Scan_Level{data = data, len = length}
		lv.params = wgpu.DeviceCreateBuffer(g.device, &{label = "scan params", usage = {.Uniform, .CopyDst}, size = 16})
		params := [4]u32{length, 0, 0, 0}
		wgpu.QueueWriteBuffer(g.queue, lv.params, 0, &params, 16)
		entries := [3]wgpu.BindGroupEntry{
			{binding = 0, buffer = lv.params, size = 16},
			{binding = 1, buffer = data, size = u64(length) * 4},
			{binding = 2, buffer = sums, size = u64(max(sums_len, 1)) * 4},
		}
		lv.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "scan level", layout = s.scan_bgl, entryCount = len(entries), entries = &entries[0]})
		append(&s.levels, lv)
		if sums_len <= 1 {
			s.top_sums = sums
			break
		}
		data, length = sums, sums_len
	}
	return s, true
}

// Records the four passes into one compute pass. Each dispatch sees the
// previous ones' writes (WebGPU synchronises storage between dispatches).
sort_encode :: proc(s: ^Sort, enc: wgpu.CommandEncoder, timer: ^Gpu_Timer) {
	ts: wgpu.PassTimestampWrites
	desc := wgpu.ComputePassDescriptor{label = "sort"}
	if timer != nil && timer.queries != nil {
		ts = {querySet = timer.queries, beginningOfPassWriteIndex = 4, endOfPassWriteIndex = 5}
		desc.timestampWrites = &ts
	}
	pass := wgpu.CommandEncoderBeginComputePass(enc, &desc)
	bx, by := dispatch_2d(s.blocks * SORT_WG, SORT_WG)
	for i in 0 ..< SORT_PASSES {
		wgpu.ComputePassEncoderSetPipeline(pass, s.histogram)
		wgpu.ComputePassEncoderSetBindGroup(pass, 0, s.groups[i])
		wgpu.ComputePassEncoderDispatchWorkgroups(pass, bx, by, 1)

		// up the levels scanning each, then down adding the offsets
		wgpu.ComputePassEncoderSetPipeline(pass, s.scan_block)
		for &lv in s.levels {
			wgpu.ComputePassEncoderSetBindGroup(pass, 0, lv.group)
			x, y := scan_groups(lv.len)
			wgpu.ComputePassEncoderDispatchWorkgroups(pass, x, y, 1)
		}
		wgpu.ComputePassEncoderSetPipeline(pass, s.scan_add)
		for k := len(s.levels) - 2; k >= 0; k -= 1 {
			wgpu.ComputePassEncoderSetBindGroup(pass, 0, s.levels[k].group)
			x, y := scan_groups(s.levels[k].len)
			wgpu.ComputePassEncoderDispatchWorkgroups(pass, x, y, 1)
		}

		wgpu.ComputePassEncoderSetPipeline(pass, s.scatter)
		wgpu.ComputePassEncoderSetBindGroup(pass, 0, s.groups[i])
		wgpu.ComputePassEncoderDispatchWorkgroups(pass, bx, by, 1)
	}
	wgpu.ComputePassEncoderEnd(pass)
	wgpu.ComputePassEncoderRelease(pass)
}

@(private = "file")
scan_groups :: proc(length: u32) -> (x, y: u32) {
	blocks := (length + SCAN_BLOCK - 1) / SCAN_BLOCK
	return dispatch_2d(blocks * SORT_WG, SORT_WG)
}

sort_destroy :: proc(s: ^Sort) {
	release_buffer :: proc(b: wgpu.Buffer) {
		if b == nil do return
		wgpu.BufferDestroy(b)
		wgpu.BufferRelease(b)
	}
	for &lv in s.levels {
		if lv.group != nil do wgpu.BindGroupRelease(lv.group)
		release_buffer(lv.params)
		if lv.data != s.hist do release_buffer(lv.data) // the sums buffers of the levels below
	}
	delete(s.levels)
	release_buffer(s.top_sums)
	for i in 0 ..< SORT_PASSES {
		if s.groups[i] != nil do wgpu.BindGroupRelease(s.groups[i])
		release_buffer(s.params[i])
	}
	for p in ([]wgpu.ComputePipeline{s.histogram, s.scatter, s.scan_block, s.scan_add}) do if p != nil do wgpu.ComputePipelineRelease(p)
	if s.sort_pl != nil do wgpu.PipelineLayoutRelease(s.sort_pl)
	if s.scan_pl != nil do wgpu.PipelineLayoutRelease(s.scan_pl)
	if s.sort_bgl != nil do wgpu.BindGroupLayoutRelease(s.sort_bgl)
	if s.scan_bgl != nil do wgpu.BindGroupLayoutRelease(s.scan_bgl)
	if s.sort_mod != nil do wgpu.ShaderModuleRelease(s.sort_mod)
	if s.scan_mod != nil do wgpu.ShaderModuleRelease(s.scan_mod)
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
	project_set_camera(g, p, cam, debug = false)
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	project_encode(p, enc, nil)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, p.args, 0, rb, 0, 16)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, p.keys, 0, rb, 16, n * 4)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, p.values, 0, rb, 16 + n * 4, n * 4)
	sort_encode(s, enc, nil)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, p.keys, 0, rb, 16 + 2 * n * 4, n * 4)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, p.values, 0, rb, 16 + 3 * n * 4, n * 4)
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
	cpu.radix_sort_pairs(keys_before, vals_before, tk, tv)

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
