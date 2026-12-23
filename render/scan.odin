package render

// Exclusive prefix sum of a u32 buffer on the GPU, in place: 512 elements a
// workgroup (Blelloch), each block's total into a buffer one level up,
// scanned the same way until one block is left, then the offsets added back
// down. Used by the sort (over its histogram) and by the tile binning (over
// the tiles each splat touches). The last level's single total, the sum of
// the whole buffer, stays in `total`.

import "core:fmt"

import "vendor:wgpu"
import "../../owgpu/gpu"

SCAN_BLOCK :: 512 // elements a scan workgroup handles
SCAN_WG :: 256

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

Scan_Level :: struct {
	data:   wgpu.Buffer, // level 0 is the caller's buffer
	len:    u32,
	params: wgpu.Buffer,
	group:  wgpu.BindGroup, // data, and the next level's buffer as sums
}

Scan :: struct {
	module: wgpu.ShaderModule,
	bgl:    wgpu.BindGroupLayout,
	pl:     wgpu.PipelineLayout,
	block:  wgpu.ComputePipeline,
	add:    wgpu.ComputePipeline,
	levels: [dynamic]Scan_Level,
	total:  wgpu.Buffer, // one u32: the sum of everything, after the scan
}

scan_init :: proc(g: ^gpu.Device, data: wgpu.Buffer, length: u32) -> (s: Scan, ok: bool) {
	s.module = wgpu.DeviceCreateShaderModule(g.device, &{label = "scan.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = SCAN_WGSL}})
	entries := [3]wgpu.BindGroupLayoutEntry{
		{binding = 0, visibility = {.Compute}, buffer = {type = .Uniform}},
		{binding = 1, visibility = {.Compute}, buffer = {type = .Storage}},
		{binding = 2, visibility = {.Compute}, buffer = {type = .Storage}},
	}
	s.bgl = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "scan", entryCount = len(entries), entries = &entries[0]})
	s.pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "scan", bindGroupLayoutCount = 1, bindGroupLayouts = &s.bgl})
	s.block = wgpu.DeviceCreateComputePipeline(g.device, &{label = "scan_block", layout = s.pl, compute = {module = s.module, entryPoint = "scan_block"}})
	s.add = wgpu.DeviceCreateComputePipeline(g.device, &{label = "scan_add", layout = s.pl, compute = {module = s.module, entryPoint = "scan_add"}})
	if s.block == nil || s.add == nil {
		fmt.eprintln("scan: no pipeline (the error is printed above)")
		return s, false
	}
	d, n := data, length
	for {
		sums_len := (n + SCAN_BLOCK - 1) / SCAN_BLOCK
		sums := wgpu.DeviceCreateBuffer(g.device, &{label = "scan sums", usage = {.Storage, .CopySrc}, size = u64(max(sums_len, 1)) * 4})
		lv := Scan_Level{data = d, len = n}
		lv.params = wgpu.DeviceCreateBuffer(g.device, &{label = "scan params", usage = {.Uniform, .CopyDst}, size = 16})
		params := [4]u32{n, 0, 0, 0}
		wgpu.QueueWriteBuffer(g.queue, lv.params, 0, &params, 16)
		be := [3]wgpu.BindGroupEntry{
			{binding = 0, buffer = lv.params, size = 16},
			{binding = 1, buffer = d, size = u64(n) * 4},
			{binding = 2, buffer = sums, size = u64(max(sums_len, 1)) * 4},
		}
		lv.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "scan level", layout = s.bgl, entryCount = len(be), entries = &be[0]})
		append(&s.levels, lv)
		if sums_len <= 1 {
			s.total = sums
			break
		}
		d, n = sums, sums_len
	}
	return s, true
}

// Up the levels scanning each, then down adding the offsets.
scan_record :: proc(s: ^Scan, pass: wgpu.ComputePassEncoder) {
	groups :: proc(length: u32) -> (x, y: u32) {
		blocks := (length + SCAN_BLOCK - 1) / SCAN_BLOCK
		return gpu.dispatch_2d(blocks * SCAN_WG, SCAN_WG)
	}
	wgpu.ComputePassEncoderSetPipeline(pass, s.block)
	for &lv in s.levels {
		wgpu.ComputePassEncoderSetBindGroup(pass, 0, lv.group)
		x, y := groups(lv.len)
		wgpu.ComputePassEncoderDispatchWorkgroups(pass, x, y, 1)
	}
	wgpu.ComputePassEncoderSetPipeline(pass, s.add)
	for k := len(s.levels) - 2; k >= 0; k -= 1 {
		wgpu.ComputePassEncoderSetBindGroup(pass, 0, s.levels[k].group)
		x, y := groups(s.levels[k].len)
		wgpu.ComputePassEncoderDispatchWorkgroups(pass, x, y, 1)
	}
}

scan_destroy :: proc(s: ^Scan) {
	for &lv, i in s.levels {
		if lv.group != nil do wgpu.BindGroupRelease(lv.group)
		gpu.release_buffer(lv.params)
		if i > 0 do gpu.release_buffer(lv.data) // the sums buffers; level 0 is the caller's
	}
	delete(s.levels)
	gpu.release_buffer(s.total)
	if s.block != nil do wgpu.ComputePipelineRelease(s.block)
	if s.add != nil do wgpu.ComputePipelineRelease(s.add)
	if s.pl != nil do wgpu.PipelineLayoutRelease(s.pl)
	if s.bgl != nil do wgpu.BindGroupLayoutRelease(s.bgl)
	if s.module != nil do wgpu.ShaderModuleRelease(s.module)
	s^ = {}
}
