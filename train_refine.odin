package main

// Brush's refine record on the GPU (0062, --recipe brush; cpu/brush.odin has
// the definitions and cpu.brush_record_gather the reference). Each step the
// blend's backward adds every unclamped fragment's |dL/dcentre * (w, h)| over
// its pixel's final alpha into its splat's slot of tb.refine_step (cleared
// before the backward); after the projection's backward, `gather` folds the
// step into the record, per splat a vec4:
//   x  the most one step gave (Brush's refine_weight_norm: a max, not a sum)
//   y  the steps whose forward drew it: blended a fragment of it
//      (tb.drawn; Brush's vis_weight, from its rasteriser's visible)
//   z  the most of its on-screen extent over the image's (max_screen_size)
// for the live splats the view sees. A refine reads it and clears it
// (train_refine_reset).

import "core:fmt"

import "vendor:wgpu"

TRAIN_REFINE_WGSL :: `
struct Camera {
	view: mat4x4<f32>,
	proj: mat4x4<f32>,
	screen: vec2<f32>,
	ortho: u32,
	margin: f32,
	n: u32,      // the live splats
	near: f32,
	far: f32,
	_c: u32,
}
struct Splat {
	centre: vec2<f32>,
	opacity: f32,
	radius: f32,
	conic: vec4<f32>,
	colour: vec4<f32>,
}

@group(0) @binding(0) var<uniform> C: Camera;
@group(0) @binding(1) var<storage, read> culls: array<u32>;
@group(0) @binding(2) var<storage, read> splats: array<Splat>;
@group(0) @binding(3) var<storage, read> refine_step: array<f32>;
@group(0) @binding(4) var<storage, read_write> record: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> drawn: array<u32>;

@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = gid.x + gid.y * nwg.x * 256u;
	if (i >= C.n || culls[i] != 0u) { return; }
	var r = record[i];
	// a weight not finite counts as 0, a large one is held at 1e32 (by the
	// bits: Metal's fast maths may fold x != x)
	var w = refine_step[i];
	if ((bitcast<u32>(w) & 0x7f800000u) == 0x7f800000u || !(w >= 0.0)) { w = 0.0; }
	r.x = max(r.x, min(w, 1e32));
	if (drawn[i] != 0u) { r.y += 1.0; }
	// cpu.brush_screen_extent
	let s = splats[i];
	let a = s.conic.x;
	let b = s.conic.y;
	let c = s.conic.z;
	let det = a * c - b * b;
	if (det > 0.0 && s.opacity * 255.0 >= 1.0) {
		let p = 2.0 * log(255.0 * s.opacity) / det;
		r.z = max(r.z, max(sqrt(p * c) / C.screen.x, sqrt(p * a) / C.screen.y));
	}
	record[i] = r;
}
`

Train_Refine :: struct {
	n:       u32,
	record:  wgpu.Buffer, // vec4 per splat
	module:  wgpu.ShaderModule,
	bgl:     wgpu.BindGroupLayout,
	pl:      wgpu.PipelineLayout,
	gather:  wgpu.ComputePipeline,
	group:   wgpu.BindGroup,
}

// On the step's buffers; turns the blend's refine weight on.
train_refine_init :: proc(g: ^Gpu, st: ^Train_Step_Gpu) -> (r: Train_Refine, ok: bool) {
	r.n = st.n
	nn := u64(st.n)
	r.record = wgpu.DeviceCreateBuffer(g.device, &{label = "refine record", usage = {.Storage, .CopyDst, .CopySrc}, size = max(nn, 1) * 16})
	r.module = wgpu.DeviceCreateShaderModule(g.device, &{label = "train_refine.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = TRAIN_REFINE_WGSL}})
	buf :: proc(binding: u32, kind: wgpu.BufferBindingType) -> wgpu.BindGroupLayoutEntry {
		return {binding = binding, visibility = {.Compute}, buffer = {type = kind}}
	}
	entries := [6]wgpu.BindGroupLayoutEntry{buf(0, .Uniform), buf(1, .ReadOnlyStorage), buf(2, .ReadOnlyStorage), buf(3, .ReadOnlyStorage), buf(4, .Storage), buf(5, .ReadOnlyStorage)}
	r.bgl = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "refine", entryCount = len(entries), entries = &entries[0]})
	r.pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "refine", bindGroupLayoutCount = 1, bindGroupLayouts = &r.bgl})
	r.gather = wgpu.DeviceCreateComputePipeline(g.device, &{label = "refine gather", layout = r.pl, compute = {module = r.module, entryPoint = "gather"}})
	if r.gather == nil {
		fmt.eprintln("refine: no pipeline (the error is printed above)")
		return r, false
	}
	e := [6]wgpu.BindGroupEntry{
		{binding = 0, buffer = st.tp.camera, size = size_of(Train_Camera)},
		{binding = 1, buffer = st.tp.culls, size = nn * 4},
		{binding = 2, buffer = st.tp.splats, size = nn * TRAIN_SPLAT_BYTES},
		{binding = 3, buffer = st.tb.refine_step, size = max(nn, 1) * 4},
		{binding = 4, buffer = r.record, size = max(nn, 1) * 16},
		{binding = 5, buffer = st.tb.drawn, size = max(nn, 1) * 4},

	}
	r.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "refine", layout = r.bgl, entryCount = len(e), entries = &e[0]})
	st.tb.refine_on = true
	on := u32(1)
	wgpu.QueueWriteBuffer(g.queue, st.tb.params, u64(offset_of(Train_Params, refine_on)), &on, 4)
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	train_refine_reset(&r, enc)
	submit_wait(g, enc)
	return r, true
}

// the record cleared: a refine took it
train_refine_reset :: proc(r: ^Train_Refine, enc: wgpu.CommandEncoder) {
	wgpu.CommandEncoderClearBuffer(enc, r.record, 0, max(u64(r.n), 1) * 16)
}

// in the step's pass after the projection's backward
train_refine_encode_gather :: proc(r: ^Train_Refine, pass: wgpu.ComputePassEncoder) {
	nx, ny := dispatch_2d(r.n, 256)
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, r.group)
	wgpu.ComputePassEncoderSetPipeline(pass, r.gather)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, nx, ny, 1)
}

train_refine_destroy :: proc(r: ^Train_Refine) {
	if r.group != nil do wgpu.BindGroupRelease(r.group)
	if r.gather != nil do wgpu.ComputePipelineRelease(r.gather)
	if r.pl != nil do wgpu.PipelineLayoutRelease(r.pl)
	if r.bgl != nil do wgpu.BindGroupLayoutRelease(r.bgl)
	if r.module != nil do wgpu.ShaderModuleRelease(r.module)
	release_buffer(r.record)
	r^ = {}
}
