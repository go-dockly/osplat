package render

// The splats on the GPU: one storage buffer of cpu.Packed_Splat (32 bytes
// each), uploaded once. Until the project and draw passes exist (steps 3-5)
// each splat is drawn as a one-pixel point at its centre in its DC colour,
// which is enough to see that packing, upload, frame and layout are right:
// the capture should look like a point cloud of the house, upright.

import "core:fmt"
import "core:time"

import "vendor:wgpu"

import "../cpu"
import "../check"
import "../../owgpu/gpu"

// The WGSL view of cpu.Packed_Splat. pos is three f32 rather than a vec3,
// whose 16-byte alignment would not match the packed 12 bytes.
SPLAT_WGSL :: `
struct Splat {
	pos: array<f32, 3>,
	rgba: u32,          // unpack4x8unorm -> (r, g, b, opacity)
	rot: vec2<u32>,     // unpack2x16float: (x, y), (z, w)
	scale: vec2<u32>,   // unpack2x16float: (sx, sy), (sz, -)
}
`

POINTS_WGSL :: SPLAT_WGSL + `
struct Frame {
	view_proj: mat4x4<f32>,
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> splats: array<Splat>;

struct VsOut {
	@builtin(position) pos: vec4<f32>,
	@location(0) color: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
	let s = splats[i];
	var out: VsOut;
	out.pos = frame.view_proj * vec4<f32>(s.pos[0], s.pos[1], s.pos[2], 1.0);
	out.color = vec4<f32>(unpack4x8unorm(s.rgba).rgb, 1.0);
	return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
	return in.color;
}
`

Splats :: struct {
	buffer:   wgpu.Buffer,
	count:    u32,
	bytes:    u64,
	sh:       wgpu.Buffer, // cpu.Splat_Sh a splat; one, unread, without SH
	sh_bytes: u64,
	sh_degree: u32,
	module:   wgpu.ShaderModule,
	pipeline: wgpu.RenderPipeline,
	layout:   wgpu.BindGroupLayout,
	group:    wgpu.BindGroup,
}

// `uniforms` is the frame's view_proj buffer (the grid's).
splats_init :: proc(g: ^gpu.Device, data: []cpu.Packed_Splat, uniforms: wgpu.Buffer, sh: []cpu.Splat_Sh = nil, sh_degree := 0) -> (s: Splats, ok: bool) {
	if len(data) == 0 do return s, false
	s.count = u32(len(data))
	s.bytes = u64(len(data) * size_of(cpu.Packed_Splat))
	if s.bytes > g.limits.maxStorageBufferBindingSize || s.bytes > g.limits.maxBufferSize {
		fmt.eprintfln("splats: %v MiB is more than the device can bind (%v MiB)", s.bytes >> 20, g.limits.maxStorageBufferBindingSize >> 20)
		return s, false
	}

	t0 := time.tick_now()
	s.buffer = wgpu.DeviceCreateBuffer(g.device, &{label = "splats", usage = {.Storage, .CopyDst}, size = s.bytes})
	// In pieces of 64 MiB: one 273 MB write would ask wgpu for a staging
	// buffer of the same size on top of the copy it already holds.
	upload :: proc(g: ^gpu.Device, b: wgpu.Buffer, data: rawptr, bytes: u64) {
		PIECE :: 64 << 20
		raw := ([^]u8)(data)
		for off: u64 = 0; off < bytes; off += PIECE do wgpu.QueueWriteBuffer(g.queue, b, off, raw[off:], uint(min(PIECE, bytes - off)))
	}
	upload(g, s.buffer, raw_data(data), s.bytes)
	s.sh_bytes = u64(len(sh)) * size_of(cpu.Splat_Sh)
	fits := s.sh_bytes <= min(g.limits.maxStorageBufferBindingSize, g.limits.maxBufferSize)
	if len(sh) > 0 && !fits do fmt.eprintfln("splats: %d MiB of SH is more than the device can bind (%d MiB): drawn in base colour", s.sh_bytes >> 20, g.limits.maxStorageBufferBindingSize >> 20)
	if len(sh) == len(data) && fits do s.sh_degree = u32(sh_degree)
	else do s.sh_bytes = size_of(cpu.Splat_Sh)
	s.sh = wgpu.DeviceCreateBuffer(g.device, &{label = "splats' SH", usage = {.Storage, .CopyDst}, size = s.sh_bytes})
	if s.sh_degree > 0 do upload(g, s.sh, raw_data(sh), s.sh_bytes)
	// Wait for the copies so the time printed is the upload, not the queueing.
	wgpu.QueueSubmit(g.queue, {})
	wgpu.DevicePoll(g.device, true)
	if check.print_setup do fmt.printfln("upload: %v MiB in %.0f ms", (s.bytes + s.sh_bytes) >> 20, time.duration_milliseconds(time.tick_since(t0)))

	s.module = wgpu.DeviceCreateShaderModule(g.device, &{
		label = "points.wgsl",
		nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = POINTS_WGSL},
	})
	s.pipeline = wgpu.DeviceCreateRenderPipeline(g.device, &{
		label = "splat centres",
		layout = nil,
		vertex = {module = s.module, entryPoint = "vs_main"},
		fragment = &{
			module = s.module,
			entryPoint = "fs_main",
			targetCount = 1,
			targets = &wgpu.ColorTargetState{format = g.config.format, writeMask = wgpu.ColorWriteMaskFlags_All},
		},
		primitive = {topology = .PointList},
		// the render pass has a depth target (crisp splats); this ignores it
		depthStencil = &{format = DEPTH_FORMAT, depthWriteEnabled = .False, depthCompare = .Always, stencilFront = {compare = .Always}, stencilBack = {compare = .Always}},
		multisample = {count = 1, mask = 0xFFFFFFFF},
	})
	if s.pipeline == nil {
		fmt.eprintln("splats: no pipeline (the error is printed above)")
		return s, false
	}
	s.layout = wgpu.RenderPipelineGetBindGroupLayout(s.pipeline, 0)
	entries := [2]wgpu.BindGroupEntry{
		{binding = 0, buffer = uniforms, size = size_of(cpu.Mat4)},
		{binding = 1, buffer = s.buffer, size = s.bytes},
	}
	s.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "splat centres", layout = s.layout, entryCount = len(entries), entries = &entries[0]})
	return s, true
}

splats_draw :: proc(s: ^Splats, pass: wgpu.RenderPassEncoder) {
	if s.pipeline == nil do return
	wgpu.RenderPassEncoderSetPipeline(pass, s.pipeline)
	wgpu.RenderPassEncoderSetBindGroup(pass, 0, s.group)
	wgpu.RenderPassEncoderDraw(pass, s.count, 1, 0, 0)
}

splats_destroy :: proc(s: ^Splats) {
	if s.group != nil do wgpu.BindGroupRelease(s.group)
	if s.layout != nil do wgpu.BindGroupLayoutRelease(s.layout)
	if s.pipeline != nil do wgpu.RenderPipelineRelease(s.pipeline)
	if s.module != nil do wgpu.ShaderModuleRelease(s.module)
	gpu.release_buffer(s.sh)
	gpu.release_buffer(s.buffer)
	s^ = {}
}
