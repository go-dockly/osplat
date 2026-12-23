package render

// A ground grid and the three axes: the smallest scene that proves the
// pipeline, uniform buffer and camera maths are right before splats exist.
// x is red, y (up) green, z blue, each 2 m; grid lines every metre over 20 m.

import "core:fmt"

import "vendor:wgpu"

import "../cpu"
import "../../owgpu/gpu"

Line_Vertex :: struct {
	pos:   [3]f32,
	color: [4]u8,
}

Grid :: struct {
	vertices: wgpu.Buffer,
	count:    u32,
	uniforms: wgpu.Buffer, // view_proj, 64 bytes
	module:   wgpu.ShaderModule,
	pipeline: wgpu.RenderPipeline,
	layout:   wgpu.BindGroupLayout,
	group:    wgpu.BindGroup,
}

GRID_WGSL :: `
struct Frame {
	view_proj: mat4x4<f32>,
}
@group(0) @binding(0) var<uniform> frame: Frame;

struct VsOut {
	@builtin(position) pos: vec4<f32>,
	@location(0) color: vec4<f32>,
}

@vertex
fn vs_main(@location(0) pos: vec3<f32>, @location(1) color: vec4<f32>) -> VsOut {
	var out: VsOut;
	out.pos = frame.view_proj * vec4<f32>(pos, 1.0);
	out.color = color;
	return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
	return in.color;
}
`

grid_lines :: proc(allocator := context.allocator) -> [dynamic]Line_Vertex {
	HALF :: 10
	v := make([dynamic]Line_Vertex, allocator)
	grey := [4]u8{70, 66, 80, 255}
	for i in -HALF ..= HALF {
		f := f32(i)
		append(&v, Line_Vertex{{f, 0, -HALF}, grey}, Line_Vertex{{f, 0, HALF}, grey})
		append(&v, Line_Vertex{{-HALF, 0, f}, grey}, Line_Vertex{{HALF, 0, f}, grey})
	}
	axes := [3][4]u8{{230, 70, 60, 255}, {80, 210, 90, 255}, {70, 120, 240, 255}}
	for c, k in axes {
		tip: [3]f32
		tip[k] = 2
		append(&v, Line_Vertex{{0, 0.001, 0}, c}, Line_Vertex{tip + {0, 0.001, 0}, c})
	}
	return v
}

grid_init :: proc(g: ^gpu.Device) -> (s: Grid, ok: bool) {
	lines := grid_lines(context.temp_allocator)
	s.count = u32(len(lines))
	size := u64(len(lines) * size_of(Line_Vertex))
	s.vertices = wgpu.DeviceCreateBuffer(g.device, &{label = "grid vertices", usage = {.Vertex, .CopyDst}, size = size})
	wgpu.QueueWriteBuffer(g.queue, s.vertices, 0, raw_data(lines), uint(size))

	s.uniforms = wgpu.DeviceCreateBuffer(g.device, &{label = "frame uniforms", usage = {.Uniform, .CopyDst}, size = size_of(cpu.Mat4)})

	s.module = wgpu.DeviceCreateShaderModule(g.device, &{
		label = "grid.wgsl",
		nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = GRID_WGSL},
	})

	attrs := [2]wgpu.VertexAttribute{
		{format = .Float32x3, offset = u64(offset_of(Line_Vertex, pos)), shaderLocation = 0},
		{format = .Unorm8x4, offset = u64(offset_of(Line_Vertex, color)), shaderLocation = 1},
	}
	vb := wgpu.VertexBufferLayout{
		stepMode       = .Vertex,
		arrayStride    = size_of(Line_Vertex),
		attributeCount = len(attrs),
		attributes     = &attrs[0],
	}
	s.pipeline = wgpu.DeviceCreateRenderPipeline(g.device, &{
		label = "grid",
		layout = nil, // derived from the shader; one uniform at group 0
		vertex = {module = s.module, entryPoint = "vs_main", bufferCount = 1, buffers = &vb},
		fragment = &{
			module = s.module,
			entryPoint = "fs_main",
			targetCount = 1,
			targets = &wgpu.ColorTargetState{format = g.config.format, writeMask = wgpu.ColorWriteMaskFlags_All},
		},
		primitive = {topology = .LineList},
		// the render pass has a depth target (crisp splats); this ignores it
		depthStencil = &{format = DEPTH_FORMAT, depthWriteEnabled = .False, depthCompare = .Always, stencilFront = {compare = .Always}, stencilBack = {compare = .Always}},
		multisample = {count = 1, mask = 0xFFFFFFFF},
	})
	if s.pipeline == nil {
		fmt.eprintln("grid: no pipeline (the error is printed above)")
		return s, false
	}
	s.layout = wgpu.RenderPipelineGetBindGroupLayout(s.pipeline, 0)
	entry := wgpu.BindGroupEntry{binding = 0, buffer = s.uniforms, size = size_of(cpu.Mat4)}
	s.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "frame", layout = s.layout, entryCount = 1, entries = &entry})
	return s, true
}

grid_draw :: proc(s: ^Grid, pass: wgpu.RenderPassEncoder) {
	wgpu.RenderPassEncoderSetPipeline(pass, s.pipeline)
	wgpu.RenderPassEncoderSetBindGroup(pass, 0, s.group)
	wgpu.RenderPassEncoderSetVertexBuffer(pass, 0, s.vertices, 0, wgpu.WHOLE_SIZE)
	wgpu.RenderPassEncoderDraw(pass, s.count, 1, 0, 0)
}

grid_destroy :: proc(s: ^Grid) {
	if s.group != nil do wgpu.BindGroupRelease(s.group)
	if s.layout != nil do wgpu.BindGroupLayoutRelease(s.layout)
	if s.pipeline != nil do wgpu.RenderPipelineRelease(s.pipeline)
	if s.module != nil do wgpu.ShaderModuleRelease(s.module)
	if s.uniforms != nil do wgpu.BufferRelease(s.uniforms)
	if s.vertices != nil do wgpu.BufferRelease(s.vertices)
	s^ = {}
}
