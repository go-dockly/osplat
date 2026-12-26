package render

// A ground grid and the three axes. Its lines are as far apart as suits the
// scene (cpu.grid_step), a few of them stronger, & fade out round it; with no
// scene, every metre over 20 m. x is red, y (up) green, z blue, two lines long.

import "core:fmt"
import "core:math"
import "core:math/linalg"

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

// Round `centre`, at the height ground, lines at whole multiples of step.
grid_lines :: proc(centre: [2]f32, reach, ground, step: f32, allocator := context.allocator) -> [dynamic]Line_Vertex {
	v := make([dynamic]Line_Vertex, allocator)
	lo := [2]int{int(math.floor((centre.x - reach) / step)), int(math.floor((centre.y - reach) / step))}
	n := int(math.ceil(2 * reach / step)) + 1
	put :: proc(v: ^[dynamic]Line_Vertex, p, centre: [2]f32, reach, ground: f32, strong: bool) {
		d := linalg.length(p - centre) / reach
		alpha := (0.75 if strong else 0.38) * clamp(2.2 * (1 - d), 0, 1)
		append(v, Line_Vertex{{p.x, ground, p.y}, {150, 144, 176, u8(255 * alpha)}})
	}
	for i in 0 ..= n do for j in 0 ..< n {
		// a cell at a time, for the fading; what is out of reach is left out
		for along_x in ([]bool{false, true}) {
			line, from := (lo.y if along_x else lo.x) + i, (lo.x if along_x else lo.y) + j
			a, b := [2]f32{f32(line), f32(from)} * step, [2]f32{f32(line), f32(from + 1)} * step
			if along_x do a, b = a.yx, b.yx
			if min(linalg.length(a - centre), linalg.length(b - centre)) > reach do continue
			strong := line % 5 == 0
			put(&v, a, centre, reach, ground, strong)
			put(&v, b, centre, reach, ground, strong)
		}
	}
	// the axes, at the zero of the scene's own measures if that is in it
	zero := [3]f32{0, ground, 0}
	if linalg.length(centre) > 0.7 * reach do zero = {math.round(centre.x / step) * step, ground, math.round(centre.y / step) * step}
	axes := [3][4]u8{{230, 70, 60, 255}, {80, 210, 90, 255}, {70, 120, 240, 255}}
	for c, k in axes {
		tip: [3]f32
		tip[k] = 2 * step
		append(&v, Line_Vertex{zero, c}, Line_Vertex{zero + tip, c})
	}
	return v
}

// Lays the grid out for a scene `extent` across. Its step, metres.
grid_place :: proc(g: ^gpu.Device, s: ^Grid, centre: cpu.Vec3, extent, ground: f32) -> f32 {
	step := cpu.grid_step(extent)
	lines := grid_lines(centre.xz, max(0.75 * extent, 5 * step), ground, step, context.temp_allocator)
	gpu.release_buffer(s.vertices)
	s.count = u32(len(lines))
	size := u64(len(lines) * size_of(Line_Vertex))
	s.vertices = wgpu.DeviceCreateBuffer(g.device, &{label = "grid vertices", usage = {.Vertex, .CopyDst}, size = size})
	wgpu.QueueWriteBuffer(g.queue, s.vertices, 0, raw_data(lines), uint(size))
	return step
}

grid_init :: proc(g: ^gpu.Device) -> (s: Grid, ok: bool) {
	grid_place(g, &s, {}, 20, 0)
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
			targets = &wgpu.ColorTargetState{format = g.config.format, writeMask = wgpu.ColorWriteMaskFlags_All, blend = &{
				color = {operation = .Add, srcFactor = .SrcAlpha, dstFactor = .OneMinusSrcAlpha},
				alpha = {operation = .Add, srcFactor = .One, dstFactor = .One},
			}},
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
