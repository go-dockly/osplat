package render

// A triangle mesh with a colour a corner, no light, both sides: what
// --recipe triangles writes, drawn as an engine draws it, by the GPU's own
// rasteriser & a depth buffer. No sorting, no blending: that is what the mesh is
// for. A pass of its own, with its own targets, for its samples a pixel (the
// splats' passes have one).

import "core:fmt"

import "vendor:wgpu"

import "../cpu"
import "../../owgpu/gpu"

Mesh :: struct {
	vertices: wgpu.Buffer,
	indices:  wgpu.Buffer,
	tris:     u32,
	module:   wgpu.ShaderModule,
	pipeline: wgpu.RenderPipeline,
	layout:   wgpu.BindGroupLayout,
	group:    wgpu.BindGroup,
	samples:  u32,
	colour:   wgpu.Texture, // with more than one sample a pixel: resolved into the target
	depth:    wgpu.Texture,
	c_view:   wgpu.TextureView,
	d_view:   wgpu.TextureView,
	w, h:     u32,
}

// uniforms: the grid's, the frame's view_proj. samples: 1 or 4 a pixel.
mesh_init :: proc(g: ^gpu.Device, verts: []cpu.Mesh_Vertex, index: [][3]u32, uniforms: wgpu.Buffer, samples: u32) -> (m: Mesh, ok: bool) {
	if len(index) == 0 do return m, true
	for bytes in ([2]u64{u64(len(verts)) * size_of(cpu.Mesh_Vertex), u64(len(index)) * 12}) do if bytes > g.limits.maxBufferSize {
		fmt.eprintfln("mesh: %d triangles need a buffer of %d MiB, this device has at most %d", len(index), bytes >> 20, g.limits.maxBufferSize >> 20)
		return m, false
	}
	upload :: proc(g: ^gpu.Device, label: string, usage: wgpu.BufferUsageFlags, rows: $T/[]$E) -> wgpu.Buffer {
		b := wgpu.DeviceCreateBuffer(g.device, &{label = label, usage = usage + {.CopyDst}, size = u64(len(rows) * size_of(E))})
		wgpu.QueueWriteBuffer(g.queue, b, 0, raw_data(rows), uint(len(rows) * size_of(E)))
		return b
	}
	m.vertices = upload(g, "mesh corners", {.Vertex}, verts)
	m.indices = upload(g, "mesh triangles", {.Index}, index)
	m.tris, m.samples = u32(len(index)), samples
	// place & colour through the view: the grid's shader
	m.module = wgpu.DeviceCreateShaderModule(g.device, &{label = "mesh.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = GRID_WGSL}})
	attributes := [2]wgpu.VertexAttribute{
		{format = .Float32x3, offset = u64(offset_of(cpu.Mesh_Vertex, pos)), shaderLocation = 0},
		{format = .Unorm8x4, offset = u64(offset_of(cpu.Mesh_Vertex, colour)), shaderLocation = 1},
	}
	m.pipeline = wgpu.DeviceCreateRenderPipeline(g.device, &{
		label = "mesh",
		layout = nil,
		vertex = {module = m.module, entryPoint = "vs_main", bufferCount = 1, buffers = &wgpu.VertexBufferLayout{
			stepMode = .Vertex, arrayStride = size_of(cpu.Mesh_Vertex), attributeCount = len(attributes), attributes = &attributes[0],
		}},
		fragment = &{module = m.module, entryPoint = "fs_main", targetCount = 1, targets = &wgpu.ColorTargetState{format = g.config.format, writeMask = wgpu.ColorWriteMaskFlags_All}},
		primitive = {topology = .TriangleList, frontFace = .CCW, cullMode = .None},
		depthStencil = &{format = DEPTH_FORMAT, depthWriteEnabled = .True, depthCompare = .Less, stencilFront = {compare = .Always}, stencilBack = {compare = .Always}},
		multisample = {count = samples, mask = 0xFFFFFFFF},
	})
	if m.pipeline == nil {
		fmt.eprintln("mesh: no pipeline (the error is printed above)")
		return m, false
	}
	m.layout = wgpu.RenderPipelineGetBindGroupLayout(m.pipeline, 0)
	entry := wgpu.BindGroupEntry{binding = 0, buffer = uniforms, size = size_of(cpu.Mat4)}
	m.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "mesh", layout = m.layout, entryCount = 1, entries = &entry})
	return m, true
}

// The whole mesh into target, w x h of the surface's format, cleared first.
mesh_encode :: proc(g: ^gpu.Device, m: ^Mesh, enc: wgpu.CommandEncoder, target: wgpu.TextureView, w, h: u32, timer: ^Gpu_Timer = nil) {
	mesh_targets(g, m, w, h)
	bg := BACKGROUND
	pass := wgpu.CommandEncoderBeginRenderPass(enc, &{
		timestampWrites = timer_writes(timer, .Draw),
		depthStencilAttachment = &wgpu.RenderPassDepthStencilAttachment{view = m.d_view, depthLoadOp = .Clear, depthStoreOp = .Discard, depthClearValue = 1},
		colorAttachmentCount = 1,
		colorAttachments = &wgpu.RenderPassColorAttachment{
			view          = m.c_view if m.samples > 1 else target,
			resolveTarget = target if m.samples > 1 else nil,
			loadOp        = .Clear,
			storeOp       = .Discard if m.samples > 1 else .Store,
			depthSlice    = wgpu.DEPTH_SLICE_UNDEFINED,
			clearValue    = {f64(bg.r) / 255, f64(bg.g) / 255, f64(bg.b) / 255, 1},
		},
	})
	wgpu.RenderPassEncoderSetPipeline(pass, m.pipeline)
	wgpu.RenderPassEncoderSetBindGroup(pass, 0, m.group)
	wgpu.RenderPassEncoderSetVertexBuffer(pass, 0, m.vertices, 0, wgpu.WHOLE_SIZE)
	wgpu.RenderPassEncoderSetIndexBuffer(pass, m.indices, .Uint32, 0, wgpu.WHOLE_SIZE)
	wgpu.RenderPassEncoderDrawIndexed(pass, 3 * m.tris, 1, 0, 0, 0)
	wgpu.RenderPassEncoderEnd(pass)
	wgpu.RenderPassEncoderRelease(pass)
}

@(private = "file")
mesh_targets :: proc(g: ^gpu.Device, m: ^Mesh, w, h: u32) {
	if m.depth != nil && m.w == w && m.h == h do return
	mesh_targets_free(m)
	m.w, m.h = w, h
	make_one :: proc(g: ^gpu.Device, m: ^Mesh, format: wgpu.TextureFormat) -> (t: wgpu.Texture, v: wgpu.TextureView) {
		t = wgpu.DeviceCreateTexture(g.device, &{
			label = "mesh target", usage = {.RenderAttachment}, dimension = ._2D, size = {m.w, m.h, 1}, format = format, mipLevelCount = 1, sampleCount = m.samples,
		})
		return t, wgpu.TextureCreateView(t, nil)
	}
	m.depth, m.d_view = make_one(g, m, DEPTH_FORMAT)
	if m.samples > 1 do m.colour, m.c_view = make_one(g, m, g.config.format)
}

@(private = "file")
mesh_targets_free :: proc(m: ^Mesh) {
	for v in ([2]wgpu.TextureView{m.c_view, m.d_view}) do if v != nil do wgpu.TextureViewRelease(v)
	for t in ([2]wgpu.Texture{m.colour, m.depth}) do if t != nil {
		wgpu.TextureDestroy(t)
		wgpu.TextureRelease(t)
	}
	m.c_view, m.d_view, m.colour, m.depth = nil, nil, nil, nil
}

mesh_destroy :: proc(m: ^Mesh) {
	mesh_targets_free(m)
	if m.group != nil do wgpu.BindGroupRelease(m.group)
	if m.layout != nil do wgpu.BindGroupLayoutRelease(m.layout)
	if m.pipeline != nil do wgpu.RenderPipelineRelease(m.pipeline)
	if m.module != nil do wgpu.ShaderModuleRelease(m.module)
	gpu.release_buffer(m.vertices)
	gpu.release_buffer(m.indices)
	m^ = {}
}
