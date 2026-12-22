package render

// A UI's picture over the frame: textured, coloured triangles in clip
// rectangles, which is what a UI toolkit comes down to. Dear ImGui's draw
// data and RmlUi's compiled geometry both fit it, so neither needs a wgpu
// backend of its own, and wgpu-native's version is no concern of theirs.
//
// A toolkit makes its textures as it needs them (mesh_texture), and every
// frame fills vertices, indices and parts (mesh_clear first); mesh_draw lays
// them over the target. Positions and clips are in points, scaled to the
// target's pixels here.

import "core:fmt"

import "vendor:wgpu"

import "../gpu"

MESH_WGSL :: `
struct U { size: vec2<f32>, _pad: vec2<f32> }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var samp: sampler;
@group(1) @binding(0) var image: texture_2d<f32>;

struct V { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) colour: vec4<f32> }

@vertex
fn vs_main(@location(0) pos: vec2<f32>, @location(1) uv: vec2<f32>, @location(2) colour: vec4<f32>) -> V {
	return V(vec4<f32>(pos.x / u.size.x * 2.0 - 1.0, 1.0 - pos.y / u.size.y * 2.0, 0.0, 1.0), uv, colour);
}

// colours are display-referred, as the splats' (gpu.pick_format)
@fragment
fn fs_main(v: V) -> @location(0) vec4<f32> {
	return v.colour * textureSample(image, samp, v.uv);
}
`

Mesh_Vertex :: struct {
	pos:    [2]f32, // points from the top left
	uv:     [2]f32,
	colour: [4]u8, // straight alpha
}
#assert(size_of(Mesh_Vertex) == 20)

Mesh_Part :: struct {
	texture: u64,    // mesh_texture's
	clip:    [4]f32, // left, top, right, bottom; points
	first:   u32,    // into indices
	count:   u32,
}

@(private = "file")
Mesh_Texture :: struct {
	texture: wgpu.Texture,
	view:    wgpu.TextureView,
	group:   wgpu.BindGroup,
}

Mesh :: struct {
	vertices: [dynamic]Mesh_Vertex,
	indices:  [dynamic]u32,
	parts:    [dynamic]Mesh_Part,

	textures: [dynamic]Mesh_Texture, // by id - 1; a freed one is reused
	module:   wgpu.ShaderModule,
	pipeline: wgpu.RenderPipeline,
	bgl:      [2]wgpu.BindGroupLayout,
	sampler:  wgpu.Sampler,
	uniforms: wgpu.Buffer,
	group:    wgpu.BindGroup,
	vb, ib:   wgpu.Buffer,
	vb_size:  u64,
	ib_size:  u64,
}

mesh_init :: proc(g: ^gpu.Device) -> (m: Mesh, ok: bool) {
	m.module = wgpu.DeviceCreateShaderModule(g.device, &{label = "mesh.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = MESH_WGSL}})
	attributes := [?]wgpu.VertexAttribute{
		{format = .Float32x2, offset = u64(offset_of(Mesh_Vertex, pos)), shaderLocation = 0},
		{format = .Float32x2, offset = u64(offset_of(Mesh_Vertex, uv)), shaderLocation = 1},
		{format = .Unorm8x4, offset = u64(offset_of(Mesh_Vertex, colour)), shaderLocation = 2},
	}
	m.pipeline = wgpu.DeviceCreateRenderPipeline(g.device, &{
		label = "mesh",
		vertex = {
			module = m.module, entryPoint = "vs_main", bufferCount = 1,
			buffers = &wgpu.VertexBufferLayout{stepMode = .Vertex, arrayStride = size_of(Mesh_Vertex), attributeCount = len(attributes), attributes = &attributes[0]},
		},
		fragment = &{
			module = m.module, entryPoint = "fs_main", targetCount = 1,
			targets = &wgpu.ColorTargetState{
				format = g.config.format, writeMask = wgpu.ColorWriteMaskFlags_All,
				blend = &{
					color = {operation = .Add, srcFactor = .SrcAlpha, dstFactor = .OneMinusSrcAlpha},
					alpha = {operation = .Add, srcFactor = .One, dstFactor = .OneMinusSrcAlpha},
				},
			},
		},
		primitive = {topology = .TriangleList},
		multisample = {count = 1, mask = 0xFFFFFFFF},
	})
	if m.pipeline == nil {
		fmt.eprintln("mesh: no pipeline (the error is printed above)")
		return m, false
	}
	for &l, i in m.bgl do l = wgpu.RenderPipelineGetBindGroupLayout(m.pipeline, u32(i))
	m.sampler = wgpu.DeviceCreateSampler(g.device, &{label = "mesh", magFilter = .Linear, minFilter = .Linear, maxAnisotropy = 1})
	m.uniforms = wgpu.DeviceCreateBuffer(g.device, &{label = "mesh uniforms", usage = {.Uniform, .CopyDst}, size = 16})
	e := [2]wgpu.BindGroupEntry{
		{binding = 0, buffer = m.uniforms, size = 16},
		{binding = 1, sampler = m.sampler},
	}
	m.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "mesh", layout = m.bgl[0], entryCount = len(e), entries = &e[0]})
	return m, true
}

mesh_destroy :: proc(m: ^Mesh) {
	for i in 0 ..< len(m.textures) do mesh_texture_free(m, u64(i + 1))
	delete(m.textures)
	delete(m.vertices)
	delete(m.indices)
	delete(m.parts)
	if m.vb != nil do gpu.release_buffer(m.vb)
	if m.ib != nil do gpu.release_buffer(m.ib)
	if m.group != nil do wgpu.BindGroupRelease(m.group)
	if m.uniforms != nil do gpu.release_buffer(m.uniforms)
	if m.sampler != nil do wgpu.SamplerRelease(m.sampler)
	for l in m.bgl do if l != nil do wgpu.BindGroupLayoutRelease(l)
	if m.pipeline != nil do wgpu.RenderPipelineRelease(m.pipeline)
	if m.module != nil do wgpu.ShaderModuleRelease(m.module)
	m^ = {}
}

// A w x h texture of RGBA bytes, straight alpha, for a part to name. Never 0.
mesh_texture :: proc(g: ^gpu.Device, m: ^Mesh, w, h: u32, pixels: []u8) -> u64 {
	t: Mesh_Texture
	t.texture = wgpu.DeviceCreateTexture(g.device, &{
		label = "mesh", usage = {.TextureBinding, .CopyDst}, dimension = ._2D,
		size = {w, h, 1}, format = .RGBA8Unorm, mipLevelCount = 1, sampleCount = 1,
	})
	t.view = wgpu.TextureCreateView(t.texture, nil)
	t.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "mesh texture", layout = m.bgl[1], entryCount = 1, entries = &wgpu.BindGroupEntry{binding = 0, textureView = t.view}})
	id := u64(0)
	for old, i in m.textures do if old.texture == nil {
		m.textures[i] = t
		id = u64(i + 1)
		break
	}
	if id == 0 {
		append(&m.textures, t)
		id = u64(len(m.textures))
	}
	mesh_texture_write(g, m, id, 0, 0, w, h, pixels, w * 4)
	return id
}

// Writes w x h of it at (x, y), from rows `stride` bytes apart.
mesh_texture_write :: proc(g: ^gpu.Device, m: ^Mesh, id: u64, x, y, w, h: u32, pixels: []u8, stride: u32) {
	if w == 0 || h == 0 do return
	size := uint(stride) * uint(h - 1) + uint(w) * 4 // the last row may end the memory
	assert(uint(len(pixels)) >= size)
	wgpu.QueueWriteTexture(g.queue, &{texture = m.textures[id - 1].texture, origin = {x, y, 0}}, raw_data(pixels), size, &{bytesPerRow = stride, rowsPerImage = h}, &{w, h, 1})
}

mesh_texture_free :: proc(m: ^Mesh, id: u64) {
	t := &m.textures[id - 1]
	if t.texture == nil do return
	wgpu.BindGroupRelease(t.group)
	wgpu.TextureViewRelease(t.view)
	wgpu.TextureDestroy(t.texture)
	wgpu.TextureRelease(t.texture)
	t^ = {}
}

mesh_clear :: proc(m: ^Mesh) {
	clear(&m.vertices)
	clear(&m.indices)
	clear(&m.parts)
}

// A clip in points as whole pixels of a w x h target: x, y, width, height;
// 0 wide or high if nothing of it shows.
mesh_scissor :: proc(clip: [4]f32, scale: [2]f32, w, h: u32) -> [4]u32 {
	px :: proc(v, scale: f32, limit: u32) -> u32 {return u32(clamp(v * scale + 0.5, 0, f32(limit)))}
	l, t := px(clip[0], scale.x, w), px(clip[1], scale.y, h)
	r, b := px(clip[2], scale.x, w), px(clip[3], scale.y, h)
	return {l, t, max(r, l) - l, max(b, t) - t}
}

// The mesh over what target (w x h pixels) holds; size: the same in points.
mesh_draw :: proc(g: ^gpu.Device, m: ^Mesh, enc: wgpu.CommandEncoder, target: wgpu.TextureView, w, h: u32, size: [2]f32) {
	if len(m.parts) == 0 || len(m.indices) == 0 || size.x <= 0 || size.y <= 0 do return
	upload :: proc(g: ^gpu.Device, buf: ^wgpu.Buffer, have: ^u64, label: string, usage: wgpu.BufferUsageFlags, data: rawptr, bytes: int) {
		if u64(bytes) > have^ {
			if buf^ != nil do gpu.release_buffer(buf^)
			have^ = max(u64(bytes) * 3 / 2, 64 * 1024) / 4 * 4
			buf^ = wgpu.DeviceCreateBuffer(g.device, &{label = label, usage = usage, size = have^})
		}
		wgpu.QueueWriteBuffer(g.queue, buf^, 0, data, uint(bytes))
	}
	v_bytes, i_bytes := len(m.vertices) * size_of(Mesh_Vertex), len(m.indices) * 4
	upload(g, &m.vb, &m.vb_size, "mesh vertices", {.Vertex, .CopyDst}, raw_data(m.vertices), v_bytes)
	upload(g, &m.ib, &m.ib_size, "mesh indices", {.Index, .CopyDst}, raw_data(m.indices), i_bytes)
	u := [4]f32{size.x, size.y, 0, 0}
	wgpu.QueueWriteBuffer(g.queue, m.uniforms, 0, &u, size_of(u))

	pass := wgpu.CommandEncoderBeginRenderPass(enc, &{
		label = "mesh",
		colorAttachmentCount = 1,
		colorAttachments = &wgpu.RenderPassColorAttachment{view = target, loadOp = .Load, storeOp = .Store, depthSlice = wgpu.DEPTH_SLICE_UNDEFINED},
	})
	defer wgpu.RenderPassEncoderRelease(pass)
	wgpu.RenderPassEncoderSetPipeline(pass, m.pipeline)
	wgpu.RenderPassEncoderSetBindGroup(pass, 0, m.group)
	wgpu.RenderPassEncoderSetVertexBuffer(pass, 0, m.vb, 0, u64(v_bytes))
	wgpu.RenderPassEncoderSetIndexBuffer(pass, m.ib, .Uint32, 0, u64(i_bytes))
	scale := [2]f32{f32(w), f32(h)} / size
	for p in m.parts {
		s := mesh_scissor(p.clip, scale, w, h)
		if s[2] == 0 || s[3] == 0 || p.count == 0 || p.texture == 0 || m.textures[p.texture - 1].texture == nil do continue
		wgpu.RenderPassEncoderSetScissorRect(pass, s[0], s[1], s[2], s[3])
		wgpu.RenderPassEncoderSetBindGroup(pass, 1, m.textures[p.texture - 1].group)
		wgpu.RenderPassEncoderDrawIndexed(pass, p.count, 1, p.first, 0, 0)
	}
	wgpu.RenderPassEncoderEnd(pass)
}
