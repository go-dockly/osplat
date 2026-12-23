package render

// The splat draw (plan step 5): one quad per visible splat, drawIndirect on
// the count the project pass wrote. The vertex shader places the quad from
// the projected centre and radius; the fragment shader evaluates the conic.
// Both are sandtable's (app/splat.odin), with the per-splat maths already
// done in the project pass:
//   soft:  alpha = exp(power) · opacity, discarded under 1/255 or for
//          power > 0, written premultiplied and blended ONE / ONE_MINUS_SRC_ALPHA
//   crisp: an opaque ellipse to 1.5 σ (power ≥ -1.125), splats under
//          crisp_alpha opacity dropped, depth tested and written
// Instance i reads projected[values[i]]. Until the sort exists `values` is
// the order the project pass happened to write, so overlaps blend in the
// wrong order, but the draw costs what the sorted one will.
//
// Both test their depth, so what a program draws first into the same pass
// hides the splats behind it. The viewer draws nothing first: all pass.

import "core:fmt"

import "vendor:wgpu"

import "../cpu"
import "../../owgpu/gpu"

DRAW_WGSL :: `
struct Projected {
	ndc: vec2<f32>,
	conic_a: f32,
	conic_b: f32,
	conic_c: f32,
	radius: f32,
	rgba: u32,
	depth: f32,
}

struct Draw_Params {
	screen: vec2<f32>,
	crisp_alpha: f32,
	_pad: f32,
}

@group(0) @binding(0) var<uniform> D: Draw_Params;
@group(0) @binding(1) var<storage, read> projected: array<Projected>;
@group(0) @binding(2) var<storage, read> values: array<u32>;

struct VsOut {
	@builtin(position) pos: vec4<f32>,
	@location(0) @interpolate(flat) color: vec4<f32>,
	@location(1) @interpolate(flat) conic: vec3<f32>,
	@location(2) pix: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
	let p = projected[values[ii]];
	// a 4-vertex strip: (-1,-1) (1,-1) (-1,1) (1,1)
	let corner = vec2<f32>(f32(vi & 1u) * 2.0 - 1.0, f32(vi >> 1u) * 2.0 - 1.0);
	let pix = corner * p.radius;
	var out: VsOut;
	// sandtable: clip.xy += pix / (screen / 2) * clip.w, then the divide
	out.pos = vec4<f32>(p.ndc + pix / (D.screen * 0.5), p.depth, 1.0);
	out.color = unpack4x8unorm(p.rgba);
	out.conic = vec3<f32>(p.conic_a, p.conic_b, p.conic_c);
	out.pix = pix;
	return out;
}

fn power_at(in: VsOut) -> f32 {
	return -0.5 * (in.conic.x * in.pix.x * in.pix.x + in.conic.z * in.pix.y * in.pix.y)
	       - in.conic.y * in.pix.x * in.pix.y;
}

@fragment
fn fs_soft(in: VsOut) -> @location(0) vec4<f32> {
	let power = power_at(in);
	if (power > 0.0) { discard; }
	let alpha = exp(power) * in.color.a;
	if (alpha < 1.0 / 255.0) { discard; }
	return vec4<f32>(in.color.rgb * alpha, alpha);
}

@fragment
fn fs_crisp(in: VsOut) -> @location(0) vec4<f32> {
	// hard edge at 1.5 sigma: -0.5 * 1.5^2
	if (power_at(in) < -1.125 || in.color.a < D.crisp_alpha) { discard; }
	return vec4<f32>(in.color.rgb, 1.0);
}
`

// sandtable's default: "0.35 is a guess to tune per cloud".
CRISP_ALPHA :: f32(0.35)

DEPTH_FORMAT :: wgpu.TextureFormat.Depth32Float

Draw_Params :: struct {
	screen:      [2]f32,
	crisp_alpha: f32,
	_pad:        f32,
}

Draw :: struct {
	params: wgpu.Buffer,
	module: wgpu.ShaderModule,
	soft:   wgpu.RenderPipeline,
	crisp:  wgpu.RenderPipeline,
	layout: wgpu.BindGroupLayout,
	pl:     wgpu.PipelineLayout,
	group:  wgpu.BindGroup,
	args:   wgpu.Buffer, // the project pass's, not owned
}

draw_init :: proc(g: ^gpu.Device, p: ^Project) -> (d: Draw, ok: bool) {
	d.args = p.args
	d.params = wgpu.DeviceCreateBuffer(g.device, &{label = "draw params", usage = {.Uniform, .CopyDst}, size = size_of(Draw_Params)})
	d.module = wgpu.DeviceCreateShaderModule(g.device, &{
		label = "draw.wgsl",
		nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = DRAW_WGSL},
	})

	// One explicit layout for both pipelines, so one bind group serves both.
	entries := [3]wgpu.BindGroupLayoutEntry{
		{binding = 0, visibility = {.Vertex, .Fragment}, buffer = {type = .Uniform}},
		{binding = 1, visibility = {.Vertex}, buffer = {type = .ReadOnlyStorage}},
		{binding = 2, visibility = {.Vertex}, buffer = {type = .ReadOnlyStorage}},
	}
	d.layout = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "draw", entryCount = len(entries), entries = &entries[0]})
	d.pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "draw", bindGroupLayoutCount = 1, bindGroupLayouts = &d.layout})

	premultiplied := wgpu.BlendState{
		color = {operation = .Add, srcFactor = .One, dstFactor = .OneMinusSrcAlpha},
		alpha = {operation = .Add, srcFactor = .One, dstFactor = .OneMinusSrcAlpha},
	}
	make_pipeline :: proc(g: ^gpu.Device, d: ^Draw, entry: string, blend: ^wgpu.BlendState, depth_write: bool) -> wgpu.RenderPipeline {
		return wgpu.DeviceCreateRenderPipeline(g.device, &{
			label = entry,
			layout = d.pl,
			vertex = {module = d.module, entryPoint = "vs_main"},
			fragment = &{
				module = d.module,
				entryPoint = entry,
				targetCount = 1,
				targets = &wgpu.ColorTargetState{format = g.config.format, blend = blend, writeMask = wgpu.ColorWriteMaskFlags_All},
			},
			primitive = {topology = .TriangleStrip, cullMode = .None},
			// soft splats write no depth: they blend over each other
			depthStencil = &{
				format = DEPTH_FORMAT,
				depthWriteEnabled = .True if depth_write else .False,
				depthCompare = .Less if depth_write else .LessEqual,
				stencilFront = {compare = .Always},
				stencilBack = {compare = .Always},
			},
			multisample = {count = 1, mask = 0xFFFFFFFF},
		})
	}
	d.soft = make_pipeline(g, &d, "fs_soft", &premultiplied, false)
	d.crisp = make_pipeline(g, &d, "fs_crisp", nil, true)
	if d.soft == nil || d.crisp == nil {
		fmt.eprintln("draw: no pipeline (the error is printed above)")
		return d, false
	}
	n := u64(p.count)
	bg := [3]wgpu.BindGroupEntry{
		{binding = 0, buffer = d.params, size = size_of(Draw_Params)},
		{binding = 1, buffer = p.projected, size = n * size_of(cpu.Projected)},
		{binding = 2, buffer = p.values, size = n * 4},
	}
	d.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "draw", layout = d.layout, entryCount = len(bg), entries = &bg[0]})
	return d, true
}

draw_set_frame :: proc(g: ^gpu.Device, d: ^Draw, screen: [2]f32, crisp_alpha := CRISP_ALPHA) {
	params := Draw_Params{screen = screen, crisp_alpha = crisp_alpha}
	wgpu.QueueWriteBuffer(g.queue, d.params, 0, &params, size_of(params))
}

// first: only that many of the splats sorted, the farthest ones; 0: all.
draw_encode :: proc(d: ^Draw, pass: wgpu.RenderPassEncoder, crisp: bool, first: u32 = 0) {
	if d.soft == nil do return
	wgpu.RenderPassEncoderSetPipeline(pass, d.crisp if crisp else d.soft)
	wgpu.RenderPassEncoderSetBindGroup(pass, 0, d.group)
	if first > 0 do wgpu.RenderPassEncoderDraw(pass, 4, first, 0, 0)
	else do wgpu.RenderPassEncoderDrawIndirect(pass, d.args, 0)
}

draw_destroy :: proc(d: ^Draw) {
	if d.group != nil do wgpu.BindGroupRelease(d.group)
	if d.soft != nil do wgpu.RenderPipelineRelease(d.soft)
	if d.crisp != nil do wgpu.RenderPipelineRelease(d.crisp)
	if d.pl != nil do wgpu.PipelineLayoutRelease(d.pl)
	if d.layout != nil do wgpu.BindGroupLayoutRelease(d.layout)
	if d.module != nil do wgpu.ShaderModuleRelease(d.module)
	if d.params != nil {
		wgpu.BufferDestroy(d.params)
		wgpu.BufferRelease(d.params)
	}
	d^ = {}
}

// The depth target the render pass always has (crisp mode writes it; the
// other pipelines carry a matching always-pass state): the window's, or the
// game camera's art target's. Recreated when the size changes.
Depth :: struct {
	texture: wgpu.Texture,
	view:    wgpu.TextureView,
	w, h:    u32,
}

depth_ensure :: proc(g: ^gpu.Device, d: ^Depth, w, h: u32) {
	if d.texture != nil && d.w == w && d.h == h do return
	depth_destroy(d)
	d.w, d.h = w, h
	d.texture = wgpu.DeviceCreateTexture(g.device, &{
		label = "depth",
		usage = {.RenderAttachment},
		dimension = ._2D,
		size = {d.w, d.h, 1},
		format = DEPTH_FORMAT,
		mipLevelCount = 1,
		sampleCount = 1,
	})
	d.view = wgpu.TextureCreateView(d.texture, nil)
}

depth_destroy :: proc(d: ^Depth) {
	if d.view != nil do wgpu.TextureViewRelease(d.view)
	if d.texture != nil {
		wgpu.TextureDestroy(d.texture)
		wgpu.TextureRelease(d.texture)
	}
	d^ = {}
}

// sandtable's clear colour (app/main.odin BACKGROUND), so screenshots match.
BACKGROUND :: [4]u8{16, 14, 20, 255}
