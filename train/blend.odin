package train

// Training's blend on the GPU: next step 2, stage 3a. The forward and the
// backward of cpu/blend.odin per tile, on the tile lists the viewer's
// binning leaves (render/tiles.odin: the sorted pair values and each tile's range).
//
//   from_projected  the viewer's Projected (packed colour, NDC) to training's
//                   float splat; stage 3b's projection will write it directly
//   forward         one 16 x 16 workgroup per tile, its list near to far in
//                   batches of 256: the viewer's fragment rule with alpha
//                   clamped to alpha_max, the same stop at T < 1e-4; per
//                   pixel the image, the final T and the pair index of the
//                   last kept fragment; per splat whether any of its
//                   fragments was blended (drawn: Brush's visible, what its
//                   noise and refine record go by)
//   backward        the same tiles, each list back to front from the
//                   farthest pixel's last fragment; a pixel joins at its own,
//                   recovers T by dividing by 1 - alpha, keeps the colour
//                   behind it, and adds each fragment's gradients (centre,
//                   conic, colour, opacity: cpu.Blend_Grad's order) into its
//                   splat's nine floats with f32 atomicAdd
//
// f32 atomics on storage buffers are a native feature (ShaderFloat32Atomic,
// gpu/device.odin); without them nothing here is built. Every pixel adds straight
// to its splat's sums (3DGS's way, option A): simple and checkable; a sum
// per tile first is the step after, if this is slow.
//
// --check (blend_check) compares both with cpu.blend_forward and
// cpu.blend_backward on the frame the tiles check just drew.

import "core:fmt"
import "core:math"
import "core:time"

import "vendor:wgpu"

import "../cpu"
import "../check"
import "../../owgpu/gpu"
import "../render"

BLEND_WGSL :: `
struct Projected {
	ndc: vec2<f32>,
	conic_a: f32,
	conic_b: f32,
	conic_c: f32,
	radius: f32,
	rgba: u32,
	depth: f32,
}

// cpu.Blend_Splat in f32
struct Splat {
	centre: vec2<f32>, // pixels, y down
	opacity: f32,
	radius: f32,
	conic: vec4<f32>,  // a, b, c, -
	colour: vec4<f32>, // r, g, b, and training's projection: the depth along the view
}

struct Train_Params {
	screen: vec2<f32>,
	tiles_x: u32,
	n: u32,                 // slots
	background: vec4<f32>,  // rgb, and alpha_max in w
	refine_on: u32,         // 0062: add Brush's refine weight per fragment into refine_step
	solid: f32,             // --photo-solid: a pixel's price for light stopped off its surface; 0: none
	solid_soft: f32,        // what counts as off it, in shares of the depth
	depths: u32,            // 1: the forward gives no colours but how deep a tenth, a half & nine tenths of the light are stopped (0: nowhere)
	sky: vec4<f32>,         // the background of the pixels whose dl_dc.w is 1 (--photo-sky)
}

@group(0) @binding(0) var<uniform> TP: Train_Params;
@group(0) @binding(1) var<storage, read> projected: array<Projected>;
@group(0) @binding(2) var<storage, read_write> splats: array<Splat>;
@group(0) @binding(3) var<storage, read> pair_vals: array<u32>;   // sorted by tile, far to near in each
@group(0) @binding(4) var<storage, read> ranges: array<u32>;
@group(0) @binding(5) var<storage, read_write> pixels: array<vec2<u32>>; // last pair index (the range's end: none), the depth's bits where T falls under a half (0: nowhere)
@group(0) @binding(6) var<storage, read_write> image: array<vec4<f32>>;  // rgb with the background, T
@group(0) @binding(7) var<storage, read> dl_dc: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> grads: array<atomic<f32>>; // 9 per slot
@group(0) @binding(9) var<storage, read_write> refine_step: array<atomic<f32>>; // 0062: per slot, this step's
@group(0) @binding(10) var<storage, read_write> drawn: array<u32>; // per slot: 1 if the forward blended a fragment of it (cleared before)

@compute @workgroup_size(256)
fn from_projected(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let i = gid.x + gid.y * nwg.x * 256u;
	if (i >= TP.n) { return; }
	let p = projected[i];
	let c = unpack4x8unorm(p.rgba);
	var s: Splat;
	s.centre = vec2<f32>((p.ndc.x + 1.0) * 0.5 * TP.screen.x, (1.0 - p.ndc.y) * 0.5 * TP.screen.y);
	s.opacity = c.a;
	s.radius = p.radius;
	s.conic = vec4<f32>(p.conic_a, p.conic_b, p.conic_c, 0.0);
	s.colour = vec4<f32>(c.rgb, 0.0);
	splats[i] = s;
}

// cpu.blend_fragment
// cpu.blend_fragment
struct Fragment {
	alpha: f32,
	g: f32,
	dx: f32,
	dy: f32,
	ok: bool,
	clamped: bool,
}

fn fragment(s: Splat, pc: vec2<f32>) -> Fragment {
	var f: Fragment;
	let d = pc - s.centre;
	if (abs(d.x) > s.radius || abs(d.y) > s.radius) { return f; }
	let dx = d.x;
	let dy = -d.y; // sandtable's vPix is y up
	let power = -0.5 * (s.conic.x * dx * dx + s.conic.z * dy * dy) - s.conic.y * dx * dy;
	if (power > 0.0) { return f; }
	let g = exp(power);
	let alpha = s.opacity * g;
	if (alpha < 1.0 / 255.0) { return f; }
	f.ok = true;
	f.g = g;
	f.dx = dx;
	f.dy = dy;
	f.alpha = alpha;
	if (alpha > TP.background.w) {
		f.alpha = TP.background.w;
		f.clamped = true;
	}
	return f;
}

const BATCH: u32 = 256u;
var<workgroup> b_splat: array<Splat, BATCH>;
var<workgroup> b_slot: array<u32, BATCH>;
var<workgroup> r_lo: u32;
var<workgroup> r_hi: u32;
var<workgroup> done_count: atomic<u32>;
var<workgroup> done_now: u32;
var<workgroup> first: atomic<u32>;
var<workgroup> first_now: u32;

@compute @workgroup_size(16, 16)
fn forward(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3<u32>) {
	let tile = wid.y * TP.tiles_x + wid.x;
	let px = wid.x * 16u + lid.x;
	let py = wid.y * 16u + lid.y;
	let inside = px < u32(TP.screen.x) && py < u32(TP.screen.y);
	if (t == 0u) {
		r_lo = ranges[2u * tile];
		r_hi = ranges[2u * tile + 1u];
		atomicStore(&done_count, 0u);
	}
	let lo = workgroupUniformLoad(&r_lo);
	var hi = workgroupUniformLoad(&r_hi);
	let end = hi;
	let pc = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);
	var c = vec3<f32>(0.0);
	var T = 1.0;
	var last = end; // none
	var surface = 0.0;
	var depths = vec3<f32>(0.0);
	var done = !inside;
	if (done) { atomicAdd(&done_count, 1u); }
	// the list is far to near; walk it from the end
	loop {
		if (hi <= lo) { break; }
		var start = lo;
		if (hi - lo > BATCH) { start = hi - BATCH; }
		let cnt = hi - start;
		workgroupBarrier();
		if (t < cnt) {
			let slot = pair_vals[hi - 1u - t];
			b_slot[t] = slot;
			b_splat[t] = splats[slot];
		}
		workgroupBarrier();
		if (!done) {
			for (var k = 0u; k < cnt; k++) {
				let s = b_splat[k];
				let f = fragment(s, pc);
				if (!f.ok) { continue; }
				c += T * f.alpha * s.colour.rgb;
				let before = T;
				T *= 1.0 - f.alpha;
				if (before >= 0.5 && T < 0.5) { surface = s.colour.w; }
				depths = select(depths, vec3<f32>(s.colour.w), vec3<bool>((before >= 0.9) && (T < 0.9), (before >= 0.5) && (T < 0.5), (before >= 0.1) && (T < 0.1)));
				last = hi - 1u - k;
				drawn[b_slot[k]] = 1u; // Brush's visible (rasterize.rs): it drew
				if (T < 1e-4) {
					done = true;
					atomicAdd(&done_count, 1u);
					break;
				}
			}
		}
		workgroupBarrier();
		if (t == 0u) { done_now = atomicLoad(&done_count); }
		if (workgroupUniformLoad(&done_now) >= 256u) { break; }
		hi = start;
	}
	if (inside) {
		let i = py * u32(TP.screen.x) + px;
		image[i] = vec4<f32>(select(c + T * TP.background.rgb, depths, TP.depths != 0u), T);
		pixels[i] = vec2<u32>(last, bitcast<u32>(surface));
	}
}

@compute @workgroup_size(16, 16)
fn backward(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3<u32>) {
	let tile = wid.y * TP.tiles_x + wid.x;
	let px = wid.x * 16u + lid.x;
	let py = wid.y * 16u + lid.y;
	let inside = px < u32(TP.screen.x) && py < u32(TP.screen.y);
	let pc = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);
	var mine = 0xffffffffu; // this pixel's last fragment: where it joins the walk
	var T = 0.0;
	var g = vec3<f32>(0.0);
	var acc = TP.background.rgb; // the colour behind, unoccluded
	var surface = 0.0;
	var solid = 0.0;
	var acc_off = 1.0; // how far off the surface what is behind is: the background, all the way
	if (inside) {
		let i = py * u32(TP.screen.x) + px;
		let pr = pixels[i];
		mine = pr.x;
		T = image[i].w;
		surface = bitcast<f32>(pr.y);
		if (surface > 0.0 && dl_dc[i].w == 0.0) { solid = TP.solid; }
		g = dl_dc[i].rgb;
		if (dl_dc[i].w > 0.5) { acc = TP.sky.rgb; }
	}
	let a_final = max(1.0 - T, 1e-5); // the pixel's alpha, for Brush's refine weight
	if (t == 0u) {
		r_lo = ranges[2u * tile];
		r_hi = ranges[2u * tile + 1u];
		atomicStore(&first, 0xffffffffu);
	}
	workgroupBarrier();
	atomicMin(&first, mine);
	workgroupBarrier();
	if (t == 0u) { first_now = atomicLoad(&first); }
	let hi = workgroupUniformLoad(&r_hi);
	var start = max(workgroupUniformLoad(&first_now), workgroupUniformLoad(&r_lo));
	// back to front: far to near, from the farthest pixel's last fragment
	loop {
		if (start >= hi) { break; }
		let cnt = min(BATCH, hi - start);
		workgroupBarrier();
		if (t < cnt) {
			let slot = pair_vals[start + t];
			b_slot[t] = slot;
			b_splat[t] = splats[slot];
		}
		workgroupBarrier();
		for (var k = 0u; k < cnt; k++) {
			if (start + k < mine) { continue; } // farther than this pixel's walk went
			let s = b_splat[k];
			let f = fragment(s, pc);
			if (!f.ok) { continue; }
			T = T / (1.0 - f.alpha); // in front of this fragment
			let at = b_slot[k] * 9u;
			let gc = f.alpha * T * g;
			atomicAdd(&grads[at + 5u], gc.x);
			atomicAdd(&grads[at + 6u], gc.y);
			atomicAdd(&grads[at + 7u], gc.z);
			let dl_dalpha = T * dot(s.colour.rgb - acc, g);
			acc = f.alpha * s.colour.rgb + (1.0 - f.alpha) * acc;
			var solid_da = 0.0;
			if (solid > 0.0) {
				let d = (s.colour.w - surface) / (TP.solid_soft * surface);
				let off = d * d / (1.0 + d * d);
				solid_da = solid * T * (off - acc_off);
				acc_off = f.alpha * off + (1.0 - f.alpha) * acc_off;
			}
			if (f.clamped) { continue; }
			atomicAdd(&grads[at + 8u], (dl_dalpha + solid_da) * f.g);
			let dp = (dl_dalpha + solid_da) * f.alpha; // dL/dpower
			atomicAdd(&grads[at + 2u], dp * -0.5 * f.dx * f.dx);
			atomicAdd(&grads[at + 3u], dp * -f.dx * f.dy);
			atomicAdd(&grads[at + 4u], dp * -0.5 * f.dy * f.dy);
			let dp_ddx = -(s.conic.x * f.dx + s.conic.y * f.dy);
			let dp_ddy = -(s.conic.z * f.dy + s.conic.y * f.dx);
			atomicAdd(&grads[at + 0u], dp * -dp_ddx); // dx = px - centre.x
			atomicAdd(&grads[at + 1u], dp * dp_ddy);  // dy = centre.y - py
			if (TP.refine_on != 0u) {
				// cpu.brush_refine_weight: |dL/dcentre * (w, h)| / the pixel's alpha
				let dc = dl_dalpha * f.alpha * vec2<f32>(-dp_ddx, dp_ddy) * TP.screen; // the photo's part: surfaces do not ask for more splats
				atomicAdd(&refine_step[b_slot[k]], length(dc) / a_final);
			}
		}
		start += cnt;
	}
}
`

Blend_Params :: struct {
	screen:     [2]f32,
	tiles_x:    u32,
	n:          u32,
	background: [4]f32, // alpha_max in w
	refine_on:  u32,
	solid:      f32,    // --photo-solid, a pixel's
	solid_soft: f32,
	depths:     u32,    // the forward's image is depths
	sky:        [4]f32, // the background where dl_dc's w is 1 (--photo-sky)
}
#assert(size_of(Blend_Params) == 64)

SPLAT_BYTES :: 48
GRAD_FLOATS :: cpu.BLEND_PARAMS // 9 a slot

Blend :: struct {
	w, h, n:   u32,
	tiles_x:   u32,
	tiles_y:   u32,
	params:    wgpu.Buffer,
	splats:    wgpu.Buffer,
	pixels:    wgpu.Buffer,
	image:     wgpu.Buffer,
	dl_dc:     wgpu.Buffer,
	grads:     wgpu.Buffer,
	refine_step: wgpu.Buffer, // 0062: per slot, Brush's refine weight of the step (when refine_on)
	drawn:     wgpu.Buffer, // per slot, u32: 1 if the forward blended a fragment of it (Brush's visible)
	refine_on: bool,
	solid:     f32,  // --photo-solid: the price, the picture's; 0: none
	module:    wgpu.ShaderModule,
	from_projected, forward, backward: wgpu.ComputePipeline,
	bgl:       wgpu.BindGroupLayout,
	pl:        wgpu.PipelineLayout,
	group:     wgpu.BindGroup,
	owns:      bool, // splats and grads are its own (blend_init), not borrowed (blend_init_on)
}

// On the tiles' image size and buffers; rebuilt with them.
blend_init :: proc(g: ^gpu.Device, p: ^render.Project, tl: ^render.Tiles) -> (tb: Blend, ok: bool) {
	if !g.has_float_atomics do return tb, false
	n := u64(p.count)
	splats := wgpu.DeviceCreateBuffer(g.device, &{label = "train splats", usage = {.Storage, .CopySrc}, size = n * SPLAT_BYTES})
	grads := wgpu.DeviceCreateBuffer(g.device, &{label = "train gradients", usage = {.Storage, .CopySrc, .CopyDst}, size = n * GRAD_FLOATS * 4})
	tb, ok = blend_init_on(g, {
		w = tl.w, h = tl.h, n = p.count, tiles_x = tl.tiles_x, tiles_y = tl.tiles_y,
		projected = p.projected, splats = splats, pair_vals = tl.sort.out_vals, capacity = tl.capacity, ranges = tl.ranges, grads = grads,
	})
	tb.owns = true
	return
}

// What the blend reads and writes but does not own, but for the per-pixel
// state: the float splats (indexed by the pair values), the tile lists, and
// the nine gradient sums per splat. projected is read by from_projected only,
// and must not be splats or grads (one buffer cannot be bound read-only and
// writable in one group).
Blend_On :: struct {
	w, h, n:           u32,
	tiles_x, tiles_y:  u32,
	projected:         wgpu.Buffer, // n cpu.Projected, or any buffer at least that long
	splats:            wgpu.Buffer, // n x SPLAT_BYTES
	pair_vals:         wgpu.Buffer, // capacity u32, sorted by tile
	capacity:          u32,
	ranges:            wgpu.Buffer, // 2 u32 per tile
	grads:             wgpu.Buffer, // n x GRAD_FLOATS f32
}

blend_init_on :: proc(g: ^gpu.Device, on: Blend_On) -> (tb: Blend, ok: bool) {
	if !g.has_float_atomics do return tb, false
	tb.w, tb.h, tb.n = on.w, on.h, on.n
	tb.tiles_x, tb.tiles_y = on.tiles_x, on.tiles_y
	tb.splats, tb.grads = on.splats, on.grads
	px := u64(tb.w * tb.h)
	n := u64(tb.n)
	tb.params = wgpu.DeviceCreateBuffer(g.device, &{label = "train params", usage = {.Uniform, .CopyDst}, size = size_of(Blend_Params)})
	tb.pixels = wgpu.DeviceCreateBuffer(g.device, &{label = "train pixels", usage = {.Storage, .CopySrc}, size = px * 8})
	tb.image = wgpu.DeviceCreateBuffer(g.device, &{label = "train image", usage = {.Storage, .CopySrc}, size = px * 16})
	tb.dl_dc = wgpu.DeviceCreateBuffer(g.device, &{label = "train dL/dC", usage = {.Storage, .CopyDst, .CopySrc}, size = px * 16})
	tb.refine_step = wgpu.DeviceCreateBuffer(g.device, &{label = "train refine weight", usage = {.Storage, .CopyDst, .CopySrc}, size = max(n, 1) * 4})
	tb.drawn = wgpu.DeviceCreateBuffer(g.device, &{label = "train drawn", usage = {.Storage, .CopyDst, .CopySrc}, size = max(n, 1) * 4})

	tb.module = wgpu.DeviceCreateShaderModule(g.device, &{label = "train.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = BLEND_WGSL}})
	buf :: proc(binding: u32, kind: wgpu.BufferBindingType) -> wgpu.BindGroupLayoutEntry {
		return {binding = binding, visibility = {.Compute}, buffer = {type = kind}}
	}
	entries := [11]wgpu.BindGroupLayoutEntry{
		buf(0, .Uniform), buf(1, .ReadOnlyStorage), buf(2, .Storage), buf(3, .ReadOnlyStorage), buf(4, .ReadOnlyStorage),
		buf(5, .Storage), buf(6, .Storage), buf(7, .ReadOnlyStorage), buf(8, .Storage), buf(9, .Storage), buf(10, .Storage),
	}
	tb.bgl = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "train", entryCount = len(entries), entries = &entries[0]})
	tb.pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "train", bindGroupLayoutCount = 1, bindGroupLayouts = &tb.bgl})
	compute :: proc(g: ^gpu.Device, tb: ^Blend, entry: string) -> wgpu.ComputePipeline {
		return wgpu.DeviceCreateComputePipeline(g.device, &{label = entry, layout = tb.pl, compute = {module = tb.module, entryPoint = entry}})
	}
	tb.from_projected = compute(g, &tb, "from_projected")
	tb.forward = compute(g, &tb, "forward")
	tb.backward = compute(g, &tb, "backward")
	if tb.from_projected == nil || tb.forward == nil || tb.backward == nil {
		fmt.eprintln("train: no pipeline (the error is printed above)")
		return tb, false
	}
	e := [11]wgpu.BindGroupEntry{
		{binding = 0, buffer = tb.params, size = size_of(Blend_Params)},
		{binding = 1, buffer = on.projected, size = n * size_of(cpu.Projected)},
		{binding = 2, buffer = on.splats, size = n * SPLAT_BYTES},
		{binding = 3, buffer = on.pair_vals, size = u64(on.capacity) * 4},
		{binding = 4, buffer = on.ranges, size = u64(on.tiles_x * on.tiles_y) * 8},
		{binding = 5, buffer = tb.pixels, size = px * 8},
		{binding = 6, buffer = tb.image, size = px * 16},
		{binding = 7, buffer = tb.dl_dc, size = px * 16},
		{binding = 8, buffer = on.grads, size = n * GRAD_FLOATS * 4},
		{binding = 9, buffer = tb.refine_step, size = max(n, 1) * 4},
		{binding = 10, buffer = tb.drawn, size = max(n, 1) * 4},
	}
	tb.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "train", layout = tb.bgl, entryCount = len(e), entries = &e[0]})
	return tb, true
}

blend_set :: proc(g: ^gpu.Device, tb: ^Blend, background: [3]f32, alpha_max: f32, sky := [3]f32{}, depths := false) {
	params := Blend_Params{
		depths = u32(depths),
		screen = {f32(tb.w), f32(tb.h)}, tiles_x = tb.tiles_x, n = tb.n,
		background = {background.r, background.g, background.b, alpha_max},
		refine_on = 1 if tb.refine_on else 0,
		solid = tb.solid / f32(tb.w * tb.h), solid_soft = cpu.SOLID_SOFT,
		sky = {sky.r, sky.g, sky.b, 0},
	}
	wgpu.QueueWriteBuffer(g.queue, tb.params, 0, &params, size_of(params))
}

// After the tiles: the float splats, the forward, the gradients cleared and
// the backward, in one compute pass. dL/dC must be in tb.dl_dc.
blend_encode :: proc(tb: ^Blend, enc: wgpu.CommandEncoder) {
	wgpu.CommandEncoderClearBuffer(enc, tb.grads, 0, u64(tb.n) * GRAD_FLOATS * 4)
	wgpu.CommandEncoderClearBuffer(enc, tb.drawn, 0, max(u64(tb.n), 1) * 4)
	pass := wgpu.CommandEncoderBeginComputePass(enc, &{label = "train blend"})
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, tb.group)
	wgpu.ComputePassEncoderSetPipeline(pass, tb.from_projected)
	x, y := gpu.dispatch_2d(tb.n, 256)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, x, y, 1)
	wgpu.ComputePassEncoderSetPipeline(pass, tb.forward)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, tb.tiles_x, tb.tiles_y, 1)
	wgpu.ComputePassEncoderSetPipeline(pass, tb.backward)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, tb.tiles_x, tb.tiles_y, 1)
	wgpu.ComputePassEncoderEnd(pass)
	wgpu.ComputePassEncoderRelease(pass)
}

blend_destroy :: proc(tb: ^Blend) {
	if tb.group != nil do wgpu.BindGroupRelease(tb.group)
	for pp in ([]wgpu.ComputePipeline{tb.from_projected, tb.forward, tb.backward}) do if pp != nil do wgpu.ComputePipelineRelease(pp)
	if tb.pl != nil do wgpu.PipelineLayoutRelease(tb.pl)
	if tb.bgl != nil do wgpu.BindGroupLayoutRelease(tb.bgl)
	if tb.module != nil do wgpu.ShaderModuleRelease(tb.module)
	for b in ([]wgpu.Buffer{tb.params, tb.pixels, tb.image, tb.dl_dc, tb.refine_step, tb.drawn}) do gpu.release_buffer(b)
	if tb.owns do for b in ([]wgpu.Buffer{tb.splats, tb.grads}) do gpu.release_buffer(b)
	tb^ = {}
}

// A smooth dL/dC of both signs, the same on the GPU and the CPU.
check_weight :: proc(x, y: int) -> [3]f32 {
	fx, fy := f32(x), f32(y)
	return {math.sin(fx / 37), math.cos(fy / 23), math.sin((fx + fy) / 51)}
}

// Tolerances of the check. The GPU blends in f32, the CPU in f64; a pixel
// near a hard decision (1/255, the clamp, the stop) can go either way.
BLEND_IMAGE_TOLERANCE :: 2e-3    // per channel, most pixels
BLEND_GRAD_TOLERANCE :: 1e-2     // per splat and group, relative
BLEND_BAD_SHARE :: 2e-3          // splats allowed over it
@(private = "file")
BLEND_CHECK_SKY :: [3]f32{0.9, 0.2, 0.6}

// blend_check's state: the blend on the cloud's splats from cam, what it
// read back, and the verdicts.
@(private = "file")
Blend_Check :: struct {
	g:         ^gpu.Device,
	name:      string,
	alpha_max: f32,
	tb:        Blend,
	bg:        [3]f32,
	w:         int,
	h:         int,
	weights:   [][4]f32,
	n:         u64,
	count:     int,
	order:     []u32,
	proj:      []cpu.Projected,
	gpu_img:   [][4]f32,
	gpu_grads: []f32,
	splats:    []cpu.Blend_Splat,
	px:        []cpu.Blend_Pixel,
	grads:     []cpu.Blend_Grad,
	img_max:   f64,
	img_over:  int,
	bad:       int,
	l2:        [4]f64,
	l2_worst:  f64,
	img_ok:    bool,
	grads_ok:  bool,
}

@(private = "file")
blend_check_destroy :: proc(bc: ^Blend_Check) {
	delete(bc.grads)
	delete(bc.px)
	delete(bc.splats)
	delete(bc.weights)
	blend_destroy(&bc.tb)
}

// --check: the training blend on the frame the tiles check just drew (its
// projected splats, depth order and tile lists), against cpu.blend_forward
// and cpu.blend_backward with the same alpha_max and dL/dC.
//   image   largest channel difference, share of channels over 2e-3
//   grads   per splat and group (centre, conic, colour, opacity): the
//           difference relative to the larger of the CPU's value and a
//           thousandth of the group's largest; the share of splats over
//           1e-2 and each group's relative L2 error over all splats
// alpha_max: training's 0.999 by default; the synthetic scene's splats stay
// under it, so one view uses less to reach the clamp.
blend_check :: proc(g: ^gpu.Device, p: ^render.Project, s: ^render.Sort, tl: ^render.Tiles, name: string, alpha_max := f32(cpu.ALPHA_MAX_TRAIN)) -> bool {
	bc_state := Blend_Check{g = g, name = name, alpha_max = alpha_max}
	bc := &bc_state
	defer blend_check_destroy(bc)
	ok: bool
	bc.tb, ok = blend_init(bc.g, p, tl)
	if !ok {
		check.headline("check train    %-8s skipped: no f32 atomics on this adapter", bc.name)
		return true
	}
	bg8 := render.BACKGROUND
	bc.bg = [3]f32{f32(bg8.r), f32(bg8.g), f32(bg8.b)} / 255
	blend_set(bc.g, &bc.tb, bc.bg, bc.alpha_max, BLEND_CHECK_SKY)
	bc.w, bc.h = int(bc.tb.w), int(bc.tb.h)
	bc.weights = make([][4]f32, bc.w * bc.h)
	for y in 0 ..< bc.h do for x in 0 ..< bc.w {
		c := check_weight(x, y)
		bc.weights[y * bc.w + x] = {c.r, c.g, c.b, 1 if (x / 8 + y / 8) % 3 == 0 else 0} // a third as if sky
	}
	wgpu.QueueWriteBuffer(bc.g.queue, bc.tb.dl_dc, 0, raw_data(bc.weights), uint(len(bc.weights) * 16))

	bc.n = u64(bc.tb.n)
	off_order := u64(16)
	off_proj := off_order + bc.n * 4
	off_img := off_proj + bc.n * size_of(cpu.Projected)
	off_grads := off_img + u64(bc.w * bc.h) * 16
	size := off_grads + bc.n * GRAD_FLOATS * 4
	rb := wgpu.DeviceCreateBuffer(bc.g.device, &{label = "train check readback", usage = {.MapRead, .CopyDst}, size = size})
	defer gpu.release_buffer(rb)
	enc := wgpu.DeviceCreateCommandEncoder(bc.g.device, nil)
	blend_encode(&bc.tb, enc)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, p.args, 0, rb, 0, 16)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, s.out_vals, 0, rb, off_order, bc.n * 4)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, p.projected, 0, rb, off_proj, bc.n * size_of(cpu.Projected))
	wgpu.CommandEncoderCopyBufferToBuffer(enc, bc.tb.image, 0, rb, off_img, u64(bc.w * bc.h) * 16)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, bc.tb.grads, 0, rb, off_grads, bc.n * GRAD_FLOATS * 4)
	cmd := wgpu.CommandEncoderFinish(enc, nil)
	wgpu.QueueSubmit(bc.g.queue, {cmd})
	wgpu.CommandBufferRelease(cmd)
	wgpu.CommandEncoderRelease(enc)
	mapped := false
	wgpu.BufferMapAsync(rb, {.Read}, 0, uint(size), {mode = .AllowProcessEvents, callback = proc "c" (status: wgpu.MapAsyncStatus, message: string, ud1, ud2: rawptr) {
		(^bool)(ud1)^ = status == .Success
	}, userdata1 = &mapped})
	wgpu.DevicePoll(bc.g.device, true)
	wgpu.InstanceProcessEvents(bc.g.instance)
	if !mapped {
		fmt.eprintln("train check: readback failed")
		return false
	}
	defer wgpu.BufferUnmap(rb)
	bytes := wgpu.BufferGetConstMappedRange(rb, 0, uint(size))
	bc.count = int((^u32)(&bytes[render.VISIBLE_OFFSET])^)
	bc.order = ([^]u32)(&bytes[off_order])[:bc.count]
	bc.proj = ([^]cpu.Projected)(&bytes[off_proj])[:bc.n]
	bc.gpu_img = ([^][4]f32)(&bytes[off_img])[:bc.w * bc.h]
	bc.gpu_grads = ([^]f32)(&bytes[off_grads])[:bc.n * GRAD_FLOATS]

	blend_check_cpu(bc) or_return
	blend_check_groups(bc) or_return
	blend_check_exercised(bc) or_return
	blend_check_timing(bc) or_return
	return bc.img_ok && bc.grads_ok
}

// cpu.blend on the same splats.
@(private = "file")
blend_check_cpu :: proc(bc: ^Blend_Check) -> bool {
	// the CPU's, from the same splats
	screen := [2]f32{f32(bc.w), f32(bc.h)}
	bc.splats = make([]cpu.Blend_Splat, bc.n)
	for slot in bc.order do bc.splats[slot] = cpu.blend_splat_from_projected(bc.proj[slot], screen)
	bg64 := [3]f64{f64(bc.bg.r), f64(bc.bg.g), f64(bc.bg.b)}
	img, _px := cpu.blend_forward(bc.splats, bc.order, bc.w, bc.h, bg64, f64(bc.alpha_max))
	bc.px = _px
	defer delete(img)
	dl := make([][3]f64, bc.w * bc.h)
	defer delete(dl)
	bc.grads = make([]cpu.Blend_Grad, bc.n)
	// the pixels of each background in turn, the others weighing nothing
	sky64 := [3]f64{f64(BLEND_CHECK_SKY.r), f64(BLEND_CHECK_SKY.g), f64(BLEND_CHECK_SKY.b)}
	for behind, k in ([][3]f64{bg64, sky64}) {
		for c, i in bc.weights do dl[i] = {f64(c.r), f64(c.g), f64(c.b)} if int(c.a) == k else {}
		cpu.blend_backward(bc.splats, bc.order, bc.w, bc.h, behind, f64(bc.alpha_max), bc.px, dl, bc.grads)
	}

	bc.img_over = 0
	for c, i in img do for k in 0 ..< 3 {
		d := abs(f64(bc.gpu_img[i][k]) - c[k])
		bc.img_max = max(bc.img_max, d)
		if d > BLEND_IMAGE_TOLERANCE do bc.img_over += 1
	}
	return true
}

// The image and each group of gradients against the CPU's.
@(private = "file")
blend_check_groups :: proc(bc: ^Blend_Check) -> bool {
	// per group: centre 0..2, conic 2..5, colour 5..8, opacity 8
	GROUPS :: [4][2]int{{0, 2}, {2, 5}, {5, 8}, {8, 9}}
	big: [4]f64
	for slot in bc.order {
		gc := bc.grads[slot]
		v := ([^]f64)(&gc)
		for gr, gi in GROUPS do for j in gr[0] ..< gr[1] do big[gi] = max(big[gi], abs(v[j]))
	}
	diff2, ref2: [4]f64
	bc.bad = 0
	worst: f64
	for slot in bc.order {
		gc := bc.grads[slot]
		v := ([^]f64)(&gc)
		splat_bad := false
		for gr, gi in GROUPS {
			for j in gr[0] ..< gr[1] {
				gv := f64(bc.gpu_grads[int(slot) * GRAD_FLOATS + j])
				d := abs(gv - v[j])
				diff2[gi] += d * d
				ref2[gi] += v[j] * v[j]
				rel := d / max(abs(v[j]), 1e-3 * big[gi], 1e-30)
				worst = max(worst, rel)
				if rel > BLEND_GRAD_TOLERANCE do splat_bad = true
			}
		}
		if splat_bad do bc.bad += 1
	}
	for gi in 0 ..< 4 {
		bc.l2[gi] = math.sqrt(diff2[gi] / max(ref2[gi], 1e-300))
		bc.l2_worst = max(bc.l2_worst, bc.l2[gi])
	}
	return true
}

// What the frame exercised, said.
@(private = "file")
blend_check_exercised :: proc(bc: ^Blend_Check) -> bool {
	// what the frame exercised: pixels stopped at T < 1e-4, fragments clamped
	stopped, clamped := 0, 0
	{
		lists := cpu.blend_lists(bc.splats, bc.order, bc.w, bc.h, context.temp_allocator)
		for y in 0 ..< bc.h do for x in 0 ..< bc.w {
			pp := bc.px[y * bc.w + x]
			if pp.T < cpu.BLEND_T_STOP do stopped += 1
			list := cpu.blend_list_at(lists, x, y)
			for k in 0 ..< int(pp.last) {
				f, fok := cpu.blend_fragment(bc.splats[list[k]], {f64(x) + 0.5, f64(y) + 0.5}, f64(bc.alpha_max))
				if fok && f.clamped do clamped += 1
			}
		}
	}
	channels := bc.w * bc.h * 3
	bc.img_ok = bc.img_over * 1000 <= channels && bc.img_max <= 0.05
	bc.grads_ok = f64(bc.bad) <= BLEND_BAD_SHARE * f64(max(bc.count, 1)) && bc.l2_worst <= 1e-3
	check.line(
		"check train    %-8s alpha_max %.2f, %d splats, %d px stopped, %d fragments clamped  |  image vs cpu.blend_forward: max %.1e, %.3f%% of channels over %.0e  |  %s",
		bc.name, bc.alpha_max, bc.count, stopped, clamped, bc.img_max, 100 * f64(bc.img_over) / f64(channels), BLEND_IMAGE_TOLERANCE, "ok" if bc.img_ok else "MISMATCH",
	)
	check.line(
		"check train    %-8s gradients vs cpu.blend_backward: %d splats (%.3f%%) over %.0e relative; L2 error %s %.1e, %s %.1e, %s %.1e, %s %.1e  |  %s",
		bc.name, bc.bad, 100 * f64(bc.bad) / f64(max(bc.count, 1)), BLEND_GRAD_TOLERANCE,
		BLEND_CHECK_GROUP_NAMES[0], bc.l2[0], BLEND_CHECK_GROUP_NAMES[1], bc.l2[1], BLEND_CHECK_GROUP_NAMES[2], bc.l2[2], BLEND_CHECK_GROUP_NAMES[3], bc.l2[3], "ok" if bc.grads_ok else "MISMATCH",
	)
	return true
}

// --check's timing line: the backward's wall time, the best of five.
@(private = "file")
blend_check_timing :: proc(bc: ^Blend_Check) -> bool {
	// How long the pass takes: wall time from submit to done, the best of
	// five. Enough to choose between atomics per fragment and a sum per
	// tile first; the frame's passes are timed on the GPU.
	best := max(f64)
	for _ in 0 ..< 5 {
		e := wgpu.DeviceCreateCommandEncoder(bc.g.device, nil)
		blend_encode(&bc.tb, e)
		c := wgpu.CommandEncoderFinish(e, nil)
		t0 := time.tick_now()
		wgpu.QueueSubmit(bc.g.queue, {c})
		wgpu.DevicePoll(bc.g.device, true)
		best = min(best, time.duration_milliseconds(time.tick_since(t0)))
		wgpu.CommandBufferRelease(c)
		wgpu.CommandEncoderRelease(e)
	}
	check.line("check train    %-8s forward and backward: %.2f ms (wall, best of 5)", bc.name, best)
	return true
}

@(private = "file")
BLEND_CHECK_GROUP_NAMES :: [4]string{"centre", "conic", "colour", "opacity"}
