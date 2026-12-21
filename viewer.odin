package main

// The viewer: the window's input, the passes a frame runs, and the frame
// itself. The loop that drives them is viewer_loop.odin.

import "core:fmt"
import "core:time"

import "vendor:glfw"
import "vendor:wgpu"

import "cpu"
import "gpu"
import "render"

// How often the window title's readout refreshes, and how long the start is
// left out of the exit summary (shader compiles, first surface acquire).
READOUT_EVERY :: 500 * time.Millisecond
WARM_UP :: time.Second

// Input gathered by GLFW callbacks between frames.
Input :: struct {
	scroll_x: f32, // a sideways two-finger swipe: turns the game camera
	scroll_y: f32,
	switch_camera: bool, // V
	turn_steps: int,     // Left / Right: the game camera turns 90° a step
	select:     bool,    // B: the game camera's cut, drawn with the mouse
	shape:      bool,    // O: rectangle / ellipse
	apply:      bool,    // Enter: drop what is outside the cut, or stop
	clear:      bool,    // Backspace: no cut
	contain:    bool,    // I: whole splats only
	export:     bool,    // X: write the cut to <source>_cut.ply
	top_steps:    int,   // Up / Down: the cut's top, a quarter metre a step
	bottom_steps: int,   // with Shift: its bottom
	resized:  bool,
	reset:    bool,
	grid:     bool, // G toggles it
	cycle:    bool, // P: next draw mode
	crisp:    bool, // C toggles it
	tour:     bool, // T: the tour on or off
}
input := Input{grid = true}

// The key, scroll and resize callbacks, into `input`.
install_input :: proc(window: glfw.WindowHandle) {
	glfw.SetFramebufferSizeCallback(window, proc "c" (w: glfw.WindowHandle, width, height: i32) {input.resized = true})
	glfw.SetScrollCallback(window, proc "c" (w: glfw.WindowHandle, dx, dy: f64) {
		input.scroll_x += f32(dx)
		input.scroll_y += f32(dy)
	})
	glfw.SetKeyCallback(window, proc "c" (w: glfw.WindowHandle, key, scancode, action, mods: i32) {
		// the cut's heights follow a held arrow
		if (key == glfw.KEY_UP || key == glfw.KEY_DOWN) && (action == glfw.PRESS || action == glfw.REPEAT) {
			step := 1 if key == glfw.KEY_UP else -1
			if mods & glfw.MOD_SHIFT != 0 do input.bottom_steps += step
			else do input.top_steps += step
			return
		}
		if action != glfw.PRESS do return
		switch key {
		case glfw.KEY_ESCAPE, glfw.KEY_Q:
			glfw.SetWindowShouldClose(w, true)
		case glfw.KEY_R:
			input.reset = true
		case glfw.KEY_G:
			input.grid = !input.grid
		case glfw.KEY_P:
			input.cycle = true
		case glfw.KEY_C:
			input.crisp = !input.crisp
		case glfw.KEY_V:
			input.switch_camera = true
		case glfw.KEY_T:
			input.tour = true
		case glfw.KEY_B:
			input.select = true
		case glfw.KEY_O:
			input.shape = true
		case glfw.KEY_ENTER, glfw.KEY_KP_ENTER:
			input.apply = true
		case glfw.KEY_BACKSPACE, glfw.KEY_DELETE:
			input.clear = true
		case glfw.KEY_I:
			input.contain = true
		case glfw.KEY_X:
			input.export = true
		case glfw.KEY_LEFT:
			input.turn_steps -= 1
		case glfw.KEY_RIGHT:
			input.turn_steps += 1
		}
	})
}

// The passes the viewer draws with, made once a cloud is on the GPU; the
// grid is made first, with the device.
Viewer :: struct {
	scene:         render.Grid,
	splats:        render.Splats,
	project:       render.Project,
	sorter:        render.Sort,
	draw:          render.Draw,
	depth:         render.Depth,
	art:           render.Art_Target,
	upscale:       render.Upscale,
	tiles:         render.Tiles, // made at the first frame's size (tiles_ensure)
	timer:         render.Gpu_Timer,
	want_variants: bit_set[render.Raster_Variant], // the raster variants to compile
	want_stats:    bool,                           // and their counting builds
}

// The game camera's art target in pixels: art pixels times the supersampling.
viewer_art_px :: proc(opts: Options) -> [2]f32 {
	return {f32(opts.art.x * opts.ss), f32(opts.art.y * opts.ss)}
}

viewer_init :: proc(g: ^gpu.Device, vw: ^Viewer, cloud: []cpu.Packed_Splat, opts: Options) -> bool {
	if len(cloud) > 0 {
		splats_ok: bool
		vw.splats, splats_ok = render.splats_init(g, cloud, vw.scene.uniforms)
		if !splats_ok do return false
	}
	if vw.splats.count > 0 {
		project_ok: bool
		vw.project, project_ok = render.project_init(g, &vw.splats)
		if !project_ok do return false
	}
	if vw.project.pipeline != nil && !opts.no_sort {
		sort_ok: bool
		vw.sorter, sort_ok = render.sort_init(g, "depth sort", vw.project.count, vw.project.keys, vw.project.values, vw.project.args, cpu.DEPTH_KEY_BITS)
		if !sort_ok do return false
	}
	if vw.project.pipeline != nil {
		draw_ok: bool
		vw.draw, draw_ok = render.draw_init(g, &vw.project)
		if !draw_ok do return false
	}
	upscale_ok: bool
	vw.upscale, upscale_ok = render.upscale_init(g)
	if !upscale_ok do return false
	// the raster variants to compile: all of them to check or sweep them
	vw.want_variants = {opts.raster}
	if opts.check & {.Tiles, .Train} != {} || opts.sweep > 0 do vw.want_variants = ~bit_set[render.Raster_Variant]{}
	// the counting build of each of them: to check it, or to count with it
	vw.want_stats = opts.check & {.Tiles, .Train} != {} || opts.stats
	input.crisp = opts.crisp
	// with a cloud the grid starts hidden: in tiles mode it is drawn over the image
	input.grid = vw.splats.count == 0
	render.timer_init(g, &vw.timer)
	return true
}

// In the reverse of the order made, as the defers in main once did.
viewer_destroy :: proc(vw: ^Viewer) {
	render.timer_destroy(&vw.timer)
	render.tiles_destroy(&vw.tiles)
	render.upscale_destroy(&vw.upscale)
	render.art_destroy(&vw.art)
	render.depth_destroy(&vw.depth)
	render.draw_destroy(&vw.draw)
	render.sort_destroy(&vw.sorter)
	render.project_destroy(&vw.project)
	render.splats_destroy(&vw.splats)
	render.grid_destroy(&vw.scene)
}

// The size the surface renders at. sandtable is raylib on OpenGL without
// HIGHDPI, so a 1280 x 720 window there is 1280 x 720 pixels, scaled up by the
// compositor on a Retina screen. GLFW's COCOA_RETINA_FRAMEBUFFER hint cannot
// give the same here: it only applies to OpenGL views, and GetFramebufferSize
// reports the backing pixels (2560 x 1440) whatever it says. With Metal the
// drawable is the size the surface is configured to, and Core Animation
// stretches it over the window, so configuring it at the window's size in
// points gives raylib's behaviour. Resizes and moves to another display both
// arrive through the framebuffer-size callback and come back here.
surface_size :: proc(window: glfw.WindowHandle, hidpi: bool) -> (w, h: i32) {
	if hidpi do return glfw.GetFramebufferSize(window)
	return glfw.GetWindowSize(window)
}

Skipped :: struct {
	occluded:     int, // the window was hidden, minimised or fully covered
	reconfigured: int, // the surface was out of date (resize, display change)
}

Frame_Result :: enum {
	Presented,
	Occluded,
	Reconfigured,
}

// What a frame draws and how.
Frame :: struct {
	mode:      Draw_Mode,
	crisp:     bool,
	view_proj: cpu.Mat4,
	game:      bool, // into the art target, then scaled up over the window
	resort:    bool, // game camera: project and sort; otherwise reproject the cached splats
}

render_frame :: proc(g: ^gpu.Device, vw: ^Viewer, f: Frame, window: glfw.WindowHandle, hidpi: bool) -> Frame_Result {
	scene, splats, project, sorter, tiles := &vw.scene, &vw.splats, &vw.project, &vw.sorter, &vw.tiles
	draw, depth, art, upscale, timer := &vw.draw, &vw.depth, &vw.art, &vw.upscale, &vw.timer
	mode, crisp := f.mode, f.crisp
	st := wgpu.SurfaceGetCurrentTexture(g.surface)
	switch st.status {
	case .SuccessOptimal, .SuccessSuboptimal:
	case .Timeout, .Outdated, .Lost:
		// The surface changed under us (resize, display switch): reconfigure,
		// skip this frame.
		if st.texture != nil do wgpu.TextureRelease(st.texture)
		gpu.resize(g, surface_size(window, hidpi))
		return .Reconfigured
	case .Occluded:
		return .Occluded
	case .Error:
		fmt.panicf("wgpu: could not get the surface texture: %v", st.status)
	}
	defer wgpu.TextureRelease(st.texture)

	target := wgpu.TextureCreateView(st.texture, nil)
	defer wgpu.TextureViewRelease(target)

	vp := f.view_proj
	wgpu.QueueWriteBuffer(g.queue, scene.uniforms, 0, &vp, size_of(vp))

	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	defer wgpu.CommandEncoderRelease(enc)

	project_all := !f.game || f.resort
	if project.pipeline != nil {
		if project_all do render.project_encode(project, enc, timer)
		else do render.reproject_encode(project, enc, timer)
	}
	// back to front for the blend; points draw every splat and need no order
	if project_all && sorter.scatter != nil && (mode == .Gaussians || mode == .Tiles) do render.sort_encode(sorter, enc, timer)
	if mode == .Tiles && tiles.raster != nil do render.tiles_encode(tiles, enc, timer)

	// the orbit camera draws on the surface; the game camera into the art
	// target, which a second pass lays over the window
	color_view, depth_view := target, depth.view
	if f.game do color_view, depth_view = art.color_view, art.depth.view
	bg := render.BACKGROUND
	pass := wgpu.CommandEncoderBeginRenderPass(enc, &{
		timestampWrites = render.timer_writes(timer, .Draw),
		depthStencilAttachment = &wgpu.RenderPassDepthStencilAttachment{
			view = depth_view,
			depthLoadOp = .Clear,
			depthStoreOp = .Discard,
			depthClearValue = 1,
		},
		colorAttachmentCount = 1,
		colorAttachments = &wgpu.RenderPassColorAttachment{
			view       = color_view,
			loadOp     = .Clear,
			storeOp    = .Store,
			depthSlice = wgpu.DEPTH_SLICE_UNDEFINED,
			clearValue = {f64(bg.r) / 255, f64(bg.g) / 255, f64(bg.b) / 255, 1},
		},
	})
	// the tiles' image first, then the grid over it
	if mode == .Tiles && tiles.blit != nil do render.tiles_blit(tiles, pass)
	if input.grid do render.grid_draw(scene, pass)
	switch mode {
	case .Tiles:
	case .Gaussians: render.draw_encode(draw, pass, crisp)
	case .Points:    render.splats_draw(splats, pass)
	case .None:
	}
	wgpu.RenderPassEncoderEnd(pass)
	wgpu.RenderPassEncoderRelease(pass)
	if f.game {
		up := wgpu.CommandEncoderBeginRenderPass(enc, &{
			colorAttachmentCount = 1,
			colorAttachments = &wgpu.RenderPassColorAttachment{
				view       = target,
				loadOp     = .Clear,
				storeOp    = .Store,
				depthSlice = wgpu.DEPTH_SLICE_UNDEFINED,
				clearValue = {f64(bg.r) / 255, f64(bg.g) / 255, f64(bg.b) / 255, 1},
			},
		})
		render.upscale_draw(upscale, up)
		wgpu.RenderPassEncoderEnd(up)
		wgpu.RenderPassEncoderRelease(up)
	}
	render.timer_encode(timer, enc, project.args, tiles.pair_args if mode == .Tiles else nil)

	cmd := wgpu.CommandEncoderFinish(enc, nil)
	defer wgpu.CommandBufferRelease(cmd)
	wgpu.QueueSubmit(g.queue, {cmd})
	render.timer_after_submit(timer)
	wgpu.SurfacePresent(g.surface)
	return .Presented
}
