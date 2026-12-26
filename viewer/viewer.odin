package viewer

// The viewer: the window's input, the passes a frame runs, and the frame
// itself. The loop that drives them is loop.odin; cut_editor.odin draws a cut
// with the mouse, report.odin says how fast a run was. The program loads the
// splats and makes the window and device: install_input, init, run, destroy.

import "base:runtime"
import "core:fmt"
import "core:time"

import "vendor:glfw"
import "vendor:wgpu"

import "../cpu"
import ow "../../owgpu/draw"
import "../../owgpu/gpu"
import "../render"

// How often the window title's readout refreshes, and how long the start is
// left out of the exit summary (shader compiles, first surface acquire).
READOUT_EVERY :: 500 * time.Millisecond
WARM_UP :: time.Second

// What the render pass draws of the splats. Comparing frame times between
// the modes measures the draw when the GPU's own render-pass timestamps
// cannot be trusted (see render/project.odin, on_timer_mapped).
Draw_Mode :: enum {
	Tiles,     // the compute tile rasteriser (render/tiles.odin), soft only
	Gaussians, // the hardware draw: one quad per visible splat
	Points,    // one point per splat, all of them (the step 2 stand-in)
	None,      // project only
	Mesh,      // the triangles of --mesh, by the GPU's rasteriser (render/mesh.odin): no splat pass runs
}

Camera_Kind :: enum {
	Orbit, // sandtable's free camera, perspective, at the window's size
	Game,  // sandtable's game camera, orthographic, at the art target's size
}

// What to show and how; the program's own flags embed it. path, cut, crop and
// keep are what was loaded, for the title, the outline and X's export.
Options :: struct {
	hidpi:         bool,
	gui:           bool, // the interface (app.odin): built in, and not switched off
	seconds:       f64, // > 0: quit after this long and print the summary
	path:          string, // the .ply; none: the grid alone
	mesh:          string, // --mesh, or a .glb for the path: triangles, beside the splats or alone
	mesh_samples:  int,    // --mesh-samples: a pixel
	draw:          Draw_Mode,
	crisp:         bool,
	no_sort:       bool,   // draw in the project pass's order, to measure the sort
	camera:        Camera_Kind,
	art:           [2]i32, // the game camera's art target, art pixels
	ss:            i32,    // and its supersampling
	view:          Maybe(render.Stored_View), // a sandtable level's "view"
	turn:          f32,    // game camera: degrees a second it turns by itself
	tour:          bool,   // --tour: the orbit camera flies round the cut by itself (cpu/tour.odin)
	tour_lap:      f32,    // --tour-lap: seconds a lap
	tour_radius:   f32,    // --tour-radius: metres from the middle; 0: from the cut or the bounds
	cut:           cpu.Cut,  // --cut: a rectangle or ellipse on the ground to keep (B draws one)
	crop:          [][2]f32, // footprint (x, z) to keep, at least 3 points; nil: all
	clean:         cpu.Clean, // --min-opacity, --max-size: the floaters dropped
	keep:          f32,      // share of the most important splats kept, 0 < keep <= 1
	raster:        render.Raster_Variant, // the tile raster's batch and sub-tiles
	bin:           render.Bin_Variant,    // where binning gets each splat's tiles
	sweep:         f64,            // > 0: time every raster variant and binning for this long each, then quit
	no_sh:         bool,           // --no-sh: base colour only, as sandtable
	stats:         bool,           // count what the raster did in the last frame (tiles_count)
	sky_looked:    bool,           // the photos were searched for it
	floating:      []u32,          // --sky: the splats loaded that float before open sky (train/sky.odin), lit up at start
	photos:        string,         // --photos: the folder of the videos, for W (spot.odin)
	film:          string,         // --film: camera views to go on with (film.odin)
	video:         string,         // --video: the film written there, then quit
	video_size:    [2]int,         // --video-size; 0: the film's own
	video_fps:     int,            // --video-fps; 0: the film's own
	steady_fps:    f32,            // --steady-fps: with the interface, detail gives way to this while something moves; 0: never
	check_tiles:   bool,           // --check compares the tile raster: compile every variant and its counting build
}

// What the viewer needs to know of the splats loaded, beside the splats.
Scene :: struct {
	info:            cpu.Load_Info,
	ground_y:        f32,    // the ground plane the cut is drawn on: the 5th percentile of height
	default_heights: [2]f32, // a new cut's bottom and top
	sh:              []cpu.Splat_Sh, // the splats' view-dependent colour, or nil; freed once on the GPU
	sh_degree:       int,
	mesh:            cpu.Mesh_File, // freed once on the GPU
	is_ply:          bool,   // a .ply, whose records an export copies; false: a .spz or COLMAP's points
}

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
	mesh:     bool, // M: the mesh, or back to the splats
	show:     Maybe(Draw_Mode), // the interface: this
	crisp:    bool, // C toggles it
	tour:     bool, // T: the tour on or off
	sh:       bool, // H: the view-dependent colour on or off
	erase:    bool, // E: click to remove, on or off
	sky:      bool, // S: what floats before open sky, selected (--sky)
	spot:     bool, // W: which photos show a spot, on or off
	undo:     bool, // Cmd+Z, Ctrl+Z: its last deletion back
	escape:   bool, // Esc: clears its selection, leaves it, else quits
	click:    Maybe(Click), // the left button, down and up on one spot of the scene
	pressed:  bool,   // it is down, since
	press_at: [2]f32, // here
	dragged:  bool,   // and the mouse has moved: no click any more
}
input := Input{grid = true}

Click :: struct {
	at:         [2]f32, // points
	shift, alt: bool,
}

// The key, scroll and resize callbacks, into `input`.
install_input :: proc(window: glfw.WindowHandle) {
	glfw.SetFramebufferSizeCallback(window, proc "c" (w: glfw.WindowHandle, width, height: i32) {input.resized = true})
	glfw.SetMouseButtonCallback(window, proc "c" (w: glfw.WindowHandle, button, action, mods: i32) {
		context = runtime.default_context()
		x, y := glfw.GetCursorPos(w)
		at := [2]f32{f32(x), f32(y)}
		app_mouse_button(int(button), action == glfw.PRESS, at)
		// from the events: a tap on a trackpad can be shorter than a frame
		if button != glfw.MOUSE_BUTTON_LEFT do return
		if action == glfw.PRESS {
			input.pressed, input.dragged, input.press_at = !app_has_mouse(), false, at
		} else {
			input_moved(at)
			if input.pressed && !input.dragged do input.click = Click{input.press_at, mods & glfw.MOD_SHIFT != 0, mods & glfw.MOD_ALT != 0}
			input.pressed = false
		}
	})
	glfw.SetScrollCallback(window, proc "c" (w: glfw.WindowHandle, dx, dy: f64) {
		context = runtime.default_context()
		app_scroll(f32(dx), f32(dy))
		if app_has_mouse() do return
		input.scroll_x += f32(dx)
		input.scroll_y += f32(dy)
	})
	glfw.SetCharCallback(window, proc "c" (w: glfw.WindowHandle, c: rune) {
		context = runtime.default_context()
		app_character(c)
	})
	glfw.SetKeyCallback(window, proc "c" (w: glfw.WindowHandle, key, scancode, action, mods: i32) {
		context = runtime.default_context()
		if app_key(key, scancode, action, mods) do return
		// the cut's heights follow a held arrow
		if (key == glfw.KEY_UP || key == glfw.KEY_DOWN) && (action == glfw.PRESS || action == glfw.REPEAT) {
			step := 1 if key == glfw.KEY_UP else -1
			if mods & glfw.MOD_SHIFT != 0 do input.bottom_steps += step
			else do input.top_steps += step
			return
		}
		if action != glfw.PRESS do return
		if mods & (glfw.MOD_SUPER | glfw.MOD_CONTROL) != 0 {
			// by what is printed on the key: a German Z is where the American Y is
			name := glfw.GetKeyName(key, scancode)
			if name == "z" || name == "" && key == glfw.KEY_Z do input.undo = true
			return
		}
		switch key {
		case glfw.KEY_ESCAPE:
			input.escape = true
		case glfw.KEY_E:
			input.erase = true
		case glfw.KEY_S:
			input.sky = true
		case glfw.KEY_W:
			input.spot = true
		case glfw.KEY_Q:
			// a slip of the finger does not stop hours of work: that has a button
			if !app.making.running do glfw.SetWindowShouldClose(w, true)
		case glfw.KEY_F1:
			app.hidden = !app.hidden
		case glfw.KEY_R:
			input.reset = true
		case glfw.KEY_G:
			input.grid = !input.grid
		case glfw.KEY_P:
			input.cycle = true
		case glfw.KEY_M:
			input.mesh = true
		case glfw.KEY_C:
			input.crisp = !input.crisp
		case glfw.KEY_V:
			input.switch_camera = true
		case glfw.KEY_T:
			input.tour = true
		case glfw.KEY_H:
			input.sh = true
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

// The mouse is here now: past CLICK_SLOP from where the button went down it is a drag.
input_moved :: proc(at: [2]f32) {
	d := at - input.press_at
	if input.pressed && max(abs(d.x), abs(d.y)) > CLICK_SLOP do input.dragged = true
}

// The passes the viewer draws with, made once a cloud is on the GPU; the
// grid is made first, with the device.
Viewer :: struct {
	scene:         render.Grid,
	splats:        render.Splats,
	mesh:          render.Mesh,
	project:       render.Project,
	sorter:        render.Sort,
	draw:          render.Draw,
	depth:         render.Depth,
	art:           render.Art_Target,
	points:        render.Art_Target, // the orbit camera's picture when the surface is sharper than it (run)
	upscale:       render.Upscale,
	tiles:         render.Tiles, // made at the first frame's size (tiles_ensure)
	timer:         render.Gpu_Timer,
	want_variants: bit_set[render.Raster_Variant], // the raster variants to compile
	want_stats:    bool,                           // and their counting builds
	grid_step:     f32,                            // metres from line to line
}

// The game camera's art target in pixels: art pixels times the supersampling.
art_px_of :: proc(opts: Options) -> [2]f32 {
	return {f32(opts.art.x * opts.ss), f32(opts.art.y * opts.ss)}
}

init :: proc(g: ^gpu.Device, vw: ^Viewer, cloud: []cpu.Packed_Splat, scene: Scene, opts: Options) -> bool {
	if len(cloud) > 0 {
		splats_ok: bool
		vw.splats, splats_ok = render.splats_init(g, cloud, vw.scene.uniforms, scene.sh, scene.sh_degree)
		if !splats_ok do return false
	}
	mesh_ok: bool
	vw.mesh, mesh_ok = render.mesh_init(g, scene.mesh.verts, scene.mesh.index, vw.scene.uniforms, u32(opts.mesh_samples))
	if !mesh_ok do return false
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
	if opts.check_tiles || opts.sweep > 0 do vw.want_variants = ~bit_set[render.Raster_Variant]{}
	// the counting build of each of them: to check it, or to count with it
	vw.want_stats = opts.check_tiles || opts.stats
	input.crisp = opts.crisp
	// with a cloud the grid starts hidden: in tiles mode it is drawn over the image
	input.grid = vw.splats.count == 0 && vw.mesh.tris == 0
	vw.grid_step = 1
	if vw.splats.count > 0 || vw.mesh.tris > 0 do vw.grid_step = render.grid_place(g, &vw.scene, scene.info.center, scene.info.extent, scene.ground_y)
	render.timer_init(g, &vw.timer)
	return true
}

// In the reverse of the order made, as the defers in main once did.
destroy :: proc(vw: ^Viewer) {
	render.timer_destroy(&vw.timer)
	render.tiles_destroy(&vw.tiles)
	render.upscale_destroy(&vw.upscale)
	render.art_destroy(&vw.points)
	render.art_destroy(&vw.art)
	render.depth_destroy(&vw.depth)
	render.draw_destroy(&vw.draw)
	render.sort_destroy(&vw.sorter)
	render.project_destroy(&vw.project)
	render.mesh_destroy(&vw.mesh)
	render.splats_destroy(&vw.splats)
	render.grid_destroy(&vw.scene)
}

// The size the surface renders at: one pixel a point unless --hidpi, so a 1280 x
// 720 window is 1280 x 720 pixels, scaled up by the compositor on a Retina screen.
// GLFW's COCOA_RETINA_FRAMEBUFFER hint cannot give that: it only applies to OpenGL views, and GetFramebufferSize
// reports the backing pixels (2560 x 1440) whatever it says. With Metal the
// drawable is the size the surface is configured to, and Core Animation
// stretches it over the window, so configuring it at the window's size in
// points does. Resizes and moves to another display both
// arrive through the framebuffer-size callback and come back here.
//
// With the interface (opts.gui) the surface is the framebuffer's size, or its
// text would be blurred; the splats are still drawn at the window's, one
// pixel a point, and scaled up here instead (vw.points).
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
	scaled:    bool, // the orbit camera into vw.points, then the same
	points:    [2]f32, // the window's size, for the interface
	resort:    bool, // game camera: project and sort; otherwise reproject the cached splats
	apart:     bool, // the picture is there already (a film's frame, or nothing has changed) & only laid over the window
	view:      [2]u32, // pixels drawn, from the target's corner; 0: all of it
}

// Points the passes at what `cam` sees, its screen's size included. false: the
// tiles cannot be had at that size. room: the tiles are kept for that many
// pixels, of which the camera's screen is a part.
look_through :: proc(g: ^gpu.Device, vw: ^Viewer, cam: cpu.Project_Camera, mode: Draw_Mode, opts: Options, write_src := false, reset := true, room: [2]u32 = {}) -> bool {
	if vw.project.pipeline != nil do render.project_set_camera(g, &vw.project, cam, write_src = write_src, reset = reset)
	if vw.draw.soft != nil do render.draw_set_frame(g, &vw.draw, cam.screen)
	if mode == .Tiles && vw.sorter.scatter != nil {
		if !render.tiles_ensure(g, &vw.tiles, &vw.project, vw.sorter.out_vals, room.x if room.x > 0 else u32(cam.screen.x), room.y if room.y > 0 else u32(cam.screen.y), vw.want_variants, vw.want_stats) do return false
		render.tiles_view(g, &vw.tiles, u32(cam.screen.x), u32(cam.screen.y))
		render.tiles_choose(&vw.tiles, opts.raster, opts.bin)
	}
	return true
}

// The scene into color_view, w x h: the splats' passes, then what is drawn of
// them, & the grid. timer nil: not timed.
encode_scene :: proc(g: ^gpu.Device, vw: ^Viewer, enc: wgpu.CommandEncoder, f: Frame, color_view, depth_view: wgpu.TextureView, w, h: u32, timer: ^render.Gpu_Timer) {
	scene, splats, project, sorter, tiles, draw := &vw.scene, &vw.splats, &vw.project, &vw.sorter, &vw.tiles, &vw.draw
	mode, crisp := f.mode, f.crisp
	vp := f.view_proj
	wgpu.QueueWriteBuffer(g.queue, scene.uniforms, 0, &vp, size_of(vp))

	project_all := !f.game || f.resort
	if project.pipeline != nil && mode != .Mesh {
		if project_all do render.project_encode(project, enc, timer)
		else do render.reproject_encode(project, enc, timer)
	}
	// back to front for the blend; points draw every splat and need no order
	if project_all && sorter.scatter != nil && (mode == .Gaussians || mode == .Tiles) do render.sort_encode(sorter, enc, timer)
	if mode == .Tiles && tiles.raster != nil do render.tiles_encode(tiles, enc, timer)

	if mode == .Mesh do render.mesh_encode(g, &vw.mesh, enc, color_view, w, h, timer)
	bg := render.BACKGROUND
	pass := wgpu.CommandEncoderBeginRenderPass(enc, &{
		timestampWrites = render.timer_writes(timer, .Draw) if mode != .Mesh else nil,
		depthStencilAttachment = &wgpu.RenderPassDepthStencilAttachment{
			view = depth_view,
			depthLoadOp = .Clear,
			depthStoreOp = .Discard,
			depthClearValue = 1,
		},
		colorAttachmentCount = 1,
		colorAttachments = &wgpu.RenderPassColorAttachment{
			view       = color_view,
			loadOp     = .Clear if mode != .Mesh else .Load, // the grid over the mesh
			storeOp    = .Store,
			depthSlice = wgpu.DEPTH_SLICE_UNDEFINED,
			clearValue = {f64(bg.r) / 255, f64(bg.g) / 255, f64(bg.b) / 255, 1},
		},
	})
	if f.view.x > 0 do wgpu.RenderPassEncoderSetViewport(pass, 0, 0, f32(f.view.x), f32(f.view.y), 0, 1)
	// the tiles' image first, then the grid over it
	if mode == .Tiles && tiles.blit != nil do render.tiles_blit(tiles, pass)
	if input.grid do render.grid_draw(scene, pass)
	switch mode {
	case .Tiles, .Mesh:
	case .Gaussians: render.draw_encode(draw, pass, crisp)
	case .Points:    render.splats_draw(splats, pass)
	case .None:
	}
	wgpu.RenderPassEncoderEnd(pass)
	wgpu.RenderPassEncoderRelease(pass)
}

render_frame :: proc(g: ^gpu.Device, vw: ^Viewer, f: Frame, window: glfw.WindowHandle, sharp: bool) -> Frame_Result {
	project, tiles := &vw.project, &vw.tiles
	depth, art, upscale, timer := &vw.depth, &vw.art, &vw.upscale, &vw.timer
	mode := f.mode
	st := wgpu.SurfaceGetCurrentTexture(g.surface)
	switch st.status {
	case .SuccessOptimal, .SuccessSuboptimal:
	case .Timeout, .Outdated, .Lost:
		// The surface changed under us (resize, display switch): reconfigure,
		// skip this frame.
		if st.texture != nil do wgpu.TextureRelease(st.texture)
		gpu.resize(g, surface_size(window, sharp))
		return .Reconfigured
	case .Occluded:
		return .Occluded
	case .Error:
		fmt.panicf("wgpu: could not get the surface texture: %v", st.status)
	}
	defer wgpu.TextureRelease(st.texture)

	target := wgpu.TextureCreateView(st.texture, nil)
	defer wgpu.TextureViewRelease(target)

	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	defer wgpu.CommandEncoderRelease(enc)

	// the orbit camera draws on the surface; the game camera into the art
	// target, which a second pass lays over the window, as does the orbit
	// camera on a surface sharper than its picture, & a film being written
	color_view, depth_view := target, depth.view
	w, h := g.config.width, g.config.height
	if f.game do color_view, depth_view, w, h = art.color_view, art.depth.view, art.w, art.h
	else if f.scaled do color_view, depth_view, w, h = vw.points.color_view, vw.points.depth.view, vw.points.w, vw.points.h
	bg := render.BACKGROUND
	if !f.apart do encode_scene(g, vw, enc, f, color_view, depth_view, w, h, timer)
	if f.game || f.scaled || f.apart {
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
	if app.on do ow.mesh_draw(g, &app.mesh, enc, target, g.config.width, g.config.height, f.points)
	render.timer_encode(timer, enc, project.args, tiles.pair_args if mode == .Tiles else nil)

	cmd := wgpu.CommandEncoderFinish(enc, nil)
	defer wgpu.CommandBufferRelease(cmd)
	wgpu.QueueSubmit(g.queue, {cmd})
	render.timer_after_submit(timer)
	wgpu.SurfacePresent(g.surface)
	return .Presented
}
