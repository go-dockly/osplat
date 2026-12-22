package imgui_ui

// Dear ImGui under osplat's window: input in, a ui.View drawn, ui.Actions and
// triangles (render.Mesh) out. With screens.odin, what the window looks like,
// this is all there is of ImGui in osplat: nothing outside ui/imgui imports
// it. Neither of ImGui's own backends is used: the viewer has the window's
// events already, and render/mesh.odin draws.
//
// What the viewer calls (viewer/toolkit.odin), and so what another toolkit
// must have: NAME, init, destroy, mouse_button, scroll, wants_mouse,
// wants_keyboard, frame.

import "core:fmt"
import "core:mem"
import "core:os"

import "../../gpu"
import "../../render"
import "../../ui"
import im "lib"

NAME :: "Dear ImGui " + im.VERSION

@(private)
ctx: ^im.Context

init :: proc() -> bool {
	if !im.DebugCheckVersionAndDataLayout(im.VERSION, size_of(im.IO), size_of(im.Style), size_of(im.Vec2), size_of(im.Vec4), size_of(im.DrawVert), size_of(im.DrawIdx)) {
		fmt.eprintfln("gui: the library is Dear ImGui %s, the bindings want %s: run ui/imgui/build.sh", im.GetVersion(), im.VERSION)
		return false
	}
	ctx = im.CreateContext()
	io := im.GetIO()
	io.IniFilename = nil // no imgui.ini beside people's files
	io.LogFilename = nil
	io.BackendFlags += {.RendererHasVtxOffset, .RendererHasTextures}
	look(im.GetStyle())
	add_font(io.Fonts)
	return true
}

destroy :: proc(m: ^render.Mesh) {
	if ctx == nil do return
	textures := im.GetPlatformIO().Textures
	for t in textures.Data[:textures.Size] do texture_free(m, t)
	im.DestroyContext(ctx)
	ctx = nil
}

mouse_button :: proc(button: int, down: bool) {
	if button < 5 do im.IO_AddMouseButtonEvent(im.GetIO(), i32(button), down)
}

scroll :: proc(dx, dy: f32) {
	im.IO_AddMouseWheelEvent(im.GetIO(), dx, dy)
}

// The mouse is on a panel, or dragging what began on one.
wants_mouse :: proc() -> bool {
	return im.GetIO().WantCaptureMouse
}

// Someone types. No screen has a text field yet: the first one also needs
// the window's keys and characters handed on (IO_AddKeyEvent,
// IO_AddInputCharacter).
wants_keyboard :: proc() -> bool {
	return im.GetIO().WantTextInput
}

// One frame: the view drawn into the mesh, and what was clicked. mouse and
// size are in points; scale: pixels a point.
frame :: proc(g: ^gpu.Device, m: ^render.Mesh, view: ^ui.View, actions: ^[dynamic]ui.Action, mouse, size, scale: [2]f32, dt: f32) {
	io := im.GetIO()
	io.DisplaySize = {size.x, size.y}
	io.DisplayFramebufferScale = {scale.x, scale.y} // text is rasterised at the screen's own resolution
	io.DeltaTime = max(dt, 1e-4)
	im.IO_AddMousePosEvent(io, mouse.x, mouse.y)
	im.NewFrame()
	screens(view, actions, size)
	im.Render()
	to_mesh(g, m, im.GetDrawData())
}

// ---- ImGui's draw data as a mesh

@(private = "file")
to_mesh :: proc(g: ^gpu.Device, m: ^render.Mesh, d: ^im.DrawData) {
	if d.Textures != nil do for t in d.Textures.Data[:d.Textures.Size] do texture_sync(g, m, t)
	render.mesh_clear(m)
	at := [2]f32{d.DisplayPos.x, d.DisplayPos.y}
	for list in d.CmdLists.Data[:d.CmdLists.Size] {
		base := u32(len(m.vertices))
		for v in list.VtxBuffer.Data[:list.VtxBuffer.Size] {
			append(&m.vertices, render.Mesh_Vertex{{v.pos.x - at.x, v.pos.y - at.y}, {v.uv.x, v.uv.y}, transmute([4]u8)v.col}) // ImGui packs R first in memory
		}
		for &cmd in list.CmdBuffer.Data[:list.CmdBuffer.Size] {
			if cmd.UserCallback != nil do continue // none of ours, and render state is the mesh's own
			first := u32(len(m.indices))
			for i in list.IdxBuffer.Data[cmd.IdxOffset:][:cmd.ElemCount] do append(&m.indices, base + cmd.VtxOffset + u32(i))
			c := cmd.ClipRect
			append(&m.parts, render.Mesh_Part{
				texture = u64(im.DrawCmd_GetTexID(&cmd)), clip = {c.x - at.x, c.y - at.y, c.z - at.x, c.w - at.y}, first = first, count = cmd.ElemCount,
			})
		}
	}
}

// Fonts are rasterised as they are needed (ImGui 1.92): the atlas asks to be
// made, written to in places, and replaced when it grows.
@(private = "file")
texture_sync :: proc(g: ^gpu.Device, m: ^render.Mesh, t: ^im.TextureData) {
	#partial switch t.Status {
	case .WantCreate:
		assert(t.Format == .RGBA32)
		w, h := u32(t.Width), u32(t.Height)
		id := render.mesh_texture(g, m, w, h, mem.byte_slice(t.Pixels, int(w * h * 4)))
		im.TextureData_SetTexID(t, im.TextureID(id))
		im.TextureData_SetStatus(t, .OK)
	case .WantUpdates:
		stride := u32(t.Width) * 4
		all := mem.byte_slice(t.Pixels, int(stride) * int(t.Height))
		for r in t.Updates.Data[:t.Updates.Size] {
			from := int(r.y) * int(stride) + int(r.x) * 4
			render.mesh_texture_write(g, m, u64(t.TexID), u32(r.x), u32(r.y), u32(r.w), u32(r.h), all[from:], stride)
		}
		im.TextureData_SetStatus(t, .OK)
	case .WantDestroy:
		if t.UnusedFrames > 0 do texture_free(m, t)
	}
}

@(private = "file")
texture_free :: proc(m: ^render.Mesh, t: ^im.TextureData) {
	if t.TexID != 0 do render.mesh_texture_free(m, u64(t.TexID))
	im.TextureData_SetTexID(t, 0)
	im.TextureData_SetStatus(t, .Destroyed)
}

// ---- the look

@(private = "file")
FONT_SIZE :: 16

// The system's own interface font where it is known to be, else ImGui's.
@(private = "file")
add_font :: proc(atlas: ^im.FontAtlas) {
	im.GetStyle().FontSizeBase = FONT_SIZE
	for path in ([]cstring{
		"/System/Library/Fonts/SFNS.ttf",
		"/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
		"/usr/share/fonts/noto/NotoSans-Regular.ttf",
		"/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
		"C:/Windows/Fonts/segoeui.ttf",
	}) {
		if os.exists(string(path)) && im.FontAtlas_AddFontFromFileTTF(atlas, path, FONT_SIZE) != nil do return
	}
	im.FontAtlas_AddFontDefaultVector(atlas)
}

@(private = "file")
look :: proc(s: ^im.Style) {
	im.StyleColorsDark(s)
	s.WindowPadding, s.FramePadding = {20, 18}, {14, 8}
	s.ItemSpacing, s.ItemInnerSpacing = {10, 10}, {8, 6}
	s.WindowRounding, s.ChildRounding, s.FrameRounding, s.GrabRounding = 10, 8, 6, 6
	s.ScrollbarRounding, s.ScrollbarSize = 6, 10
	s.WindowBorderSize = 0
	set :: proc(s: ^im.Style, which: im.Col, rgb: u32, alpha: f32 = 1) {
		s.Colors[int(which)] = {f32(rgb >> 16 & 255) / 255, f32(rgb >> 8 & 255) / 255, f32(rgb & 255) / 255, alpha}
	}
	set(s, .Text, 0xE8EAED)
	set(s, .TextDisabled, 0x9AA0AA)
	set(s, .WindowBg, 0x1C1E23, 0.94)
	set(s, .ChildBg, 0x141519, 0.6)
	set(s, .FrameBg, 0x2A2D35)
	set(s, .FrameBgHovered, 0x343842)
	set(s, .FrameBgActive, 0x3D424E)
	set(s, .Button, 0x343842)
	set(s, .ButtonHovered, 0x414755)
	set(s, .ButtonActive, 0x4C5364)
	set(s, .Header, 0x2A2D35)
	set(s, .HeaderHovered, 0x343842)
	set(s, .HeaderActive, 0x3D424E)
	set(s, .Separator, 0x33363F)
	set(s, .CheckMark, 0x8AB4F8)
	set(s, .SliderGrab, 0x5E7FB8)
	set(s, .SliderGrabActive, 0x8AB4F8)
	set(s, .PlotHistogram, 0x5E8FE0) // the progress bar
}

@(private)
ACCENT := [3]im.Vec4{{0.23, 0.42, 0.76, 1}, {0.28, 0.49, 0.86, 1}, {0.20, 0.37, 0.68, 1}} // the one button that goes on: at rest, under the mouse, pressed
@(private)
GOOD := im.Vec4{0.51, 0.79, 0.58, 1}
@(private)
WARN := im.Vec4{0.95, 0.72, 0.40, 1}
