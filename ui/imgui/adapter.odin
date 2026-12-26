package imgui_ui

// Dear ImGui under osplat's window: input in, a ui.View drawn, ui.Actions and
// triangles (draw.Mesh) out. This package is all there is of ImGui in osplat: nothing outside ui/imgui
// imports it. theme.odin is its look, widgets.odin and peak.odin what the
// screens are made of, start.odin, work.odin, scene.odin and palette.odin the
// screens. Neither of ImGui's own backends is used: the viewer has the window's
// events already, and owgpu's draw/mesh.odin draws.
//
// What the viewer calls (viewer/toolkit.odin), and so what another toolkit
// must have: NAME, init, destroy, mouse_button, scroll, key, character,
// wants_mouse, wants_keyboard, cursor, animating, frame.

import "core:fmt"
import "core:mem"

import "../../../owgpu/draw"
import "../../../owgpu/gpu"
import "../../ui"
import im "lib"

NAME :: "Dear ImGui " + im.VERSION

@(private)
ctx: ^im.Context

// clipboard: the window's, for the text fields.
init :: proc(g: ^gpu.Device, m: ^draw.Mesh, clipboard: Clipboard) -> bool {
	if !im.DebugCheckVersionAndDataLayout(im.VERSION, size_of(im.IO), size_of(im.Style), size_of(im.Vec2), size_of(im.Vec4), size_of(im.DrawVert), size_of(im.DrawIdx)) {
		fmt.eprintfln("gui: the library is Dear ImGui %s, the bindings want %s: run ui/imgui/build.sh", im.GetVersion(), im.VERSION)
		return false
	}
	ctx = im.CreateContext()
	io := im.GetIO()
	io.IniFilename = nil // no imgui.ini beside people's files
	io.LogFilename = nil
	io.BackendFlags += {.RendererHasVtxOffset, .RendererHasTextures}
	platform := im.GetPlatformIO()
	platform.PlatformGetClipboardTextFn = proc "c" (_: ^im.Context) -> cstring {return board.get() if board.get != nil else nil}
	platform.PlatformSetClipboardTextFn = proc "c" (_: ^im.Context, text: cstring) {if board.set != nil do board.set(text)}
	board = clipboard
	look(im.GetStyle())
	add_fonts(io.Fonts)
	peak_init(g, m)
	return true
}

Clipboard :: struct {
	get: proc "c" () -> cstring,
	set: proc "c" (text: cstring),
}
@(private = "file")
board: Clipboard

destroy :: proc(m: ^draw.Mesh) {
	if ctx == nil do return
	textures := im.GetPlatformIO().Textures
	for t in textures.Data[:textures.Size] do texture_free(m, t)
	im.DestroyContext(ctx)
	ctx = nil
	peak_destroy()
}

// at: where the mouse was then, points. Said with it, for on a slow frame it
// has moved on since the last one, & a click belongs where it was made.
mouse_button :: proc(button: int, down: bool, at: [2]f32) {
	im.IO_AddMousePosEvent(im.GetIO(), at.x, at.y)
	if button < 5 do im.IO_AddMouseButtonEvent(im.GetIO(), i32(button), down)
}

scroll :: proc(dx, dy: f32) {
	im.IO_AddMouseWheelEvent(im.GetIO(), dx, dy)
}

// The mouse is on a panel, or dragging what began on one.
wants_mouse :: proc() -> bool {
	return im.GetIO().WantCaptureMouse
}

// Someone types: the keys are the field's.
wants_keyboard :: proc() -> bool {
	return im.GetIO().WantTextInput
}

key :: proc(k: ui.Key, down: bool) {
	KEYS := [ui.Key]im.Key{
		.Left = .LeftArrow, .Right = .RightArrow, .Up = .UpArrow, .Down = .DownArrow, .Home = .Home, .End = .End,
		.Backspace = .Backspace, .Delete = .Delete, .Enter = .Enter, .Escape = .Escape, .Tab = .Tab,
		.A = .A, .C = .C, .V = .V, .X = .X, .Z = .Z,
	}
	im.IO_AddKeyEvent(im.GetIO(), KEYS[k], down)
}

modifiers :: proc(ctrl, shift, alt, super: bool) {
	io := im.GetIO()
	// ImGuiMod_Ctrl, _Shift, _Alt, _Super
	for m, i in ([]bool{ctrl, shift, alt, super}) do im.IO_AddKeyEvent(io, im.Key(i32(4096) << u32(i)), m)
}

character :: proc(c: rune) {
	im.IO_AddInputCharacter(im.GetIO(), u32(c))
}

cursor :: proc() -> ui.Cursor {
	#partial switch im.GetMouseCursor() {
	case .Hand:      return .Hand
	case .TextInput: return .Text
	}
	return .Arrow
}

// Something is on its way from one place to another: draw on, without
// waiting for the next event.
animating :: proc() -> bool {
	return moving
}

// ui.Tiles on the GPU.
@(private)
Tiles :: struct {
	serial:  int,
	texture: u64,
}
@(private)
photos, strip: Tiles // ui.Spot's & ui.Film's

@(private = "file")
tiles_sync :: proc(g: ^gpu.Device, m: ^draw.Mesh, have: ^Tiles, t: ui.Tiles) {
	if t.serial == have.serial do return
	if have.texture != 0 do draw.mesh_texture_free(m, have.texture)
	have^ = {serial = t.serial}
	if t.count > 0 do have.texture = draw.mesh_texture(g, m, u32(t.w), u32(t.h), t.pixels)
}

// One frame: the view drawn into the mesh, and what was clicked. mouse and
// size are in points; scale: pixels a point.
frame :: proc(g: ^gpu.Device, m: ^draw.Mesh, view: ^ui.View, actions: ^[dynamic]ui.Action, mouse, size, scale: [2]f32, dt: f32) {
	io := im.GetIO()
	io.DisplaySize = {size.x, size.y}
	io.DisplayFramebufferScale = {scale.x, scale.y} // text is rasterised at the screen's own resolution
	io.DeltaTime = max(dt, 1e-4)
	im.IO_AddMousePosEvent(io, mouse.x, mouse.y)
	tiles_sync(g, m, &photos, view.scene.spot.photos)
	tiles_sync(g, m, &strip, view.scene.film.pictures)
	im.NewFrame()
	moving = false
	screens(view, actions, size)
	im.Render()
	to_mesh(g, m, im.GetDrawData())
}

// ---- ImGui's draw data as a mesh

@(private = "file")
to_mesh :: proc(g: ^gpu.Device, m: ^draw.Mesh, d: ^im.DrawData) {
	if d.Textures != nil do for t in d.Textures.Data[:d.Textures.Size] do texture_sync(g, m, t)
	draw.mesh_clear(m)
	at := [2]f32{d.DisplayPos.x, d.DisplayPos.y}
	for list in d.CmdLists.Data[:d.CmdLists.Size] {
		base := u32(len(m.vertices))
		for v in list.VtxBuffer.Data[:list.VtxBuffer.Size] {
			append(&m.vertices, draw.Mesh_Vertex{{v.pos.x - at.x, v.pos.y - at.y}, {v.uv.x, v.uv.y}, transmute([4]u8)v.col}) // ImGui packs R first in memory
		}
		for &cmd in list.CmdBuffer.Data[:list.CmdBuffer.Size] {
			if cmd.UserCallback != nil do continue // none of ours, and render state is the mesh's own
			first := u32(len(m.indices))
			for i in list.IdxBuffer.Data[cmd.IdxOffset:][:cmd.ElemCount] do append(&m.indices, base + cmd.VtxOffset + u32(i))
			c := cmd.ClipRect
			append(&m.parts, draw.Mesh_Part{
				texture = u64(im.DrawCmd_GetTexID(&cmd)), clip = {c.x - at.x, c.y - at.y, c.z - at.x, c.w - at.y}, first = first, count = cmd.ElemCount,
			})
		}
	}
}

// Fonts are rasterised as they are needed (ImGui 1.92): the atlas asks to be
// made, written to in places, and replaced when it grows.
@(private = "file")
texture_sync :: proc(g: ^gpu.Device, m: ^draw.Mesh, t: ^im.TextureData) {
	#partial switch t.Status {
	case .WantCreate:
		assert(t.Format == .RGBA32)
		w, h := u32(t.Width), u32(t.Height)
		id := draw.mesh_texture(g, m, w, h, mem.byte_slice(t.Pixels, int(w * h * 4)))
		im.TextureData_SetTexID(t, im.TextureID(id))
		im.TextureData_SetStatus(t, .OK)
	case .WantUpdates:
		stride := u32(t.Width) * 4
		all := mem.byte_slice(t.Pixels, int(stride) * int(t.Height))
		for r in t.Updates.Data[:t.Updates.Size] {
			from := int(r.y) * int(stride) + int(r.x) * 4
			draw.mesh_texture_write(g, m, u64(t.TexID), u32(r.x), u32(r.y), u32(r.w), u32(r.h), all[from:], stride)
		}
		im.TextureData_SetStatus(t, .OK)
	case .WantDestroy:
		if t.UnusedFrames > 0 do texture_free(m, t)
	}
}

@(private = "file")
texture_free :: proc(m: ^draw.Mesh, t: ^im.TextureData) {
	if t.TexID != 0 do draw.mesh_texture_free(m, u64(t.TexID))
	im.TextureData_SetTexID(t, 0)
	im.TextureData_SetStatus(t, .Destroyed)
}
