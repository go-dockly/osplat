package viewer

// Which toolkit draws the window's interface: the import below, and nowhere
// else. To replace it (RmlUi, say), write a package beside ui/imgui with
//
//   NAME            what it is, for people
//   init(g, mesh, clipboard) -> ok
//   destroy(mesh)
//   mouse_button(button, down, at), scroll(dx, dy)     the window's events
//   key(key, down), modifiers(...), character(rune)
//   wants_mouse(), wants_keyboard() -> bool        they are not the scene's
//   cursor(), animating()                          what the window is to do
//   frame(g, mesh, view, actions, mouse, size, scale, dt)
//
// frame draws a ui.View into the mesh (owgpu's draw/mesh.odin) and adds the
// ui.Actions a person asked for.
//
// -define:GUI=true builds it in; without, nothing of a toolkit is compiled or
// linked and the viewer is keys and mouse, as before.

import "../../owgpu/draw"
import "../../owgpu/gpu"
import "../ui"
import toolkit "../ui/imgui"

GUI :: #config(GUI, false)
GUI_NAME :: toolkit.NAME

// ---- what the rest of the viewer calls

app_mouse_button :: proc(button: int, down: bool, at: [2]f32) {
	when GUI do if app.on && !app.hidden do toolkit.mouse_button(button, down, at)
}

app_scroll :: proc(dx, dy: f32) {
	when GUI do if app.on && !app.hidden do toolkit.scroll(dx, dy)
}

@(private)
toolkit_init :: proc(g: ^gpu.Device, m: ^draw.Mesh, get: proc "c" () -> cstring, set: proc "c" (text: cstring)) -> bool {
	when GUI do return toolkit.init(g, m, {get, set})
	else do return false
}

@(private)
toolkit_destroy :: proc(m: ^draw.Mesh) {
	when GUI do toolkit.destroy(m)
}

@(private)
toolkit_key :: proc(k: ui.Key, down: bool) {
	when GUI do toolkit.key(k, down)
}

@(private)
toolkit_modifiers :: proc(ctrl, shift, alt, super: bool) {
	when GUI do toolkit.modifiers(ctrl, shift, alt, super)
}

@(private)
toolkit_character :: proc(c: rune) {
	when GUI do toolkit.character(c)
}

@(private)
toolkit_cursor :: proc() -> ui.Cursor {
	when GUI do return toolkit.cursor()
	else do return .Arrow
}

@(private)
toolkit_animating :: proc() -> bool {
	when GUI do return toolkit.animating()
	else do return false
}

@(private)
toolkit_wants_mouse :: proc() -> bool {
	when GUI do return toolkit.wants_mouse()
	else do return false
}

@(private)
toolkit_wants_keyboard :: proc() -> bool {
	when GUI do return toolkit.wants_keyboard()
	else do return false
}

@(private)
toolkit_frame :: proc(g: ^gpu.Device, m: ^draw.Mesh, view: ^ui.View, actions: ^[dynamic]ui.Action, mouse, size, scale: [2]f32, dt: f32) {
	when GUI do toolkit.frame(g, m, view, actions, mouse, size, scale, dt)
}
