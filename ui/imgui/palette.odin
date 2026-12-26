package imgui_ui

// Everything there is, by name: Cmd+K or Ctrl+K, a word or two, Enter. It
// lists what would do something now, and what else a thing is called: "crop"
// finds Trim, "floaters" the haze.

import "core:fmt"

import "../../ui"
import im "lib"

@(private = "file")
typed: [128]u8
@(private = "file")
at: int
@(private = "file")
open: bool

@(private)
palette_closed :: proc() {
	open = false
}

@(private = "file")
icon_of :: proc(a: ui.Action) -> Icon {
	switch q in a {
	case ui.Flip:
		switch ui.Option(q) {
		case .Exposure:   return .Cloud_Sun
		case .Poses:      return .Focus
		case .Sky:        return .Sun
		case .All_Photos: return .Images
		case .Mesh:       return .Triangle
		case .Redo:       return .Rotate_Ccw
		}
	case ui.Set_Tool:
		switch ui.Tool(q) {
		case .Look:     return .Eye
		case .Haze:     return .Cloud_Fog
		case .Remove:   return .Eraser
		case .Trim:     return .Crop
		case .Coverage: return .Scan_Eye
		case .Film:     return .Film
		case .Save:     return .Download
		}
	case ui.Set_Show:
		switch ui.Show(q) {
		case .Splats: return .Mountain
		case .Points: return .Circle_Dot
		case .Mesh:   return .Triangle
		}
	case ui.Use_Move:
		switch ui.Film_Move(q) {
		case .Circle: return .Orbit
		case .Rise:   return .Mountain
		case .Fly_In: return .Arrow_Right
		case .Wander: return .Waypoints
		case .Advance: return .Arrow_Right
		case .Hook:   return .Undo
		case .Pull_Back: return .Focus
		case .Spiral: return .Orbit
		case .Fly_Over: return .Map
		case .Slide:  return .Arrow_Right
		}
	case ui.Command:
		#partial switch q {
		case .Film_Add:                 return .Plus
		case .Film_Play:                return .Play
		case .Film_All:                 return .Waypoints
		case .Film_From:                return .Waypoints
		case .Film_Save:                return .Film
		case .Film_Undo:                return .Undo
		case .Choose_Folder:            return .Folder_Open
		case .Choose_Video:             return .Film
		case .Choose_Splat:             return .Box
		case .Choose_Capture:           return .Layers
		case .Copy_Command:             return .Copy
		case .Make:                     return .Play
		case .Stop:                     return .Square
		case .Look_Meanwhile, .Open_Result: return .Eye
		case .Open_Report:              return .File_Text
		case .Start_Over:               return .House
		case .Tour:                     return .Orbit
		case .Colour:                   return .Sparkles
		case .Camera:                   return .Map
		case .Grid:                     return .Grid
		case .Reset_View:               return .Focus
		case .Erase_Undo:               return .Undo
		case .Find_Sky:                 return .Sun
		}
	case ui.Setup, ui.Set_Keep, ui.Set_More, ui.Open_Recent, ui.Set_Cut_Heights, ui.Set_Haze, ui.Set_Erase, ui.Set_Film, ui.Film_Seek, ui.Film_Choose, ui.Film_Retime, ui.Film_Hint, ui.Film_Pick, ui.Film_Pull, ui.Film_Smooth:
	}
	return .Arrow_Right
}

@(private)
palette :: proc(v: ^ui.View, out: ^Actions, size: [2]f32) {
	fresh := !open
	if fresh {
		open, at = true, 0
		typed = {}
	}
	close := im.IsKeyPressed(.Escape, false)

	// the screen behind it: dark, and a click on it closes
	im.SetNextWindowPos({0, 0})
	im.SetNextWindowSize({size.x, size.y})
	if fresh do im.SetNextWindowFocus()
	im.PushStyleVarVec2(.WindowPadding, {0, 0})
	im.PushStyleVar(.WindowBorderSize, 0)
	if im.Begin("search", nil, (WHOLE - {.NoBringToFrontOnFocus}) + {.NoBackground}) {
		fill({0, 0, size.x, size.y}, NIGHT, 0, 0.72 * ease("dark", 1, 16))
		im.SetCursorScreenPos({0, 0})

		ROW :: 54
		found := ui.search(v^, string(cstring(raw_data(typed[:]))))
		w := min(size.x - 40, 620)
		rows := min(len(found), max(int((size.y * 0.72 - 90) / ROW), 3))
		h := 64 + f32(max(rows, 1)) * ROW + 10
		r := Rect{(size.x - w) / 2, size.y * 0.13, w, h}
		mouse := im.GetMousePos()
		outside := mouse.x < r.x || mouse.x > r.x + r.w || mouse.y < r.y || mouse.y > r.y + r.h
		if im.IsMouseClicked(.Left) && outside do close = true
		fill(r, PANEL, 18)
		frame_line(r, VIOLET, 18)

		if fresh do im.SetKeyboardFocusHere()
		if field({r.x + 8, r.y + 8, r.w - 16, 48}, "what", "What would you like to do?", typed[:], .Search, 19) do at = 0
		if im.IsKeyPressed(.DownArrow) do at += 1
		if im.IsKeyPressed(.UpArrow) do at -= 1
		at = clamp(at, 0, max(len(found) - 1, 0))
		go := im.IsKeyPressed(.Enter, false)

		if len(found) == 0 do text(r.x + 24, r.y + 82, "Nothing by that name. Try another word for it.", body, 16.5, LILAC)
		@(static) first: int
		if fresh do first = 0
		if im.GetIO().MouseWheel != 0 do first -= int(im.GetIO().MouseWheel * 2)
		else if at < first do first = at
		else if at >= first + rows do first = at - rows + 1
		first = clamp(first, 0, max(len(found) - rows, 0))
		if im.GetIO().MouseWheel != 0 do at = clamp(at, first, max(first + rows - 1, first))
		still := im.GetIO().MouseDelta == {} // the list may move under a mouse that does not
		for k in 0 ..< rows {
			i := first + k
			if i >= len(found) do break
			g := found[i]
			c := Rect{r.x + 8, r.y + 64 + f32(k) * ROW, r.w - 16, ROW - 2}
			hh := hit(fmt.tprintf("found %d", k), c)
			if hh.over && !still do at = i
			if i == at do fill(c, VIOLET, 12, 0.75)
			icon(icon_of(g.action), c.x + 26, c.y + c.h / 2, 21, APRICOT if i == at else LILAC)
			name := g.name
			if o, is := g.action.(ui.Flip); is do name = fmt.tprintf("%s: %s", name, "on, switch off" if ui.Option(o) in v.start.setup.on else "off, switch on")
			text(c.x + 54, c.y + (8 if g.what != "" else 17), name, strong, 16.5)
			keys := key_cap(c.x + c.w - 12, c.y + c.h / 2, ui.key_name(g.key, v.mac))
			if g.what != "" do text(c.x + 54, c.y + 29, fit(g.what, body, 14.5, c.w - 80 - keys), body, 14.5, LILAC)
			if hh.clicked || go && i == at {
				append(out, g.action)
				close = true
			}
		}
	}
	im.End()
	im.PopStyleVar(2)
	if close {
		append(out, ui.Command.Palette)
		moving = true
	}
}
