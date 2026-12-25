package imgui_ui

// The look, Splatterhorn's (its site's colours and typefaces): deep indigo to
// work in, coral for the one thing that goes on, a serif for what is read
// from afar. The typefaces and icons are built in, so the window looks the
// same everywhere; their licences are beside them in fonts/.

import "core:os"

import im "lib"

INDIGO :: 0x211E5C
NIGHT :: 0x15133F  // under it: tracks, fields
PANEL :: 0x1B194C  // over the scene
RAISED :: 0x2D2A72 // what can be pressed
HOVER :: 0x3A3691
VIOLET :: 0x544CBA // what is chosen
LILAC :: 0xD0CCF5  // words that explain
MUTED :: 0xA5A0DE  // words that may be skipped
APRICOT :: 0xFFC397
CORAL :: 0xFF8A66
CORAL_HOVER :: 0xFFA283
WHITE :: 0xFFFFFF

Icon :: enum rune {
	Arrow_Right    = 0xe049,
	Box            = 0xe061,
	Check          = 0xe06c,
	Circle         = 0xe076,
	Circle_Dot     = 0xe345,
	Clock          = 0xe087,
	Cloud_Fog      = 0xe214,
	Cloud_Sun      = 0xe216,
	Copy           = 0xe09e,
	Crop           = 0xe0ab,
	Crosshair      = 0xe0ac,
	Download       = 0xe0b2,
	Eraser         = 0xe28f,
	Eye            = 0xe0ba,
	File_Text      = 0xe0cc,
	Film           = 0xe0d0,
	Focus          = 0xe29e,
	Folder_Open    = 0xe247,
	Gauge          = 0xe1bf,
	Grid           = 0xe0e9,
	House          = 0xe0f5,
	Images         = 0xe5c4,
	Layers         = 0xe529,
	Map            = 0xe110,
	Mountain       = 0xe231,
	Orbit          = 0xe3e7,
	Pause          = 0xe12e,
	Play           = 0xe13c,
	Plus           = 0xe13d,
	Rotate_3D      = 0xe2ea,
	Rotate_Ccw     = 0xe148,
	Scan_Eye       = 0xe536,
	Search         = 0xe151,
	Sparkles       = 0xe412,
	Square         = 0xe167,
	Sun            = 0xe178,
	Terminal       = 0xe181,
	Trash          = 0xe18e,
	Triangle       = 0xe192,
	Triangle_Alert = 0xe193,
	Undo           = 0xe2a1,
	Waypoints      = 0xe542,
	X              = 0xe1b2,
}

@(private) body: ^im.Font    // Figtree
@(private) strong: ^im.Font  // Figtree, semibold
@(private) display: ^im.Font // Marcellus
@(private) icons: ^im.Font   // Lucide, only those above

@(private = "file") FIGTREE := #load("fonts/Figtree-Regular.ttf")
@(private = "file") FIGTREE_SEMIBOLD := #load("fonts/Figtree-SemiBold.ttf")
@(private = "file") MARCELLUS := #load("fonts/Marcellus-Regular.ttf")
@(private = "file") LUCIDE := #load("fonts/Icons.ttf")

@(private)
TEXT_SIZE :: 17

// Rasterised as they are used (ImGui 1.92). Folders may be named in any
// writing: what Figtree has not, the system's own font fills in.
@(private)
add_fonts :: proc(atlas: ^im.FontAtlas) {
	im.GetStyle().FontSizeBase = TEXT_SIZE
	system: cstring
	for path in ([]cstring{
		"/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
		"/System/Library/Fonts/SFNS.ttf",
		"/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
		"/usr/share/fonts/noto/NotoSans-Regular.ttf",
		"/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
		"C:/Windows/Fonts/segoeui.ttf",
	}) {
		if !os.exists(string(path)) do continue
		system = path
		break
	}
	add :: proc(atlas: ^im.FontAtlas, data: []u8, merge: cstring) -> ^im.Font {
		c := im.FontConfig{RasterizerMultiply = 1, RasterizerDensity = 1, GlyphMaxAdvanceX = max(f32), ExtraSizeScale = 1}
		f := im.FontAtlas_AddFontFromMemoryTTF(atlas, raw_data(data), i32(len(data)), TEXT_SIZE, &c) // ours stays where it is
		if merge != nil {
			c.MergeMode, c.FontDataOwnedByAtlas = true, true
			im.FontAtlas_AddFontFromFileTTF(atlas, merge, TEXT_SIZE, &c)
		}
		return f
	}
	body = add(atlas, FIGTREE, system)
	strong = add(atlas, FIGTREE_SEMIBOLD, system)
	display = add(atlas, MARCELLUS, system)
	icons = add(atlas, LUCIDE, nil)
}

// A colour for a draw list, as faded as what is drawn now (BeginDisabled).
@(private)
col :: proc(rgb: u32, alpha: f32 = 1) -> u32 {
	a := u32(clamp(alpha * im.GetStyle().Alpha, 0, 1) * 255 + 0.5)
	return a << 24 | (rgb & 0xFF) << 16 | rgb & 0xFF00 | rgb >> 16 & 0xFF
}

@(private)
mix :: proc(a, b: u32, t: f32) -> u32 {
	out: u32
	for s in ([]u32{0, 8, 16}) {
		x, y := f32(a >> s & 255), f32(b >> s & 255)
		out |= u32(x + (y - x) * clamp(t, 0, 1) + 0.5) << s
	}
	return out
}

// For the little that ImGui draws itself: panels, text fields, scroll bars.
@(private)
look :: proc(s: ^im.Style) {
	im.StyleColorsDark(s)
	s.WindowPadding, s.FramePadding = {18, 18}, {0, 6}
	s.ItemSpacing, s.ItemInnerSpacing = {0, 0}, {8, 6}
	s.WindowRounding, s.ChildRounding, s.FrameRounding, s.PopupRounding = 16, 12, 10, 14
	s.ScrollbarRounding, s.ScrollbarSize = 6, 8
	s.WindowBorderSize, s.ChildBorderSize = 1, 0
	s.WindowMinSize = {8, 8}
	s.DisabledAlpha = 0.42
	// round corners stay round when large
	s.CircleTessellationMaxError, s.CurveTessellationTol = 0.12, 0.6
	set :: proc(s: ^im.Style, which: im.Col, rgb: u32, alpha: f32 = 1) {
		s.Colors[int(which)] = {f32(rgb >> 16 & 255) / 255, f32(rgb >> 8 & 255) / 255, f32(rgb & 255) / 255, alpha}
	}
	set(s, .Text, WHITE)
	set(s, .TextDisabled, MUTED)
	set(s, .WindowBg, PANEL, 0.97)
	set(s, .ChildBg, NIGHT, 0)
	set(s, .PopupBg, PANEL, 1)
	set(s, .Border, HOVER, 0.55)
	set(s, .FrameBg, NIGHT, 0)
	set(s, .FrameBgHovered, NIGHT, 0)
	set(s, .FrameBgActive, NIGHT, 0)
	set(s, .TextSelectedBg, VIOLET)
	set(s, .ScrollbarBg, NIGHT, 0)
	set(s, .ScrollbarGrab, VIOLET, 0.7)
	set(s, .ScrollbarGrabHovered, VIOLET)
	set(s, .ScrollbarGrabActive, CORAL)
	set(s, .InputTextCursor, CORAL)
	set(s, .NavCursor, CORAL, 0)
}
