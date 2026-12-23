package imgui_ui

// The three screens (ui.Screen) in Dear ImGui: what to make, how far it is,
// and the splat with its tools. They read the view and add to actions, no
// more; another toolkit replaces this file and adapter.odin.

import "core:fmt"
import "core:strings"

import "../../ui"
import im "lib"

@(private = "file")
Actions :: [dynamic]ui.Action

@(private = "file")
PANEL :: im.WindowFlags{.NoTitleBar, .NoResize, .NoMove, .NoCollapse, .NoSavedSettings, .AlwaysAutoResize}
@(private = "file")
CARD_W :: 460

@(private)
screens :: proc(v: ^ui.View, out: ^Actions, size: [2]f32) {
	switch v.screen {
	case .Start:
		if card("start", size) do start(v, out)
		im.End()
	case .Working:
		if card("work", size) do work(v, out)
		im.End()
	case .Scene:
		im.SetNextWindowPos({16, 16})
		im.SetNextWindowSizeConstraints({270, 0}, {270, max(size.y - 32, 100)})
		if im.Begin("scene", nil, PANEL) do scene(v, out)
		im.End()
	}
}

@(private = "file")
card :: proc(name: cstring, size: [2]f32) -> bool {
	im.SetNextWindowPos({size.x / 2, size.y / 2}, .Always, {0.5, 0.5})
	im.SetNextWindowSizeConstraints({CARD_W, 0}, {CARD_W, max(size.y - 32, 100)})
	return im.Begin(name, nil, PANEL)
}

// ---- what to make

@(private = "file")
start :: proc(v: ^ui.View, out: ^Actions) {
	s := v.start
	title("Turn a drone video into a 3D scene")
	dim("Drop a video here, or a folder with all the videos of one place.")
	im.BeginDisabled(s.busy)
	defer im.EndDisabled()
	if wide("Choose a folder...", 2) do append(out, ui.Command.Choose_Folder)
	im.SameLine()
	if wide("Choose a video...", 1) do append(out, ui.Command.Choose_Video)
	notice(v)

	if s.input != "" {
		line()
		text(fmt.tprintf("%s  -  %s", s.name, "1 video" if s.videos == 1 else fmt.tprintf("%d videos", s.videos)))
		if radio("Quick look: is the footage any good?", s.quality == .Quick) do append(out, ui.Set_Quality.Quick)
		if radio("Full quality: takes hours", s.quality == .Full) do append(out, ui.Set_Quality.Full)
		clips := s.clips
		if check("The clips show the same place", &clips) do append(out, ui.Set_Clips(clips))
		tip("Looks for matches between the clips too, so that they join into one scene.")
		if go_on("Make the splat") do append(out, ui.Command.Make)
		dim("Stopped before? It goes on from where it was.")
	}
	line()
	if wide("Open a finished splat...", 1) do append(out, ui.Command.Choose_Splat)
}

// ---- how far it is

@(private = "file")
work :: proc(v: ^ui.View, out: ^Actions) {
	w := v.work
	switch w.state {
	case .Running:  title(fmt.tprintf("Making %s", w.name))
	case .Stopping: title("Stopping...")
	case .Stopped:  title("Stopped")
	case .Failed:   title("That did not work")
	case .Done:     title(fmt.tprintf("%s is ready", w.name))
	}
	busy := w.state == .Running || w.state == .Stopping
	for p in ui.Phase {
		switch {
		case w.state == .Done || p < w.phase:
			coloured(GOOD, "Done")
		case p > w.phase:
			dim("Next")
		case busy:
			text("Now")
		case:
			coloured(WARN, "Here")
		}
		im.SameLine(70)
		if p > w.phase && w.state != .Done do dim(ui.PHASE_NAMES[p])
		else do text(ui.PHASE_NAMES[p])
	}
	if busy {
		if w.share >= 0 {
			im.ProgressBar(w.share, {-1, 0}, fmt.ctprintf("%.0f%%", 100 * w.share))
		} else {
			im.ProgressBar(-f32(im.GetTime()), {-1, 0}, "") // moving: how long is not known
		}
		so_far := fmt.tprintf("%s so far", ui.duration(w.elapsed))
		if w.left >= 0 do so_far = fmt.tprintf("%s, about %s left in this step", so_far, ui.duration(w.left))
		dim(so_far)
	}
	notice(v)
	line()
	switch w.state {
	case .Running, .Stopping:
		im.BeginDisabled(w.state == .Stopping)
		if w.preview {
			if wide("See it so far", 2) do append(out, ui.Command.Look_Meanwhile)
			im.SameLine()
		}
		if wide("Stop", 1) do append(out, ui.Command.Stop)
		tip("Training is saved now and then. Start it again and it goes on from there.")
		im.EndDisabled()
	case .Done:
		if go_on("Open it") do append(out, ui.Command.Open_Result)
		if w.report {
			if wide("What to film again", 2) do append(out, ui.Command.Open_Report)
			im.SameLine()
		}
		if wide("Make another", 1) do append(out, ui.Command.Start_Over)
	case .Stopped, .Failed:
		if go_on("Go on from here" if w.state == .Stopped else "Try again") do append(out, ui.Command.Make)
		if wide("Back", 1) do append(out, ui.Command.Start_Over)
	}
	// what went wrong is in the last lines: open by itself then
	if im.CollapsingHeader("Details", {.DefaultOpen} if w.state == .Failed else {}) {
		if im.BeginChild("lines", {0, 180}, {}, {.HorizontalScrollbar}) {
			at_end := im.GetScrollY() >= im.GetScrollMaxY()
			for l in w.lines do dim(l)
			if at_end do im.SetScrollHereY(1)
		}
		im.EndChild()
	}
}

// ---- the splat

@(private = "file")
scene :: proc(v: ^ui.View, out: ^Actions) {
	s := v.scene
	title(s.name)
	dim(fmt.tprintf("%s splats", ui.splat_count(s.splats)))
	if radio("Look around", !s.above) && s.above do append(out, ui.Command.Camera)
	im.SameLine(0, 18)
	if radio("From above", s.above) && !s.above do append(out, ui.Command.Camera)
	if !s.above {
		touring := s.touring
		if check("Fly by itself", &touring) do append(out, ui.Command.Tour)
		tip("A slow flight round the scene. Drag to take over.")
		if s.has_colour {
			colour := s.colour
			if check("Reflections and sheen", &colour) do append(out, ui.Command.Colour)
			tip("Colours change with the angle you look from, as in the video.")
		}
	}
	grid := s.grid
	if !s.above do if check("Grid, 1 m", &grid) do append(out, ui.Command.Grid)
	if wide("Reset the view", 1) do append(out, ui.Command.Reset_View)

	spot(s.spot, out)

	line()
	text("Clean up")
	haze(s.haze, out)
	im.Spacing()
	erase(s.erase, out)
	if !s.erase.on do cut(s, out) // one tool at a time
	if s.savable && !s.cut.drawing {
		if go_on("Save what is left") do append(out, ui.Command.Save)
		tip("To a new file beside this one. The original stays as it is.")
	}
	notice(v)

	line()
	if wide("Open another...", 2) do append(out, ui.Command.Choose_Splat)
	im.SameLine()
	if wide("Start screen", 1) do append(out, ui.Command.Start_Over)
	dim("F1 hides this panel")
}

@(private = "file")
haze :: proc(h: ui.Haze, out: ^Actions) {
	h := h
	changed := check("Hide haze and sky", &h.hidden)
	tip("Hides what is too faint or too big to be a real surface, or hangs too high.")
	if h.hidden {
		im.SetNextItemWidth(130)
		changed |= im.SliderFloat("biggest", &h.largest, h.largest_max / 40, h.largest_max, "%.2f m", {.Logarithmic, .NoInput})
		tip("To the left hides more. Too far and lawn or walls go too.")
		im.SetNextItemWidth(130)
		changed |= im.SliderFloat("highest", &h.highest, 0, h.highest_max, "%.1f m" if h.highest < h.highest_max else "any", {.NoInput})
		tip("Hides all that is higher over the ground: stop just over the roof and the trees.")
		faintest := 100 * h.faintest
		im.SetNextItemWidth(130)
		if im.SliderFloat("faintest", &faintest, 0, 60, "%.0f %%", {.NoInput}) {
			h.faintest = faintest / 100
			changed = true
		}
		tip("To the right hides more.")
	}
	if changed do append(out, ui.Set_Haze{h.hidden, h.faintest, h.largest, h.highest})
}

@(private = "file")
spot :: proc(s: ui.Spot, out: ^Actions) {
	if !s.possible do return
	if !s.on {
		if wide("Who shows this spot?", 1) do append(out, ui.Command.Spot)
		tip("Click on a hole: how many of the photos show it, and what to film.")
		if s.note != "" do coloured_wrapped(WARN, s.note)
		return
	}
	wrapped(s.note if s.note != "" else "Click on the spot.")
	if wide("Done", 1) do append(out, ui.Command.Spot)
}

@(private = "file")
erase :: proc(e: ui.Erase, out: ^Actions) {
	if !e.possible do return
	if !e.on {
		if wide("Remove by clicking...", 1) do append(out, ui.Command.Erase)
		tip("Click on what floats in the air and delete it.")
		if e.note != "" do coloured_wrapped(WARN, e.note)
		return
	}
	if e.selected == 0 {
		wrapped("Click on what should go. Click again on the same spot for what is in front of it.")
	} else {
		text(fmt.tprintf("%s splats selected", ui.splat_count(e.selected)))
		wrapped("Shift-click adds,\nAlt-click takes away.")
	}
	if e.sky {
		if wide("All before the sky", 1) do append(out, ui.Command.Erase_Sky)
		tip("Selects everything that hangs where the photos show open sky.")
	}
	alike, far := e.alike, e.far
	im.SetNextItemWidth(130)
	changed := im.SliderFloat("how alike", &alike, e.alike_min, 99, "%.0f %%", {.NoInput})
	tip("The colours it takes. To the left takes more.")
	im.SetNextItemWidth(130)
	changed |= im.SliderFloat("how far", &far, e.far_max / 500, e.far_max, "%.2f m", {.Logarithmic, .NoInput})
	tip("From where you clicked. To the right takes more.")
	if changed do append(out, ui.Set_Erase{alike, far})
	if e.note != "" do coloured_wrapped(WARN, e.note)
	if e.selected > 0 {
		if go_on("Delete") do append(out, ui.Command.Erase_Delete)
		tip("Or press Backspace.")
	}
	im.BeginDisabled(!e.undo)
	if wide("Undo", 2) do append(out, ui.Command.Erase_Undo)
	im.EndDisabled()
	im.SameLine()
	if wide("Done", 1) do append(out, ui.Command.Erase)
}

@(private = "file")
cut :: proc(s: ui.Scene, out: ^Actions) {
	c := s.cut
	if !c.drawing && !(s.above && c.drawn) {
		// at rest: nothing trimmed yet, or trimmed and seen from anywhere
		if c.applied {
			dim("Trimmed: the outside is hidden.")
			if wide("Change it", 2) do append(out, ui.Command.Cut_Draw)
			im.SameLine()
			if wide("Undo it", 1) do append(out, ui.Command.Cut_Clear)
		} else {
			if wide("Trim the edges...", 1) do append(out, ui.Command.Cut_Draw)
			tip("From above: draw round what to keep.")
		}
		return
	}
	if radio("Rectangle", !c.ellipse) && c.ellipse do append(out, ui.Command.Cut_Shape)
	im.SameLine(0, 18)
	if radio("Ellipse", c.ellipse) && !c.ellipse do append(out, ui.Command.Cut_Shape)
	if !c.drawn {
		wrapped("Drag on the ground, round what to keep.")
	} else {
		dim(fmt.tprintf("%.1f x %.1f m", c.size.x, c.size.y))
		bottom, top := c.bottom, c.top
		im.SetNextItemWidth(130)
		moved := im.DragFloat("top", &top, 0.05, 0, 0, "%.2f m", {.NoInput})
		im.SetNextItemWidth(130)
		moved |= im.DragFloat("bottom", &bottom, 0.05, 0, 0, "%.2f m", {.NoInput})
		if moved do append(out, ui.Set_Cut_Heights{bottom, top})
		whole := c.whole
		if check("Only whole splats", &whole) do append(out, ui.Command.Cut_Whole)
		tip("Also hides the splats that reach out over the edge.")
		if !c.current && go_on("Hide the outside") do append(out, ui.Command.Cut_Apply)
	}
	if wide("Done drawing" if c.drawing else "Change it", 2) do append(out, ui.Command.Cut_Draw)
	im.SameLine()
	if wide("Undo it", 1) do append(out, ui.Command.Cut_Clear)
}

// ---- words and buttons

// Any string, "%" included; not nil-terminated.
@(private = "file")
text :: proc(s: string) {
	if s == "" do return
	im.TextUnformatted(cstring(raw_data(s)), cstring(raw_data(s)[len(s):]))
}

@(private = "file")
coloured :: proc(c: im.Vec4, s: string) {
	im.PushStyleColorVec4(.Text, c)
	text(s)
	im.PopStyleColor()
}

@(private = "file")
wrapped :: proc(s: string) {
	im.PushTextWrapPos()
	text(s)
	im.PopTextWrapPos()
}

@(private = "file")
coloured_wrapped :: proc(c: im.Vec4, s: string) {
	im.PushStyleColorVec4(.Text, c)
	wrapped(s)
	im.PopStyleColor()
}

@(private = "file")
dim :: proc(s: string) {
	coloured(im.GetStyle().Colors[int(im.Col.TextDisabled)], s)
}

@(private = "file")
title :: proc(s: string) {
	im.PushFontFloat(nil, 22)
	wrapped(s)
	im.PopFont()
}

@(private = "file")
line :: proc() {
	im.Spacing()
	im.Separator()
	im.Spacing()
}

@(private = "file")
notice :: proc(v: ^ui.View) {
	if v.notice == "" do return
	im.PushStyleColorVec4(.Text, WARN)
	wrapped(v.notice)
	im.PopStyleColor()
}

@(private = "file")
tip :: proc(s: string) {
	im.SetItemTooltip("%s", strings.clone_to_cstring(s, context.temp_allocator))
}

// ImGui makes these as high as a button; here they are lines of a list.
@(private = "file")
SMALL :: im.Vec2{4, 3}

@(private = "file")
check :: proc(label: cstring, on: ^bool) -> bool {
	im.PushStyleVarVec2(.FramePadding, SMALL)
	defer im.PopStyleVar()
	return im.Checkbox(label, on)
}

@(private = "file")
radio :: proc(label: cstring, on: bool) -> bool {
	im.PushStyleVarVec2(.FramePadding, SMALL)
	defer im.PopStyleVar()
	return im.RadioButton(label, on)
}

// A button over 1/share of the width that is left.
@(private = "file")
wide :: proc(label: cstring, share: f32) -> bool {
	w := im.GetContentRegionAvail().x
	return im.Button(label, {(w - (share - 1) * im.GetStyle().ItemSpacing.x) / share, 0})
}

// The one button of a screen that goes on.
@(private = "file")
go_on :: proc(label: cstring) -> bool {
	im.PushStyleColorVec4(.Button, ACCENT[0])
	im.PushStyleColorVec4(.ButtonHovered, ACCENT[1])
	im.PushStyleColorVec4(.ButtonActive, ACCENT[2])
	defer im.PopStyleColor(3)
	return im.Button(label, {-1, 40})
}
