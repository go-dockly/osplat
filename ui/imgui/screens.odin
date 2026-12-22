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
		if im.RadioButton("Quick look: is the footage any good?", s.quality == .Quick) do append(out, ui.Set_Quality.Quick)
		if im.RadioButton("Full quality: takes hours", s.quality == .Full) do append(out, ui.Set_Quality.Full)
		clips := s.clips
		if im.Checkbox("The clips show the same place", &clips) do append(out, ui.Set_Clips(clips))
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
	if im.RadioButton("Fly round", !s.above) && s.above do append(out, ui.Command.Camera)
	im.SameLine()
	if im.RadioButton("From above", s.above) && !s.above do append(out, ui.Command.Camera)
	if !s.above {
		touring := s.touring
		if im.Checkbox("Tour", &touring) do append(out, ui.Command.Tour)
		tip("Flies round by itself. Drag to take over.")
		if s.has_colour {
			colour := s.colour
			if im.Checkbox("Reflections and sheen", &colour) do append(out, ui.Command.Colour)
			tip("Colours change with the angle you look from, as in the video.")
		}
	}
	grid := s.grid
	if im.Checkbox("Grid, 1 m", &grid) do append(out, ui.Command.Grid)
	if wide("Reset the view", 1) do append(out, ui.Command.Reset_View)

	line()
	cut(s, out)
	notice(v)

	line()
	if wide("Open another...", 1) do append(out, ui.Command.Choose_Splat)
	if wide("Start screen", 1) do append(out, ui.Command.Start_Over)
	dim("F1 hides this panel")
}

@(private = "file")
cut :: proc(s: ui.Scene, out: ^Actions) {
	c := s.cut
	text("Trim the edges")
	if !s.above || !(c.drawing || c.drawn || c.applied) {
		wrapped("Hazy round the outside? Draw what to keep, from above.")
		if wide("Draw what to keep", 1) do append(out, ui.Command.Cut_Draw)
		return
	}
	if im.RadioButton("Rectangle", !c.ellipse) && c.ellipse do append(out, ui.Command.Cut_Shape)
	im.SameLine()
	if im.RadioButton("Ellipse", c.ellipse) && !c.ellipse do append(out, ui.Command.Cut_Shape)
	if !c.drawn {
		wrapped("Drag on the ground." if c.drawing else "Outside is hidden.")
	} else {
		dim(fmt.tprintf("%.1f x %.1f m", c.size.x, c.size.y))
		bottom, top := c.bottom, c.top
		im.SetNextItemWidth(140)
		moved := im.DragFloat("top", &top, 0.05, 0, 0, "%.2f m", {.NoInput})
		im.SetNextItemWidth(140)
		moved |= im.DragFloat("bottom", &bottom, 0.05, 0, 0, "%.2f m", {.NoInput})
		if moved do append(out, ui.Set_Cut_Heights{bottom, top})
		whole := c.whole
		if im.Checkbox("Only whole splats", &whole) do append(out, ui.Command.Cut_Whole)
		tip("Also drops the splats that reach out over the edge.")
	}
	if c.drawing {
		if wide("Done drawing", 1) do append(out, ui.Command.Cut_Draw)
	} else if wide("Change it", 1) {
		append(out, ui.Command.Cut_Draw)
	}
	if c.drawn && !c.current && go_on("Hide what is outside") do append(out, ui.Command.Cut_Apply)
	if c.applied && (c.current || !c.drawn) && go_on("Save the trimmed splat") do append(out, ui.Command.Cut_Save)
	if (c.drawn || c.applied) && wide("Start again", 1) do append(out, ui.Command.Cut_Clear)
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
