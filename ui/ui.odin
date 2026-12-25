package ui

// What the window shows and what a person may ask of it, with nothing of
// how: no toolkit, no GPU, no files. The viewer fills a View every frame
// (viewer/app.odin); a toolkit (ui/imgui) draws it and gives back Actions.
//
// This is the seam a toolkit is replaced at. It is state and wishes, not
// buttons: Dear ImGui builds its widgets anew every frame, RmlUi keeps a
// document and binds data to it, and only what they show is common to both.
// So a View is plain values a document can bind to, and nothing here says
// "button", "row" or "window".

import "core:fmt"

Screen :: enum {
	Start,   // nothing open: what to make, or what to open
	Working, // a make running, or how it ended
	Scene,   // a splat on screen
}

View :: struct {
	screen: Screen,
	notice: string, // one line on what just happened or went wrong; "": none
	start:  Start,
	work:   Work,
	scene:  Scene,
}

Quality :: enum {
	Quick, // is the footage any good?
	Full,
}

Start :: struct {
	input:   string, // the video or folder chosen; "": none yet
	name:    string, // its last part, to show
	videos:  int,    // in it
	quality: Quality,
	clips:   bool, // several clips of one place: matches are looked for between them
	busy:    bool, // a file dialog is open, or another window is on its way
}

// A make's steps as people see them; COLMAP's many are one.
Phase :: enum {
	Frames,
	Cameras,
	Training,
	Finishing,
	Mesh,
}

PHASE_NAMES := [Phase]string {
	.Frames    = "Picking sharp frames",
	.Cameras   = "Finding where the camera was",
	.Training  = "Training the splat",
	.Finishing = "Cleaning up",
	.Mesh      = "Making the mesh for games",
}

Work_State :: enum {
	Running,
	Stopping,
	Stopped,
	Failed,
	Done,
}

Work :: struct {
	name:    string,
	state:   Work_State,
	phase:   Phase,
	share:   f32,    // of the phase, 0 to 1; below 0: not known
	elapsed: f64,    // seconds
	left:    f64,    // seconds the phase still takes; below 0: not known
	preview: bool,   // there is a splat to look at meanwhile
	report:  bool,   // there is a report on what to film again
	lines:   []string, // the last it said, oldest first
}

Scene :: struct {
	name:       string,
	splats:     int,
	touring:    bool,
	has_colour: bool, // the file has view-dependent colour
	colour:     bool, // and it is drawn
	above:      bool, // the camera from above (the game camera), where cuts are drawn
	grid:       bool,
	haze:       Haze,
	cut:        Cut,
	erase:      Erase,
	spot:       Spot,
	savable:    bool, // something is hidden, so there is something to save
}

// The floaters: what is too faint to be a surface, the blobs that stand in
// for sky, and whatever hangs over it all.
Haze :: struct {
	hidden:      bool,
	faintest:    f32, // hidden below this opacity, 0 to 1
	largest:     f32, // hidden over this size, metres
	largest_max: f32, // the most worth offering
	highest:     f32, // hidden higher than this over the ground, metres; highest_max: no limit
	highest_max: f32,
}

// Click to remove.
Erase :: struct {
	on:       bool,
	possible: bool,
	sky:      bool, // what floats before open sky is known
	selected: int, // splats, lit up
	deleted:  int, // since the file was opened
	undo:     bool, // there is a deletion to bring back
	alike:    f32, // how alike in colour what is selected must be, per cent
	alike_min: f32,
	far:      f32, // metres from the click it may reach
	far_max:  f32,
	note:     string, // on the last click; "": nothing to say
}

// Which photos show a spot that is clicked on.
Spot :: struct {
	on:       bool,
	possible: bool, // the photos are known
	note:     string, // on the last click
}

Cut :: struct {
	drawing: bool,   // a drag draws, moves or resizes it
	ellipse: bool,   // what a new one is, else a rectangle
	drawn:   bool,   // there is one
	applied: bool,   // what is outside is hidden
	current: bool,   // the one drawn is the one applied
	whole:   bool,   // only splats wholly inside
	size:    [2]f32, // metres
	bottom:  f32,    // metres
	top:     f32,
}

Command :: enum {
	Choose_Folder,
	Choose_Video,
	Choose_Splat,
	Make,
	Stop,
	Look_Meanwhile, // open the last checkpoint in a window of its own
	Open_Result,
	Open_Report,
	Start_Over, // back to the start screen
	Tour,
	Colour,
	Camera,
	Grid,
	Reset_View,
	Cut_Draw,
	Cut_Shape,
	Cut_Whole,
	Cut_Apply,
	Cut_Clear,
	Erase, // on or off
	Erase_Sky, // select all that floats before open sky
	Erase_Delete,
	Erase_Undo,
	Erase_Clear,
	Spot, // on or off
	Save, // what is not hidden, to a file of its own
}

Set_Quality :: distinct Quality
Set_Clips :: distinct bool
Set_Cut_Heights :: struct {
	bottom, top: f32,
}

Set_Haze :: struct {
	hidden:                     bool,
	faintest, largest, highest: f32,
}

Set_Erase :: struct {
	alike, far: f32,
}

Action :: union {
	Command,
	Set_Quality,
	Set_Clips,
	Set_Cut_Heights,
	Set_Haze,
	Set_Erase,
}

// "2 h 5 min", "4 min", "20 s"
duration :: proc(seconds: f64, allocator := context.temp_allocator) -> string {
	s := int(max(seconds, 0) + 0.5)
	switch {
	case s < 60:   return fmt.aprintf("%d s", s, allocator = allocator)
	case s < 3600: return fmt.aprintf("%d min", (s + 30) / 60, allocator = allocator)
	}
	m := (s + 30) / 60
	return fmt.aprintf("%d h %d min", m / 60, m % 60, allocator = allocator)
}

// 1234567 as "1.2 million", 45678 as "46 thousand"
splat_count :: proc(n: int, allocator := context.temp_allocator) -> string {
	switch {
	case n >= 999_500: return fmt.aprintf("%.1f million", f64(n) / 1e6, allocator = allocator)
	case n >= 1000:    return fmt.aprintf("%.0f thousand", f64(n) / 1e3, allocator = allocator)
	}
	return fmt.aprint(n, allocator = allocator)
}

// The phase a progress event's stage belongs to; the collector's stages not
// known by name are COLMAP's. ok is false for those that are no step.
phase_of :: proc(stage: string) -> (p: Phase, ok: bool) {
	switch stage {
	case "frames", "measure", "select": return .Frames, true
	case "train", "repair":             return .Training, true
	case "clean":                       return .Finishing, true
	case "copy", "mesh", "holes", "report": return .Mesh, true // the last: a report takes no time
	case "checkpoint", "done", "viewing", "": return {}, false
	}
	return .Cameras, true
}
