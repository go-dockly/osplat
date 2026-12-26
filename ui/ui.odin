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
	screen:  Screen,
	notice:  string, // one line on what just happened or went wrong; "": none
	palette: bool,   // everything there is, to search (features.odin)
	mac:     bool,   // Cmd, where others have Ctrl
	start:   Start,
	work:    Work,
	scene:   Scene,
}

Start :: struct {
	input:   string,   // the video or folder chosen; "": none yet
	name:    string,   // its last part, to show
	videos:  int,      // in it
	setup:   Setup,    // how it is to be made (setup.odin)
	capture: string,   // a splat to train on instead of starting from nothing; "": none
	more:    string,   // training flags as typed
	command: string,   // the same in a terminal
	busy:    bool,     // a file dialog is open, or another window is on its way
	recent:  []Recent, // last opened first
}

// A splat opened before.
Recent :: struct {
	name:  string,
	place: string, // its folder
	when_: string, // "today", "3 days ago"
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

// How well the splat matches photos it was not trained on, now and then.
Score :: struct {
	step: int,
	db:   f64, // PSNR, more is better
}

Work :: struct {
	name:    string,
	state:   Work_State,
	phase:   Phase,
	mesh:    bool,   // there will be one: else that phase is not shown
	polish:  bool,   // the phase's main part is over: this counts what comes after it
	share:   f32,    // of the phase, 0 to 1; below 0: not known
	done:    int,    // of the phase, counted; total 0: not known
	total:   int,
	elapsed: f64,    // seconds
	left:    f64,    // seconds the phase still takes; below 0: not known
	preview: bool,   // there is a splat to look at meanwhile
	scores:  []Score,
	steps:   int,    // of training, in all: the scores' right end
	report:  bool,   // there is a report on what to film again
	facts:   []string, // the report's first part: what the capture gave
	again:   []string, // and its second: what to make better
	lines:   []string, // the last it said, oldest first
}

// What is drawn of the scene.
Show :: enum {
	Splats,
	Points, // every splat a dot, hidden ones too
	Mesh,   // the triangles for games
}

// The one tool in hand. Each has a card of its own and nothing below it.
Tool :: enum {
	Look,
	Haze,
	Remove,
	Trim,
	Coverage,
	Film,
	Save,
}

// The camera's way through views of one's own, played & written as a video.
Film :: struct {
	times:    []f32,    // of the views, seconds; the first is 0
	pictures: Tiles,    // of the views, in their order
	at:       f32,      // the playhead
	length:   f32,
	playing:  bool,
	chosen:   int,      // the view the camera went to last; -1: none
	moved:    bool,     // & it is not there any more: that view may be replaced
	style:    Set_Film,
	size:     [2]int,   // pixels
	fps:      int,
	undo:     bool,
	frame:    [4]f32,   // what will be in the picture: x, y, width, height in the window
	path:     [][2]f32, // the camera's way as the window shows it; NaN: a gap
	marks:    [][2]f32, // & the views on it
	state:    Film_State,
	done, total: int,   // frames written
	from:     int,      // the view a move goes on from; -1: it makes a new film
	flying:   bool,     // straight on, steered with the mouse, until it is paused
	parts:    [2]int,   // the views between which the way is smoothed; -1: none
	picked:   bool,     // the chosen view was taken in the picture, not flown to
	smooth:   f32,      // how far, 0 to 1
	handles:  [2][2]f32, // of the chosen view's curve, before & behind it; NaN: none
	hint:     [][2]f32, // the way a move under the mouse would take
	left:     f64,      // seconds; below 0: not known
	name:     string,   // the video written, or being written
}

Film_State :: enum {
	Editing,
	Filming,
	Done,
}

Film_Shape :: enum {
	Wide,
	Tall,
	Square,
}

// Ready-made ways (cpu.Film_Move, in its order).
Film_Move :: enum {
	Circle,
	Rise,
	Fly_In,
	Advance,
	Hook,
	Pull_Back,
	Spiral,
	Fly_Over,
	Slide,
	Wander,
}

// What of the camera's way the mouse has hold of.
Film_Grip :: enum {
	View,
	Way,    // anywhere on the line: a view is made there
	Before, // the handles of the chosen view's curve
	Behind,
}

FILM_MIN_LENGTH :: 2
FILM_MAX_LENGTH :: 90 // seconds on the slider

// What the panels take of the window beside the picture, points: left, top,
// right, bottom (viewer/film.odin puts the picture in what is left,
// ui/imgui/film.odin draws the panels).
FILM_ROOM :: [4]f32{16 + 84 + 12, 86, 16 + 300 + 12, 16 + 132 + 12}
FILM_ROOM_WIDE :: [4]f32{28, 24, 28, 16 + 64 + 14} // while it plays

Scene :: struct {
	name:       string,
	splats:     int,
	triangles:  int, // of the mesh loaded beside them; 0: none
	fps:        int, // 0: not known yet
	tool:       Tool,
	show:       Show,
	touring:    bool,
	has_colour: bool, // the file has view-dependent colour
	colour:     bool, // and it is drawn
	above:      bool, // the camera from above (the game camera), where cuts are drawn
	grid:       bool,
	grid_step:  f32,  // metres from line to line
	haze:       Haze,
	cut:        Cut,
	erase:      Erase,
	spot:       Spot,
	film:       Film,
	keep:       f32,  // the share of the splats left that is saved, 0 to 1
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
	photos:   bool, // it could be: the photos are at hand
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
	photos:   Tiles,  // the spot, cut out of the photos that show it best
}

// Pictures of one size in a grid, RGBA. serial: another one, other pixels; 0: none.
Tiles :: struct {
	pixels:      []u8,
	w, h:        int, // of all of it
	cols, count: int,
	serial:      int,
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
	Choose_Capture, // a splat to train on
	Clear_Capture,
	Clear_Input,    // other videos
	Copy_Command,
	Make,
	Stop,
	Look_Meanwhile, // open the last checkpoint in a window of its own
	Open_Result,
	Open_Report,
	Start_Over, // back to the start screen
	Palette,    // open or close it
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
	Erase_Sky, // select all that floats before open sky
	Erase_Delete,
	Erase_Undo,
	Erase_Clear,
	Open_Photos, // the spot's, large
	Find_Sky, // look for open sky in the photos, to know what floats before it
	Save, // what is not hidden, to a file of its own
	Film_Add,     // the view as it is now, behind the last or at the playhead
	Film_Replace, // the chosen view by it
	Film_Remove,  // the chosen view
	Film_Undo,
	Film_New,     // moves start a film of their own again
	Film_From,    // or go on from here: a view at the playhead, unless one is chosen
	Film_All,     // all of the way is taken hold of, to smooth it
	Film_Let_Go,
	Film_Even,    // one pace all along it
	Film_Play,    // or pause
	Film_Save,    // write the video
	Film_Stop,    // stop writing it
	Film_Show,    // the video, in the system's player
	Film_Back,    // to the views, after a video
}

Set_Tool :: distinct Tool
Set_Show :: distinct Show
Set_Keep :: distinct f32
Set_More :: distinct string // the toolkit's own memory: copied when carried out
Open_Recent :: distinct int
Flip :: distinct Option // on to off, off to on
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

Use_Move :: distinct Film_Move
Film_Seek :: distinct f32 // seconds
Film_Choose :: distinct int
Film_Retime :: struct {
	view: int,
	time: f32,
}
Film_Hint :: distinct Film_Move // the mouse is on it, this frame
Film_Pick :: struct { // in the picture: the camera stays where it is
	view: int,
	to:   bool, // all from the one chosen to this
}
Film_Pull :: struct { // the way dragged
	grip:  Film_Grip,
	view:  int,
	time:  f32,    // .Way: where on it
	at:    [2]f32, // the mouse
	begin: bool,
}
Film_Smooth :: distinct f32
Set_Film :: struct {
	length: f32, // seconds
	fov:    f32, // degrees over the short side
	soft:   bool, // starts & ends standing still
	shape:  Film_Shape,
	large:  bool, // 4K, else 1080 lines
	fast:   bool, // 60 frames a second, else 30
}

Action :: union {
	Use_Move,
	Film_Seek,
	Film_Choose,
	Film_Retime,
	Film_Hint,
	Film_Pick,
	Film_Pull,
	Film_Smooth,
	Set_Film,
	Command,
	Setup,
	Set_Tool,
	Set_Show,
	Set_Keep,
	Set_More,
	Open_Recent,
	Flip,
	Set_Cut_Heights,
	Set_Haze,
	Set_Erase,
}

// The keys a text field and the search want; the window hands them on.
Key :: enum {
	Left, Right, Up, Down, Home, End,
	Backspace, Delete, Enter, Escape, Tab,
	A, C, V, X, Z,
}

Cursor :: enum {
	Arrow,
	Hand,
	Text,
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

// How long ago, as people say it.
ago :: proc(seconds: i64, allocator := context.temp_allocator) -> string {
	n := max(seconds, 0)
	switch {
	case n < 90:         return "just now"
	case n < 3600:       return fmt.aprintf("%d minutes ago", (n + 30) / 60, allocator = allocator)
	case n < 2 * 3600:   return "an hour ago"
	case n < 24 * 3600:  return fmt.aprintf("%d hours ago", n / 3600, allocator = allocator)
	case n < 48 * 3600:  return "yesterday"
	case n < 14 * 86400: return fmt.aprintf("%d days ago", n / 86400, allocator = allocator)
	}
	return fmt.aprintf("%d weeks ago", n / (7 * 86400), allocator = allocator)
}

// 30000 as "30,000"
thousands :: proc(n: int, allocator := context.temp_allocator) -> string {
	if abs(n) < 1000 do return fmt.aprint(n, allocator = allocator)
	return fmt.aprintf("%s,%03d", thousands(n / 1000, allocator), abs(n) % 1000, allocator = allocator)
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
	case "checkpoint", "score", "done", "viewing", "": return {}, false
	}
	return .Cameras, true
}
