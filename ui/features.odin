package ui

// Everything the interface can do, once: what it is called, what it does, its
// key, and the other words people look for it by. The search (Cmd+K) lists it,
// and tooltips and key caps are read from it, so no feature is told of in two
// ways and none is only on a key.

import "core:strings"

Feature :: struct {
	action:  Action,
	name:    string,
	what:    string, // a line on what it does
	key:     string, // as people read it; "": none
	words:   string, // what else it is looked for by
	screens: bit_set[Screen],
}

FEATURES := []Feature{
	// ---- to make
	{Command.Choose_Folder, "Choose a folder of videos", "All the videos of one place become one scene", "", "open import add footage drone flight new", {.Start}},
	{Command.Choose_Video, "Choose a video", "One flight in one file", "", "open import add footage drone mp4 mov new", {.Start}},
	{Command.Make, "Make the splat", "Start, or go on from the last save", "", "train run go begin resume continue", {.Start}},
	{Flip(.Exposure), "Even out the brightness", "Each photo's exposure is corrected while training", "", "photo-exposure white balance dark bright auto light flicker", {.Start}},
	{Flip(.Poses), "Fine-tune the cameras", "Each photo's camera is corrected while training", "", "photo-poses pose sharp blur alignment colmap", {.Start}},
	{Flip(.Sky), "Keep the sky empty", "No splats where the photos show open sky", "", "photo-sky haze floaters clouds", {.Start}},
	{Flip(.All_Photos), "Train on every photo", "None is kept back to judge the result", "", "all-photos held out final score", {.Start}},
	{Flip(.Mesh), "Make a mesh too", "A .glb of triangles for Blender and game engines", "", "no-mesh triangles glb gltf unreal unity godot export", {.Start}},
	{Flip(.Redo), "Prepare from scratch", "Pick the frames and find the cameras again", "", "redo again frames colmap", {.Start}},
	{Command.Choose_Capture, "Train a finished splat further", "Starts from a .ply, a Brush export say, not from nothing", "", "start brush repair refine capture resume", {.Start}},
	{Command.Copy_Command, "Copy the command", "The same make, for a terminal", "", "cli shell terminal flags", {.Start}},
	{Command.Look_Meanwhile, "See it so far", "The last saved splat, in a window of its own", "", "preview checkpoint", {.Working}},
	{Command.Stop, "Stop", "It goes on from the last save next time", "", "cancel pause abort", {.Working}},
	{Command.Open_Result, "Open the finished splat", "", "", "result view", {.Working}},
	{Command.Open_Report, "Open the report", "What the footage gave and what to film again", "", "score psnr refly", {.Working}},
	// ---- to look
	{Command.Tour, "Fly by itself", "A slow flight round the scene; drag to take over", "T", "tour orbit screen saver", {.Scene}},
	{Command.Camera, "Look from above", "Or back to turning round it", "V", "camera top map game iso orthographic", {.Scene}},
	{Command.Reset_View, "Reset the view", "All of the scene in the picture", "R", "home frame fit center camera", {.Scene}},
	{Command.Colour, "Sheen and reflections", "Colours that change with the angle, as in the video", "H", "sh spherical harmonics view dependent colour color", {.Scene}},
	{Command.Grid, "Grid", "As wide as the scene, its step on the button", "G", "metres scale floor ground axes", {.Scene}},
	{Set_Show.Splats, "Show the splat", "", "", "gaussians view mode", {.Scene}},
	{Set_Show.Points, "Show points", "Every splat in the file as a dot, hidden ones too", "", "dots centres view mode", {.Scene}},
	{Set_Show.Mesh, "Show the mesh", "The triangles a game engine draws", "M", "glb triangles wireframe view mode", {.Scene}},
	// ---- to finish
	{Set_Tool.Haze, "Clear the haze", "Hides what is too faint, too big or too high to be real", "F", "floaters fog sky clean opacity size height", {.Scene}},
	{Set_Tool.Remove, "Remove by clicking", "Click on what floats and delete it", "E", "eraser delete select floaters", {.Scene}},
	{Command.Find_Sky, "Find what hangs in the sky", "Looks at the photos for open sky, and lights up every splat before it", "", "floaters clouds automatic", {.Scene}},
	{Command.Erase_Undo, "Undo the last deletion", "", "Cmd+Z", "back restore", {.Scene}},
	{Set_Tool.Trim, "Trim the edges", "From above, draw round what to keep; look from the side for its height", "B", "crop cut box rectangle ellipse bounds", {.Scene}},
	{Set_Tool.Coverage, "Check the coverage", "Click a hole: how many photos show it, and what to film", "W", "who shows this spot photos missing hole refly quality", {.Scene}},
	// ---- to show
	{Set_Tool.Film, "Make a film", "Fly the camera from view to view and save it as a video", "K", "video mp4 render movie camera path animation keyframe timeline flythrough trailer clip record", {.Scene}},
	{Use_Move.Circle, "Film a full circle", "Once round what you look at. It can run on for ever", "", "video orbit turntable loop move camera path", {.Scene}},
	{Use_Move.Rise, "Film a rise", "From low and near up to over it all", "", "video reveal crane up move camera path", {.Scene}},
	{Use_Move.Fly_In, "Film a flight in", "From afar and high to close by", "", "video approach dolly zoom move camera path", {.Scene}},
	{Use_Move.Advance, "Film straight on", "The camera goes ahead until you pause it. Drag to steer, the wheel for its speed", "", "video advance forward dolly rail steer drive curve move camera path", {.Scene}},
	{Use_Move.Hook, "Film a hook", "Low and in, then up a slope until it looks straight down", "", "video swoop climb crane slope top down reveal move camera path", {.Scene}},
	{Use_Move.Pull_Back, "Film a pull back", "From a detail back and up until all of it shows", "", "video reveal dronie zoom out away move camera path", {.Scene}},
	{Use_Move.Spiral, "Film a spiral", "One and a half turns, higher and wider all the way", "", "video helix corkscrew orbit climb move camera path", {.Scene}},
	{Use_Move.Fly_Over, "Film a flight over", "Straight across it, at one height", "", "video flyover pass cross birds eye move camera path", {.Scene}},
	{Use_Move.Slide, "Film a slide", "Sideways past it, looking straight at it", "", "video truck track lateral facade parallax move camera path", {.Scene}},
	{Use_Move.Wander, "Film a slow wander", "Round the place like a drone, a little nearer and higher in turn", "", "video tour drift move camera path", {.Scene}},
	{Command.Film_Add, "Add this view to the film", "At the playhead, or behind the last", "N", "keyframe key new camera video", {.Scene}},
	{Command.Film_Play, "Play the film", "Or pause it", "Space", "preview pause video", {.Scene}},
	{Command.Film_Save, "Save the film", "An .mp4 beside the splat, of just what the frame shows", "", "render video mp4 write", {.Scene}},
	{Command.Film_From, "Go on from here", "The next move starts at the chosen view, or where the film stands", "", "connect chain extend append join continue video", {.Scene}},
	{Command.Film_All, "Smooth the camera's way", "Lays it on one curve, as far as you like", "", "bezier curve spline smooth ease path video", {.Scene}},
	{Command.Film_Even, "One pace all the way", "The camera is as fast here as there", "", "constant speed even velocity retime path video", {.Scene}},
	{Command.Film_Undo, "Undo the last change to the film", "", "Cmd+Z", "back restore", {.Scene}},
	// ---- to keep
	{Set_Tool.Save, "Save a copy", "What is left, to a new file; thinner if you like", "X", "export ply spz prune keep share compress smaller", {.Scene}},
	// ---- anywhere
	{Command.Choose_Splat, "Open a finished splat", "A .ply, a .spz, or a .glb mesh of osplat's", "", "load file view", {.Start, .Working, .Scene}},
	{Command.Start_Over, "Start screen", "Make another", "", "home new back", {.Working, .Scene}},
}

// Whether it would do anything now.
available :: proc(v: View, f: Feature) -> bool {
	if v.screen not_in f.screens do return false
	s := v.scene
	switch a in f.action {
	case Flip:
		return v.start.input != ""
	case Set_Show:
		switch Show(a) {
		case .Splats, .Points: return s.splats > 0 && s.show != Show(a)
		case .Mesh:            return s.triangles > 0 && s.show != .Mesh
		}
	case Set_Tool:
		#partial switch Tool(a) {
		case .Remove:   return s.erase.possible
		case .Coverage: return s.spot.possible
		}
		return s.splats > 0 || Tool(a) == .Film
	case Use_Move:
		return s.film.state != .Filming
	case Command:
		filming := s.tool == .Film && s.film.state == .Editing
		running := v.work.state == .Running
		#partial switch a {
		case .Make, .Choose_Capture, .Copy_Command: return v.start.input != "" && !v.start.busy
		case .Choose_Folder, .Choose_Video:         return !v.start.busy
		case .Look_Meanwhile:                       return running && v.work.preview
		case .Stop:                                 return running
		case .Open_Result:                          return v.work.state == .Done
		case .Open_Report:                          return v.work.report
		case .Colour:                               return s.has_colour && !s.above && s.show == .Splats
		case .Find_Sky:                             return s.erase.possible && s.erase.photos && !s.erase.sky
		case .Erase_Undo:                           return s.erase.undo && s.tool != .Film
		case .Tour:                                 return s.tool != .Film
		case .Film_Add:                             return filming
		case .Film_Play, .Film_Save, .Film_From:    return filming && len(s.film.times) > 1
		case .Film_All, .Film_Even:                 return filming && len(s.film.times) > 2
		case .Film_Undo:                            return filming && s.film.undo
		case .Start_Over:                           return !running && v.work.state != .Stopping
		}
	case Setup, Set_Keep, Set_More, Open_Recent, Set_Cut_Heights, Set_Haze, Set_Erase, Set_Film, Film_Seek, Film_Choose, Film_Retime, Film_Hint, Film_Pick, Film_Pull, Film_Smooth:
	}
	return true
}

// How well it answers what was typed: every word of it must be found; 0: it
// does not. The name counts most, and most of all at its start.
match :: proc(f: Feature, typed: string) -> int {
	words := strings.fields(strings.to_lower(typed, context.temp_allocator), context.temp_allocator)
	if len(words) == 0 do return 1
	name := strings.to_lower(f.name, context.temp_allocator)
	rest := strings.to_lower(strings.concatenate({f.what, " ", f.words, " ", f.key}, context.temp_allocator), context.temp_allocator)
	total := 0
	for w in words {
		switch {
		case strings.has_prefix(name, w):  total += 8
		case word_starts(name, w):         total += 6
		case word_starts(f.words, w):      total += 4
		case strings.contains(name, w):    total += 3
		case strings.contains(rest, w):    total += 1
		case:                              return 0
		}
	}
	return total
}

@(private)
word_starts :: proc(text, w: string) -> bool {
	at := text
	for {
		i := strings.index(at, w)
		if i < 0 do return false
		if i == 0 || at[i - 1] == ' ' || at[i - 1] == '-' do return true
		at = at[i + 1:]
	}
}

// Those that would do something now and answer what was typed, best first.
search :: proc(v: View, typed: string, allocator := context.temp_allocator) -> []Feature {
	out := make([dynamic]Feature, allocator)
	rank := make([dynamic]int, context.temp_allocator)
	for f in FEATURES {
		if !available(v, f) do continue
		m := match(f, typed)
		if m == 0 do continue
		at := len(rank)
		for at > 0 && rank[at - 1] < m do at -= 1 // equal ones keep the table's order
		inject_at(&rank, at, m)
		inject_at(&out, at, f)
	}
	return out[:]
}

// The feature that does this, for its tooltip and key; ok is false if the
// table has none.
feature_of :: proc(a: Action) -> (f: Feature, ok: bool) {
	for g in FEATURES do if g.action == a do return g, true
	return
}

// "Cmd+Z" as it is on this machine.
key_name :: proc(key: string, mac: bool, allocator := context.temp_allocator) -> string {
	if mac do return key
	out, _ := strings.replace(key, "Cmd", "Ctrl", 1, allocator)
	return out
}
