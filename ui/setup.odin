package ui

// Everything a make can be told, as plain values, and the command line they
// stand for. The interface runs that very command and shows it, so nothing
// here can do more, or other, than `osplat make`.

import "core:fmt"
import "core:strings"

QUICK_STEPS :: 7_000  // enough to see whether the footage is any good
FULL_STEPS :: 30_000  // make's own
MIN_STEPS :: 1_000
MAX_STEPS :: 60_000

MAX_SPLATS :: 10_000_000 // training's own cap from nothing
MIN_SPLATS :: 500_000

// How the videos hang together: COLMAP's matcher.
Clips :: enum {
	One_Pass, // neighbouring frames only
	Loops,    // places come back, in one clip or in others
	Every_Pair,
}

CLIPS_MATCHER := [Clips]string{.One_Pass = "sequential", .Loops = "loops", .Every_Pair = "exhaustive"}

// Frames looked at each second of video.
Rate :: enum {
	Two,
	Four, // make's own
	Eight,
}

RATE_INTERVAL := [Rate]string{.Two = "500ms", .Four = "250ms", .Eight = "125ms"}

Crop :: enum {
	Flight, // round what the drone circled
	Radius, // so many metres round the middle
	None,
}

Option :: enum {
	Exposure,   // --photo-exposure
	Poses,      // --photo-poses
	Sky,        // --photo-sky
	All_Photos, // --all-photos
	Mesh,       // else --no-mesh
	Redo,       // --redo
}

Setup :: struct {
	steps:      int,
	clips:      Clips,
	rate:       Rate,
	crop:       Crop,
	radius:     f32, // metres, with .Radius
	on:         bit_set[Option],
	sharp:      bool, // --photo-size 2560
	max_splats: int,  // MAX_SPLATS: as many as it takes
}

setup_default :: proc() -> Setup {
	return {steps = FULL_STEPS, rate = .Four, radius = 25, on = {.Mesh}, max_splats = MAX_SPLATS}
}

// The arguments after `osplat`. The strings are the start's own or `allocator`'s.
// Only what differs from make's own way is said, so the line stays short.
make_command :: proc(s: Start, out: string, allocator := context.temp_allocator) -> []string {
	context.allocator = allocator
	c := make([dynamic]string)
	append(&c, "make", s.input)
	if out != "" do append(&c, "--out", out)
	if s.capture != "" do append(&c, "--start", s.capture)
	else if s.setup.steps != FULL_STEPS do append(&c, "--steps", fmt.aprint(s.setup.steps))
	if s.setup.clips != .One_Pass do append(&c, "--matcher", CLIPS_MATCHER[s.setup.clips])
	if s.setup.rate != .Four do append(&c, "--interval", RATE_INTERVAL[s.setup.rate])
	switch s.setup.crop {
	case .Flight:
	case .None:   append(&c, "--radius", "0")
	case .Radius: append(&c, "--radius", fmt.aprintf("%.0f", s.setup.radius))
	}
	if .Mesh not_in s.setup.on do append(&c, "--no-mesh")
	if .Redo in s.setup.on do append(&c, "--redo")
	train := len(c)
	if .Exposure in s.setup.on do append(&c, "--photo-exposure")
	if .Poses in s.setup.on do append(&c, "--photo-poses")
	if .Sky in s.setup.on do append(&c, "--photo-sky")
	if .All_Photos in s.setup.on do append(&c, "--all-photos")
	if s.setup.sharp do append(&c, "--photo-size", "2560")
	// a capture trained on keeps its own count
	if s.setup.max_splats < MAX_SPLATS && s.capture == "" do append(&c, "--max-splats", fmt.aprint(s.setup.max_splats))
	for f in strings.fields(s.more) do append(&c, f)
	if len(c) > train do inject_at(&c, train, "--")
	return c[:]
}

// A command as one line to paste: what a shell would take apart is quoted.
command_line :: proc(args: []string, allocator := context.temp_allocator) -> string {
	b := strings.builder_make(allocator)
	for a, i in args {
		if i > 0 do strings.write_byte(&b, ' ')
		plain := a != ""
		for c in a do switch c {
		case 'a' ..= 'z', 'A' ..= 'Z', '0' ..= '9', '-', '_', '.', '/', ',', ':', '=', '+', '@', '%': // as it is
		case: plain = false
		}
		if plain {
			strings.write_string(&b, a)
			continue
		}
		strings.write_byte(&b, '\'')
		for c in a do if c == '\'' do strings.write_string(&b, `'\''`)
		else do strings.write_rune(&b, c)
		strings.write_byte(&b, '\'')
	}
	return strings.to_string(b)
}
