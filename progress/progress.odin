package progress

// How far a long run is, for whatever shows it. With OSPLAT_PROGRESS=1 in the
// environment `osplat make`, the training and the collector print a line for
// each bit of progress beside what they say to people:
//
//   @@osplat {"stage":"train","done":1200,"total":30000}
//
// One line, one JSON object, on standard output. The environment hands it
// down to every process make starts, and the lines come up through the same
// output, so nothing between needs to know. Without the variable nothing is
// printed.
//
// Stages, in the order they come: frames, measure, select, features,
// matching, mapping (and COLMAP's other steps by the collector's names),
// undistort, train, checkpoint (path: a splat to look at meanwhile, score after done steps), score, repair,
// clean, copy, mesh & holes (the triangles), report, done (path: the result; view: the flags that show it).
// A viewer says viewing once its first frame is on screen.

import "core:encoding/json"
import "core:fmt"
import "core:os"
import "core:strings"
import "core:time"

ENV :: "OSPLAT_PROGRESS"
PREFIX :: "@@osplat "
EVERY :: 250 * time.Millisecond // a count is not said more often than this

Event :: struct {
	stage: string   `json:"stage"`,
	done:  int      `json:"done,omitempty"`,
	total: int      `json:"total,omitempty"`, // 0: not known
	score: f64      `json:"score,omitempty"`, // dB on the photos kept to judge
	path:  string   `json:"path,omitempty"`,
	view:  []string `json:"view,omitempty"`,
}

@(private = "file")
asked: enum {Unknown, No, Yes}
@(private = "file")
last: time.Tick
@(private = "file")
last_stage: string

// Whether anyone asked for the lines.
on :: proc() -> bool {
	if asked == .Unknown {
		asked = .Yes if os.get_env(ENV, context.temp_allocator) == "1" else .No
	}
	return asked == .Yes
}

say :: proc(e: Event) {
	if !on() do return
	data, err := json.marshal(e, allocator = context.temp_allocator)
	if err != nil do return
	fmt.printfln("%s%s", PREFIX, string(data)) // one write: lines of other processes do not cut into it
}

// done of total, at most every EVERY; a stage's first and last always.
// `stage` is kept to compare with: a literal.
count :: proc(stage: string, done, total: int) {
	if !on() do return
	now := time.tick_now()
	if stage == last_stage && done < total && time.tick_diff(last, now) < EVERY do return
	last, last_stage = now, stage
	fmt.printfln(`%s{{"stage":"%s","done":%d,"total":%d}}`, PREFIX, stage, done, total) // no allocation: training is hours of these
}

is_event :: proc(line: string) -> bool {
	return strings.has_prefix(line, PREFIX)
}

// The event a line holds, in `allocator`; false for any other line.
parse :: proc(line: string, allocator := context.allocator) -> (e: Event, ok: bool) {
	if !is_event(line) do return
	if json.unmarshal(transmute([]u8)line[len(PREFIX):], &e, allocator = allocator) != nil do return {}, false
	return e, e.stage != ""
}
