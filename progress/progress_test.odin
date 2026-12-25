package progress

import "core:encoding/json"
import "core:fmt"
import "core:os"
import "core:testing"

@(test)
an_event_comes_back :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	sent := Event{stage = "done", path = `a "b".ply`, view = {"--tour", "--cut", "ellipse,0,0,4,4,0"}}
	data, err := json.marshal(sent)
	testing.expect(t, err == nil)
	e, ok := parse(fmt.tprintf("%s%s", PREFIX, string(data)))
	testing.expect(t, ok && e.stage == "done" && e.path == sent.path && e.total == 0)
	testing.expect(t, len(e.view) == 3 && e.view[2] == "ellipse,0,0,4,4,0")
}

@(test)
other_lines_are_not_events :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	for line in ([]string{"", "train: 5 steps", "@@osplat", "@@osplat {", "@@osplat {}", ` @@osplat {"stage":"x"}`}) {
		_, ok := parse(line)
		testing.expectf(t, !ok, "%q", line)
	}
	e, ok := parse(`@@osplat {"stage":"train","done":7,"total":9,"later":"unknown"}`)
	testing.expect(t, ok && e.done == 7 && e.total == 9, "a field added later is no reason to fail")
}

@(test)
said_only_when_asked :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	testing.expect(t, os.set_env(ENV, "1") == nil)
	testing.expect(t, on())
}

@(test)
a_score_comes_back :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	data, err := json.marshal(Event{stage = "checkpoint", done = 5000, total = 30000, score = 18.25, path = "a.ply"})
	testing.expect(t, err == nil)
	e, ok := parse(fmt.tprintf("%s%s", PREFIX, string(data)))
	testing.expect(t, ok && e.done == 5000 && e.score == 18.25)
	e, ok = parse(`@@osplat {"stage":"checkpoint","path":"a.ply"}`) // an older osplat's
	testing.expect(t, ok && e.score == 0)
}
