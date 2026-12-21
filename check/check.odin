package check

// The output of --check. A check prints its detail lines through line and,
// if it has one, a short summary through headline; done then prints the
// summary (or "ok") when the check passed, and every detail line when it
// failed or with verbose. At the end summary prints one line and says
// whether all passed. Which checks run is the caller's (checks.odin).

import "core:fmt"
import "core:strings"
import "core:time"

@(private = "file")
state: struct {
	lines:     [dynamic]string,
	headlines: [dynamic]string,
	run:       int,
	failed:    [dynamic]string,
	start:     time.Tick,
}

// every check's detail lines, not only a failing one's (--verbose)
verbose: bool
// the set-up lines (bounds, limits, surface, upload): left out under
// --check without --verbose
print_setup := true
// called after each check, so a long run lets the window's events through
// and does not look hung; nil until there is a window
on_done: proc()

// a detail line: printed when the check fails, or with verbose
line :: proc(format: string, args: ..any) {
	append(&state.lines, strings.clone(fmt.tprintf(format, ..args)))
}

// the check's summary, printed whether it passes or not (it replaces the
// plain "ok" line)
headline :: proc(format: string, args: ..any) {
	append(&state.headlines, strings.clone(fmt.tprintf(format, ..args)))
}

begin :: proc() {
	if state.run == 0 && len(state.failed) == 0 do state.start = time.tick_now()
}

// Ends one check: label names it in the plain line ("view orbit, inside").
done :: proc(label: string, ok: bool) {
	state.run += 1
	if !ok do append(&state.failed, strings.clone(label))
	if verbose || !ok {
		for l in state.lines do fmt.println(l)
	}
	if len(state.headlines) > 0 {
		for l in state.headlines do fmt.println(l)
	} else if ok && !verbose {
		fmt.printfln("check %-38s ok", label)
	}
	if !ok do fmt.eprintfln("check: %s does not match its CPU reference", label)
	for l in state.lines do delete(l)
	for l in state.headlines do delete(l)
	clear(&state.lines)
	clear(&state.headlines)
	if on_done != nil do on_done()
}

// One line for the whole run, `groups` naming what ran; true if every check
// passed.
summary :: proc(groups: string) -> bool {
	secs := time.duration_seconds(time.tick_since(state.start))
	if len(state.failed) == 0 {
		fmt.printfln("check: all %d ok (%s) in %.0f s", state.run, groups, secs)
		return true
	}
	fmt.printfln(
		"check: %d of %d FAILED (%s) in %.0f s: %s",
		len(state.failed), state.run, groups, secs, strings.join(state.failed[:], "; ", context.temp_allocator),
	)
	return false
}
