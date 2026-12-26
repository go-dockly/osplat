package workflow

import "core:os"

// Windows has no process groups to signal; what a stopped make started goes
// on until it ends. A job object is what this wants there.
@(private)
own_group :: proc() {}

@(private)
stop_group :: proc(pid: int, now: bool) {
	if p, err := os.process_open(pid); err == nil do _ = os.process_kill(p)
}

// There is no such signal here.
write_to_the_dead :: proc(allowed: bool) {}
