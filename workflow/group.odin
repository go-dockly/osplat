#+build !windows
package workflow

import "core:sys/posix"

// This process at the head of a group of its own: everything it starts
// (the collector, ffmpeg, COLMAP, the training) is in it, so one signal to
// the group stops them all.
@(private)
own_group :: proc() {
	posix.setpgid(0, 0)
}

// Asks the group of the process `pid` to stop, or, `now`, makes it.
@(private)
stop_group :: proc(pid: int, now: bool) {
	sig := posix.Signal.SIGKILL if now else posix.Signal.SIGTERM
	// it may not have made its group yet
	if posix.killpg(posix.pid_t(pid), sig) != .OK do posix.kill(posix.pid_t(pid), sig)
}
