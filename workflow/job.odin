package workflow

// A program run beside a window: started, looked at once a frame without
// waiting, stopped. What it says is split into its progress events and the
// last lines of the rest. Used for `osplat make`, for another osplat opened
// on a file, and for the system's file dialogs.
//
// Its output goes through a file, not a pipe: a file never fills up or
// breaks, so the program does not care whether anyone still reads. The file
// has no name (removed once open), so nothing is left behind.

import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:strings"
import "core:time"

import "../collector"
import "../progress"

JOB_LINES :: 200               // of its output kept
JOB_PATIENCE :: 5 * time.Second // between asking it to stop and making it

Job :: struct {
	process:  os.Process,
	started:  bool,
	running:  bool,
	ok:       bool, // it ended by itself, with exit code 0
	stopping: bool,
	asked:    time.Tick, // when it was asked to stop
	out:      ^os.File,
	at:       i64, // read up to here
	partial:  [dynamic]u8,
	lines:    [dynamic]string,
}

// Starts cmd, asking it for progress.
job_start :: proc(cmd: []string) -> (j: Job, err: string) {
	w, werr := os.create_temp_file("", "osplat-*.log")
	if werr != nil do return j, fmt.tprintf("no temporary file: %v", werr)
	defer os.close(w)
	path := strings.clone(os.name(w), context.temp_allocator)
	r, rerr := os.open(path)
	os.remove(path)
	if rerr != nil do return j, fmt.tprintf("%s: %v", path, rerr)
	env, eerr := os.environ(context.temp_allocator)
	if eerr != nil {
		os.close(r)
		return j, fmt.tprintf("the environment: %v", eerr)
	}
	asking := make([dynamic]string, context.temp_allocator)
	for v in env do if !strings.has_prefix(v, progress.ENV + "=") do append(&asking, v)
	append(&asking, progress.ENV + "=1")
	p, perr := os.process_start({command = cmd, env = asking[:], stdout = w, stderr = w})
	if perr != nil {
		os.close(r)
		return j, fmt.tprintf("cannot run %s: %v", cmd[0], perr)
	}
	return {process = p, started = true, running = true, out = r}, ""
}

// What it said since the last look: the events, in the temporary allocator;
// other lines go to j.lines. After it ended, one last look has been taken.
job_poll :: proc(j: ^Job) -> []progress.Event {
	if !j.running do return nil
	st, werr := os.process_wait(j.process, 0)
	ended := werr != .Timeout // before reading, so that nothing said is missed
	events := make([dynamic]progress.Event, context.temp_allocator)
	buf: [16 * 1024]u8
	for {
		n, _ := os.read_at(j.out, buf[:], j.at)
		if n <= 0 do break
		j.at += i64(n)
		for c in buf[:n] {
			if c == '\n' do job_line(j, &events)
			else if c != '\r' do append(&j.partial, c)
		}
	}
	if ended {
		if len(j.partial) > 0 do job_line(j, &events)
		j.running = false
		j.ok = werr == nil && st.exited && st.exit_code == 0 && !j.stopping
	} else if j.stopping && time.tick_since(j.asked) > JOB_PATIENCE {
		stop_group(j.process.pid, now = true)
	}
	return events[:]
}

@(private = "file")
job_line :: proc(j: ^Job, events: ^[dynamic]progress.Event) {
	line := string(j.partial[:])
	if e, ok := progress.parse(line, context.temp_allocator); ok {
		append(events, e)
	} else if strings.trim_space(line) != "" {
		if len(j.lines) >= JOB_LINES {
			delete(j.lines[0])
			ordered_remove(&j.lines, 0)
		}
		append(&j.lines, strings.clone(line))
	}
	clear(&j.partial)
}

// Asks a make and all it started to stop; job_poll sees it end. Training
// goes on from its last save the next time.
job_stop :: proc(j: ^Job) {
	if !j.running || j.stopping do return
	j.stopping, j.asked = true, time.tick_now()
	stop_group(j.process.pid, now = false)
}

// Stops it if it still runs, waiting at most JOB_PATIENCE.
job_stop_wait :: proc(j: ^Job) {
	if !j.running do return
	job_stop(j)
	if _, err := os.process_wait(j.process, JOB_PATIENCE); err == .Timeout {
		stop_group(j.process.pid, now = true)
		_, _ = os.process_wait(j.process)
	}
	j.running = false
}

// Frees what it said; a program still running goes on without us.
job_destroy :: proc(j: ^Job) {
	if j.out != nil do os.close(j.out)
	for l in j.lines do delete(l)
	delete(j.lines)
	delete(j.partial)
	j^ = {}
}

// ---- what a window asks before it starts a make

// The videos under a folder as the collector finds them, or 1 for a video;
// 0 for anything else.
count_videos :: proc(path: string) -> int {
	context.allocator = context.temp_allocator
	videos, _ := collector.find_videos(path)
	return len(videos)
}

// Where a window has make write the result of `input`: in the folder itself,
// or beside the video, where people look for it.
result_path :: proc(input: string, allocator := context.allocator) -> string {
	context.allocator = context.temp_allocator
	o := Options{input = input}
	info, err := os.stat(input, context.temp_allocator)
	is_dir := err == nil && info.type == .Directory
	place(&o, is_dir)
	dir := strings.trim_right(input, "/") if is_dir else os.dir(input)
	return fmt.aprintf("%s/%s", dir, o.out, allocator = allocator)
}

// What belongs to a splat that make wrote, by where make puts it: the folder
// its photos are in, and its mesh; "" for what is not there. A copy saved in
// the window (_cut) has the photos but not the mesh, which shows all of it.
beside_result :: proc(path: string, allocator := context.temp_allocator) -> (photos, mesh: string) {
	context.allocator = allocator
	dir := os.dir(path)
	name := strings.trim_suffix(path, filepath.ext(path))
	whole := strings.trim_suffix(name, "_cut")
	for d in ([]string{dir, fmt.aprintf("%s_osplat", whole)}) {
		if !os.is_dir(fmt.aprintf("%s/recon/undistorted", d)) do continue
		photos = strings.clone(d)
		break
	}
	glb := fmt.aprintf("%s.glb", name)
	if whole == name && glb != path && os.exists(glb) do mesh = glb
	return
}
