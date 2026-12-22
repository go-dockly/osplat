package workflow

import "core:fmt"
import "core:os"
import "core:strings"

import "../progress"

@(private)
step :: proc(n: int, what: string) {
	fmt.printfln("\n==== %d %s", n, what)
}

@(private)
failed :: proc(what: string) -> int {
	fmt.eprintfln("\nmake: %s failed (above). Once that is fixed, the same command goes on from here.", what)
	return 1
}

@(private)
say :: proc(cmd: []string) {
	fmt.print("$")
	for a in cmd do fmt.printf(" \"%s\"" if a == "" || strings.contains_any(a, " ;()'") else " %s", a)
	fmt.println()
}

// Runs cmd with this program's input and output; true if it exited 0.
@(private)
run :: proc(cmd: []string) -> bool {
	say(cmd)
	p, err := os.process_start({command = cmd, stdin = os.stdin, stdout = os.stdout, stderr = os.stderr})
	if err != nil {
		fmt.eprintfln("make: %s: %v", cmd[0], err)
		return false
	}
	st, werr := os.process_wait(p)
	return werr == nil && st.exited && st.exit_code == 0
}

// As run, with what it says also in the file at log (after what is there, to
// go on with a run).
@(private)
run_logged :: proc(cmd: []string, log: string, append_to: bool) -> bool {
	say(cmd)
	flags := os.O_WRONLY | os.O_CREATE | (os.O_APPEND if append_to else os.O_TRUNC)
	f, ferr := os.open(log, flags, os.Permissions_Read_All + {.Write_User})
	if ferr != nil {
		fmt.eprintfln("make: %s: %v", log, ferr)
		return false
	}
	defer os.close(f)
	r, w, perr := os.pipe()
	if perr != nil {
		fmt.eprintfln("make: a pipe: %v", perr)
		return false
	}
	defer os.close(r)
	p, err := os.process_start({command = cmd, stdin = os.stdin, stdout = w, stderr = w})
	os.close(w) // the child's now: reading ends when it does
	if err != nil {
		fmt.eprintfln("make: %s: %v", cmd[0], err)
		return false
	}
	buf: [4096]u8
	line: [dynamic]u8 // progress lines pass on but stay out of the log, so it is written line by line
	defer delete(line)
	for {
		n, rerr := os.read(r, buf[:])
		if n > 0 {
			os.write(os.stdout, buf[:n])
			for c in buf[:n] {
				append(&line, c)
				if c != '\n' do continue
				if !progress.is_event(string(line[:])) do os.write(f, line[:])
				clear(&line)
			}
		}
		if rerr != nil || n <= 0 do break
	}
	if len(line) > 0 && !progress.is_event(string(line[:])) do os.write(f, line[:])
	st, werr := os.process_wait(p)
	return werr == nil && st.exited && st.exit_code == 0
}

// What cmd prints, trimmed; "" if it failed.
@(private)
said :: proc(cmd: ..string) -> string {
	st, out, errs, err := os.process_exec({command = cmd}, context.allocator)
	if err != nil || st.exit_code != 0 {
		fmt.eprintf("%s", string(errs))
		return ""
	}
	return strings.trim_space(string(out))
}

// Whether a program is there to run; says what to install if not.
@(private)
can_run :: proc(cmd: ..string) -> bool {
	_, _, _, err := os.process_exec({command = cmd}, context.allocator)
	if err == nil do return true
	fmt.eprintfln("make: cannot run %s: brew install ffmpeg colmap", cmd[0])
	return false
}

// The collector beside osplat, built from collector/ when it is missing or
// older than its sources.
@(private)
find_collector :: proc(home: string) -> (path: string, ok: bool) {
	dir := fmt.aprintf("%s/collector", home)
	path = fmt.aprintf("%s/collector", dir)
	built, err := os.stat(path, context.allocator)
	stale := err != nil
	if entries, derr := os.read_all_directory_by_path(dir, context.allocator); derr == nil {
		for e in entries do if strings.has_suffix(e.name, ".go") && !strings.has_suffix(e.name, "_test.go") {
			if err == nil && e.modification_time._nsec > built.modification_time._nsec do stale = true
		}
	} else if stale {
		fmt.eprintfln("make: no collector in %s: run osplat from its own folder (the repository), where collector/ is", dir)
		return
	}
	if !stale do return path, true
	fmt.println("building the collector (once)")
	st, _, errs, berr := os.process_exec({command = {"go", "build", "-o", "collector", "."}, working_dir = dir}, context.allocator)
	if berr != nil {
		if err == nil do return path, true // an older one works
		fmt.eprintln("make: Go is needed once, to build the collector: brew install go")
		return
	}
	if st.exit_code != 0 {
		fmt.eprintfln("make: go build in %s failed:\n%s", dir, string(errs))
		return
	}
	return path, true
}
