package collector

import "core:fmt"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:time"

import "../progress"

// Runs the colmap binary one stage at a time. Its log (thousands of lines)
// goes to <out>/logs/<stage>.log; the terminal gets one progress line every
// few seconds and, on failure, the log's tail.
@(private)
Colmap :: struct {
	bin:     string,
	log_dir: string,
}

@(private)
LOG_TAIL :: 15

@(private)
stage_line :: proc(stage: string, format: string, args: ..any) {
	fmt.printfln("  %-12s %s", stage, fmt.tprintf(format, ..args))
}

// How far a line says COLMAP is: "[12/418]" (extraction, sequential matching,
// mapping), or "[3/9, 7/9]" (exhaustive matching, block row and column),
// counted as blocks of the square, row by row.
@(private)
Count :: struct {
	done, total: int,
	blocks:      bool,
}

@(private)
colmap_count :: proc(line: string) -> (c: Count, ok: bool) {
	pair :: proc(rest: ^string) -> (a, b: int, ok: bool) {
		a = take_int(rest) or_return
		take_literal(rest, "/") or_return
		b = take_int(rest) or_return
		return a, b, true
	}
	rest := line
	for skip_past(&rest, "[") {
		r := rest
		row, rows := pair(&r) or_continue
		if take_literal(&r, "]") do return {row, rows, false}, true
		take_literal(&r, ",") or_continue
		col, cols := pair(&r) or_continue
		if take_literal(&r, "]") do return {(row - 1) * cols + col, rows * cols, true}, true
	}
	return
}

@(private)
count_text :: proc(c: Count) -> string {
	if !c.blocks do return fmt.tprintf("%d/%d", c.done, c.total)
	return fmt.tprintf("block %d/%d (%.0f%%)", c.done, c.total, 100 * f64(c.done) / f64(max(c.total, 1)))
}

// stage: a literal, as progress keeps it.
@(private)
colmap_run :: proc(c: Colmap, stage: string, args: ..string) -> Error {
	make_dir(c.log_dir) or_return
	log_path := fmt.aprintf("%s/%s.log", c.log_dir, stage)
	log, lerr := os.create(log_path)
	if lerr != nil do return fail("%s: %v", log_path, lerr)
	defer os.close(log)
	cmd := slice.concatenate([][]string{{c.bin}, args})
	fmt.fprintfln(log, "$ %s", strings.join(cmd, " "))
	stage_line(stage, "colmap %s", args[0])
	progress.count(stage, 0, 0)

	r, w, perr := os.pipe()
	if perr != nil do return fail("%s: a pipe: %v", stage, perr)
	defer os.close(r)
	start := time.tick_now()
	p, serr := os.process_start({command = cmd, stdout = w, stderr = w})
	os.close(w) // colmap's now: reading ends when it does
	if serr != nil do return fail("%s: cannot run %s: %v", stage, c.bin, serr)

	tail: [dynamic]string
	line: [dynamic]u8
	defer delete(line)
	said := start
	buf: [32 * 1024]u8
	for more := true; more; {
		n, rerr := os.read(r, buf[:])
		more = rerr == nil && n > 0
		if n > 0 do os.write(log, buf[:n])
		take :: proc(line: ^[dynamic]u8, tail: ^[dynamic]string, stage: string, start: time.Tick, said: ^time.Tick) {
			text := strings.trim_right(string(line[:]), "\r\n")
			if len(tail) == LOG_TAIL {
				delete(tail[0])
				ordered_remove(tail, 0)
			}
			append(tail, strings.clone(text))
			if count, ok := colmap_count(text); ok {
				progress.count(stage, count.done, count.total)
				if time.tick_since(said^) > 10 * time.Second {
					stage_line("", "%s after %v", count_text(count), rounded(start))
					said^ = time.tick_now()
				}
			}
			clear(line)
		}
		for b in buf[:max(n, 0)] {
			append(&line, b)
			if b == '\n' do take(&line, &tail, stage, start, &said)
		}
		if !more && len(line) > 0 do take(&line, &tail, stage, start, &said)
	}
	st, werr := os.process_wait(p)
	if werr != nil || !st.exited || st.exit_code != 0 {
		return fail("%s failed (exit code %d); log: %s\n%s", stage, st.exit_code, log_path, strings.join(tail[:], "\n"))
	}
	stage_line("", "done in %v", rounded(start))
	return nil
}

@(private)
colmap_version :: proc(c: Colmap) -> string {
	out, errs, _ := capture(c.bin, "-h")
	for text in ([]string{out, errs}) {
		rest := text
		for line in strings.split_lines_iterator(&rest) do if strings.has_prefix(line, "COLMAP") do return strings.trim_space(line)
	}
	return ""
}

// One reconstruction, from colmap model_analyzer.
Model_Stats :: struct {
	path:              string,
	registered:        int,
	points:            int,
	reprojection_px:   f64,
	mean_track_length: f64,
}

@(private)
parse_model_stats :: proc(log: string) -> (s: Model_Stats, err: Error) {
	registered, ok := number_after(log, "Registered images:")
	if !ok do return s, fail("model_analyzer printed no image count")
	points, _ := number_after(log, " Points:")
	s.registered, s.points = int(registered), int(points)
	s.reprojection_px, _ = number_after(log, "Mean reprojection error:")
	s.mean_track_length, _ = number_after(log, "Mean track length:")
	return s, nil
}

// Best first: the one that holds more images, then the smaller error.
@(private)
sort_models :: proc(models: []Model_Stats) {
	slice.stable_sort_by(models, proc(a, b: Model_Stats) -> bool {
		return a.registered > b.registered if a.registered != b.registered else a.reprojection_px < b.reprojection_px
	})
}

// The reconstructions a mapper wrote under dir (dir/0, dir/1, ...), best first.
@(private)
colmap_models :: proc(c: Colmap, dir: string) -> (models: []Model_Stats, err: Error) {
	entries, derr := os.read_all_directory_by_path(dir, context.allocator)
	if derr != nil do return nil, fail("%s: %v", dir, derr)
	slice.sort_by(entries, proc(a, b: os.File_Info) -> bool {return a.name < b.name})
	out: [dynamic]Model_Stats
	for e in entries {
		path := join(dir, e.name)
		if e.type != .Directory || !os.exists(join(path, "cameras.bin")) && !os.exists(join(path, "cameras.txt")) do continue
		said, errs := capture(c.bin, "model_analyzer", "--path", path) or_return
		s := parse_model_stats(strings.concatenate({said, "\n", errs})) or_return // glog writes to stderr
		s.path = path
		append(&out, s)
	}
	sort_models(out[:])
	return out[:], nil
}

// One line of cameras.txt. cpu/colmap.odin reads only the undistorted
// pinholes training takes; this is the camera before that.
Camera :: struct {
	model:  string,
	width:  int,
	height: int,
	params: []f64,
}

@(private)
parse_cameras :: proc(text: string) -> (cameras: []Camera, err: Error) {
	out: [dynamic]Camera
	rest := text
	for line in strings.split_lines_iterator(&rest) {
		f := strings.fields(line, context.temp_allocator)
		if len(f) == 0 || strings.has_prefix(f[0], "#") do continue
		if len(f) < 5 do return nil, fail("cameras.txt: short line %q", line)
		w, wok := strconv.parse_int(f[2])
		h, hok := strconv.parse_int(f[3])
		params := make([]f64, len(f) - 4)
		pok := true
		for &p, i in params {
			ok: bool
			p, ok = strconv.parse_f64(f[4 + i])
			pok &&= ok
		}
		if !wok || !hok || !pok do return nil, fail("cameras.txt: %q", line)
		append(&out, Camera{strings.clone(f[1]), w, h, params})
	}
	return out[:], nil
}

// Rewrites a binary model in place as text: Brush reads COLMAP 4's text
// models, and text is what a person can check.
@(private)
colmap_to_text :: proc(c: Colmap, stage, model: string) -> Error {
	tmp := strings.concatenate({model, ".txt.tmp"})
	os.remove_all(tmp)
	make_dir(tmp) or_return
	colmap_run(c, stage, "model_converter", "--input_path", model, "--output_path", tmp, "--output_type", "TXT") or_return
	if err := os.remove_all(model); err != nil do return fail("%s: %v", model, err)
	if err := os.rename(tmp, model); err != nil do return fail("%s: %v", model, err)
	return nil
}
