package collector

// What the stages share: errors, JSON files, running a program, finding
// videos, and numbers printed the way state.json's fingerprints need them.

import "core:crypto/hash"
import "core:encoding/hex"
import "core:encoding/json"
import "core:fmt"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:time"

// What went wrong, for a person; nil: nothing.
Error :: union {string}

@(private)
fail :: proc(format: string, args: ..any) -> Error {
	return fmt.aprintf(format, ..args)
}

@(private)
why :: proc(err: Error) -> string {
	return err.(string) or_else ""
}

@(private)
join :: proc(parts: ..string) -> string {
	return strings.join(parts, "/")
}

// ---- files

@(private)
read_json :: proc(path: string, into: ^$T) -> Error {
	data, err := os.read_entire_file(path, context.allocator)
	if err != nil do return fail("%s: %v", path, err)
	defer delete(data)
	if jerr := json.unmarshal(data, into); jerr != nil do return fail("%s: %v (fix or delete it)", path, jerr)
	return nil
}

// Beside the file first, then in its place: a run broken off leaves the old one.
@(private)
write_json :: proc(path: string, value: any) -> Error {
	data, jerr := json.marshal(value, {pretty = true, use_spaces = true, spaces = 2, sort_maps_by_key = true})
	if jerr != nil do return fail("%s: %v", path, jerr)
	defer delete(data)
	tmp := strings.concatenate({path, ".tmp"})
	defer delete(tmp)
	return replace_file(tmp, path, {string(data), "\n"})
}

@(private)
replace_file :: proc(tmp, path: string, parts: []string) -> Error {
	text := strings.concatenate(parts)
	defer delete(text)
	write_text(tmp, text) or_return
	if err := os.rename(tmp, path); err != nil do return fail("%s: %v", path, err)
	return nil
}

@(private)
write_text :: proc(path, text: string) -> Error {
	if err := os.write_entire_file(path, text); err != nil do return fail("%s: %v", path, err)
	return nil
}

@(private)
read_text :: proc(path: string) -> (text: string, err: Error) {
	data, rerr := os.read_entire_file(path, context.allocator)
	if rerr != nil do return "", fail("%s: %v", path, rerr)
	return string(data), nil
}

@(private)
make_dir :: proc(path: string) -> Error {
	if err := os.make_directory_all(path); err != nil && !os.is_dir(path) do return fail("%s: %v", path, err)
	return nil
}

@(private)
now :: proc() -> string {
	return time.time_to_rfc3339(time.now()) or_else ""
}

// ---- programs

// Runs cmd to its end. What it wrote to stderr goes through a file without a
// name, not a second pipe: neither can fill up while the other is read.
@(private)
capture :: proc(cmd: ..string) -> (out, errs: string, err: Error) {
	log, lerr := os.create_temp_file("", "osplat-*.log")
	if lerr != nil do return "", "", fail("no temporary file: %v", lerr)
	defer os.close(log)
	os.remove(os.name(log))
	r, w, perr := os.pipe()
	if perr != nil do return "", "", fail("a pipe: %v", perr)
	defer os.close(r)
	p, serr := os.process_start({command = cmd, stdout = w, stderr = log})
	os.close(w) // the program's now: reading ends when it does
	if serr != nil do return "", "", fail("cannot run %s: %v", cmd[0], serr)
	out = read_to_end(r)
	st, werr := os.process_wait(p)
	size, _ := os.file_size(log)
	said := make([]u8, max(size, 0))
	n, _ := os.read_at(log, said, 0)
	errs = string(said[:n])
	if werr != nil do return out, errs, fail("%s: %v", cmd[0], werr)
	if !st.exited || st.exit_code != 0 do return out, errs, fail("%s: exit code %d: %s", cmd[0], st.exit_code, last_line(errs))
	return out, errs, nil
}

@(private)
read_to_end :: proc(f: ^os.File) -> string {
	out: [dynamic]u8
	buf: [32 * 1024]u8
	for {
		n, err := os.read(f, buf[:])
		if n > 0 do append(&out, ..buf[:n])
		if err != nil || n <= 0 do break
	}
	return string(out[:])
}

@(private)
last_line :: proc(s: string) -> string {
	t := strings.trim_space(s)
	return t[strings.last_index_byte(t, '\n') + 1:]
}

// ---- videos

VIDEO_EXTENSIONS := []string{".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm", ".mpg", ".mpeg", ".mts", ".m2ts", ".3gp"}

is_video :: proc(path: string) -> bool {
	return slice.contains(VIDEO_EXTENSIONS, strings.to_lower(os.ext(path), context.temp_allocator))
}

Video :: struct {
	path: string,
	rel:  string, // from the folder asked for, with /: the name of its record
}

// The videos under a folder, by name, or the one video. Folders named
// historical are left out unless asked for: archival footage does not belong
// in a modern reconstruction.
find_videos :: proc(input: string, historical := false, recursive := true) -> (videos: []Video, err: Error) {
	info, serr := os.stat(input, context.temp_allocator)
	if serr != nil do return nil, fail("%s: %v", input, serr)
	out: [dynamic]Video
	if info.type != .Directory {
		if !is_video(input) do return nil, fail("not a video or a directory: %s", input)
		append(&out, Video{strings.clone(input), strings.clone(os.base(input))})
		return out[:], nil
	}
	walk :: proc(dir, rel: string, historical, recursive: bool, out: ^[dynamic]Video) -> Error {
		entries, derr := os.read_all_directory_by_path(dir, context.temp_allocator)
		if derr != nil do return fail("%s: %v", dir, derr)
		for e in entries {
			path := join(dir, e.name)
			name := strings.clone(e.name) if rel == "" else join(rel, e.name)
			#partial switch e.type {
			case .Directory:
				if recursive && (historical || !strings.equal_fold(e.name, "historical")) do walk(path, name, historical, recursive, out) or_return
			case .Regular:
				if is_video(e.name) do append(out, Video{path, name})
			}
		}
		return nil
	}
	root := strings.trim_right(input, "/")
	walk(root if root != "" else "/", "", historical, recursive, &out) or_return
	slice.sort_by(out[:], proc(a, b: Video) -> bool {return a.rel < b.rel})
	return out[:], nil
}

// ---- numbers

// The shortest text that reads back as x.
@(private)
shortest :: proc(x: f64) -> string {
	return digits(x, -1)
}

// x to so many significant digits (C's %.*g). The fingerprints in state.json
// are made of these: another way to write a number would do every stage again.
@(private)
digits :: proc(x: f64, precision: int) -> string {
	buf: [64]u8
	return strings.clone(strconv.write_float(buf[:], x, 'g', precision, 64, flags = {}))
}

@(private)
fingerprint :: proc(parts: ..string) -> string {
	return short_hash(strings.join(parts, "\x00", context.temp_allocator), 8)
}

@(private)
short_hash :: proc(text: string, bytes: int) -> string {
	sum: [32]u8
	hash.hash_string_to_buffer(.SHA256, text, sum[:])
	return string(hex.encode(sum[:bytes]) or_else nil)
}

@(private)
rounded :: proc(since: time.Tick, to := time.Second) -> time.Duration {
	return time.duration_round(time.tick_since(since), to)
}

// "250ms", "1.5s", "1m30s": the --interval and the manifest's record of it,
// which fmt prints back the same way.
@(private)
parse_duration :: proc(text: string) -> (d: time.Duration, ok: bool) {
	rest := text
	if rest == "0" do return 0, true
	if rest == "" do return
	total: f64
	for rest != "" {
		n := 0
		for n < len(rest) && (rest[n] == '.' || rest[n] >= '0' && rest[n] <= '9') do n += 1
		v := strconv.parse_f64(rest[:n]) or_return
		rest = rest[n:]
		u := 0
		for u < len(rest) && rest[u] != '.' && (rest[u] < '0' || rest[u] > '9') do u += 1
		unit: time.Duration
		switch rest[:u] {
		case "ns":             unit = time.Nanosecond
		case "us", "µs", "μs": unit = time.Microsecond
		case "ms":             unit = time.Millisecond
		case "s":              unit = time.Second
		case "m":              unit = time.Minute
		case "h":              unit = time.Hour
		case:                  return
		}
		total += v * f64(unit)
		rest = rest[u:]
	}
	return time.Duration(total + 0.5), true
}

@(private)
percentile :: proc(values: []f64, p: f64) -> f64 {
	if len(values) == 0 do return 0
	v := slice.clone(values, context.temp_allocator)
	slice.sort(v)
	return v[int(p * f64(len(v) - 1) + 0.5)]
}
