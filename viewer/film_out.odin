package viewer

// Pictures to a video: raw frames down a pipe to ffmpeg, which `make` needs
// anyway. The video is written beside its place under another name & takes it
// when it is whole, so what lies there is never half a film.

import "core:fmt"
import "core:os"
import "core:slice"
import "core:strings"

import "../workflow"

Film_Out :: struct {
	path, part: string,
	process:    os.Process,
	pipe:       ^os.File, // into it
	errors:     ^os.File, // what it complains of
	open:       bool,     // it runs
}

@(private = "file")
Encoder :: struct {
	name: string,
	args: []string,
}

// The first of these that ffmpeg has. They are to look at & to cut further, so
// hardly anything is lost.
@(private = "file")
ENCODERS := []Encoder{
	{"libx264", {"-preset", "medium", "-crf", "16"}},
	{"h264_videotoolbox", {"-q:v", "75"}},
	{"libopenh264", {"-b:v", "40M"}},
	{"mpeg4", {"-q:v", "2"}},
}

// A window that was not started from a shell does not know where Homebrew is.
@(private = "file")
FFMPEG := []string{"ffmpeg", "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"}

// "" if it runs, else why not.
film_out_start :: proc(o: ^Film_Out, path: string, size: [2]int, fps: int) -> string {
	ffmpeg, encoder := "", Encoder{}
	for name in FFMPEG {
		state, out, _, err := os.process_exec({command = {name, "-hide_banner", "-encoders"}}, context.temp_allocator)
		if err != nil || !state.success do continue
		ffmpeg = name
		for e in ENCODERS do if strings.contains(string(out), fmt.tprintf(" %s ", e.name)) {
			encoder = e
			break
		}
		break
	}
	if ffmpeg == "" do return "Films need ffmpeg: brew install ffmpeg, then try again."
	if encoder.name == "" do return "This ffmpeg can write no video that everything plays: brew install ffmpeg."

	o^ = {path = strings.clone(path), part = fmt.aprintf("%s.part.mp4", path)}
	args := make([dynamic]string, context.temp_allocator)
	append(&args, ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats", "-y")
	append(&args, "-f", "rawvideo", "-pix_fmt", "rgba", "-s", fmt.tprintf("%dx%d", size.x, size.y), "-r", fmt.tprint(fps), "-i", "-", "-an")
	// what a screen shows, said so: players guess the colours of what is not marked
	append(&args, "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", encoder.name)
	append(&args, ..encoder.args)
	append(&args, "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", o.part)

	in_r, in_w, err := os.pipe()
	if err != nil do return fmt.tprintf("No pipe to ffmpeg: %v", err)
	err_r, err_w, err2 := os.pipe()
	if err2 != nil {
		os.close(in_r)
		os.close(in_w)
		return fmt.tprintf("No pipe from ffmpeg: %v", err2)
	}
	process, perr := os.process_start({command = args[:], stdin = in_r, stderr = err_w})
	os.close(in_r)
	os.close(err_w)
	o.pipe, o.errors, o.process = in_w, err_r, process
	if perr != nil {
		film_out_free(o)
		return fmt.tprintf("ffmpeg does not start: %v", perr)
	}
	workflow.write_to_the_dead(true)
	o.open = true
	return ""
}

// One frame, rows from the top. false: ffmpeg is gone, film_out_end says why.
film_out_frame :: proc(o: ^Film_Out, pixels: [][4]u8) -> bool {
	_, err := os.write(o.pipe, slice.to_bytes(pixels))
	return err == nil
}

// No more frames: ffmpeg finishes the file.
film_out_close :: proc(o: ^Film_Out) {
	if o.pipe != nil do os.close(o.pipe)
	o.pipe = nil
}

// After film_out_close: whether it is over, & "" if the film is in its place.
// It does not wait.
film_out_end :: proc(o: ^Film_Out) -> (over: bool, why: string) {
	state, err := os.process_wait(o.process, 0)
	if err == .Timeout || err == nil && !state.exited do return false, ""
	said := make([dynamic]u8, context.temp_allocator)
	for {
		part: [1024]u8
		n, rerr := os.read(o.errors, part[:])
		append(&said, ..part[:max(n, 0)])
		if rerr != nil || n <= 0 do break
	}
	defer film_out_free(o)
	if err != nil || !state.success {
		os.remove(o.part)
		line := strings.trim_space(string(said[:]))
		if i := strings.last_index_byte(line, '\n'); i >= 0 do line = line[i + 1:]
		return true, fmt.tprintf("ffmpeg could not write it: %s", line if line != "" else "it did not say why")
	}
	if rerr := os.rename(o.part, o.path); rerr != nil do return true, fmt.tprintf("The film is in %s: %v", o.part, rerr)
	return true, ""
}

// Stopped: nothing is left of it.
film_out_drop :: proc(o: ^Film_Out) {
	if !o.open do return
	_ = os.process_kill(o.process)
	film_out_close(o)
	_, _ = os.process_wait(o.process)
	os.remove(o.part)
	film_out_free(o)
}

@(private = "file")
film_out_free :: proc(o: ^Film_Out) {
	film_out_close(o)
	if o.errors != nil do os.close(o.errors)
	if o.open do workflow.write_to_the_dead(false)
	delete(o.path)
	delete(o.part)
	o^ = {}
}
