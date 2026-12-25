#+build !windows
package workflow

import "core:fmt"
import "core:os"
import "core:strings"
import "core:testing"
import "core:time"

import "../progress"

@(private = "file")
run_out :: proc(j: ^Job, limit := 10 * time.Second) -> (events: [dynamic]progress.Event) {
	t0 := time.tick_now()
	for j.running && time.tick_since(t0) < limit {
		append(&events, ..job_poll(j))
		time.sleep(5 * time.Millisecond)
	}
	return
}

@(test)
a_job_is_events_and_lines :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	// the event arrives in two writes, the last line has no end
	script := `echo first; printf '@@osplat {"stage":"tr'; sleep 0.05; printf 'ain","done":2,"total":9}\n'; echo "asked: $OSPLAT_PROGRESS" >&2; printf last`
	j, err := job_start({"/bin/sh", "-c", script})
	testing.expect(t, err == "", err)
	events := run_out(&j)
	testing.expect(t, len(events) == 1 && events[0].stage == "train" && events[0].done == 2 && events[0].total == 9)
	testing.expect_value(t, strings.join(j.lines[:], "|"), "first|asked: 1|last")
	testing.expect(t, !j.running && j.ok)
	job_destroy(&j)
}

@(test)
a_job_that_fails_or_is_not_there :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	j, err := job_start({"/bin/sh", "-c", "echo no; exit 3"})
	testing.expect(t, err == "", err)
	run_out(&j)
	testing.expect(t, !j.ok && len(j.lines) == 1)
	job_destroy(&j)
	_, err = job_start({"/nowhere/osplat"})
	testing.expect(t, err != "")
}

@(test)
a_stopped_job_ends :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	j, err := job_start({"/bin/sleep", "60"})
	testing.expect(t, err == "", err)
	t0 := time.tick_now()
	job_stop(&j)
	run_out(&j)
	testing.expect(t, !j.running && !j.ok && time.tick_since(t0) < 3 * time.Second)
	job_destroy(&j)
}

@(test)
what_a_window_is_told_of_the_input :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	dir, derr := os.make_directory_temp("", "osplat-test-*", context.temp_allocator)
	testing.expect(t, derr == nil)
	defer os.remove_all(dir)
	home := strings.concatenate({dir, "/home"})
	os.make_directory_all(strings.concatenate({home, "/videos"}))
	for f in ([]string{"/videos/A.MP4", "/videos/B.mov", "/videos/A.SRT"}) do _ = os.write_entire_file(strings.concatenate({home, f}), "x")
	testing.expect_value(t, count_videos(home), 2)
	testing.expect_value(t, count_videos(strings.concatenate({home, "/videos/A.MP4"})), 1)
	testing.expect_value(t, count_videos(strings.concatenate({home, "/videos/A.SRT"})), 0)
	testing.expect_value(t, count_videos("/nowhere"), 0)
	testing.expect_value(t, result_path(home), strings.concatenate({home, "/home.ply"}))
	testing.expect_value(t, result_path(strings.concatenate({home, "/videos/A.MP4"})), strings.concatenate({home, "/videos/A.ply"}))
}

@(test)
the_result_is_shown_as_make_shows_it :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	testing.expect_value(t, strings.join(view_flags({alignment = Alignment{true, 30}}, "ellipse,0,0,36,36,0", "home"), " "), "--tour --photos home --cut ellipse,0,0,36,36,0 --tour-radius 30")
	testing.expect_value(t, strings.join(view_flags({}, "", "home"), " "), "--tour --photos home")
}

// The photos & the mesh of a splat are found where make puts them.
@(test)
what_lies_beside_a_result :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	dir, err := os.make_directory_temp("", "osplat-beside-*", context.temp_allocator)
	testing.expect(t, err == nil)
	defer os.remove_all(dir)
	at :: proc(dir, name: string) -> string {return fmt.tprintf("%s/%s", dir, name)}
	os.make_directory_all(at(dir, "home/recon/undistorted"))
	os.make_directory_all(at(dir, "flight_osplat/recon/undistorted"))
	for f in ([]string{"home/home.glb", "flight.glb", "lone.ply"}) do testing.expect(t, os.write_entire_file(at(dir, f), "x") == nil)
	for c in ([]struct{path, photos, mesh: string}{
		{"home/home.ply", "home", "home/home.glb"},     // a folder of videos
		{"home/home_cut.ply", "home", ""},              // saved in the window: the mesh shows more
		{"flight.ply", "flight_osplat", "flight.glb"},  // one video
		{"flight_cut.spz", "flight_osplat", ""},
		{"lone.ply", "", ""},
		{"home/home.glb", "home", ""},                  // not beside itself
	}) {
		photos, mesh := beside_result(at(dir, c.path))
		testing.expectf(t, photos == (at(dir, c.photos) if c.photos != "" else ""), "%s: photos %q", c.path, photos)
		testing.expectf(t, mesh == (at(dir, c.mesh) if c.mesh != "" else ""), "%s: mesh %q", c.path, mesh)
	}
}
