package workflow

import "core:slice"
import "core:os"
import "core:strings"
import "core:testing"

@(private = "file")
has :: proc(flags: []string, name, value: string) -> bool {
	for f, i in flags do if f == name && i + 1 < len(flags) && flags[i + 1] == value do return true
	return false
}

@(test)
names_from_the_input :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	o, ok := parse({"flights/DJI_0003.MP4"})
	place(&o, false)
	testing.expect(t, ok && o.out == "DJI_0003.ply" && o.work == "flights/DJI_0003_osplat" && o.steps == STEPS)
	o, ok = parse({"missions/home/", "--start", "export.ply"})
	place(&o, true)
	testing.expect(t, ok && o.out == "home.ply" && o.work == "missions/home" && o.steps == STEPS_START)
	testing.expect_value(t, beside("a/home.ply", "_baked.ply"), "a/home_baked.ply")
}

@(test)
flags_after_the_dashes :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	o, ok := parse({"v", "--steps", "7", "--", "--max-splats", "5", "--sh-degree", "1"})
	testing.expect(t, ok)
	f := train_flags(o, "M", "S.ply")
	testing.expect(t, has(f, "--colmap", "M") && has(f, "--train", "7") && has(f, "--export", "S.ply") && has(f, "--max-splats", "5"))
	testing.expect(t, has(f, "--sh-degree", "1") && !has(f, "--sh-degree", "3") && !slice.contains(f, "--bake-repair"))
	o, _ = parse({"v", "--start", "x.ply"})
	f = train_flags(o, "M", "S.ply")
	testing.expect(t, has(f, "--recipe", "mcmc") && slice.contains(f, "x.ply") && !slice.contains(f, "--from-points"))
	_, ok = parse({"v", "w"})
	testing.expect(t, !ok, "two inputs")
}

// In metres the collector's limits; without a scale they follow the flight;
// without an alignment nothing is cropped.
@(test)
the_crop :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	f, cut := clean_flags({alignment = Alignment{true, 30}}, -1)
	testing.expect(t, cut == "ellipse,0,0,36,36,0" && has(f, "--cut", cut) && has(f, "--max-size", "2") && has(f, "--min-opacity", "0.05") && has(f, "--attached", "0.75"))
	f, cut = clean_flags({alignment = Alignment{false, 5}}, -1)
	testing.expect(t, cut == "ellipse,0,0,6,6,0" && has(f, "--max-size", "0.3"))
	f, cut = clean_flags({}, -1)
	testing.expect(t, cut == "" && len(f) == 2)
	f, cut = clean_flags({alignment = Alignment{true, 30}}, 0)
	testing.expect(t, cut == "" && has(f, "--max-size", "2"))
	_, cut = clean_flags({alignment = Alignment{true, 30}}, 20)
	testing.expect_value(t, cut, "ellipse,0,0,20,20,0")
}

// Another list of photos held out is another training, though its name is the
// same; the flags alone do not say so.
@(test)
a_changed_hold_out_list_trains_again :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	dir, derr := os.make_directory_temp("", "osplat-test-*", context.temp_allocator)
	testing.expect(t, derr == nil)
	defer os.remove_all(dir)
	list := strings.concatenate({dir, "/held.txt"})
	train := []string{"--photo-exposure", "--hold-out", list}
	testing.expect_value(t, hold_out_file(train), list)
	testing.expect_value(t, hold_out_file({"--hold-out-video", "DJI_0004"}), "")
	_ = os.write_entire_file(list, "a.jpg\n")
	was := stamp(train, "", "", hold_out_file(train))
	testing.expect_value(t, stamp(train, "", "", hold_out_file(train)), was)
	_ = os.write_entire_file(list, "a.jpg\nb.jpg\n")
	testing.expect(t, stamp(train, "", "", hold_out_file(train)) != was)
}
