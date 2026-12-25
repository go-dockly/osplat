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

// The mesh is trained on the splats: of the training's flags only what says which
// photos judge it & at what size is its too.
@(test)
the_mesh_after_the_splat :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	o, ok := parse({"v", "--", "--max-splats", "5", "--photo-exposure", "--photo-poses", "--hold-out-video", "DJI_0004", "--photo-size", "960", "--photo-sky"})
	testing.expect(t, ok)
	testing.expect_value(t, o.mesh_steps, MESH_STEPS)
	f := mesh_flags(o, "M")
	testing.expect(t, has(f, "--colmap", "M") && has(f, "--recipe", "triangles") && has(f, "--train", "15000") && slice.contains(f, "--tri-copy") && has(f, "--tri-around", "1"))
	testing.expect(t, has(f, "--hold-out-video", "DJI_0004") && has(f, "--photo-size", "960") && slice.contains(f, "--photo-sky"))
	testing.expect(t, !slice.contains(f, "--max-splats") && !slice.contains(f, "--photo-exposure") && !slice.contains(f, "--photo-poses"))
	// how long: a quick look is quick, a longer run or a capture's 5,000 steps ask for the usual
	for c in ([]struct{args: []string, want: int}{
		{{"v", "--steps", "7000"}, 3500}, {{"v", "--steps", "60000"}, 15000}, {{"v", "--start", "x.ply"}, 15000}, {{"v", "--no-mesh"}, 0},
		{{"v", "--mesh-steps", "0"}, 0}, {{"v", "--mesh-steps", "30000", "--steps", "7000"}, 30000},
	}) {
		o, ok = parse(c.args)
		testing.expectf(t, ok && o.mesh_steps == c.want, "%v: %d", c.args, o.mesh_steps)
	}
	o, _ = parse({"v", "--steps", "7000"})
	testing.expect(t, !slice.contains(mesh_flags(o, "M"), "--tri-around"))
	_, ok = parse({"v", "--mesh-steps", "many"})
	testing.expect(t, !ok)
	testing.expect(t, has(view_flags({}, "", "W", "a.glb"), "--mesh", "a.glb") && !slice.contains(view_flags({}, "", "W", ""), "--mesh"))
}

// made_with.txt is what decides whether hours of training are done again: the
// mesh's flags must not be in it.
@(test)
the_mesh_does_not_train_the_splat_again :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	a, _ := parse({"v"})
	b, _ := parse({"v", "--no-mesh"})
	testing.expect(t, slice.equal(train_flags(a, "M", "S.ply"), train_flags(b, "M", "S.ply")))
}
