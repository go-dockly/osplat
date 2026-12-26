package ui

import "core:strings"
import "core:testing"

import "../workflow"

@(test)
durations :: proc(t: ^testing.T) {
	for c in ([]struct{s: f64, want: string}{{-3, "0 s"}, {59.4, "59 s"}, {59.6, "1 min"}, {3569, "59 min"}, {3600, "1 h 0 min"}, {7500, "2 h 5 min"}}) {
		testing.expect_value(t, duration(c.s), c.want)
	}
}

@(test)
counts :: proc(t: ^testing.T) {
	testing.expect_value(t, splat_count(572), "572")
	testing.expect_value(t, splat_count(45_678), "46 thousand")
	testing.expect_value(t, splat_count(999_600), "1.0 million")
	testing.expect_value(t, splat_count(8_540_000), "8.5 million")
}

@(test)
phases :: proc(t: ^testing.T) {
	for c in ([]struct{stage: string, want: Phase}{{"measure", .Frames}, {"matching", .Cameras}, {"mapping", .Cameras}, {"repair", .Training}, {"clean", .Finishing}, {"copy", .Mesh}, {"mesh", .Mesh}, {"holes", .Mesh}, {"report", .Mesh}}) {
		p, ok := phase_of(c.stage)
		testing.expectf(t, ok && p == c.want, "%s: %v", c.stage, p)
	}
	_, ok := phase_of("checkpoint")
	testing.expect(t, !ok)
}

@(test)
numbers :: proc(t: ^testing.T) {
	for c in ([]struct{n: int, want: string}{{0, "0"}, {999, "999"}, {7000, "7,000"}, {30_050, "30,050"}, {1_234_567, "1,234,567"}}) {
		testing.expect_value(t, thousands(c.n), c.want)
	}
}

// What the interface asks for is what make understands, as it was meant.
@(test)
setups_are_make_commands :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	s := Start{input = "/a b/home", setup = setup_default()}
	plain := make_command(s, "/a b/home/home.ply")
	testing.expect_value(t, command_line(plain), "make '/a b/home' --out '/a b/home/home.ply'")
	o, ok := workflow.parse(plain[1:])
	testing.expect(t, ok && o.steps == FULL_STEPS && o.radius == -1 && o.mesh_steps > 0 && len(o.train) == 0)

	s.setup = {steps = QUICK_STEPS, clips = .Loops, rate = .Eight, crop = .Radius, radius = 12, on = {.Exposure, .Poses, .Sky, .All_Photos, .Redo}, sharp = true, max_splats = 3_000_000}
	s.more = "  --photo-lr 0.5 "
	o, ok = workflow.parse(make_command(s, "h.ply")[1:])
	testing.expect(t, ok && o.steps == 7000 && o.matcher == "loops" && o.interval == "125ms" && o.radius == 12 && o.mesh_steps == 0 && o.redo)
	testing.expect_value(t, strings.join(o.train, " "), "--photo-exposure --photo-poses --photo-sky --all-photos --photo-size 2560 --max-splats 3000000 --photo-lr 0.5")

	// a capture has its own steps & count
	s.capture, s.more = "brush.ply", ""
	s.setup = setup_default()
	s.setup.crop, s.setup.steps, s.setup.max_splats = .None, QUICK_STEPS, 3_000_000
	o, ok = workflow.parse(make_command(s, "h.ply")[1:])
	testing.expect(t, ok && o.start == "brush.ply" && o.steps == workflow.STEPS_START && o.radius == 0 && len(o.train) == 0)
}

@(test)
shells_take_it_as_one_word :: proc(t: ^testing.T) {
	testing.expect_value(t, command_line({"make", "it's here", "", "a-b_c/d.ply", "Zuhause Süd"}), `make 'it'\''s here' '' a-b_c/d.ply 'Zuhause Süd'`)
}

@(test)
the_search_finds :: proc(t: ^testing.T) {
	v := View{screen = .Scene, scene = {splats = 10, triangles = 5, has_colour = true, erase = {possible = true, photos = true}}}
	for c in ([]struct{typed: string, want: Action}{
		{"crop", Set_Tool.Trim}, {"mesh", Set_Show.Mesh}, {"floaters", Set_Tool.Haze}, {"sh", Command.Colour}, {"spherical", Command.Colour},
		{"export", Set_Tool.Save}, {"TOUR", Command.Tour}, {"delete", Set_Tool.Remove}, {"undo", nil}, {"video", Set_Tool.Film}, {"turntable", Use_Move.Circle}, {"train", nil}, {"nonsense", nil},
	}) {
		found := search(v, c.typed)
		if c.want == nil do testing.expectf(t, len(found) == 0, "%s: %v", c.typed, found[0].name if len(found) > 0 else "")
		else do testing.expectf(t, len(found) > 0 && found[0].action == c.want, "%s: %v", c.typed, found[0].name if len(found) > 0 else "nothing")
	}
	testing.expect(t, len(search(v, "")) > 12)
	testing.expect(t, len(search({screen = .Start}, "brightness")) == 0, "nothing to train on yet")
	testing.expect(t, len(search({screen = .Start, start = {input = "a"}}, "photo-exposure")) == 1)
}

// Every tool, view and option can be found, under a name of its own.
@(test)
nothing_is_left_out :: proc(t: ^testing.T) {
	names: map[string]bool
	defer delete(names)
	for f in FEATURES {
		testing.expectf(t, f.name not_in names, "%s twice", f.name)
		names[f.name] = true
	}
	for x in Tool do if x != .Look {
		_, ok := feature_of(Set_Tool(x))
		testing.expectf(t, ok, "%v", x)
	}
	for x in Show {
		_, ok := feature_of(Set_Show(x))
		testing.expectf(t, ok, "%v", x)
	}
	for x in Option {
		_, ok := feature_of(Flip(x))
		testing.expectf(t, ok, "%v", x)
	}
}

@(test)
times_ago :: proc(t: ^testing.T) {
	for c in ([]struct{s: i64, want: string}{{-5, "just now"}, {89, "just now"}, {120, "2 minutes ago"}, {4000, "an hour ago"}, {3 * 3600, "3 hours ago"}, {30 * 3600, "yesterday"}, {5 * 86400, "5 days ago"}, {30 * 86400, "4 weeks ago"}}) {
		testing.expect_value(t, ago(c.s), c.want)
	}
}

@(test)
film_can_do_what_it_can :: proc(t: ^testing.T) {
	can :: proc(v: View, a: Action) -> bool {
		for f in FEATURES do if f.action == a do return available(v, f)
		return false
	}
	v := View{screen = .Scene, scene = {splats = 10, has_colour = true}}
	testing.expect(t, !can(v, Command.Film_Add) && !can(v, Command.Film_Undo), "another tool is in hand")
	v.scene.tool = .Film
	testing.expect(t, can(v, Command.Film_Add) && !can(v, Command.Film_Save), "nothing to play or save yet")
	times := []f32{0, 2}
	v.scene.film.times = times
	testing.expect(t, can(v, Command.Film_Save) && can(v, Command.Film_Play))
	v.scene.film.state = .Filming
	testing.expect(t, !can(v, Command.Film_Save) && !can(v, Command.Film_Add) && !can(v, Use_Move.Rise))
	mesh := View{screen = .Scene, scene = {triangles = 5, show = .Mesh}}
	testing.expect(t, can(mesh, Set_Tool.Film) && !can(mesh, Set_Tool.Haze), "a mesh alone can be filmed")
}
