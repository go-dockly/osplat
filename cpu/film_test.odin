package cpu

import "core:math"
import "core:math/linalg"
import "core:slice"
import "core:testing"

@(private = "file")
close :: proc(a, b: f32, by: f32 = 1e-4) -> bool {
	return abs(a - b) <= by * max(1, abs(a), abs(b))
}

@(private = "file")
same :: proc(a, b: Film_View, by: f32 = 1e-4) -> bool {
	return close(a.target.x, b.target.x, by) && close(a.target.y, b.target.y, by) && close(a.target.z, b.target.z, by) && close(a.yaw, b.yaw, by) && close(a.pitch, b.pitch, by) && close(a.dist, b.dist, by)
}

@(private = "file")
VIEWS := []Film_View{
	{time = 0, target = {0, 0, 0}, yaw = 0.2, pitch = 0.3, dist = 10}, {time = 3, target = {1, 0, 2}, yaw = 1.4, pitch = 0.9, dist = 6}, {time = 4, target = {1, 0, 2}, yaw = 1.4, pitch = 0.9, dist = 6}, {time = 9, target = {5, 1, -2}, yaw = 0.6, pitch = 0.1, dist = 30}, {time = 10, target = {5, 1, -2}, yaw = 0.9, pitch = 0.2, dist = 2},
}

@(test)
film_passes_through_its_views :: proc(t: ^testing.T) {
	for soft in ([]bool{true, false}) {
		for v in VIEWS do testing.expectf(t, same(film_at(VIEWS, v.time, soft), v), "%v: %v", v, film_at(VIEWS, v.time, soft))
		testing.expect(t, same(film_at(VIEWS, -1, soft), VIEWS[0]) && same(film_at(VIEWS, 99, soft), VIEWS[4]))
	}
	testing.expect(t, film_at(nil, 1, true).dist > 0)
	testing.expect(t, same(film_at(VIEWS[:1], 1, true), VIEWS[0]))
}

// Nothing is seen that lies outside what was framed, a rest stands still, &
// the camera never jerks.
@(test)
film_is_smooth_and_never_overshoots :: proc(t: ^testing.T) {
	for soft in ([]bool{true, false}) {
		DT :: f32(1.0 / 240)
		last, speed: Film_View
		for k in 0 ..= 2400 {
			at := f32(k) * DT
			p := film_at(VIEWS, at, soft)
			i := 0
			for i < 3 && at >= VIEWS[i + 1].time do i += 1
			a, b := VIEWS[i], VIEWS[i + 1]
			testing.expectf(t, p.yaw >= min(a.yaw, b.yaw) - 1e-4 && p.yaw <= max(a.yaw, b.yaw) + 1e-4, "yaw %f at %f", p.yaw, at)
			testing.expectf(t, p.dist >= min(a.dist, b.dist) * 0.9999 && p.dist <= max(a.dist, b.dist) * 1.0001, "dist %f at %f", p.dist, at)
			if at > 3.01 && at < 3.99 do testing.expectf(t, same(p, VIEWS[1], 1e-5), "moves at rest, %f", at)
			if k > 0 {
				v := (p.yaw - last.yaw) / DT
				if k > 1 do testing.expectf(t, abs(v - speed.yaw) < 0.03, "a jerk of %f at %f", v - speed.yaw, at)
				speed.yaw = v
			}
			last = p
		}
	}
	// soft: hardly any way in the first & last hundredth of a second
	testing.expect(t, abs(film_at(VIEWS, 0.01, true).yaw - VIEWS[0].yaw) < 1e-4)
	testing.expect(t, abs(film_at(VIEWS, 0.01, false).yaw - VIEWS[0].yaw) > 1e-3)
}

@(test)
film_circle_is_even_and_closes :: proc(t: ^testing.T) {
	cam := Orbit{target = {3, 1, -2}, yaw = 0.7, pitch = 0.5, dist = 12, fovy_deg = 40}
	v, soft := film_move(.Circle, cam, {})
	defer delete(v)
	testing.expect(t, !soft && film_loops(v[:]) && close(film_length(v[:]), 20))
	testing.expect(t, close(v[len(v) - 1].yaw - v[0].yaw, math.TAU))
	for k in 0 ..= 100 {
		p := film_at(v[:], 0.2 * f32(k), soft)
		testing.expectf(t, close(p.yaw, 0.7 + math.TAU * f32(k) / 100, 1e-3) && close(p.dist, 12) && close(p.pitch, 0.5), "%v", p)
	}
}

@(test)
film_moves_can_be_flown :: proc(t: ^testing.T) {
	tour := tour_init({}, {0, 1, 0}, 10, 0, 4)
	for move in Film_Move do for cam in ([]Orbit{orbit_frame({0, 1, 0}, 10), {target = {0, 1, 0}, yaw = 9, pitch = -1.4, dist = 0.02, fovy_deg = 40}, {pitch = PITCH_LIMIT, dist = 500}}) {
		v, soft := film_move(move, cam, tour)
		defer delete(v)
		data := film_write(v[:], {fov = 40, soft = soft, lines = 1080, fps = 30})
		back, _, ok := film_read(data)
		defer delete(back)
		testing.expectf(t, ok && len(v) >= 2, "%v from %v", move, cam)
		for i in 1 ..< len(v) do testing.expectf(t, abs(v[i].yaw - v[i - 1].yaw) < math.PI, "%v turns %f at once", move, v[i].yaw - v[i - 1].yaw)
	}
}

@(test)
film_views_added_removed_and_moved :: proc(t: ^testing.T) {
	v: [dynamic]Film_View
	defer delete(v)
	cam := Orbit{yaw = 0.1, pitch = 0.4, dist = 10}
	testing.expect(t, film_add(&v, cam, 0) == 0 && v[0].time == 0)
	cam.yaw = 0.1 + 3 * math.TAU + 0.5 // three turns later: still only half a radian away
	testing.expect(t, film_add(&v, cam, 0) == 1 && close(v[1].yaw, 0.6) && v[1].time >= 1.5)
	cam.yaw = -0.4
	testing.expect(t, film_add(&v, cam, v[1].time) == 2 && close(v[2].yaw, -0.4) && v[2].time > v[1].time)
	// one between, where the playhead stands
	mid := 0.5 * (v[1].time + v[2].time)
	cam.yaw = 0.2 - math.TAU
	testing.expect(t, film_add(&v, cam, mid) == 2 && close(v[2].time, mid) && close(v[2].yaw, 0.2) && close(v[3].yaw, -0.4))
	// a time of its own, but never past its neighbours; the first stays
	film_retime(v[:], 2, 99)
	testing.expect(t, close(v[2].time, v[3].time - FILM_MIN_GAP))
	film_retime(v[:], 0, 5)
	testing.expect(t, v[0].time == 0)
	film_stretch(v[:], 30)
	testing.expect(t, close(film_length(v[:]), 30))
	second := v[1].time
	film_remove(&v, 0)
	testing.expect(t, len(v) == 3 && v[0].time == 0 && close(film_length(v[:]), 30 - second))
	for len(v) < FILM_MOST do film_add(&v, cam, 1e9)
	testing.expect(t, film_add(&v, cam, 0) == -1 && len(v) == FILM_MOST)
	for len(v) > 0 do film_remove(&v, 0)
}

// Moving a middle view in keeps the whole turn a circle makes.
@(test)
film_add_keeps_a_full_turn :: proc(t: ^testing.T) {
	v: [dynamic]Film_View
	defer delete(v)
	append(&v, Film_View{time = 0, target = {}, yaw = 0, pitch = 0.4, dist = 10}, Film_View{time = 20, target = {}, yaw = math.TAU, pitch = 0.4, dist = 10})
	film_add(&v, {yaw = math.PI, pitch = 0.4, dist = 10}, 10)
	testing.expect(t, len(v) == 3 && close(v[1].yaw, math.PI) && close(v[2].yaw, math.TAU))
}

@(test)
film_sizes_and_angles :: proc(t: ^testing.T) {
	testing.expect_value(t, film_size({shape = .Wide, lines = 1080}), [2]int{1920, 1080})
	testing.expect_value(t, film_size({shape = .Tall, lines = 1080}), [2]int{1080, 1920})
	testing.expect_value(t, film_size({shape = .Square, lines = 2160}), [2]int{2160, 2160})
	testing.expect_value(t, film_size({shape = .Wide, lines = 181}), [2]int{320, 180})
	testing.expect(t, film_fovy(40, 1920, 1080) == 40 && film_fovy(40, 1080, 1080) == 40)
	// tall: the short side, now across, still sees 40 degrees
	y := film_fovy(40, 1080, 1920)
	testing.expect(t, close(math.tan(math.to_radians(y) / 2) * 1080 / 1920, math.tan(math.to_radians(f32(20)))))
	testing.expect(t, close(film_window_fovy(40, 720, 720), 40) && film_window_fovy(40, 720, 360) > 70)
}

@(test)
film_file_there_and_back :: proc(t: ^testing.T) {
	style := Film_Style{fov = 33, soft = true, shape = .Tall, lines = 2160, fps = 60}
	v, s, ok := film_read(film_write(VIEWS, style))
	defer delete(v)
	testing.expect(t, ok && s == style && len(v) == len(VIEWS))
	for q, i in v do testing.expect(t, same(q, VIEWS[i]) && q.time == VIEWS[i].time)
	for bad in ([]string{
		"", "{}", "[1]", `{"version":2,"fov":40,"shape":"wide","lines":1080,"fps":30,"views":[]}`,
		`{"version":1,"fov":40,"shape":"round","lines":1080,"fps":30,"views":[]}`,
		`{"version":1,"fov":40,"shape":"wide","lines":1080,"fps":0,"views":[]}`,
		`{"version":1,"fov":40,"shape":"wide","lines":1080,"fps":30,"views":[{"time":0,"target":[0,0,0],"yaw":0,"pitch":0,"dist":0}]}`,
		`{"version":1,"fov":40,"shape":"wide","lines":1080,"fps":30,"views":[{"time":0,"target":[0,0,0],"yaw":0,"pitch":0,"dist":1},{"time":0,"target":[0,0,0],"yaw":0,"pitch":0,"dist":1}]}`,
	}) {
		_, _, bad_ok := film_read(transmute([]u8)bad)
		testing.expectf(t, !bad_ok, "%s", bad)
	}
}

// What was under the mouse at the target's distance is still under it.
@(test)
orbit_pan_takes_the_scene_along :: proc(t: ^testing.T) {
	o := Orbit{target = {1, 2, 3}, yaw = 0.8, pitch = 0.5, dist = 7, fovy_deg = 40}
	before := o.target
	orbit_pan(&o, 60, -25, 720)
	clip := perspective(40, 16.0 / 9, 0.1, 100) * orbit_view(o) * [4]f32{before.x, before.y, before.z, 1}
	px := [2]f32{clip.x / clip.w * 640, -clip.y / clip.w * 360}
	testing.expectf(t, close(px.x, 60, 1e-3) && close(px.y, -25, 1e-3), "%v", px)
}

@(test)
film_shift_moves_the_middle :: proc(t: ^testing.T) {
	p := perspective(40, 2, 0.1, 100)
	film_shift(&p, {1000, 500}, {100, 50, 400, 200})
	c := p * [4]f32{0, 0, -7, 1}
	x, y := (0.5 + 0.5 * c.x / c.w) * 1000, (0.5 - 0.5 * c.y / c.w) * 500
	testing.expect(t, close(x, 300) && close(y, 150))
}

@(private = "file")
eye :: proc(v: Film_View) -> Vec3 {
	return orbit_position(film_orbit(v, 0))
}

@(private = "file")
dist :: proc(a, b: Vec3) -> f32 {
	return linalg.length(a - b)
}

// The largest change of the eye's velocity from one step to the next, in
// distances a second.
@(private = "file")
jolt :: proc(v: []Film_View, soft: bool, from, to: f32) -> (worst: f32) {
	DT :: f32(1) / 120
	last: Vec3
	n := int((to - from) / DT)
	for i in 1 ..< n {
		t := from + f32(i) * DT
		now := (eye(film_at(v, t + DT, soft)) - eye(film_at(v, t, soft))) / DT
		if i > 1 do worst = max(worst, linalg.length(now - last) / film_at(v, from, soft).dist)
		last = now
	}
	return
}

@(test)
film_goes_on_from_a_view :: proc(t: ^testing.T) {
	cam := orbit_frame({3, 1, -2}, 10)
	tour := tour_init({}, {3, 1, -2}, 10, 0, 4, 36, 0)
	for first in Film_Move do for move in Film_Move do for bent in ([]bool{false, true}) {
		v, soft := film_move(first, cam, tour)
		defer delete(v)
		k := len(v) / 2
		if bent do for _, i in v do v[i].slope, v[i].bent = film_slope(v[:], i, soft), true
		was := make([]Film_View, k + 1, context.temp_allocator)
		copy(was, v[:])
		if !testing.expectf(t, film_go_on(&v, k, move, tour), "%v after %v", move, first) do continue
		testing.expectf(t, len(v) > k + 1 && film_length(v[:]) > was[k].time + 3, "%v after %v adds nothing", move, first)
		for q, i in was do testing.expect(t, q.time == v[i].time && q.target == v[i].target && q.yaw == v[i].yaw && q.dist == v[i].dist)
		for i in 1 ..< len(v) do testing.expectf(t, v[i].time > v[i - 1].time && abs(v[i].yaw - v[i - 1].yaw) < math.PI, "%v after %v", move, first)
		// no more of a jolt where they meet than anywhere else in a film
		at := v[k].time
		j := jolt(v[:], soft, max(at - 0.2, 0), at + 0.2)
		testing.expectf(t, j < 0.02, "%v after %v: %f", move, first, j)
	}
	v, _ := film_move(.Circle, cam, tour)
	defer delete(v)
	testing.expect(t, !film_go_on(&v, 99, .Rise, tour))
}

@(test)
film_insert_changes_nothing :: proc(t: ^testing.T) {
	for soft in ([]bool{true, false}) {
		v := slice.clone_to_dynamic(VIEWS)
		defer delete(v)
		for at in ([]f32{0.9, 5.5}) {
			i := film_insert(&v, at, soft)
			testing.expect(t, i > 0 && close(v[i].time, at))
		}
		testing.expect(t, film_insert(&v, 0.9, soft) == -1, "on top of another")
		for k in 0 ..= 200 {
			at := film_length(VIEWS) * f32(k) / 200
			a, b := film_at(VIEWS, at, soft), film_at(v[:], at, soft)
			testing.expectf(t, same(a, b, 2e-3), "%v: %v is %v", at, a, b)
		}
	}
}

@(test)
film_from_looks_at_the_same :: proc(t: ^testing.T) {
	v := Film_View{target = {1, 2, 3}, yaw = 4 * math.TAU + 0.3, pitch = 0.4, dist = 9}
	to := eye(v) + {0.5, 2, -1}
	q := film_from(v, to)
	testing.expect(t, q.target == v.target && dist(eye(q), to) < 1e-3 && abs(q.yaw - v.yaw) < 1)
}

@(test)
film_bend_takes_the_handle :: proc(t: ^testing.T) {
	v := slice.clone_to_dynamic(VIEWS)
	defer delete(v)
	k := 2
	h, ok := film_handle(v[:], k, true, true)
	testing.expect(t, ok)
	to := eye(h) + {0.3, 0.8, 0.2}
	film_bend(v[:], k, true, true, to)
	now, _ := film_handle(v[:], k, true, true)
	testing.expectf(t, dist(eye(now), to) < 1e-2, "%v %v", eye(now), to)
	testing.expect(t, v[k].target == VIEWS[k].target && v[k].yaw == VIEWS[k].yaw, "the view itself stays")
	_, ok = film_handle(v[:], 0, true, true)
	testing.expect(t, !ok, "it starts from a standstill")
}

@(test)
film_smooth_makes_one_curve :: proc(t: ^testing.T) {
	tour := tour_init({}, {3, 1, -2}, 10, 0, 4, 36, 0)
	v, soft := film_move(.Wander, {}, tour)
	defer delete(v)
	rough := slice.clone(v[:], context.temp_allocator)
	a, b := 4, 11
	film_smooth(v[:], a, b, 0, soft)
	for q, i in v do testing.expect(t, same(q, rough[i], 1e-3), "0 leaves it")
	copy(v[:], rough)
	film_smooth(v[:], a, b, 1, soft)
	for q, i in v do if i <= a || i >= b do testing.expect(t, same(q, rough[i], 1e-4), "outside & the ends stay")
	// one cubic: its third differences are all the same
	parts :: proc(q: Film_View) -> [4]f32 {return {q.yaw, q.pitch, math.ln(q.dist), q.target.x}}
	d3 :: proc(v: []Film_View, at, h: f32, soft: bool) -> [4]f32 {
		return parts(film_at(v, at + 3 * h, soft)) - 3 * parts(film_at(v, at + 2 * h, soft)) + 3 * parts(film_at(v, at + h, soft)) - parts(film_at(v, at, soft))
	}
	h := (v[b].time - v[a].time) / 10
	first := d3(v[:], v[a].time, h, soft)
	for i in 1 ..= 7 {
		d := d3(v[:], v[a].time + f32(i) * h, h, soft) - first
		testing.expectf(t, max(abs(d.x), abs(d.y), abs(d.z), abs(d.w)) < 2e-3, "%v", d)
	}
	for k in ([]int{a, b}) do testing.expect(t, jolt(v[:], soft, v[k].time - 0.2, v[k].time + 0.2) < 0.02, "where it meets the rest")

	// a circle is as smooth as can be: it stays one, & still closes
	c, _ := film_move(.Circle, {pitch = 0.5, dist = 10, yaw = 1}, tour)
	defer delete(c)
	film_smooth(c[:], 0, len(c) - 1, 1, false)
	for k in 0 ..= 50 {
		q := film_at(c[:], 0.4 * f32(k), false)
		testing.expectf(t, close(q.yaw, 1 + math.TAU * f32(k) / 50, 2e-2) && close(q.dist, 10, 1e-2) && close(q.pitch, 0.5, 1e-3), "%v", q)
	}
	testing.expect(t, film_loops(c[:]))
}

@(test)
film_even_goes_at_one_pace :: proc(t: ^testing.T) {
	v := make([dynamic]Film_View)
	defer delete(v)
	for at, i in ([]f32{0, 1, 6, 6.5, 11, 12}) do append(&v, Film_View{time = at, yaw = 0.5 * f32(i), pitch = 0.3, dist = 10})
	film_even(v[:], 0, 5, false)
	testing.expect(t, v[0].time == 0 && close(v[5].time, 12, 1e-3))
	for i in 1 ..< 6 do testing.expectf(t, close(v[i].time - v[i - 1].time, 2.4, 0.05), "%v", v[i].time - v[i - 1].time)
}

@(test)
film_ahead_can_be_flown_again :: proc(t: ^testing.T) {
	v := make([dynamic]Film_View)
	defer delete(v)
	start := Film_View{target = {5, 0, 2}, yaw = 0.4, pitch = 0.5, dist = 20}
	append(&v, start)
	a := film_ahead(start, true)
	DT :: f32(1) / 60
	flown: [dynamic]Film_View
	defer delete(flown)
	now: Film_View
	for i in 1 ..= 600 {
		if i > 200 && i < 300 do film_steer(&a, 4, 0, 0)
		keep: bool
		now, keep = film_advance(&a, DT, f32(i) * DT)
		append(&flown, now)
		if keep do append(&v, now)
	}
	if v[len(v) - 1].time < now.time - FILM_MIN_GAP do append(&v, now)
	testing.expectf(t, len(v) < 20 && dist(eye(now), eye(start)) > 12, "%d views, %f m", len(v), dist(eye(now), eye(start)))
	testing.expect(t, close(eye(now).y, eye(start).y, 1e-2), "level")
	for q in flown do if q.time < film_length(v[:]) {
		p := film_at(v[:], q.time, false)
		testing.expectf(t, dist(eye(p), eye(q)) < 0.15, "%f m off at %f", dist(eye(p), eye(q)), q.time)
	}
}

@(test)
unproject_is_under_the_mouse :: proc(t: ^testing.T) {
	o := Orbit{target = {1, 2, 3}, yaw = 0.8, pitch = 0.5, dist = 7, fovy_deg = 40}
	view, proj := orbit_view(o), perspective(40, 1.5, 0.1, 100)
	film_shift(&proj, {900, 600}, {100, 50, 500, 300})
	p := Vec3{0.5, 2.5, 2}
	c := proj * view * [4]f32{p.x, p.y, p.z, 1}
	testing.expect(t, dist(unproject_beside(view, proj, c.xy / c.w, p), p) < 1e-3)
	q := unproject_beside(view, proj, c.xy / c.w + {0.1, 0}, p)
	d := proj * view * [4]f32{q.x, q.y, q.z, 1}
	testing.expect(t, close(d.w, c.w, 1e-3) && close(d.x / d.w, c.x / c.w + 0.1) && close(d.y / d.w, c.y / c.w))
}
