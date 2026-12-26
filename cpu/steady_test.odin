package cpu

import "core:testing"

// A scene whose frame takes `full` seconds with all of its detail & less with
// fewer pixels, moved for `seconds`.
@(private = "file")
move :: proc(s: ^Steady, full, seconds: f32) -> (changes: int, last: f32) {
	level := steady_next(s, 0.016, false, true, STEADY_FPS)
	for t := f32(0); t < seconds; t += last {
		last = max(full * (0.15 + 0.85 * level.scale * level.scale * (1 if level.lod == 0 else 0.6)), 1.0 / 60)
		was := s.level
		level = steady_next(s, last, true, true, STEADY_FPS)
		if s.level != was do changes += 1
	}
	return
}

@(test)
steady_keeps_up :: proc(t: ^testing.T) {
	s: Steady
	n, last := move(&s, 0.060, 3) // 17 a second, as 11 M splats
	testing.expectf(t, last < 1.12 / 30, "%f s a frame at level %d", last, s.level)
	testing.expect(t, s.level > 0 && n <= 4)
	// it stands still: all of it, & the next move starts where this one was
	for _ in 0 ..< 20 do steady_next(&s, 0.016, false, false, STEADY_FPS)
	was := s.level
	testing.expect(t, steady_next(&s, 0.016, false, false, STEADY_FPS) == STEADY[0] && s.level == was)
	testing.expect(t, steady_next(&s, 0.016, false, true, STEADY_FPS) == STEADY[was])
	// & it does not go up & down for ever
	n, _ = move(&s, 0.060, 120)
	testing.expectf(t, n < 24, "%d changes in two minutes", n)
}

@(test)
steady_leaves_a_small_scene_alone :: proc(t: ^testing.T) {
	s: Steady
	n, _ := move(&s, 0.012, 5)
	testing.expect(t, n == 0 && s.level == 0)
	// large from close by, small from afar: the detail comes back
	move(&s, 0.080, 2)
	testing.expect(t, s.level > 0)
	move(&s, 0.012, 60)
	testing.expect(t, s.level == 0)
}

@(test)
steady_can_be_turned_off :: proc(t: ^testing.T) {
	s: Steady
	for _ in 0 ..< 50 do testing.expect(t, steady_next(&s, 0.2, true, true, 0) == STEADY[0])
}

@(test)
grid_step_suits_the_scene :: proc(t: ^testing.T) {
	for q in ([][2]f32{{20, 1}, {10, 0.5}, {300, 20}, {1000, 50}, {1.7, 0.1}, {0, 5e-5}}) {
		testing.expectf(t, abs(grid_step(q.x) - q.y) < 1e-2 * q.y + 1e-6 || q.x == 0, "%f: %f", q.x, grid_step(q.x))
	}
}
