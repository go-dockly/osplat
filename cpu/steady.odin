package cpu

// A picture that keeps moving: how much of the detail there is time for. While
// something moves, frames that take too long are drawn with fewer pixels & with
// fewer of the splats that are smaller than a pixel (render/project.odin drops
// some & makes the rest larger by as much); as soon as it stands still, all of
// it is drawn. The viewer keeps that picture until something changes.

import "core:math"

Steady_Level :: struct {
	scale: f32, // of the picture's sides
	lod:   f32, // splats narrower than this, pixels (one sigma), are thinned out; 0: none
}

STEADY := [?]Steady_Level{{1, 0}, {1, 0.6}, {0.8, 0.7}, {0.65, 0.8}, {0.5, 0.9}, {0.4, 1}, {0.33, 1.2}}

STEADY_FPS :: 30     // while it moves, at least
STEADY_REST :: f32(0.25) // seconds without a change until all of it is drawn

Steady :: struct {
	level:  int,  // what this scene needs to keep up: remembered for the next move
	still:  f32,  // seconds since the last change
	sum:    f32,  // of the frames drawn at this level
	frames: int,
	since:  f32,  // seconds of moving at this level
	wait:   f32,  // before more detail is tried; longer each time it was too much
	tried:  bool, // the last step was one up
}

// dt: what the last frame took, drew: & the scene was drawn in it. changed:
// something moves. The level to draw with now.
steady_next :: proc(s: ^Steady, dt: f32, drew, changed: bool, fps: f32) -> Steady_Level {
	s.still = 0 if changed else s.still + dt
	if fps <= 0 || s.still >= STEADY_REST {
		s.sum, s.frames = 0, 0 // the pause is no slow frame
		return STEADY[0]
	}
	if s.wait == 0 do s.wait = 2
	if drew && changed {
		s.frames += 1
		// the first one still has the last level in it
		if s.frames > 1 do s.sum, s.since = s.sum + dt, s.since + dt
	}
	if n := s.frames - 1; n >= 3 {
		mean, want := s.sum / f32(n), 1 / fps
		step := 0
		switch {
		case mean > 2.2 * want: step = 2
		case mean > 1.12 * want: step = 1
		case mean < 0.62 * want && s.since > s.wait: step = -1
		}
		to := clamp(s.level + step, 0, len(STEADY) - 1)
		if to != s.level {
			if to > s.level && s.tried do s.wait = min(2 * s.wait, 30)
			s.tried = to < s.level
			s.level, s.since = to, 0
			s.sum, s.frames = 0, 0
		} else if n >= 12 {
			s.sum, s.frames = 0, 0
		}
	}
	return STEADY[s.level]
}

// The spacing of a grid that suits a scene `extent` across: 1, 2 or 5 times a
// power of ten, twenty or so of them over it.
grid_step :: proc(extent: f32) -> f32 {
	raw := max(extent, 1e-3) / 20
	ten := math.pow(10, math.floor(math.log10(raw)))
	for k in ([]f32{1, 2, 5}) do if raw <= k * ten * 1.0001 do return k * ten
	return 10 * ten
}
