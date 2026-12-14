package cpu

import "core:math"
import "core:math/linalg"
import "core:testing"

@(private = "file")
WIN :: [2]f32{1280, 720}
@(private = "file")
ART :: [2]f32{896, 512} // 448 x 256 at supersampling 2

// Where a world point lands in the window: through the camera into the art
// target, then the target laid over the window as `cover` lays it.
@(private = "file")
window_px :: proc(cam: Project_Camera, p: Vec3, win: [2]f32) -> [2]f32 {
	clip := cam.proj * (cam.view * [4]f32{p.x, p.y, p.z, 1})
	tpx := splat_pixel_centre({clip.x / clip.w, clip.y / clip.w}, cam.screen)
	offset, scale := cover(win, cam.screen)
	return offset + tpx * scale
}

// sandtable's iso_frame numbers, and an eye 38° above the target, 45° round
// from +z towards +x.
@(test)
game_frame_matches_sandtable :: proc(t: ^testing.T) {
	c := game_frame({1, 2, 3}, 10)
	testing.expect(t, c.view_height == 17 && c.min_height == 1.5 && c.max_height == 40 && c.distance == 60)
	d := game_eye(c) - c.target
	testing.expect(t, abs(linalg.length(d) - 60) < 1e-3, "distance")
	testing.expect(t, abs(math.to_degrees(math.asin(d.y / 60)) - 38) < 1e-3, "elevation")
	testing.expect(t, abs(math.to_degrees(math.atan2(d.x, d.z)) - 45) < 1e-3, "azimuth")
	tiny := game_frame({}, 0)
	testing.expect(t, tiny.view_height == 1.7, "an empty cloud frames 1 unit")
}

// The target covers the window, centred, with nothing left uncovered.
@(test)
cover_covers :: proc(t: ^testing.T) {
	for win in ([][2]f32{{1280, 720}, {720, 1280}, {1000, 1000}, {1920, 1080}}) {
		o, s := cover(win, ART)
		testing.expectf(t, o.x <= 1e-3 && o.y <= 1e-3, "%v: top-left inside", win)
		testing.expectf(t, o.x + ART.x * s >= win.x - 1e-3 && o.y + ART.y * s >= win.y - 1e-3, "%v: bottom-right outside", win)
		testing.expectf(t, abs(o.x + 0.5 * ART.x * s - 0.5 * win.x) < 1e-3 && abs(o.y + 0.5 * ART.y * s - 0.5 * win.y) < 1e-3, "%v: centred", win)
		testing.expectf(t, abs(o.x) < 1e-3 || abs(o.y) < 1e-3, "%v: tight on one axis", win)
	}
}

// view_height is what the window shows vertically, as in sandtable, and the
// target sits in the middle of the window whatever the turn.
@(test)
window_shows_view_height :: proc(t: ^testing.T) {
	c := game_frame({4, 1, -2}, 20)
	for az in ([]f32{0, 45, 133, 270}) {
		c.azimuth = az
		cam := game_camera(c, ART, WIN, 20)
		_, _, up := game_axes(c)
		top := window_px(cam, c.target + up * c.view_height * 0.5, WIN)
		bottom := window_px(cam, c.target - up * c.view_height * 0.5, WIN)
		mid := window_px(cam, c.target, WIN)
		testing.expectf(t, abs(top.y) < 0.01 && abs(bottom.y - WIN.y) < 0.01, "az %v: %v .. %v", az, top.y, bottom.y)
		testing.expectf(t, abs(mid.x - WIN.x / 2) < 0.01 && abs(mid.y - WIN.y / 2) < 0.01, "az %v: centre %v", az, mid)
		testing.expect(t, cam.ortho && cam.margin == CULL_MARGIN && cam.screen == ART)
		testing.expect(t, cam.near > 0 && cam.far > cam.near)
	}
}

// sandtable's claim for its pan: the ground under the cursor stays under it.
@(test)
pan_keeps_the_ground_under_the_cursor :: proc(t: ^testing.T) {
	c := game_frame({0, 0, 0}, 30)
	c.azimuth = 70
	ground := c.target + {3, 0, -5}
	before := window_px(game_camera(c, ART, WIN, 30), ground, WIN)
	game_pan(&c, 37, -21, WIN.y)
	after := window_px(game_camera(c, ART, WIN, 30), ground, WIN)
	testing.expectf(t, abs(after.x - before.x - 37) < 0.02 && abs(after.y - before.y + 21) < 0.02, "moved %v, want (37, -21)", after - before)
	testing.expect(t, c.target.y == 0, "the pan stays level")
}

@(test)
game_controls :: proc(t: ^testing.T) {
	c := game_frame({}, 10)
	game_drag_turn(&c, 100)
	testing.expect(t, abs(c.azimuth - 15) < 1e-4, "0.3° a pixel, drag right turns back")
	game_wheel(&c, 1, 0)
	testing.expect(t, abs(c.azimuth - 21) < 1e-4, "6° a sideways notch")
	h := c.view_height
	game_wheel(&c, 0, 1)
	testing.expect(t, abs(c.view_height - h * 0.9) < 1e-4, "10% a notch, and a vertical notch does not turn")
	testing.expect(t, abs(c.azimuth - 21) < 1e-4)
	game_wheel(&c, 0, -1000)
	testing.expect(t, c.view_height == c.max_height, "zoom out clamps")
	game_wheel(&c, 0, 1000)
	testing.expect(t, c.view_height == c.min_height, "zoom in clamps")
	game_turn(&c, -30)
	testing.expect(t, c.azimuth < 0 || c.azimuth >= 0, "mod keeps it finite")
	v := game_with_view(game_frame({}, 10), {1, 2, 3}, 405, 1000)
	testing.expect(t, v.target == {1, 2, 3} && abs(v.azimuth - 45) < 1e-4 && v.view_height == 40, "a stored view, zoom clamped")
}

// The re-sort fires on sandtable's thresholds and not before.
@(test)
resort_thresholds :: proc(t: ^testing.T) {
	c := game_frame({}, 10)
	half := game_half_size(c, ART, WIN)
	last := game_sorted_now(c, half)
	testing.expect(t, !game_needs_sort(last, c, half), "nothing changed")
	testing.expect(t, game_needs_sort({}, c, half), "nothing sorted yet")

	turned := c
	// the view direction turns cos(38°) as far as the azimuth: 1.81° of it
	// is 2.30° of azimuth
	game_turn(&turned, 2.25)
	testing.expect(t, !game_needs_sort(last, turned, half), "2.25° of azimuth is within")
	game_turn(&turned, 0.1)
	testing.expect(t, game_needs_sort(last, turned, half), "2.35° re-sorts")

	zoomed := c
	zoomed.view_height *= 1.015
	testing.expect(t, !game_needs_sort(last, zoomed, game_half_size(zoomed, ART, WIN)), "1.5% zoom is within")
	zoomed.view_height = c.view_height * 1.025
	testing.expect(t, game_needs_sort(last, zoomed, game_half_size(zoomed, ART, WIN)), "2.5% re-sorts")

	limit := 0.5 * CULL_MARGIN * min(half.x, half.y)
	_, right, _ := game_axes(c)
	panned := c
	panned.target += right * limit * 0.99
	testing.expect(t, !game_needs_sort(last, panned, half), "a pan inside half the margin")
	panned.target = c.target + right * limit * 1.01
	testing.expect(t, game_needs_sort(last, panned, half), "a pan past it re-sorts")
}

// The cull margin: a splat just past the target's edge is kept with it and
// dropped without; the reproject pass keeps every splat it is given.
@(test)
cull_margin :: proc(t: ^testing.T) {
	c := game_frame({}, 10)
	cam := game_camera(c, ART, WIN, 10)
	half := game_half_size(c, ART, WIN)
	_, right, _ := game_axes(c)
	s := Packed_Splat{pos = right * half.x * 1.15, rgba = 0xff808080, rot = {0, 0, 0, 1}, scale = {0.001, 0.001, 0.001, 0}}
	_, kept := project_splat(s, cam)
	testing.expect_value(t, kept, Cull.Visible)
	exact := cam
	exact.margin = 0
	_, dropped := project_splat(s, exact)
	testing.expect_value(t, dropped, Cull.Off_Screen)
	s.pos = right * half.x * 1.5
	_, far_out := project_splat(s, cam)
	testing.expect_value(t, far_out, Cull.Off_Screen)
	out, kept_anyway := project_splat(s, cam, cull_off_screen = false)
	testing.expect_value(t, kept_anyway, Cull.Visible)
	testing.expect(t, out.radius > 0 && out.ndc.x > 1, "projected past the right edge")
}

// A ground point shown in the window and picked back from there is itself.
@(test)
pick_the_ground :: proc(t: ^testing.T) {
	c := game_frame({1, 3, -2}, 25)
	for az in ([]f32{0, 45, 200}) {
		c.azimuth = az
		cam := game_camera(c, ART, WIN, 25)
		for g in ([]Vec3{{1, 0.5, -2}, {9, 0.5, 4}, {-6, 0.5, -11}}) {
			px := window_px(cam, g, WIN)
			back := game_ground_at(c, px, WIN, ART, 0.5)
			testing.expectf(t, linalg.length(back - g) < 1e-3, "az %v: %v picked back as %v", az, g, back)
		}
	}
	// points and pixels: the same pick from a window half the size
	half_win := WIN * 0.5
	px := window_px(game_camera(c, ART, WIN, 25), {9, 0.5, 4}, WIN)
	back := game_ground_at(c, px * 0.5, half_win, ART, 0.5)
	testing.expect(t, linalg.length(back - Vec3{9, 0.5, 4}) < 1e-3, "any unit, as long as the window is in it")
}

// game_to_window agrees with the camera, and game_ground_at undoes it.
@(test)
world_to_window :: proc(t: ^testing.T) {
	c := game_frame({1, 3, -2}, 25)
	c.azimuth = 117
	cam := game_camera(c, ART, WIN, 25)
	for p in ([]Vec3{{1, 0.5, -2}, {9, 7, 4}, {-6, -1, -11}}) {
		a := game_to_window(c, p, WIN, ART)
		b := window_px(cam, p, WIN)
		testing.expectf(t, abs(a.x - b.x) < 0.01 && abs(a.y - b.y) < 0.01, "%v: %v against the camera's %v", p, a, b)
		back := game_ground_at(c, a, WIN, ART, p.y)
		testing.expectf(t, linalg.length(back - p) < 1e-3, "%v back as %v", p, back)
	}
}
