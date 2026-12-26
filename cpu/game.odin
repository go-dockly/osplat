package cpu

// sandtable's game camera (app/cameras.odin `Iso`, app/main.odin): the
// Commandos view, orthographic, at a fixed 38 degree tilt, turning only about
// the vertical axis. Its numbers, controls and re-sort rule are copied here
// so the two programs can be pointed at the same view and do the same work:
//
//   framing   target the cloud's centre, azimuth 45, elevation 38, view height
//             1.7 extents (zoom between 0.15 and 4), distance 6 extents
//   controls  left drag turns 0.3° a pixel, a sideways swipe 6° a notch, the
//             arrows 90°; the wheel zooms 10% a notch; right or middle drag
//             (or shift + left) pans with the ground held under the cursor
//   culling   the splats that can reach the view and 30% more on each side
//             (CULL_MARGIN) are sorted; the rest are neither sorted nor drawn
//   re-sort   when the view direction has turned 1.81° (cos 0.9995), which at
//             38° of tilt is 2.30° of azimuth (sandtable's comment says
//             ~1.8°: that is the direction, not the turn), zoomed 2%, or
//             panned through half the margin; never on a move alone, since
//             an orthographic view's depth order does not change with it
//
// sandtable renders the splats into an art target (art pixels times the
// supersampling) and scales the picture up over the window so that it covers
// it, overhanging at the edges. view_height is what the window shows
// vertically, as there; the target shows a little more.
//
// Not copied: the art grid's snapping of the target to whole art pixels (it
// stops shimmer, not cost) and the pixel-art post pass after the splats.

import "core:math"
import "core:math/linalg"

GAME_AZIMUTH :: f32(45)   // degrees, sandtable's ISO_AZIMUTH
GAME_ELEVATION :: f32(38) // degrees, ISO_ELEVATION
GAME_DEG_PER_PX :: f32(0.3)
GAME_DEG_PER_WHEEL :: f32(6)
GAME_ZOOM_STEP :: f32(0.1)

// sandtable's CULL_MARGIN, and the re-sort thresholds of its main loop.
CULL_MARGIN :: f32(0.3)
RESORT_COS :: f32(0.9995) // 1.81° of view direction, 2.30° of azimuth at 38° elevation
RESORT_ZOOM :: f32(0.02)

// The art target of the hand-over's measurements: 448 x 256 art pixels at
// supersampling 2.
DEFAULT_ART :: [2]i32{448, 256}
DEFAULT_SS :: 2

Game :: struct {
	target:      Vec3,
	azimuth:     f32, // degrees
	elevation:   f32, // degrees
	view_height: f32, // world units the window shows vertically: the zoom
	min_height:  f32,
	max_height:  f32,
	distance:    f32, // camera to target; only places the depth planes
}

// sandtable's iso_frame: `extent` is the cloud's robust largest dimension.
game_frame :: proc(center: Vec3, extent: f32) -> Game {
	e := extent if extent > 1e-4 else 1
	return {
		target      = center,
		azimuth     = GAME_AZIMUTH,
		elevation   = GAME_ELEVATION,
		view_height = e * 1.7, // a cube of side e is about 1.66 e tall at 38°
		min_height  = e * 0.15,
		max_height  = e * 4,
		distance    = e * 6,
	}
}

// A level's stored view (sandtable's level.json "view": target, azimuth,
// viewHeight) on a framed camera; the zoom stays inside the framed range.
game_with_view :: proc(framed: Game, target: Vec3, azimuth, view_height: f32) -> Game {
	c := framed
	c.target = target
	c.azimuth = math.mod(azimuth, 360)
	c.view_height = clamp(view_height, c.min_height, c.max_height)
	return c
}

// sandtable's iso_camera position.
game_eye :: proc(c: Game) -> Vec3 {
	az := math.to_radians(c.azimuth)
	el := math.to_radians(c.elevation)
	horizontal := c.distance * math.cos(el)
	return c.target + {horizontal * math.sin(az), c.distance * math.sin(el), horizontal * math.cos(az)}
}

// Unit view direction and the view plane's axes, as sandtable's main loop
// derives them for its cull box.
game_axes :: proc(c: Game) -> (fwd, right, up: Vec3) {
	fwd = linalg.normalize(c.target - game_eye(c))
	right = linalg.normalize(linalg.cross(fwd, Vec3{0, 1, 0}))
	up = linalg.cross(right, fwd)
	return
}

// How the art target is laid over the window: scaled to cover it, centred.
// offset is the target's top-left corner in window pixels (negative where it
// overhangs), scale the window pixels per target pixel.
cover :: proc(win, img: [2]f32) -> (offset: [2]f32, scale: f32) {
	scale = max(win.x / max(img.x, 1), win.y / max(img.y, 1))
	offset = (win - img * scale) * 0.5
	return
}

// The orthographic box the target shows, world units: the window shows
// view_height vertically, and the target overhangs it as `cover` lays it.
game_half_size :: proc(c: Game, target_px, win: [2]f32) -> [2]f32 {
	_, scale := cover(win, target_px)
	half_h := 0.5 * c.view_height * target_px.y * scale / max(win.y, 1)
	return {half_h * target_px.x / max(target_px.y, 1), half_h}
}

// The project pass's camera: orthographic, rendering `target_px` (art pixels
// times supersampling), with sandtable's depth planes and cull margin.
game_camera :: proc(c: Game, target_px, win: [2]f32, extent: f32) -> Project_Camera {
	half := game_half_size(c, target_px, win)
	near, far := clip_planes(extent, true, c.distance)
	return {
		view   = look_at(game_eye(c), c.target, {0, 1, 0}),
		proj   = ortho(-half.x, half.x, -half.y, half.y, near, far),
		screen = target_px,
		near   = near,
		far    = far,
		ortho  = true,
		margin = CULL_MARGIN,
	}
}

// ---- controls (sandtable's iso_update) ----------------------------------

game_turn :: proc(c: ^Game, degrees: f32) {
	c.azimuth = math.mod(c.azimuth + degrees, 360)
}

// A left drag, dx window pixels to the right.
game_drag_turn :: proc(c: ^Game, dx: f32) {
	game_turn(c, -dx * GAME_DEG_PER_PX)
}

// & the interface's up & down: from the side to straight down. sandtable has none.
game_drag_tilt :: proc(c: ^Game, dy: f32) {
	c.elevation = clamp(c.elevation + dy * GAME_DEG_PER_PX, 3, 88)
}

// Wheel: y zooms, x (a sideways two-finger swipe) turns.
game_wheel :: proc(c: ^Game, wheel_x, wheel_y: f32) {
	if wheel_y != 0 do c.view_height = clamp(c.view_height * (1 - wheel_y * GAME_ZOOM_STEP), c.min_height, c.max_height)
	if wheel_x != 0 do game_turn(c, wheel_x * GAME_DEG_PER_WHEEL)
}

// A pan drag of (dx, dy) window pixels: the ground under the cursor follows
// it. sandtable divides the vertical term by sin(elevation), because a step
// along the ground shows on screen shortened by that much.
game_pan :: proc(c: ^Game, dx, dy, win_h: f32) {
	per_px := c.view_height / max(win_h, 1)
	az := math.to_radians(c.azimuth)
	el := math.to_radians(c.elevation)
	right := Vec3{math.cos(az), 0, -math.sin(az)}
	forward := Vec3{-math.sin(az), 0, -math.cos(az)}
	c.target += right * (-dx * per_px) + forward * (dy * per_px / math.sin(el))
}

// ---- the re-sort rule ---------------------------------------------------

// The view the cached order was made for.
Game_Sorted :: struct {
	valid:  bool,
	fwd:    Vec3,
	target: Vec3,
	half_h: f32, // the orthographic box's half height then
}

game_sorted_now :: proc(cam: Game, half: [2]f32) -> Game_Sorted {
	fwd, _, _ := game_axes(cam)
	return {valid = true, fwd = fwd, target = cam.target, half_h = half.y}
}

// sandtable's test: turned past RESORT_COS, zoomed by RESORT_ZOOM, or panned
// through half the cull margin of the current box.
game_needs_sort :: proc(last: Game_Sorted, cam: Game, half: [2]f32) -> bool {
	if !last.valid do return true
	fwd, _, _ := game_axes(cam)
	if linalg.dot(fwd, last.fwd) < RESORT_COS do return true
	if abs(half.y - last.half_h) > RESORT_ZOOM * half.y do return true
	return linalg.length(cam.target - last.target) > 0.5 * CULL_MARGIN * min(half.x, half.y)
}

// ---- picking ------------------------------------------------------------

// The point on the plane y = ground_y under a cursor at `cursor` window
// pixels (or points: any unit, as long as `win` is in the same), through the
// art target laid over the window as `cover` lays it. For marking the
// footprint of a crop (cpu/prune.odin).
game_ground_at :: proc(c: Game, cursor, win, target_px: [2]f32, ground_y: f32) -> Vec3 {
	offset, scale := cover(win, target_px)
	t := (cursor - offset) / scale // target pixels, y down
	ndc := [2]f32{t.x / target_px.x * 2 - 1, 1 - t.y / target_px.y * 2}
	half := game_half_size(c, target_px, win)
	fwd, right, up := game_axes(c)
	p := c.target + right * (ndc.x * half.x) + up * (ndc.y * half.y)
	return p + fwd * ((ground_y - p.y) / fwd.y) // fwd.y < 0: the camera looks down
}

// Where a world point shows in the window (pixels or points, as `win`):
// game_ground_at the other way round, for drawing the cut's edges.
game_to_window :: proc(c: Game, p: Vec3, win, target_px: [2]f32) -> [2]f32 {
	half := game_half_size(c, target_px, win)
	_, right, up := game_axes(c)
	d := p - c.target
	ndc := [2]f32{linalg.dot(d, right) / half.x, linalg.dot(d, up) / half.y}
	tpx := [2]f32{(ndc.x + 1) * 0.5 * target_px.x, (1 - ndc.y) * 0.5 * target_px.y}
	offset, scale := cover(win, target_px)
	return offset + tpx * scale
}
