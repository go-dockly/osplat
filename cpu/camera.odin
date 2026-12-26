package cpu

// Cameras for the wgpu viewer, kept free of any GPU or window code so they can
// be tested anywhere.
//
// sandtable draws captures with these too, so a view can be reproduced in both
// programs: world is y-up (RUB), view space looks down -z, matrices are
// column-major (Odin's default and WGSL's mat4x4), and clip-space depth is
// WebGPU's [0, 1]. The splat shader reads only the focal lengths from the
// projection (proj[0][0], proj[1][1]).

import "core:math"
import "core:math/linalg"

Mat4 :: matrix[4, 4]f32
Vec3 :: [3]f32

// Free orbit camera, the same control as sandtable's update_orbit
// (app/cameras.odin): yaw around +y measured from +z, pitch up from the
// horizon, distance to the target.
Orbit :: struct {
	target:   Vec3,
	yaw:      f32, // radians, atan2(d.x, d.z) of position - target
	pitch:    f32, // radians, clamped to ±PITCH_LIMIT
	dist:     f32,
	fovy_deg: f32, // vertical field of view, degrees
}

ORBIT_RAD_PER_PX :: f32(0.005) // sandtable: yaw -= dx * 0.005, pitch += dy * 0.005
ORBIT_ZOOM_STEP :: f32(0.1)    // sandtable: dist *= 1 - wheel * 0.1
PITCH_LIMIT :: f32(1.5)
MIN_DIST :: f32(0.01)
DEFAULT_FOVY :: f32(40)

// sandtable's frame_camera: back off 1.6 extents along (1, 0.45, 1).
orbit_frame :: proc(center: Vec3, extent: f32) -> Orbit {
	dist := extent * 1.6
	if dist < 0.5 do dist = 2
	return orbit_from_look(center + {dist, dist * 0.45, dist}, center, DEFAULT_FOVY)
}

// From a position / target pair, so a sandtable camera can be
// typed in and reproduced exactly.
orbit_from_look :: proc(position, target: Vec3, fovy_deg: f32) -> Orbit {
	d := position - target
	dist := linalg.length(d)
	if dist < MIN_DIST {
		return {target = target, dist = MIN_DIST, fovy_deg = fovy_deg}
	}
	return {
		target   = target,
		yaw      = math.atan2(d.x, d.z),
		pitch    = math.asin(clamp(d.y / dist, -1, 1)),
		dist     = dist,
		fovy_deg = fovy_deg,
	}
}

orbit_position :: proc(o: Orbit) -> Vec3 {
	cp := math.cos(o.pitch)
	return o.target + o.dist * Vec3{cp * math.sin(o.yaw), math.sin(o.pitch), cp * math.cos(o.yaw)}
}

// Mouse drag in window pixels (dx right, dy down).
orbit_drag :: proc(o: ^Orbit, dx, dy: f32) {
	o.yaw -= dx * ORBIT_RAD_PER_PX
	o.pitch = clamp(o.pitch + dy * ORBIT_RAD_PER_PX, -PITCH_LIMIT, PITCH_LIMIT)
}

// Vertical wheel only: sideways trackpad swipes must not zoom (as sandtable).
orbit_zoom :: proc(o: ^Orbit, wheel_y: f32) {
	o.dist = max(o.dist * (1 - wheel_y * ORBIT_ZOOM_STEP), MIN_DIST)
}

// A drag that takes the scene along: what is at the target's distance stays
// under the mouse. win_h: the window's height in the drag's units.
orbit_pan :: proc(o: ^Orbit, dx, dy, win_h: f32) {
	v := orbit_view(o^)
	right, up := Vec3{v[0, 0], v[0, 1], v[0, 2]}, Vec3{v[1, 0], v[1, 1], v[1, 2]}
	k := 2 * o.dist * math.tan(math.to_radians(o.fovy_deg) / 2) / max(win_h, 1)
	o.target += (up * dy - right * dx) * k
}

orbit_view :: proc(o: Orbit) -> Mat4 {
	return look_at(orbit_position(o), o.target, {0, 1, 0})
}

// Right-handed look-at, camera looking down -z.
look_at :: proc(eye, target, up: Vec3) -> Mat4 {
	f := linalg.normalize(target - eye)
	s := linalg.normalize(linalg.cross(f, up))
	u := linalg.cross(s, f)
	return Mat4{
		s.x, s.y, s.z, -linalg.dot(s, eye),
		u.x, u.y, u.z, -linalg.dot(u, eye),
		-f.x, -f.y, -f.z, linalg.dot(f, eye),
		0, 0, 0, 1,
	}
}

// Perspective with clip depth 0 at `near` and 1 at `far` (WebGPU, Metal).
// fovy in degrees.
perspective :: proc(fovy_deg, aspect, near, far: f32) -> Mat4 {
	f := 1 / math.tan(math.to_radians(fovy_deg) * 0.5)
	return Mat4{
		f / aspect, 0, 0, 0,
		0, f, 0, 0,
		0, 0, far / (near - far), near * far / (near - far),
		0, 0, -1, 0,
	}
}

// Orthographic with clip depth 0 at `near` and 1 at `far` (the game camera).
ortho :: proc(left, right, bottom, top, near, far: f32) -> Mat4 {
	return Mat4{
		2 / (right - left), 0, 0, -(right + left) / (right - left),
		0, 2 / (top - bottom), 0, -(top + bottom) / (top - bottom),
		0, 0, 1 / (near - far), near / (near - far),
		0, 0, 0, 1,
	}
}

// The planes for a cloud, sandtable's too, so depth ranges match: ortho depth is
// linear, so wide planes cost nothing; the perspective near plane scales with
// the cloud.
clip_planes :: proc(extent: f32, is_ortho: bool, iso_distance: f32) -> (near, far: f32) {
	if is_ortho {
		return max(iso_distance - extent * 4, extent * 0.01), iso_distance + extent * 4
	}
	return max(extent * 0.005, 0.01), max(extent * 40, 100)
}

// The point that shows at `ndc` (-1 to 1, y up) as deep in the picture as
// `like` is: what is under the mouse, for something carried along with it.
unproject_beside :: proc(view, proj: Mat4, ndc: [2]f32, like: Vec3) -> Vec3 {
	c := view * [4]f32{like.x, like.y, like.z, 1}
	w := -c.z
	p := [4]f32{(ndc.x * w - proj[0, 2] * c.z) / proj[0, 0], (ndc.y * w - proj[1, 2] * c.z) / proj[1, 1], c.z, 1}
	d := p.xyz - {view[0, 3], view[1, 3], view[2, 3]}
	return {
		view[0, 0] * d.x + view[1, 0] * d.y + view[2, 0] * d.z,
		view[0, 1] * d.x + view[1, 1] * d.y + view[2, 1] * d.z,
		view[0, 2] * d.x + view[1, 2] * d.y + view[2, 2] * d.z,
	}
}
