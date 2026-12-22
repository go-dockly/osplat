package cpu

import "core:math"
import "core:testing"

@(private = "file")
round_splat :: proc(pos: [3]f32, sigma: f32) -> Packed_Splat {
	return {pos = pos, rgba = 0xff112233, rot = {0, 0, 0, 1}, scale = {f16(sigma), f16(sigma), f16(sigma), 0}}
}

@(private = "file")
camera_at :: proc(eye, target: Vec3, ortho_half_h: f32 = 0) -> Project_Camera {
	cam := Project_Camera{view = look_at(eye, target, {0, 1, 0}), screen = {1280, 720}, near = 0.1, far = 100}
	if ortho_half_h > 0 {
		half_w := ortho_half_h * cam.screen.x / cam.screen.y
		cam.proj = ortho(-half_w, half_w, -ortho_half_h, ortho_half_h, cam.near, cam.far)
		cam.ortho = true
	} else {
		cam.proj = perspective(40, cam.screen.x / cam.screen.y, cam.near, cam.far)
	}
	return cam
}

// A round splat straight ahead projects to a circle of σ·f/z pixels, so the
// conic is diagonal and equal, and the radius is 3 of those σ (plus the
// 0.3 px² filter).
@(test)
round_splat_on_axis :: proc(t: ^testing.T) {
	cam := camera_at({0, 0, 10}, {0, 0, 0})
	out, cull := project_splat(round_splat({0, 0, 0}, 0.1), cam)
	testing.expect_value(t, cull, Cull.Visible)
	f := cam.proj[1, 1] * 360 // fy in pixels
	s_px := f32(f16(0.1)) * f / 10 // the scale is stored as f16
	v := s_px * s_px + 0.3
	testing.expect(t, abs(out.conic[0] - 1 / v) < 1e-4 * (1 / v), "a = 1/σ²")
	testing.expect(t, abs(out.conic[2] - 1 / v) < 1e-4 * (1 / v), "c = 1/σ²")
	testing.expect(t, abs(out.conic[1]) < 1e-6, "no shear")
	testing.expect(t, abs(out.radius - 3 * math.sqrt(v)) < 1e-3, "3σ")
	testing.expect(t, abs(out.ndc.x) < 1e-6 && abs(out.ndc.y) < 1e-6, "centre")
	testing.expect_value(t, out.rgba, u32(0xff112233))
	testing.expect(t, out.depth > 0 && out.depth < 1, "depth in range")
}

// An elongated splat along world x seen from +z is wide, not tall; from +x
// it is a dot. The conic is the inverse covariance, so its smaller entry
// belongs to the longer axis.
@(test)
elongated_splat :: proc(t: ^testing.T) {
	s := Packed_Splat{pos = {0, 0, 0}, rot = {0, 0, 0, 1}, scale = {1, 0.01, 0.01, 0}}
	front, _ := project_splat(s, camera_at({0, 0, 10}, {0, 0, 0}))
	testing.expect(t, front.conic[0] < front.conic[2] / 100, "wide on screen")
	side, _ := project_splat(s, camera_at({10, 0, 0}, {0, 0, 0}))
	testing.expect(t, side.radius < front.radius / 10, "end on: small")
	// a quarter turn about z makes it tall instead
	h := f16(math.sqrt(f32(0.5)))
	s.rot = {0, 0, h, h}
	tall, _ := project_splat(s, camera_at({0, 0, 10}, {0, 0, 0}))
	testing.expect(t, tall.conic[2] < tall.conic[0] / 100, "tall after turning")
}

// Orthographic: size does not change with distance, and the radius in
// pixels is σ · pixels-per-metre.
@(test)
ortho_size_independent_of_distance :: proc(t: ^testing.T) {
	near, _ := project_splat(round_splat({0, 0, 0}, 0.2), camera_at({0, 0, 5}, {0, 0, 0}, 4))
	far, _ := project_splat(round_splat({0, 0, -50}, 0.2), camera_at({0, 0, 5}, {0, 0, 0}, 4))
	testing.expect(t, abs(near.radius - far.radius) < 1e-3, "same size")
	ppm := f32(720) / 8
	sg := f32(f16(0.2))
	want := 3 * math.sqrt(sg * ppm * sg * ppm + 0.3)
	testing.expect(t, abs(near.radius - want) < 1e-2, "σ in pixels")
}

@(test)
culling :: proc(t: ^testing.T) {
	cam := camera_at({0, 0, 10}, {0, 0, 0})
	_, c := project_splat(round_splat({0, 0, 20}, 0.1), cam)
	testing.expect_value(t, c, Cull.Behind)
	_, c = project_splat(round_splat({0, 0, 9.95}, 0.1), cam) // 5 cm ahead, near is 10 cm
	testing.expect_value(t, c, Cull.Near_Far)
	_, c = project_splat(round_splat({0, 0, -200}, 0.1), cam)
	testing.expect_value(t, c, Cull.Near_Far)
	_, c = project_splat(round_splat({30, 0, 0}, 0.01), cam)
	testing.expect_value(t, c, Cull.Off_Screen)
	// just off the edge, but big enough to reach in: drawn
	_, c = project_splat(round_splat({4.6, 0, 0}, 0.5), cam)
	testing.expect_value(t, c, Cull.Visible)
}

@(test)
radius_clamps :: proc(t: ^testing.T) {
	cam := camera_at({0, 0, 10}, {0, 0, 0})
	tiny, _ := project_splat(round_splat({0, 0, 0}, 1e-5), cam)
	testing.expect(t, abs(tiny.radius - 3 * math.sqrt(f32(0.3))) < 1e-4, "the filter alone: 1.64 px")
	huge, _ := project_splat(round_splat({0, 0, 9}, 50), cam)
	testing.expect_value(t, huge.radius, 1024)
}

@(test)
depth_keys_back_to_front :: proc(t: ^testing.T) {
	near, far := f32(0.05), f32(400)
	testing.expect(t, depth_key(100, near, far) < depth_key(10, near, far), "far sorts first")
	testing.expect_value(t, depth_key(far, near, far), 0)
	testing.expect_value(t, depth_key(near, near, far), u32(DEPTH_KEY_MAX))
	testing.expect_value(t, depth_key(1000, near, far), 0) // clamped
	testing.expect_value(t, depth_key(0, near, far), u32(DEPTH_KEY_MAX))
	// resolution: 1.4 mm apart at 10 m differ, at the scale promised
	testing.expect(t, depth_key(10, near, far) > depth_key(10.003, near, far), "3 mm at 10 m apart")
	step := math.ln(far / near) / DEPTH_KEY_MAX // relative depth per key step
	testing.expect(t, step < 1.5e-4, "0.014% per step")
}

// Hidden live: too faint, or too long on any axis; the limits themselves stay.
@(test)
clean_culls :: proc(t: ^testing.T) {
	cam := camera_at({0, 0, 10}, {0, 0, 0})
	s := round_splat({0, 0, 0}, 0.5)
	s.rgba = 51 << 24 // opacity 0.2
	see :: proc(s: Packed_Splat, cam: Project_Camera, c: Clean) -> Cull {
		cam := cam
		cam.clean = c
		_, cull := project_splat(s, cam)
		return cull
	}
	testing.expect_value(t, see(s, cam, {}), Cull.Visible)
	testing.expect_value(t, see(s, cam, {min_opacity = 0.2, max_size = 0.5}), Cull.Visible)
	testing.expect_value(t, see(s, cam, {min_opacity = 0.21}), Cull.Clean)
	testing.expect_value(t, see(s, cam, {max_size = 0.49}), Cull.Clean)
	testing.expect_value(t, see(s, cam, {below = 0, capped = true}), Cull.Visible)
	testing.expect_value(t, see(s, cam, {below = -0.1, capped = true}), Cull.Clean)
	testing.expect_value(t, see(s, cam, {below = -0.1}), Cull.Visible)
	s.scale = {0.01, 0.01, 2, 0}
	testing.expect_value(t, see(s, cam, {max_size = 1}), Cull.Clean)
}
