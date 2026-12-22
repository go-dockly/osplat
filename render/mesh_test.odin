package render

import "core:testing"

@(test)
clips_are_whole_pixels_of_the_target :: proc(t: ^testing.T) {
	testing.expect_value(t, mesh_scissor({10, 20, 110, 70}, {2, 2}, 640, 480), [4]u32{20, 40, 200, 100})
	testing.expect_value(t, mesh_scissor({-5, -5, 1000, 1000}, {1, 1}, 640, 480), [4]u32{0, 0, 640, 480}) // wgpu refuses one past the edge
	testing.expect_value(t, mesh_scissor({700, 10, 900, 20}, {1, 1}, 640, 480).z, 0)
	testing.expect_value(t, mesh_scissor({50, 10, 40, 20}, {1, 1}, 640, 480).z, 0)
	// neighbours meet: no pixel of both or of neither
	a, b := mesh_scissor({0, 0, 33.3, 9}, {1.5, 1.5}, 640, 480), mesh_scissor({33.3, 0, 60, 9}, {1.5, 1.5}, 640, 480)
	testing.expect_value(t, a.x + a.z, b.x)
}
