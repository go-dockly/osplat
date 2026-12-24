package cpu

import "core:math"
import "core:math/linalg"
import "core:testing"

// The ends are the views themselves, the middle stands & looks between them, and
// going back moves it straight away from what it looks at.
@(test)
view_between_is_between :: proc(t: ^testing.T) {
	a := look_at({4, 1, 0}, {0, 0, 0}, {0, 1, 0})
	b := look_at({0, 1, 4}, {0, 0, 0}, {0, 1, 0})
	same :: proc(x, y: Mat4) -> bool {
		for i in 0 ..< 4 do for j in 0 ..< 4 do if abs(x[i, j] - y[i, j]) > 1e-5 do return false
		return true
	}
	testing.expect(t, same(view_between(a, b, 0, 0), a) && same(view_between(a, b, 1, 0), b))
	m := view_between(a, b, 0.5, 0)
	eye := (m * [4]f32{2, 1, 2, 1}).xyz
	testing.expectf(t, linalg.length(eye) < 1e-5, "its eye is %v off", eye)
	ahead := (m * [4]f32{0, 0, 0, 1}).xyz
	testing.expectf(t, abs(ahead.x) < 1e-4 && ahead.z < -2 && abs(ahead.y) < 0.4, "what both look at is at %v", ahead)
	back := (view_between(a, b, 0.5, 1.5) * [4]f32{0, 0, 0, 1}).xyz
	testing.expect(t, linalg.length(back - ahead - {0, 0, -1.5}) < 1e-5)

	// round what it looks at: as far as told, looking at it, never from below
	up := Vec3{0, 1, 0}
	for turn in ([3]f32{-0.7, 0, 0.7}) do for lift in ([3]f32{-2, 0.3, 2}) {
		v := view_around({4, 1, 0}, {0, 0, 0}, up, turn, lift, 1.5)
		e := view_eye(v)
		testing.expectf(t, abs(linalg.length(e) - 1.5 * math.sqrt(f32(17))) < 1e-3, "%v from it", linalg.length(e))
		testing.expect(t, e.y > 0.5 && e.y < 6.1 && abs(math.atan2(-e.z, e.x) - turn) < 1e-3)
		at := (v * [4]f32{0, 0, 0, 1}).xyz
		testing.expect(t, abs(at.x) < 1e-4 && abs(at.y) < 1e-4 && at.z < 0)
	}
	testing.expect(t, linalg.length(view_eye(view_around({0, 5, 0}, {0, 0, 0}, up, 0, 0, 1))) > 4.9)

	// eight round a circle looking in, one looking up: a neighbour is one beside it
	views: [9]Mat4
	for k in 0 ..< 8 {
		w := f32(k) * math.PI / 4
		views[k] = look_at({3 * math.cos(w), 0, 3 * math.sin(w)}, {0, 0, 0}, {0, 1, 0})
	}
	views[8] = look_at({3, 0, 0.1}, {3, 9, 0.1}, {1, 0, 0})
	for pick in 0 ..< 8 {
		n := view_neighbour(views[:], 0, 3, pick)
		testing.expectf(t, n == 1 || n == 7, "%d is no neighbour of 0", n)
	}
	testing.expect(t, view_neighbour(views[:], 8, 3, 0) == 8)
}
