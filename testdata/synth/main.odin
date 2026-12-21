package synth

// Writes a synthetic 3DGS .ply in Brush's layout (62 float32 per record:
// x y z, nx ny nz, f_dc_0..2, f_rest_0..44, opacity, scale_0..2, rot_0..3) and
// frame (COLMAP RDF: y down, so height h is y = -h). A ground, a house with a
// pitched roof, a tree and a few floating spheres: shapes whose upright pose
// and colours are easy to check, at any size up to and past the 8.54 M of the
// real capture, which stays private. A GPU check needs no photos, so this is
// what CI runs --check on (testdata/run.sh), beside assets/lizard.spz.
//
//   odin run testdata/synth -- out.ply 8540000

import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:os"
import "core:strconv"

PROPS :: 62
SH_C0 :: f32(0.28209479177387814)

main :: proc() {
	if len(os.args) != 3 {
		fmt.eprintln("usage: synth out.ply count")
		os.exit(2)
	}
	n, ok := strconv.parse_int(os.args[2])
	if !ok || n <= 0 {
		fmt.eprintln("count must be a positive integer")
		os.exit(2)
	}
	f, err := os.create(os.args[1])
	if err != nil {
		fmt.eprintfln("%s: %v", os.args[1], err)
		os.exit(1)
	}
	defer os.close(f)

	header := fmt.tprintf("ply\nformat binary_little_endian 1.0\ncomment synthetic scene from osplat testdata/synth\nelement vertex %d\n", n)
	os.write_string(f, header)
	names := [?]string{"x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"}
	for s in names do os.write_string(f, fmt.tprintf("property float %s\n", s))
	for i in 0 ..< 45 do os.write_string(f, fmt.tprintf("property float f_rest_%d\n", i))
	for s in ([?]string{"opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"}) {
		os.write_string(f, fmt.tprintf("property float %s\n", s))
	}
	os.write_string(f, "end_header\n")

	rng := rand.create(7)
	context.random_generator = rand.default_random_generator(&rng)

	BATCH :: 65536
	buf := make([]f32le, BATCH * PROPS)
	defer delete(buf)
	for first := 0; first < n; first += BATCH {
		m := min(BATCH, n - first)
		for i in 0 ..< m do write_splat(buf[i * PROPS:][:PROPS])
		bytes := ([^]u8)(raw_data(buf))[:m * PROPS * 4]
		if _, werr := os.write(f, bytes); werr != nil {
			fmt.eprintfln("write: %v", werr)
			os.exit(1)
		}
	}
	fmt.printfln("%s: %d splats, %d bytes each", os.args[1], n, PROPS * 4)
}

// One splat at a random place in the scene, in the file's RDF frame.
write_splat :: proc(r: []f32le) {
	u :: proc(lo, hi: f32) -> f32 {return rand.float32_range(lo, hi)}
	pos: [3]f32 // RUB while building: x right, y up, z back
	col: [3]f32
	size := f32(0.05)
	switch k := rand.float32(); {
	case k < 0.45: // ground, 40 x 40 m, grass with a grey path along x
		pos = {u(-20, 20), 0, u(-20, 20)}
		col = {0.25, 0.5, 0.2} if abs(pos.z) > 1.5 else {0.55, 0.55, 0.5}
		size = 0.12
	case k < 0.75: // house walls: 8 x 6 m, 4 m high, white with a red door on +z
		side := rand.int_max(4)
		t, h := u(-1, 1), u(0, 4)
		switch side {
		case 0: pos = {t * 4, h, 3}
		case 1: pos = {t * 4, h, -3}
		case 2: pos = {4, h, t * 3}
		case: pos = {-4, h, t * 3}
		}
		col = {0.9, 0.88, 0.82}
		if side == 0 && abs(pos.x) < 0.6 && h < 2.2 do col = {0.8, 0.1, 0.1}
	case k < 0.9: // roof, ridge along x at 6 m
		x, s := u(-4.3, 4.3), u(-1, 1)
		pos = {x, 6 - 2 * abs(s), s * 3.3}
		col = {0.35, 0.18, 0.12}
	case k < 0.97: // tree at (9, 0, 5): trunk and a green ball
		if rand.float32() < 0.2 {
			pos = {9 + u(-0.2, 0.2), u(0, 3), 5 + u(-0.2, 0.2)}
			col = {0.35, 0.25, 0.15}
		} else {
			d := random_unit() * math.cbrt(rand.float32()) * 2.2
			pos = [3]f32{9, 4.5, 5} + d
			col = {0.15, 0.45, 0.15}
		}
	case: // three spheres above the house: red x, green y (higher), blue z
		which := rand.int_max(3)
		centres := [3][3]f32{{6, 8, 0}, {0, 11, 0}, {0, 8, 6}}
		c := centres[which]
		pos = c + random_unit() * 0.7
		col = {0, 0, 0}
		col[which] = 0.9
	}

	rot := [4]f32{u(-1, 1), u(-1, 1), u(-1, 1), u(-1, 1)} // w x y z, not normalised, as Brush writes
	for k in 0 ..< 3 do col[k] = clamp(col[k] + u(-0.04, 0.04), 0, 1)

	// to the file's frame: RDF, y = -height, z = -back
	r[0], r[1], r[2] = f32le(pos.x), f32le(-pos.y), f32le(-pos.z)
	r[3], r[4], r[5] = 0, 0, 0
	for k in 0 ..< 3 do r[6 + k] = f32le((col[k] - 0.5) / SH_C0)
	for k in 0 ..< 45 do r[9 + k] = 0
	r[54] = f32le(u(1, 4)) // opacity logit: alpha 0.73-0.98
	for k in 0 ..< 3 do r[55 + k] = f32le(math.ln(size * u(0.3, 1.2)))
	for k in 0 ..< 4 do r[58 + k] = f32le(rot[k])
}

random_unit :: proc() -> [3]f32 {
	for {
		v := [3]f32{rand.float32_range(-1, 1), rand.float32_range(-1, 1), rand.float32_range(-1, 1)}
		l := math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
		if l > 1e-3 && l <= 1 do return v / l
	}
}
