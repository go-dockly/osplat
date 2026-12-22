package cpu

import "core:strings"
import "core:testing"

@(private = "file")
NAMES := []string{
	"dji_0004_1a2b3c4d_000001.jpg", "dji_0004_1a2b3c4d_000002.jpg", "dji_0004_2_9f8e7d6c_000001.jpg", "dji_0004_2_9f8e7d6c_000002.jpg",
	"dji_0005_00ff00ff_000001.jpg", "dji_0005_00ff00ff_000002.jpg", "dji_0005_00ff00ff_000003.jpg", "dji_0005_00ff00ff_000004.jpg", "dji_0005_00ff00ff_000005.jpg",
}

@(private = "file")
held_as :: proc(t: ^testing.T, listed: []string, video, want: string, loc := #caller_location) {
	held, err := hold_out(NAMES, listed, video, context.temp_allocator)
	testing.expect_value(t, err, "", loc)
	b := strings.builder_make(context.temp_allocator)
	for h in held do strings.write_byte(&b, 'x' if h else '.')
	testing.expect_value(t, strings.to_string(b), want, loc)
}

@(test)
a_pass_or_a_list_is_held_out :: proc(t: ^testing.T) {
	held_as(t, nil, "", "x.......x")
	// a video by its name as anyone writes it, and not another that begins the same
	for v in ([]string{"DJI_0004.MP4", "dji_0004", "videos/DJI-0004.mov", "dji_0004_1a2b3c4d"}) do held_as(t, nil, v, "xx.......")
	held_as(t, nil, "DJI_0004_2", "..xx.....")
	held_as(t, {"# the corner", "", " dji_0005_00ff00ff_000002.jpg "}, "", ".....x...")
	held_as(t, {"dji_0005_00ff00ff_000002.jpg"}, "DJI_0004", "xx...x...")
}

@(test)
what_cannot_be_held_out_is_said :: proc(t: ^testing.T) {
	_, err := hold_out(NAMES, nil, "DJI_0009", context.temp_allocator)
	testing.expect(t, strings.contains(err, "dji_0009") && strings.contains(err, "dji_0004_1a2b3c4d, dji_0004_2_9f8e7d6c, dji_0005_00ff00ff"), err)
	_, err = hold_out(NAMES, {"dji_0005_00ff00ff_000002.jpg", "nope.jpg"}, "", context.temp_allocator)
	testing.expect(t, strings.contains(err, "1 of the 2") && strings.contains(err, "nope.jpg"), err)
	_, err = hold_out(NAMES, {"# nothing"}, "", context.temp_allocator)
	testing.expect(t, err != "")
	_, err = hold_out(NAMES[4:], nil, "dji_0005", context.temp_allocator)
	testing.expect(t, strings.contains(err, "none is left"), err)
}
