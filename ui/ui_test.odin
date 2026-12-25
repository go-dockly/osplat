package ui

import "core:testing"

@(test)
durations :: proc(t: ^testing.T) {
	for c in ([]struct{s: f64, want: string}{{-3, "0 s"}, {59.4, "59 s"}, {59.6, "1 min"}, {3569, "59 min"}, {3600, "1 h 0 min"}, {7500, "2 h 5 min"}}) {
		testing.expect_value(t, duration(c.s), c.want)
	}
}

@(test)
counts :: proc(t: ^testing.T) {
	testing.expect_value(t, splat_count(572), "572")
	testing.expect_value(t, splat_count(45_678), "46 thousand")
	testing.expect_value(t, splat_count(999_600), "1.0 million")
	testing.expect_value(t, splat_count(8_540_000), "8.5 million")
}

@(test)
phases :: proc(t: ^testing.T) {
	for c in ([]struct{stage: string, want: Phase}{{"measure", .Frames}, {"matching", .Cameras}, {"mapping", .Cameras}, {"repair", .Training}, {"clean", .Finishing}, {"copy", .Mesh}, {"mesh", .Mesh}, {"holes", .Mesh}, {"report", .Mesh}}) {
		p, ok := phase_of(c.stage)
		testing.expectf(t, ok && p == c.want, "%s: %v", c.stage, p)
	}
	_, ok := phase_of("checkpoint")
	testing.expect(t, !ok)
}
