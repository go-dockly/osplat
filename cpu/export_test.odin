package cpu

import "core:bytes"
import "core:fmt"
import "core:math"
import "core:os"
import "core:testing"

// x y z, an extra the viewer never reads (f_rest_0), dc, opacity, log
// scale, rot (w x y z): the file's frame (RDF), so the viewer's y and z are
// the negatives.
@(private = "file")
PROPS := []string{
	"float x", "float y", "float z", "float f_rest_0",
	"float f_dc_0", "float f_dc_1", "float f_dc_2", "float opacity",
	"float scale_0", "float scale_1", "float scale_2",
	"float rot_0", "float rot_1", "float rot_2", "float rot_3",
}

@(private = "file")
rec :: proc(x, y_up, z_back: f64, extra: f64, opacity := 5.0, log_scale := -3.0) -> []f64 {
	r := make([]f64, len(PROPS), context.temp_allocator)
	v := [?]f64{x, -y_up, -z_back, extra, 0.1, 0.2, 0.3, opacity, log_scale, log_scale, log_scale, 1, 0, 0, 0}
	copy(r, v[:])
	return r
}

@(private = "file")
temp :: proc(name: string) -> string {
	return fmt.tprintf("%s/osplat_export_%s.ply", os.temp_directory(context.temp_allocator) or_else "/tmp", name)
}

// The cut file holds the kept records byte for byte, the extra property
// included, in order; the header says how many and names the cut; what the
// loader drops (transparent) is not kept.
@(test)
export_keeps_records_whole :: proc(t: ^testing.T) {
	records := [][]f64{
		rec(0, 1, 0, 11),           // inside
		rec(20, 1, 0, 12),          // outside the footprint
		rec(1, 30, 1, 13),          // above the top
		rec(-1, 2, -1, 14),         // inside
		rec(0.5, 1, 0.5, 15, -9),   // inside but transparent: the loader drops it
	}
	src := temp("src")
	dst := temp("dst")
	data := make_ply(PROPS, records)
	testing.expect(t, os.write_entire_file(src, data) == nil)
	defer os.remove(src)
	defer os.remove(dst)

	cut := Cut{kind = .Rect, centre = {0, 0}, half = {5, 5}, heights = true, bottom = -1, top = 10}
	info, err := export_ply(src, dst, {cut = cut})
	testing.expectf(t, err == "", "export: %s", err)
	testing.expect(t, info.total == 5 && info.kept == 2, "two of five")
	testing.expect(t, info.seconds > 0, "timed")

	out, rerr := os.read_entire_file(dst, context.temp_allocator)
	testing.expect(t, rerr == nil)
	h, perr, _ := ply_parse_header(out)
	testing.expect_value(t, perr, Ply_Error.None)
	testing.expect_value(t, h.count, 2)
	testing.expect_value(t, h.stride, len(PROPS) * 4)
	testing.expect(t, bytes.contains(out[:h.data_offset], transmute([]u8)format_cut(cut)), "the header names the cut")
	sh, _, _ := ply_parse_header(data)
	want := [2]int{0, 3}
	for k in 0 ..< 2 {
		got := out[h.data_offset + k * h.stride:][:h.stride]
		orig := data[sh.data_offset + want[k] * sh.stride:][:sh.stride]
		testing.expectf(t, bytes.equal(got, orig), "record %d is the source's record %d byte for byte", k, want[k])
	}
	testing.expect_value(t, i64(len(out)), info.bytes)

	// and the export loads back as what the viewer showed
	back, binfo, lerr, _ := load_ply(dst, context.temp_allocator)
	testing.expect(t, lerr == .None && binfo.kept == 2 && back[1].pos == {-1, 2, -1})
}

// Contain: a big faint streak whose centre is inside but whose visible
// extent reaches across the edge goes; a small splat beside it stays; a
// splat too faint to show counts by its centre alone.
@(test)
contain_takes_the_streaks :: proc(t: ^testing.T) {
	c := Cut{kind = .Rect, centre = {0, 0}, half = {5, 5}, angle = 0}
	streak := Packed_Splat{pos = {4, 0, 0}, rgba = 128 << 24, rot = {0, 0, 0, 1}, scale = {2, 0.05, 0.05, 0}} // 2 m sigma along x
	small := Packed_Splat{pos = {4, 0, 0}, rgba = 255 << 24, rot = {0, 0, 0, 1}, scale = {0.05, 0.05, 0.05, 0}}
	testing.expect(t, inside_cut_splat(c, streak) && inside_cut_splat(c, small), "centres: both in")
	c.contain = true
	testing.expect(t, !inside_cut_splat(c, streak), "the streak reaches 4 + k * 2 m past the edge at 5")
	testing.expect(t, inside_cut_splat(c, small), "the small one fits")
	// k for alpha 128/255: sqrt(2 ln 128) = 3.115, capped at 3
	e := cut_reach(c, streak)
	testing.expect(t, abs(e.x - 3 * 2) < 0.01 && abs(e.z - 3 * 0.05) < 0.001, "3 sigma along u, along y")
	faint := streak
	faint.rgba = 1 << 24 // 1/255: drawn nowhere
	testing.expect(t, inside_cut_splat(c, faint), "an invisible splat counts by its centre")
	// heights: the same splat standing up through the top
	c.heights, c.bottom, c.top = true, -1, 1
	tall := Packed_Splat{pos = {0, 0.5, 0}, rgba = 255 << 24, rot = {0, 0, 0, 1}, scale = {0.05, 0.5, 0.05, 0}}
	testing.expect(t, !inside_cut_splat(c, tall), "reaches over the top")
	tall.pos.y = 0
	testing.expect(t, abs(cut_reach(c, tall).z - min(f32(3), math.sqrt(2 * math.ln(f32(255)))) * f32(f16(0.5))) < 1e-3)

	// the flag keeps it
	back, ok := parse_cut(format_cut(c))
	testing.expect(t, ok && back == c, "contain round trips")
	plain, ok2 := parse_cut("rect,0,0,1,1,0,contain")
	testing.expect(t, ok2 && plain.contain && !plain.heights)
}

// --keep (and --crop) exported: the file loads back as exactly the splats
// the viewer keeps (load, crop, keep_most), in order, ties included, and
// the header says how it was pruned.
@(test)
export_keeps_the_share_the_viewer_keeps :: proc(t: ^testing.T) {
	records := make([dynamic][]f64, context.temp_allocator)
	for i in 0 ..< 60 {
		// opacity and size vary; every 7th is a tie of the same importance
		op := 1.0 + f64(i % 11) * 0.3
		ls := -4.0 + f64(i % 5) * 0.4
		if i % 7 == 0 do op, ls = 2.0, -3.2
		append(&records, rec(f64(i % 10) - 5, 1, f64(i / 10) - 3, f64(i), op, ls))
	}
	append(&records, rec(0, 1, 0, 99, -9)) // transparent: the loader drops it
	src := temp("keep_src")
	dst := temp("keep_dst")
	data := make_ply(PROPS, records[:])
	testing.expect(t, os.write_entire_file(src, data) == nil)
	defer os.remove(src)
	defer os.remove(dst)

	poly := [][2]f32{{-4.5, -10}, {10, -10}, {10, 10}, {-4.5, 10}} // drops x = -5
	for keep in ([]f32{0.5, 0.35, 1}) {
		info, err := export_ply(src, dst, {crop = poly, keep = keep})
		testing.expectf(t, err == "", "export: %s", err)

		all, _, lerr, _ := load_ply(src, context.temp_allocator)
		testing.expect(t, lerr == .None)
		want, _ := keep_most(crop(all, poly), keep)
		back, _, berr, _ := load_ply(dst, context.temp_allocator)
		testing.expect(t, berr == .None)
		testing.expectf(t, len(back) == len(want) && info.kept == len(want), "keep %v: %d exported, the viewer keeps %d", keep, len(back), len(want))
		if len(back) != len(want) do continue
		for i in 0 ..< len(want) do testing.expectf(t, back[i] == want[i], "keep %v: splat %d is the viewer's", keep, i)

		out, _ := os.read_entire_file(dst, context.temp_allocator)
		h, _, _ := ply_parse_header(out)
		testing.expect_value(t, bytes.contains(out[:h.data_offset], transmute([]u8)fmt.tprintf("--keep %g", keep)), keep < 1)
		testing.expect(t, bytes.contains(out[:h.data_offset], transmute([]u8)string("--crop \"-4.5,-10;")), "the header names the crop")
	}
}

// --min-opacity and --max-size: the faint and the long dropped, the export
// and the viewer's load keeping the same splats.
@(test)
export_drops_floaters :: proc(t: ^testing.T) {
	records := [][]f64{
		rec(0, 1, 0, 11),              // opaque, 5 cm
		rec(1, 1, 0, 12, -3.5),        // opacity 0.03: a floater
		rec(2, 1, 0, 13, 5, 1.0),      // 2.7 m long
		rec(3, 1, 0, 14, -2.5, 0.5),   // opacity 0.08, 1.6 m
	}
	src, dst := temp("floaters_src"), temp("floaters_dst")
	testing.expect(t, os.write_entire_file(src, make_ply(PROPS, records)) == nil)
	defer os.remove(src)
	defer os.remove(dst)
	c := Clean{min_opacity = 0.05, max_size = 2}
	info, err := export_ply(src, dst, {clean = c})
	testing.expect_value(t, err, "")
	testing.expect_value(t, info.kept, 2)
	loaded, _, lerr, _ := load_ply(src, context.temp_allocator)
	testing.expect_value(t, lerr, Ply_Error.None)
	kept, faint, large, high, loose := clean(loaded, c)
	testing.expect_value(t, loose, 0)
	testing.expect_value(t, high, 0)
	testing.expect_value(t, faint, 1)
	testing.expect_value(t, large, 1)
	again, _, _, _ := load_ply(dst, context.temp_allocator)
	testing.expect_value(t, len(again), len(kept))
	for p, i in again do testing.expect(t, p == kept[i], "the export and the load keep other splats")
}

// What the window hides live is left out of its export, on top of the load's.
@(test)
export_drops_what_is_hidden_live :: proc(t: ^testing.T) {
	splat :: proc(alpha: u32, size: f16) -> Packed_Splat {return {rgba = alpha << 24, rot = {0, 0, 0, 1}, scale = {size, 0.01, 0.01, 0}}}
	splats := []Packed_Splat{splat(255, 0.1), splat(20, 0.1), splat(255, 3), splat(5, 0.1), splat(255, 0.1)}
	loaded := []bool{true, true, true, true, false}
	keep := export_select(splats, loaded, {clean = {min_opacity = 0.05}, live_clean = {min_opacity = 0.1, max_size = 2}})
	defer delete(keep)
	for want, i in ([]bool{true, false, false, false, false}) do testing.expectf(t, keep[i] == want, "splat %d", i)
	header, err := export_header("ply\nelement vertex 5\nend_header\n", 1, {live_clean = {max_size = 2, below = -1.5, capped = true}})
	testing.expect(t, err == "" && header == "ply\ncomment cleaned by osplat: --max-size 2\ncomment cleaned by osplat: --below -1.5\nelement vertex 1\nend_header\n", header)
}

// --attached: a floor with a post on it stays, a cloud over it and a lone
// splat go, a gap under the cell's size does not part a wall; the export
// chooses as the load does, and what another limit dropped holds nothing up.
@(test)
export_drops_what_hangs_free :: proc(t: ^testing.T) {
	splats := make([dynamic]Packed_Splat, context.temp_allocator)
	put :: proc(s: ^[dynamic]Packed_Splat, x, y, z: f32, size: f16 = 0.1) {
		append(s, Packed_Splat{pos = {x, y, z}, rgba = 230 << 24, rot = {0, 0, 0, 1}, scale = {size, size, 0.01, 0}})
	}
	for x in 0 ..< 30 do for z in 0 ..< 30 do put(&splats, 0.2 * f32(x), 0, 0.2 * f32(z))
	for y in 1 ..= 20 do put(&splats, 3, 0.2 * f32(y), 3)    // the post
	for y in 0 ..< 10 do put(&splats, 6.5, 0.2 * f32(y), 3)  // a wall 0.7 m off the floor
	scene := len(splats)
	for x in 0 ..< 10 do for z in 0 ..< 10 do put(&splats, 0.2 * f32(x), 7, 0.2 * f32(z)) // the cloud
	put(&splats, 30, 2, 30)
	cloud := len(splats)
	for y in 1 ..= 16 do put(&splats, 0.5, 0.4 * f32(y), 0.5, 3) // blobs from the floor to the cloud, too large
	loaded := make([]bool, len(splats), context.temp_allocator)
	for &l in loaded do l = true
	c := Clean{max_size = 2, attached = 0.75}
	keep := export_select(splats[:], loaded, {clean = c})
	defer delete(keep)
	for k, i in keep do testing.expectf(t, k == (i < scene), "splat %d at %.1f: %v", i, splats[i].pos, k)
	kept, _, large, _, loose := clean(splats[:], c)
	testing.expect(t, len(kept) == scene && loose == cloud - scene && large == 16)
	header, _ := export_header("ply\nelement vertex 5\nend_header\n", 1, {clean = {attached = 0.75}})
	testing.expect(t, header == "ply\ncomment cleaned by osplat: --attached 0.75\nelement vertex 1\nend_header\n", header)
}

// What was deleted by hand goes, by its place among the splats the load kept
// (not among the file's), and before the cut applied live.
@(test)
deleted_by_hand_goes :: proc(t: ^testing.T) {
	splats: [6]Packed_Splat
	for &p, i in splats do p = {pos = {f32(i), 0, 0}, rgba = 255 << 24, rot = {0, 0, 0, 1}, scale = {0.1, 0.1, 0.1, 0}}
	splats[1].rgba = 5 << 24
	loaded := []bool{true, true, false, true, true, true}
	marks := []Marks{{}, {.Deleted}, {.Selected}, {}} // of 0, 3, 4, 5
	f := Export_Filter{clean = {min_opacity = 0.05}, marks = marks, live = {kind = .Rect, half = {4.5, 1}}}
	keep, ok := export_select(splats[:], loaded, f)
	defer delete(keep)
	testing.expect(t, ok)
	for want, i in ([6]bool{true, false, false, false, true, false}) do testing.expectf(t, keep[i] == want, "splat %d", i)
	f.marks = marks[:3]
	other, same := export_select(splats[:], loaded, f)
	defer delete(other)
	testing.expect(t, !same, "marks of another file")
	header, _ := export_header("ply\nelement vertex 6\nend_header\n", 2, {marks = marks})
	testing.expect(t, header == "ply\ncomment cleaned by osplat: 1 splats removed by hand or before the sky\nelement vertex 2\nend_header\n", header)
}

// The window's share: of what the deletions and the live limits leave, the
// most important, and the header says so.
@(test)
export_keeps_a_share_of_what_is_left :: proc(t: ^testing.T) {
	splats: [6]Packed_Splat
	for &p, i in splats do p = {pos = {f32(i), 0, 0}, rgba = 255 << 24, rot = {0, 0, 0, 1}, scale = {0.1 * f16(i + 1), 0.1, 0.01, 0}}
	loaded := []bool{true, true, true, true, false, true}
	marks := []Marks{{}, {}, {}, {}, {.Deleted}} // the last, the largest, is gone
	keep, ok := export_select(splats[:], loaded, {marks = marks, share = 0.5})
	defer delete(keep)
	testing.expect(t, ok)
	for want, i in ([]bool{false, false, true, true, false, false}) do testing.expectf(t, keep[i] == want, "splat %d", i)
	header, err := export_header("ply\nelement vertex 6\nend_header\n", 2, {share = 0.5})
	testing.expect(t, err == "" && header == "ply\ncomment pruned by osplat: --keep 0.5\nelement vertex 2\nend_header\n", header)
}
