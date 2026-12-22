package spz

import "core:fmt"
import "core:os"
import "core:strings"
import "core:time"

import "../cpu"

// Writes what the viewer keeps of the source (cut, crop, keep, the live cut)
// to `dst`: a .ply copies the source's records (cpu.export_ply) and, for a
// .spz, ospz converts that .ply as its cli does; a .spz source is written
// as a .spz (spz.export_spz).
export_cut :: proc(src, dst: string, filter: cpu.Export_Filter) -> bool {
	lower := strings.to_lower(dst, context.temp_allocator)
	want_spz := strings.has_suffix(lower, ".spz")
	abs :: proc(p: string) -> string {return os.get_absolute_path(p, context.temp_allocator) or_else p}
	if !file_is_ply(src) {
		if !want_spz {
			fmt.eprintln("export: a .spz source exports as .spz")
			return false
		}
		fmt.printfln("export: reading %s again for every attribute...", src)
		t0 := time.tick_now()
		kept, total, err := export_spz(src, dst, filter)
		if err != "" {
			fmt.eprintfln("export: %s", err)
			return false
		}
		fmt.printfln("export: %d of %d splats (%.1f%%) in %.1f s -> %s", kept, total, 100 * f64(kept) / f64(max(total, 1)), time.duration_seconds(time.tick_since(t0)), abs(dst))
		return true
	}
	ply := dst
	if want_spz do ply = fmt.tprintf("%s.ply", strings.trim_suffix(strings.trim_suffix(dst, ".spz"), ".SPZ"))
	fmt.printfln("export: reading %s again for the full records...", src)
	info, err := cpu.export_ply(src, ply, filter)
	if err != "" {
		fmt.eprintfln("export: %s", err)
		return false
	}
	fmt.printfln(
		"export: %d of %d records (%.1f%%), %.2f GB in %.1f s -> %s",
		info.kept, info.total, 100 * f64(info.kept) / f64(max(info.total, 1)), f64(info.bytes) / 1e9, info.seconds, abs(ply),
	)
	if want_spz {
		fmt.println("export: converting to .spz with ospz...")
		t0 := time.tick_now()
		n, serr := ply_to_spz(ply, dst)
		if serr != "" {
			fmt.eprintfln("export: %s", serr)
			return false
		}
		fmt.printfln("export: %d points in %.1f s -> %s", n, time.duration_seconds(time.tick_since(t0)), abs(dst))
	}
	return true
}

// The format by the first bytes, not the name: "ply" or anything else (.spz).
file_is_ply :: proc(path: string) -> bool {
	f, err := os.open(path)
	if err != nil do return true // and the .ply loader says what is wrong
	defer os.close(f)
	head: [3]u8
	n, _ := os.read(f, head[:])
	return is_ply(head[:n]) || n < 3
}
