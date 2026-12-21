package train

import "core:fmt"
import "core:os"
import "core:strings"

import "../cpu"
import "../spz"

// --train with --export: the trained splats as a 3DGS .ply (SH degree 0);
// for a .spz, that .ply beside it converted by ospz.
export_trained :: proc(trained: []Splat_32, dst: string) -> bool {
	lower := strings.to_lower(dst, context.temp_allocator)
	want_spz := strings.has_suffix(lower, ".spz")
	ply := dst
	if want_spz do ply = fmt.tprintf("%s.ply", strings.trim_suffix(strings.trim_suffix(dst, ".spz"), ".SPZ"))
	s64 := make([]cpu.Train_Splat, len(trained))
	defer delete(s64)
	for p, i in trained do s64[i] = splat_64(p)
	if err := cpu.write_train_ply(ply, s64); err != "" {
		fmt.eprintfln("export: %s: %s", ply, err)
		return false
	}
	fmt.printfln("export: %d trained splats -> %s", len(trained), os.get_absolute_path(ply, context.temp_allocator) or_else ply)
	if want_spz {
		n, serr := spz.ply_to_spz(ply, dst)
		if serr != "" {
			fmt.eprintfln("export: %s", serr)
			return false
		}
		fmt.printfln("export: %d points -> %s", n, os.get_absolute_path(dst, context.temp_allocator) or_else dst)
	}
	return true
}
