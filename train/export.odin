package train

import "core:fmt"
import "core:os"
import "core:strings"

import "../cpu"
import "../spz"

EXPORT_CHUNK :: 65536 // splats converted and written at a time

// Trained splats as a 3DGS .ply; for a .spz, that .ply beside it converted by
// ospz. With sh_degree > 0 their SH too (rest: cpu.SH_TRAIN_FLOATS a splat,
// training's layout); otherwise base colour only.
export_trained :: proc(trained: []Splat_32, dst: string, rest: []f32 = nil, sh_degree := 0) -> bool {
	lower := strings.to_lower(dst, context.temp_allocator)
	want_spz := strings.has_suffix(lower, ".spz")
	ply := dst
	if want_spz do ply = fmt.tprintf("%s.ply", strings.trim_suffix(strings.trim_suffix(dst, ".spz"), ".SPZ"))
	if err := export_trained_ply(trained, ply, rest, sh_degree); err != "" {
		fmt.eprintfln("export: %s: %s", ply, err)
		return false
	}
	fmt.printfln("export: %d trained splats%s -> %s", len(trained), fmt.tprintf(" with SH of degree %d", sh_degree) if sh_degree > 0 else "", os.get_absolute_path(ply, context.temp_allocator) or_else ply)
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

@(private = "file")
export_trained_ply :: proc(trained: []Splat_32, ply: string, rest: []f32, sh_degree: int) -> string {
	w, err := cpu.train_ply_begin(ply, len(trained), sh_degree)
	if err != "" do return err
	s64 := make([]cpu.Train_Splat, min(EXPORT_CHUNK, len(trained)))
	defer delete(s64)
	werr := ""
	for first := 0; first < len(trained) && werr == ""; first += EXPORT_CHUNK {
		n := min(EXPORT_CHUNK, len(trained) - first)
		for p, i in trained[first:][:n] do s64[i] = splat_64(p)
		werr = cpu.train_ply_write(w, s64[:n], rest[first * cpu.SH_TRAIN_FLOATS:][:n * cpu.SH_TRAIN_FLOATS] if sh_degree > 0 else nil)
	}
	cerr := cpu.train_ply_end(w)
	return werr if werr != "" else cerr
}
