package main

// The splats to show or train: a 3DGS .ply, a .spz, or COLMAP's points with
// --from-points; then --cut, --crop and --keep, in place.

import "core:fmt"
import "core:os"
import "core:slice"
import "core:time"

import "check"
import "cpu"
import "spz"
import "viewer"

Source :: struct {
	cloud:           []cpu.Packed_Splat,
	cloud_alloc:     []cpu.Packed_Splat, // what to free, when pruning took a part of it
	train_full:      []cpu.Packed_Splat, // --train: the splats before --keep
	using scene:     viewer.Scene,       // its bounds, ground and format
}

// Loads what the flags say; a file that cannot be read, or nothing left after
// pruning, is said and exits.
load_source :: proc(opts: Options) -> Source {
	cloud, cloud_alloc, train_full: []cpu.Packed_Splat
	info: cpu.Load_Info
	ground_y: f32
	default_heights := [2]f32{-1, 10}
	source_is_ply := true
	if opts.from_points {
		// COLMAP's points as the starting splats (cpu/mcmc.odin)
		t0 := time.tick_now()
		model, err := cpu.read_colmap(opts.colmap)
		if err != "" {
			fmt.eprintfln("photos: %s", err)
			os.exit(1)
		}
		if len(model.points) == 0 {
			fmt.eprintfln("photos: %s has no points in points3D.txt", model.dir)
			os.exit(1)
		}
		if opts.recipe == .Brush {
			cloud = cpu.brush_points_to_splats(model.points, opts.max_splats)
		} else {
			cloud = cpu.points_to_splats(model.points, opts.max_splats)
		}
		cloud_alloc = cloud
		info.center, info.extent = cpu.robust_bounds(cloud, 0.02, 0.98)
		source_is_ply = false
		if opts.recipe == .Brush {
			fmt.printfln(
				"points: %d of COLMAP's %d points as splats, Brush's start (opacity %.2f, half the mean distance to the 2 nearest, %.0e m to %.2f of the points' %.0f%% box); %.1f s",
				len(cloud), len(model.points), cpu.BRUSH_INIT_OPACITY, cpu.BRUSH_INIT_SCALE_MIN, cpu.BRUSH_INIT_SCALE_BOX, 100 * cpu.BRUSH_INIT_PERCENTILE, time.duration_seconds(time.tick_since(t0)),
			)
		} else {
			fmt.printfln(
				"points: %d of COLMAP's %d points as splats (opacity %.2f, %.2f times the rms distance to the 3 nearest); %.1f s",
				len(cloud), len(model.points), cpu.MCMC_INIT_OPACITY, cpu.MCMC_INIT_SCALE, time.duration_seconds(time.tick_since(t0)),
			)
		}
		fmt.printfln("bounds: centre %.2f, extent %.2f m (2nd-98th percentile, RUB)", info.center, info.extent)
		cpu.colmap_free(model)
	} else if opts.path != "" {
		source_is_ply = spz.file_is_ply(opts.path)
		if source_is_ply {
			err: cpu.Ply_Error
			detail: string
			cloud, info, err, detail = cpu.load_ply(opts.path)
			if err != .None {
				fmt.eprintfln("%s: %v %s", opts.path, err, detail)
				os.exit(1)
			}
			h := info.header
			fmt.printfln(
				"load: %d splats in the file, %d properties (%d bytes each), %d kept; dropped %d transparent, %d not finite; %.2f s (%.0f MB/s)",
				h.count, h.properties, h.stride, info.kept, info.dropped[.Transparent], info.dropped[.Not_Finite],
				info.seconds, f64(info.file_bytes) / 1e6 / max(info.seconds, 1e-9),
			)
		} else {
			// .spz through ospz (spz/spz.odin)
			sinfo: spz.Spz_Info
			err: string
			cloud, sinfo, err = spz.load_spz(opts.path)
			if err != "" {
				fmt.eprintfln("%s: %s", opts.path, err)
				os.exit(1)
			}
			info = sinfo.load
			fmt.printfln(
				"load: %d splats in the .spz (version %d, SH degree %d, %.0f MB), %d kept; dropped %d transparent, %d not finite; %.2f s",
				sinfo.points, sinfo.version, sinfo.sh_degree, f64(info.file_bytes) / 1e6, info.kept, info.dropped[.Transparent], info.dropped[.Not_Finite], info.seconds,
			)
		}
		if check.print_setup do fmt.printfln("bounds: centre %.2f, extent %.2f m (2nd-98th percentile, RUB)", info.center, info.extent)

		// Pruning, in place: the crop, then the share kept. The framing
		// follows what is left.
		if !is_photo_training(opts) && (opts.cut.kind != .None || opts.crop != nil || cpu.clean_active(opts.clean) || opts.keep < 1) {
			before := len(cloud)
			full := cloud // the allocation, to free
			kept := cloud
			if opts.cut.kind != .None {
				kept = cpu.cut_splats(kept, opts.cut)
				fmt.printfln(
					"cut: %d of %d splats inside the %s%s (%.1f%%)", len(kept), before, "ellipse" if opts.cut.kind == .Ellipse else "rectangle",
					fmt.tprintf("%s%s", fmt.tprintf(", y %.2f to %.2f", opts.cut.bottom, opts.cut.top) if opts.cut.heights else "", ", whole splats" if opts.cut.contain else ""),
					100 * f64(len(kept)) / f64(max(before, 1)),
				)
			}
			if opts.crop != nil do kept = cpu.crop(kept, opts.crop)
			cropped := len(kept)
			if cpu.clean_active(opts.clean) {
				faint, large, high, loose: int
				kept, faint, large, high, loose = cpu.clean(kept, opts.clean)
				fmt.printfln("clean: %d splats, %d fainter than %g and %d longer than %g m dropped%s", cropped, faint, opts.clean.min_opacity, large, opts.clean.max_size, fmt.tprintf(", %d higher than %g m", high, opts.clean.below) if opts.clean.capped else "")
				if opts.clean.attached > 0 do fmt.printfln("clean: %d more hung free in the air, over %g m from the scene's largest piece", loose, opts.clean.attached)
			}
			// --train draws its targets from what --keep is about to compact away
			if opts.train >= 0 && opts.keep < 1 do train_full = slice.clone(kept)
			threshold: f32
			if opts.keep < 1 do kept, threshold = cpu.keep_most(kept, opts.keep)
			cloud = kept
			cloud_alloc = full
			info.center, info.extent = cpu.robust_bounds(cloud, 0.02, 0.98)
			fmt.printf("prune: %d splats", before)
			if opts.cut.kind != .None do fmt.printf(" before the cut")
			if opts.crop != nil do fmt.printf(", %d inside the %d-point crop (%.1f%%)", cropped, len(opts.crop), 100 * f64(cropped) / f64(max(before, 1)))
			if opts.keep < 1 do fmt.printf(", %d kept of those at --keep %.3g (importance >= %.3g)", len(cloud), opts.keep, threshold)
			fmt.printfln("  |  %.2f M left (%.1f%%)", f64(len(cloud)) / 1e6, 100 * f64(len(cloud)) / f64(max(before, 1)))
			if check.print_setup do fmt.printfln("bounds: centre %.2f, extent %.2f m after pruning", info.center, info.extent)
			if len(cloud) == 0 {
				fmt.eprintln("prune: nothing left")
				os.exit(1)
			}
		}
		ground_y = cpu.height_quantile(cloud, 0.05)
		// a new cut's heights: from half a metre under the ground to a metre
		// over the 95th percentile, then the arrows
		default_heights = {ground_y - 0.5, cpu.height_quantile(cloud, 0.95) + 1}
	}
	src := Source{cloud = cloud, cloud_alloc = cloud_alloc, train_full = train_full, scene = {info = info, ground_y = ground_y, default_heights = default_heights, is_ply = source_is_ply}}
	if opts.mesh != "" {
		t0 := time.tick_now()
		err: string
		if src.mesh, err = cpu.mesh_file_read(opts.mesh); err == "" && len(src.mesh.index) == 0 do err = "no triangles in it"
		if err != "" {
			fmt.eprintfln("%s: %s", opts.mesh, err)
			os.exit(1)
		}
		fmt.printfln("mesh: %d triangles, %d corners; %.2f s", len(src.mesh.index), len(src.mesh.verts), time.duration_seconds(time.tick_since(t0)))
		if len(src.cloud) == 0 {
			high: f32
			src.info.center, src.info.extent, src.ground_y, high = cpu.mesh_file_bounds(src.mesh)
			src.default_heights = {src.ground_y - 0.5, high + 1}
		}
	}
	// the view-dependent colour, to look at: training reads its own
	if opts.path != "" && opts.train < 0 && !opts.no_sh {
		t0 := time.tick_now()
		filter := cpu.Export_Filter{cut = opts.cut, crop = opts.crop, clean = opts.clean, keep = opts.keep}
		err: string
		if source_is_ply do src.sh, src.sh_degree, err = cpu.load_ply_view_sh(opts.path, filter)
		else do src.sh, src.sh_degree, err = spz.load_view_sh(opts.path, filter)
		if err == "" && src.sh_degree > 0 && len(src.sh) != len(cloud) do err = fmt.tprintf("SH of %d splats for %d", len(src.sh), len(cloud))
		if err != "" {
			fmt.eprintfln("sh: %s: drawn in base colour", err)
			delete(src.sh)
			src.sh, src.sh_degree = nil, 0
		} else if src.sh_degree > 0 && check.print_setup {
			fmt.printfln("sh: degree %d, %d MiB, %.2f s (H switches it)", src.sh_degree, len(src.sh) * size_of(cpu.Splat_Sh) >> 20, time.duration_seconds(time.tick_since(t0)))
		}
	}
	return src
}
