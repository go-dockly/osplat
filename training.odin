package main

// The two ways the program trains before (or instead of) the viewer: on the
// photos (--colmap with --train N, or judged with --train 0) and repairing
// what --keep left (--train N alone).

import "core:fmt"
import "core:os"

import "vendor:glfw"

import "cpu"
import "../owgpu/gpu"
import "train"
import "viewer"

// --colmap with --train 0: the cloud against the photos (train/photos.odin);
// with --train N, trained on them (train/photos_train.odin). Never returns.
judge_or_train_on_photos :: proc(g: ^gpu.Device, src: Source, opts: Options) -> ! {
	size := opts.photo_size if opts.photo_size > 0 else train.PHOTO_SIZE_DEFAULT
	if opts.photo_bake_sh && !src.is_ply {
		fmt.eprintln("photos: --photo-bake-sh reads the view-dependent colour from a .ply")
		os.exit(2)
	}
	bake := opts.path if opts.photo_bake_sh else ""
	src, opts := src, opts
	if opts.recipe_set && opts.recipe == .Triangles {
		ok := train.tri_train(g, src.info.extent, {
			colmap_dir = opts.colmap,
			long_side  = size,
			steps      = opts.train,
			splats     = opts.path,
			export     = opts.export,
			most       = opts.max_splats,
			samples    = opts.tri_samples,
			copy       = opts.tri_copy,
			between    = opts.tri_between,
			around     = opts.tri_around,
			mend       = opts.tri_mend,
			exposure   = opts.photo_exposure,
			sky        = opts.photo_sky,
			hold_out   = opts.hold_out,
			all_photos = opts.all_photos,
			renders    = opts.photo_renders,
		})
		os.exit(0 if ok else 1)
	}
	if opts.from_points && !opts.max_splats_set do fit_splat_cap(g, &src, &opts)
	if opts.train > 0 {
		cap := opts.max_splats
		if opts.recipe_set && !opts.from_points {
			// a capture keeps its count unless --max-splats asks for more
			if opts.max_splats_set && cap < len(src.cloud) {
				fmt.eprintfln("photos: the capture holds %d splats, more than --max-splats %d: cut or --keep it first", len(src.cloud), cap)
				os.exit(2)
			}
			cap = max(cap, len(src.cloud))
		}
		ok := train.photo_train(g, src.cloud, src.info.extent, {
			colmap_dir       = opts.colmap,
			long_side        = size,
			steps            = opts.train,
			cut              = opts.cut,
			export           = opts.export,
			lr_scale         = opts.photo_lr if opts.photo_lr > 0 else 1,
			exposure         = opts.photo_exposure,
			exposure_from    = opts.photo_exposure_from,
			poses            = opts.photo_poses,
			solid            = (opts.photo_solid_price if opts.photo_solid_price > 0 else cpu.SOLID_PRICE) if opts.photo_solid else 0,
			hold_out         = opts.hold_out,
			sky              = opts.photo_sky,
			bake_path        = bake,
			from_points      = opts.from_points,
			max_splats       = cap,
			opacity_reg      = opts.mcmc_opacity_reg,
			noise_lr         = opts.mcmc_noise_lr,
			sh_degree        = opts.sh_degree,
			recipe           = opts.recipe,
			min_scale_factor = max(opts.min_scale, 0),
			bake             = opts.bake,
			bake_repair      = opts.bake_repair,
			all_photos       = opts.all_photos,
			capture          = opts.path if src.is_ply else "",
			lod              = opts.lod,
			save_every       = opts.save_every,
			resume           = opts.resume,
		})
		os.exit(0 if ok else 1)
	}
	if opts.photo_sh && !src.is_ply {
		fmt.eprintln("photos: --photo-sh reads the view-dependent colour from a .ply")
		os.exit(2)
	}
	ok := train.photo_judge(g, src.cloud, src.info.extent, {
		colmap_dir  = opts.colmap,
		long_side   = size,
		hold_out    = opts.hold_out,
		sh_path     = opts.path if opts.photo_sh else "",
		dump_dir    = opts.photo_dump,
		bake_path   = bake,
		renders_dir = opts.photo_renders,
		ply_path    = opts.path if src.is_ply else "",
	})
	os.exit(0 if ok else 1)
}

// --from-points' default cap (Brush's 10 M) lowered to what the device binds
// in one buffer, said in a line; COLMAP's points are taken again if there were
// more of them than that. A --max-splats given is kept as given.
fit_splat_cap :: proc(g: ^gpu.Device, src: ^Source, opts: ^Options) {
	cap := train.photo_splat_cap(g, opts.sh_degree)
	if cap >= opts.max_splats do return
	fmt.printfln(
		"photos: the device binds %d MiB in one buffer: the cap is %d splats, not the default %d (%d bytes a splat; --max-splats N sets it)",
		train.photo_binding_limit(g) >> 20, cap, opts.max_splats, train.photo_splat_bytes(opts.sh_degree),
	)
	opts.max_splats = cap
	if len(src.cloud) > cap {
		delete(src.cloud_alloc if src.cloud_alloc != nil else src.cloud)
		src^ = load_source(opts^)
	}
}

// --train: repair the kept splats against the capture before --keep, then
// write them (--export, and exit) or leave them in src.cloud to be shown
repair_and_show :: proc(g: ^gpu.Device, src: ^Source, opts: Options, window: glfw.WindowHandle) {
	full := src.train_full if src.train_full != nil else src.cloud
	if src.train_full == nil do fmt.println("train: nothing pruned, so the targets are these splats themselves")
	trained, train_ok := train.repair(g, full, src.cloud, viewer.art_px_of(opts), opts.train, opts.view)
	delete(src.train_full)
	src.train_full = nil
	if !train_ok do os.exit(1)
	defer delete(trained)
	if opts.export != "" {
		if !train.export_trained(trained, opts.export) do os.exit(1)
		os.exit(0)
	}
	// as the loader packs a record: a splat trained under 1/255 opacity is dropped
	k := 0
	for p in trained {
		packed, drop := cpu.pack_splat(cpu.raw_from_train(train.splat_64(p)))
		if drop != .Kept do continue
		src.cloud[k] = packed
		k += 1
	}
	fmt.printfln("train: the viewer shows the %d trained splats (%d faded under 1/255 and left out)", k, len(src.cloud) - k)
	src.cloud = src.cloud[:k]
	glfw.ShowWindow(window)
}
