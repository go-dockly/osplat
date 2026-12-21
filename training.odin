package main

// The two ways the program trains before (or instead of) the viewer: on the
// photos (--colmap with --train N, or judged with --train 0) and repairing
// what --keep left (--train N alone).

import "core:fmt"
import "core:os"

import "vendor:glfw"

import "cpu"
import "gpu"
import "train"

// --colmap with --train 0: the cloud against the photos (train/photos.odin);
// with --train N, trained on them (train/photos_train.odin). Never returns.
judge_or_train_on_photos :: proc(g: ^gpu.Device, src: Source, opts: Options) -> ! {
	size := opts.photo_size if opts.photo_size > 0 else train.PHOTO_SIZE_DEFAULT
	if opts.photo_bake_sh && !src.is_ply {
		fmt.eprintln("photos: --photo-bake-sh reads the view-dependent colour from a .ply")
		os.exit(2)
	}
	bake := opts.path if opts.photo_bake_sh else ""
	if opts.train > 0 {
		ok := train.photo_train(g, src.cloud, src.info.extent, {
			colmap_dir       = opts.colmap,
			long_side        = size,
			steps            = opts.train,
			cut              = opts.cut,
			export           = opts.export,
			lr_scale         = opts.photo_lr if opts.photo_lr > 0 else 1,
			exposure         = opts.photo_exposure,
			bake_path        = bake,
			max_splats       = opts.max_splats,
			opacity_reg      = opts.mcmc_opacity_reg,
			noise_lr         = opts.mcmc_noise_lr,
			sh_degree        = opts.sh_degree,
			recipe           = opts.recipe,
			min_scale_factor = max(opts.min_scale, 0),
			bake_repair      = opts.bake_repair,
			all_photos       = opts.all_photos,
			capture          = opts.path if src.is_ply else "",
			lod              = opts.lod,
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
		sh_path     = opts.path if opts.photo_sh else "",
		dump_dir    = opts.photo_dump,
		bake_path   = bake,
		renders_dir = opts.photo_renders,
		ply_path    = opts.path if src.is_ply else "",
	})
	os.exit(0 if ok else 1)
}

// --train: repair the kept splats against the capture before --keep, then
// write them (--export, and exit) or leave them in src.cloud to be shown
repair_and_show :: proc(g: ^gpu.Device, src: ^Source, opts: Options, window: glfw.WindowHandle) {
	full := src.train_full if src.train_full != nil else src.cloud
	if src.train_full == nil do fmt.println("train: nothing pruned, so the targets are these splats themselves")
	trained, train_ok := train.repair(g, full, src.cloud, viewer_art_px(opts), opts.train, opts.view)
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
