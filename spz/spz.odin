// .spz loading through ospz, as sandtable does (app/splat.odin load_cloud):
// ospz is the sibling checkout ../ospz, with ozstd next to it. This is the
// one place osplat depends on another repository; the cpu package does not.
//
// ospz decodes the cloud and converts it into the .ply frame (RDF, w x y z
// rotations, log scales, logit opacity, SH degree 0 colour), and every splat
// then goes through cpu.pack_splat, the same conversion, clamps and drops as
// a .ply's. So a .spz and the .ply it was made from load as the same splats
// up to SPZ's quantisation (spz_test.odin).
package spz

import "core:fmt"
import "core:os"
import "core:time"

import ospz "../../ospz"

import "../cpu"

// A .ply starts with "ply"; anything else is handed to ospz, which knows the
// .spz versions by their own magic (gzip for 1 to 3, NGSP for 4).
is_ply :: proc(head: []u8) -> bool {
	return len(head) >= 3 && head[0] == 'p' && head[1] == 'l' && head[2] == 'y'
}

Spz_Info :: struct {
	using load: cpu.Load_Info,
	version:    u32,
	sh_degree:  i32,
	points:     int, // in the file
}

load_spz :: proc(path: string, allocator := context.allocator) -> (splats: []cpu.Packed_Splat, info: Spz_Info, err: string) {
	t0 := time.tick_now()
	data, rerr := os.read_entire_file(path, context.allocator)
	if rerr != nil do return nil, info, fmt.tprint(rerr)
	defer delete(data)
	splats, info, err = load_spz_bytes(data, allocator)
	info.file_bytes = i64(len(data))
	info.seconds = time.duration_seconds(time.tick_since(t0))
	return
}

load_spz_bytes :: proc(data: []u8, allocator := context.allocator) -> (splats: []cpu.Packed_Splat, info: Spz_Info, err: string) {
	cloud, e := ospz.load_spz_from_bytes(data, {to = .RDF})
	if e != .None do return nil, info, fmt.tprintf("ospz: %v", e)
	defer ospz.release_gaussian_cloud(&cloud)
	n := int(cloud.num_points)
	info.points, info.sh_degree = n, cloud.sh_degree
	// NGSP (version 4 on): magic, then the version; the gzip versions keep it inside
	if len(data) >= 8 && (^u32le)(&data[0])^ == u32le(ospz.NGSP_MAGIC) do info.version = u32((^u32le)(&data[4])^)
	if len(cloud.positions) < 3 * n || len(cloud.scales) < 3 * n || len(cloud.rotations) < 4 * n || len(cloud.alphas) < n || len(cloud.colors) < 3 * n {
		return nil, info, "ospz: attribute arrays shorter than the point count"
	}

	out, aerr := make([]cpu.Packed_Splat, n, allocator)
	if aerr != nil do return nil, info, "out of memory"
	kept := 0
	for i in 0 ..< n {
		r := cpu.Raw_Splat{
			pos     = {cloud.positions[3 * i], cloud.positions[3 * i + 1], cloud.positions[3 * i + 2]},
			dc      = {cloud.colors[3 * i], cloud.colors[3 * i + 1], cloud.colors[3 * i + 2]},
			opacity = cloud.alphas[i],
			scale   = {cloud.scales[3 * i], cloud.scales[3 * i + 1], cloud.scales[3 * i + 2]},
			// ospz holds x y z w; the .ply order is w x y z
			rot     = {cloud.rotations[4 * i + 3], cloud.rotations[4 * i], cloud.rotations[4 * i + 1], cloud.rotations[4 * i + 2]},
		}
		p, drop := cpu.pack_splat(r)
		if drop != .Kept {
			info.dropped[drop] += 1
			continue
		}
		out[kept] = p
		kept += 1
	}
	info.kept = kept
	splats = out[:kept]
	info.center, info.extent = cpu.robust_bounds(splats, 0.02, 0.98)
	return splats, info, ""
}

// ---- export --------------------------------------------------------------

// A .ply to .spz, as ospz's cli converts it (cli/main.odin: load to RUB, save
// from RUB): the second half of X for a .ply source, after cpu.export_ply.
ply_to_spz :: proc(ply_path, spz_path: string) -> (points: int, err: string) {
	cloud, e := ospz.load_splat_from_ply(ply_path, {to = .RUB})
	if e != .None do return 0, fmt.tprintf("ospz: %v", e)
	defer ospz.release_gaussian_cloud(&cloud)
	if se := ospz.save_spz_to_file(&cloud, {from = .RUB}, spz_path); se != .None do return 0, fmt.tprintf("ospz: %v", se)
	return int(cloud.num_points), ""
}

// The cut of a .spz, as a .spz: the points the loader keeps (pack_splat) and
// every cut keeps, with all their attributes, SH included, in the source's
// frame. X for a .spz source.
export_spz :: proc(src, dst: string, filter: cpu.Export_Filter) -> (kept, total: int, err: string) {
	data, rerr := os.read_entire_file(src, context.allocator)
	if rerr != nil do return 0, 0, fmt.tprint(rerr)
	defer delete(data)
	cloud, e := ospz.load_spz_from_bytes(data, {to = .RDF})
	if e != .None do return 0, 0, fmt.tprintf("ospz: %v", e)
	defer ospz.release_gaussian_cloud(&cloud)
	total = int(cloud.num_points)
	sh_per := 0
	if total > 0 do sh_per = len(cloud.sh) / total

	// every point packed as the loader does, then chosen as the viewer does
	packed := make([]cpu.Packed_Splat, total)
	defer delete(packed)
	loaded := make([]bool, total)
	defer delete(loaded)
	for i in 0 ..< total {
		r := cpu.Raw_Splat{
			pos     = {cloud.positions[3 * i], cloud.positions[3 * i + 1], cloud.positions[3 * i + 2]},
			dc      = {cloud.colors[3 * i], cloud.colors[3 * i + 1], cloud.colors[3 * i + 2]},
			opacity = cloud.alphas[i],
			scale   = {cloud.scales[3 * i], cloud.scales[3 * i + 1], cloud.scales[3 * i + 2]},
			rot     = {cloud.rotations[4 * i + 3], cloud.rotations[4 * i], cloud.rotations[4 * i + 1], cloud.rotations[4 * i + 2]},
		}
		p, drop := cpu.pack_splat(r)
		packed[i], loaded[i] = p, drop == .Kept
	}
	keep, same := cpu.export_select(packed, loaded, filter)
	defer delete(keep)
	if !same do return 0, total, "the file has changed since it was opened"

	out := cloud // the same arrays, compacted in place
	for i in 0 ..< total {
		if !keep[i] do continue
		k := kept
		copy(out.positions[3 * k:3 * k + 3], cloud.positions[3 * i:3 * i + 3])
		copy(out.scales[3 * k:3 * k + 3], cloud.scales[3 * i:3 * i + 3])
		copy(out.rotations[4 * k:4 * k + 4], cloud.rotations[4 * i:4 * i + 4])
		copy(out.colors[3 * k:3 * k + 3], cloud.colors[3 * i:3 * i + 3])
		out.alphas[k] = cloud.alphas[i]
		if sh_per > 0 do copy(out.sh[sh_per * k:sh_per * (k + 1)], cloud.sh[sh_per * i:sh_per * (i + 1)])
		kept += 1
	}
	cut := out
	cut.num_points = i32(kept)
	cut.positions, cut.scales, cut.rotations = out.positions[:3 * kept], out.scales[:3 * kept], out.rotations[:4 * kept]
	cut.colors, cut.alphas = out.colors[:3 * kept], out.alphas[:kept]
	cut.sh = out.sh[:sh_per * kept]
	if se := ospz.save_spz_to_file(&cut, {from = .RDF}, dst); se != .None do return kept, total, fmt.tprintf("ospz: %v", se)
	return kept, total, ""
}

// cpu.load_ply_view_sh for a .spz: the SH of the splats load_spz keeps and
// then the filter. ospz holds them coefficient by coefficient, r g b each.
load_view_sh :: proc(path: string, filter: cpu.Export_Filter, allocator := context.allocator) -> (out: []cpu.Splat_Sh, degree: int, err: string) {
	data, rerr := os.read_entire_file(path, context.allocator)
	if rerr != nil do return nil, 0, fmt.tprint(rerr)
	defer delete(data)
	cloud, e := ospz.load_spz_from_bytes(data, {to = .RDF})
	if e != .None do return nil, 0, fmt.tprintf("ospz: %v", e)
	defer ospz.release_gaussian_cloud(&cloud)
	n := int(cloud.num_points)
	degree = min(int(cloud.sh_degree), 3)
	if degree == 0 || n == 0 do return nil, 0, ""
	per := len(cloud.sh) / n // of the file's degree, which may be over 3
	used := 3 * cpu.sh_train_coeffs(degree)
	if per < used do return nil, 0, "fewer SH coefficients than its degree has"
	all := make([]cpu.Splat_Sh, n, allocator)
	packed := make([]cpu.Packed_Splat, n)
	defer delete(packed)
	loaded := make([]bool, n)
	defer delete(loaded)
	rest: [cpu.SH_TRAIN_FLOATS]f32
	for i in 0 ..< n {
		r := cpu.Raw_Splat{
			pos     = {cloud.positions[3 * i], cloud.positions[3 * i + 1], cloud.positions[3 * i + 2]},
			dc      = {cloud.colors[3 * i], cloud.colors[3 * i + 1], cloud.colors[3 * i + 2]},
			opacity = cloud.alphas[i],
			scale   = {cloud.scales[3 * i], cloud.scales[3 * i + 1], cloud.scales[3 * i + 2]},
			rot     = {cloud.rotations[4 * i + 3], cloud.rotations[4 * i], cloud.rotations[4 * i + 1], cloud.rotations[4 * i + 2]},
		}
		p, drop := cpu.pack_splat(r)
		packed[i], loaded[i] = p, drop == .Kept
		for j in 0 ..< used do rest[j] = cpu.SH_RDF_TO_RUB[j / 3] * cloud.sh[per * i + j]
		all[i] = cpu.pack_splat_sh(0.5 + cpu.SH_C0 * r.dc, rest[:])
	}
	return all[:cpu.sh_select(all, packed, loaded, filter)], degree, ""
}
