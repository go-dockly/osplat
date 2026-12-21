package train

// --check colmap: the photos' cameras as training will use them. Every point
// COLMAP triangulated goes through our view and projection of every photo
// that saw it (cpu/colmap.odin), and lands where COLMAP saw it: the same
// errors COLMAP reports for its model, give or take. A wrong axis, a rotation
// read the wrong way round or the principal point half a pixel off all show
// (cpu/colmap_test.odin breaks each on purpose). It judges our errors against
// COLMAP's, not against a number of pixels: the model's own quality is not the
// conversion's. Photos COLMAP posed badly are counted, not failed.

import "../cpu"
import "../check"

colmap_check :: proc(dir: string) -> bool {
	m, err := cpu.read_colmap(dir)
	if err != "" {
		check.line("colmap: %s", err)
		return false
	}
	defer cpu.colmap_free(m)
	r := cpu.colmap_reprojection(m)
	ok := cpu.colmap_reprojection_ok(r)

	check.line("colmap: model %s", m.dir)
	for c in m.cameras {
		check.line("colmap: camera %d: %d x %d, f %.2f %.2f, centre %.2f %.2f (the middle is %.1f %.1f)", c.id, c.width, c.height, c.fx, c.fy, c.cx, c.cy, f64(c.width) / 2, f64(c.height) / 2)
	}
	if r.behind > 0 do check.line("colmap: %d observations behind their camera: the view's axes are wrong", r.behind)
	if r.missing > 0 do check.line("colmap: %d observations name a point points3D.txt does not have", r.missing)

	// the photos' spread in the viewer's frame: up and metres from the
	// collector's alignment, take-off at y = 0
	lo, hi := [3]f64{max(f64), max(f64), max(f64)}, [3]f64{min(f64), min(f64), min(f64)}
	for im in m.images {
		p := cpu.colmap_camera_position(im)
		for k in 0 ..< 3 {
			lo[k] = min(lo[k], p[k])
			hi[k] = max(hi[k], p[k])
		}
	}
	check.headline(
		"check colmap  %d photos, %d cameras, %d points, %d observations: median %.3f px, mean %.3f px (COLMAP's %.3f), p90 %.3f, max %.2f, offset %+.3f %+.3f px%s",
		r.images, len(m.cameras), len(m.points), r.observations, r.median, r.mean, r.colmap_mean, r.p90, r.max, r.bias.x, r.bias.y, "" if ok else "  FAILED",
	)
	check.headline(
		"check colmap  %d photos average over %.0f px (badly posed; training will leave them out); the worst, %s, %.1f px",
		r.off_images, cpu.COLMAP_OFF_PX, r.worst_image, r.worst_mean,
	)
	check.headline(
		"check colmap  cameras between x %.1f..%.1f, y %.1f..%.1f, z %.1f..%.1f (RUB, the model's units)",
		lo.x, hi.x, lo.y, hi.y, lo.z, hi.z,
	)
	return ok
}
