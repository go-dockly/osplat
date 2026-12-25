package collector

import "core:fmt"
import "core:os"
import "core:slice"
import "core:strings"

// report says in one page what the capture gave: the frames, the model, the
// training's score when it is told where the log is, and above all what to
// fly again: the stretches of each video that COLMAP could not place and
// those that are blurred, by the time in the video.

Report_Options :: struct {
	dataset: string `usage:"dataset directory (after reconstruct)"`,
	log:     string `usage:"osplat's training log"`,
	mesh_log: string `usage:"the log of the mesh's training (--recipe triangles)"`,
	out:     string `usage:"write it here too (Markdown)"`,
}

report :: proc(o: Report_Options) -> Error {
	if o.dataset == "" do return fail("--dataset is required")
	text := capture_report(o.dataset, o.log, o.mesh_log) or_return
	fmt.printf("\n%s", text)
	return write_text(o.out, text) if o.out != "" else nil
}

@(private)
Stretch :: struct {
	source:         string,
	from_ms, to_ms: i64,
	frames:         int,
}

// Joins the marked frames of a source into runs: marked frames with at most
// two unmarked between them. Runs under `least` frames are left out.
@(private)
stretches :: proc(decisions: []Decision, marked: []bool, least: int) -> []Stretch {
	out: [dynamic]Stretch
	cur: Stretch // none while it has no frames
	missed := 0
	for d, i in decisions {
		if !marked[i] do missed += 1
		if cur.frames > 0 && (d.source != cur.source || missed > 2) {
			if cur.frames >= least do append(&out, cur)
			cur = {}
		}
		if !marked[i] do continue
		if cur.frames == 0 do cur = {source = d.source, from_ms = d.timestamp_ms}
		cur.to_ms, missed = d.timestamp_ms, 0
		cur.frames += 1
	}
	if cur.frames >= least do append(&out, cur)
	return out[:]
}

@(private)
clock :: proc(ms: i64) -> string {
	return fmt.aprintf("%d:%02d", ms / 60000, ms / 1000 % 60)
}

// The held-out scores in a training log (train/photos_train.odin prints
// them): the last of each kind counts, as a resumed run prints them again.
@(private)
training_lines :: proc(log: string) -> []string {
	photos, after, baked, repair: string
	rest := log
	for line in strings.split_lines_iterator(&rest) {
		r := line
		if take_literal(&r, "photos: ") {
			if text, ok := photos_line(r); ok do photos = text
		} else if take_literal(&r, "train: ") {
			for kind in ([]struct{name: string, line: ^string}{{"after", &after}, {"baked", &baked}, {"repair", &repair}}) {
				q := r
				take_literal(&q, kind.name) or_continue
				q = strings.trim_left_space(q)
				take_literal(&q, "held out") or_continue
				psnr := number_text(&q, "PSNR ", " dB") or_continue
				ssim := number_text(&q, "SSIM ", "") or_continue
				kind.line^ = fmt.aprintf("%s dB, SSIM %s", psnr, ssim)
				if fitted, ok := number_text(&q, "brightness fitted ", " dB"); ok do kind.line^ = fmt.aprintf("%s, %s dB with each photo's brightness taken out", kind.line^, fitted)
			}
		}
	}
	out: [dynamic]string
	if photos != "" do append(&out, photos)
	if after != "" do append(&out, fmt.aprintf("score on the held-out photos: %s (full colour)", after))
	if s := repair if repair != "" else baked; s != "" do append(&out, fmt.aprintf("score of the baked file: %s", s))
	return out[:]
}

// The mesh's training log (train/tri_photos.odin) in a line: its size, and the
// score inside the crop, where there are splats: over the whole photos it would
// be marked down for the background it was told to leave out. "": no mesh in it.
@(private)
mesh_line :: proc(log: string) -> string {
	size, score: string
	rest := log
	for line in strings.split_lines_iterator(&rest) {
		r := line
		if take_literal(&r, "export: ") {
			if n, ok := number_text(&r, "", " triangles"); ok do size = n
		} else if take_literal(&r, "train: inside the scene ") {
			psnr := number_text(&r, "PSNR ", " dB") or_continue
			ssim := number_text(&r, "SSIM ", "") or_continue
			score = fmt.aprintf(": %s dB, SSIM %s on the held-out photos where the scene is", psnr, ssim)
		}
	}
	return fmt.aprintf("mesh: %s triangles%s", size, score) if size != "" else ""
}

// "30 in DIR at 1920 x 1080 (24 to train, 4 held out: HOW; 2 badly posed left out)"
@(private)
photos_line :: proc(line: string) -> (text: string, ok: bool) {
	r := line
	all := take_int(&r) or_return
	take_literal(&r, " in ") or_return
	open := strings.index(r, " to train, ")
	if open < 0 do return
	from := strings.last_index_byte(r[:open], '(')
	if from < 0 do return
	r = r[from + 1:]
	trained := take_int(&r) or_return
	skip_past(&r, " to train, ") or_return
	held := take_int(&r) or_return
	take_literal(&r, " held out") or_return
	last := strings.last_index(r, "; ")
	if last < 0 do return
	r = r[last + 2:]
	off := take_int(&r) or_return
	take_literal(&r, " badly posed left out)") or_return
	return fmt.aprintf("%d photos: %d trained on, %d held out to score, %d left out as badly placed", all, trained, held, off), true
}

// The number, as written, between the next `before` and `after`.
@(private)
number_text :: proc(rest: ^string, before, after: string) -> (text: string, ok: bool) {
	r := rest^
	for skip_past(&r, before) {
		start := r
		take_number(&r) or_continue
		if !strings.has_prefix(r, after) do continue
		rest^ = r
		return start[:len(start) - len(r)], true
	}
	return
}

@(private)
capture_report :: proc(dataset, log_path: string, mesh_log_path := "") -> (text: string, err: Error) {
	b := strings.builder_make()
	fmt.sbprintf(&b, "# Capture report: %s\n\n", os.base(strings.trim_right(dataset, "/")))
	recon := join(dataset, "recon")
	rep: Reconstruct_Report
	if !os.exists(join(recon, "report.json")) do return "", fail("no reconstruction (run reconstruct first): no %s/report.json", recon)
	read_json(join(recon, "report.json"), &rep) or_return
	sel: Selection
	if path := join(dataset, "selection.json"); os.exists(path) {
		read_json(path, &sel) or_return
		fmt.sbprintf(&b, "- frames: %d sampled, %d kept; dropped: %s\n", sel.frames, sel.kept, reasons_text(sel.reasons))
	}
	fmt.sbprintf(&b, "- cameras: %d of %d photos placed (%.0f%%), %.2f px error\n", rep.best.registered, rep.images, 100 * rep.registered_share, rep.best.reprojection_px)
	alignment, aligned := rep.alignment.?
	if !aligned do fmt.sbprintln(&b, "- frame: not aligned (tilted, no scale)")
	else if alignment.metric do fmt.sbprintf(&b, "- frame: upright, in metres; flight radius %.1f m\n", alignment.flight_radius_p90)
	else do fmt.sbprintf(&b, "- frame: upright, not in metres (%s)\n", alignment.note)
	if log_path != "" do if log, lerr := read_text(log_path); lerr == nil {
		for l in training_lines(log) do fmt.sbprintf(&b, "- %s\n", l)
	}
	if mesh_log_path != "" do if log, lerr := read_text(mesh_log_path); lerr == nil {
		if l := mesh_line(log); l != "" do fmt.sbprintf(&b, "- %s\n", l)
	}

	// what to fly again
	slice.stable_sort_by(sel.decisions[:], proc(a, b: Decision) -> bool {
		return a.source < b.source if a.source != b.source else a.timestamp_ms < b.timestamp_ms
	})
	again: [dynamic]string
	if poses, perr := read_poses(join(recon, "calibrated")); perr == nil {
		placed: map[string]bool
		defer delete(placed)
		for p in poses do placed[p.name] = true
		kept: [dynamic]Decision
		lost: [dynamic]bool
		for d in sel.decisions do if d.keep {
			append(&kept, d)
			append(&lost, !placed[image_name(d.path)])
		}
		for s in stretches(kept[:], lost[:], 2) {
			append(&again, fmt.aprintf("%s %s to %s: COLMAP could not place %d photos: fly it slower, or with more overlap to the rest", s.source, clock(s.from_ms), clock(s.to_ms), s.frames))
		}
	}
	if tilted := alignment.cameras - alignment.level_cameras; aligned && f64(alignment.level_cameras) < 0.9 * f64(alignment.cameras) {
		append(&again, fmt.aprintf("%d of %d cameras came out tilted, which a gimbal does not do: COLMAP misplaced them, and the model is not to be trusted; more overlap (--interval 250ms or less), or --matcher loops", tilted, alignment.cameras))
	}
	blurred := make([]bool, len(sel.decisions))
	for d, i in sel.decisions do blurred[i] = d.reason == BLUR
	for s in stretches(sel.decisions[:], blurred, 4) {
		append(&again, fmt.aprintf("%s %s to %s: %d blurred frames: slower, or a shorter shutter", s.source, clock(s.from_ms), clock(s.to_ms), s.frames))
	}
	for s in sel.sources do if s.gaps > 0 do append(&again, fmt.aprintf("%s: %d jumps between samples: turn slower there, or sample denser", s.path, s.gaps))
	append(&again, ..rep.advice[:])
	fmt.sbprint(&b, "\n## To make it better\n\n")
	if len(again) == 0 do fmt.sbprintln(&b, "Nothing stands out: every stretch was placed and sharp.")
	for a in again do fmt.sbprintf(&b, "- %s\n", a)
	return strings.to_string(b), nil
}
