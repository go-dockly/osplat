package collector

import "core:fmt"
import "core:slice"
import "core:strings"

// select's thresholds. Defaults are starting points to tune by eye on
// sheet.html, not measured optima.
Settings :: struct {
	dark:          f64, // mean luma below: a fade (dim footage sits well above)
	bright:        f64, // mean luma above: blown out or white card
	clipped:       f64, // share of crushed/blown pixels above
	flat:          f64, // share of textureless blocks above: sky, haze, title card
	blur_relative: f64, // sharpness below this share of the median of nearby frames
	min_sharpness: f64, // absolute floor (0: off); rejects whole soft sources
	// A keyframe window ends when the view has moved min_shift (1 - overlap)
	// or changed by min_residual after aligning (forward flight, turns).
	min_shift:     f64,
	min_residual:  f64,
	// Consecutive samples further apart than this lose overlap: warn.
	gap_shift:     f64,
	gap_residual:  f64,
	// Frames of different shots or sources aligning below this residual
	// show the same view (0: off).
	duplicate:     f64,
	// Fallback cuts (no scdet): tones jump (histogram L1 above) and the views
	// don't align (residual above).
	cut_histogram: f64,
	cut_residual:  f64,
}

DEFAULT_SETTINGS :: Settings {
	dark = 12, bright = 240, clipped = 0.4, flat = 0.85,
	blur_relative = 0.5, min_sharpness = 0,
	min_shift = 0.2, min_residual = 0.4,
	gap_shift = 0.35, gap_residual = 0.6, duplicate = 0.25,
	cut_histogram = 0.5, cut_residual = 0.8,
}

// How many samples either side a frame's sharpness is compared with (±2 s at
// the default 500 ms).
BLUR_RADIUS :: 4

Decision :: struct {
	path:               string,
	source:             string,
	category:           string,
	frame:              int,
	timestamp_ms:       i64,
	shot:               int,
	keep:               bool,
	reason:             string `json:"reason,omitempty"`, // why it was dropped
	ref:                string `json:"ref,omitempty"`,    // the kept frame that stands in for it
	warn:               string `json:"warn,omitempty"`,
	sharpness:          f64,
	relative_sharpness: f64, // sharpness over the median of nearby frames (the blur test)

	metrics:            Metrics `json:"-"`,
	view:               View `json:"-"`,
	pixels:             int `json:"-"`,
	key:                int `json:"-"`, // index among the shot's keyframes, for remove_duplicates
}

// Reasons, in the order the rules run. The sheet colours by these.
MISSING   :: "missing"
DARK      :: "dark"
BRIGHT    :: "bright"
EXPOSURE  :: "exposure"
FLAT      :: "flat"
BLUR      :: "blur"
SIMILAR   :: "similar"
DUPLICATE :: "duplicate"

REASONS := [?]string{MISSING, DARK, BRIGHT, EXPOSURE, FLAT, BLUR, SIMILAR, DUPLICATE}

Source_Summary :: struct {
	path:       string,
	category:   string,
	resolution: string,
	cuts_from:  string, // "scdet" or "frames"
	frames:     int,
	shots:      int,
	kept:       int,
	gaps:       int, // samples that jumped too far from the previous one
	reasons:    map[string]int,
	// Sharpness percentiles of textured frames: compares sources' quality.
	sharpness_p10, sharpness_p50, sharpness_p90: f64,
}

Selection :: struct {
	version:      int,
	generated_at: string,
	settings:     Settings,
	frames:       int,
	kept:         int,
	reasons:      map[string]int,
	sources:      [dynamic]Source_Summary,
	decisions:    [dynamic]Decision,
}

Select_Options :: struct {
	dataset:       string `usage:"dataset directory"`,
	sheet:         bool `usage:"write sheet.html, the contact sheet (on; --sheet=false: off)"`,
	dark:          f64 `usage:"reject mean luma below, 0-255 (default 12)"`,
	bright:        f64 `usage:"reject mean luma above, 0-255 (default 240)"`,
	clipped:       f64 `usage:"reject share of crushed/blown pixels above (default 0.4)"`,
	flat:          f64 `usage:"reject share of textureless blocks above: sky, title cards (default 0.85)"`,
	blur:          f64 `usage:"reject sharpness below this share of nearby frames' median (default 0.5)"`,
	min_sharpness: f64 `usage:"reject sharpness below (0, the default: off)"`,
	min_shift:     f64 `usage:"new keyframe once the view moved this much, 1 - overlap (default 0.2)"`,
	min_residual:  f64 `usage:"...or changed this much after aligning, 0 same, ~1.1 unrelated (default 0.4)"`,
	gap_shift:     f64 `usage:"warn when consecutive samples moved more than this (default 0.35)"`,
	gap_residual:  f64 `usage:"...or changed more than this after aligning (default 0.6)"`,
	duplicate:     f64 `usage:"same view across shots below this aligned residual (default 0.25; 0: off)"`,
	cut_histogram: f64 `usage:"fallback cuts: histogram distance above, 0-2 (default 0.5)"`,
	cut_residual:  f64 `usage:"fallback cuts: aligned residual above (default 0.8)"`,
}

select_defaults :: proc() -> Select_Options {
	s := DEFAULT_SETTINGS
	return {"", true, s.dark, s.bright, s.clipped, s.flat, s.blur_relative, s.min_sharpness, s.min_shift, s.min_residual, s.gap_shift, s.gap_residual, s.duplicate, s.cut_histogram, s.cut_residual}
}

select :: proc(o: Select_Options) -> Error {
	if o.dataset == "" do return fail("--dataset is required")
	m := read_manifest(o.dataset) or_return
	analysis: Analysis
	if err := read_json(join(o.dataset, "analysis.json"), &analysis); err != nil do return fail("no analysis (run analyze first): %s", why(err))
	sel := select_frames(m, analysis, {
		o.dark, o.bright, o.clipped, o.flat, o.blur, o.min_sharpness, o.min_shift, o.min_residual,
		o.gap_shift, o.gap_residual, o.duplicate, o.cut_histogram, o.cut_residual,
	})
	sel.generated_at = now()

	selection, list, sheet := join(o.dataset, "selection.json"), join(o.dataset, "selected.txt"), join(o.dataset, "sheet.html")
	write_json(selection, sel) or_return
	names := strings.builder_make()
	// colmap's --image_list_path names are relative to --image_path
	for d in sel.decisions do if d.keep do fmt.sbprintln(&names, image_name(d.path))
	write_text(list, strings.to_string(names)) or_return
	if o.sheet do write_text(sheet, sheet_html(sel)) or_return
	print_selection(sel)
	fmt.printfln("\nSelection: %s\nCOLMAP list: %s", selection, list)
	if o.sheet do fmt.printfln("Contact sheet: %s", sheet)
	return nil
}

@(private)
image_name :: proc(path: string) -> string {
	return strings.trim_prefix(path, "images/")
}

// The whole decision, without files so tests can drive it.
@(private)
select_frames :: proc(m: Manifest, analysis: Analysis, s: Settings) -> Selection {
	by_path: map[string]int
	defer delete(by_path)
	for a, i in analysis.frames do by_path[a.path] = i
	groups: map[string][dynamic]^Decision
	defer delete(groups)
	order: [dynamic]string
	defer delete(order)
	for f in m.frames {
		d := new(Decision)
		d.path, d.source, d.category, d.frame, d.timestamp_ms = f.path, f.source, f.category, f.frame, f.timestamp_ms
		d.pixels = f.width * f.height
		d.reason = MISSING
		if i, ok := by_path[f.path]; ok && analysis.frames[i].error == "" {
			a := analysis.frames[i]
			if v, err := decode_view(a.thumb); err == nil {
				d.view, d.metrics, d.sharpness, d.reason = v, a, a.sharpness, ""
			}
		}
		if f.source not_in groups {
			append(&order, f.source)
			groups[f.source] = make([dynamic]^Decision)
		}
		append(&groups[f.source], d)
	}
	slice.sort(order[:])

	sel := Selection{version = 1, settings = s}
	all: [dynamic]^Decision
	defer delete(all)
	for name in order {
		frames := groups[name][:]
		slice.sort_by(frames, proc(a, b: ^Decision) -> bool {return a.frame < b.frame})
		src: Source_Record
		for r in m.sources do if r.path == name do src = r
		sum := Source_Summary {
			path = name, category = src.category, frames = len(frames),
			resolution = fmt.aprintf("%dx%d", src.width, src.height),
		}
		if src.cuts_detected {
			sum.cuts_from = "scdet"
			assign_shots_by_cuts(frames, src.cuts_ms)
		} else {
			sum.cuts_from = "frames"
			assign_shots_by_frames(frames, s)
		}
		for start := 0; start < len(frames); {
			end := start
			for end < len(frames) && frames[end].shot == frames[start].shot do end += 1
			sum.gaps += select_shot(frames[start:end], s)
			start = end
		}
		sum.shots = frames[len(frames) - 1].shot + 1
		sharp: [dynamic]f64
		defer delete(sharp)
		for d in frames do if d.reason != MISSING && d.reason != DARK && d.reason != FLAT do append(&sharp, d.sharpness)
		sum.sharpness_p10, sum.sharpness_p50, sum.sharpness_p90 = percentile(sharp[:], 0.1), percentile(sharp[:], 0.5), percentile(sharp[:], 0.9)
		append(&sel.sources, sum)
		append(&all, ..frames)
	}

	if s.duplicate > 0 do remove_duplicates(all[:], s.duplicate, s.min_shift)

	slice.sort_by(all[:], proc(a, b: ^Decision) -> bool {return a.path < b.path})
	for d in all {
		sum: ^Source_Summary
		for &q in sel.sources do if q.path == d.source do sum = &q
		d.keep = d.reason == ""
		if d.keep {
			sel.kept += 1
			sum.kept += 1
		} else {
			sel.reasons[d.reason] += 1
			sum.reasons[d.reason] += 1
		}
		append(&sel.decisions, d^)
	}
	sel.frames = len(all)
	return sel
}

// Applies the quality rules, then keeps the sharpest frame of each window of
// nearly-identical views. Returns the number of gap warnings.
@(private)
select_shot :: proc(frames: []^Decision, s: Settings) -> (gaps: int) {
	for d in frames {
		if d.reason != "" do continue
		switch m := d.metrics; {
		case m.brightness < s.dark:   d.reason = DARK
		case m.brightness > s.bright: d.reason = BRIGHT
		case m.clipped > s.clipped:   d.reason = EXPOSURE
		case m.flat > s.flat:         d.reason = FLAT
		}
	}
	// Blur is judged against the frame's neighbours, not the whole shot:
	// motion blur lasts a few samples, while what the camera looks at (sharp
	// truss, hazy distant slopes) changes sharpness for longer than that.
	candidates: [dynamic]^Decision
	defer delete(candidates)
	for d, i in frames {
		near: [2 * BLUR_RADIUS + 1]f64
		n := 0
		for o in frames[max(0, i - BLUR_RADIUS):min(len(frames), i + BLUR_RADIUS + 1)] do if o.reason == "" || o.reason == BLUR {
			near[n] = o.sharpness
			n += 1
		}
		median := percentile(near[:n], 0.5)
		if median > 0 do d.relative_sharpness = d.sharpness / median
		if d.reason != "" do continue
		if d.sharpness < s.blur_relative * median || s.min_sharpness > 0 && d.sharpness < s.min_sharpness do d.reason = BLUR
		else do append(&candidates, d)
	}

	// Gaps: samples too far apart for COLMAP to match neighbours. Blurry
	// frames count as samples here; they bridge nothing, but are not gaps
	// in the footage either.
	prev: ^Decision
	for d in frames {
		if d.reason != "" && d.reason != BLUR do continue
		if prev != nil {
			if m := motion(prev.view, d.view); m.shift > s.gap_shift || m.residual > s.gap_residual {
				d.warn = fmt.aprintf("jump from previous sample (moved %.2f, residual %.2f): extract denser", m.shift, m.residual)
				gaps += 1
			}
		}
		prev = d
	}

	// A window runs from its first frame while the view stays close to it.
	// Measuring from the window start, not the previous frame, stops a slow
	// drift from chaining into one endless window.
	keys := 0
	for i := 0; i < len(candidates); {
		j := i + 1
		for ; j < len(candidates); j += 1 {
			m := motion(candidates[i].view, candidates[j].view)
			if m.shift >= s.min_shift || m.residual >= s.min_residual do break
		}
		best := candidates[i]
		for d in candidates[i:j] do if d.sharpness > best.sharpness do best = d
		for d in candidates[i:j] do if d != best do d.reason, d.ref = SIMILAR, best.path
		best.key = keys
		keys += 1
		i = j
	}
	return
}

// Drops kept frames that show the same view as a better kept frame:
// re-uploads, a second lap around the bridge, the same famous angle filmed by
// twenty pilots. Better means more pixels, then sharper. The same view means
// overlapping more than keyframes do (shift below min_shift) and aligning
// with residual below limit. A shot's neighbouring keyframes are exempt: they
// overlap by design.
@(private)
remove_duplicates :: proc(all: []^Decision, limit, min_shift: f64) {
	kept, accepted: [dynamic]^Decision
	defer delete(kept)
	defer delete(accepted)
	for d in all do if d.reason == "" do append(&kept, d)
	slice.stable_sort_by(kept[:], proc(a, b: ^Decision) -> bool {
		return a.pixels > b.pixels if a.pixels != b.pixels else a.sharpness > b.sharpness
	})
	next: for d in kept {
		for a in accepted {
			if a.source == d.source && a.shot == d.shot && abs(a.key - d.key) <= 2 do continue
			if quick_residual(a.view, d.view) > 2 * limit do continue
			if m := motion(a.view, d.view); m.residual < limit && m.shift < min_shift {
				d.reason, d.ref = DUPLICATE, a.path
				continue next
			}
		}
		append(&accepted, d)
	}
}

@(private)
print_selection :: proc(sel: Selection) {
	fmt.printfln("%d frame(s), %d kept (%.0f%%)", sel.frames, sel.kept, 100 * f64(sel.kept) / f64(max(sel.frames, 1)))
	fmt.printfln("rejected: %s", reasons_text(sel.reasons))
	for s in sel.sources {
		fmt.printfln("\n%s [%s, %s]", s.path, s.category, s.resolution)
		fmt.printfln("  %d frame(s), %d shot(s) (cuts from %s), %d kept", s.frames, s.shots, s.cuts_from, s.kept)
		fmt.printfln("  rejected: %s", reasons_text(s.reasons))
		fmt.printfln("  sharpness p10/p50/p90: %.0f / %.0f / %.0f", s.sharpness_p10, s.sharpness_p50, s.sharpness_p90)
		if s.gaps > 0 do fmt.printfln("  %d jump(s) between samples: extract this source denser", s.gaps)
	}
}

@(private)
reasons_text :: proc(reasons: map[string]int) -> string {
	parts: [dynamic]string
	defer delete(parts)
	for r in REASONS do if reasons[r] > 0 do append(&parts, fmt.tprintf("%s %d", r, reasons[r]))
	return strings.join(parts[:], ", ") if len(parts) > 0 else "none"
}
