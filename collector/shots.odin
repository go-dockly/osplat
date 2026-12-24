package collector

// Shots: the frames of one source, split at cuts. Frames of different
// shots are never neighbours for keyframes, gaps or blur.

@(private)
assign_shots_by_cuts :: proc(frames: []^Decision, cuts: []i64) {
	for d in frames {
		d.shot = 0
		for d.shot < len(cuts) && cuts[d.shot] <= d.timestamp_ms do d.shot += 1
	}
	renumber(frames)
	snap_cuts(frames)
}

// Moves a frame next to a cut to the side it belongs to. The manifest's
// timestamps are nominal (index x interval) while scdet's are the source's,
// so the sample at a cut can land on either side of it.
@(private)
snap_cuts :: proc(frames: []^Decision) {
	usable :: proc(f: []^Decision, i: int) -> bool {return i >= 0 && i < len(f) && f[i].reason != MISSING}
	residual :: proc(f: []^Decision, i, j: int) -> f64 {return motion(f[i].view, f[j].view).residual}
	for p in 0 ..< len(frames) - 1 {
		n := p + 1
		if frames[p].shot == frames[n].shot || !usable(frames, p) || !usable(frames, n) do continue
		across := residual(frames, p, n)
		if usable(frames, p - 1) && frames[p - 1].shot == frames[p].shot && across < residual(frames, p - 1, p) {
			frames[p].shot = frames[n].shot // p already shows the next shot
		} else if usable(frames, n + 1) && frames[n + 1].shot == frames[n].shot && across < residual(frames, n, n + 1) {
			frames[n].shot = frames[p].shot // n still shows the previous one
		}
	}
	renumber(frames)
}

// The fallback for manifests without scdet cuts. At 1-2 samples a second a
// fast pan also changes a lot, so a cut needs both the tones (histogram) to
// jump and the views to stop aligning.
@(private)
assign_shots_by_frames :: proc(frames: []^Decision, s: Settings) {
	shot := 0
	prev: ^Decision
	for d in frames {
		if d.reason != MISSING {
			if prev != nil && hist_distance(prev.metrics.histogram, d.metrics.histogram) > s.cut_histogram &&
			   motion(prev.view, d.view).residual > s.cut_residual {
				shot += 1
			}
			prev = d
		}
		d.shot = shot
	}
}

// Makes shot numbers dense: a cut between two samples, or several cuts inside
// one sample interval, must not leave empty shots.
@(private)
renumber :: proc(frames: []^Decision) {
	next, last := -1, -1
	for d in frames {
		if d.shot != last {
			last = d.shot
			next += 1
		}
		d.shot = next
	}
}
