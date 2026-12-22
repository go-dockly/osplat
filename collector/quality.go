package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

// report says in one page what the capture gave: the frames, the model, the
// training's score when it is told where the log is, and above all what to
// fly again: the stretches of each video that COLMAP could not place and
// those that are blurred, by the time in the video.

type stretch struct {
	source       string
	fromMS, toMS int64
	frames       int
}

// stretches joins the marked frames of a source into runs: marked frames
// with at most two unmarked between them. Runs under min frames are left out.
func stretches(d []Decision, marked func(Decision) bool, min int) []stretch {
	var out []stretch
	var cur *stretch
	miss := 0
	flush := func() {
		if cur != nil && cur.frames >= min {
			out = append(out, *cur)
		}
		cur, miss = nil, 0
	}
	for _, f := range d {
		if cur != nil && f.Source != cur.source {
			flush()
		}
		if !marked(f) {
			if miss++; miss > 2 {
				flush()
			}
			continue
		}
		if cur == nil {
			cur = &stretch{source: f.Source, fromMS: f.TimestampMS}
		}
		cur.toMS, miss = f.TimestampMS, 0
		cur.frames++
	}
	flush()
	return out
}

func clock(ms int64) string { return fmt.Sprintf("%d:%02d", ms/60000, ms/1000%60) }

// The held-out scores training logged, in the order it printed them.
var reHeldOut = regexp.MustCompile(`^train: (before|after|baked|repair)\s+held out.*?PSNR ([0-9.]+) dB.*?SSIM ([0-9.]+)(?:.*?brightness fitted ([0-9.]+) dB)?`)
var rePhotos = regexp.MustCompile(`^photos: (\d+) in .*\((\d+) to train, (\d+) held out.*; (\d+) badly posed left out\)`)

func trainingLines(log string) []string {
	var out []string
	last := map[string]string{}
	for _, line := range strings.Split(log, "\n") {
		if m := rePhotos.FindStringSubmatch(line); m != nil {
			last["photos"] = fmt.Sprintf("%s photos: %s trained on, %s held out to score, %s left out as badly placed", m[1], m[2], m[3], m[4])
		}
		if m := reHeldOut.FindStringSubmatch(line); m != nil {
			last[m[1]] = fmt.Sprintf("%s dB, SSIM %s", m[2], m[3])
			if m[4] != "" {
				last[m[1]] += fmt.Sprintf(", %s dB with each photo's brightness taken out", m[4])
			}
		}
	}
	if s := last["photos"]; s != "" {
		out = append(out, s)
	}
	if s := last["after"]; s != "" {
		out = append(out, "score on the held-out photos: "+s+" (full colour)")
	}
	if s := last["repair"]; s != "" {
		out = append(out, "score of the baked file: "+s)
	} else if s := last["baked"]; s != "" {
		out = append(out, "score of the baked file: "+s)
	}
	return out
}

func runReport(args []string) error {
	flags := flag.NewFlagSet("report", flag.ContinueOnError)
	dataset := flags.String("dataset", "", "dataset directory (after reconstruct)")
	log := flags.String("log", "", "osplat's training log")
	out := flags.String("out", "", "write it here too (Markdown)")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *dataset == "" {
		return errors.New("--dataset is required")
	}
	text, err := qualityReport(*dataset, *log)
	if err != nil {
		return err
	}
	fmt.Print("\n" + text)
	if *out != "" {
		return os.WriteFile(*out, []byte(text), 0o644)
	}
	return nil
}

func qualityReport(dataset, logPath string) (string, error) {
	var b strings.Builder
	fmt.Fprintf(&b, "# Capture report: %s\n\n", filepath.Base(filepath.Clean(dataset)))
	recon := filepath.Join(dataset, "recon")
	var rep ReconstructReport
	data, err := os.ReadFile(filepath.Join(recon, "report.json"))
	if err != nil {
		return "", fmt.Errorf("no reconstruction (run reconstruct first): %w", err)
	}
	if err := json.Unmarshal(data, &rep); err != nil {
		return "", fmt.Errorf("%s: %w", filepath.Join(recon, "report.json"), err)
	}
	var sel Selection
	if data, err := os.ReadFile(filepath.Join(dataset, "selection.json")); err == nil {
		if err := json.Unmarshal(data, &sel); err != nil {
			return "", fmt.Errorf("selection.json: %w", err)
		}
		fmt.Fprintf(&b, "- frames: %d sampled, %d kept; dropped: %s\n", sel.Frames, sel.Kept, reasonsText(sel.Reasons))
	}
	fmt.Fprintf(&b, "- cameras: %d of %d photos placed (%.0f%%), %.2f px error\n", rep.Best.Registered, rep.Images, 100*rep.Coverage, rep.Best.ReprojPx)
	switch {
	case rep.Alignment == nil:
		b.WriteString("- frame: not aligned (tilted, no scale)\n")
	case rep.Alignment.Metric:
		fmt.Fprintf(&b, "- frame: upright, in metres; flight radius %.1f m\n", rep.Alignment.FlightRadius)
	default:
		fmt.Fprintf(&b, "- frame: upright, not in metres (%s)\n", rep.Alignment.Note)
	}
	if logPath != "" {
		if data, err := os.ReadFile(logPath); err == nil {
			for _, l := range trainingLines(string(data)) {
				fmt.Fprintf(&b, "- %s\n", l)
			}
		}
	}

	// what to fly again
	sort.SliceStable(sel.Decisions, func(i, j int) bool {
		a, c := sel.Decisions[i], sel.Decisions[j]
		return a.Source < c.Source || a.Source == c.Source && a.TimestampMS < c.TimestampMS
	})
	var again []string
	placed := map[string]bool{}
	if images, err := readImagesTXT(filepath.Join(recon, "calibrated")); err == nil {
		for _, im := range images {
			placed[im.name] = true
		}
		var kept []Decision
		for _, d := range sel.Decisions {
			if d.Keep {
				kept = append(kept, d)
			}
		}
		for _, s := range stretches(kept, func(d Decision) bool { return !placed[strings.TrimPrefix(d.Path, "images/")] }, 2) {
			again = append(again, fmt.Sprintf("%s %s to %s: COLMAP could not place %d photos: fly it slower, or with more overlap to the rest", s.source, clock(s.fromMS), clock(s.toMS), s.frames))
		}
	}
	if a := rep.Alignment; a != nil && a.Cameras > 0 && float64(a.Level) < 0.9*float64(a.Cameras) {
		again = append(again, fmt.Sprintf("%d of %d cameras came out tilted, which a gimbal does not do: COLMAP misplaced them, and the model is not to be trusted; more overlap (--interval 250ms or less), or --matcher loops", a.Cameras-a.Level, a.Cameras))
	}
	for _, s := range stretches(sel.Decisions, func(d Decision) bool { return d.Reason == "blur" }, 4) {
		again = append(again, fmt.Sprintf("%s %s to %s: %d blurred frames: slower, or a shorter shutter", s.source, clock(s.fromMS), clock(s.toMS), s.frames))
	}
	for _, s := range sel.Sources {
		if s.Gaps > 0 {
			again = append(again, fmt.Sprintf("%s: %d jumps between samples: turn slower there, or sample denser", s.Path, s.Gaps))
		}
	}
	again = append(again, rep.Advice...)
	b.WriteString("\n## To make it better\n\n")
	if len(again) == 0 {
		b.WriteString("Nothing stands out: every stretch was placed and sharp.\n")
	}
	for _, a := range again {
		fmt.Fprintf(&b, "- %s\n", a)
	}
	return b.String(), nil
}
