package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSameDataset(t *testing.T) {
	wd, _ := os.Getwd()
	for _, c := range []struct {
		learned, dataset string
		want             bool
	}{
		{"missions/home", "missions/home", true},
		{"missions/home", "../commandos_missions/missions/home", true}, // run from osplat
		{"missions/home", "/Users/x/odin/commandos_missions/missions/home/", true},
		{"../commandos_missions/missions/home", "missions/home", true},
		{filepath.Join(wd, "home"), "home", true},
		{"missions/home", "missions/tirpitz", false},
		{"missions/home", "../missions/newhome", false},
		{"home", "missions/newhome", false},
		{"", "missions/home", false},
	} {
		if got := sameDataset(c.learned, c.dataset); got != c.want {
			t.Errorf("sameDataset(%q, %q) = %v", c.learned, c.dataset, got)
		}
	}
}

// The report names the stretch COLMAP lost and the blurred one, by the time
// in the video, and takes the scores from the log.
func TestQualityReport(t *testing.T) {
	dir := t.TempDir()
	cal := filepath.Join(dir, "recon", "calibrated")
	os.MkdirAll(cal, 0o755)
	var sel Selection
	var images strings.Builder
	for i := 0; i < 40; i++ {
		name := "a_" + string(rune('A'+i/26)) + string(rune('a'+i%26)) + ".jpg"
		d := Decision{Path: "images/" + name, Source: "DJI.MP4", TimestampMS: int64(60000 + 1000*i), Keep: true}
		if i >= 30 && i < 35 {
			d.Keep, d.Reason = false, "blur"
		}
		sel.Decisions = append(sel.Decisions, d)
		if d.Keep && (i < 10 || i > 14) {
			images.WriteString("1 1 0 0 0 0 0 0 1 " + name + "\n\n")
		}
	}
	sel.Reasons = map[string]int{"blur": 5}
	writeJSON(filepath.Join(dir, "selection.json"), sel)
	writeJSON(filepath.Join(dir, "recon", "report.json"), ReconstructReport{Images: 35, Coverage: 0.86, Best: ModelStats{Registered: 30, ReprojPx: 0.7},
		Alignment: &Alignment{Metric: true, FlightRadius: 37, Cameras: 30, Level: 20}})
	os.WriteFile(filepath.Join(cal, "images.txt"), []byte(images.String()), 0o644)
	log := filepath.Join(dir, "train.log")
	os.WriteFile(log, []byte("photos: 30 in x at 1920 x 1080 (24 to train, 4 held out: every 8th by name; 2 badly posed left out)\ntrain: before held out (4 photos) PSNR 9.00 dB, SSIM 0.1000\ntrain: after  held out PSNR 21.50 dB (+12.50), SSIM 0.7000 (+0.6000)\ntrain: repair held out PSNR 20.10 dB (+11.10), SSIM 0.6500 (+0.5500)\n"), 0o644)
	got, err := qualityReport(dir, log)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"DJI.MP4 1:10 to 1:14: COLMAP could not place 5 photos", "DJI.MP4 1:30 to 1:34: 5 blurred", "21.50 dB, SSIM 0.7000 (full colour)",
		"baked file: 20.10 dB", "2 left out as badly placed", "flight radius 37.0 m", "10 of 30 cameras came out tilted"} {
		if !strings.Contains(got, want) {
			t.Errorf("no %q in\n%s", want, got)
		}
	}
}

// A finished dataset is ready whatever interval it was sampled at; a video
// added or a reconstruction cut short is not.
func TestDatasetStatus(t *testing.T) {
	dir := t.TempDir()
	in, ds := filepath.Join(dir, "in"), filepath.Join(dir, "ds")
	model := filepath.Join(ds, "recon", "undistorted", "sparse", "0")
	os.MkdirAll(in, 0o755)
	os.MkdirAll(model, 0o755)
	os.WriteFile(filepath.Join(in, "a.mp4"), nil, 0o644)
	is := func(input, want string) {
		t.Helper()
		if got := datasetStatus(input, ds); got != want {
			t.Errorf("status %q, want %q", got, want)
		}
	}
	is(in, "new dataset")
	writeJSON(filepath.Join(ds, "manifest.json"), Manifest{Interval: "123ms", Sources: []SourceRecord{{Path: "a.mp4"}}})
	writeJSON(filepath.Join(ds, "recon", "report.json"), ReconstructReport{})
	os.WriteFile(filepath.Join(model, "images.txt"), nil, 0o644)
	writeJSON(filepath.Join(ds, "recon", "state.json"), reconstructState{Mapping: "x"})
	is(in, "no finished reconstruction")
	writeJSON(filepath.Join(ds, "recon", "state.json"), reconstructState{Mapping: "x", Undistor: "y"})
	is(in, "ready")
	is(filepath.Join(in, "a.mp4"), "ready")
	is(dir, "ready") // the folder above the videos
	os.WriteFile(filepath.Join(in, "b.mp4"), nil, 0o644)
	is(in, "1 new video(s)")
}
