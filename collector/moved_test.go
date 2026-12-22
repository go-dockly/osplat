package main

import (
	"os"
	"path/filepath"
	"testing"
)

// A dataset made from home/videos and asked for as home once a clip was
// added: the old video is the same one, not a second. One that is only
// somewhere else (another folder, two candidates) is left, with a warning.
func TestSameVideoFromAnotherFolder(t *testing.T) {
	cases := []struct {
		had  string
		now  []string
		kept bool
	}{
		{"a.mp4", []string{"videos/a.mp4", "videos/c.mp4"}, false},
		{"videos/a.mp4", []string{"a.mp4"}, false},
		{"aerial/a.mp4", []string{"ground/a.mp4"}, true},
		{"a.mp4", []string{"aerial/a.mp4", "ground/a.mp4"}, true},
		{"a.mp4", []string{"videos/ba.mp4"}, true},
	}
	for _, c := range cases {
		root := t.TempDir()
		images := filepath.Join(root, "images")
		if err := os.MkdirAll(images, 0o755); err != nil {
			t.Fatal(err)
		}
		frame := filepath.Join(images, sourceID(c.had)+"_000000.jpg")
		if err := os.WriteFile(frame, []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
		m := Manifest{Sources: []SourceRecord{{Path: c.had}}, Frames: []FrameRecord{{Source: c.had}}}
		var videos []string
		for _, v := range c.now {
			videos = append(videos, filepath.Join(root, "in", v))
		}
		if err := reportMissing(&m, filepath.Join(root, "in"), videos, images, false); err != nil {
			t.Fatal(err)
		}
		_, err := os.Stat(frame)
		if kept := len(m.Sources) == 1 && len(m.Frames) == 1 && err == nil; kept != c.kept {
			t.Errorf("%s, now %v: kept %v, want %v", c.had, c.now, kept, c.kept)
		}
	}
}
