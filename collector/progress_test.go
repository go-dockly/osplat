package main

import "testing"

func TestProgressLine(t *testing.T) {
	if got, want := progressLine("measure", 3, 40), "@@osplat {\"stage\":\"measure\",\"done\":3,\"total\":40}\n"; got != want {
		t.Errorf("got %q, want %q", got, want)
	}
	if got, want := progressLine("mapping", 0, 0), "@@osplat {\"stage\":\"mapping\"}\n"; got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}

func TestProgressCount(t *testing.T) {
	for line, want := range map[string][2]int{
		"Processed file [12/340]":            {12, 340},
		"Processing block [2/4, 3/4]":        {7, 16},
		"Processing block [1/1, 1/2] in 1 s": {1, 2},
	} {
		m := colmapProgress.FindStringSubmatch(line)
		if m == nil {
			t.Fatalf("%q: no count", line)
		}
		if done, total := progressCount(m); [2]int{done, total} != want {
			t.Errorf("%q: got %d of %d, want %v", line, done, total, want)
		}
	}
}
