package collector

import "core:os"

// The manifest is extract's record of what is in images/: one entry per
// source video and per frame. analyze and select only read it.

Frame_Record :: struct {
	path:         string,
	source:       string,
	category:     string,
	timestamp_ms: i64,
	frame:        int,
	width:        int,
	height:       int,
	codec:        string,
}

Source_Record :: struct {
	path:             string,
	category:         string,
	duration_seconds: f64,
	width:            int,
	height:           int,
	codec:            string,
	frame_rate:       string,
	frames_extracted: int,
	// Shot cuts in source time, from ffmpeg scdet at full frame rate.
	// cuts_detected tells "no cuts" apart from "never looked" (older manifests).
	cuts_ms:          []i64 `json:"cuts_ms,omitempty"`,
	cuts_detected:    bool,
	// Drone telemetry, summarised (telemetry.odin); nil when the video has none.
	telemetry:        Maybe(Telemetry) `json:"telemetry,omitempty"`,
}

Manifest :: struct {
	version:      int,
	generated_at: string,
	interval:     string,
	sources:      [dynamic]Source_Record,
	frames:       [dynamic]Frame_Record,
}

@(private)
read_manifest :: proc(dataset: string) -> (m: Manifest, err: Error) {
	path := join(dataset, "manifest.json")
	if !os.exists(path) do return m, fail("no manifest (run extract first): %s", path)
	err = read_json(path, &m)
	return
}

@(private)
remove_source :: proc(m: ^Manifest, source: string) {
	frames, sources := 0, 0
	for f in m.frames do if f.source != source {
		m.frames[frames] = f
		frames += 1
	}
	for s in m.sources do if s.path != source {
		m.sources[sources] = s
		sources += 1
	}
	resize(&m.frames, frames)
	resize(&m.sources, sources)
}
