package collector

import "core:fmt"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"

// The camera COLMAP starts from. Global SfM needs a focal length to begin
// with: without one it guesses 1.2x the image width, rotation averaging then
// throws out good pairs and the model falls apart into pieces.
//
// Where it comes from, best first:
//  1. --camera-model / --camera-params
//  2. cameras.json, the cache of cameras COLMAP has calibrated before,
//     keyed by what the telemetry says about the camera (learned after
//     every good reconstruction, so the second flight starts calibrated)
//  3. the telemetry's 35 mm-equivalent focal length
//  4. DJI telemetry without one: DJI's wide cameras are all about 24 mm
//  5. nothing: COLMAP guesses, and the report says so

Prior :: struct {
	key:           string `json:"key,omitempty"`, // cameras.json entry
	model:         string `json:"model,omitempty"`,
	params:        []f64 `json:"params,omitempty"`,
	width:         int,
	height:        int,
	single_camera: bool, // one camera for every image
	from:          string,
	warnings:      [dynamic]string `json:"warnings,omitempty"`,
}

Camera_Entry :: struct {
	model:           string,
	width:           int,
	height:          int,
	params:          []f64,
	learned_from:    string,
	registered:      int,
	images:          int,
	reprojection_px: f64,
	updated:         string,
}

Camera_Cache :: map[string]Camera_Entry

@(private)
read_camera_cache :: proc(path: string) -> (c: Camera_Cache, err: Error) {
	if os.exists(path) do err = read_json(path, &c)
	return
}

// Names a camera by what identifies it: the drone's aperture (f/1.7 is the
// Mini 3 / Mini 4 Pro family), the frame size (video modes crop the sensor
// differently) and the focal length when written. "": not known.
@(private)
camera_key :: proc(s: Source_Record) -> string {
	t, ok := s.telemetry.?
	if !ok || t.f_number <= 0 do return ""
	key := fmt.aprintf("%s f/%.1f %dx%d", t.format, t.f_number, s.width, s.height)
	if t.focal_35mm > 0 do key = fmt.aprintf("%s %smm", key, shortest(t.focal_35mm))
	return key
}

// For DJI telemetry without focal_len: the main cameras of the Mini, Air and
// Mavic lines are 22-24 mm equivalent, and COLMAP refines it anyway; it only
// has to be close.
@(private)
DJI_DEFAULT_FOCAL_35 :: 24.0

// The starting camera for the images in selected.
@(private)
resolve_prior :: proc(m: Manifest, selected: []string, cache: Camera_Cache, model, params: string) -> (p: Prior, err: Error) {
	chosen: map[string]bool
	defer delete(chosen)
	for name in selected do chosen[name] = true
	used: map[string]bool
	defer delete(used)
	for f in m.frames do if chosen[image_name(f.path)] do used[f.source] = true
	sources: [dynamic]Source_Record
	defer delete(sources)
	for s in m.sources do if used[s.path] do append(&sources, s)
	if len(sources) == 0 do return p, fail("no selected frame is in the manifest (re-run select)")
	slice.sort_by(sources[:], proc(a, b: Source_Record) -> bool {return a.path < b.path})
	first := sources[0]
	p.width, p.height = first.width, first.height
	p.key = camera_key(first)

	// One camera for all images only when they surely share one.
	p.single_camera = true
	for s in sources[1:] do if s.width != first.width || s.height != first.height || camera_key(s) != p.key || p.key == "" do p.single_camera = false
	if !p.single_camera {
		p.key = ""
		append(&p.warnings, fmt.aprintf("%d sources from different or unknown cameras: one camera per image, no focal prior", len(sources)))
	}
	for s in sources {
		zoom := (s.telemetry.? or_else {}).digital_zoom_max
		if zoom > 1.001 do append(&p.warnings, fmt.aprintf("%s used digital zoom (up to %.1fx): the focal length changes within the video", s.path, zoom))
	}

	t, has_telemetry := first.telemetry.?
	learned := cache[p.key] if p.key != "" else {}
	switch {
	case model != "" || params != "":
		if model == "" || params == "" do return p, fail("--camera-model and --camera-params go together")
		p.model, p.from = model, "command line"
		p.params = parse_params(params) or_return
	case !p.single_camera:
		p.from = "none: COLMAP estimates each camera"
	case learned.model != "" && learned.width == p.width && learned.height == p.height:
		p.model, p.params = learned.model, learned.params
		p.from = fmt.aprintf("cameras.json %q, calibrated on %s (%d/%d images, %.2f px)", p.key, learned.learned_from, learned.registered, learned.images, learned.reprojection_px)
	case has_telemetry && (t.focal_35mm > 0 || t.format == "dji"):
		focal, from := t.focal_35mm, "telemetry"
		if focal <= 0 do focal, from = DJI_DEFAULT_FOCAL_35, "DJI default"
		// 35 mm equivalent over the 36 mm frame width. Video modes crop, so
		// this runs a few percent short; COLMAP refines it.
		f := f64(int(focal * f64(p.width) / 36 * 10 + 0.5)) / 10
		p.model = "SIMPLE_RADIAL"
		p.params = slice.clone([]f64{f, f64(p.width) / 2, f64(p.height) / 2, 0})
		p.from = fmt.aprintf("estimate from %s mm equivalent (%s)", shortest(focal), from)
	case:
		p.from = "none: COLMAP guesses the focal length (expect a weaker global mapping)"
	}
	return p, nil
}

@(private)
parse_params :: proc(text: string) -> (params: []f64, err: Error) {
	out: [dynamic]f64
	for part in strings.split(text, ",", context.temp_allocator) {
		v, ok := strconv.parse_f64(strings.trim_space(part))
		if !ok do return nil, fail("camera params %q: %q is no number", text, part)
		append(&out, v)
	}
	return out[:], nil
}

@(private)
format_params :: proc(v: []f64) -> string {
	parts := make([]string, len(v), context.temp_allocator)
	for x, i in v do parts[i] = digits(x, 10)
	return strings.join(parts, ",")
}

@(private)
describe_prior :: proc(p: Prior) -> string {
	if p.model == "" do return p.from
	return fmt.aprintf("%s %s, from %s", p.model, format_params(p.params), p.from)
}
