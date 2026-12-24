package collector

// osplat collector COMMAND: step 1 of osplat make, from videos to a COLMAP
// model ready for splat training (docs/collector.md).
//
//   run.odin          all of the below in order; status
//   extract.odin      frames and shot cuts, through ffmpeg; telemetry.odin
//   analyze.odin      a score per frame (metrics.odin)
//   select.odin       which are kept, by shots.odin and motion.odin; sheet.odin
//   reconstruct.odin  COLMAP (colmap.odin) from a camera.odin, upright and in
//                     metres by align.odin
//   report.odin       what it gave and what to fly again
//
// Each command is a process of its own that ends when it is done, so what it
// allocates once is not freed; only what grows with the frames is.

import "core:flags"
import "core:fmt"
import "core:os"

usage :: proc() {
	fmt.println(`osplat collector: the preparation behind "osplat make": turns videos into a COLMAP model ready for splat training

Usage:
  osplat collector run         --input ./videos (or one video) --dataset ./dataset    (all of the below)
  osplat collector extract     --input ./videos --output ./dataset [--interval 500ms]
  osplat collector telemetry   --input ./videos --dataset ./dataset
  osplat collector analyze     --dataset ./dataset
  osplat collector select      --dataset ./dataset [thresholds]
  osplat collector reconstruct --dataset ./dataset [--mapper auto]
  osplat collector status      --input ./videos --dataset ./dataset
  osplat collector report      --dataset ./dataset [--log train.log] [--out report.md]

extract   samples frames into <dataset>/images and finds shot cuts
analyze   scores every frame (sharpness, exposure, flatness); cached
select    splits sources into shots, rejects bad frames, keeps keyframes,
          drops cross-source duplicates; writes selection.json, selected.txt
          (for colmap --image_list_path) and sheet.html (contact sheet)
telemetry reads drone telemetry (DJI subtitles) into the manifest; extract
          does this too, so it is only needed for older datasets
reconstruct  COLMAP features, sequential matching, global mapping (and the
          incremental mapper if the model falls apart), undistortion, a
          text model laid out for training, upright and in metres; learns the
          camera in cameras.json
status    says whether the dataset holds a finished model of these videos
report    what the capture gave and what to fly again

"osplat collector COMMAND -h" has the options of a command.

Output:
  <dataset>/images/         Flat image directory suitable for COLMAP (never pruned)
  <dataset>/manifest.json   Source and per-frame provenance
  <dataset>/analysis.json   Per-frame scores
  <dataset>/selection.json  Decisions, with a reason for every rejected frame
  <dataset>/recon/          database, models, logs, report.json
  <dataset>/recon/undistorted/  images/ + sparse/0: load this in a splat trainer`)
}

@(private)
Status_Options :: struct {
	input:   string `usage:"a video, or a directory of them"`,
	dataset: string `usage:"dataset directory"`,
}

// The exit code.
command :: proc(args: []string) -> int {
	if len(args) == 0 {
		usage()
		return 2
	}
	rest := args[1:]
	switch args[0] {
	case "run":         return with(rest, run_defaults(), run)
	case "extract":     return with(rest, extract_defaults(), extract)
	case "telemetry":   return with(rest, telemetry_defaults(), refresh_telemetry)
	case "analyze":     return with(rest, analyze_defaults(), analyze)
	case "select":      return with(rest, select_defaults(), select)
	case "reconstruct": return with(rest, reconstruct_defaults(), proc(o: Reconstruct_Options) -> Error {
			_ = reconstruct(o) or_return
			return nil
		})
	case "report":      return with(rest, Report_Options{}, report)
	case "status":      return with(rest, Status_Options{}, proc(o: Status_Options) -> Error {
			if o.input == "" || o.dataset == "" do return fail("--input and --dataset are required")
			fmt.println(dataset_status(o.input, o.dataset))
			return nil
		})
	case "help", "-h", "--help":
		usage()
		return 0
	}
	usage()
	return 2
}

// Reads the flags over the defaults and does it.
@(private = "file")
with :: proc(args: []string, defaults: $T, do_it: proc(o: T) -> Error) -> int {
	o := defaults
	err: Error
	switch e in flags.parse(&o, args, .Unix) {
	case flags.Help_Request:
		flags.write_usage(os.to_stream(os.stdout), T, "osplat collector", .Unix)
		return 0
	case flags.Parse_Error:      err = e.message
	case flags.Open_File_Error:  err = fmt.aprint(e)
	case flags.Validation_Error: err = e.message
	case:                        err = do_it(o)
	}
	if err == nil do return 0
	fmt.eprintfln("error: %s", why(err))
	return 1
}
