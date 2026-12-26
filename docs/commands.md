# Commands & keys

The whole way from footage to a good result: [workflow.md](workflow.md). Every flag: `./osplat --help`, `./osplat make --help`.

## From a video to a splat & a mesh

`./osplat make VIDEO_OR_FOLDER [--out OUT.ply] [flags] [-- training flags]` (`workflow/`)

| Step | Does |
|---|---|
| 1 prepare | `osplat collector run`: frames, the sharp & new ones kept, COLMAP, up & metres from the gimbal & telemetry, undistorted ([collector.md](collector.md)). A finished model of these videos is kept, however it was made |
| 2 train | 30,000 steps from COLMAP's points with SH, or `--start FILE.ply`: 5,000 of 3DGS-MCMC on a capture, a Brush export say ([the two routes](workflow.md#2-make)) |
| 3 clean | fainter than 0.05 & longer than 2 m dropped, what hangs free in the air too (`--attached 0.75`), cropped to 1.2 times the flight's radius (`--radius M`, 0: no crop) |
| 4 mesh | [triangles](triangles.md) trained on what is left, 15,000 steps: `OUT.glb` (`--mesh-steps N`, `--no-mesh`) |
| 5 report | `OUT_report.md`: scores, & which stretches of the video to fly again |
| 6 view | the tour, from where the drone flew (`--no-view`: not) |

It writes `OUT.ply` (full colour), `OUT.glb` (opaque triangles, for any engine), `OUT_baked.ply` (base colour only, for sandtable) & `OUT_report.md`. Everything between goes into the folder of videos, or `VIDEO_osplat` (`--work`). **The same command again goes on after a break**: finished steps are skipped, training continues from its last save; with other settings the old training is moved to `train/previous`. Every step prints the command it runs.

## By hand

| Task | Command |
|---|---|
| Screen saver round a cut | `./osplat --tour --cut "…" FILE` (`--tour-lap S`, default 36 s) |
| A video of a round of the tour | `./osplat --video OUT.mp4 FILE` (`--tour-lap S`, `--video-size 3840x2160`, `--video-fps 60`; add `--cut`, `--min-opacity` & the like) |
| A video of [your own views](gui.md#film) | `./osplat --film NAME_film.json --video OUT.mp4 FILE` |
| Look at a mesh of triangles | `./osplat OUT.glb` |
| Splats & mesh from one camera (`M` switches) | `./osplat --mesh OUT.glb FILE` |
| Time either on the same way round | `./osplat --mesh OUT.glb --draw mesh --tour --seconds 20 FILE`, then `--draw tiles` |
| Time the game cam | `./osplat --camera game --view X,Y,Z,AZ,H --seconds 15 FILE` |
| Prune to share that shows most | `./osplat --keep 0.5 --export out.spz FILE` |
| Prune, then repair by training | `./osplat --keep 0.35 --train 3000 --view $V --export repaired.spz FILE` |
| Check COLMAP poses | `./osplat --check colmap --colmap DIR` |
| Judge capture on held-out photos | `./osplat --colmap DIR --train 0 FILE` |
| Render the held-out photos as Brush's eval does | `./osplat --colmap DIR --train 0 --photo-sh --photo-renders R FILE` |
| Train a capture further on photos | `./osplat --colmap DIR --cut "…" --photo-lr 0.1 --photo-bake-sh --train 5000 --export OUT.ply FILE` |
| Train a scene from COLMAP points | `./osplat --colmap DIR --from-points --sh-degree 3 --train 30000 --bake-repair 3000 --export OUT.ply` (`OUT.ply` with its SH, `OUT_baked.ply` without for sandtable) |
| Train a mesh for an engine, [triangles](triangles.md) not splats | `./osplat SCENE.ply --colmap DIR --recipe triangles --train 15000 --export OUT.glb` |
| Train a Brush export on, floaters recycled (3DGS-MCMC) | `./osplat --colmap DIR --recipe mcmc --sh-degree 3 --bake-repair 1000 --train 10000 --export OUT.ply export.ply` |
| Clear what floats before the open sky: look, `Backspace`, `X` | `./osplat --sky VIDEO_FOLDER FILE` |
| The same without a window | `./osplat --sky VIDEO_FOLDER --export OUT.ply FILE` |
| Only find the sky, & a sheet to check it | `./osplat sky VIDEO_FOLDER` (`--again`: anew) |
| Drop the sky over the roof | `./osplat --below 12 --export OUT_clean.ply OUT.ply` (y in metres; the interface has a slider for it) |
| Drop the floaters | `./osplat --min-opacity 0.05 --max-size 2 --cut "…" --export OUT_clean.ply OUT.ply` |
| Go on with a run that broke off (flat battery, crash) | the same command plus `--resume` |
| Train, then cut it to the scene count by Brush's score & repair | `./osplat --colmap DIR --from-points --sh-degree 3 --train 30000 --lod-splats 3000000 --bake-repair 3000 --export OUT.ply` |
| Ask which photos show a spot, to know what to film again (`W`, then click) | `./osplat --photos VIDEO_FOLDER FILE` |
| Check GPU against CPU | `./osplat --check FILE` |

`DIR` is `WORK/recon/undistorted`: text COLMAP model, aligned & undistorted to pinhole cam with its photos.

## Keys

| Key | Does |
|---|---|
| `T` | tour on/off (orbit cam) |
| `H` | view-dependent colour (SH) on/off |
| `V` | orbit or game cam |
| `P` | draw mode: tiles, Gaussians, points, none, mesh |
| `M` | the triangles of `--mesh`, or back to the splats |
| `C`, `G`, `R` | crisp, grid, reset |
| `F1` | hides the interface, in a build with [one](gui.md); there `Cmd+K` or `Ctrl+K` finds any feature by name, & `F` opens the haze limits |
| `K` | with [the interface](gui.md#film): makes a film. There `N` adds the view, `Space` plays, `Backspace` takes the chosen view out, `Cmd+Z` undoes |
| `E` | click to remove, below on/off (orbit cam) |
| `W` | which photos show a spot: click it (orbit cam; needs `--photos`) |
| `X` | saves what is left to `NAME_cut` |
| `Esc`, `Q` | quit; with the interface `Esc` only goes back a step |

With the interface: `Cmd` or `Ctrl` & left drag tilts & turns the view from above while a cut is drawn.

Orbit cam turns with left drag, moves along with right drag (or `Shift` & left) & zooms with wheel. The game cam: a left drag turns, a right drag pans, the wheel zooms, the arrows turn 90°.

**Click to remove** (`E`, orbit cam only; a drag still turns it):

| | Does |
|---|---|
| click | selects what gives that spot most of its colour, & what hangs together with it |
| again on the same spot | what is in front of it: haze before a wall |
| `Shift` + click, `Alt` + click | adds, takes away |
| `Left`, `Right` | how alike in colour |
| `Up`, `Down` | how far it reaches |
| `S` | selects all that floats before open sky (needs `--sky`) |
| `Backspace` | deletes |
| `Cmd+Z`, `Ctrl+Z` | the last deletion back |
| `X` | saves what is left to a new file |
| `Esc` | clears the selection, then leaves |

**Drawing a cut** (game cam only, so `V` first):

| Key | Does |
|---|---|
| `B` | draw a cut on the ground with a left drag; drag inside moves it, its outline resizes it |
| `O` | rectangle or ellipse |
| `Up`, `Down` | its top; with `Shift` its bottom |
| `I` | whole splats only |
| `Enter` | applies & prints its `--cut` |
| `Backspace` | removes it |
| `X` | exports it |
