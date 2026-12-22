# osplat: a drone video in, a splat out

```
./osplat make flight.mp4
```

Sharp frames from the video, COLMAP's cameras, upright & in metres, trained, floaters dropped, cropped to what the flight circled, shown. Viewer & trainer in Odin on `vendor:wgpu`.

| Part | State |
|---|---|
| Viewer | a compute tile rasteriser, 54.5 ms for 8.54 M-splat capture in orbit view on M4 Pro
| Training chain | project, sort, bin, blend, loss (L1 + SSIM), Adam, all on GPU, checked against f64 CPU ref |
| Training on photos | COLMAP's poses, photos as targets, scored on every 8th photo held out |
| Training from COLMAP's points | Brush's recipe (default) or 3DGS-MCMC |

## Setup

- **Odin** `dev-2026-11:9a699168` plus wgpu-native **v29.0.1.1**. Any other lib release panics with "wgpu-native version mismatch".
- **wgpu-native**: the release zips have no top folder & Odin looks under `vendor/wgpu/lib/<release name>/`:
  ```
  cd "$(odin root)/vendor/wgpu/lib"
  for v in release debug; do
    curl -fLO https://github.com/gfx-rs/wgpu-native/releases/download/v29.0.1.1/wgpu-macos-aarch64-$v.zip
    unzip -oq wgpu-macos-aarch64-$v.zip -d wgpu-macos-aarch64-$v && rm wgpu-macos-aarch64-$v.zip
  done
  ```
- **GLFW**: system lib (`brew install glfw`).
- For `make`: `brew install ffmpeg colmap go` (COLMAP 4; Go only builds `collector/`, once).
- **ospz & ozstd** ([algo-boyz/ospz](https://github.com/algo-boyz/ospz), [algo-boyz/ozstd](https://github.com/algo-boyz/ozstd)) checked out beside osplat, for `.spz` files. Only `spz/` uses them. They fail `-vet`, so vet with `-vet -vet-packages:main,check,cpu,gpu,render,spz,train,viewer,workflow`.

On Linux (the dev sandbox): build Odin at same commit (needs `llvm-18-dev`), use the `wgpu-linux-x86_64-*` zips, build stb with `bash build_stb.sh` in `vendor/stb/src`, run under `Xvfb` with Mesa's lavapipe. lavapipe is ok for checks but useless for timing.

## Run

```
odin build . -out:osplat -o:speed                                   # -define:WGPU_DEBUG=true reports validation errors
odin check . -vet -vet-packages:main,check,cpu,gpu,render,spz,train,viewer,workflow  # vet
odin test cpu && odin test spz && odin test workflow                # 140 tests, no GPU
(cd collector && go test .)                                         # the preparation's
testdata/run.sh ./osplat                                            # the photo paths on generated fixtures (needs numpy, Pillow)
./osplat cloud.ply                                                  # view .ply or .spz
./osplat --help                                                     # every flag
```

### From a video to a splat

`./osplat make VIDEO_OR_FOLDER [--out OUT.ply] [flags] [-- training flags]` (`workflow/`)

| Step | Does |
|---|---|
| 1 prepare | `collector/`: frames, the sharp & new ones kept, COLMAP, up & metres from the gimbal & telemetry, undistorted ([docs/collector.md](docs/collector.md)). A finished model of these videos is kept, however it was made |
| 2 train | 30,000 steps from COLMAP's points with SH, or `--start FILE.ply`: 5,000 of 3DGS-MCMC on a capture |
| 3 clean | fainter than 0.05 & longer than 2 m dropped, cropped to 1.2 times the flight's radius (`--radius M`, 0: no crop) |
| 4 report | `OUT_report.md`: scores, & which stretches of the video to fly again |
| 5 view | the tour, from where the drone flew (`--no-view`: not) |

It writes `OUT.ply` (full colour), `OUT_baked.ply` (base colour only, for sandtable) & `OUT_report.md`. Everything between goes into the folder of videos, or `VIDEO_osplat` (`--work`). **The same command again goes on after a break**: finished steps are skipped, training continues from its last save; with other settings the old training is moved to `train/previous`. Every step prints the command it runs.

### By hand

| Task | Command |
|---|---|
| Screen saver round a cut | `./osplat --tour --cut "…" FILE` (`--tour-lap S`, default 36 s) |
| Time the game cam | `./osplat --camera game --view X,Y,Z,AZ,H --seconds 15 FILE` |
| Prune to share that shows most | `./osplat --keep 0.5 --export out.spz FILE` |
| Prune, then repair by training | `./osplat --keep 0.35 --train 3000 --view $V --export repaired.spz FILE` |
| Check COLMAP poses | `./osplat --check colmap --colmap DIR` |
| Judge capture on held-out photos | `./osplat --colmap DIR --train 0 FILE` |
| Render the held-out photos as Brush's eval does | `./osplat --colmap DIR --train 0 --photo-sh --photo-renders R FILE` |
| Train a capture further on photos | `./osplat --colmap DIR --cut "…" --photo-lr 0.1 --photo-bake-sh --train 5000 --export OUT.ply FILE` |
| Train a scene from COLMAP points | `./osplat --colmap DIR --from-points --sh-degree 3 --train 30000 --bake-repair 3000 --export OUT.ply` (`OUT.ply` with its SH, `OUT_baked.ply` without for sandtable) |
| Train a Brush export on, floaters recycled (3DGS-MCMC) | `./osplat --colmap DIR --recipe mcmc --sh-degree 3 --bake-repair 1000 --train 10000 --export OUT.ply export.ply` |
| Drop the floaters | `./osplat --min-opacity 0.05 --max-size 2 --cut "…" --export OUT_clean.ply OUT.ply` |
| Go on with a run that broke off (flat battery, crash) | the same command plus `--resume` |
| Train, then cut it to the scene count by Brush's score & repair | `./osplat --colmap DIR --from-points --sh-degree 3 --train 30000 --lod-splats 3000000 --bake-repair 3000 --export OUT.ply` |
| Check GPU against CPU | `./osplat --check FILE` |

`DIR` is `WORK/recon/undistorted`: text COLMAP model, aligned & undistorted to pinhole cam with its photos.

**Keys** `V` orbit or game cam, `P` draw mode (tiles, Gaussians, points, none), `C` crisp, `G` grid, `R` reset, `T` tour on/off, `H` view-dependent colour (SH) on/off, `Esc` quit. Orbit cam turns with left drag & zooms with wheel. The game cam: a left drag turns, a right drag pans, the wheel zooms, the arrows turn 90°. `B` draws a cut on the ground (`O` rectangle or ellipse, `Up`/`Down` its top, with `Shift` its bottom, `I` whole splats only, `Enter` applies & prints its `--cut`, `X` exports it).

## Layout

Each folder is one Odin package; a package imports only the ones below it in this list.

| Package | Holds |
|---|---|
| `.` (main) | the program: `main.odin` runs the stages in order; `options.odin` (flags and which go together), `load.odin`, `training.odin`, `checks.odin` |
| `viewer/` | the window: input, the frame, the loop, the cut drawn with the mouse, the run's summary; its `Options` & `Scene` are embedded in the program's |
| `workflow/` | `osplat make`: the steps from a video, each its own process |
| `train/` | training on the GPU: blend, projection, step, loss & Adam, SH, Brush's refine, repair, photos, the sensitivity score, export |
| `render/` | the viewer's passes: splats, grid, draw, project, sort, scan, tiles, the game camera's target, the GPU timer |
| `gpu/` | the device & surface, and the buffer helpers every pass uses |
| `check/` | `--check`'s output: detail lines, headlines, the summary |
| `spz/` | `.spz` load and export through ospz; `--export` & `X`: a cut's records copied to `.ply` or `.spz` |
| `cpu/` | the f64 references every GPU stage is checked against, and everything that needs no GPU (loading, cameras, cuts, recipes); its tests |

Beside the packages: `collector/` (Go) prepares videos for `make`; `testdata/` makes what CI tests the photo paths on (`photo_scene.py`: a ground & box scene, its photos & COLMAP model; `synth/`: a ground, house & tree `.ply` of any size; `run.sh`: runs and judges them), and `.github/` holds CI.

## CI

Every push runs three jobs on Linux with lavapipe under Xvfb (`.github/workflows/ci.yml`; the toolchain as in Setup, in `.github/actions/setup`): build, vet, the CPU tests & the collector's; `--check all` on `assets/lizard.spz` (about 7 minutes); and `testdata/run.sh`: `--check colmap` on a clean model & one with a photo posed 3° off, judging on held-out photos (with SH, & the bake), training a capture with a cut & exposure, both recipes from COLMAP's points (SH, refine, 3D filter, LOD cut, bake repair), a run killed at a save & resumed against an unbroken one, a capture's SH through training & back, a capture with floaters trained on by MCMC & cleaned, the default cap on a small device, `osplat make` from a prepared flight, killed & run again, and `--check all` on a 200 K synthetic scene.

## The viewer

A frame is five compute passes over storage buffers, nothing read back between them. Times are for the full 8.54 M-splat capture in the orbit view on the M4 Pro.

| Pass | Does | Time |
|---|---|---|
| Project (`render/project.odin`) | sandtable's vertex-shader maths per splat (+0.3 px², 3σ; `--footprint brush`: to alpha 1/255, no cap, as training), its culls, survivors appended | 2.9 ms |
| Depth sort (`render/sort.odin`) | 16-bit log-depth keys, stable LSD radix sort, 4-bit digits (wgpu offers no subgroups on the M4 Pro) | 4.9 ms |
| Bin (`render/tiles.odin`) | one (tile, splat) pair for each 16 x 16 tile a splat's box of kept pixels touches | 7.5 ms |
| Tile sort | the same radix sort on the tile number | 7.1 ms |
| Raster | one workgroup per tile, batches of 256, sixteen 4 x 4 sub-tile lists, front to back, stops when opaque (`b256s4`, the fastest of nine variants) | 32.1 ms |

The raster costs about 2.3 ns / tile pair in every view, so fewer splats is the lever: 16.7 ms fits about 3 M splats into view. Hardware quads (`--draw gaussians`, for comparison) cost about 8 ns a splat at any size, which is why the tiles replaced them.

- **Load** A binary little-endian 3DGS `.ply` is streamed in 64 Ki chunks & packed to 32 bytes a splat frame (RUB). A `.spz` goes through ospz into same packing. A NaN field drops the record & opacity under 1/255 drops the splat.
- **Game cam** (`--camera game`). It is orthographic view into a 448 x 256 art target at supersampling 2, with its cull margin & re-sort rule (every 2.30° of azimuth, 2% of zoom or half the margin of pan). Between re-sorts a `reproject` kernel moves the sorted splats in place.
- **View-dependent colour** (`cpu/sh_view.odin`, `render/project.odin`). A `.ply` or `.spz` with SH is drawn with the colour each angle sees, up to degree 3: 56 bytes a splat, worked out per visible splat in the project pass. `H` switches it, `--no-sh` leaves it out. The game cam always draws base colour, as sandtable does.
- **Tour** (`--tour`, `T`, `cpu/tour.odin`). The orbit cam flies round the `--cut` (or the scene) by itself: an oval half following the cut's shape, half a circle framing all of it; speed, distance, height (18° to 32° up) & aim drift on sines of unrelated periods, so no lap repeats. A drag or the wheel takes over; after 12 s untouched it glides back onto the rail from where you left it. Turns on `--vsync`.
- **Prune** (`--crop`, `--keep F`). `--keep` keeps the share F with the highest opacity × footprint.
- **Clean** (`--min-opacity O`, `--max-size M`, `cpu/prune.odin`). Drops splats fainter than O & those longer than M metres (the blobs that stand in for sky), before `--keep`; `make` uses 0.05 & 2 m.
- **Cut** (`--cut`, `B`). A box or cylinder on the ground keeps the splats inside, by centre or (`contain`, `I`) by their whole visible extent.
- **Export** From a `.ply` the kept records are copied byte for byte, so every property & the SH survive. ospz writes `.spz`.
- **Readout** title shows fps & frame times. On exit come a `summary:` line (mean, p50, p95, p99) & `gpu` lines per pass from timestamp queries. A hidden window gets no frames: keep it in front while timing. `--sweep S` times every raster variant. `--stats` counts what the raster loaded, walked & blended.

## Training

The training chain runs on GPU in f32 & each stage has a CPU reference in f64 that `--check` compares with.

| Stage | Files | Does |
|---|---|---|
| Projection | `train/project.odin`, `cpu/train_project.odin` | parameters (position, log scale, quaternion, opacity logit, colour) to 2D splats & back, the gradient through every term but the culls |
| Blend | `train/blend.odin`, `cpu/blend.odin` | forward & backward on the tile lists, alpha clamped to 0.999 (Brush's, 0070), an f32 `atomicAdd` per fragment; per splat whether it drew (0069) |
| Step | `train/step.odin`, `cpu/train_step.odin` | project, compact by a scan (so the order is the CPU's), depth sort, bin, tile sort, forward, backward, project back: eight timed passes |
| Loss & Adam | `train/fit.odin`, `cpu/loss.odin` | 0.8 L1 + 0.2 (1 − SSIM) as 3DGS; torch's Adam, a per-splat frozen mask, a live count |
| SH | `train/sh.odin`, `cpu/sh_train.odin` | `--sh-degree N`: view-dependent colour trained beside the base colour & written with it (`f_rest`, as Brush's files); `--bake` also writes `OUT_baked.ply`, the SH averaged into the base colour |

**Prune & repair** (`--keep F --train N`, `train/repair.odin`). The kept splats are trained against renders of the capture before pruning, from 96 views round `--view`, every 8th held out. The repaired 17.5% beats the unrepaired 50% by 6.4 dB at twice the frame rate.

**On photos** (`--colmap DIR`, `train/photos.odin`, `train/photos_train.odin`). COLMAP's poses convert to viewer's frame; reprojection error slightly better 1.415 px against COLMAP's 1.431. Every 8th photo by name is held out & photos posed worse than 4px are left out. Scores PSNR & SSIM on the held-out photos, base colour only unless said. `--all-photos` trains on the held-out photos, for a scene's final file; their scores are then training scores. `--train 0` judges a capture. `--train N` trains it: every splat draws, only those inside `--cut` train & checkpoint `OUT_5000.ply` is written.

**A capture trained on by MCMC** (`--recipe mcmc` with a file). Without it, training moves & recolours the splats a capture has. With it, 3DGS-MCMC's regularisers fade what the photos do not need & every 100 steps the splats that died are moved onto live ones, so a floater's slot goes back to the scene. The count stays the capture's (`--max-splats N` lets it grow), the position's rate & noise are a trained capture's, 1/10 of a fresh start's; no `--cut` (cut the result). With `--sh-degree` the base colour is not clamped to [0, 1], since a capture's may be outside under its SH. On the photo fixture with 30% of its splats deleted & 1,000 floaters added, 3,000 steps: held out 12.51 → 28.03 dB, against 26.49 without `--recipe mcmc`; dropping the floaters left (`--min-opacity 0.05 --max-size 2`) then costs 0.02 dB. That is a scene damaged on purpose, judged on two photos. `--photo-lr` is the trade: a capture that is already exact loses at full rate whatever the recipe (45.3 dB to 37.2 without, 35.4 with, 900 steps) & less at 0.1 (41.2 & 40.8), but at 0.1 the damaged one is hardly cleaned (22.9 dB after 1,000 steps, against 26.4 at 1). Try 1 & 0.3 on a new capture. A capture trained on every photo (Brush without `--eval-split-every 8`) has seen the held-out ones: its score before is too high, so compare runs with each other, not with before.

### From COLMAP points: Brush's recipe

`--colmap DIR --from-points --train N --export OUT` trains a scene with no capture to start from. It uses Brush's recipe as [ArthurBrussee/brush](https://github.com/ArthurBrussee/brush) `main` has it at `28ee6ee` (16 Dec 2026), ported a piece per patch into `cpu/brush.odin` & `cpu/brush_floor.odin`. `--recipe mcmc` keeps gsplat's 3DGS-MCMC instead (0052, `cpu/mcmc.odin`, 3 M cap). The cap is `--max-splats`, by default Brush's 10 M, lowered to what the device binds in one buffer (64 bytes a splat, 180 with `--sh-degree`; lavapipe's 128 MiB holds 2.1 M) with a line saying so. A `--max-splats` given is kept & refused if it does not fit.

**Resume** (`train/resume.odin`). Every `--save-every N` steps (default 5000, with the scores & `OUT_5000.ply`) training on photos writes `OUT.resume`: parameters, Adam's moments, SH, Brush's refine record & free slots, exposures, the generators & photo order, the box the rates follow. Rerun the same command with `--resume` & it goes on from that step; flags that shape training must match (it says which differ), the `--lod-*` & `--bake-repair` stages after it may change. Written through a temp file & renamed, so a run that dies while saving keeps the last whole one; removed when the run's export is written. A resumed run lands where an unbroken one does to the 1e-4 two unbroken runs differ by (the blend's f32 `atomicAdd` sums in GPU order).

## Checks

`--check [GROUPS]` runs GPU stages beside their CPU references, prints one line per check (every detail when one fails, or with `--verbose`) & exits 1 if any failed. Every check & every test in `cpu/`, was shown to fail once with its code broken on purpose. The breaks tried are listed in each patch's commit & in the README before 0067 (`git show 0c2f5a2:README.md`).

| Group | Compares |
|---|---|
| `step` (default) | a whole training step against `cpu.train_step`, orbit, inside & game views, timed per pass; Brush's refine record |
| `fit` (default) | the loss, Adam (with MCMC's & Brush's terms, the frozen mask, the live count, the exposure) against the CPU's; a 30-step fit whose loss must fall |
| `sh` (default) | SH colour, its gradients, Adam & Adam-mini against `cpu/sh_train.odin` |
| `floor` (default) | the projection & its backward through the 3D filter, every splat with a floor |
| `lod` | the sensitivity score over 16 views against `cpu/lod.odin`: H against an f64 sum of the same gradients, the GPU's Cholesky, the cut at half, dL/dC at L1 alone, no parameter moved |
| `trainproj` | the projection & its backward, splat by splat, four cameras |
| `train` | the blend on the viewer's tile frames |
| `tiles` | every raster variant, both binnings & their counts against `cpu.raster_reference` |
| `view` | the project pass, depth sort, cut & reproject |
| `colmap` | with `--colmap`: COLMAP's points through our cameras against where COLMAP saw them |
| `all` | all but `colmap` |