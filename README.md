# owgpu: a splat viewer and trainer in Odin on wgpu

`splatview` draws and trains 3D Gaussian splats on WebGPU (`vendor:wgpu`, Metal on macOS), with no Python. It began as a test of whether sandtable should leave raylib, and became a trainer: each sandtable mission (home, then Gorgopotamos, Tirpitz, Vemork) can be trained from its drone photos and COLMAP's model alone.

It shares no code with sandtable. The projection is ported from sandtable's `app/splat.odin`, and the cameras copy sandtable's controls, so both programs can show the same view.

| Part | State |
|---|---|
| Viewer | done: a compute tile rasteriser, 54.5 ms for the full 8.54 M-splat capture in the orbit view on an M4 Pro (the target was 16.7 ms) |
| Training chain | done: project, sort, bin, blend, loss (L1 + SSIM), Adam, all on the GPU, each checked against an f64 CPU reference |
| Training on photos | done: COLMAP's poses, the photos as targets, scored on every 8th photo held out |
| Training from COLMAP's points | done: Brush's recipe (the default) or 3DGS-MCMC |
| Not built | `--bench` with fixed phases, the side-by-side timing against sandtable |

## Setup

- **Odin** `dev-2026-11:9a699168` (3 Nov 2026). Its `vendor:wgpu` binds wgpu-native **v29.0.1.1**. Any other library release panics at start-up with "wgpu-native version mismatch".
- **wgpu-native**: the release zips have no top folder, and Odin looks under `vendor/wgpu/lib/<release name>/`:
  ```
  cd "$(odin root)/vendor/wgpu/lib"
  for v in release debug; do
    curl -fLO https://github.com/gfx-rs/wgpu-native/releases/download/v29.0.1.1/wgpu-macos-aarch64-$v.zip
    unzip -oq wgpu-macos-aarch64-$v.zip -d wgpu-macos-aarch64-$v && rm wgpu-macos-aarch64-$v.zip
  done
  ```
- **GLFW**: the system library (`brew install glfw`).
- **ospz and ozstd** ([algo-boyz/ospz](https://github.com/algo-boyz/ospz), [algo-boyz/ozstd](https://github.com/algo-boyz/ozstd)) checked out beside owgpu, for `.spz` files. Only `spz/` uses them. They fail `-vet`, so vet with `-vet -vet-packages:main,cpu,spz`.

On Linux (the development sandbox): build Odin at the same commit (it needs `llvm-18-dev`), use the `wgpu-linux-x86_64-*` zips, build stb with `bash build_stb.sh` in `vendor/stb/src`, and run under `Xvfb` with Mesa's lavapipe. lavapipe is right for checks and useless for timing.

## Run

```
odin build . -out:splatview -o:speed                 # after every change; -define:WGPU_DEBUG=true reports validation errors in full
odin test cpu && odin test spz                       # 125 + 3 tests, no GPU
./splatview cloud.ply                                # view a .ply or .spz
./splatview --help                                   # every flag
```

| Task | Command |
|---|---|
| Time the game camera | `./splatview --camera game --view X,Y,Z,AZ,H --seconds 15 FILE` |
| Prune to the share that shows most | `./splatview --keep 0.5 --export out.spz FILE` |
| Prune, then repair by training | `./splatview --keep 0.35 --train 3000 --view $V --export repaired.spz FILE` |
| Check COLMAP's poses | `./splatview --check colmap --colmap DIR` |
| Judge a capture on the held-out photos | `./splatview --colmap DIR --train 0 FILE` |
| Set its renders beside Brush's eval renders | `./splatview --colmap DIR --train 0 --photo-sh --photo-renders R FILE`, then `python3 tools/render_diff.py --brush EVAL_DIR --owgpu R --photos DIR/images` |
| Train a capture further on the photos | `./splatview --colmap DIR --cut "…" --photo-lr 0.1 --photo-bake-sh --train 5000 --export OUT.ply FILE` |
| Train a mission from COLMAP's points | `./splatview --colmap DIR --from-points --sh-degree 3 --train 30000 --bake-repair 3000 --export OUT.ply` |
| Train it, then cut it to the game's count by Brush's score and repair | `./splatview --colmap DIR --from-points --sh-degree 3 --train 30000 --lod-splats 3000000 --bake-repair 3000 --export OUT.ply` |
| Check the GPU against the CPU | `./splatview --check FILE` |

`DIR` is the collector's `recon/undistorted`: a text COLMAP model, aligned and undistorted to pinhole cameras, with its photos.

**Keys.** `V` orbit or game camera, `P` draw mode (tiles, Gaussians, points, none), `C` crisp, `G` grid, `R` reset, `Esc` quit. The orbit camera turns with a left drag and zooms with the wheel. The game camera follows sandtable: a left drag turns, a right drag pans, the wheel zooms, the arrows turn 90°. `B` draws a cut on the ground (`O` rectangle or ellipse, `Up`/`Down` its top, with `Shift` its bottom, `I` whole splats only, `Enter` applies it and prints its `--cut`, `X` exports it).

## The viewer

A frame is five compute passes over storage buffers, nothing read back between them. Times are for the full 8.54 M-splat capture in the orbit view on the M4 Pro.

| Pass | Does | Time |
|---|---|---|
| Project (`project.odin`) | sandtable's vertex-shader maths per splat (+0.3 px², 3σ; `--footprint brush`: to alpha 1/255, no cap, as training), its culls, survivors appended | 2.9 ms |
| Depth sort (`sort.odin`) | 16-bit log-depth keys, stable LSD radix sort, 4-bit digits (wgpu offers no subgroups on the M4 Pro) | 4.9 ms |
| Bin (`tiles.odin`) | one (tile, splat) pair for each 16 x 16 tile a splat's box of kept pixels touches | 7.5 ms |
| Tile sort | the same radix sort on the tile number | 7.1 ms |
| Raster | one workgroup per tile, batches of 256, sixteen 4 x 4 sub-tile lists, front to back, stops when opaque (`b256s4`, the fastest of nine variants) | 32.1 ms |

The raster costs about 2.3 ns a tile pair in every view, so fewer splats is the lever: 16.7 ms fits about 3 M splats in view. Hardware quads (`--draw gaussians`, kept for comparison) cost about 8 ns a splat at any size, as sandtable's OpenGL does, which is why the tiles replaced them.

- **Loading.** A binary little-endian 3DGS `.ply` is streamed in 64 Ki chunks and packed to 32 bytes a splat in sandtable's frame (RUB). A `.spz` goes through ospz into the same packing. A NaN field drops the record, and opacity under 1/255 drops the splat, as sandtable does.
- **Game camera** (`--camera game`, `game.odin`). It is sandtable's orthographic view into a 448 x 256 art target at supersampling 2, with its cull margin and re-sort rule (every 2.30° of azimuth, 2% of zoom or half the margin of pan). Between re-sorts a `reproject` kernel moves the sorted splats in place.
- **Pruning** (`--crop`, `--keep F`). `--keep` keeps the share F with the highest opacity × footprint.
- **Cut** (`--cut`, `B`). A box or cylinder on the ground keeps the splats inside, by centre or (`contain`, `I`) by their whole visible extent.
- **Export.** From a `.ply` the kept records are copied byte for byte, so every property and the SH survive. ospz writes `.spz`.
- **Readout.** The title shows fps and frame times. On exit come a `summary:` line (mean, p50, p95, p99, as sandtable's `--bench` rounds them) and `gpu` lines per pass from timestamp queries. A hidden window gets no frames: keep it in front while timing. `--sweep S` times every raster variant. `--stats` counts what the raster loaded, walked and blended.

Measured on the game camera at sandtable's zoom-in end (8.12 M splats): the full set at 35.5 ms (28 fps); `--keep 0.5`, sandtable's file, at 20.8 ms (48 fps); `--keep 0.175` repaired by training at 9.9 ms (101 fps) and 33.8 dB against the full capture.

## Training

The training chain runs on the GPU in f32, and each stage has a CPU reference in f64 that `--check` compares it with.

| Stage | Files | Does |
|---|---|---|
| Projection | `train_proj.odin`, `cpu/train_project.odin` | parameters (position, log scale, quaternion, opacity logit, colour) to 2D splats and back, the gradient through every term but the culls |
| Blend | `train.odin`, `cpu/blend.odin` | forward and backward on the tile lists, alpha clamped to 0.999 (Brush's, 0070), an f32 `atomicAdd` per fragment; per splat whether it drew (0069) |
| Step | `train_step.odin`, `cpu/train_step.odin` | project, compact by a scan (so the order is the CPU's), depth sort, bin, tile sort, forward, backward, project back: eight timed passes |
| Loss and Adam | `train_fit.odin`, `cpu/loss.odin` | 0.8 L1 + 0.2 (1 − SSIM) as 3DGS; torch's Adam, a per-splat frozen mask, a live count |
| SH | `train_sh.odin`, `cpu/sh_train.odin` | `--sh-degree N`: view-dependent colour trained beside the base colour, baked into it at export (sandtable draws base colour only) |

A step at 2.03 M splats takes 36 ms in the orbit view: forward 9.7, backward 18.6, the rest 7.7, Adam 5.5. On home's photos (1920 x 1080) a step takes 110 to 135 ms.

**Prune and repair** (`--keep F --train N`, `train_run.odin`). The kept splats are trained against renders of the capture before pruning, from 96 views round `--view`, every 8th held out. The repaired 17.5% beats the unrepaired 50% by 6.4 dB at twice the frame rate.

**On photos** (`--colmap DIR`, `photos.odin`, `photos_train.odin`). COLMAP's poses convert to the viewer's frame; our reprojection error on home is 1.415 px against COLMAP's own 1.431. Every 8th photo by name is held out, as Brush's `--eval-split-every 8`, and photos posed worse than 4 px are left out. Scores are PSNR and SSIM on the held-out photos, base colour only unless said. `--all-photos` trains on the held-out photos too, for a mission's final file (as Brush's export of home did); their scores are then training scores. `--train 0` judges a capture. `--train N` trains it: every splat draws, only those inside `--cut` train, and a checkpoint `OUT_5000.ply` is written at every score.

### From COLMAP's points: Brush's recipe

`--colmap DIR --from-points --train N --export OUT` trains a mission with no capture to start from. It uses Brush's recipe as [ArthurBrussee/brush](https://github.com/ArthurBrussee/brush) `main` has it at `28ee6ee` (16 Dec 2026), ported a piece per patch into `cpu/brush.odin` and `cpu/brush_floor.odin`. `--recipe mcmc` keeps gsplat's 3DGS-MCMC instead (0052, `cpu/mcmc.odin`, 3 M cap). The cap is `--max-splats`, by default Brush's 10 M.

| Piece | Brush | Patch |
|---|---|---|
| Start | spheres of half the mean distance to the 2 nearest points, opacity 0.5 | 0060 |
| Rates | position 2e-5 → 2e-7 of the splats' 80% box's middle side, exponential; log scale 5e-3, rotation 2e-3, opacity 0.012, colour 2e-3 on SH's DC | 0060 |
| Adam | every splat every step, the culled with a zero gradient | 0060 |
| Noise | the view's splats move by N(0, I) × (1 − o)^150 × position rate × 50, clamped to the box | 0061 |
| Refine record | per splat: the most a step's Σ \|∂L/∂xy\| / final alpha reached, steps seen, largest on-screen extent | 0062 |
| Refine | every 200 steps to 95%: prune (opacity < 1/255, too large, out of bounds, not finite), replace by opacity, split the oversized, grow by the record to step 15,000, opacity decay | 0063 |
| Background | black + U(−0.1, 0.1) a step | 0064 |
| SH's Adam | Adam-mini: one second moment a splat over the base colour and the bands | 0065 |
| Default | Brush's recipe for `--from-points` | 0066 |
| 3D filter | Mip-Splatting's scale floor, see below | 0067 |
| Bake repair | owgpu's own: after the SH bake, `--bake-repair N` steps on base colour and opacity, see below | 0068 |
| Visible | the splats the forward drew a fragment of (its rasteriser's), not the unculled: what the noise moves and the refine record counts as seen | 0069 |
| Alpha cap | 0.999 a fragment (3DGS's 0.99 before) | 0070 |
| Footprint | where alpha falls to 1/255, about 3.33σ at opacity 1, no 1024 px cap (3σ capped before); the viewer keeps sandtable's unless `--footprint brush` | 0071 |
| Colour | Adam-mini over the three channels at SH degree 0 too; the colour free, drawn clamped at 0, clamped to [0, 1] at export (to [0, 1] after every step before) | 0072 |
| From a capture | a `.ply` capture trains from its f32 fields and, with `--sh-degree`, its SH (the 8-bit packing, no SH before) | 0073 |
| Clip planes | not ported: training culls past the far plane, Brush does not. The log's `clip planes` line counts what it culls of the trained splats | 0074 |
| Splat-count reduction | `--lod-levels N`, `--lod-keep F`, `--lod-refine-steps N` as Brush's `--lod-*` (`lod.rs`, see below); `--lod-splats N` is owgpu's: one cut to N, held there | 0075 |
| Jacobian clamp | the covariance's Jacobian taken at the centre held within 15% past each edge of the image (Brush's `calculate_jacobian_clamp_limits`, 3DGS's 1.3 tan(fov/2)), no gradient through a clamped coordinate; training only, the viewer keeps sandtable's | 0076 |
| Not ported | LPIPS (off by default in Brush); Brush drops the fragment that would take a pixel below T 1e-4, owgpu blends it; `--lod-image-scale` (Brush halves the photos each level by default, owgpu repairs at the training size) | |

**The 3D filter** (0067, `--min-scale-factor`, default 0.1). Each splat gets a floor in world units: √0.1 = 0.32 of a pixel at the nearest training camera, its distance over the focal at the photos' native size. The floor widens each axis to √(s² + f²) and thins the opacity by Π s / √(s² + f²) to keep the splat's energy, so a needle smaller than a pixel from every camera becomes a faint pixel-sized splat that does not alias. It is a constant to training and lives in the parameters' spare float after the log scale. There is none before the first refine. Each refine folds the floor into the scale and opacity, refines, and takes it again from the new positions, up to 90% of the run. From then on the last floor stays folded in. Folding and taking it again compounds the floor, as in Brush. The exported files and checkpoints have it folded in: plain splats that draw the same. The refine log prints the floor's quantiles and how many splats it widens by 10% or more, or thins to half their opacity.

**Home, 85 held-out photos** (Brush 0.3.0, the brew that trained home's export, uses an older recipe than the one ported):

| Run | Held out | SSIM | Time |
|---|---|---|---|
| Brush 0.3.0: base colour / its SH | 17.82 / 18.89 dB | | 2 h |
| 3DGS-MCMC from points (0056), base colour | 18.72 dB | | 33 min |
| Brush's recipe (0063), base colour | 19.05 dB | 0.595 | 56 min |
| Brush's recipe (0063) + `--sh-degree 3`: SH drawn / baked into the file | 19.26 / 17.35 dB | 0.607 / 0.549 | 103 min |
| Brush's recipe (0065, Adam-mini) + SH, drawn at step 20,000 | 19.31 dB (0063 there: 19.18) | 0.607 | stopped at ~21,000 |
| Brush's recipe (0067, + 3D filter) + SH: drawn / baked | 19.42 / 17.33 dB | 0.610 / 0.550 | 98 min |

The 3D filter is about neutral on home. Baking into base colour, which is what sandtable draws, costs our run 2.1 dB and Brush's 1.1 dB.

**The bake repair** (0068, `--bake-repair N`, with `--sh-degree`). After the bake the SH is dropped and training goes on for N steps with only the base colour and the opacity moving (position, scale and rotation frozen, no noise, no refine), so the base colour fits the photos instead of being an average over cameras. The log scores it as `repair` beside `after` and `baked`. On the fixture with view-dependent light (`photo_scene.py OUT sh up`), 500 steps win back 0.17 dB of a 1.65 dB bake loss.

**The splat-count reduction** (0075, `--lod-levels N` or `--lod-splats N`, `train_lod.odin`, `cpu/lod.odin`). After training, each level writes the splats as they are to `OUT_lodK.ply` (not baked) and scores every splat as Brush does after PUP 3D-GS: one forward and backward per training photo with plain L1 and a black background, no Adam; per splat the gradient J of position and log scale (6 floats), H = Σ J Jᵀ over the photos, the score log det H by Cholesky. A splat that no photo pins in all six directions scores -inf and goes first. The highest scores are kept: `--lod-keep` of them (Brush's 50%) or `--lod-splats` exactly. Then `--lod-refine-steps` of training repair the cut, as a new Brush trainer would: Adam's moments, its step and the position's schedule start again, the box comes from the kept, the refine runs every 200 steps to 95% of the level with growth, opacity decay and the 3D filter off. `--lod-splats` holds the count through the repair; Brush's oversized splits may add splats up to `--max-splats`. The SH bake and `--bake-repair` then run on the last level, and `OUT` is that level. The log prints the score's quantiles, how many scored -inf, and how much of the cut `--keep`'s score (opacity times footprint) would have shared; `--lod-score footprint` cuts by that score instead, for an A/B at the same count. H takes 96 bytes a splat on the GPU, while scoring only.

On the photo fixture (`photo_scene.py OUT brush`, 13 training photos, 2 held out, 3,000 steps, cap 20,000, about 9,000 splats at the end), cut to 2,500 and repaired for 1,000 steps, the two scores trade places. Straight after the cut Brush's score is ahead, and after the repair `--keep`'s is. The two cuts share 36% of their splats. Two held-out photos are a small sample, and the fixture's round splats are not a capture's, so this shows the pipeline works and decides nothing for home. The exported files judged again score within 0.11 dB of the log.

| Cut to 2,500 by | full | cut | repaired | judged from the file |
|---|---|---|---|---|
| sensitivity (Brush's) | 27.11 dB | 19.11 dB (−8.00) | 25.74 dB (−1.37) | 25.67 dB |
| footprint (`--keep`'s) | 27.21 dB | 18.35 dB (−8.86) | 26.25 dB (−0.96) | 26.14 dB |

Scoring takes one step a training photo without Adam: 6 s for 13 photos on lavapipe. With `--sh-degree 1`, two levels at 50% and a bake repair also run end to end on the SH fixture.

On the photo fixture (`tools/photo_scene.py`, 16 photos at 480 x 270, 1,500 steps, cap 6,000) the recipe scores 25.49 dB with the 3D filter and 25.63 without. The fixture's splats are round and nothing there aliases. The exported file judged again scores 25.51 dB.

The tile pair capacity is 6 a splat of the cap. Home's photos want about 3, but the fixture's small photos want about 14, so below a cap of 6,000 its steps clip (the run ends with a warning) and score about 9 dB lower.

## Checks

`--check [GROUPS]` runs GPU stages beside their CPU references, prints one line per check (every detail when one fails, or with `--verbose`), and exits 1 if any failed. Every check, and every test in `cpu/`, was shown to fail once with its code broken on purpose. The breaks tried are listed in each patch's commit and in the README before 0067 (`git show 0c2f5a2:README.md`).

| Group | Compares |
|---|---|
| `step` (default) | a whole training step against `cpu.train_step`, orbit, inside and game views, timed per pass; Brush's refine record |
| `fit` (default) | the loss, Adam (with MCMC's and Brush's terms, the frozen mask, the live count, the exposure) against the CPU's; a 30-step fit whose loss must fall |
| `sh` (default) | SH colour, its gradients, Adam and Adam-mini against `cpu/sh_train.odin` |
| `floor` (default) | the projection and its backward through the 3D filter, every splat with a floor |
| `lod` | 0075: the sensitivity score over 16 views against `cpu/lod.odin`: H against an f64 sum of the same gradients, the GPU's Cholesky, the cut at half, dL/dC at L1 alone, no parameter moved |
| `trainproj` | the projection and its backward, splat by splat, four cameras |
| `train` | the blend on the viewer's tile frames |
| `tiles` | every raster variant, both binnings and their counts against `cpu.raster_reference` |
| `view` | the project pass, depth sort, cut and reproject |
| `colmap` | with `--colmap`: COLMAP's points through our cameras against where COLMAP saw them |
| `all` | all but `colmap` |

Test data that may be shared: `samples/hornedlizard.spz` and `samples/racoonfamily.spz` from [nianticlabs/spz](https://github.com/nianticlabs/spz) (MIT), `odin run tools/synth -- OUT.ply N` for a synthetic scene of any size, and `python3 tools/photo_scene.py OUT [sh [up]] [brush]` for a COLMAP model with photos (`brush`: drawn by Brush's footprint and alpha cap instead of 3DGS's 3σ and 0.99, which favour owgpu's rules before 0070 and 0071). The home capture and its photos stay off every repo.

## Code

| File | Holds |
|---|---|
| `main.odin` | flags, window, input, frame loop, readout, `--check`'s order |
| `gpu.odin`, `splats.odin`, `grid.odin` | device, limits, surface; the splat buffer; the grid |
| `project.odin`, `game.odin` | the project pass, the cut, the game camera and its reproject kernel |
| `sort.odin`, `scan.odin`, `tiles.odin`, `draw.odin` | radix sort, prefix sum, binning and the tile raster, the hardware quads |
| `train_proj.odin`, `train.odin`, `train_step.odin` | training's projection, blend and whole step on the GPU |
| `train_fit.odin`, `train_sh.odin`, `train_refine.odin` | loss and Adam; SH; Brush's refine record |
| `train_lod.odin` | Brush's sensitivity score (0075) and its check |
| `train_run.odin` | `--train`: prune and repair against renders |
| `photos.odin`, `photos_train.odin`, `colmap_check.odin` | the photos, judging, training on them and from points, the refines |
| `check.odin` | `--check`'s groups and output |
| `cpu/` | everything without a GPU, tested by `odin test cpu`: loading, packing, cameras, cut, prune, export, every CPU reference, COLMAP, MCMC and Brush's recipe |
| `spz/` | `.spz` load and export through ospz, tested by `odin test spz` |
| `tools/` | the synthetic scene and the photo fixture |
