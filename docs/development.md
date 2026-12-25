# Development

## Build, vet, test

```
odin build . -out:osplat -o:speed                                   # -define:WGPU_DEBUG=true reports validation errors
odin check . -vet -vet-packages:main,check,collector,cpu,gpu,render,spz,train,viewer,workflow,progress,ui,imgui_ui  # vet; -define:GUI=true too
for p in cpu spz collector workflow progress ui; do odin test $p; done                # no GPU
tools/run.sh ./osplat                                               # the photo paths on generated fixtures (needs numpy, Pillow)
```

## Layout

Each folder is one Odin package; a package imports only the ones below it in this list.

| Package | Holds |
|---|---|
| `.` (main) | the program: `main.odin` runs the stages in order; `options.odin` (flags and which go together), `load.odin`, `training.odin`, `checks.odin` |
| `viewer/` | the window: input, the frame, the loop, the cut drawn with the mouse, the run's summary; its `Options` & `Scene` are embedded in the program's |
| `ui/imgui/` | [the interface](gui.md) in Dear ImGui, & its bindings; only compiled with `-define:GUI=true` |
| `ui/` | what the interface shows & may be asked, without a toolkit |
| `workflow/` | `osplat make`: the steps from a video, each its own process; a process run beside a window |
| `collector/` | `osplat collector`, `make`'s step 1: videos to frames, COLMAP's cameras, up & metres ([collector](collector.md)) |
| `train/` | training on the GPU: blend, projection, step, loss & Adam, SH, Brush's refine, repair, photos, the sensitivity score, export |
| `render/` | the viewer's passes: splats, mesh, grid, draw, project, sort, scan, tiles, the game camera's target, the GPU timer |
| `../owgpu/` | `gpu/`: the device & surface, and the buffer helpers every pass uses; `draw/mesh.odin`: the interface's triangles over the frame |
| `progress/` | the lines that say how far a run is |
| `check/` | `--check`'s output: detail lines, headlines, the summary |
| `spz/` | `.spz` load and export through ospz; `--export` & `X`: a cut's records copied to `.ply` or `.spz` |
| `cpu/` | the f64 references every GPU stage is checked against, and everything that needs no GPU (loading, cameras, cuts, recipes); its tests |

Beside the packages: `tools/` makes what CI tests the photo paths on (`photo_scene.py`: a ground & box scene, its photos & COLMAP model; `synth/`: a ground, house & tree `.ply` of any size; `run.sh`: runs and judges them) & holds `corrected_cameras.py` ([triangles](triangles.md)), and `.github/` holds CI.

## CI

Every push runs three jobs on Linux with lavapipe under Xvfb (`.github/workflows/ci.yml`; the toolchain as in Setup, in `.github/actions/setup`): build, vet & the CPU tests; `--check all` on `assets/lizard.spz` (about 7 minutes); and `tools/run.sh`: `--check colmap` on a clean model & one with a photo posed 3° off, judging on held-out photos (with SH, & the bake), training a capture with a cut & exposure, both recipes from COLMAP's points (SH, refine, 3D filter, LOD cut, bake repair), a run killed at a save & resumed against an unbroken one, a capture's SH through training & back, a capture with floaters trained on by MCMC & cleaned, the default cap on a small device, `osplat make` from a prepared flight to splat & mesh, killed in either & run again, and `--check all` on a 200 K synthetic scene.

## Checks

`--check [GROUPS]` runs GPU stages beside their CPU references, prints one line per check (every detail when one fails, or with `--verbose`) & exits 1 if any failed. Every check & every test in `cpu/`, was shown to fail once with its code broken on purpose. The breaks tried are listed in each patch's commit & in the README before 0067 (`git show 0c2f5a2:README.md`).

| Group | Compares |
|---|---|
| `step` (default) | a whole training step against `cpu.train_step`, orbit, inside & game views, timed per pass; Brush's refine record; the camera's gradient |
| `fit` (default) | the loss, Adam (with MCMC's & Brush's terms, the frozen mask, the live count, the exposure) against the CPU's; a 30-step fit whose loss must fall |
| `sh` (default) | SH colour, its gradients, Adam & Adam-mini against `cpu/sh_train.odin` |
| `floor` (default) | the projection & its backward through the 3D filter, every splat with a floor |
| `lod` | the sensitivity score over 16 views against `cpu/lod.odin`: H against an f64 sum of the same gradients, the GPU's Cholesky, the cut at half, dL/dC at L1 alone, no parameter moved |
| `tri` | triangles (`--recipe triangles`): the picture, soft & opaque, each one's weight, every vertex's gradient, Adam |
| `trainproj` | the projection & its backward, splat by splat, four cameras |
| `train` | the blend on the viewer's tile frames |
| `tiles` | every raster variant, both binnings & their counts against `cpu.raster_reference` |
| `view` | the project pass, depth sort, cut & reproject |
| `colmap` | with `--colmap`: COLMAP's points through our cameras against where COLMAP saw them |
| `all` | all but `colmap` |
