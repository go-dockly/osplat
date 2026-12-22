# Comparing trainers fairly

This is about judging the trainers. To make a model with Brush & repair it in osplat: [workflow.md, route B](workflow.md#route-b-brush-trains-osplat-repairs).

osplat & Brush (or anything else) on the same capture, so that only the trainer differs.

1. **The same photos & cameras**: one `recon/undistorted` for both. COLMAP run again gives other poses in another frame; compare two COLMAP runs with one trainer, or two trainers on one COLMAP run, not both at once.
2. **The same photos held out.** osplat holds out every 8th by name. Brush trains on all of them unless told:
   ```
   D=$PWD/../commandos_missions/missions/home/recon/undistorted
   brush $D --total-train-iters 30000 --eval-split-every 8 --export-path "$PWD/brush/" --with-viewer
   ./osplat --colmap $D --from-points --sh-degree 3 --train 30000 --export osplat.ply
   ```
   (Brush has no `train` subcommand & no `--total-steps`. `--export-path` is relative to the dataset's parent unless absolute.)
3. **One judge**: osplat scores any 3DGS `.ply` on the held-out photos, with its SH.
   ```
   ./osplat --colmap $D --train 0 --photo-sh brush/export_30000.ply
   ./osplat --colmap $D --train 0 --photo-sh osplat.ply
   ```
4. **The same eyes**: look at both in one viewer. osplat draws a file's SH; `H` switches it off to compare.

A splat trained on `recon/undistorted` is upright & in metres already: never align it again. For the final file train on every photo (`--all-photos`); its score then means nothing.
