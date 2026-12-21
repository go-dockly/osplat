Here’s a practical plan to re-run your home reconstruction with the **latest Brush** (and your new COLMAP from main) so you can fairly compare quality against the old `brush-cli 0.3.0` result.

### Context
- **Brush** (ArthurBrussee/brush) is a portable Gaussian Splatting trainer/viewer. v0.3+ introduced MCMC-style training with automatic growth, better robustness, larger-than-RAM datasets, LPIPS, etc. Your source build is newer than the brew 0.3.0 binary.
- **go-dockly/missions** (`collector`) turns DJI MP4 → selected sharp keyframes → COLMAP poses → undistorted COLMAP dataset that Brush loads directly (`recon/undistorted`).
- Your new COLMAP from main can improve pose quality (better matching/mapping options), which often matters more than the trainer itself.

---

### Recommended plan of action

**1. Isolate versions and keep the old result**
- Note the exact commit of your new Brush build (`git -C /Users/macbas/odin/brush rev-parse HEAD`).
- Keep the previous `.ply` (and any training logs/screenshots) from the brew 0.3.0 run in a clearly named folder, e.g. `results/brush-0.3.0-old/`.
- Prefer the source binary over the brew one going forward:
  ```bash
  /Users/macbas/odin/brush/target/release/brush --help
  # or brush-cli / brush-app depending on what you built
  ```

**2. Re-use or refresh the image set (missions/collector)**
- If the selected frames and contact sheet still look good, **reuse the existing selection** so the only variables are COLMAP + Brush.
- If you want a better baseline, re-run the light steps only:
  ```bash
  D=missions/home/dataset   # or whatever your path is
  ./collector select --dataset $D          # fast; check sheet.html
  # only if you change selection thresholds or add footage:
  # ./collector extract / analyze as needed
  ```
- Confirm `selected.txt` and `sheet.html` still give good coverage (overlap, no big gaps, sharp frames).

**3. Re-run COLMAP with the new main build**
- Force a clean reconstruct so the new COLMAP is used:
  ```bash
  ./collector reconstruct --dataset $D --force
  ```
- Useful flags to try (check `./collector reconstruct --help`):
  - Matcher: `sequential` + loops is usually best for drone; try `exhaustive` if the model fragments and the set is not huge.
  - Mapper: let it try global then fall back to incremental (default behaviour in collector).
- Inspect `recon/report.json` / logs:
  - % images registered
  - number of models / largest model size
  - reprojection error
- Output you care about: `recon/undistorted/` (images + `sparse/0` text model). This is what Brush expects.

**4. Train with the new Brush (side-by-side comparison)**
- Point the new binary at the undistorted dataset:
  ```bash
  # typical pattern (adjust to your binary name)
  /Users/macbas/odin/brush/target/release/brush train \
    path/to/missions/home/dataset/recon/undistorted \
    --with-viewer \
    --total-steps 30000 \
    --export-every 5000 \
    --export-path results/brush-latest/
  ```
- Useful knobs (check `--help` on your build):
  - `--max-splats` (cap for home-scale scenes)
  - `--total-steps` (match what you used before, or go longer)
  - LPIPS / growth settings if exposed in the new CLI
  - `--max-resolution` if you want faster iteration or to match old runs
- Run at least one training with **identical settings** to the old run (same steps, same max-splats, same resolution) so the comparison is clean. Then optionally run a second “best effort” with newer defaults.

**5. Align / crop for fair viewing (optional but recommended)**
- If you used collector’s alignment before:
  ```bash
  ./collector align-ply \
    --in results/brush-latest/export_30000.ply \
    --sim3 missions/home/dataset/recon/aligned.sim3 \
    --radius auto --max-size 2 --min-opacity 0.05
  ```
- Do the same to the old ply so both sit in the same coordinate frame and background floaters are treated equally.

**6. Compare the models**
- Load both `.ply` files in the latest Brush viewer (or any splat viewer you prefer).
- Check:
  - Geometry fidelity on the house (edges, roof, windows, thin structures)
  - Texture / colour fidelity and view-dependent effects
  - Floaters, holes, sky/background behaviour
  - Training metrics if you logged them (PSNR/SSIM/LPIPS on held-out views)
- Keep notes + a few matched camera views (same pose if possible) as screenshots.

**7. Optional improvements if quality is still limited**
- Denser extraction on fast/turning segments (`--interval 250ms`).
- Add ground-level / orbital footage and re-select.
- Try exhaustive matching or different COLMAP feature settings if registration is weak.
- Train longer or raise max-splats once the poses are solid.
- Mask sky / moving objects if present.

---

### Minimal “just compare trainers” path
If you want the smallest change set:

1. Keep the existing `recon/undistorted` from the previous COLMAP run.
2. Train only with the new Brush binary on that same folder, matching step count / max-splats.
3. Compare the two `.ply` files.

Once that baseline is done, re-run COLMAP with the new binary and train again — that isolates whether pose improvements or the new MCMC-style training helped more.

If you share the exact commands you used previously (or the layout of your `missions/home` folder), the plan can be turned into a concrete script with your paths filled in.