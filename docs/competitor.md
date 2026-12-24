**The training engine is surprisingly far along, but the product around it isn't.** For turning drone video into a splat on a Mac, you're a packaged app and one honest benchmark away from a credible beta. As a general Postshot replacement you're still far off, and nothing yet shows that your quality matches theirs.

## Where osplat is better
- **Drone workflow:** one command gives an upright, metric, cropped splat plus a list of what to refly. Postshot has GPS-based scaling, but only Studio subscribers get it.
- **Coverage diagnosis:** "Who shows this spot?" tells you why a wall has holes. I found no Postshot equivalent.
- **Mesh output:** you can export an opaque triangle `.glb`, though your docs put it about 3 dB below splats.
- **Cost:** Postshot's splat export starts at €26 a month, and its command line at €59.
- **Linux:** yours builds there, while Postshot has no version for it.

Mac support is no longer an advantage: Apple silicon support arrived in Postshot's 4 December release.

## Where it falls short

| Area | osplat today | Postshot |
|---|---|---|
| **Quality** | 19.26 dB on one real flight, against 18.89 for Brush 0.3.0 | No shared test exists |
| **Speed** | 103 min for 30,000 steps (M4 Pro, 10M splat cap) | 38 min on a laptop RTX 4070, capped at 3M (not like for like) |
| **Input** | `make` takes video only; training refuses mixed photo sizes (I tested this) | Photos, video, RAW, RealityScan cameras and Pix4D projects |
| **Masks** | Sky only | Can hide occluders or remove backgrounds |
| **Exposure correction** | Exists, but off in `make` and untested on a real flight | Covers exposure, white point and vignetting |
| **Editing** | Click-remove, crop, haze sliders | Lasso and rectangle selection, scene merging |
| **Output** | PLY, SPZ, GLB | Also web pages, rendered video, and Unreal and After Effects plugins |
| **Installation** | Build from source with sibling repos, COLMAP and ffmpeg; no Windows setup or CI | Installer |

Two of these matter:

- **Your recipe is a port of Brush's**, so expect roughly Brush-level quality. Postshot's Splat3 is unpublished and seems good at compact models. In one user's test it finished with 1.5M splats where LichtFeld Studio used 5M, though it trained about 15 times longer. Your flight hit the 10M cap.
- **There is no licence** in osplat, owgpu or ospz, so others can't safely use or contribute to them. Brush is Apache-2.0, and I found no licence notice for the ported code. I'm not a lawyer, but fix this before promoting the project.

## Other rivals
LichtFeld Studio already fills the "open Postshot" slot, with about 3,900 stars. However, it only runs on NVIDIA cards. Your opening is drone capture on Macs, AMD and Linux, rather than matching Postshot feature by feature.

## What's left, in order
1. **Benchmark against Postshot.** Use the same undistorted photos, cameras, held-out set, splat cap and Mac, on at least three scenes. Your `--train 0 --photo-sh` can score both. You'll need a month of Indie to export, and must remove the held-out photos before importing.
2. **Close the quality gap.** Your flight scored about 3 dB better on training photos than on held-out ones. I'd test `--photo-exposure` and `--photo-poses` on it first, then work on getting more from fewer splats.
3. **Ship it.** Add a licence and a signed Mac app with the GUI, COLMAP and ffmpeg included.
4. **Accept any capture.** Add photo folders, mixed cameras and masks.
5. **Finish the job in the app.** Add lasso selection, camera paths to video, and web export.
6. **Support Windows**, with speed that competes on NVIDIA cards.

Steps 1–3 get you a strong niche tool, and 4–6 make it a real Postshot competitor. I won't put a date on it: the repo is ten days old with 94 commits, but packaging, Windows and editing tools are a different kind of work from what's been done so far.

The benchmark comes first because it decides whether step 2 is tuning or research. Want me to write the script for it?