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

Steps 1–3 get a strong niche tool, and 4–6 make it a real Postshot competitor.
The benchmark comes first because it decides whether step 2 is tuning or research. Want me to write the script for it?

Let me recheck Postshot's current docs and changelog for this, and reread your triangle notes so the comparison is fair.

The repo has new commits since this morning, so I'll check whether they touch triangles.

Ha, not my favourite, and no, it can't. This is your clearest win.

Postshot trains only Gaussian splats, and its export page offers three formats: HTML, PLY and SPZ. That PLY holds splat data, not a mesh. Triangles, meshes and glTF don't come up anywhere in the changelog, up to the 4 December release. Jawset could be working on it privately, but nothing public says so.

**Why it matters:** your `.glb` opens in Blender or a game engine with no splat plugin and no sorting. On your own flight, your docs measure 1.78M triangles at 277 fps, against 20 fps for the 10M splats. I undersold that this morning by giving it one line.

**It isn't a finished win yet:**
- **Quality:** the flight's mesh scores 16.1 dB on held-out photos, while your splats got about 19 in earlier runs. Some loss is normal: on Mip-NeRF360, the paper's own triangles land 2 dB under 3DGS. You seem to lose about 1 dB more, though the scenes and settings differ.
- **The bottleneck:** your docs show that doubling the triangles or the steps barely helps. Most of the loss comes from turning the triangles solid, so that's the part to work on.
- **Looks:** each vertex has one fixed colour, so there are no moving reflections and an engine can't relight it. Trees and rarely photographed spots are the weakest.
- **Workflow:** it isn't in `make` yet, so users have to train splats first and then run a second command.

You also aren't the only one with triangles, since the original authors publish code with a game-engine training script. But your docs say their rasterizers are under a non-commercial licence, and that yours was written from the papers without their code. That could be a real advantage once your repo has a licence of its own.

**This changes my advice on positioning.** "Postshot killer" means fighting on their turf, whereas "drone video in, game-ready scene out" is something Postshot doesn't offer. I'd move two things up the list, right after the benchmark:
1. Add triangles to `make`, so one command produces both the splat and the `.glb`.
2. Publish a side-by-side of the same flight in Unreal or Unity: your mesh against a Postshot splat, showing frame rate and image quality.