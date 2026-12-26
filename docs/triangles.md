# Triangles

`--recipe triangles` trains a mesh of coloured triangles instead of splats. They start soft, so that they can learn, & end opaque, so that any engine draws them as they are: no sorting, no blending, no splat renderer.

`osplat make` does it by itself after the splats & writes `NAME.glb` ([the guide](workflow.md#the-mesh)): from the cleaned & cropped ones, with `--tri-copy --tri-around 1`, since the photos show the background that the crop took away. By hand:

```
./osplat flights/home/train/scene_baked.ply --colmap flights/home/recon/undistorted \
         --recipe triangles --train 15000 --export home.glb --photo-renders look/
```

They start from a trained scene of splats, here `make`'s. `--from-points` in its place starts from COLMAP's points; that is enough where nearly every photo shows the whole object, not for a flight round a house (below).

| Flag | |
|---|---|
| `--export OUT.glb` | glTF, y up, a colour a vertex, unlit, both sides drawn. `OUT.ply`: the same as a mesh in COLMAP's frame, as osplat's other `.ply` |
| `SCENE.ply` | the splats to start from, base colour only: with SH, take the baked file. The cameras must be those it was trained with: after `--photo-poses` the corrected ones, which `tools/corrected_cameras.py` puts into a copy of the model |
| `--max-splats N` | the most triangles, default 3000000; of a scene with more splats, those that cover most |
| `--tri-copy` | trained on the splats as the photos' cameras see them, not on the photos. For what shone in the sun (below) |
| `--tri-around N` | with it: N more pictures a photo, from round what it shows (below) |
| `--tri-mend IN.glb` | no training: only the holes of a finished mesh closed ([below](#and-once-more-at-the-end)) |
| `--tri-between N` | the same from between it & a neighbour; `--tri-around` does more |
| `--tri-samples N` | N x N samples a pixel by the end: 1, 2 (default), 4. Draw the mesh with as much anti-aliasing as it was trained with |
| `--photo-renders DIR` | the held-out photos, each beside what an engine draws |
| `--photo-sky` | no triangles where the photos show open sky, & the sky left out of the scores. Worth more here than for splats: a triangle in the sky ends opaque |
| `--photo-size`, `--photo-exposure`, `--hold-out`, `--hold-out-video`, `--all-photos` | as for splats |

Not yet: `--resume`, SH, LOD. `./osplat OUT.glb` shows it, as do Blender & the engines.

## Sun on a roof

A triangle has one colour. A roof that shone in some photos is white in those & brown in the rest: no triangle does for both, & it ends as shards. Splats take the shine up as view-dependent colour, & what `--bake` leaves is one colour a place. `--tri-copy` trains on that: the splats drawn from each photo's camera, in its place. Exposure needs no fitting then, & where the splats are solid they go before a sky mask, which now & then takes a white wall for sky. The scores are still against real photos.

The price is that the mesh gets no sharper than the splats. South Building with a glare painted on one wall in 11 of 112 photos, 320 px, held out without it, SSIM: that wall 0.502 from the photos, 0.561 from the splats, its windows back & no shards; the rest 0.598 & 0.552, from splats that were small & soft (100 K). Tried: the photo wherever it agrees with the splats. The shards came back (0.518).

On the flight below the roof came back with its tiles & skylights: 16.1 dB, 0.478 after 15,000 steps, better than from the photos in 30,000.

## From where nobody flew

The splats can be drawn from anywhere, so `--tri-between N` adds N cameras a photo: between it & one of its 8 nearest neighbours, up to a quarter of the flight's radius further back. What is nearer to such a camera than it went back is cut away: no photo shows it, & the splats have their fog there. The same building from 8 places further out & higher, which neither run saw, against the splats:

| | Far views | Held-out photos |
|---|---|---|
| 1,344 steps | 16.4 dB, 0.522 | 17.9 dB, 0.550 |
| 2,688 steps | 16.8 dB, 0.532 | 18.1 dB, 0.568 |
| 2,688 steps, `--tri-between 1` | 17.4 dB, 0.554 | 17.9 dB, 0.564 |
| 2,688 steps, `--tri-around 1` | 18.7 dB, 0.617 | 17.8 dB, 0.560 |
| & what a photo sees well stays at the switch to solid (*Opacity* below), mean of two runs | 18.8 dB, 0.630 | 18.2 dB, 0.582 |

`--tri-around N` turns round something each photo shows, up to 46° to either side, higher & up to twice as far off. That is where one who looks at the model stands, & where the flight's roof had holes that no photo, & no camera between two, could see.

Twice the pictures want twice the steps. It mends what the splats have right; where they have fog, only more footage helps.

## Holes

Once the mesh is solid nothing grows & hardly anything moves: what is open then stays open. With `--tri-copy` the splats know where the surface is. So at the refines from 3/4 to 5/6 of the run (`cpu/tri_fill.odin`) both are drawn in every picture trained on, with their depths, those from where nobody flew from new places. Where the splats are solid & the mesh shows the ground, or something behind in another colour, two triangles go on each cell of pixels, a little behind the splats' surface. Then each is judged by all the pictures. It stays if two photos show the surface there, it hides nothing the splats show, & the pictures that would show it come out nearer to what they should be, all together.

That last rule is what makes it safe. Without it holes closed as well, but the mesh was worse than before: haze before a wall got triangles, & a blob before one camera.

South Building had few holes, so 40 were cut into its mesh (7,683 of 73,000 triangles). The repair took back 68 % of the damage in held-out photos & 69 % in the far views. On the mesh as it was it changes nothing (18.2 dB, 0.581 both ways). The log says how much was open at each round, why triangles did not stay, & how much was not tried because the splats there are too thick for a surface.

Tried: a hole's triangles stay though later only one photo sees them (6 % of them go for that), & up to four views may each try a place, the best stays (a quarter more were put there). Neither left fewer holes: 2.3 % & 2.3 % for 2.2 % of South Building with `--tri-around 1`, seen anew from elsewhere at the end.

### And once more at the end

The triangles' sides are still soft at 5/6 of the run, & as they harden holes open again: 1.7 to 2.0 % before the filling, 2.2 to 2.3 % at the end, in three runs. So when training is over there are two more looks. Doing just the same then made it worse: of the pixels it changed 4 % had been holes, the rest was surface that the mesh did have, now under flat patches that nothing trains any more. So then

- only where one sees through to the ground,
- one photo that shows a surface there is enough, not two,
- to four views that come out better one at most may come out worse.

| South Building, 2,688 steps, `--tri-around 1` | See-through from the photos' places | From all | Held out, opaque |
|---|---|---|---|
| As trained | 0.076 % | 1.14 % | 18.78 dB, 0.6809 |
| Looked again by the old rules | | | 18.77 dB, 0.6770 |
| Only what is see-through, two photos | 0.065 % | 1.09 % | 18.78 dB, 0.6789 |
| & one photo | 0.040 % | 0.97 % | 18.79 dB, 0.6789 |
| **& hardly a view worse** | 0.046 % | 1.02 % | 18.79 dB, 0.6809 |

What stays open is mostly what no photo shows a surface at, & cells that go over an edge.

`--tri-mend IN.glb` does only this, to a mesh there is already, in minutes:

```sh
./osplat home/train/scene_baked.ply --colmap home/recon/undistorted --recipe triangles --tri-copy --tri-around 1 \
         --photo-sky --tri-mend home.glb --export home_mended.glb
```

## Two scores

`opaque` is what a z-buffer makes of the mesh, the number that counts. `soft` is the picture that was trained. Early in a run they are far apart; at its end they must agree, or the mesh is not what was trained.

With `--tri-copy` a third at the end, `inside the scene`: `opaque` where the splats are solid. Of a cropped scene the photos show much that is not to be drawn, & over all of the photo the mesh is marked down for leaving it out. This is the one in `make`'s report.

## How it works

After Triangle Splatting+ ([Held et al. 2025](https://arxiv.org/abs/2509.25122)), with the window of [Triangle Splatting](https://arxiv.org/abs/2505.19175). Written from the papers; the authors' rasterizers are under 3DGS's non-commercial licence & none of their code is here.

| | Files |
|---|---|
| What a triangle draws & its gradients, f64 | `cpu/tri.odin` |
| The mesh: start, schedule, prune & subdivide, `.glb` & `.ply` | `cpu/tri_mesh.odin` |
| The same on the GPU, on the splats' sort, bins & loss | `train/tri.odin`, checked by `--check tri` |
| Training on photos | `train/tri_photos.odin` |

- **Window.** Opacity falls from the inscribed circle's centre to the sides as `u^σ`. σ goes from 1 (0.5 from splats) to 0.0001 over the run: from a pyramid, whose slope tells the vertices where to go, to a hard triangle.
- **Opacity.** From 2/15 to 3/5 of the run each refine makes what is over half opaque more so, what is under it less, & drops what is faint. Then what is still under a half goes, unless some photo sees 0.3 of a pixel of it, & the rest turns solid by 3/4 of the run. A wall can be made of several thin layers: without that exception all of them went at once, & left a hole that nothing closed. Holes inside the walls went from 0.94 % to 0.68 % of the building in held-out photos. Tried as well: raising the faint limit to a half little by little (0.81 %), vertices that move faster again after the switch (0.83 %), both & subdividing on to nine tenths of the run (0.73 %).
- **Prune.** What takes little of every photo goes, the least first, no more than 19 % of the triangles each 4000th of 30000 steps.
- **Any colour behind.** Each step has another background. In front of black a dark drive costs nothing when it is missing.
- **Two photos.** A triangle that one photo sees well & no other goes: it can hang anywhere on that photo's rays.
- **Refines.** 59 in a run, but never sooner than one pass over the photos: what a refine drops as unseen, every photo must have had the chance to show. The first of them subdivide: triangles picked by how much of a pixel they ever cover, each made four, 23 % more triangles every 60th of the run. New vertices are shared.
- **Steps.** A vertex moves by a share of the size of its own triangles, & only in a step whose photo shows it.
- **Exposure.** `--photo-exposure` is fitted where triangles cover the picture, not where the background shows.

**How long.** Refines wait for a pass, so the passes count: `--train` at least 12 times the photos, better 50. 7,000 steps are 12 passes over 587 photos, 30,000 are 51.

**What differs from the paper**, & why:

| Here | There |
|---|---|
| Colour true to perspective inside a triangle, as a GPU interpolates | linear on the screen |
| Each splat of a trained scene, or COLMAP point, starts as a triangle lying in its surface | a Delaunay triangulation of the points |
| Each triangle turns solid or goes | the least opacity of all rises alike |
| A prune takes the least useful few | all under a threshold |
| Adam steps a vertex only in photos that show it | every vertex every step |
| `u` is held at 0.01 near the sides: `u^σ` has no bounded slope there, & a sample beside a side threw its triangle about | not |
| 2 x 2 samples at the end by default | 4 x 4 |
| Base colour only | SH of degree 3 |
| A vertex's rate is of its triangles' size | the same for all, in the scene's units |
| No loss on normals (theirs come from another network) | Metric3D's |

## Where turning solid loses, & what helped

South Building at 320 px, from 100 K splats (21.1 dB, 0.803), at most 60 K triangles: about as many a pixel as a flight has. Held-out photos, sky left out.

Along a run of 1,344 steps on the photos, before either change below, the mesh as trained & as an engine draws it:

| Step | Soft | Opaque | Triangles |
|---|---|---|---|
| 672 | 0.708 | 0.516 | 60 K |
| 784, before what is under a half goes | 0.707 | 0.544 | 52 K |
| 896, after | 0.653 | 0.615 | 38 K |
| 1,344 | 0.668 | 0.654 | 37 K |

Two things happen there. Thin layers of one wall all go at once: what a photo sees well now stays (*Opacity* above). And where a few see-through triangles made a pixel's colour together, the nearest has to bring all of it alone, while its colour could move by some 0.0006 a step: the colour rate is now x 3. With `--tri-copy`, as `make` has it, two runs each:

| | 672 steps, 6 rounds of the photos | 3,000 steps, 27 rounds |
|---|---|---|
| Neither | | 18.80 & 18.78 dB, 0.670 & 0.672 |
| Thin layers stay | 18.21 & 18.03 dB, 0.632 & 0.629 | 19.13 & 19.20 dB, 0.695 & 0.696 |
| **& colour rate x 3** | 18.55 & 18.50 dB, 0.653 & 0.651 | 19.28 & 19.17 dB, 0.700 & 0.696 |

So the rate is for a quick look: `make --steps 7000` gives a flight of 490 photos some 8 rounds. In a full run, 35, it makes no difference that can be told from chance.

**What did not help**, one run of 1,344 steps each, before the thin layers stayed: subdividing again once solid (0.679 for 0.674, with half as many triangles more), & with that a colour rate x 8 (0.675), solid from 2/5 of the run & not 3/5 (0.657), hard sides by 4/5 of it (0.643), corners that stay quick to the end (0.665). The splats are still 0.10 better than the mesh.

## How good is it

COLMAP's South Building on a software GPU, 320 px, opaque as an engine draws it, one run each. PSNR & SSIM on held-out photos, the sky left out. *Close-ups*: each photo cut in nine & two of them kept, so that a tenth of the photos shows a given place, as in a flight round a house.

| | Whole photos, 1,344 steps | Close-ups, 3,360 steps |
|---|---|---|
| From splats | 19.1 dB, 0.593, 54 K triangles | 15.8 dB, 0.331, 117 K triangles |
| From COLMAP's points | 18.5 dB, 0.561 | 14.8 dB, 0.332 |
| From COLMAP's points, before the changes below | 19.0 dB, 0.576 | 16.0 dB, 0.287 |

From splats windows, cornices & drainpipes are sharp where they were smears; PSNR, which forgives a smear, does not show it. Splats themselves are about 3 dB better. What is worst: trees, what few photos show, & here and there a loose triangle close to a camera.

The changes: steps only in photos that show a vertex, any colour behind, a gentle prune, each triangle solid or gone. They came from a flight of 490 photos whose first prune took 1.4 of 1.5 M triangles & left the drive empty.

That flight again, 1920 x 1080, 15,000 steps on an M4 Pro, 85 photos held out:

| | Opaque | Brightness fitted | Triangles | Time |
|---|---|---|---|---|
| From 3 M of its 10 M splats | 15.9 dB, 0.458 | 18.2 dB | 1.7 M | 26 min |
| From 6 M | 15.8 dB, 0.457 | 18.1 dB | 2.9 M | 31 min |
| From 3 M, 30,000 steps | 16.0 dB, 0.466 | 18.3 dB | 1.8 M | 53 min |
| From 3 M, `--tri-copy` | 16.1 dB, 0.478 | 18.3 dB | 1.7 M | 25 min |
| & `--tri-between 1`, 30,000 steps | 16.3 dB, 0.489 | 18.4 dB | 1.7 M | 53 min |
| & `--tri-around 1` | 16.2 dB, 0.487 | 18.4 dB | 1.7 M | 52 min |
| & thin layers a photo sees well stay | 16.3 dB, 0.494 | 18.5 dB | 2.2 M | 51 min |
| & holes closed, colour rate x 3 | 16.4 dB, 0.496 | 18.6 dB | 2.2 M | 59 min |
| the same in 15,000 steps, as `make` has it | 16.4 dB, 0.492 | 18.6 dB | 2.2 M | 28 min |
| *The splats themselves*, base colour, sky counted too | 16.4 dB, 0.554 | 18.9 dB | 10 M | |

Twice the triangles are better while soft (0.526 for 0.499 at step 5,000) & no better solid, twice the steps hardly: what costs most is turning solid.

A step takes about as long as a splat step. What a mesh saves is the drawing afterwards. That flight at 1280 x 720 from one camera, M4 Pro: 10 M splats 49 ms a frame (20 fps), 1.78 M triangles with 4 samples a pixel 3.6 ms (277 fps). `./osplat --mesh OUT.glb SCENE.ply` shows both ([commands](commands.md)).
