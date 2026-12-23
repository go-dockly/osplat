# Triangles

`--recipe triangles` trains a mesh of coloured triangles instead of splats. They start soft, so that they can learn, & end opaque, so that any engine draws them as they are: no sorting, no blending, no splat renderer.

```
./osplat --colmap flights/home/recon/undistorted --from-points --recipe triangles \
         --train 30000 --export home.glb --photo-renders look/
```

| Flag | |
|---|---|
| `--export OUT.glb` | glTF, y up, a colour a vertex, unlit, both sides drawn. `OUT.ply`: the same as a mesh in COLMAP's frame, as osplat's other `.ply` |
| `--max-splats N` | the most triangles, default 3000000 |
| `--tri-samples N` | N x N samples a pixel by the end: 1, 2 (default), 4. Draw the mesh with as much anti-aliasing as it was trained with |
| `--photo-renders DIR` | the held-out photos, each beside what an engine draws |
| `--photo-sky` | no triangles where the photos show open sky, & the sky left out of the scores. Worth more here than for splats: a triangle in the sky ends opaque |
| `--photo-size`, `--photo-exposure`, `--hold-out`, `--hold-out-video`, `--all-photos` | as for splats |

Not yet: `make`, `--resume`, SH, LOD, the viewer (open the `.glb` in Blender or an engine).

## Two scores

`opaque` is what a z-buffer makes of the mesh, the number that counts. `soft` is the picture that was trained. Early in a run they are far apart; at its end they must agree, or the mesh is not what was trained.

## How it works

After Triangle Splatting+ ([Held et al. 2025](https://arxiv.org/abs/2509.25122)), with the window of [Triangle Splatting](https://arxiv.org/abs/2505.19175). Written from the papers; the authors' rasterizers are under 3DGS's non-commercial licence & none of their code is here.

| | Files |
|---|---|
| What a triangle draws & its gradients, f64 | `cpu/tri.odin` |
| The mesh: start, schedule, prune & subdivide, `.glb` & `.ply` | `cpu/tri_mesh.odin` |
| The same on the GPU, on the splats' sort, bins & loss | `train/tri.odin`, checked by `--check tri` |
| Training on photos | `train/tri_photos.odin` |

- **Window.** Opacity falls from the inscribed circle's centre to the sides as `u^σ`. σ goes from 1 to 0.0001 over the run: from a pyramid, whose slope tells the vertices where to go, to a hard triangle.
- **Opacity.** From a sixth of the run the least opacity rises, to 0.9999 at 80%. What is faint, or shows nowhere, is pruned harder each time.
- **Two photos.** A triangle only one photo sees goes: it can hang anywhere on that photo's rays.
- **Refines.** 59 in a run, but never sooner than one pass over the photos: what a refine drops as unseen, every photo must have had the chance to show. The first of them subdivide: triangles picked by how much of a pixel they ever cover, each made four, 23 % more triangles every 60th of the run. New vertices are shared.
- **Steps.** A vertex moves by a share of the size of its own triangles.

**How long.** Refines wait for a pass, so the passes count: `--train` at least 12 times the photos, better 50. 7,000 steps are 12 passes over 587 photos, 30,000 are 51.

**What differs from the paper**, & why:

| Here | There |
|---|---|
| Colour true to perspective inside a triangle, as a GPU interpolates | linear on the screen |
| Each COLMAP point starts as a triangle lying in the surface round it | a Delaunay triangulation of the points |
| `u` is held at 0.01 near the sides: `u^σ` has no bounded slope there, & a sample beside a side threw its triangle about | not |
| 2 x 2 samples at the end by default | 4 x 4 |
| Base colour only | SH of degree 3 |
| A vertex's rate is of its triangles' size | the same for all, in the scene's units |
| No loss on normals (theirs come from another network) | Metric3D's |

## How good is it

Small runs on a software GPU, opaque as an engine draws it, one run each.

| Held out, PSNR | Triangles | Splats, Brush's recipe |
|---|---|---|
| COLMAP's South Building, 128 photos, 320 px, 1,344 steps | 18.7 dB, 56 K triangles | 21.3 dB |
| 9 photos of a castle (openMVG's Sceaux), 320 px, 800 steps | 14.1 dB | 15.0 dB |

Walls, windows & roofs come out; trees & what few photos show do worst, as large loose triangles. Likely to help, in this order: more steps, the Delaunay start, a loss on normals.

A step took about as long as a splat step there. What a mesh saves is the drawing afterwards.
