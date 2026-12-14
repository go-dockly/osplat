# splatview: the wgpu viewer prototype

A standalone Gaussian-splat viewer on WebGPU (`vendor:wgpu`, Metal on macOS), built to measure whether sandtable should move off raylib / OpenGL. It shares no code with sandtable: the projection is ported from sandtable's `app/splat.odin`, and the cameras copy sandtable's controls and conventions so both programs can be pointed at the same view.

Status: **steps 1-5 of 7, and a compute tile rasteriser**: window, device, frame loop, orbit camera, frame-time readout; a `.ply` streamed, converted, packed and uploaded; the project pass, checked against a CPU port of sandtable's vertex shader; a GPU radix sort, checked entry for entry against a CPU one; the soft splat draw by a compute tile rasteriser (the default) or by the hardware (`--draw gaussians`, soft and crisp), the tiles checked against a CPU reference image; GPU time per pass.

Why the tile rasteriser (M4 Pro, 8.54 M splats, 1280 x 720, orbit view): projecting and culling takes 2.9 ms and the depth sort 4.9 ms, but drawing the 8.53 M visible splats as hardware quads takes about 69 ms of frame time, about 8 ns a splat at any window size (it got slower at 320 x 180), about what sandtable's OpenGL draw costs per splat. The hardware draw cannot reach 16.7 ms at this count in either API. The tile rasteriser blends per 16 x 16 tile in compute, front to back, and stops when a tile is opaque. Its backward pass, for training, comes later.

## Setup

Needs Odin from master on or after 13 Dec 2026 (`odin version` → `dev-2026-12:…`): its `vendor:wgpu` binds wgpu-native **v29.0.1.1**, and the linked library must be that exact release or `wgpu.CreateInstance` panics at start-up with "wgpu-native version mismatch".

The wgpu-native release zip has no top folder; Odin looks for it under `vendor/wgpu/lib/<release name>/`:

```
cd "$(odin root)/vendor/wgpu/lib"
for v in release debug; do
  curl -fLO https://github.com/gfx-rs/wgpu-native/releases/download/v29.0.1.1/wgpu-macos-aarch64-$v.zip
  unzip -oq wgpu-macos-aarch64-$v.zip -d wgpu-macos-aarch64-$v && rm wgpu-macos-aarch64-$v.zip
done
ls */lib/libwgpu_native.a
```

The debug build (`-define:WGPU_DEBUG=true`) is the one that reports validation errors in full; use it while developing, the release build for measuring. GLFW is the system library: `brew install glfw` if linking fails.

## Run

From this folder:

```
odin run . -out:splatview -define:WGPU_DEBUG=true -- cloud.ply      # develop
odin run . -out:splatview -o:speed -- --seconds 20 cloud.ply         # measure
```

Without a file it shows the grid alone.

`-out:splatview` names the program; without it Odin would call it after the folder, `owgpu`.

| Flag | Does |
|------|------|
| `--size WxH` | window size in points, default 1280x720 |
| `--vsync` | cap at the display's refresh. Default is uncapped (Immediate, else Mailbox), so frame times measure the renderer |
| `--hidpi` | render at Retina resolution. Default is one pixel per point, as raylib does without `FLAG_WINDOW_HIGHDPI`: a 1280 x 720 window is 1280 x 720 pixels in both programs, scaled up by the compositor. The surface is configured at the window's size in points; GLFW's Retina hint does nothing for a Metal surface |
| `--seconds S` | quit after S seconds and print the summary |
| `--draw MODE` | `tiles` (default: the compute tile rasteriser), `gaussians` (hardware quads), `points` (one point per splat, all of them) or `none` (project only): comparing frame times between modes measures each |
| `--crisp` | start in sandtable's crisp mode |
| `--no-sort` | skip the sort: soft splats blend in the wrong order, but its cost shows by difference |
| `--check` | before the first frame, compare the project pass with the CPU reference for three cameras (see *Project pass*) |

| Key / mouse | Does |
|-------------|------|
| left drag | orbit (0.005 rad per pixel, as sandtable) |
| wheel | zoom 10% per notch, vertical only (as sandtable) |
| `R` | reset the camera |
| `G` | grid and axes on / off (off at start when a cloud is loaded) |
| `P` | next draw mode: tiles, Gaussians, points, none |
| `C` | soft / crisp |
| `Esc`, `Q` | quit |

## Loading

```
load: 8540000 splats in the file, 62 properties (248 bytes each), … kept; dropped … transparent, … not finite; … s (… MB/s)
bounds: centre […], extent … m (2nd-98th percentile, RUB)
upload: 260 MiB in … ms
```

The file is a binary little-endian 3DGS `.ply` with one `vertex` element. The header says where each field is; any order works, and properties the viewer does not use (`nx ny nz`, `f_rest_*`, anything else of a known size) are skipped. A list property, another element with records before the vertices, ASCII or big-endian files, or a used field that is not `float` are refused with the reason. The file is read in chunks of 64 Ki records and converted as it goes, so the 2 GB capture never sits in memory beside its packed form.

Conversion happens once, here, so no shader sees a stored value:

| Stored | Becomes |
|--------|---------|
| `x y z`, RDF metres | RUB metres: (x, -y, -z), as sandtable flips on load |
| `rot_0..3`, w x y z, any length | unit quaternion (w, x, -y, -z): the same 180 degree turn about x applied to the orientation; stored x y z w as f16 |
| `scale_0..2`, log | exp(clamp(s, -12, 8)) metres, f16 |
| `f_dc_0..2` | 0.5 + 0.28209479 × f_dc, clamped, u8 |
| `opacity`, logit | sigmoid, u8; splats under 1/255 are dropped, as in sandtable |

A record with NaN or infinity in a used field is dropped and counted. Each splat is 32 bytes (`cpu.Packed_Splat`, the WGSL `Splat` in `splats.odin`): position 3 × f32, colour and opacity 4 × u8, rotation 4 × f16, scale 3 × f16 and 2 bytes of padding. The upload goes in 64 MiB pieces.

The camera frames the cloud as sandtable's `frame_camera` does, on the 2nd to 98th percentile of every 8th splat.

## Project pass

One compute thread per splat (`project.odin`) does what sandtable's vertex shader does per instance in `app/splat.odin`: covariance from the quaternion and scales, into view space, through the Jacobian of the perspective or orthographic projection at the centre, plus 0.3 px² on the diagonal; conic, and a radius of 3 σ clamped to 0.5–1024 px. It then culls what sandtable's GPU would throw away later, before any vertex work:

| Cull | Why it matches sandtable |
|------|--------------------------|
| behind the camera (z ≥ -1e-4 or clip w ≤ 0) | the vertex shader's own test |
| depth outside near..far | every vertex of a quad has the centre's depth, so the clipper drops the whole quad |
| the quad's pixel square misses the target | nothing of it would be rasterised |

The survivors are appended through an atomic counter to compact arrays: `projected` (centre in NDC, conic, radius, colour, depth: 32 bytes, `cpu.Projected`), `keys` (back to front: the inverted IEEE bits of the view depth, `cpu.depth_key`) and `values` (the slot, which the sort will permute).

`cpu/project.odin` is the same code on the CPU, line for line from sandtable's GLSL. `--check` runs the pass for three cameras (the framed orbit view, one from inside the cloud for the near and behind culls, an orthographic one from above), reads back the count and the first 65,536 results, and compares them with the CPU:

```
check orbit    visible gpu 1000000 cpu 1000000 (+0)  |  65536 compared: ndc 6.0e-08  depth 1.2e-07  radius 1.4e-04  conic 6.9e-07 …  |  ok
```

Changing the 0.3 px² filter to 0.31 in the shader alone is enough to print `MISMATCH` for all three.

## Sort

`sort.odin` sorts the project pass's (key, slot) pairs back to front every frame before the Gaussian draw. The keys are 16 bits (`cpu.depth_key`): view depth between the near and far planes on a log scale, so one step is 0.014% of the depth (1.4 mm at 10 m) and no min / max pass is needed. The sort is least significant digit first, 4 bits a pass, four passes, stable, with no subgroup operations and no 64-bit atomics, which WebGPU does not guarantee. Each pass, over blocks of 4096 keys, 16 consecutive per thread:

| Kernel | Does |
|--------|------|
| `histogram` | counts each block's keys per digit into `hist[digit * blocks + block]` |
| `scan_block`, `scan_add` | exclusive prefix sum over `hist`, 512 a workgroup, in levels (8.5 M keys: 33 k entries, two levels) |
| `scatter` | each thread counts its keys per digit into a 16 x 256 table in workgroup memory; one digit-major exclusive scan of the table gives every thread the block-local position of its first key of each digit; walking its keys in order keeps the sort stable. About 20 barriers per 4096 keys |

The number of pairs is read on the GPU from the draw arguments, so the kernels are dispatched for the most there can be; in `scatter`, blocks past the count leave before any barrier (the tile pairs' capacity is about 2.4 times what the orbit view uses, and those blocks cost as much as full ones otherwise). A stable LSD radix sort has exactly one right answer, so `--check` compares the GPU's result with `cpu.radix_sort_pairs` entry for entry, for the orbit camera (every splat visible) and the inside one (a fraction, so blocks past the count are exercised):

```
check sort     200000 pairs  |  0 differ from the CPU's stable radix sort  |  keys ascending (back to front): true  |  ok
```

Walking each thread's keys backwards (which breaks only stability) or reading the histogram one bit off makes both report `MISMATCH`.

The first version used 8-bit digits, 32-bit float keys, and sorted each 256-key block with eight one-bit splits: 64 barriers per 256 keys and a histogram of 8.5 M entries. It took 28.5 ms for 8.53 M pairs on the M4 Pro. The start-up line says whether the adapter offers subgroups (Apple's SIMD-group operations), the next lever if the sort needs to be faster still.

## Tile rasteriser

`tiles.odin`, after Brush's approach, every frame after the project pass and the depth sort (far to near):

| Kernel | Does |
|--------|------|
| `count_tiles` | each splat, in depth order: how many 16 x 16 tiles its box of kept pixels touches (`cpu.splat_extent`, `cpu.tile_rect`) |
| scan | prefix sum of the counts: where each splat's pairs start; `finish_count` puts the total, clamped to the capacity, where the sort reads its count |
| `emit` | one (tile, slot) pair per tile touched, in depth order |
| sort | the pairs by tile only, stably, so each tile's list stays far to near: the same radix sort on as few bits as the tile grid needs (12 at 1280 x 720, three passes) |
| `find_ranges` | where each tile's list starts and ends |
| `raster` | one 16 x 16 workgroup per tile walks its list near to far in batches of 256 splats held in workgroup memory, blends front to back with transmittance (sandtable's soft fragment: power ≤ 0, alpha ≥ 1/255), stops once every pixel is opaque (T < 1e-4). Each batch is split into sixteen ordered lists, one per 4 x 4 sub-tile, of the entries whose box touches it (a prefix sum over the batch of sixteen packed counters), and a thread walks only its own sub-tile's list |

**The box of kept pixels** (`cpu.splat_extent`). sandtable's quad is a square of 3 σ of the longest axis. The pixels the soft draw keeps are fewer: those where alpha = opacity · exp(power) ≥ 1/255, an ellipse whose box has half-extents m·sqrt(Σ00) and m·sqrt(Σ11) with m² = 2 ln(255 · opacity), Σ the 2D covariance. An elongated splat gets a thin box, a faint one a small box, one under 1/255 none. Binning and the raster use the box; the image cannot change, because every pixel outside it is discarded by the fragment rule anyway, and a test checks that no kept pixel falls outside it for 3000 random splats.

Binning, the tile sort and the raster are compute passes of their own, timed separately.

The image is a storage texture that a full-screen triangle copies to the surface. The pair buffers hold 4 pairs per projected splat; in the orbit view splats touch about 2 tiles each, close up about 18. An overflow is counted, shown in `--check` and the title, and never written past the end.

`cpu.raster_reference` is the same soft draw with no tiles: far to near over every quad, as the hardware does it. `--check` renders the orbit and inside views both ways and compares the images:

```
check tiles    200000 splats, 387010 pairs (1.94 a splat, capacity 800000)  |  image vs CPU reference: max 1/255, mean 0.000, 0.000% of channels over 2/255  |  ok
```

Reading each batch far to near instead of near to far, or walking a neighbouring sub-tile's list instead of a thread's own, makes both report `MISMATCH`. An earlier version of the list-building scan, using arrays in function memory, gave a different wrong image on each run; `--check` is what caught it. The tiles blend in floats and round once; the hardware blends into the 8-bit target splat by splat, so the two differ slightly in smooth gradients.

## Draw

`draw.odin`: one quad per visible splat, a 4-vertex strip, by `drawIndirect` on the arguments the project pass counted into, so the CPU never learns the visible count. Instance i reads `projected[values[i]]`, back to front once sorted. The shaders are sandtable's with the per-splat work already done:

| Mode | Fragment | State |
|------|----------|-------|
| soft | power = -½(a x² + c y²) - b x y; discard if power > 0; alpha = exp(power) × opacity, discard under 1/255; premultiplied | blend ONE, ONE_MINUS_SRC_ALPHA; no depth test or write |
| crisp | discard if power < -1.125 (1.5 σ) or opacity < 0.35; opaque | depth test LESS and write |

sandtable tests soft splats against depth so GLB objects drawn first hide them; there are none here, so the soft pipeline skips the test.

## GPU times

With timestamp queries (the M4 Pro has them) each pass is timed on the GPU: the times are resolved into one of four small buffers and read a frame or two later, so no frame waits for them. A pair whose end is not after its begin is counted as invalid and left out: on the M4 Pro the render pass's pair came back like that in over half the frames, so the draw's own GPU time may be missing or partial. `--draw none` and `--draw points` give it by difference of frame times instead. The title shows the last half second, the exit prints a line:

```
gpu: Tiles at the end, 8.53 M visible, … M tile pairs
gpu project      … timed (0 invalid)  mean … ms  p50 …  p95 …  max …
gpu sort         …
gpu bin          …
gpu tile sort    …
gpu raster       …
gpu draw         …
```

Only passes that ran in a frame are read from it, so a mode that skips a pass leaves no stale time.

## Synthetic clouds

The home capture stays private, so tests and anything shared use a generated scene in Brush's exact layout and frame: a 40 m ground with a path along x, a white house with a red door on its +z side and a pitched roof, a tree at +x +z, and three spheres above it: red towards +x, green highest (+y), blue towards +z, matching the axes. Upright, the right way round and the right colours means the frame conversion and the packing are right.

```
odin run tools/synth -o:speed -- /tmp/synth.ply 8540000    # the capture's size, 2.1 GB
odin run . -out:splatview -o:speed -- /tmp/synth.ply
```

## Start-up output

Everything the device was made with is printed, because the failure that cost a day on 12 Dec was silent:

```
adapter: Apple M4 Pro (Metal, IntegratedGPU, driver: …)
limits: maxBufferSize … MiB, maxStorageBufferBindingSize … MiB, …
features: timestamp queries yes
surface: BGRA8Unorm, present Immediate (offered [...]), 1280 x 720 px
```

- **Limits.** The device is created with every limit the adapter offers, not WebGPU's defaults (256 MiB buffers, 128 MiB storage bindings). If the storage binding limit is below the 260 MiB that 8.54 M splats need in one buffer, a warning says so.
- **Errors.** Every uncaptured wgpu error is printed (the first 10 in full) and counted; the count is in the window title and the exit summary. Device loss and wgpu-native's own warnings are printed too.
- **Surface format.** A unorm format (`BGRA8Unorm`) is chosen over `*-srgb`: splat colours are display-referred, and sandtable writes them unconverted. An sRGB surface would wash the image out; a warning says if only those are offered.

## Readout

The title shows the last half second: fps, mean and p95 frame time, framebuffer size, present mode, backend, error count. On exit one line:

```
summary: 2380 frames after 1s warm-up  mean 8.40 ms (119 fps)  p50 8.33  p95 8.91  p99 9.80  max 14.2  |  1280x720 px, Immediate, Metal  |  0 wgpu errors
```

Frame time is the wall clock between presents, and p50 / p95 / p99 use the same rounding as sandtable's `--bench`, so the numbers go into the same table. When macOS gives no surface texture (the window hidden, minimised or fully covered) or the surface has to be reconfigured, nothing is drawn and nothing is timed; the summary counts those frames as skipped and says so. Keep the window visible while measuring.

## Code

| File | Holds | Tests |
|------|-------|-------|
| `cpu/` | everything that runs without a GPU: the `.ply` header parser and streaming loader, conversion and packing, the CPU references of the project pass, the radix sort and the soft draw, the orbit camera (sandtable's controls), look-at, WebGPU projections (clip depth 0..1, x/y identical to raylib's), sandtable's clip planes, frame-time statistics | `odin test cpu` |
| `gpu.odin` | instance, adapter, limits, features, device, error callbacks, surface format and present mode | on the Mac |
| `grid.odin` | the grid and axes: one pipeline, one uniform buffer | on the Mac |
| `splats.odin` | the splat storage buffer and its upload; for now the point pipeline that draws the centres | on the Mac |
| `project.odin` | the project pass, GPU timing, `--check` | `--check` |
| `sort.odin` | the GPU radix sort and its check | `--check` |
| `scan.odin` | GPU exclusive prefix sum in levels | via the sort and tile checks |
| `tiles.odin` | the tile rasteriser and its check | `--check` |
| `draw.odin` | the hardware Gaussian draw, soft and crisp, and the depth target | on the Mac |
| `tools/synth/` | the synthetic scene generator | |
| `main.odin` | flags, window, input, frame loop, readout | on the Mac |

```
odin test cpu   # 27: the box of kept pixels holds every pixel the soft draw keeps (3000 random splats) and is tighter than the quad for most; tile rectangles cover every quad pixel (on borders, off the target), the reference rasteriser (one splat, order, far-to-near equal to front-to-back); radix sort equal to a stable comparison sort (random keys, many duplicates, 16 and 24 bits), depth keys back to front; projection of a round splat (3σ, conic) and an elongated one turned, orthographic size, the four culls, radius clamps, depth keys; header in Brush's order and in any other with extras, 12 refused headers, values through conversion, the frame change against covariances, a 200 k file across chunk boundaries with drops and a truncated copy; look-at, orbit round trip and controls, sandtable's framing and clip planes, perspective and ortho depth 0..1, quantiles as sandtable's bench
```
