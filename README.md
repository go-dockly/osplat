# splatview: the wgpu viewer prototype

A standalone Gaussian-splat viewer on WebGPU (`vendor:wgpu`, Metal on macOS), built to measure whether sandtable should move off raylib / OpenGL. It shares no code with sandtable: the projection is ported from sandtable's `app/splat.odin`, and the cameras copy sandtable's controls and conventions so both programs can be pointed at the same view.

Status: **steps 1-5 of 7**: window, device, frame loop, orbit camera, frame-time readout; a `.ply` streamed, converted, packed and uploaded; the project pass, checked against a CPU port of sandtable's vertex shader; a GPU radix sort, checked entry for entry against a CPU one; the Gaussian draw (soft and crisp) by drawIndirect; GPU time per pass.

What the measurements so far say (M4 Pro, 8.54 M splats, 1280 x 720, orbit view): projecting and culling takes 2.9 ms, but drawing the 8.53 M visible splats as quads takes about 69 ms of frame time, about 8 ns a splat at any window size (it got slower at 320 x 180), about what sandtable's OpenGL draw costs per splat. The hardware draw cannot reach 16.7 ms at this count in either API. The next steps replace it with a compute tile rasteriser (binning, then per-tile front-to-back blending), and later its backward pass for training.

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
| `--draw MODE` | `gaussians` (default), `points` (one point per splat, all of them) or `none` (project only): comparing frame times between modes measures the draw |
| `--crisp` | start in sandtable's crisp mode |
| `--no-sort` | skip the sort: soft splats blend in the wrong order, but its cost shows by difference |
| `--check` | before the first frame, compare the project pass with the CPU reference for three cameras (see *Project pass*) |

| Key / mouse | Does |
|-------------|------|
| left drag | orbit (0.005 rad per pixel, as sandtable) |
| wheel | zoom 10% per notch, vertical only (as sandtable) |
| `R` | reset the camera |
| `G` | grid and axes on / off |
| `P` | next draw mode: Gaussians, points, none |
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

`sort.odin` sorts the project pass's (key, slot) pairs back to front every frame before the Gaussian draw: least significant digit first, 8 bits a pass, four passes for 32-bit keys, stable. No subgroup operations and no 64-bit atomics, which WebGPU does not guarantee. Each pass, over blocks of 256 keys:

| Kernel | Does |
|--------|------|
| `histogram` | counts each block's keys per digit into `hist[digit * blocks + block]` |
| `scan_block`, `scan_add` | exclusive prefix sum over `hist`, 512 a workgroup, in levels (8.5 M entries: three) |
| `scatter` | sorts the block by digit with eight stable one-bit splits in workgroup memory, writes each key to its digit's start plus its rank |

The number of pairs is read on the GPU from the draw arguments, so the kernels run for the most there can be and blocks past the count do nothing. A stable LSD radix sort has exactly one right answer, so `--check` compares the GPU's result with `cpu.radix_sort_pairs` entry for entry, for the orbit camera (every splat visible) and the inside one (a fraction, so blocks past the count are exercised):

```
check sort     200000 pairs  |  0 differ from the CPU's stable radix sort  |  keys ascending (back to front): true  |  ok
```

Reading the histogram one bit off makes both report `MISMATCH`. The first version favours being checkably right over speed: one key per thread and 64 barriers a block in `scatter`. If it is slow on the Mac, the usual fixes are more keys per thread and fewer bits of key (the hand-over's 16-bit quantised depth would halve the passes).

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
gpu: project 760 timed (0 invalid)  mean … ms  p50 …  p95 …  max …  |  draw Gaussians at the end: … timed (… invalid)  mean … ms …  |  … M visible at the end
```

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
| `cpu/` | everything that runs without a GPU: the `.ply` header parser and streaming loader, conversion and packing, the CPU references of the project pass and the radix sort, the orbit camera (sandtable's controls), look-at, WebGPU projections (clip depth 0..1, x/y identical to raylib's), sandtable's clip planes, frame-time statistics | `odin test cpu` |
| `gpu.odin` | instance, adapter, limits, features, device, error callbacks, surface format and present mode | on the Mac |
| `grid.odin` | the grid and axes: one pipeline, one uniform buffer | on the Mac |
| `splats.odin` | the splat storage buffer and its upload; for now the point pipeline that draws the centres | on the Mac |
| `project.odin` | the project pass, GPU timing, `--check` | `--check` |
| `sort.odin` | the GPU radix sort and its check | `--check` |
| `draw.odin` | the Gaussian draw, soft and crisp, and the depth target | on the Mac |
| `tools/synth/` | the synthetic scene generator | |
| `main.odin` | flags, window, input, frame loop, readout | on the Mac |

```
odin test cpu   # 23: radix sort equal to a stable comparison sort (random keys, many duplicates, 16 and 24 bits), depth keys back to front; projection of a round splat (3σ, conic) and an elongated one turned, orthographic size, the four culls, radius clamps, depth keys; header in Brush's order and in any other with extras, 12 refused headers, values through conversion, the frame change against covariances, a 200 k file across chunk boundaries with drops and a truncated copy; look-at, orbit round trip and controls, sandtable's framing and clip planes, perspective and ortho depth 0..1, quantiles as sandtable's bench
```
