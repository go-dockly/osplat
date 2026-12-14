# splatview: the wgpu viewer prototype

A standalone Gaussian-splat viewer on WebGPU (`vendor:wgpu`, Metal on macOS), built to measure whether sandtable should move off raylib / OpenGL. It shares no code with sandtable: the projection is ported from sandtable's `app/splat.odin`, and the cameras copy sandtable's controls and conventions so both programs can be pointed at the same view.

Status: **step 2 of 7**: window, device, frame loop, orbit camera, frame-time readout; a `.ply` streamed, converted, packed into 32 bytes a splat and uploaded to one storage buffer. Splats are drawn as one-pixel points at their centres in their DC colour; Gaussians come with the project and draw passes (steps 3-5).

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

| Key / mouse | Does |
|-------------|------|
| left drag | orbit (0.005 rad per pixel, as sandtable) |
| wheel | zoom 10% per notch, vertical only (as sandtable) |
| `R` | reset the camera |
| `G` | grid and axes on / off |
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

Frame time is the wall clock between frame starts, and p50 / p95 / p99 use the same rounding as sandtable's `--bench`, so the numbers go into the same table.

## Code

| File | Holds | Tests |
|------|-------|-------|
| `cpu/` | everything that runs without a GPU: the `.ply` header parser and streaming loader, conversion and packing, the orbit camera (sandtable's controls), look-at, WebGPU projections (clip depth 0..1, x/y identical to raylib's), sandtable's clip planes, frame-time statistics | `odin test cpu` |
| `gpu.odin` | instance, adapter, limits, features, device, error callbacks, surface format and present mode | on the Mac |
| `grid.odin` | the grid and axes: one pipeline, one uniform buffer | on the Mac |
| `splats.odin` | the splat storage buffer and its upload; for now the point pipeline that draws the centres | on the Mac |
| `tools/synth/` | the synthetic scene generator | |
| `main.odin` | flags, window, input, frame loop, readout | on the Mac |

```
odin test cpu   # 15: header in Brush's order and in any other with extras, 12 refused headers, values through conversion, the frame change against covariances, a 200 k file across chunk boundaries with drops and a truncated copy; look-at, orbit round trip and controls, sandtable's framing and clip planes, perspective and ortho depth 0..1, quantiles as sandtable's bench
```
