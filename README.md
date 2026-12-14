# splatview: the wgpu viewer prototype

A standalone Gaussian-splat viewer on WebGPU (`vendor:wgpu`, Metal on macOS), built to measure whether sandtable should move off raylib / OpenGL. It shares no code with `app/`: the projection is ported from `app/splat.odin`, and the cameras copy sandtable's controls and conventions so both programs can be pointed at the same view.

Status: **step 1 of 7**: window, device, frame loop, orbit camera, frame-time readout. It draws a ground grid and axes; splats come in step 2.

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

From the sandtable folder:

```
odin run viewer -out:viewer/splatview -define:WGPU_DEBUG=true                    # develop
odin run viewer -out:viewer/splatview -o:speed -- --seconds 20                   # measure
```

`-out:viewer/splatview` because Odin names the program after its folder, and a program called `viewer` can't sit beside the `viewer/` folder.

| Flag | Does |
|------|------|
| `--size WxH` | window size in points, default 1280x720 |
| `--vsync` | cap at the display's refresh. Default is uncapped (Immediate, else Mailbox), so frame times measure the renderer |
| `--hidpi` | render at Retina resolution. Default is one pixel per point, as raylib does without `FLAG_WINDOW_HIGHDPI`: a 1280 x 720 window is 1280 x 720 pixels in both programs |
| `--seconds S` | quit after S seconds and print the summary |

| Key / mouse | Does |
|-------------|------|
| left drag | orbit (0.005 rad per pixel, as sandtable) |
| wheel | zoom 10% per notch, vertical only (as sandtable) |
| `R` | reset the camera |
| `Esc`, `Q` | quit |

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
| `cpu/` | everything that runs without a GPU: the orbit camera (sandtable's controls), look-at, WebGPU projections (clip depth 0..1, x/y identical to raylib's), sandtable's clip planes, frame-time statistics | `odin test viewer/cpu` |
| `gpu.odin` | instance, adapter, limits, features, device, error callbacks, surface format and present mode | on the Mac |
| `grid.odin` | the grid and axes: one pipeline, one uniform buffer | on the Mac |
| `main.odin` | flags, window, input, frame loop, readout | on the Mac |

```
odin test viewer/cpu   # 9: look-at, orbit round trip and controls, sandtable's framing and clip planes, perspective and ortho depth 0..1, quantiles as sandtable's bench
```
