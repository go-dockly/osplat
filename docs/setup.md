# Setup

- **Odin** `dev-2026-11:9a699168` plus wgpu-native **v29.0.1.1**. Any other lib release panics with "wgpu-native version mismatch".
- **wgpu-native**: the release zips have no top folder & Odin looks under `vendor/wgpu/lib/<release name>/`:
  ```
  cd "$(odin root)/vendor/wgpu/lib"
  for v in release debug; do
    curl -fLO https://github.com/gfx-rs/wgpu-native/releases/download/v29.0.1.1/wgpu-macos-aarch64-$v.zip
    unzip -oq wgpu-macos-aarch64-$v.zip -d wgpu-macos-aarch64-$v && rm wgpu-macos-aarch64-$v.zip
  done
  ```
- **GLFW**: system lib (`brew install glfw`).
- For `make`: `brew install ffmpeg colmap go` (COLMAP 4; Go only builds `collector/`, once).
- **owgpu** ([go-dockly/owgpu](https://github.com/go-dockly/owgpu)) checked out beside osplat: the device & the interface's drawing.
- **ospz & ozstd** ([algo-boyz/ospz](https://github.com/algo-boyz/ospz), [algo-boyz/ozstd](https://github.com/algo-boyz/ozstd)) checked out beside osplat, for `.spz` files. Only `spz/` uses them. They fail `-vet`, so vet with `-vet -vet-packages:main,check,cpu,gpu,render,spz,train,viewer,workflow,progress,ui,imgui_ui`.

- For [the interface](gui.md), if wanted: `ui/imgui/build.sh` once (git, python3, a C++ compiler), then build with `-define:GUI=true`.

## Linux

On Linux (CI, or a machine without a screen): build Odin at same commit (needs `llvm-18-dev`), use the `wgpu-linux-x86_64-*` zips, build stb with `bash build_stb.sh` in `vendor/stb/src`, run under `Xvfb` with Mesa's lavapipe. lavapipe is ok for checks but useless for timing.

## Build

```
odin build . -out:osplat -o:speed      # -define:WGPU_DEBUG=true reports validation errors
./osplat --help                        # every flag
```

Tests & checks: [development.md](development.md).
