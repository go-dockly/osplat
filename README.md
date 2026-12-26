# osplat: a drone video in, a splat & a game-ready mesh out

```
./osplat make flight.mp4
```

Sharp frames from the video, COLMAP's cameras, upright & in metres, trained, floaters dropped, cropped to what the flight circled, shown; & the same place as a `.glb` of opaque triangles that any engine draws. Viewer & trainer in Odin on `vendor:wgpu`.

**First time? Read [the workflow guide](docs/workflow.md)**: how to film, run it, judge the result & fix what is hazy.

## Start

1. [Set up](docs/setup.md) Odin, wgpu-native, GLFW, owgpu, ospz & ozstd, then `brew install ffmpeg colmap`.
2. Build:
   ```
   odin build . -out:osplat -o:speed
   ```
3. Put a place's videos in one folder & run:
   ```
   ./osplat make flights/home --out home.ply
   ```

It writes `home.ply` (full colour), `home.glb` (triangles, for Blender & the engines; `--no-mesh` leaves it out), `home_baked.ply` (base colour only, for sandtable) & `home_report.md` (what to fly again), then opens the tour (`M`: the mesh). Broke off? The same command goes on from the last save.

That is osplat doing it all. To train in Brush & have osplat repair its model, add `--start BRUSH.ply`: [the two routes](docs/workflow.md#2-make).

## Look

```
./osplat --tour home.ply       # flies round by itself; also views any 3DGS .ply or .spz
./osplat --video home.mp4 home.ply   # that round as a video; your own camera path: docs/gui.md
```

`T` tour, `H` view-dependent colour on/off, `V` orbit or game cam, `Esc` quit. Left drag turns, right drag moves, the wheel zooms. [All keys & commands](docs/commands.md).

## Docs

| | |
|---|---|
| [workflow.md](docs/workflow.md) | **the guide**: film, make, judge, improve, add a video |
| [gui.md](docs/gui.md) | the interface: build it in, use it, replace its toolkit |
| [setup.md](docs/setup.md) | toolchain, macOS & Linux |
| [commands.md](docs/commands.md) | `make`'s steps, each task by hand, keys |
| [footage.md](docs/footage.md) | choosing among footage from many sources |
| [collector.md](docs/collector.md) | step 1: frames, COLMAP, up & metres, & their settings |
| [training.md](docs/training.md) | how training works, the recipes, resume |
| [triangles.md](docs/triangles.md) | a mesh of opaque triangles for an engine, instead of splats |
| [comparing.md](docs/comparing.md) | osplat against Brush, fairly |
| [viewer.md](docs/viewer.md) | how a frame is drawn & what it costs |
| [development.md](docs/development.md) | layout, tests, CI, GPU checks |
