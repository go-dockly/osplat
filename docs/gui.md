# The interface

For people who would rather not type: drop videos on the window, press a button, watch it work, trim, save. It is built in on request; without it osplat is keys & mouse as before, & needs nothing new.

## Build

Once, for the Dear ImGui library (needs git, python3 & a C++ compiler; it fetches ImGui & its C generator at fixed commits into `ui/imgui/deps/`):

```
ui/imgui/build.sh
```
Then
```
odin build . -out:osplat -o:speed -define:GUI=true
./osplat
```

## Use

| Screen | Does |
|---|---|
| Start | choose or drop a folder of videos (or one), quick look (7,000 steps) or full, & make. A dropped `.ply`, `.spz` or `.glb` of triangles is opened |
| Working | the step, how far, how long still. *See it so far* opens the last checkpoint (every 5,000 steps) in a window of its own. *Stop* & closing the window stop everything; the same folder goes on from its last save |
| Splat | camera, tour, colour. *Hide haze and sky* drops what is too faint or too big to be a surface, live, with `make`'s limits to start from (5%, 2 m; less in a small scene) & a slider for each; a third sets how high the scene goes, for sky that is neither. *Remove by clicking* selects a floater & deletes it. *Trim the edges* draws what to keep. *Who shows this spot?* asks how well a place was photographed (`W`). *Save what is left* writes `NAME_cut.ply` & `.spz` beside the original |

The result is written into the folder of videos (`home/home.ply`, & `home/home.glb` for a game engine; `M` shows it), or beside the one video. Several videos: `--matcher loops` is on by itself. `F1` hides the panel, `--no-gui` leaves it out. `Esc` does not quit while something is made.

It still needs what `make` needs: ffmpeg & COLMAP.

## How it is put together

It does nothing a command cannot. Making is `osplat make` as a process of its own, buttons press the same inputs as the keys, & another file is another osplat, whose window takes over once it shows something, so a file that does not open is said in the window that is there.

| | |
|---|---|
| `ui/` | what is shown (`View`) & what may be asked (`Action`): plain values, no toolkit, no GPU |
| `viewer/app.odin` | fills the view, carries out the actions |
| `viewer/toolkit.odin` | the one import that says which toolkit, & the calls into it |
| `ui/imgui/` | Dear ImGui: `adapter.odin` (input, triangles, look), `screens.odin` (the three screens), `lib/` (the bindings) |
| `../owgpu/draw/mesh.odin` | a toolkit's triangles, clips & textures over the frame, on our own wgpu |
| `progress/`, `workflow/job.odin` | how far a run is, & a process looked at once a frame |

**Progress.** With `OSPLAT_PROGRESS=1` make, the training & the collector print lines like `@@osplat {"stage":"train","done":1200,"total":30000}` beside the rest (`progress/progress.odin`). Any other program may read them too.

**Retina.** With the interface the surface has the screen's own resolution, so text is sharp; the splats are still drawn at one pixel a point & stretched, so a frame costs what it did (`--hidpi` draws them sharp too).

## Another toolkit

Write a package beside `ui/imgui` with the eight things listed in `viewer/toolkit.odin` & change the import there. Nothing else knows ImGui.

The seam is state & wishes, not widgets, since that is all an immediate toolkit & one with a document have in common. For RmlUi: bind its data model to the `View`, turn its events into `Action`s, & let its render interface fill the `Mesh`: compiled geometry is vertices, indices & a texture; `mesh_clear` & appending its parts each frame, moved by the translation it gives. Two things to mind: its colours are premultiplied where the mesh's are straight, & with transforms or filters in the style sheet it wants more than clip rectangles.
