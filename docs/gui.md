# The interface

For people who would rather not type: drop videos on the window, press a button, watch it work, trim, film, save. It is built in on request; without it osplat is keys & mouse as before, & needs nothing new.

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

![Setting up a make: every setting on one page, the mountain shows what it does](gui_setup.png)

Three rules hold it together: every feature is on the screen or one click away, a tool has one card & nothing below it, & whatever is under the mouse is acted out by the mountain.

| Screen | Does |
|---|---|
| Start | drop or choose a video or a folder of them, or go back to a splat opened before (kept in this machine's settings folder, `osplat/recent.json`). Then every setting `make` has, on one page. The line over the button is the same make for a terminal: click to copy |
| Working | the steps, how far, how long still, & the score on the photos kept to judge, every 5,000 steps. *See it so far* opens the last checkpoint in a window of its own. *Stop* & closing the window stop everything; the same folder goes on from its last save. Afterwards: what to film again |
| Scene | tools on the left, ways to look at the bottom, *Save* at the right |

| Setting | Flag |
|---|---|
| Training: quick look, full quality, or any length | `--steps` |
| The videos: one pass, places come back, hard to join | `--matcher sequential`, `loops`, `exhaustive`. Several videos: `loops` by itself |
| Frames a second: 2, 4, 8 | `--interval` |
| Even out the brightness, Fine-tune the cameras, Keep the sky empty, Train on every photo, Larger photos | `-- --photo-exposure`, `--photo-poses`, `--photo-sky`, `--all-photos`, `--photo-size 2560` ([what they gain](training.md)) |
| Make a mesh too | off: `--no-mesh` |
| Keep: what was circled, a radius, everything | `--radius` |
| At most | `-- --max-splats` |
| Start from a splat, Prepare from scratch | `--start`, `--redo` |
| More training flags | as typed, after `--` |

![The scene, with a tool in hand](gui_scene.png)

| Tool | Key | Does |
|---|---|---|
| Haze | `F` | hides what is too faint, too big or too high to be a surface, live, with `make`'s limits to start from (5%, 2 m; less in a small scene) |
| Remove | `E` | click a floater, `Backspace` deletes it, `Cmd+Z` brings it back. *Find what hangs in the sky* looks for open sky in the photos (`--sky`) |
| Trim | `B` | from above: draw round what to keep |
| Coverage | `W` | click a hole: how many photos show it, & those photos. Needs the folder of the videos, which is found by itself where `make` put the splat |
| Film | `K` | a flight from view to view, written as a video ([below](#film)) |
| Save | `X` | what is left to `NAME_cut.ply` & `.spz` beside the original, thinned to its most important share if asked |

**`Cmd+K` or `Ctrl+K` finds anything by name**, or by another word for it: "crop" finds Trim, "floaters" the haze. The arrows & `Enter` do the rest. `Esc` goes back a step & never quits; `F1` hides the interface, `--no-gui` leaves it out.

The result is written into the folder of videos (`home/home.ply`, & `home/home.glb` for a game engine), or beside the one video. Opened from there, the splat has its mesh (`M`) & its photos with it. A `.glb` of osplat's opens alone too.

It still needs what `make` needs: ffmpeg & COLMAP.

## Film

![Making a film: the picture as it will be, moves to start from, the views on their timeline](gui_film.png)

The frame is the film: what is in it is in the video, what is dark is not. Left drag turns, the right button (or `Shift`) moves the scene, the wheel comes closer.

1. **A move** makes a film with one click, from the view you have: *Circle* round what you look at, *Rise*, *Fly in* to it, *Wander* like a drone. Or turn the scene & *Add this view* (`N`), twice or more: the camera flies through them on a smooth way that never swings past a view.
2. **The timeline** has the views as pictures. Click one to go there, drag it to change when, drag anywhere on the line to look at that moment. A view added at a moment inside the film goes in there. The three buttons put the present view in place of the chosen one, take it out (`Backspace`), & undo (`Cmd+Z`). `Space` plays.
3. **The card**: how long, how wide a lens, 16:9, 9:16 or square, 1080 lines or 4K, 30 or 60 frames a second, & whether it starts & ends softly (off for a circle: it then runs round without a jolt).
4. **Save the film** writes `NAME.mp4` beside the splat, never over one that is there (`NAME_2.mp4`). *Stop* leaves nothing behind.

What is hidden, trimmed or removed is not in the film; what is drawn, splats, points or the mesh, is what is filmed. The views are kept in `NAME_film.json` beside the splat as you go & are there next time. The same film without the window: `./osplat --film NAME_film.json --video OUT.mp4 NAME.ply`.

## How it is put together

It does nothing a command cannot. Making is `osplat make` as a process of its own, buttons press the same inputs as the keys, & another file is another osplat, whose window takes over once it shows something, so a file that does not open is said in the window that is there.

| | |
|---|---|
| `ui/ui.odin` | what is shown (`View`) & what may be asked (`Action`): plain values, no toolkit, no GPU |
| `ui/setup.odin` | everything a make can be told, & the command it stands for |
| `ui/features.odin` | every feature once: name, what it does, key, other words for it. The search, the tooltips & the key caps read it: **a new feature goes in here**, a test says if one is missing |
| `viewer/app.odin` | fills the view, carries out the actions |
| `viewer/toolkit.odin` | the one import that says which toolkit, & the calls into it |
| `viewer/recent.odin` | the splats opened before |
| `cpu/film.odin`, `viewer/film.odin`, `viewer/film_out.odin` | the camera's way through the views, the editing & filming of it, & ffmpeg ([how](viewer.md)) |
| `ui/imgui/` | Dear ImGui: `adapter.odin` (input, triangles), `theme.odin` (colours, type, icons), `widgets.odin`, `start.odin`, `work.odin`, `scene.odin`, `film.odin`, `palette.odin` (the search), `lib/` (the bindings) |
| `ui/imgui/peak.odin` | the mountain, from [the site](https://github.com/go-dockly/splatterhorn)'s `peak.ts`. What it shows is a `Scenery`, a handful of numbers; to act out something new, add one |
| `ui/imgui/fonts/` | Marcellus & Figtree (OFL) & the icons in use from Lucide (ISC), built in, with their licences. A new icon has to be added to `Icons.ttf` |
| `../owgpu/draw/mesh.odin` | a toolkit's triangles, clips & textures over the frame, on our own wgpu |
| `progress/`, `workflow/job.odin` | how far a run is, & a process looked at once a frame |

**Progress.** With `OSPLAT_PROGRESS=1` make, the training & the collector print lines like `@@osplat {"stage":"train","done":1200,"total":30000}` beside the rest (`progress/progress.odin`). Any other program may read them too.

**Retina.** With the interface the surface has the screen's own resolution, so text is sharp; the splats are still drawn at one pixel a point & stretched, so a frame costs what it did (`--hidpi` draws them sharp too).

## Another toolkit

Write a package beside `ui/imgui` with the things listed in `viewer/toolkit.odin` & change the import there. Nothing else knows ImGui.

The seam is state & wishes, not widgets, since that is all an immediate toolkit & one with a document have in common. For RmlUi: bind its data model to the `View`, turn its events into `Action`s, & let its render interface fill the `Mesh`: compiled geometry is vertices, indices & a texture; `mesh_clear` & appending its parts each frame, moved by the translation it gives. Two things to mind: its colours are premultiplied where the mesh's are straight, & with transforms or filters in the style sheet it wants more than clip rectangles.
