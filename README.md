# splatview: the wgpu viewer prototype

A standalone Gaussian-splat viewer on WebGPU (`vendor:wgpu`, Metal on macOS), built to measure whether sandtable should move off raylib / OpenGL. It shares no code with sandtable: the projection is ported from sandtable's `app/splat.odin`, and the cameras copy sandtable's controls and conventions so both programs can be pointed at the same view.

Status: **steps 1-5 of 7, and a compute tile rasteriser**: window, device, frame loop, orbit camera, frame-time readout; a `.ply` streamed, converted, packed and uploaded; the project pass, checked against a CPU port of sandtable's vertex shader; a GPU radix sort, checked entry for entry against a CPU one; the soft splat draw by a compute tile rasteriser (the default) or by the hardware (`--draw gaussians`, soft and crisp), the tiles checked against a CPU reference image; GPU time per pass; sandtable's orthographic game camera beside the orbit camera, drawn at its art target's size and re-sorted only when sandtable would re-sort.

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

**ospz and ozstd** (for `.spz`, see *Loading*): checked out next to owgpu, as sandtable has them: `../ospz` and `../ozstd` (github.com/algo-boyz/ospz, algo-boyz/ozstd). `spz/` imports `../../ospz`; nothing else depends on them, and `odin test cpu` needs neither. Odin master is changing its gzip API this week (`deflate.inflate_gzip` on the 14th, `deflate.decompress_gzip` later that day): ospz's one gzip call, for the old gzip `.spz` versions, has to match the Odin it is built with. `-vet` also vets imported packages, and ospz and ozstd do not pass it: vet owgpu alone with `-vet -vet-packages:main,cpu,spz`.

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
| `--check [GROUPS]` | compare GPU stages with their CPU references, one line each, then quit (see *Checks*); with `--seconds`, run on after them |
| `--verbose` | with `--check`: every check's detail lines, and the set-up lines it leaves out |
| `--camera KIND` | `orbit` (default) or `game`: sandtable's game camera (see *Game camera*) |
| `--art WxH` | the game camera's art target in art pixels, default 448x256 |
| `--ss N` | and its supersampling, 1 to 4, default 2: the splats are drawn at 896 x 512 |
| `--view X,Y,Z,AZ,H` | the game camera's start: a sandtable level's `"view"` (target, azimuth, viewHeight), to put both programs on the same view. Default: framed as sandtable frames a cloud with no level |
| `--cut "KIND,CX,CZ,A,B,ANGLE[,BOTTOM,TOP][,contain]"` | keep only the splats inside this rectangle or ellipse on the ground, between the two heights if given, whole splats only with `contain`: what `Enter` prints after drawing one (see *Cut*) |
| `--export OUT.ply` | with `--cut`: write the source's records inside the cut to OUT.ply, every property byte for byte, and quit (see *Export*) |
| `--crop "X,Z;X,Z;X,Z…"` | keep only the splats whose footprint (x, z) is inside this polygon, at any height (see *Pruning*) |
| `--keep F` | then keep the share F (0 to 1) of the splats that show most |
| `--train N` | repair what `--keep` left: N steps against renders of the capture before it (see *Prune and repair*) |
| `--raster NAME` | the tile raster variant (see *Raster variants and the sweep*), default `b256s4` |
| `--bin MODE` | `folded` (default) or `count`: where binning gets each splat's tiles |
| `--sweep S` | tiles mode: time every raster variant, then the other binning, S seconds each (the first 0.5 s left out), print a table and quit |
| `--stats` | tiles mode: at the end, count what the raster did in the last frame and divide the run's raster time by it; with `--sweep`, for every variant (see *Fragment count*) |
| `--turn DEG` | the game camera turns DEG degrees a second by itself, as sandtable's bench turns 6 |

| Key / mouse | Does |
|-------------|------|
| left drag | orbit (0.005 rad per pixel, as sandtable) |
| wheel | zoom 10% per notch, vertical only (as sandtable) |
| `R` | reset the camera |
| `G` | grid and axes on / off (off at start when a cloud is loaded) |
| `P` | next draw mode: tiles, Gaussians, points, none |
| `C` | soft / crisp |
| `V` | orbit / game camera |
| game camera: left drag | turn about the vertical, 0.3° a pixel (sandtable's controls throughout) |
| game camera: right or middle drag, shift + left drag | pan, the ground staying under the cursor |
| game camera: wheel, sideways swipe | zoom 10% a notch; turn 6° a notch |
| game camera: `Left`, `Right` | turn 90° |
| game camera: `B` | select mode on / off: left drag draws the cut, inside moves it, its outline resizes it |
| game camera: `O` | the cut: rectangle / ellipse |
| game camera: `Enter` | apply the cut drawn (live), or take it off; prints its `--cut` argument |
| game camera: `Backspace` | clear the cut being drawn |
| game camera: `Up`, `Down` (held repeats) | raise or lower the cut's top a quarter metre; with `Shift`, its bottom |
| game camera: `I` | the cut keeps whole splats only (their visible extent must fit), or by centre |
| game camera: `X` | export what is cut on screen to `<source>_cut.ply` |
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

**.spz** (`spz/spz.odin`). The format is told by the first bytes, not the name: `ply`, or a `.spz` of any version, which ospz decodes as sandtable's `load_cloud` does. ospz is asked for the cloud in the `.ply`'s frame (RDF, log scales, logit opacity, SH degree 0 colour), and each splat goes through the same `pack_splat` as a `.ply` record: the same conversion, clamps and drops. A `.spz` made from a `.ply` therefore loads as the same splats to SPZ's quantisation (1/4096 m, 1/16 in log scale, 8 bits of colour and opacity): `spz_test.odin` compares 2000 random splats with random turns and stretches, and a wrong quaternion order or frame fails it by a whole covariance or 28 metres. The whole file is read into memory first, as ospz needs it.

```
load: 246377 splats in the .spz (version 4, SH degree 3, 4 MB), 246377 kept; dropped 0 transparent, 0 not finite; 0.33 s
```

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

## Game camera

`--camera game` or `V`: sandtable's game camera (`app/cameras.odin` `Iso`, the re-sort in `app/main.odin`), in `cpu/game.odin` and `game.odin`. It is there to measure the view the game is played in, which sees far fewer splats than the orbit view and sorts far less often.

| | sandtable | here |
|---|---|---|
| view | orthographic, azimuth 45°, elevation 38° (fixed), turns about the vertical only | the same |
| framing | target the centre, view height 1.7 extents (zoom 0.15 to 4), distance 6 | the same; `--view` takes a level's stored view |
| size | the splats into an art target (art pixels times supersampling), scaled up over the window so it covers it | the same, 448 x 256 x 2 = 896 x 512 by default, nearest neighbour; `view height` is what the window shows vertically, the target a little more |
| what is sorted | the splats that can reach the view and 30% more on each side (`CULL_MARGIN`), on the CPU | the project pass culls to the target grown by 30% (the margin is in pixels around the 3σ square, sandtable's in world units around 3 × the largest scale: the same box in an orthographic view up to the radius) |
| re-sort | view direction turned 1.81° (cos 0.9995), zoom changed 2%, or panned through half the margin | the same test (`cpu.game_needs_sort`) |
| between re-sorts | draws every sorted splat from the order it kept | the `reproject` kernel projects the sorted splats again, in place, for the frame's camera; no project pass over the cloud, no depth sort |
| not ported | | the art grid's snapping to whole art pixels (against shimmer), the pixel-art post pass, GLB objects |

The 1.81° is of the view direction. Turning about the vertical at 38° of tilt moves the view direction cos 38° as far, so a re-sort comes every **2.30° of azimuth**: every 0.38 s at the bench's 6° a second. sandtable's comment says ~1.8°; its code does what is described here.

**The cache.** A re-sort frame runs the project pass with the margin (writing each slot's splat index, `src`) and the depth sort, as any orbit frame does. Every other frame runs `reproject` instead: for each slot j below the count the last project pass left, `projected[j]` from `splats[src[j]]` with the frame's camera. Keys, values, the count and the draw arguments are untouched, so the sort's order and the indirect draw stay valid. The kernel is dispatched indirectly, its workgroups computed on the GPU from that count (in a bind group of its own: a dispatch may not read its indirect arguments from a buffer it has bound as storage). It does not cull by the screen: like sandtable, everything sorted is drawn, the hardware clipping what lies off the target, the tiles binning nothing there. A splat that falls behind the camera or out of the depth range is written with radius and opacity 0. Points mode draws every splat and ignores the cache; changing the draw mode or the camera forces a re-sort.

**The frame.** The orbit camera draws on the surface. The game camera draws into the art target (the surface's 8-bit format and a depth target), the tiles' image copied in as the orbit camera copies it to the surface, and a second pass scales the target over the window (`cpu.cover`). The exit summary adds one line:

```
game: art 448x256 at ss 2 (896x512 px, x1.43 over the window)  |  8 re-sorts in 16 frames (one every 2.0)  |  at the end: --view -0.0204,3.989,0.0714,82.22,62.11
```

(the sandbox's software GPU at 3 fps, turning 6° a second: 2° a frame, so a re-sort every other frame; at 60 fps it is one in 23). The `--view` it prints puts the camera back where the run ended.

and the `gpu project` and `gpu sort` lines count only the re-sort frames, `gpu reproject` the others. The title says `sorted` instead of `visible`: the count includes the margin.

**What to measure.** `--camera game --seconds 15` in tiles mode and with `--draw gaussians`, still and with `--turn 6`, on the home capture with the home level's `--view`: the still run is the draw alone, the turning one adds a re-sort every 0.38 s.

**--check** adds three lines. `game` is the project check for a game camera zoomed to 0.3 of the framing, with the margin, so the count is compared with the CPU's for the margin cull. `reproject` projects and sorts with that camera, then reprojects with one turned 2° and panned (short of a re-sort) and compares every slot with `cpu.project_splat` without the screen cull: the count unchanged, the slots moved, the same values, zeros where the CPU culls. The second `game` line is the tile check drawn from that state at the art size:

```
check game     visible gpu 371208 cpu 371208 (+0)  |  65536 compared: ndc 1.2e-07  …  |  ok
check reproject  sorted with the margin gpu 371208 cpu 371208 (+0), 331650 in the exact view  |  count after 371208  |  65536 compared, 65536 moved: ndc 1.2e-07  radius 7.1e-05  conic 1.1e-06  over 1e-3: 0  colour 0  not zeroed 0  |  ok
check game     371208 splats, 911829 pairs (2.46 a splat, capacity 1600000)  |  image vs CPU reference: max 1/255, mean 0.003, 0.000% of channels over 2/255  |  ok
```

Ignoring the margin in the shader's cull makes `game` and `reproject` report `MISMATCH` (40,717 splats short); reprojecting `splats[j]` instead of `splats[src[j]]`, or culling by the screen in the reproject, makes `reproject` report it.

## Pruning

To measure what fewer splats buy before deciding how to make them fewer for good, `--crop` and `--keep` drop splats at load, after the conversion and before anything goes to the GPU (`cpu/prune.odin`). Both keep the splats' order; the framing and the zoom range follow what is left. A line says what went:

```
prune: 400000 splats, 284444 inside the 4-point crop (71.1%), 142222 kept of those at --keep 0.5 (importance >= 0.00195)  |  0.14 M left (35.6%)
```

**`--crop`** keeps the splats whose (x, z) is inside a polygon, even-odd, at every height. The coordinates are the viewer's (RUB metres, the same as a sandtable level's). The easier way to cut is to draw one (see *Cut*).

**`--keep F`** keeps exactly the share F, rounded up, of what the crop left, the splats with the highest *importance*: opacity times the product of the two largest scales (the footprint, up to π). The faint and the small go first; a large faint splat outranks a small opaque one. It is a first guess at a ranking: the image says whether it is the right one.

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

## Cut

The cut around the property, drawn in the window the way GIMP selects (`cpu/cut.odin`, the overlay in `game.odin`): a box or a cylinder, a rectangle or an ellipse on the ground between a bottom and a top height, that keeps every splat whose centre is inside it. The footprint takes the neighbours away; the heights take the haze of floaters above the roofs and under the ground.

In the game camera, `B` turns select mode on (the title says `SELECT`). A left drag on the ground draws the shape from corner to corner; it lies along the view, so turning until the plot sits square on screen (arrows, or a sideways swipe) and then dragging gives a box along the plot. A drag that starts inside the shape moves it; one that starts on its outline (within 6 points) resizes it, the opposite side staying where it is: an edge moves one side, a corner two. `O` switches between rectangle and ellipse. `Up` and `Down` raise and lower the top a quarter metre a press (held, they repeat), with `Shift` the bottom; the two stay a quarter metre apart. A new cut starts half a metre under the ground (the cloud's 5th percentile of height) and a metre over its 95th percentile, or at the heights set last. Right or middle drag still pans and the wheel still zooms.

It is drawn over the picture as a box: a light-blue fill and a darker blue outline at the bottom (the footprint, where the mouse edits it), the same outline at the top, and the vertical edges between them (a rectangle's four corners, an ellipse's two sides as seen). Drawn along the view, the box looks like two rectangles one above the other; turning the view shows it in the round. The title gives its size and heights.

`Enter` applies it live: the project pass drops every splat outside it (`check cut` below), the cached splats are sorted again, and the frame time in the title is the cut's. The title says `CUT`, the outline stays when `B` leaves select mode, and the terminal prints the argument that cuts the same at load:

```
cut: applied live (the project pass drops what is outside)  |  to load only this: --cut "rect,-0.120,-0.028,13.803,9.809,45.00,-0.500,2.818"
```

`Enter` again (with the same shape) takes it off; after editing, `Enter` applies the new one. The live cut still projects the whole cloud each re-sort (about 3 ms on the home capture), so measure with `--cut`, which removes the splats at load with the same test and frames the camera on what is left:

```
cut: 318043 of 400000 splats inside the ellipse (79.5%)
```

(the synthetic scene, with the ellipse applied live above: the title had shown 0.32 of 0.40 M then too).

**Whole splats** (`I`, `contain` in `--cut`). By default a splat is kept when its centre is inside. The faint white streaks along a cut's walls are large, stretched splats whose centre is just inside and whose body reaches far out. With `I` a splat is kept only if its visible extent fits inside too: along each of the cut's axes and up, sqrt(2 ln(255 alpha)) sigma, at most 3 sigma, the extent the tile raster draws (`cpu.cut_reach`). A faint splat counts by the small core it shows, an invisible one by its centre. On the synthetic scene it takes 6,126 of 139,515 splats inside the check's cylinder. For the ellipse the test uses the corner of the splat's box nearest the outline, a little stricter than the ellipse itself.

The shape: centre (x, z), half sizes along its axes, the azimuth of the view it was drawn in (whose right on the ground is its first axis), the bottom and top heights, and `contain`; a `--cut` of six fields, as patch 0016 printed, has no heights and keeps every height. `cut_measure` is the one formula for the load, the project pass and the overlay: 1 on the outline, the larger of |u|/a and |v|/b for the rectangle, the elliptic radius for the ellipse.

**--check** adds `check cut` and `check whole`: the project pass for the game camera with an elliptic cylinder round the cloud's middle, 0.16 extents tall, by centre and with whole splats, against the CPU reference, counts and values. Testing the bottom against the top in the shader makes `cut` report `visible gpu 0 cpu 139515 … MISMATCH` on the synthetic scene; leaving the splat's extent out of the footprint test makes `whole` report `gpu 136286 cpu 133389 (+2897) … MISMATCH`.

## Export

`X` in the game camera writes what is on screen next to the source: from a `.ply`, `<source>_cut.ply` and `<source>_cut.spz`; from a `.spz`, `<source>_cut.spz`. `--export OUT.ply` or `OUT.spz` with `--cut`, `--crop` or `--keep` does the same without a window and without loading anything into the viewer (a `.spz` from a `.ply` source leaves the `.ply` beside it). A pruned capture for sandtable, the half that shows most:

```
odin run . -out:splatview -o:speed -- --keep 0.5 --export export_30000_keep050.spz $F
```

**From a .ply** (`cpu/export.odin`). The viewer holds a 32-byte copy of each splat without its spherical harmonics, so the export reads the source again and copies the records it keeps byte for byte: every property survives (Brush's 59, the SH included). A record is kept as the viewer keeps it (`export_select`): the loader keeps it, `--cut` and `--crop` keep that splat, `--keep` keeps it among those (`keep_mask`, the choice `keep_most` makes, ties in order), and the cut applied live keeps it. The same tests, in the same frame and order, so the file loads back as exactly the splats that were on screen. Two passes over the source: one counts (the header comes first), one copies. The header is the source's with the new count and a comment per cut, crop and keep (`comment pruned by owgpu splatview: --keep 0.5`); a source with another element after the vertices is refused rather than cut short.

Then ospz converts that `.ply` to `.spz` the way its cli does (load in RUB, save from RUB), with the SH it stores.

```
export: 246377 of 400000 records (61.6%), 0.06 GB in 0.2 s -> /tmp/synth_cut.ply
export: converting to .spz with ospz...
export: 246377 points in 0.9 s -> /tmp/synth_cut.spz
```

The synthetic cut became 3.7 MB of `.spz` from 61 MB of `.ply`; loaded back, its positions are owgpu's to 0.12 mm (SPZ's 1/8192 m), and it renders the same (no pixel more than 3% apart in the game camera).

**From a .spz** (`spz.export_cut_spz`): ospz decodes it, the points the loader and every cut keep are kept with all their attributes, SH included, and ospz writes them in the source's frame. The test cuts a `.spz` and checks the result loads as exactly the points of the whole file the cut keeps.


## Raster variants and the sweep

The raster is the largest pass (23 to 35 ms of a game-camera frame on the M4 Pro) and its cost follows the tile pairs, about 2.3 ns a pair, not the pixels; why is not yet known. The sub-tile lists made it faster, by less than their eightfold cut in loop iterations, so building the lists, the scattered reads or occupancy (workgroup memory) is suspect. To find out on the Mac in one run, the raster's text is a template on two constants and nine variants are built from it:

| Variant | Batch held in workgroup memory | Sub-tile lists | Workgroup memory |
|---|---|---|---|
| `b256s4` (default) | 256 | 16 of 4 x 4 | 19.1 kB |
| `b128s4`, `b64s4` | 128, 64 | 16 of 4 x 4 | 9.6, 4.8 kB |
| `b256s8`, `b128s8`, `b64s8` | 256, 128, 64 | 4 of 8 x 8 | 12.0, 6.0, 3.0 kB |
| `b256all`, `b128all`, `b64all` | 256, 128, 64 | none: every thread walks the batch (as before the lists) | 10.3, 5.1, 2.6 kB |


A smaller batch means fewer barriers wasted on a tile that is nearly opaque, and less memory, so more tiles in flight at once; a larger sub-tile means a cheaper list but more entries per thread.

**Folded binning** (`--bin folded`, the default since 15 Dec; `--bin count` is the old way). The project pass, and the game camera's reproject, store each slot's rectangle of tiles (`rects`, 8 bytes: x0 | y0 << 16, x1 | y1 << 16). Binning then counts and emits from that instead of reading each splat's 32 projected bytes and working its box out twice. The count and the pairs come from the same stored rectangle, so they cannot disagree even if two shader modules round a box differently. It saved 0.54 ms a frame at sandtable's zoom-in end with the same image.

**Binning over the sorted splats only.** Count and emit are dispatched indirectly on the sorted count (the project pass's `reproject_args` makes the workgroups, as for the reproject kernel), not over every slot: in the game camera the margin cull leaves 6.84 of 8.12 M sorted at the zoom-in end. The scan still runs over every slot, so the counts past the sorted ones are stale; `finish_count` takes the pairs wanted from the scanned value at the count, not from the scan's total. `--check` exercises it: the inside view follows the orbit view with fewer splats, and reading the total there wants 2.9 billion pairs.

`--sweep S` runs each raster variant with the binning asked for, then the default variant with the other binning, S seconds each, in the camera and view given (`--camera game --view …`, `--crop …` all apply). GPU times are recorded by phase (a readback arriving a frame late still counts for its phase). It prints:

```
sweep: 10 phases of 2.5 s, the first 0.5 s of each left out  |  Game camera, 896x512 px
sweep raster    bin      wg mem   frames  frame ms   p95  raster ms  bin ms
sweep b256s4    count    19.1 kB       8    274.51  313.9     176.59   31.69
…
sweep b256s4    folded   19.1 kB       7    281.19  300.2     185.75   24.16
```

(the sandbox's software GPU: the mechanics, not the times). The `summary:` and `gpu` lines of a sweep mix all phases; read the table.

**--check** fills the image with magenta before each variant draws, so a pixel a variant leaves unwritten fails the comparison instead of keeping the last variant's (a variant whose threads took the pixels in blocks, mapped wrong, passed that way before the fill). It runs every variant compiled (all of them with `--check`) and the other binning on the same projected and sorted splats as the variant in use, against the same CPU reference, and adds one line per view:

```
check tiles    b256s4   count  400000 splats, 754728 pairs (1.89 a splat, capacity 1600000)  |  image vs CPU reference: max 1/255, mean 0.000, 0.000% of channels over 2/255  |  ok
check tiles    9 more variants on the same splats  |  worst max 1/255, worst 0.000% of channels over 2/255  |  ok
```

A broken variant is named: walking a neighbouring sub-tile's list in the batch-128 variants only gives `MISMATCH: b128s4/count b128s8/count`; a stored rectangle one tile short gives `MISMATCH: b256s4/folded`; dropping the scan's sixth counter word fails the three 4 x 4 variants and no other.

## Fragment count

Where does the raster's time go: walking the sub-tile lists, loading batches from scattered splats, or blending? `--stats` counts, for the last frame of the run:

| Count | What |
|-------|------|
| loaded | entries read from the tile lists into workgroup memory: whole batches, until the batch after which every pixel of the tile is opaque |
| walked | entries a pixel's thread went through: those in its sub-tile's list (every entry with no lists), up to the one that made it opaque |
| blended | of those, the fragments kept (inside the box, power ≤ 0, alpha ≥ 1/255): the blending work |
| opaque | pixels that reached T < 1e-4 and stopped early |

The counts come from a *counting build* of each raster variant: the same WGSL with the lines marked `[count]` kept. Each thread counts in registers, the workgroup adds up once at the end, and one thread per tile adds into 64-bit counters (two words, with a carry). The timed build drops those lines, so it compiles from the same text as before and its times are not changed by the count. The counting build runs once after the timed frames, on the pairs the last frame left, and draws the same image again. So the counts are one frame's and the raster time is the run's mean: the same thing for a still camera, an approximation with `--turn`. The raster time includes `find_ranges`, a small share.

```
odin run . -out:splatview -o:speed -- --camera game --view $V --stats --seconds 15 $F
```

prints, here for the 500 k synthetic scene in the orbit view:

```
stats: b256s4 (count binning), 1280x720 px, the last frame: 0.94 M pairs  |  loaded 0.68 M (0.72 a pair)  |  walked 13.11 M (14.2 a px, 19.4 a loaded)  |  blended 4.56 M (4.9 a px, 35% of walked)  |  opaque 8.5% of px
stats: raster 269.32 ms (mean of 4 frames): 397.53 ns a loaded entry, 20.537 ns a walked, 59.057 ns a blended
```

It also prints how the pairs spread over the tiles, from the last frame's `ranges`. Each tile runs its batches one after another in one workgroup, so a few very long lists can keep the raster running while the rest of the GPU has finished:

```
stats tiles: 1792 tiles, 319 with pairs  |  pairs a tile: mean 475, p50 0, p90 1630, p99 13979, max 29472 (62.0 x the mean, 116 batches of 256)  |  the heaviest 1% (18 tiles) hold 43.2% of the pairs
```

(the synthetic scene, a dense ball in the middle of the view).

With `--sweep S --stats`, one row per sweep phase: that variant's counts and that phase's raster time. Blended is the same for every variant (the image is), walked depends on the sub-tile size only, loaded on the batch size only:

```
stats raster    bin      loaded M  walked/px  blended/px  raster ms  ns/loaded  ns/walked  ns/blended
stats b256s4    count        0.72       24.4         7.2     214.36     296.97     19.169      64.597
stats b256s8    count        0.72       59.0         7.2     226.03     313.14      8.350      68.114
stats b256all   count        0.72      204.9         7.2     297.33     411.92      3.163      89.601
…
```

(the sandbox's software GPU: the mechanics, not the times). How to read it: if the raster time follows blended (the same ns a blended fragment in every view and variant, and nothing left over), blending is the cost and fewer splats in view is the lever. If it follows loaded, the scattered reads at the start of each batch are, and a gather pass writing each tile's splats in order is next. Walked is the list overhead: the sub-tile variants trade it against list building.

**--check** compiles the counting build of every variant and compares each one's counts with `cpu.raster_counts`, the walk modelled on the CPU per tile (sub-tile masks, batches, the early stop), to a relative 1e-4:

```
check tiles    b256s4   counts  loaded 1011051 (cpu +0), walked 101269604 (-4), blended 69290741 (+0), opaque px 838508 (+0)  |  109.9 walked, 75.2 blended a px  |  worst 3.9e-08  |  ok
check tiles    counts of 9 more variants vs cpu.raster_counts  |  worst 4.5e-08  |  ok
```

The few entries apart are rounding (the GPU's `exp` and `unpack4x8unorm` against the CPU's): a pixel turns opaque one entry earlier or later. It fails when the entry that makes a pixel opaque goes uncounted (1 to 3% off) or every thread counts the batch (260 times). The counting build adds binding 12 to the tiles' bind group layout and 16 bytes of workgroup memory to the counting raster only.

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
gpu reproject    …   (game camera, frames between re-sorts)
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

## Training blend (CPU)

The first stage of the backward pass: the blend's gradients on the CPU, in `cpu/blend.odin`, the reference the GPU backward will be checked against.

`cpu.blend_forward` is the tile raster's blend per pixel, near to far, on float splats (`cpu.Blend_Splat`: centre in pixels, conic, colour, opacity, the quad's radius): the same fragment rule (inside the quad, power ≤ 0, alpha ≥ 1/255), C += T · alpha · colour, T *= 1 − alpha, stop after the fragment that takes T below 1e-4, background added at the end. It keeps per pixel what the backward needs: how far the walk went (`last`) and the final T.

**Alpha is clamped to 0.99 in training** (`cpu.ALPHA_MAX_TRAIN`), as 3DGS does, and nowhere else. The backward recovers each fragment's T by dividing by 1 − alpha, and the viewer reaches alpha = 1 at the centre of every splat of opacity 255. A clamped alpha is a constant: its fragment passes gradient to its colour only. The viewer's other rules stay, including blending the fragment that makes a pixel opaque (3DGS drops it), so with `alpha_max = 1` the training forward is the viewer's draw; a test checks it against `cpu.raster_reference` to 1/255. On the GPU the clamp will live in a training build of the raster template, as the counting build does, so the timed viewer shader does not change.

`cpu.blend_backward` walks each pixel back to front from its last kept fragment, given dL/dC per pixel. With T_i the transmittance in front of fragment i and acc_i the colour behind it seen unoccluded (the background with every later fragment blended over it):

| | |
|---|---|
| dC/dc_i | α_i T_i |
| dC/dα_i | T_i (c_i − acc_i) |
| T_i | T_{i+1} / (1 − α_i) |
| acc_{i−1} | α_i c_i + (1 − α_i) acc_i, from acc = background |

and from α = opacity · exp(power), power = −½(a dx² + c dy²) − b dx dy with dx = px − μx and dy = μy − py (sandtable's y up), the gradients of opacity, conic and the 2D centre. It is in f64 so that finite differences are clean.

The tests compare every parameter's gradient with a central difference of L = Σ w · C (random w) on 16 x 16 scenes: overlapping splats on black, on a coloured background, near-opaque splats that reach the clamp, and dense ones where pixels stop with kept fragments left behind. A difference is only taken when the step changes no hard decision (fragments kept, clamped, where each pixel stopped); otherwise the step is retried smaller, and the test fails if more than 1 in 50 parameters must be skipped. On 1,908 parameters none is skipped and the worst relative error is 1.2e-8. Each of these breaks fails at least one test: acc without the (1 − α), the sign of dy, the factor of conic b, gradient through the clamp, walking past the stop, no clamp in the forward, T not recovered.

## Training projection (CPU)

The second stage: the projection's gradients, in `cpu/train_project.odin`. A splat's training parameters (`cpu.Train_Splat`, 14 numbers in f64) are its position, log scale, quaternion (x, y, z, w, any length but zero), opacity logit and colour, in the viewer's frame (RUB). `cpu.project_train` is `cpu.project_splat`'s maths on them, ending in the `Blend_Splat` the blend draws: the quaternion normalised, R S Sᵀ Rᵀ, the view, the Jacobian at the centre (perspective or orthographic), J Σv Jᵀ + 0.3 px², its inverse, the 3 σ radius, the culls (behind, near/far, off screen with the margin), opacity through the sigmoid. The cut is not applied. Colour goes to the blend as it is; view-dependent colour comes later and will add a gradient to the position.

`cpu.project_train_backward` takes one splat's blend gradients (centre, conic, colour, opacity) back to its parameters, through the conic's inverse (c01 stands for both off-diagonal entries), J Σv Jᵀ (to Σv and, in perspective, to the view position through J), the centre's perspective divide, Σ = M Mᵀ with M = R S, the log scale, the quaternion's matrix and its normalisation. It recomputes the forward's intermediates rather than keeping them, as the GPU kernel will. No gradient flows through the culls, the radius and its clamp (the blend's quad is a hard edge) or the det clamp (never reached: the 0.3 px² filter keeps det ≥ 0.09).

The tests:

| Test | Checks |
|------|--------|
| from a packed splat, `project_train` is `project_splat` | 3,000 random splats on a perspective, an orthographic and the game camera: the same culls, centre to 3e-4 px, covariance and radius to 4e-3. The packed quaternion is f16 and not quite unit; training normalises it, `project_splat` does not. Without the normalisation the two agree to 2e-5 |
| projection alone against finite differences | random upstream gradients on centre, conic, colour and opacity; 1,680 parameters on a close perspective camera (large off-axis terms), the orthographic and the game camera; worst relative error 3.5e-6 |
| end to end | L = Σ w · blend(project(splats)) on 16 x 16 images, sorted by view depth, perspective and orthographic, every parameter of 7 splats in 6 scenes each: 1,176 parameters, none skipped, worst 9.6e-7 |

Each of these breaks fails both gradient tests: the normalisation's gradient left out, a sign in the quaternion's w, the 2 of the Jacobian's 1/tz³ term, the det's c01 factor, the off-diagonal counted twice, the sign of the perspective divide's w term, the log scale without its s, the sigmoid's derivative without (1 − o), the forward without normalising.

## Training blend (GPU)

Stage 3a: the blend's forward and backward on the GPU, in `train.odin`, on the tile lists the viewer's binning leaves (each tile's sorted pairs, far to near). Three kernels in one compute pass:

| Kernel | Does |
|--------|------|
| `from_projected` | the viewer's `Projected` (packed colour and opacity, NDC) to training's float splat (centre in pixels, conic, colour, opacity, radius); the projection's training forward (stage 3b) will write these directly |
| `forward` | one 16 x 16 workgroup per tile, its list near to far in batches of 256: the viewer's fragment rule with alpha clamped to alpha_max, the stop at T < 1e-4; per pixel the image (with the background), the final T and the pair index of its last kept fragment |
| `backward` | the same tiles, each list back to front from the farthest pixel's last fragment; a pixel joins at its own, recovers T by dividing by 1 − alpha, keeps the colour behind it, and adds each fragment's nine gradients (centre, conic, colour, opacity) into its splat's with `atomicAdd` on f32 |

Every pixel adds straight to its splat's sums, as 3DGS does. f32 atomics are the native feature `ShaderFloat32Atomic`, requested when the adapter has it and reported on the `features:` line (Metal with MSL 3.0 and Apple7+, Vulkan with `VK_EXT_shader_atomic_float`); naga allows them on storage buffers only, not in workgroup memory, so a sum per tile first would need a compare-and-swap loop on the bits. Without the feature nothing here is built and the check says so.

`cpu.blend_forward` and `cpu.blend_backward` now walk per-tile lists too (`cpu.blend_lists`, binned with `cpu.blend_extent`, the box of kept pixels in floats), so the CPU reference can do a whole frame; a test checks that every kept fragment is inside its box and in its pixel's list.

`--check` runs the training blend on each frame the tiles check just drew, with a smooth dL/dC of both signs, and compares with the CPU in f64. The synthetic scene's opacities stay under 0.99, so the inside view clamps at 0.9 instead:

```
check train    inside   alpha_max 0.90, 62627 splats, 834945 px stopped, 115179 fragments clamped  |  image vs cpu.blend_forward: max 1.5e-04, 0.000% of channels over 2e-03  |  ok
check train    inside   gradients vs cpu.blend_backward: 0 splats (0.000%) over 1e-02 relative; L2 error centre 1.0e-06, conic 1.9e-05, colour 5.1e-06, opacity 3.4e-06  |  ok
check train    inside   forward and backward: 3004.60 ms (wall, best of 5)
```

A splat counts as over when one of its gradients differs by more than 1% of the larger of the CPU's value and a thousandth of that group's largest; the check fails if more than 0.2% of the splats are over or a group's L2 error exceeds 1e-3. Each of these breaks fails it on every view it can reach: the colour behind without (1 − α), the sign of the centre's y, the backward ignoring a pixel's last fragment, gradient through the clamp, T not recovered, no clamp in the forward (only the inside view clamps), the last fragment one entry off, a colour gradient added into the opacity's slot. The time is wall time from submit to done; lavapipe's is meaningless.

## Training projection (GPU)

Stage 3b: `cpu/train_project.odin` on the GPU, in `train_proj.odin`, one thread per splat in f32. `project` takes each splat's training parameters (`Train_Splat_32`: position and opacity logit, log scale, quaternion of any length, colour; 64 bytes) to the float splat the training blend draws, and a cull code (`cpu.Cull`); a culled splat gets radius and opacity 0. `back` takes the blend's nine gradients of each splat to its fourteen, recomputing the forward's intermediates. Both are indexed by splat, not compacted as the viewer's project pass is.

WGSL builds matrices by columns: `quat_mat` is written in rows as on the CPU and transposed, W is the view's first three columns as they are, J is a `mat3x2` (three columns of two), and a gradient written as gR(i, j) on the CPU is `gR[j][i]` here.

`--check` runs both on the loaded cloud (every k-th splat, at most 500 k, as `cpu.train_splat_from_packed` makes them, with quaternions of length 0.5 to 1.5, opacity 0 and 255 taken half a step inside, and one axis of every other splat 55 times shorter: the synthetic scene has no thin splats, a real capture many) for the orbit, inside, orthographic and game cameras, with fixed random blend gradients, against `cpu.project_train` and `cpu.project_train_backward` in f64:

```
check trainproj inside  300000 splats (every 1), 62628 visible, culls differ 0  |  worst centre 1.5e-03 px, covariance 2.7e-06, radius 2.5e-05, opacity 6.5e-08; 5 over 1e-03  |  ok
check trainproj inside  gradients vs cpu.project_train_backward: 0 splats (0.000%) over 1e-02 relative; L2 error position 2.9e-07, log scale 5.0e-07, rotation 6.9e-07, opacity 2.3e-07, colour 0.0e+00  |  ok
```

The forward fails if more than 1 in 1,000 culls differ or more than 0.2% of the visible splats are over 1e-3 (centre in pixels; covariance, the conic's inverse, and radius relative; opacity over 1e-6); the L2 error is reported per group (position, log scale, rotation, opacity, colour) and must stay under 1e-3. Per splat the gradients are judged as vectors, and no more than 0.2% of the visible splats may be 1% off: position, shape, opacity and colour, shape being the log scale and the rotation together (the rotation times |q|, so both are per unit of relative change). Both come from the same covariance gradient and their f32 error follows its size: a thin splat's long-axis log scale can be a small difference of large terms, a few 1e-5 off next to rotation gradients of 10. Judged component by component, 0.38% of the home capture's splats in the inside view failed on exactly that, with an L2 error of 2e-4. Each of these breaks fails it: the normalisation's gradient left out, a sign in the quaternion's w, the det's c01 factor, the off-diagonal counted twice, the log scale without its s, the sigmoid's derivative (all four views); the perspective divide's w term (the two perspective views), the 2 of the Jacobian's 1/tz³ term (the close inside view only: from afar the term is small); W taken from the view's rows instead of its columns (every line, forward too); the sign of the conic's b in the forward (the forward lines).

## Training step (GPU)

Stage 3c: a whole training step on the GPU, in `train_step.odin`: from training's parameters and dL/dC per pixel to dL/d of every parameter, with nothing read back in between. Eight compute passes, each with a timestamp pair of its own:

| Pass | Does |
|------|------|
| project | `train_proj.odin`'s `project`: the float splat and a cull code per splat, indexed by splat |
| compact | per splat a visible flag and its tile rectangle (from the float extent, `cpu.blend_extent` with the viewer's margin); an exclusive scan of the flags; each visible splat writes its 16-bit depth key (`cpu.depth_key` of the same f32 view depth) and its index to its scanned slot; the count to the sort's and the binning's arguments |
| depth sort | `sort.odin` on the compacted pairs, far to near; the values are splat indices, so everything after works by splat |
| bin | per sorted splat its tile count, a scan, one (tile, splat) pair per tile: the folded binning, dispatched indirectly on the count |
| tile sort | `sort.odin` on the tile number, stable |
| forward | each tile's range, then `train.odin`'s `forward` |
| backward | `train.odin`'s `backward` into the nine sums per splat (option A, f32 `atomicAdd` per fragment) |
| project back | `train_proj.odin`'s `back`: the fourteen gradients per splat |

The compaction is a scan, not the viewer's atomic append: with an append the order of equal keys changes from run to run, and the CPU could only replay the GPU's order. With the scan equal keys keep splat order through the stable sort, so `cpu.train_step` (the same chain in f64: `project_train`, `train_depth_key`, `radix_sort_pairs`, `blend_forward` and `blend_backward`, `project_train_backward`) gets the same order by itself. `train_blend_init_on` builds the blend on buffers it is given (the step's splats, tile lists and gradient sums) instead of the viewer's.

`--check step` (the default group) runs a step for the orbit and inside views (window size; inside at alpha_max 0.9) and the game camera (art size), on the whole cloud when its parameters fit one binding, with the splats `check trainproj` uses (long and short quaternions, every other splat thin) and `check train`'s dL/dC. The checked step is the second of two, so it starts from what a step leaves:

```
check step     orbit    400000 splats (every 1), visible gpu 400000 cpu 400000, culls differ 0  |  keys vs cpu.train_depth_key: 520 differ (0.130%, by at most 1)  |  order: sorted true, stable true, equal to the CPU's sort of the same keys  |  730342 pairs (capacity 1600000)  |  ok
check step     orbit    alpha_max 0.99  |  image vs cpu.train_step on the same keys: max 2.1e-03, 0.000% of channels over 2e-03  |  ok
check step     orbit    gradients vs cpu.train_step on the same keys: 46 splats (0.011%) over 1e-02 relative (position 40, shape 34, opacity 19, colour 16); L2 error position 4.7e-04, log scale 3.3e-04, rotation 3.7e-04, opacity 1.2e-04, colour 9.5e-05  |  ok
check step     orbit    gpu ms (mean of 10): project 9.27, compact 39.34, depth sort 45.22, bin 38.93, tile sort 79.70, forward 439.71, backward 910.78, project back 13.43, total 1576.38  |  wall 1580.29 ms a step  |  cpu.train_step 2187 ms (f64, for scale)
```

The keys are judged on their own: the GPU's f32 `log` puts 0.05 to 0.4% of the synthetic scene's keys one step from the CPU's, and a key a step off moves a splat past the few whose keys it crosses, which changes the blend where they overlap. So the line fails if more than 1% of the keys differ or any by more than one step; the GPU's order must be sorted, stable, and entry for entry what the CPU's stable sort makes of the GPU's keys; and the image and gradients are compared with `cpu.train_step` on those same keys. Gradients are judged per splat as vectors as in `check trainproj` (at most 0.2% of splats 1% off), and each group's L2 error is printed but not judged, unlike `check train`'s and `check trainproj`'s: here the blend draws the GPU's own f32 projection, so a fragment near a hard edge (the quad's radius, the 1/255 cut) can be kept on one side only, and a few splats then carry a whole fragment's difference, which decides the L2 alone. It was 7e-4 for the position on the synthetic scene and 1.2e-2 for the rotation in the home capture's inside view at `--keep 0.5`, with 0.055% of splats off; every break below fails the share instead, the closest at 3%. A pair overflow fails too.

Each of these breaks fails it: the depth key reversed (the keys, every view), the compaction writing the slot instead of the splat (inside and game; in the orbit view every splat is visible and they are the same), the compaction's slots reversed as an unstable append would leave them (order and gradients, every view), the tile rectangle one tile short (image and gradients, every view), the gradient sums not cleared between steps (gradients, every view). Not clearing the ranges between steps cannot be seen: a stale range points at splats binned to other tiles, which the fragment rule drops at every pixel of this one; it only costs time.

The last line is the step's time per pass on the GPU, the mean of ten steps after two; on the M4 Pro at `--keep 0.5` it says where a training step goes, and whether the backward's atomics (option A) need a sum per tile first (B). lavapipe's times are meaningless.

On the M4 Pro at `--keep 0.5` (2.03 M splats), a step takes 37.2 ms in the orbit view, 20.5 inside and 42.6 in the game camera; the backward is 19.5 ms of the orbit's, twice the forward (9.9), and project, compact, both sorts and binning are 7.8 together. Option A stays: a sum per tile first could at best bring the backward near the forward.

## Checks

`--check` compares GPU stages with their CPU references and quits, with exit code 1 if any failed; `--seconds S` runs the viewer on after them. Without `--seconds` (or `--sweep`) the window stays hidden: the checks draw into their own buffers, and a window that handles no events for the half minute the CPU references take looks hung. The groups:

| Group | Checks |
|-------|--------|
| `step` (default) | a whole training step against `cpu.train_step`: orbit, inside, game; timed per pass |
| `fit` (default) | the loss and Adam against `cpu.loss_l1_ssim` and `cpu.adam_step`, a 30-step fit whose loss must fall, timed per pass |
| `trainproj` | training's projection and its backward, splat by splat (four cameras) |
| `train` | training's blend on the viewer's tile frames (runs the tiles too) |
| `tiles` | the tile raster: every variant and the other binning, and their counts (orbit, inside, game) |
| `view` | the project pass (orbit, inside, ortho, game margin, cut, whole), the depth sort, the reproject kernel |
| `all` | all of them |

A bare `--check` runs `step` and `fit`, which take the training chain end to end; name the others (`--check trainproj,train`) to find which stage a failing step breaks, or after a change to the viewer's shaders (`--check all`). A check that passes prints one line (`step` prints its summary and its pass times); one that fails prints every detail line, as `--verbose` does for all. The set-up lines (bounds, limits, surface, upload) are left out under `--check` unless `--verbose`. The last line counts them:

```
check step     orbit    ok  |  50000 splats, 50000 visible, 91281 pairs  |  keys 0.138% a step off, order equal  |  image max 1.6e-03  |  grads 0.018% of splats off, L2 at most 4.4e-04 (rotation)
check step     orbit    gpu ms (mean of 10): project 1.13, compact 5.46, depth sort 6.45, bin 5.18, tile sort 9.32, forward 109.12, backward 185.87, project back 1.69, total 324.22  |  wall 326.18 ms a step  |  cpu.train_step 331 ms (f64, for scale)
…
check: all 3 ok (step) in 28 s
```

Real captures that may be shared: the two samples in [nianticlabs/spz](https://github.com/nianticlabs/spz) (`samples/hornedlizard.spz`, 786 k splats, and `samples/racoonfamily.spz`, 920 k; the repository is MIT-licensed). They fit the sandbox's 128 MiB bindings whole, and `--check all` passes on both: 0.001 to 0.031% of splats off in the step, largest step L2 6e-4. A `.ply` needs a splat's properties (scale, rotation, opacity, colour); a mesh scan or a plain point cloud with only position and colour does not load.

## Loss, Adam and a fit (GPU)

Stage 4, in `train_fit.odin`. Given a `Train_Fit`, `train_step_encode` runs the loss after the forward pass and Adam after the projection's backward, each a timed pass of its own:

- **Loss**: L = 0.8 · L1 + 0.2 · (1 − SSIM) of the step's image against a target, as 3DGS (`cpu.loss_l1_ssim` has the maths and the gradient's derivation): SSIM per channel with an 11-tap Gaussian window (σ 1.5) and zero padding. Four passes over the pixels: the window's horizontal sums of x, y, x², y², x·y; their vertical sums, SSIM, each pixel's share of the loss, (1 − λ)·|x − y| + λ·(1 − S) over N (summed per workgroup, then one f32 `atomicAdd`; summing −λ·S and adding λ at the end left the loss a difference of two numbers near 0.2, 5.5e-7 off a loss of 0.003 on the M4 Pro) and SSIM's partials times dL/dS; the partials' horizontal sums; their vertical sums and dL/dC with L1's sign term. The window is symmetric, so taking the partials back is the same blur. dL/dC goes to the blend's buffer, which the backward reads.
- **Adam**: torch's, without weight decay (`cpu.adam_step`), one thread per splat over its 16 floats; the rates per parameter group are 3DGS's (`cpu.adam_default`: position 1.6e-4 times the scene's extent, log scale 5e-3, rotation 1e-3, opacity 5e-2, colour 2.5e-3), the pads' 0. The bias corrections and 1 − β come from the CPU in f64: 1 − f32(0.999) is 1.3e-5 off 0.001, which the check caught in v. The colour is clamped to [0, 1] after its update (0052): the viewer, sandtable and the exported file hold it in 8 bits, and a colour trained past 1 to make up for a low opacity was clipped there (from points, a fifth of the fixture's splats ended above 1, up to 2.5, and the reloaded file scored 1 dB under the run's last score). Only the first `live` splats are updated (`Train_Fit.live`, `Train_Project.live`: the slots past them are neither drawn nor trained). With `Train_Fit.mcmc` set (training from points), 3DGS-MCMC's terms, as `cpu.mcmc_adam_step`: Adam only for the splats this step's view does not cull (their m and v untouched otherwise), the opacity and scale regularisers added to the gradient, then the noise on the position (`cpu.mcmc_noise`, its normals from a PCG hash of splat and step, so the CPU draws the same).

`--check fit` (with `step`, the default) renders targets from the cloud's own splats for the orbit, inside and orthographic views at half the window's size, then:

- each view's loss against its own target at the splats that drew it must be zero (at most 1e-5): a target taken for the wrong view fails here, though a fit would still lower a loss against any image;
- perturbs the splats (position ±0.002 extents, log scale ±0.2, rotation ±0.05, opacity logit ±0.5, colour ±0.1) and takes 30 steps cycling over the views;
- compares step 1's loss (1e-4 relative) and dL/dC (1e-3 of the largest) with `cpu.loss_l1_ssim` on the same image and target, and the first two Adam steps with `cpu.adam_step` on the GPU's gradients: each parameter to 1e-3 of the CPU's change plus two f32 ulps of itself, m (against the size of its terms, which cancel where the gradient turns) and v to 1e-5;
- each view's loss in the last round must be under 0.8 of its first;
- runs Adam with 3DGS-MCMC's terms on throughout (`cpu.mcmc_default`), every 4th splat at opacity 0.0025 so the noise moves it; the two checked steps go through `cpu.mcmc_adam_step` with the cull codes the GPU read back for each (the inside view culls about 80 k of the synthetic scene's 100 k): a culled splat's parameters, m and v must be the CPU's, i.e. untouched; the noise's position is allowed 1e-3 of the noise's size (f32's log of u near 1 keeps few bits in Box–Muller's radius), and m and v are judged against |g| + |r| per term, r the regulariser's gradient, which nearly cancels a small gradient of the image, with the limit widened by r's share times the step-1 parameter's allowed error (step 2's r comes from it: on the lizard, m from the regulariser alone was 6e-6 to 9e-6 off). The noise runs at 1/1000 of training's here: the comparison is linear in it, and at full size it threw the faint splats of Brush's home cut (many at 1 to 5% opacity) metres a step and the orbit loss rose ninefold on the Mac. Where the image's gradient cancels r to near Adam's eps (1e-15), the step lr x / (|x| + eps) turns on x's last bits and the GPU's r is f32: each step the view saw allows lr eps δx / (|x| + eps)² more (the Mac, Brush's home cut: 19 of 113 M, opacity and log scale, steps a fifth of their rate), with r from the parameters that step started from (it cancels to 1e-6, and a step moves it 1%: taken after the steps, 0054's allowance missed). And where v falls under f32's smallest normal, which Metal flushes to 0 (the Mac: a rotation with g 3e-18), √v̂ may be off by √(FLT_MIN / bc2). A failing comparison prints its first six off (splat, parameter, culls, opacity, scales, GPU and CPU);
- freezes every other splat (`train_fit_freeze`, the mask training on photos uses) for a round more: every frozen splat must keep its 16 floats bit for bit, and free ones must move;
- the live count: with only the first half live, view 0's image must be the image with every splat live and the second half at opacity logit −30 (max 1e-6), and a round of steps must leave the second half bit for bit; run after full steps, so the compaction's flags past the live ones are stale;
- the exposure: view 0's target through gain 0.8, 0.9, 1.1 and offset 0.05, 0, −0.03, with a second photo's exposure already fitted; the GPU's fitted gain and offset and the relative exposure (within 1e-4), loss and dL/dC against `cpu.exposure_fit`, `cpu.exposure_relative` and the CPU's loss on the image through the relative exposure, leaving out channels within 1e-5 of the target (L1's sign there is f32's rounding);
- then times ten more steps per pass.

```
check fit      ok  |  786003 splats, 30 steps over 3 views at 640 x 360 in 42.1 s  |  loss first → last round: orbit 0.0230 → 0.0064 (28%), inside 0.0982 → 0.0187 (19%), ortho 0.0385 → 0.0072 (19%)  |  at the targets' splats 7e-09  |  step 1 vs CPU: loss 4.6e-08, dL/dC 9.9e-05, adam 0.47 of allowed
check fit      gpu ms (mean of 10): project 10.30, compact 42.67, depth sort 31.07, bin 42.07, tile sort 70.64, forward 288.53, loss 44.38, backward 816.91, project back 15.51, adam 15.46, total 1377.55
```

(`hornedlizard.spz` in the sandbox; lavapipe's times are meaningless.) `--verbose` adds the loss of every step. Each of these breaks fails it: SSIM's gradient without the 2 of 2·x·(G*Dxx) (dL/dC 1.1e+2 of the largest, the loss rises), the workgroup sum starting at half its stride (the loss 3.8 times off), the window's horizontal sums one pixel shifted (dL/dC 0.72), Adam's rates one slot shifted (5067 of allowed), every view fitted to the first view's target (the targets' loss 0.21), Adam ignoring the frozen mask (1905 of 2000 frozen splats changed, on the photo fixture's 4000), Adam ignoring the culls (997 of allowed), the noise without its fade (3.9e10 of allowed), the opacity regulariser left out (8342 of allowed), the noise's second draw taken from the wrong slot (2041 of allowed), the compaction's flag kernel stopping at the live count (the stale flags past it: the image 1.0 off), Adam ignoring the live count (176 of 50000 past it changed), dL/dC without the exposure's gain (2.5e-2 of the largest), the GPU's solve without the pull (its exposure 0.64 off), the loss through the photo's own exposure, not the relative (its loss 0.27 off).

## Prune and repair (`--train`)

Stage 5, in `train_run.odin`. `--train N` with `--keep F` repairs what pruning left: targets are rendered from the capture before `--keep` (after `--cut` and `--crop`), and the kept splats are trained against them for N steps, one view a step, the views shuffled every round. Then the viewer opens on the trained splats; with `--export OUT.ply` or `OUT.spz` it writes them instead (a 3DGS `.ply` with SH degree 0, `cpu.write_train_ply`, converted by ospz for a `.spz`) and quits. `--train 0` only judges.

- **Views** (`cpu.train_views`, 96): sandtable's game camera at three heights (0.6, 1 and 1.6 times H), 16 azimuths each, and an orbit ring of 16 yaws at three pitches, all at the game's art size. They frame `--view` when given (its target; H its height, the zoom-in end), else the middle quartiles of the capture at twice their extent: a capture with its surroundings spans 95 m round a 0.9 m lizard at the 2nd to 98th percentiles, and views from outside it see only large far splats, which `--keep` keeps.
- **Every 8th view is held out**; PSNR and SSIM on those, against the full capture, before and after, say whether the repair worked.
- **Rates**: `fit`'s, with the position's falling log-linearly from 1.6e-4 to 1.6e-6 times the extent over the run, as 3DGS's over its 30,000 steps. No densification: the kept splats move, turn, grow and fade, none are added.

On the Niantic samples at 448 x 256 (`--art 224x128 --ss 2`), 300 steps from `--keep 0.35`:

| Capture | Held out, before | After 300 steps | `--keep 0.5`, unrepaired |
|---------|------------------|-----------------|---------------------------|
| `hornedlizard.spz` (275 k of 786 k) | 27.71 dB, SSIM 0.866 | 33.65 dB, SSIM 0.953 | 31.81 dB, SSIM 0.935 |
| `racoonfamily.spz` (326 k of 933 k) | 20.27 dB, SSIM 0.729 | 25.90 dB, SSIM 0.852 | 25.01 dB, SSIM 0.873 |

After 300 steps the lizard's 35% beats its unrepaired 50% on both measures; the raccoons' on PSNR, not yet on SSIM. (Those runs had 56 views: two game heights, 12 azimuths, two orbit pitches.)

The home capture's `--keep 0.5` export (4.06 M), repaired at `--keep 0.35` (1.42 M, 17.5% of the original 8.12 M) for 3000 steps from sandtable's zoom-in end on the M4 Pro, with those 56 views: held out 23.05 → 33.90 dB, SSIM 0.813 → 0.961; training views 39.78 dB; 96 s (32 ms a step). In the game camera at the zoom-in end it draws in 10.0 ms (100 fps; 2.99 M pairs, raster 7.7 ms), against 16.3 ms for `--keep 0.35` of the original unrepaired. The gap between the training views and the held-out ones is why there are now 96.

```
./splatview --keep 0.35 --train 3000 --view $V --export repaired.spz $F
```

**Loading a `.spz`**: ospz decodes an alpha of 255 as `inv_sigmoid(1)` = +inf, and the loader dropped it as not finite: the most opaque splats of every `.spz` (230 of the lizard's, 13,045 of the raccoons'). `pack_splat` now takes an infinite opacity logit as an opacity of 1 (or 0, transparent), and drops only NaN there.

Next (step 2, stage 6): photos with COLMAP's poses (the capture's 676 drone images), and densification.

## Photos' cameras (`--colmap`)

Stage 6 starts here: `cpu/colmap.odin` reads the COLMAP model the collector (go-dockly/missions, `cmd/collector`) leaves in `recon/undistorted`: text, in `sparse/0`, aligned (up and metres, take-off at y = 0) and undistorted, so every camera is a pinhole. `--colmap` takes that folder or the model folder itself. Another camera model is refused: its photos still have lens distortion, and training does not undo it.

- **Frames**: COLMAP's world is the `.ply`'s (RDF) and so are its cameras; the viewer's are RUB. Both turn by C = diag(1, -1, -1), as `pack.odin` turns the splats, so a photo's pose (R, t) becomes the view (C R C | C t).
- **Pixels**: COLMAP's pinhole puts a pixel's centre at its index + 0.5, as the blend does. `cpu.colmap_proj` puts fx, fy, cx and cy into the projection, for the photo at any size; the principal point's offset from the middle goes in the third column (zero for the collector's cameras: home's is 3750 x 2109, f 2811.74, centre 1875, 1054.5).

`--check colmap --colmap DIR` needs no cloud and no window: every point COLMAP triangulated goes through our view and projection of every photo that saw it, and must land where COLMAP saw it. It passes when our mean error is within 5% (plus 0.02 px) of the mean COLMAP reports for the same observations and the signed mean of the differences (an offset; noise averages out) is under 0.1 px in x and y: no limit in pixels, since that is the model's quality, not the conversion's. Photos whose own mean is over 4 px are counted as badly posed (training will leave them out). Home's 676 photos: 1.38 M observations, ours 1.415 px against COLMAP's 1.431 (COLMAP's are from before undistortion), median 1.0 px; one photo, `dji_0006_ee81d53d_000401.jpg`, at 26 px. `cpu/colmap_test.odin` builds a model the way COLMAP does, without colmap.odin's conversion, and shows the check fail without the flip (every point behind its camera), with the rotation transposed (median 675 px) and with the principal point half a pixel off (mean 0.74 px against COLMAP's 0.29; also under noise like home's). With `--check` and `--colmap` together, the colmap check joins the others.

```
./splatview --check colmap --colmap ~/odin/commandos_missions/missions/home/recon/undistorted
```

## Judging against the photos (`--colmap` with `--train 0`)

`photos.odin`. The loaded cloud, rendered through training's step from every held-out photo's camera, against the photo: PSNR and SSIM as `--train`'s. It is the baseline that training on the photos must beat, and it shows which capture lines up with the photos at all.

- **Photos**: the collector's undistorted ones, in `images/` beside the model's `sparse/`, read with `vendor:stb/image` and scaled so the long side is `--photo-size` (default 1920, Brush's `--max-resolution` default; home's 3750 x 2109 become 1920 x 1080), sRGB-correctly (`stb_image_resize2`). The projection follows the scale (`cpu.colmap_proj`).
- **Held out**: every 8th by name, as `brush-splat --eval-split-every 8`; photos averaging over 4 px in the colmap check are left out as badly posed.
- **Tile pairs**: a low drone photo of a dense capture wants more than the step's 4 a splat; the step is rebuilt with a quarter more than the most a photo wanted (`train_step_init`'s `pairs`), so no render is clipped.

In the sandbox, against a scene and photos made without owgpu's code (`python3 tools/photo_scene.py OUT`, numpy and Pillow; a test fixture only, nothing of owgpu needs Python: isotropic splats, COLMAP's pinhole with the principal point off the middle, 3DGS's blend in numpy): 48.6 dB, SSIM 0.997 at the photos' size; the same splats in the wrong frame (y negated) 20.3 dB.

Home's captures against its 85 held-out photos at 1920 x 1080, base colour only: the uncut Brush export `splat/export_30000.ply` (8.54 M) 18.83 dB, SSIM 0.636; `export_30000_cut.ply` 15.72 dB and `export_30000.aligned.ply` (cropped) 15.43 dB, their worst photo (`…_000436`, 6.5 dB) looking at what was cut away. The uncut export is in the photos' frame: Brush trained on the aligned model. 33 s for the 85, at most 21.5 M tile pairs a photo.

**Diagnostics** (for a score under what the capture's trainer would reach):

- `--photo-sh`: judges the render with the `.ply`'s view-dependent colour too (SH degrees 1 to 3, `cpu/sh.odin`, 3DGS's `eval_sh` + 0.5 clamped at 0; worked out per photo on the CPU for the camera's position in the file's frame): the capture as its trainer drew it, against base colour alone as sandtable draws it. The `.ply` must be loaded whole (no `--keep`, `--cut`, `--crop`). Fixture with SH degree 3 (`tools/photo_scene.py OUT sh`): 45.7 dB with SH, 20.6 base colour alone.
- `--photo-dump DIR`: the worst, median and best photo as PNGs: the render, the render with SH (with `--photo-sh`), the photo, side by side.
- Every run counts the splats in view that the clip planes cull (the far plane is `cpu.clip_planes`'s, 40 times the extent).

Scores clip the render to 0..1 first, as a photo is: a colour over 1 (SH can give one) counts as 1. This applies to `--train`'s scores too; training's loss is unchanged.

```
./splatview --colmap ~/odin/commandos_missions/missions/home/recon/undistorted --train 0 $F
```

## Training on the photos (`--colmap` with `--train N`)

`photos_train.odin`, stage 6. The file's splats trained against the photos for N steps, one photo a step, shuffled every round; `--export` (required) writes the result.

- **What trains**: every splat draws, so the neighbours the photos see still cover and colour them, but only those inside `--cut` (`cpu.inside_cut_splat`, as `--export` cuts) train: Adam skips the rest (`train_fit_freeze`; their m and v stay 0). Which splats train is fixed at the start; `--export` writes exactly those, with base colour only (sandtable draws no SH). Without `--cut` everything trains. `--keep` and `--crop` are refused here.
- **Photos**: `photos.odin`'s split; the badly posed left out. All are decoded once, in threads, at the training size as 8-bit RGB (home: 672 at 1920 x 1080, 4.2 GB): a 4K JPEG takes about as long to decode and scale as a step. Each step turns the next photo into the loss's f32 target while the GPU runs this one.
- **Rates**: the capture is already trained, so the position's rate falls log-linearly from 1.6e-5 to 1.6e-6 times the cameras' radius (3DGS's: 1.1 times the farthest training camera from their mean), the tail of 3DGS's schedule; the others are 3DGS's (`cpu.adam_default`). `--photo-lr X` scales every rate, the position's schedule too. Home at x1, 30,000 steps: the loss 0.156 → 0.120, held out 18.83 → 19.18 dB, SSIM 0.636 → 0.593 (its low, 0.563, at step 5,000).
- **Tile pairs**: one forward pass per photo at the start finds the most a photo wants; the step holds 1.25 times that. The log prints the most wanted since its last line, and the end counts any step that went over (its image clipped).
- **Scores**: the held-out photos before, every 5,000 steps and after: PSNR and SSIM over the whole photo, and PSNR over the cut's pixels: those its own splats cover at least half, drawn once at the start with every frozen splat transparent. The frozen neighbours cap the whole photo's gain; the cut is what sandtable gets. Every 8th training photo (home: 73) is scored beside them, whole photo only, with its lead over the held-out photos: a lead that grows means training fits each photo rather than the scene.
- **Checkpoints**: at every score the cut is written beside the export, as Brush keeps its exports: `OUT_5000.ply`, `OUT_10000.ply`, ...; `OUT.ply` at the end (home: about 460 MB each).

- **Exposure** (`--photo-exposure`): each training photo's gain and offset per channel, fitted every step it is drawn: least squares of the render to the photo, pulled toward 1 and 0 (`cpu.EXPOSURE_RIDGE`, 0.01). The loss uses it relative to the mean over the photos fitted so far (`cpu.exposure_relative`), so the average photo is identity and what the photos share stays the splats' to carry; held fixed for the step's gradient (dL/dC is the relative gain times the loss's). Two passes before the loss: `exp_stats` (the sums of C, Y, C², C·Y per channel, positive terms, atomics) and `exp_solve` (one thread, the 2 x 2 system per channel, then the mean over the fitted slots and the relative exposure). Used as fitted (0049), home's offsets took the photos' shared brightness (median +0.075) and the splats went darker: held out −0.91 dB at 5,000 steps, x0.1. On the fixture with every photo 0.06 brighter (held out too) and the training photos also through random gains and offsets, 400 steps: held out 25.78 dB without exposure, 25.76 as fitted (offsets centred on +0.059), 29.02 relative. The scores use no exposure: sandtable draws without one. The log gives the spread of the photos' gains and offsets at each score. On the fixture with its training photos through random gains 0.7 to 1.3 and offsets ±0.08 (held-out photos untouched), 400 steps: held out 25.82 → 28.40 dB without it, → 35.25 dB with it; with the pull at 0.001, 32.72.

- **Baked SH** (`--photo-bake-sh`, with `--train 0` too): before judging or training, each splat's base colour becomes its SH colour (the `.ply`'s, read again: the file unpruned) averaged over the cameras of about 64 training photos evenly spaced by name (all if fewer) that have it in view, inside the frustum between near and far, no occlusion (`cpu.sh_bake_range`, in threads). The higher degrees average to zero over the whole sphere, not over the directions a drone films from; dropped, they take that average with them, and home's renders were darker than its photos. A splat no camera sees takes its colour from the cameras' mean position. On `tools/photo_scene.py OUT sh up` (every splat brighter from above, every photo from above): base colour 16.49 dB, baked 20.09; 200 steps reach 20.56 from base and 20.55 from baked, so on a uniform bias the bake is where training gets to. On `sh` alone (random SH, no direction favoured) baked is level with base (20.41 against 20.62).

Training from COLMAP's points instead of a capture: `--from-points` below.

In the sandbox, the fixture's splats with colour (±0.5 in f_dc) and opacity (±1 logit) noise, 600 steps, only a 3 x 3 m rectangle round the box training (2101 of 4000): held out 25.82 → 27.05 dB, the cut's pixels (18% of each photo) 24.27 → 33.56 dB; the export holds the 2101 `--export --cut` keeps. With no cut, 250 steps: 25.82 → 41.27 dB.

```
./splatview --colmap $C --cut $CUT --train 30000 --export ~/odin/owgpu/home_photos_30k.ply $S/export_30000.ply
```

## Training from COLMAP's points (`--from-points`)

0052, stage 6b: a mission trained without Brush. `--colmap DIR --from-points --train N --export OUT` with no cloud file: COLMAP's `points3D.txt` becomes the starting splats, and densification is 3DGS-MCMC (Kheradmand et al. 2024) with gsplat's MCMC settings, in `cpu/mcmc.odin`. The whole scene trains (no `--cut`: cut the trained file afterwards with `--cut ... --export`) and `--export` writes every live splat.

- **Start** (`cpu.points_to_splats`): each point in the viewer's frame, its colour, a sphere 0.1 times the root mean square distance to its 3 nearest points (a k-d tree, `cpu.mean_sq_dist_3nn`; 3DGS's distCUDA2), opacity 0.5. Over the cap, a random cap's worth. Home: 293,378 points, mean error 1.45 px, mean track 4.7.
- **The cap** (`--max-splats`, default 3 M): every buffer is made for it once and the binding limit checked once (the log prints the adapter's); the first `live` slots draw and train. The tile pairs: 6 per splat of the cap (home's capture wants 2.8), up to the binding limit.
- **Every step**: Adam only for the splats the photo's view does not cull; the opacity and scale regularisers (0.01 times the mean opacity, 0.01 times the mean scale, over the live); after the update, noise on the position: Σ ε times the position's rate times 5e5, faded by sigmoid(−100 (o − 0.005)), so only the nearly transparent wander. The colour stays in [0, 1].
- **In a world of radius 1** (0054): gsplat trains with the cameras scaled to about radius 1, and its settings are for that world. The noise is a rate times a covariance, so in metres it is gsplat's over R² (R the cameras' radius, `cpu.mcmc_noise_factor`), and the scale regulariser is on s / R (`cpu.mcmc_scale_reg`). Without it, home (R about 37 m) had about 1,000 times gsplat's noise for its splats: from the cap on, 2.65 M of the 3 M splats were dead at every refine, each live one copied about 8 times into nearly transparent copies that the noise threw away again, and held out levelled off at 17.43 dB (30,000 steps, 20 min; Brush held out, 2 h: 17.82 base colour, 18.89 with its SH).
- **Refine** (`cpu.mcmc_refine`), every 100 steps from 500 to 5/6 of the run (25,000 of 30,000): the live splats' parameters and Adam's moments are read back with room for what is added; every dead splat (opacity ≤ 0.005) is moved onto a live one picked by opacity (with replacement); then 5% of the live are added the same way, up to the cap; written back. A splat picked k times is split into k + 1 that draw what it drew (`cpu.mcmc_relocation`): opacity o' with 1 − (1 − o')^(k+1) = o, and its scale times o over Σ_j C(k+1, j) (−1)^(j+1) o'^j / √j, which keeps the integral of the composited 1-D profile. Picked splats and their copies start with m and v at 0. From 293 k points at 5% a refine, home reaches 3 M after about 48 refines (step 5,300).
- **Why splats die** (0055): every log line of refines gives, of the dead, the share Adam never updated since they were made (m and v still 0) and the share at the relocation's floor (made dead, not driven there); of the splats made, the share under opacity 0.01, and the sources picked more than 50 times (their copies too opaque); and the live's opacity at 10, 50 and 90%. `--mcmc-opacity-reg X` and `--mcmc-noise-lr X` set the opacity regulariser and the noise (0: off) for experiments. Home, both runs (0052, then 0054's radius): from the cap on, 2.707 M of 3 M dead at every refine, to four digits the same, so the noise does not decide it. 0055's log found it: one source picked 161 k times by step 1,500 and 2.2 M by 5,000, and the opacity quantiles out of order: a NaN among the weights made the running sum NaN, every pick went to the last candidate, its copies (opacity for 51 at most: 94% under 0.01) died at the next refine, and by step 5,000 the live were copies of one splat. Since 0056 a splat with any part not finite (position, opacity, scale, rotation, colour, or Adam's m or v) is moved like the dead and never a source, and the log counts them by part.
- **Where the NaN comes from** (0057): Adam skips a splat whose gradient is not finite (its parameters, m and v stay as they are) and counts those splat-steps by part; it keeps the first one's parameters, its nine blend gradients and its gradient. A second count and record catch a splat whose gradient was finite but whose parameters were not after the update or the noise (log scale 100: the scale regulariser's gradient is +inf, m and v inf, the step inf/inf). Every refine log line gives the counts as `train:   nonfinite:`; the first record and the end of the run print the replay (`cpu/nonfinite.odin`): the projection's backward for that splat with the camera of its step, term by term in f32 and in f64, and the cause: the blend's backward (its gradients arrive not finite), an f32 overflow (f32 not finite, f64 finite, at the named term), a degenerate splat (not finite in f64 too), or a GPU that differs from the replay. The NaN test is on the bits: Metal compiles with fast maths, where `x != x` may fold away. Colour's count matters: the colour clamp turns a NaN colour into 0 on Metal, so a colour that was never counted as broken proves nothing. `check fit` writes a NaN into one splat's gradient and log scale 100 into another's parameters: the first must keep its parameters, m and v bit for bit and be record A, the second record B (it fails if the skip's `return` is removed). Tests (`cpu/nonfinite_test.odin`): the f64 replay against `project_train_backward`; a huge scale overflows f32 at det and not f64; a zero quaternion is degenerate at q / |q|; NaN blend gradients name the blend; the record parses.
- **The NaN's source** (0058): 0057's first record on home (step 70, an ordinary splat: 2.5 cm, opacity 0.64) had its blend gradients already NaN, colour red and green finite and blue NaN: dL/dC's blue channel was not finite at a pixel. SSIM's gradient divided by a2 = 2 cov + C2, which crosses zero where render and photo are anticorrelated; at exactly 0 the term S (2 my / a2) is 0 x inf. `cpu.ssim_partials` (and the GPU's `ssim`) write S / a2 and S / a1 as a1 / (b1 b2) and a2 / (b1 b2); nothing divides by a2. Before it: 7,067 splat-steps skipped in 6,000 steps (0 made by the update), the refine's broken count 0 with 0057's skip. Test: the partials finite and continuous at a2 = 0 (with my 0 too), equal to the old form elsewhere; it fails with the old division.
- **SH beside the colour** (0059, `--sh-degree N`, 1 to 3): seen from the game camera, the base-colour runs from points had haze and blotches (on home: a blue floater above the house, white smears on the roof): light that changes with the angle, painted with semi-transparent splats near single cameras. With `--sh-degree`, each splat trains 15 coefficients a channel beside its colour (degree one higher every 1,000 steps, at the colour's rate / 20, as 3DGS), in four kernels beside the step (`train_sh.odin`: the colour after `project`, its gradient after `back`, Adam, the refine's copies); at the end they are baked into the base colour over 64 training cameras, as `--photo-bake-sh` does for a file's SH, and the held-out photos are scored before and after the bake (`train: baked`). The checkpoints are not baked. The direction's gradient into the position is left out. `check sh` (in a bare `--check`): the colour and both gradients against `cpu/sh_train.odin` in f64 from inside the scene (most splats culled), Adam at degree 2, the refine's copies; it fails with one sign of the GPU's basis flipped. Tests: the backward against central differences, the basis against `sh_colour`, the degree schedule, the bake, the refine's moves.
- **Rates**: 3DGS's whole schedule: the position's from 1.6e-4 to 1.6e-6 times the cameras' radius, the others `cpu.adam_default`; `--photo-lr` scales them.
- **Tests** (`cpu/mcmc_test.odin`): the k-d tree against brute force; the frame, colour and size of the start; the relocation's opacity and integral (numerically, k + 1 up to 51); a refine moving every dead splat, growing by 5% to the cap, every split splat's copies compositing to its opacity, their moments cleared; `mcmc_adam_step` equal to `adam_step` with nothing added and leaving a culled splat alone; the noise's normals and fade; the colour clamp. Each fails when its code is broken: the k-d tree's far side pruned on the nearest instead of the third (456 of 3000 off), the relocation without its 1/√j (the integral off), the refine not splitting the source (120 off), Adam ignoring `visible`, the noise without its fade, the colour without its clamp.

On the photo fixture (`tools/photo_scene.py`: 572 grey points, 16 photos at 480 x 270), cap 6,000, 1,500 steps: held out 9.63 → 26.19 dB, SSIM 0.452 → 0.901, the training photos 1.95 dB above; 572 → 802 live after 7 refines (136 dead moved, 230 added, 1 ms a refine). The exported file, judged again with `--train 0`, 26.20 dB (before the colour clamp: 26.33 at the end of the run, 25.30 reloaded).

```
caffeinate -dims ./splatview --colmap $C --from-points --train 30000 --export ~/odin/owgpu/home_points_30k.ply 2>&1 | tee ~/odin/owgpu/train_points_30k.log
```

## Brush's recipe (`--recipe brush`)

0060 onwards: `--from-points --recipe brush` trains with Brush's recipe as ArthurBrussee/brush `main` has it at `28ee6ee` (16 Dec 2026; `crates/brush-train/src/{config,train,splat_init}.rs`), ported a piece per patch. Since 0066 it is `--from-points`' default (`--recipe mcmc` keeps gsplat's 3DGS-MCMC, above); only the Mip-Splatting 3D filter is left to port. The constants and the CPU reference are in `cpu/brush.odin`. The brew `brush-splat` that trained home is 0.3.0 (Sep 2025), whose recipe differs again: home's Brush export is not a run of this recipe.

| Piece | Brush | Patch |
| --- | --- | --- |
| Rates | position 2e-5 → 2e-7 of the splats' 80% box's median side, exponential, the box again after every refine; log scale 5e-3, rotation 2e-3, opacity 0.012, colour 2e-3 on SH's DC (2e-3 SH_C0 = 5.64e-4 on owgpu's RGB), SH bands 2e-4 from step 1 | 0060 |
| Start | spheres of half the mean distance to the 2 nearest points, in [1e-3, 0.1 of the points' 75% box], opacity 0.5, identity | 0060 |
| Adam | every splat every step, the culled with a zero gradient | 0060 |
| Noise | every step, the view's splats: N(0, I) × (1 − o)^150 × position rate × 50, within ± the box's side; no opacity or scale regulariser | 0061 |
| Refine record | per splat: the most a step's Σ \|∂L/∂xy\| (in pixels) / the pixel's final alpha reached, steps seen, the largest on-screen extent | 0062 |
| Refine | every 200 steps to 95% of the run: prune (opacity < 1/255, scale or centre past 100× the box, not finite), replace the pruned by splats sampled by opacity × seen; grow to step 15,000 by 25% of those over 0.0025 of the record, sampled by it; split along the long axis, ± offset, opacity 1 − (1 − o)^(1/√2), moments cleared; force-split splats wider than half the image; opacity − 0.004 (1 − t) | 0063 |
| Background | black ± 0.1 random per step | 0064 |
| Mip-Splatting 3D filter | a per-splat scale floor at 0.32 px of the nearest training camera, folded into scale and opacity at render and baked at export | next |
| SH's Adam | Adam-mini: one second moment a splat, the mean of g² over its whole row (the DC and the bands up to the degree), every coefficient stepped by it | 0065 |
| Not ported | the 0.999 alpha cap, LPIPS (off by default) | |

- **Rates** (0060): `cpu.brush_adam` and `cpu.brush_lr_position`. The box is `cpu.brush_bounds` (Brush's `bounds_from_pos`: per axis, the values at indices (1 − p) / 2 n and (1 + p) / 2 n, in f32 as Brush's, by quickselect: 3 M positions take a few ms) and `cpu.brush_median_size` (the middle side), over the live splats at the start and after every refine (still MCMC's, every 100 steps). The log gives the box at the start and at each refine line (`train:   Brush's box`). `--photo-lr` scales every rate.
- **Start** (0060): `cpu.brush_points_to_splats`, from `cpu.nearest3_sq` (the k-d tree's 3 nearest, factored out of `mean_sq_dist_3nn`).
- **Adam** (0060): `Train_Fit.mcmc.visible_only` off (Adam's time per step on the Mac is worth a look in the next run's log).
- **Noise** (0061): `cpu.brush_noise` and the Adam kernel's `noise_kind` 1 (`Mcmc.brush_noise`, with `noise_clamp` the box's median size, set every step). It runs after the update, for the splats the view does not cull, faded by the opacity the forward drew with (before the update), (1 − o)^150 by squaring on both sides; the normals are MCMC's (`cpu.noise_normal3`). Unlike MCMC's it is not shaped by the splat's covariance: a faint small splat moves as far as a faint large one, so Brush's faint splats explore much more. MCMC's opacity and scale regularisers are off (`--mcmc-opacity-reg`, `--mcmc-noise-lr` still set them, for experiments). `check fit` adds `brush noise`: one step from view 0 with every rate 0, so only the noise moves a position, at a rate that puts the faint splats' noise at a hundredth of the extent and the clamp at a third of that: a culled splat must keep its position bit for bit, a visible one move by `cpu.brush_noise` within 1e-3 of the noise's scale (rate times fade: f32's Box–Muller is off absolutely, not relative to the draw) and two ulps. Lizard, lavapipe: 294 k of 757 k visible moved (the others below f32's step), 398 k axes clamped, worst 0.25 of allowed; it fails with the fade at x^142 (4309), without the clamp (4408), and with the culled noised (7,300 moved). The fixture: 23.42 dB held out (0060: 23.24).

- **Refine record** (0062): `train_refine.odin`, `cpu.brush_refine_weight`, `cpu.brush_screen_extent`, `cpu.brush_record_gather`. The blend's backward adds, for every fragment its alpha_max does not clamp, |dL/dcentre × (w, h)| over the pixel's final alpha (at least 1e-5) into the splat's slot of `refine_step` (`Train_Blend.refine_on`, binding 9; cleared before the backward); after the projection's backward, `gather` folds the step into a vec4 per splat: x the most a step gave (a max, as Brush's `refine_weight_norm`), y the steps whose view saw it, z the most of its on-screen half size over the image's, where its alpha falls to 1/255 (√(2 ln(255 o) Σxx) / w and the same on y). A weight not finite counts as 0, a huge one is held at 1e32. Owgpu's loss is the same mean over 3 w h channels as Brush's, so the weight's scale and Brush's growth threshold (0.0025) carry over. `--recipe brush` keeps the record and, at every refine line (every 10 refines), prints what Brush's refine would see: `train:   Brush's record: … seen | weight 50/90/99% … | over 0.0025: N (would grow N/4) | wider than 0.5 of the image: K`; the record is cleared at every refine. The refine that acts on it is 0063. `check step` (every view) runs two equal steps with the record on and compares: the step's weight against `cpu.train_step`'s (blend_backward's, 1e-2 relative, 0.2% of splats allowed over, as the gradients), the record after the two steps (the step's weight within 1e-3 above: the atomics' order moves a sum's last bits between two equal steps, a sum would be twice it; seen 2; culled all 0) and the extent against the CPU's projection (1e-2). Lizard, lavapipe: worst weight 3.2e-3 (orbit), 7.1e-3 (inside), 1.4e-2 (game, 4 splats over); extent at most 4.1e-5. It fails with the weight not over the alpha (inside: 1,598 over; the orbit and game views are nearly opaque everywhere, so only the inside view sees it), with the record a sum (84,195 off) and with ln(25 o) for ln(255 o) in the extent (every splat off). On the fixture, 2,500 steps: at step 1,500, weights 50/90/99% 0.030 / 0.17 / 0.51, 727 of 884 over the threshold, 18 wider than half the image (a coarse scene: home will say more).

- **Refine** (0063): `cpu.brush_refine`, `cpu.brush_split`, `cpu.brush_sample`, run by `photo_brush_refine` after the step Brush calls iter s (0-based) when s is a multiple of 200, not 0, and at most 95% of the run; growth while s is under 15,000 (or the run). The parameters, Adam's moments and the record are read back a buffer at a time (at the 10 M cap one of three is 640 MB), refined, written back; the record is cleared; then the box (`photo_brush_box`, the splats' 80% box) for the next refine's prune and for the position's rate and the noise's clamp. In order: prune (opacity under 1/255; a scale, or the centre's distance from the box's centre on any axis, past 100 times the box's largest half side; anything not finite); replace as many as were pruned, sampled without replacement by opacity among the splats seen since the last refine (Efraimidis–Spirakis keys, as Brush's `sample_weighted`); every seen splat wider than half the image, up to the cap, in index order; grow a quarter (rounded) of the seen splats over 0.0025, less the pruned, up to the cap, sampled by weight (a splat already picked splits once); split each picked splat into itself and a child (each axis's scale times k = 1 − (s²/max s²)(1 − k_max), k_max = min(1/√2, 0.5 / its extent), the two offset ∓ R √(1 − k²) s, opacity 1 − (1 − o)^(1/√2) clamped to [1/255, 1 − 1/255], the child's rotation normalised, both moments cleared); then every opacity less 0.004 (1 − s / steps). Brush removes the pruned and appends; owgpu puts the children into the pruned slots first, so no live splat moves and 0059's SH copies stay plain copies (their moments are cleared at both ends, as Brush clears the split splats'). Slots left over (fewer children than pruned) wait as free slots at logit −30 and are not exported. The cap defaults to Brush's 10 M with `--recipe brush` (`--max-splats` sets it; the log prints the adapter's binding limit). Every 10 refines: `train: refine (Brush) at step …: splats (slots, free) | pruned by reason, replaced, oversized split, grown | over the threshold | box, position rate | ms`, and 0062's record line before it. Tests (`brush_split_geometry`, `brush_sample_weighted`, `brush_refine_counts`): the split of a long splat, an oversized one and a turned one; sampling distinct, weighted, never a zero weight; a refine's four prune reasons, replacements into the pruned slots, the oversized, growth's count (a quarter of 20 over, less 4 pruned: 1), the cap, the growth stop, cleared moments, the decay, the schedule. They fail with growth not less the pruned, with the children appended, without the decay and with every axis split by k_max. On the fixture (cap 6,000, 1,500 steps): held out 27.74 dB, SSIM 0.922 (MCMC 26.39 dB, 0.903; 0062's mix 23.41), 2,349 splats (MCMC 802); 7 refines: 2 pruned, 10 oversized split, 1,767 grown.

- **Home, 0063** (30,000 steps, cap 10 M, no SH, 56 min, 111.7 ms a step): held out 19.05 dB, SSIM 0.595 (MCMC from points 18.72; Brush 0.3.0 held out 17.82 base colour, 18.89 with its SH); the training photos 3.19 dB above. The cap is reached at step ~14,000 (Brush 0.3.0's home: 8.54 M); the record's median weight falls from 2.5e-3 to 0.9e-3, the share over 0.0025 from half to an eighth; prunes (all by opacity, the decay's) peak at 46 k a refine around step 13,000. From the cap on, the oversized cannot split (no budget, as in Brush), and the splats wider than half the image rise from 368 (step 2,000) to 7,681 (28,000). A refine takes 1.3 s at 10 M (2 GB read back).
- **Background** (0064): `cpu.brush_background`, every step under `--recipe brush`: black plus U(−0.1, 0.1) a channel, clamped to [0, 1]. Where the splats leave a pixel short of alpha 1 the background shows, so a hole costs loss whatever its colour. The scores use the viewer's fixed background (16, 14, 20) as before. Test (`brush_background_draws`): in [0, 0.1), half the draws 0, mean 0.025, channels apart. The fixture falls to 25.45 dB (0063: 27.74) because its photos show owgpu's own background where nothing is (`tools/photo_scene.py` composites onto (16, 14, 20)): a fixed background got those pixels for free. Home's photos have no empty pixels.

- **Home, 0063 with `--sh-degree 3`** (103 min, 206 ms a step): held out with its SH drawn 19.26 dB, SSIM 0.607 (Brush 0.3.0's SH: 18.89 dB); baked into base colour, the exported file, 17.35 dB, 0.549 (Brush's base colour 17.82, ours without SH 19.05). From the game camera it looks close to Brush's: the haze and floaters of the run without SH are mostly gone (view-dependent light painted by faint splats near single cameras, which the SH holds instead). Left: a smoky streak over the main roof, a few dark blobs at the bottom-left edge, and the bake's 1.9 dB (Brush's own drop to base colour is 1.1 dB). The SH there ran at Brush's schedule (degree 3 from step 1, bands at 2e-4) with full Adam; 0065 brings Brush's Adam-mini.
- **Adam-mini** (0065): `train_sh.odin`'s `sh_adam_mini`, `cpu.brush_sh_adam_mini`, under `--recipe brush` with `--sh-degree`. Brush keeps a splat's colour as one row of (degree + 1)² × 3 coefficients, the DC first, and one second moment a row: the mean of g² over the row, so the base colour's gradient (the largest) sets the scale of every band's step and the bands move far less than with an Adam of their own. owgpu's base colour is RGB (base = SH_C0 dc + 0.5): the row's v takes SH_C0² g² for it, the base moves by SH_C0² × 2e-3 × m / (√v + eps) (its m in RGB), the bands by 2e-4 × m / (√v + eps); the colour is clamped to [0, 1] after, as always. A thread a splat, every splat (Brush's dense Adam); a gradient not finite in the row skips the splat. The main Adam's colour rate is 0 then. Under it the SH's 45 v slots hold the shared v in slot 0 and the base colour's m in 1–3; a refine's copies clear them, as Brush clears the split splats' moments. `cpu.brush_sh_adam_mini` is tested against Brush's own form (a 16 × 3 row in SH units, five steps: the base follows SH_C0 dc + 0.5 and the bands match to 1e-12); `check sh` adds two Adam-mini steps at degree 2 from zero moments against it (lizard: 6.1e-8, v 3.9e-7 relative, 1,382 base colours moved, none above the degree). It fails with the mean over 48 at degree 2 (3.3e-3), with the base's g² in RGB (3.3e-3) and with the base's rate without SH_C0² (0.11). Without `--sh-degree` the colour keeps owgpu's Adam (Brush's degree-0 row would share v over the three channels: not ported). Fixture, `--sh-degree 3`: 25.62 dB with SH, 24.97 baked (no view-dependent light there to hold). Also in 0065: the SH log line under `brush` says its schedule, and `--colmap` refuses a value starting with `--` (an empty `$C` made `--from-points` the folder).

- **Home, 0065** (`--sh-degree 3`, stopped at step ~21,000 by a flat battery): held out with SH drawn 18.29 / 18.76 / 19.12 / 19.31 dB at 5,000 / 10,000 / 15,000 / 20,000 steps, 0.03 to 0.13 dB above 0063 with full Adam at each; the training photos' lead 3.17 dB (3.36). The baked score is still to measure: a whole run.
- **Default** (0066): `--from-points` trains with `--recipe brush` unless `--recipe mcmc` is given; the cap follows (10 M, or 3 M with mcmc). The `photos:` line names the recipe.

On the photo fixture (`tools/photo_scene.py`, cap 6,000, 1,500 steps), MCMC against this patch's mix: before training 9.63 against 14.78 dB (Brush's larger start covers more), after 26.39 against 23.24 dB, 802 live both (MCMC's refine). The mix is not a recipe: Brush's position rate is 13 times smaller here (2e-5 of an 8 m box against 1.6e-4 of a 13 m radius) and its colour's 4.4 times, and they are tuned for its own refine, which is not in yet. No run on home until the refine is.

Tests (`cpu/brush_test.odin`): the box against a sort (Brush's indices for 100 values at 0.8 worked by hand: 9 and 90), the schedule (2e-5 at step 1, 2e-7 one step past the last, the geometric mean half way, a one-step run held), the rates, the start on a lattice (0.5 between neighbours 1 apart, the far point clamped to 0.1 of the 75% box's side, the frame, colour and opacity). `brush_refine_weight_one_pixel`, `brush_extent_scan`, `brush_record_steps` (0062): on a 1 x 1 image the weight is the centre gradient (finite-differenced in `blend_test`) times (w, h) over the alpha; the extent against a scan of the ellipse where alpha is 1/255; the record a max and a count, not finite to 0, huge to 1e32, the culled untouched; they fail without the alpha, with the pixel's T taken after the walk, with ln(o) and with a sum. `brush_noise_terms` (0061): the fade at 0, 0.01, 0.05 and 1, the clamp, the draw, and `mcmc_adam_step` noising only the view's splats by the opacity before the update; it fails with x^148, with a culled splat noised and with the fade taken after the update. They fail with the scale over 2 instead of 4 (0.70 against 0.5), without the clamp (13.0 against 0.7) and with the decay over steps − 1 (half way off); computing the box's indices in f64 passes at these sizes.

## Code

| File | Holds | Tests |
|------|-------|-------|
| `cpu/` | everything that runs without a GPU: the `.ply` header parser and streaming loader, conversion and packing, pruning (crop and keep), the CPU references of the project pass, the radix sort, the soft draw and the raster's fragment count, training's blend and projection and their gradients, the COLMAP reader and the photos' cameras, a whole training step (`cpu.train_step`), the loss (`cpu.loss_l1_ssim`) and Adam (`cpu.adam_step`), the orbit camera and the game camera (sandtable's controls, cull margin and re-sort rule), look-at, WebGPU projections (clip depth 0..1, x/y identical to raylib's), sandtable's clip planes, frame-time statistics | `odin test cpu` |
| `gpu.odin` | instance, adapter, limits, features, device, error callbacks, surface format and present mode | on the Mac |
| `grid.odin` | the grid and axes: one pipeline, one uniform buffer | on the Mac |
| `splats.odin` | the splat storage buffer and its upload; for now the point pipeline that draws the centres | on the Mac |
| `check.odin` | `--check`'s groups, its quiet output and the summary line | |
| `colmap_check.odin` | `--check colmap`: COLMAP's points through the photos' cameras | `--check colmap` |
| `photos.odin` | the photos (load, scale, held out, badly posed) and `--train 0` against them; `--photo-sh`, `--photo-dump` | `--colmap --train 0` |
| `photos_train.odin` | `--colmap --train N`: training on the photos, the cut's splats only, held-out scores whole and in the cut; `--from-points`: from COLMAP's points, densifying (its refine) | `--check fit` (the mask, the live count, MCMC's Adam) |
| `cpu/brush.odin` | `--recipe brush`: Brush's rates, their schedule, its box and its start (0060), its noise (0061), its refine record's weight, extent and gather (0062) | `odin test cpu` |
| `train_refine.odin` | Brush's refine record on the GPU: the gather after each step (0062) | `--check step` |
| `cpu/mcmc.odin` | `--from-points`: the starting splats (k-d tree), 3DGS-MCMC's Adam terms (`mcmc_adam_step`, the GPU's reference) and its refine (relocate, add) | `odin test cpu` |
| `cpu/sh.odin` | view-dependent colour (SH 1 to 3) read from a `.ply` and evaluated per camera, for judging only | `odin test cpu` |
| `project.odin` | the project pass, the game camera's reproject kernel, GPU timing, `--check` | `--check` |
| `game.odin` | the game camera's art target, the upscale over the window, the reproject check | `--check` |
| `sort.odin` | the GPU radix sort and its check | `--check` |
| `scan.odin` | GPU exclusive prefix sum in levels | via the sort and tile checks |
| `tiles.odin` | the tile rasteriser, its counting build and tile lengths (`--stats`) and their checks | `--check` |
| `train.odin` | training's blend on the GPU: forward and backward on the tile lists, f32 atomics, and its check | `--check` |
| `train_proj.odin` | training's projection on the GPU: forward and backward per splat, and its check | `--check` |
| `train_run.odin` | `--train`: targets from the capture before `--keep`, the repair, PSNR and SSIM on held-out views | |
| `train_fit.odin` | training's loss (L1 + SSIM) and Adam on the GPU (with a per-splat frozen mask), hooked into the step; the fit check | `--check` |
| `train_step.odin` | a whole training step on the GPU: project, compact, depth sort, bin, tile sort, blend forward and backward, back through the projection, timed per pass; its check against `cpu.train_step` | `--check` |
| `draw.odin` | the hardware Gaussian draw, soft and crisp, and the depth target | on the Mac |
| `spz/` | `.spz` loading and export through ospz (the one package with a dependency) | `odin test spz` |
| `tools/synth/` | the synthetic scene generator | |
| `main.odin` | flags, window, input, frame loop, readout | on the Mac |

```
odin test spz   # 3: a .spz loads as the .ply it was made from (2000 random splats, turned and stretched); a .spz cut loads as exactly the points of the whole the cut keeps, and ply_to_spz converts as ospz's cli; --keep 0.4 of a .spz loads back as the viewer's 800
odin test cpu   # 65: trained splats through a .ply and the loader, the 96 training views frame the centre; the loss's gradient against finite differences, a loss of zero on the same image, Adam on a quadratic; a training step's order (the depth keys', ties in splat order, given keys sorted by instead) and its gradients against finite differences of its own image; the training blend's tile lists (every kept fragment inside its box and in its pixel's list); the training projection (from a packed splat it is project_splat's on three cameras; its gradients alone and chained with the blend's against finite differences); the training blend (without the clamp it is the viewer's draw; every gradient against finite differences on overlapping splats, a background, the 0.99 clamp and the stop at T < 1e-4); --crop and --keep exported (the file loads back as the viewer's splats, ties included, at 0.5, 0.35 and 1; the header names them); how pairs spread over tiles (quantiles, the heaviest 1%); the fragment count's reference (a pixel opaque after 14 entries stopping the batch, 256 or 64 loaded, a list never opaque loaded whole; one small splat walked by its 4 x 4, 8 x 8 or whole tile's pixels, sub-tile masks at a pixel centre's edge); the export (only the kept records, byte for byte with a property the viewer never reads, the header's count and comment, what the loader drops left out, the file loading back), whole splats (a faint streak across the edge gone, a small splat beside it kept, an invisible one by its centre, the extent along y, the flag); the cut as a volume (the top and bottom kept, above and under gone, the heights staying apart, the argument with heights round trip), a world point to the window and back; the cut: axes along the view, rectangle against ellipse at a corner, any height kept, drawing from corner to corner, moving from inside, resizing an edge with the opposite one fixed and a corner both, a click not making an empty cut, the --cut argument round trip; pruning: a concave footprint at any height, exactly the share kept and in order (ties included), importance by opacity and the two largest axes, the footprint argument parsed and refused; a ground point shown in the window and picked back from there; the game camera: sandtable's framing, the window showing view height and centred at any turn, the target covering the window, the pan holding the ground under the cursor, the controls and their clamps, the re-sort at 2.30° of azimuth (not 2.25), 2% zoom and half the margin of pan, the margin cull and the reproject's keeping of splats off the target; the box of kept pixels holds every pixel the soft draw keeps (3000 random splats) and is tighter than the quad for most; tile rectangles cover every quad pixel (on borders, off the target), the reference rasteriser (one splat, order, far-to-near equal to front-to-back); radix sort equal to a stable comparison sort (random keys, many duplicates, 16 and 24 bits), depth keys back to front; projection of a round splat (3σ, conic) and an elongated one turned, orthographic size, the four culls, radius clamps, depth keys; header in Brush's order and in any other with extras, 12 refused headers, values through conversion, the frame change against covariances, a 200 k file across chunk boundaries with drops and a truncated copy; look-at, orbit round trip and controls, sandtable's framing and clip planes, perspective and ortho depth 0..1, quantiles as sandtable's bench
```
