# The viewer

A frame is five compute passes over storage buffers, nothing read back between them. Times are for the full 8.54 M-splat capture in the orbit view on the M4 Pro.

| Pass | Does | Time |
|---|---|---|
| Project (`render/project.odin`) | sandtable's vertex-shader maths per splat (+0.3 px², 3σ; `--footprint brush`: to alpha 1/255, no cap, as training), its culls, survivors appended | 2.9 ms |
| Depth sort (`render/sort.odin`) | 16-bit log-depth keys, stable LSD radix sort, 4-bit digits (wgpu offers no subgroups on the M4 Pro) | 4.9 ms |
| Bin (`render/tiles.odin`) | one (tile, splat) pair for each 16 x 16 tile a splat's box of kept pixels touches | 7.5 ms |
| Tile sort | the same radix sort on the tile number | 7.1 ms |
| Raster | one workgroup per tile, batches of 256, sixteen 4 x 4 sub-tile lists, front to back, stops when opaque (`b256s4`, the fastest of nine variants) | 32.1 ms |

The raster costs about 2.3 ns / tile pair in every view, so fewer splats is the lever: 16.7 ms fits about 3 M splats into view. Hardware quads (`--draw gaussians`, for comparison) cost about 8 ns a splat at any size, which is why the tiles replaced them.

- **Load** A binary little-endian 3DGS `.ply` is streamed in 64 Ki chunks & packed to 32 bytes a splat frame (RUB). A `.spz` goes through ospz into same packing. A NaN field drops the record & opacity under 1/255 drops the splat.
- **Game cam** (`--camera game`). It is orthographic view into a 448 x 256 art target at supersampling 2, with its cull margin & re-sort rule (every 2.30° of azimuth, 2% of zoom or half the margin of pan). Between re-sorts a `reproject` kernel moves the sorted splats in place.
- **View-dependent colour** (`cpu/sh_view.odin`, `render/project.odin`). A `.ply` or `.spz` with SH is drawn with the colour each angle sees, up to degree 3: 56 bytes a splat, worked out per visible splat in the project pass. `H` switches it, `--no-sh` leaves it out. The game cam always draws base colour, as sandtable does.
- **Tour** (`--tour`, `T`, `cpu/tour.odin`). The orbit cam flies round the `--cut` (or the scene) by itself: an oval half following the cut's shape, half a circle framing all of it; speed, distance, height (18° to 32° up) & aim drift on sines of unrelated periods, so no lap repeats. A drag or the wheel takes over; after 12 s untouched it glides back onto the rail from where you left it. Turns on `--vsync`.
- **Prune** (`--crop`, `--keep F`). `--keep` keeps the share F with the highest opacity × footprint.
- **Clean** (`--min-opacity O`, `--max-size M`, `cpu/prune.odin`). Drops splats fainter than O & those longer than M metres (the blobs that stand in for sky), before `--keep`; `make` uses 0.05 & 2 m. `--attached M` then keeps only the largest piece of the scene that hangs together, over gaps under M metres (`make`: 0.75 m): sky & background that training hung in the air go. On two made scenes, seen from places no photo was taken, it gained 0.3 dB with much haze & lost 0.03 dB with hardly any. Dropping splats that few photos saw was tried & lost in both: it takes surface first.
- **Cut** (`--cut`, `B`). A box or cylinder on the ground keeps the splats inside, by centre or (`contain`, `I`) by their whole visible extent. Drawn in the game cam, it is applied in the project pass for both cams, as are the limits of `Clean` when [the interface](gui.md) hides haze.
- **Click to remove** (`E`, `cpu/pick.odin`, `viewer/eraser.odin`). The splats stay in memory (32 bytes each) with a byte of marks each, of which the project pass has a copy: it drops the deleted & lights up the selected. A click works out the shares of the splats at that pixel, as the raster does, & takes the largest; the same spot again takes the largest nearer than that. From there it goes on to touching cells (a sixteenth of the reach) with splats of the first one's base colour. It stops at 4% of all splats, or haze as white as the walls would take the house. About 0.2 s at 8.4 M splats on a 2-core sandbox.
- **Export** From a `.ply` the kept records are copied byte for byte, so every property & the SH survive. ospz writes `.spz`.
- **Readout** title shows fps & frame times. On exit come a `summary:` line (mean, p50, p95, p99) & `gpu` lines per pass from timestamp queries. A hidden window gets no frames: keep it in front while timing. `--sweep S` times every raster variant. `--stats` counts what the raster loaded, walked & blended.
