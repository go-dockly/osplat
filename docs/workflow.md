# From a flight to a good splat

The short version:

1. Film on an evenly overcast day, slowly, from several heights, with exposure & white balance locked.
2. `./osplat make FOLDER --out NAME.ply`, or [train in Brush & repair its model](#route-b-brush-trains-osplat-repairs)
3. Look at the tour. Trim what is hazy at the edges; film again what is hazy in the middle.
4. Add the new video to the folder, run `make` again with `--matcher loops` (route B: Brush too).
5. Good enough? `NAME.glb` is the place for any engine. A level for sandtable: take `NAME_baked.ply` to [sandtable's guide](https://github.com/go-dockly/sandtable/blob/main/docs/workflow.md).

**What the photos did not see well, training cannot invent.** Most haze is missing coverage, & a better flight beats any setting.

## 1. Film

### Light

Training assumes the place looks the same in every photo. A shadow that is there in one video & gone in the next cannot be both, so it comes out half washed, patchy or as floating haze.

| Light | Result |
|---|---|
| Bright, evenly overcast, all in one session | best: no hard shadows, & the time of day hardly matters |
| Sunny, all in one short session | good; the shadows become part of the model |
| Sunny over hours, or in winter with a low sun | the shadows wander: keep it short |
| Sunny & cloudy mixed | COLMAP usually copes, the colours do not |

Avoid wind (trees & hedges blur), rain & wet ground (reflections), & anything that moves: cars, people, washing.

### Camera

- **Lock exposure, white balance & focus** for the whole flight. Auto exposure brightens the same wall in one photo & darkens it in the next.
- **Fast shutter**: 1/500 s or shorter if the light allows. Blurred frames are thrown away.
- **The same drone, lens, resolution & zoom** for every clip of a place, no digital zoom.
- **DJI: turn on "video captions".** The height in them is what puts the model in metres. osplat reads them straight out of the MP4; if your drone writes a separate `.SRT` instead, keep it beside the video under the same name. Use the drone's original file: an edited or re-exported video has usually lost them. They also hold your GPS position, so publish neither the original MP4 nor the `.SRT`.

### Flight

- **Slow & steady**, with slow turns. Each spot should be in many neighbouring photos (60 to 80% overlap).
- **Circle at two or three heights**: one low, looking at the walls; one at roof height; one high, looking down. A height difference of a few metres is also needed for the scale.
- **Go all the way round, then once closer.** Every surface wants to be seen from several angles, not only head-on.
- **Give hidden corners their own pass**: under roof edges, carports, behind hedges, the street side.
- **Move sideways, do not only turn on the spot**: turning shows no depth.
- **Fly a bit beyond what you want to keep.** The rim is always the weakest part & gets cut off.
- **Take off from the same spot** for every clip. Heights count from take-off, & all clips share one scale.

## 2. Make

There are two routes. They share everything but who trains the model:

| | A: osplat alone | B: Brush trains, osplat repairs |
|---|---|---|
| Frames, cameras, up & metres | collector | collector |
| The model is trained by | osplat, from COLMAP's points, 30,000 steps | Brush, from the same points |
| Then | nothing | osplat trains Brush's export on for 5,000 steps: splats the photos do not need fade & move to where they are needed |
| Clean, crop, bake, [mesh](#the-mesh), report, tour | `make` | `make` |
| Command | `make FOLDER` | `make FOLDER --start BRUSH.ply` |
| You run | one command | three, in two programs |
| Goes on after a break | yes, all of it | osplat's part; Brush's not by osplat |
| Take it when | you start from a video: the default | you have a Brush model already, or like Brush's better on this place |

Neither is better everywhere: [compare them on your place](#which-route-was-better).

**In both, the collector prepares.** Do not feed Brush cameras from elsewhere: its model would be tilted, in another scale, & no longer fit the photos osplat repairs it with.

### Route A: osplat alone

One folder per place, the videos inside (subfolders are fine):

```
flights/home/videos/DJI_0001.MP4
flights/home/videos/DJI_0002.MP4
```
```
./osplat make flights/home --out home.ply
```

Training takes hours at full length. For a first look whether the footage is any good:

```
./osplat make flights/home --out quick.ply --steps 7000
```

| Good to know | |
|---|---|
| It broke off (battery, crash) | the same command goes on from the last save |
| Several clips of one place | add `--matcher loops` from the start: it looks for matches between clips |
| Do not replace the `osplat` binary while it runs | `make` starts it again for each step; build to another name (`-out:osplat_new`) |
| Another setting | it trains again; the training before is kept in `FOLDER/train/previous` (only the last one) |
| `--matcher` or `--interval` changed for videos already prepared | add `--redo`, or the finished preparation is kept |

### Route B: Brush trains, osplat repairs

1. **Prepare** with the collector alone (skip this if `make` has run on the folder: it is done):
   ```
   ./osplat collector run --input flights/home --dataset flights/home --cameras collector/cameras.json
   ```
   Several clips: add `--matcher loops`.
2. **Train in Brush** on what that made:
   ```
   brush "$PWD/flights/home/recon/undistorted" --total-train-iters 30000 --eval-split-every 8 \
         --export-path "$PWD/brush/" --with-viewer
   ```
   `--eval-split-every 8` keeps the same photos out of training as osplat does. Without it Brush has seen them all, & the score of its model is too good to compare with anything.
3. **Repair in osplat**, with Brush's last export:
   ```
   ./osplat make flights/home --out home_brush.ply --start brush/export_30000.ply
   ```
   The preparation is found & kept, the 5,000 steps run, then the same clean-up, crop, report & tour as in route A.

| Good to know | |
|---|---|
| How hard it repairs | full rate is the default & cleans most. `-- --photo-lr 0.3` changes less: for a model that is good already |
| Can it get worse? | yes. Keep Brush's export & compare by eye |
| Only clean, no repair | [trim](#trim-the-edges) Brush's export: seconds, no training |
| A video was added | the cameras are new: run all three steps again. An old Brush model no longer fits |
| Both routes in one folder | fine, one after the other, with different `--out` names. `train/` holds the last training, `train/previous` the one before |

**Two other things are called repair, & are not this.** `--bake-repair` touches up the flat-colour file for sandtable (`make` does it in both routes). `--keep F --train N` makes a model smaller & trains it against its own renders, without photos. See [training.md](training.md).

### The mesh

After the clean-up `make` trains `NAME.glb`: opaque triangles with a colour each corner, made of the cleaned & cropped splats, so what is hazy or missing there is in the mesh too: mend the splat first. Any engine & Blender open it; there is nothing to set up, no light, no texture. In the tour `M` switches between the two.

| Good to know | |
|---|---|
| How long | 15,000 steps, 28 minutes for a flight of 587 photos on an M4 Pro, & some four more to close holes. Half of the pictures it learns from are from places nobody flew to, where a player may stand. A quick look with `--steps 7000` takes a quarter of the steps, only the photos' places, & its mesh is coarse |
| Only the splat | `--no-mesh`. Without it later, the same command adds the mesh & trains no splat again |
| It broke off in the mesh | the splat is finished & stays; the mesh starts from its beginning |
| Another crop (`--radius`) | makes the mesh anew, for it is made of what the crop left |
| Already made a flight before there were meshes | the same `make` command again: everything is kept, the mesh is added |
| It scores under the splat | it does: [how much & why](triangles.md) |

### Which route was better?

Run both on one folder, then look at `home.ply` & `home_brush.ply` in the same viewer, from the same places. The scores in the two reports can be compared if Brush ran with `--eval-split-every 8` & no video was added in between. A fair test of the trainers alone, without the repair: [comparing.md](comparing.md).

## 3. Judge

**Your eyes first.** Let the tour run, stop with a drag, go close. Press `H` to see the colour with & without its dependence on the angle.

**Then `NAME_report.md`.** It lists the stretches of each video that COLMAP could not place & those that were blurred, by the time in the video. That is your list for the next flight.

**The score last.** Every 8th photo is kept from training & compared with the render (PSNR in dB & SSIM, higher is better). Use it as a warning light. It only compares trainings on the *same* photos: after adding a video the photos are others, so the numbers cannot be compared. Between two close results, take the one that looks better.

## 4. Improve

| You see | Likely reason | Do |
|---|---|---|
| Haze & streaks *around* the place | seen only from far away | [trim it](#trim-the-edges) |
| Haze or smears *in* the place | too few photos or angles there | [film it again & add the video](#add-a-video) |
| Pieces hanging free in the air, by an `osplat` without `--attached` | sky & far background | the same `make` command again: only the clean-up is done anew |
| Blobs floating in the air | sky, or light that changed | trim with a lower `--max-size`; next time lock exposure |
| Shadows doubled, colours patchy | light changed between or during clips | film again in one session; [leave the odd clip out](#start-over-or-leave-a-video-out) |
| Everything soft | blurred video, or cameras a little off | report: blurred frames? Fly slower. Cameras tilted or missing? `--matcher loops --redo` |
| Two copies of a wall, or parts missing | the clips were not joined | more overlap between clips; `--matcher exhaustive --redo` (slow) |
| Not in metres, nothing cropped | no captions in the video (or `.SRT` beside it), or the drone stayed at one height | report says which; `--radius M` crops by hand |
| Fine, but the tour stutters | too many splats in view | trim, then `--keep` (below) |

### Trim the edges

No new training; seconds of work.

1. `./osplat home.ply`, press `V` (game cam), then `B`, `O` for an ellipse, & drag it round what you want to keep. `Enter` applies it & prints a `--cut "…"`.
2. Try it, with the faint & the oversized splats dropped too:
   ```
   ./osplat --tour --cut "…" --min-opacity 0.05 --max-size 1 home.ply
   ```
   Lawn or walls vanish? Raise `--max-size` to 2.
3. Write it to a file:
   ```
   ./osplat --cut "…" --min-opacity 0.05 --max-size 1 --export home_clean.ply home.ply
   ```

Still slow? Add `--keep 0.5`: the half that shows most stays. Fewer splats is what makes the viewer faster.

### Remove what floats

No new training. **Over the roof, all at once**: `./osplat --sky VIDEO_FOLDER home.ply` finds the sky in the photos & lights up every splat that hangs before it; `Backspace` deletes them, `X` saves. Look at `recon/undistorted/sky_sheet.jpg` first: pink is what was taken for sky (`./osplat sky VIDEO_FOLDER --again` makes the masks anew, with a newer `osplat` say). **The rest by hand**: `./osplat home.ply`, press `E` (or *Remove by clicking*), click a floater; click again on the same spot if the wall behind it lights up instead. `Backspace` deletes, `Cmd+Z` undoes, `X` saves to `home_cut.ply`. The original is never changed. [Every key](commands.md#keys).

### Find out what to film

The window `make` opens at the end knows the photos; later it is `./osplat --photos VIDEO_FOLDER home.ply`. Press `W` & click on a hole. The title says how many photos show that spot & from how many places, the terminal from which side, & `recon/undistorted/spot.jpg` shows it in the best of them. Click a good wall as well, to compare. *That is little*: film it, straight on & moving along it. *That should do*: another flight will not mend it.

### Add a video

For places inside the scene that are hazy because too little was filmed.

1. **Film only what is missing, but tie it to the rest.** Start & end each pass on something that already looks good (a house corner, the driveway) & keep it in view on the way. Without that overlap the new clip cannot be joined to the old ones.
2. **Match the light** of the first flight: the same kind of sky, & if it was sunny the same time of day (within 30 to 60 minutes), a week or two later at most. Same drone, resolution, zoom & take-off spot. Different light is only worth it where there is next to nothing now; expect a visible seam.
3. **Put the video in the same folder** as the others, under a new name:
   ```
   flights/home/videos/DJI_0001.MP4      the first flight
   flights/home/videos/carport.MP4       the new one
   ```
   Do not reuse an old name: `make` knows videos by their names & would not notice.
4. **Run `make` on the folder again**, to a new name so you can compare:
   ```
   ./osplat make flights/home --out home2.ply --matcher loops
   ```
   It says `1 new video(s)`, prepares all of them again & trains from the start. Used `--interval` before? Give it again.
5. **Check `home2_report.md` first**: were the new clip's photos placed? If not, they changed nothing. Try `--matcher exhaustive --redo`, or film with more overlap.
6. **Compare** `home.ply` & `home2.ply` in the viewer, at the places you filmed again *and* at those that were good before.

An old `--cut` does not fit the new file: the cameras are worked out again, so the middle & the directions may move. Draw it anew. For the same reason an old model, osplat's or Brush's, cannot be passed to `--start` after adding a video.

### Start over, or leave a video out

Taking a video out of the folder is not enough: its frames stay in what was prepared. Put the videos you want into a new folder & run `make` on that. The same goes for a complete new flight in other light: give it its own folder, & do not mix it with the old one.

## 5. The last few percent

Once the footage is right. Each of these trains again.

| | |
|---|---|
| Train on every photo for the final file, the held-out ones too (its score then means nothing) | `./osplat make flights/home --out final.ply -- --all-photos` |
| Keep the sky empty from the start, instead of clearing it afterwards | `… -- --photo-sky` |
| Correct each photo's exposure, if the drone's was not locked: the same wall in two brightnesses is one cause of haze | `… -- --photo-exposure` |
| Correct each photo's camera while training: COLMAP's are about a pixel off, which softens tiles & bricks | `… -- --photo-poses` |
| See how the model looks where nobody flew: a whole pass is kept for judging. To compare settings, not for the final file | `… -- --hold-out-video DJI_0004` |
| Train at more than 1920 px, if the video is 4K & sharp (slower, more memory) | `… -- --photo-size 2560` |
| Take more frames, if the report speaks of jumps between samples | `… --interval 125ms --redo` |

The repair of route B also works on osplat's own model. Start from a copy, since `make` moves its last training aside:

```
cp flights/home/train/scene.ply home_raw.ply
./osplat make flights/home --out polished.ply --start home_raw.ply
```

## Before you fly

- [ ] Overcast & bright, no wind, or the same light as last time
- [ ] Exposure, white balance & focus locked; shutter 1/500 s or shorter
- [ ] Video captions on, no digital zoom
- [ ] The report's list of stretches to fly again
- [ ] Low, middle & high circles, then the hidden corners
- [ ] Passes that begin & end on something already good
- [ ] Same take-off spot; car moved out of the way, or left where it was
