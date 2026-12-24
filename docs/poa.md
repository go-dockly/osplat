osplat plan of action
Goal is to own "drone video in, game-ready scene out" on Macs, AMD and Linux, rather than matching Postshot feature by feature.

1. Add triangles to make

* Produce the splat and the .glb from one command.
* Then work on the step that turns triangles solid, where most of the quality is lost. More triangles or training steps barely help.

Done when: one command turns a drone video into both files.

2. Close the splat quality gap

* Test --photo-exposure and --photo-poses on the real flight, and turn on in make whichever helps.
* Then work on getting the same quality from fewer splats.
* Let the benchmark set the scope: a small gap means tuning, a large one means research.

Done when: the roughly 3 dB gap between training and held-out photos shrinks, and the benchmark improves.

3. Ship the Mac beta

* Package the GUI, COLMAP and ffmpeg in one signed app.

Done when: someone can install it and process a flight without a terminal.
Later

1. Any capture: photo folders, mixed cameras and masks.
2. Finishing in the app: lasso selection, camera paths to video, and web export.
3. Windows: competitive speed on NVIDIA cards.

