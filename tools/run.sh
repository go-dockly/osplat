#!/usr/bin/env bash
# The paths a real capture is needed for otherwise: COLMAP's cameras, judging
# and training on photos, training from COLMAP's points (both recipes, SH,
# the LOD cut, the bake's repair), a capture trained on by MCMC, a run broken off and resumed, and the GPU
# checks on a synthetic scene. Each step prints PASS or FAIL with what it
# measured; the exit code is the number that failed.
#
#   tools/run.sh [./osplat] [WORKDIR]
#
# Needs odin on PATH (for tools/synth), python3 with numpy and Pillow (for
# tools/photo_scene.py), and a GPU or lavapipe with a display (Xvfb). The
# limits are well inside what the fixtures give (the comments say what they
# gave on lavapipe) and well outside what a break gives: each one was seen to
# fail with the code it guards broken on purpose.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
bin=$(realpath "${1:-./osplat}")
work=${2:-$(mktemp -d)}
mkdir -p "$work"
failed=0
t_start=$SECONDS

pass() { echo "PASS  $1"; }
fail() { echo "FAIL  $1"; failed=$((failed + 1)); }
# expect NAME COND...: COND is a python expression over the values given as k=v
expect() {
	local name=$1 cond=$2
	shift 2
	if python3 -c "import sys; v = dict(a.split('=', 1) for a in sys.argv[2:]); v = {k: float(x) for k, x in v.items()}; sys.exit(0 if eval(sys.argv[1], {}, v) else 1)" "$cond" "$@" 2>/dev/null; then
		pass "$name: $* ($cond)"
	else
		fail "$name: $* (wanted $cond)"
	fi
}
# the first PSNR the line with a label gives: the whole photo's, not the cut's after it ("PSNR 48.28 dB")
psnr() { grep -m1 "$1" "$2" | grep -oE "PSNR [0-9.]+" | head -1 | cut -d' ' -f2; }
# the loss at step S of a training log
loss_at() { grep -m1 -E "train: step +$1/" "$2" | sed -E 's/.*loss ([0-9.]+).*/\1/'; }
# runs a training command until it has saved step S, then kills it as a flat
# battery would: no exit handler runs
run_until_saved() {
	local log=$1 s=$2
	shift 2
	"$@" > "$log" 2>&1 &
	local p=$!
	while ! grep -q "train: step $s saved" "$log"; do
		if ! kill -0 $p 2> /dev/null; then return 1; fi
		sleep 0.2
	done
	kill -9 $p
	wait $p 2> /dev/null
	return 0
}

echo "== fixtures in $work"
python3 "$here/photo_scene.py" "$work/scene" > /dev/null || fail "photo_scene.py"
python3 "$here/photo_scene.py" "$work/clean" clean > /dev/null || fail "photo_scene.py clean"
python3 "$here/photo_scene.py" "$work/sh" sh up > /dev/null || fail "photo_scene.py sh up"
odin run "$here/synth" -out:"$work/synth_bin" -- "$work/synth.ply" 200000 > /dev/null || fail "synth"
D=$work/scene/undistorted

echo "== COLMAP's cameras"
if "$bin" --check colmap --colmap "$work/clean/undistorted" > "$work/colmap_clean.log" 2>&1; then pass "check colmap: the clean model passes"; else fail "check colmap: the clean model fails (see $work/colmap_clean.log)"; fi
if "$bin" --check colmap --colmap "$D" > "$work/colmap.log" 2>&1; then
	fail "check colmap: the model with frame_09 posed 3 degrees off passes"
elif grep -q "the worst, frame_09.jpg" "$work/colmap.log"; then
	pass "check colmap: frame_09 posed 3 degrees off fails the check and is named"
else
	fail "check colmap: failed, but frame_09 not named (see $work/colmap.log)"
fi

echo "== judging a capture on the held-out photos"
"$bin" --colmap "$D" --train 0 "$work/scene/scene.ply" > "$work/judge.log" 2>&1
"$bin" --colmap "$D" --train 0 "$work/scene/scene_flipped.ply" > "$work/judge_flipped.log" 2>&1
expect "judge" "right >= 44 and flipped <= 25" right="$(psnr "held-out photos" "$work/judge.log")" flipped="$(psnr "held-out photos" "$work/judge_flipped.log")" # 48.3, 20.3
"$bin" --colmap "$work/sh/undistorted" --train 0 --photo-sh "$work/sh/scene.ply" > "$work/judge_sh.log" 2>&1
"$bin" --colmap "$work/sh/undistorted" --train 0 --photo-bake-sh "$work/sh/scene.ply" > "$work/judge_bake.log" 2>&1
expect "judge sh" "sh >= 40 and baked >= base + 2" base="$(psnr "held-out photos" "$work/judge_sh.log")" sh="$(psnr "view-dependent colour" "$work/judge_sh.log")" baked="$(psnr "held-out photos" "$work/judge_bake.log")" # 16.5, 45.2, 20.1

# Training, broken off and resumed: the resumed run must save, go on from its
# step and land where an unbroken run does. Two unbroken runs differ in the
# last bits (the blend's atomicAdd): 1e-4 of the loss early, up to 8e-4 by
# step 450; a resume that leaves out Adam's moments and the refines'
# generator was 5e-3 off by step 250 and 3e-2 by step 500.
resume_test() {
	local name=$1 at=$2 last=$3
	shift 3
	local full=$work/${name}_full cut=$work/${name}_cut
	"$@" --export "$full.ply" > "$full.log" 2>&1 || fail "$name: the unbroken run failed (see $full.log)"
	if ! run_until_saved "$cut.log" "$at" "$@" --export "$cut.ply"; then
		fail "$name: the run to be broken off never saved step $at (see $cut.log)"
		return
	fi
	[ -f "$cut.resume" ] && pass "$name: $(basename "$cut").resume written at step $at" || fail "$name: no $cut.resume"
	"$@" --resume --export "$cut.ply" > "$cut.resumed.log" 2>&1 || fail "$name: the resumed run failed (see $cut.resumed.log)"
	grep -q "resumed from .* step $at of" "$cut.resumed.log" && pass "$name: resumed at step $at" || fail "$name: not resumed at step $at"
	[ ! -f "$cut.resume" ] && [ -f "$cut.ply" ] && pass "$name: exported, the resume file removed" || fail "$name: export or resume file wrong"
	grep -qE "train: step +$at/" "$cut.resumed.log" && fail "$name: the resumed run trained step $at again" || true
	expect "$name: resumed against unbroken" "abs(cut - full) <= 2.5e-3 * full and abs(cut_psnr - full_psnr) <= 0.2" \
		full="$(loss_at "$last" "$full.log")" cut="$(loss_at "$last" "$cut.resumed.log")" \
		full_psnr="$(psnr "after  held out" "$full.log")" cut_psnr="$(psnr "after  held out" "$cut.resumed.log")"
	expect "$name: training improves on the held-out photos" "after >= before + $MIN_GAIN" \
		before="$(psnr "before held out" "$full.log")" after="$(psnr "after  held out" "$full.log")"
}

echo "== training a capture on the photos: a cut, per-photo exposure, resumed"
MIN_GAIN=-3 # an exact capture can only lose a little in 300 steps (46.9 from 48.4)
resume_test capture 200 250 "$bin" --colmap "$D" "$work/scene/scene.ply" --photo-exposure --cut rect,0,0,3,3,0 --train 300 --save-every 100

echo "== from COLMAP's points, Brush's recipe: SH, refines, the 3D filter, the LOD cut, the bake's repair, resumed"
MIN_GAIN=4 # 14.8 to 21.4
resume_test brush 200 450 "$bin" --colmap "$D" --from-points --sh-degree 3 --max-splats 50000 --train 500 --save-every 200 --lod-splats 600 --lod-refine-steps 100 --bake-repair 50
[ -f "$work/brush_cut_baked.ply" ] && pass "brush: the baked file written beside the one with SH" || fail "brush: no brush_cut_baked.ply"
grep -q "lod 1/1" "$work/brush_cut.resumed.log" && pass "brush: the LOD cut ran after the resume" || fail "brush: no LOD cut"

echo "== from COLMAP's points with per-photo exposure, photos held out by a list"
printf 'frame_03.jpg\nframe_04.jpg\nframe_05.jpg\n' > "$work/held.txt"
printf 'frame_03.jpg\nframe_04.jpg\nframe_06.jpg\n' > "$work/held_other.txt"
exposed() { "$bin" --colmap "$D" --from-points --max-splats 50000 --train 90 --save-every 30 --photo-exposure --photo-exposure-from 40 --photo-poses --photo-solid --export "$work/exposed.ply" "$@"; }
run_until_saved "$work/exposed.log" 60 exposed --hold-out "$work/held.txt" || fail "exposure: never saved step 60 (see $work/exposed.log)"
pkill -9 -f "$work/exposed.ply" 2> /dev/null
grep -q "12 to train, 3 held out: those in" "$work/exposed.log" && pass "hold-out: the three listed, and frame_09 left out" || fail "hold-out: not the three listed (see $work/exposed.log)"
exposed --hold-out "$work/held_other.txt" --resume > "$work/exposed_other.log" 2>&1 && fail "hold-out: resumed with other photos held out" || { grep -q "written for other flags" "$work/exposed_other.log" && pass "hold-out: a resume with other photos held out is refused" || fail "hold-out: refused for another reason (see $work/exposed_other.log)"; }
exposed --hold-out "$work/held.txt" --resume > "$work/exposed_resumed.log" 2>&1 && grep -q "exposure over" "$work/exposed_resumed.log" && grep -q "cameras moved" "$work/exposed_resumed.log" && pass "exposure, cameras corrected: from points, resumed" || fail "exposure: the resumed run failed (see $work/exposed_resumed.log)"

echo "== cameras a pixel or two off, corrected while training"
python3 "$here/photo_scene.py" "$work/knocked" brush clean knocked > /dev/null || fail "photo_scene.py knocked"
K="$work/knocked/undistorted"
"$bin" --colmap "$K" --from-points --max-splats 30000 --train 800 --photo-poses --export "$work/knocked.ply" > "$work/knocked.log" 2>&1 || fail "poses: the run failed (see $work/knocked.log)"
expect "poses: pixels from the true cameras" "after <= 0.7 * before" before="$(python3 "$here/pose_error.py" "$work/knocked" "$K/sparse/0/images.txt")" after="$(python3 "$here/pose_error.py" "$work/knocked" "$work/knocked_images.txt")"

echo "== open sky: found, kept empty in training, cleared from a finished file"
sky=$work/sky
python3 "$here/photo_scene.py" "$sky" low clean > /dev/null || fail "photo_scene.py low"
"$bin" sky "$sky" --again > "$work/sky_find.log" 2>&1
grep -q "16 of 16 photos show sky" "$work/sky_find.log" && [ -s "$sky/undistorted/sky_sheet.jpg" ] && pass "sky: found in every photo" || fail "sky: not found (see $work/sky_find.log)"
for v in plain kept; do
	f=""; [ $v = kept ] && f=--photo-sky
	# shellcheck disable=SC2086
	"$bin" --colmap "$sky/undistorted" --from-points --max-splats 50000 --train 300 $f --export "$work/sky_$v.ply" > "$work/sky_$v.log" 2>&1 || fail "sky: the $v run failed (see $work/sky_$v.log)"
done
floating() { "$bin" --sky "$sky" --export "$work/sky_out.ply" "$1" 2>&1 | grep -oE "^sky: [0-9]+ of" | grep -oE "[0-9]+"; }
# 13 without, 0 with; none of the fixture's own 4000 splats
expect "sky: what floats before it, trained without and with --photo-sky" "plain >= 5 and kept <= 1 and true == 0" plain="$(floating "$work/sky_plain.ply")" kept="$(floating "$work/sky_kept.ply")" true="$(floating "$sky/scene.ply")"

echo "== from COLMAP's points, 3DGS-MCMC"
"$bin" --colmap "$D" --from-points --recipe mcmc --max-splats 50000 --train 400 --export "$work/mcmc.ply" > "$work/mcmc.log" 2>&1 || fail "mcmc: the run failed (see $work/mcmc.log)"
expect "mcmc: training improves on the held-out photos" "after >= before + 3" before="$(psnr "before held out" "$work/mcmc.log")" after="$(psnr "after  held out" "$work/mcmc.log")"

echo "== from COLMAP's points, triangles: a mesh that ends opaque"
"$bin" --colmap "$work/clean/undistorted" --from-points --recipe triangles --max-splats 20000 --train 600 --photo-exposure --export "$work/tri.glb" --photo-renders "$work/tri_look" > "$work/tri.log" 2>&1 || fail "triangles: the run failed (see $work/tri.log)"
tri_opaque() { grep -m1 "train: $1 held out" "$work/tri.log" | sed -E 's/.*draws it: PSNR ([0-9.]+).*/\1/'; }
tri_soft() { grep -m1 "train: $1 held out" "$work/tri.log" | sed -E 's/.*as trained: ([0-9.]+).*/\1/'; }
# (what the engine draws may be the better one; far off either way it is another mesh)
expect "triangles: what an engine draws improves, and is no worse than what was trained" "after >= before + 10 and -0.3 <= after - soft <= 1.5" before="$(tri_opaque before)" after="$(tri_opaque "after ")" soft="$(tri_soft "after ")" # 10.5, 24.3, 23.6; a third of the colour rate: 17.8, 17.8
if python3 "$here/glb.py" "$work/tri.glb" > "$work/tri_glb.log" 2>&1; then pass "triangles: $(cat "$work/tri_glb.log")"; else fail "triangles: the .glb is not sound (see $work/tri_glb.log)"; fi
[ "$(ls "$work/tri_look" | wc -l)" = 2 ] && pass "triangles: the held-out photos beside the mesh" || fail "triangles: no renders in $work/tri_look"
for v in plain kept; do
	f=""; [ $v = kept ] && f=--photo-sky
	# shellcheck disable=SC2086
	"$bin" --colmap "$sky/undistorted" --from-points --recipe triangles --max-splats 20000 --train 300 $f --export "$work/tri_sky_$v.glb" > "$work/tri_sky_$v.log" 2>&1 || fail "triangles: the $v run under a sky failed (see $work/tri_sky_$v.log)"
done
# from a trained scene: here the fixture's own splats
"$bin" "$work/clean/scene.ply" --colmap "$work/clean/undistorted" --recipe triangles --max-splats 20000 --train 300 --photo-exposure --export "$work/tri_from.glb" > "$work/tri_from.log" 2>&1 || fail "triangles: the run from splats failed (see $work/tri_from.log)"
tri_from() { grep -m1 "train: $1 held out" "$work/tri_from.log" | sed -E 's/.*draws it: PSNR ([0-9.]+).*/\1/'; }
expect "triangles: from splats, as good as from points in half the steps" "after >= before + 3 and after >= points - 2.5" before="$(tri_from before)" after="$(tri_from "after ")" points="$(tri_opaque "after ")" # 18.2, 24.1 to 24.8 & once 22.3, 24.2
"$bin" "$work/clean/scene.ply" --colmap "$work/clean/undistorted" --from-points --recipe triangles --train 1 --export "$work/tri_no.glb" > "$work/tri_no.log" 2>&1 && fail "triangles: two starts taken" || { grep -q "to start from, or --from-points" "$work/tri_no.log" && pass "triangles: a scene and --from-points together are refused" || fail "triangles: two starts refused for another reason"; }
"$bin" "$work/clean/scene.ply" --colmap "$work/clean/undistorted" --recipe triangles --max-splats 20000 --train 400 --tri-copy --tri-around 1 --export "$work/tri_copy.glb" > "$work/tri_copy.log" 2>&1 || fail "triangles: --tri-copy failed (see $work/tri_copy.log)"
tri_copy() { grep -m1 "train: $1 held out" "$work/tri_copy.log" | sed -E 's/.*draws it: PSNR ([0-9.]+).*/\1/'; }
expect "triangles: --tri-copy --tri-around, from pictures of the splats, does for the photos too" "after >= before + 2" before="$(tri_copy before)" after="$(tri_copy "after ")"
grep -qE "holes in [0-9.]+% of what the splats have solid" "$work/tri_copy.log" && pass "triangles: $(grep -m1 -oE "holes in.*triangles put there" "$work/tri_copy.log")" || fail "triangles: holes were not looked for (see $work/tri_copy.log)"
"$bin" "$work/clean/scene.ply" --colmap "$work/clean/undistorted" --recipe triangles --tri-copy --tri-around 1 --tri-mend "$work/tri.glb" --export "$work/tri_mended.glb" > "$work/tri_mend.log" 2>&1 || fail "triangles: --tri-mend failed (see $work/tri_mend.log)"
tri_mend() { grep -m1 "train: $1 held out" "$work/tri_mend.log" | sed -E 's/.*draws it: PSNR ([0-9.]+).*/\1/'; }
expect "triangles: --tri-mend closes holes of a finished mesh & spoils nothing" "after >= before - 0.05" before="$(tri_mend before)" after="$(tri_mend "after ")"
"$bin" "$work/clean/scene.ply" --colmap "$work/clean/undistorted" --recipe triangles --tri-copy --tri-mend "$work/tri.glb" --export "$work/tri.glb" > "$work/tri_no.log" 2>&1 && fail "triangles: --tri-mend writes over its mesh" || { grep -q "to another file" "$work/tri_no.log" && pass "triangles: --tri-mend does not write over its mesh" || fail "triangles: --tri-mend refused for another reason (see $work/tri_no.log)"; }
"$bin" "$work/clean/scene.ply" --mesh "$work/tri.glb" --draw mesh --tour --seconds 4 > "$work/tri_view.log" 2>&1
if grep -q "^summary: [1-9].* 0 wgpu errors" "$work/tri_view.log" && grep -q "^gpu: mesh at the end" "$work/tri_view.log"; then pass "triangles: the viewer draws the mesh beside its splats"; else fail "triangles: the viewer did not draw the mesh (see $work/tri_view.log)"; fi
expect "triangles: --photo-sky leaves the sky empty" "cover <= 5 and plain >= 5 and kept <= 1" kept="$(python3 "$here/glb.py" "$work/tri_sky_kept.glb" above)" plain="$(python3 "$here/glb.py" "$work/tri_sky_plain.glb" above)" cover="$(grep "after  held out" "$work/tri_sky_kept.log" | sed -E 's/.*cover ([0-9.]+)% of.*/\1/')" # m² over the box; of ten runs 0.17 to 0.53, 6.9 to 22.7
"$bin" --colmap "$D" --from-points --recipe triangles --train 1 --sh-degree 3 --export "$work/tri_no.glb" > "$work/tri_no.log" 2>&1 && fail "triangles: --sh-degree taken" || { grep -q "not with --recipe triangles" "$work/tri_no.log" && pass "triangles: --sh-degree is refused" || fail "triangles: --sh-degree refused for another reason"; }

echo "== the SH written, and read back"
# one step at a rate of nothing must give the capture back, the base colours
# outside [0, 1] too (1.2e-7; a clamp or a band in the wrong place gives 0.7 or more)
python3 "$here/ply.py" wild "$work/sh/scene.ply" "$work/wild.ply"
for r in "" "--recipe mcmc"; do
	# shellcheck disable=SC2086
	"$bin" --colmap "$work/sh/undistorted" --train 1 --photo-lr 1e-9 --sh-degree 3 $r --export "$work/wild_out.ply" "$work/wild.ply" > "$work/wild.log" 2>&1 || fail "sh: the run failed (see $work/wild.log)"
	expect "sh: a capture through training${r:+ ($r)}" "diff < 1e-5" diff="$(python3 "$here/ply.py" diff "$work/wild.ply" "$work/wild_out.ply")"
done
"$bin" --colmap "$work/sh/undistorted" --from-points --sh-degree 3 --max-splats 50000 --train 300 --export "$work/shp.ply" > "$work/shp.log" 2>&1 || fail "sh: the run from points failed (see $work/shp.log)"
"$bin" --colmap "$work/sh/undistorted" --train 0 --photo-sh "$work/shp.ply" > "$work/shp_judge.log" 2>&1
expect "sh: the file scores what training did" "abs(file - log) <= 0.1" log="$(psnr "after  held out" "$work/shp.log")" file="$(psnr "view-dependent colour" "$work/shp_judge.log")"

echo "== a capture with floaters and holes, 3DGS-MCMC, then the floaters dropped"
# 12.5 dB to 26.4, the air 24.3 to 1.9; training it without --recipe mcmc gives 25.5 and 3.4
python3 "$here/ply.py" dirty "$work/scene/scene.ply" "$work/dirty.ply"
"$bin" --colmap "$D" --recipe mcmc --train 1000 --export "$work/refit.ply" "$work/dirty.ply" > "$work/refit.log" 2>&1 || fail "refit: the run failed (see $work/refit.log)"
"$bin" --min-opacity 0.05 --max-size 2 --export "$work/refit_clean.ply" "$work/refit.ply" > "$work/refit_clean.log" 2>&1 || fail "refit: the export failed (see $work/refit_clean.log)"
"$bin" --colmap "$D" --train 0 "$work/refit_clean.ply" > "$work/refit_judge.log" 2>&1
expect "refit" "after >= 25.9 and air_after <= 2.7 and clean >= after - 0.3" \
	before="$(psnr "before held out" "$work/refit.log")" after="$(psnr "after  held out" "$work/refit.log")" clean="$(psnr "held-out photos" "$work/refit_judge.log")" \
	air_before="$(python3 "$here/ply.py" floaters "$work/dirty.ply")" air_after="$(python3 "$here/ply.py" floaters "$work/refit_clean.ply")"

echo "== osplat make, from a flight already prepared: killed in training & in the mesh, run again"
flight=$work/flight
mkdir -p "$flight/recon" && : > "$flight/a.mp4" && rm -rf "$flight/train"
cp -R "$D" "$flight/recon/"
echo '{"interval": "250ms", "sources": [{"path": "a.mp4"}]}' > "$flight/manifest.json"
echo '{"undistort": "x"}' > "$flight/recon/state.json"
echo '{"images": 16, "registered_share": 1, "best": {"registered": 16}, "alignment": {"metric": true, "flight_radius_p90": 4}}' > "$flight/recon/report.json"
make_it() { "$bin" make "$flight" --out "$work/made.ply" --steps 400 --mesh-steps 300 --no-view "$@" -- --max-splats 50000 --save-every 100; }
# runs make until it has said $2, then kills it & what it started
make_until() {
	make_it > "$1" 2>&1 &
	local p=$! kids
	while kill -0 $p 2> /dev/null && ! grep -q "$2" "$1"; do sleep 0.2; done
	kids=$(pgrep -P "$(pgrep -P $p | head -1)" 2> /dev/null; pgrep -P $p)
	# shellcheck disable=SC2086
	kill -9 $p $kids 2> /dev/null
	wait $p 2> /dev/null
	sleep 2 # Xvfb starts over when its last window goes; what opens one meanwhile fails
}
make_until "$work/make1.log" "train: step 200 saved"
make_until "$work/make_mesh.log" "a refine every"
[ -s "$work/made.ply" ] && [ ! -e "$work/made.glb" ] && [ ! -e "$flight/train/mesh_made_with.txt" ] && pass "make: killed in the mesh, the splat is there & no mesh is taken for whole" || fail "make: killed in the mesh (see $work/make_mesh.log)"
cat "$work/make_mesh.log" > "$work/make2.log"
make_it >> "$work/make2.log" 2>&1 && grep -q "resumed from .* step 200 of 400" "$work/make2.log" && pass "make: goes on from step 200" || fail "make: did not go on (see $work/make2.log)"
grep -q -- "--cut ellipse,0,0,4.8,4.8,0" "$work/make2.log" && [ -s "$work/made.ply" ] && [ -s "$work/made_baked.ply" ] && grep -q "score on the held-out photos" "$work/made_report.md" && pass "make: cropped, cleaned, reported" || fail "make: a result is missing (see $work/make2.log)"
if python3 "$here/glb.py" "$work/made.glb" > "$work/made_glb.log" 2>&1 && grep -q "^- mesh: .* dB, SSIM" "$work/made_report.md"; then pass "make: the mesh too: $(cat "$work/made_glb.log")"; else fail "make: no sound mesh, or not in the report (see $work/made_glb.log)"; fi
rm -f "$work"/made*.ply "$work/made.glb" "$work/made_report.md"
make_it > "$work/make3.log" 2>&1
[ "$(grep -c "done before, kept" "$work/make3.log")" = 3 ] && [ -s "$work/made_baked.ply" ] && [ -s "$work/made.glb" ] && pass "make: a third time trains nothing" || fail "make: did work again (see $work/make3.log)"
make_it --no-mesh --out "$work/made_plain.ply" > "$work/make4.log" 2>&1
[ "$(grep -c "done before, kept" "$work/make4.log")" = 2 ] && [ -s "$work/made_plain.ply" ] && [ ! -e "$work/made_plain.glb" ] && pass "make: --no-mesh leaves the mesh out & the training alone" || fail "make: --no-mesh (see $work/make4.log)"
make_it --radius 3 > "$work/make5.log" 2>&1
[ "$(grep -c "done before, kept" "$work/make5.log")" = 2 ] && grep -q "recipe triangles" "$work/make5.log" && pass "make: another crop makes the mesh anew, not the splat" || fail "make: another crop (see $work/make5.log)"

echo "== a film"
if command -v ffmpeg > /dev/null; then
	python3 "$here/film.py" make "$work" || fail "film.py"
	"$bin" "$work/balls.ply" --film "$work/balls.json" --video "$work/balls.mp4" --video-size 320x180 --video-fps 10 > "$work/film.log" 2>&1 || fail "film: the run failed (see $work/film.log)"
	expect "film: the balls are where the camera's way has them, in each frame" "off <= 0.5" off="$(python3 "$here/film.py" off "$work/balls.mp4")" # 0.14
	"$bin" "$work/balls.ply" --video "$work/nowhere/balls.mp4" > "$work/film_nowhere.log" 2>&1 && fail "film: a folder that is not there passes" || pass "film: a folder that is not there fails the run"
else
	echo "SKIP  film: no ffmpeg"
fi

echo "== the default cap fits the device"
"$bin" --colmap "$D" --from-points --train 1 --export "$work/cap.ply" > "$work/cap.log" 2>&1 || fail "cap: the run failed (see $work/cap.log)"
binds=$(grep -m1 -oE "the adapter binds [0-9]+ MiB" "$work/cap.log" | grep -oE "[0-9]+")
if [ -n "$binds" ] && [ "$binds" -lt 611 ]; then
	grep -q "the cap is" "$work/cap.log" && pass "cap: the device binds $binds MiB, the default cap lowered and said" || fail "cap: the device binds $binds MiB but the cap was not lowered"
else
	pass "cap: the device binds ${binds:-?} MiB, Brush's 10 M fits"
fi

# 200 K: the size whose splat 164416 (opacity 0.984) caught the f32 1 - σ in
# the GPU opacity regulariser (fit: 1.61 of allowed before, 0.49 after)
echo "== the GPU checks on the synthetic scene"
if "$bin" --check all "$work/synth.ply" > "$work/check_synth.log" 2>&1; then pass "check all on synth: $(grep -m1 '^check: ' "$work/check_synth.log")"; else fail "check all on synth (see $work/check_synth.log): $(grep '^check: ' "$work/check_synth.log" | tail -1)"; fi

echo "== $failed failed, $((SECONDS - t_start)) s; logs in $work"
exit $failed
