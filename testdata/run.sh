#!/usr/bin/env bash
# The paths a real capture is needed for otherwise: COLMAP's cameras, judging
# and training on photos, training from COLMAP's points (both recipes, SH,
# the LOD cut, the bake's repair), a run broken off and resumed, and the GPU
# checks on a synthetic scene. Each step prints PASS or FAIL with what it
# measured; the exit code is the number that failed.
#
#   testdata/run.sh [./osplat] [WORKDIR]
#
# Needs odin on PATH (for testdata/synth), python3 with numpy and Pillow (for
# testdata/photo_scene.py), and a GPU or lavapipe with a display (Xvfb). The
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
grep -q "lod 1/1" "$work/brush_cut.resumed.log" && pass "brush: the LOD cut ran after the resume" || fail "brush: no LOD cut"

echo "== from COLMAP's points, 3DGS-MCMC"
"$bin" --colmap "$D" --from-points --recipe mcmc --max-splats 50000 --train 400 --export "$work/mcmc.ply" > "$work/mcmc.log" 2>&1 || fail "mcmc: the run failed (see $work/mcmc.log)"
expect "mcmc: training improves on the held-out photos" "after >= before + 3" before="$(psnr "before held out" "$work/mcmc.log")" after="$(psnr "after  held out" "$work/mcmc.log")"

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
