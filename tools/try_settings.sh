#!/usr/bin/env bash
# Do --photo-exposure and --photo-poses help on a real flight? Trains the same
# prepared photos four ways, judges all four alike & prints a table.
#
#   tools/try_settings.sh WORK [STEPS] [./osplat]
#
# WORK is make's: the folder of videos, or VIDEO_osplat. STEPS: 30000, what make
# trains; four such trainings are a night's work, 7000 gives a first idea. It
# writes into WORK/try & leaves make's own training alone. Stopped, the same
# command goes on: what is finished stays, a training continues from its last save.
#
# Why the scores the trainings print will not do: with --photo-poses the held-out
# photos are lined up with the splats before they are judged, without it they are
# not, so a run without is also marked down for COLMAP's error in those cameras.
# Here each result is judged with them lined up: a "training" of one step at a
# rate of nothing, which changes no splat (tools/run.sh checks that it does not).
set -euo pipefail
[ $# -ge 1 ] || { sed -n '2,8p' "$0" | cut -c3-; exit 2; }
work=$1 steps=${2:-30000} bin=$(realpath "${3:-./osplat}")
D=$work/recon/undistorted
[ -f "$D/sparse/0/images.txt" ] || { echo "no prepared flight in $work (run osplat make on it first)"; exit 1; }
out=$work/try/$steps
mkdir -p "$out"

flags() { case $1 in plain) ;; exposure) echo --photo-exposure ;; poses) echo --photo-poses ;; both) echo --photo-exposure --photo-poses ;; esac; }
for v in plain exposure poses both; do
	ply=$out/$v.ply
	if [ ! -f "$out/$v.trained" ]; then
		go=()
		[ -f "$out/$v.resume" ] && go=(--resume)
		echo "== $v: training, $steps steps (its log: $out/$v.log)"
		# shellcheck disable=SC2046
		"$bin" --colmap "$D" --from-points --sh-degree 3 --train "$steps" $(flags $v) ${go[@]+"${go[@]}"} --export "$ply" >> "$out/$v.log" 2>&1 || { tail -5 "$out/$v.log"; exit 1; }
		: > "$out/$v.trained"
	fi
	if [ ! -f "$out/$v.judged" ]; then
		echo "== $v: judging"
		"$bin" --colmap "$D" --train 1 --photo-lr 1e-9 --sh-degree 3 --photo-poses --export "$out/judge.ply" "$ply" > "$out/$v.judge.log" 2>&1 || { tail -5 "$out/$v.judge.log"; exit 1; }
		grep -q "train: after  held out PSNR" "$out/$v.judge.log" || { echo "no score in $out/$v.judge.log"; exit 1; }
		rm -f "$out"/judge*
		: > "$out/$v.judged"
	fi
done

num() { sed -E "s/.*$1 ([0-9.]+).*/\1/"; }
{
	echo "| $steps steps | held out, brightness fitted | held out | SSIM | training photos | splats |"
	echo "|---|---|---|---|---|---|"
	for v in plain exposure poses both; do
		h=$(grep -m1 "train: after  held out PSNR" "$out/$v.judge.log")
		t=$(grep -m1 "train: after  training photos PSNR" "$out/$v.judge.log")
		n=$(grep "^export: " "$out/$v.log" | tail -1 | grep -oE "[0-9]+" | head -1)
		echo "| $v | $(num "brightness fitted" <<< "$h") dB | $(num PSNR <<< "$h") dB | $(num SSIM <<< "$h") | $(num PSNR <<< "$t") dB | $n |"
	done
} | tee "$out/table.md"
cat <<END

Go by SSIM & the first column: the plain PSNR also holds against a splat that one photo was taken
darker than the rest, which is what --photo-exposure takes out. Under 0.1 dB is noise.
Then look, from the same place: for v in plain exposure poses both; do $bin --tour $out/\$v.ply; done
The table: $out/table.md
END
