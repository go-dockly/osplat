# Set owgpu's renders beside Brush's, photo by photo, for the same .ply.
#
#   1. Brush: train with eval renders saved, exporting at the same step as an
#      eval, e.g.
#        brush DIR --eval-split-every 8 --eval-save-to-disk \
#              --eval-every 30000 --export-every 30000 --total-train-iters 30000
#      gives  DIR_exports/eval_30000/**.png  and  DIR_exports/export_30000.ply
#   2. owgpu: render that .ply for the same held-out photos
#        ./splatview --colmap DIR --train 0 --photo-sh \
#              --photo-renders owgpu_renders DIR_exports/export_30000.ply
#   3. python3 tools/render_diff.py --brush DIR_exports/eval_30000 \
#              --owgpu owgpu_renders --photos DIR/images [--out diff]
#
# Per photo: PSNR of each render against the photo (the scores each tool
# should report), PSNR of owgpu's render against Brush's (the two renderers on
# one file and one camera: should be 40 dB or more), and the shift between
# them by phase correlation, to a tenth of a pixel. A steady shift means the
# cameras disagree (principal point, pixel centre, resize); agreement on
# shift but a low PSNR between the renders points at the rasteriser or the
# colour; both renders agreeing with each other but scoring low against the
# photos points at the photos (which file, its size, its orientation).
#
# Needs numpy and opencv-python. Both renders must be at the photos' training
# size (Brush's --max-resolution and owgpu's --photo-size, 1920 by default).
import argparse, csv, os, sys
import numpy as np
import cv2

ap = argparse.ArgumentParser(description="Set owgpu's renders beside Brush's, photo by photo, for the same .ply (see the comment at the top).")
ap.add_argument("--brush", help="Brush's eval_N folder (searched recursively for .png); leave out to set owgpu's renders against the photos alone")
ap.add_argument("--owgpu", required=True, help="owgpu's --photo-renders folder")
ap.add_argument("--photos", required=True, help="the photos (COLMAP's images folder)")
ap.add_argument("--out", help="write a CSV and |owgpu - Brush| heat maps of the worst photos here")
ap.add_argument("--base", action="store_true", help="use owgpu's base-colour renders even where NAME_sh.png exists")
args = ap.parse_args()


def index(folder, exts):
    found = {}
    for root, _, files in os.walk(folder):
        for f in files:
            stem, ext = os.path.splitext(f)
            if ext.lower() in exts:
                found.setdefault(stem, os.path.join(root, f))
    return found


def load(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        sys.exit("cannot read " + path)
    return img


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2) / 255.0**2
    return 99.0 if mse == 0 else 10 * np.log10(1 / mse)


def shift(a, b):
    """(dx, dy) in pixels that moves b onto a: phase correlation, Hann windowed."""
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64)
    win = cv2.createHanningWindow(ga.shape[::-1], cv2.CV_64F)
    (dx, dy), response = cv2.phaseCorrelate(gb, ga, win)
    return dx, dy, response


brush = index(args.brush, {".png"}) if args.brush else None
owgpu_all = index(args.owgpu, {".png"})
photos = index(args.photos, {".png", ".jpg", ".jpeg", ".tif", ".tiff"})
stems = sorted(s for s in owgpu_all if not s.endswith("_sh"))
if not stems:
    sys.exit("no renders in " + args.owgpu + ": run splatview with --photo-renders")

rows, missing, resized = [], [], 0
for stem in stems:
    ow_path = owgpu_all.get(stem + "_sh") if not args.base else None
    ow_path = ow_path or owgpu_all[stem]
    if stem not in photos or (brush is not None and stem not in brush):
        missing.append(stem)
        continue
    ow, ph = load(ow_path), load(photos[stem])
    if brush is None:
        if ph.shape != ow.shape:
            ph = cv2.resize(ph, (ow.shape[1], ow.shape[0]), interpolation=cv2.INTER_AREA)
            resized += 1
        pdx, pdy, resp = shift(ph, ow)
        rows.append(dict(photo=stem, owgpu_vs_photo=psnr(ow, ph), owgpu_dx_to_photo=pdx, owgpu_dy_to_photo=pdy, response=resp, sh=ow_path.endswith("_sh.png")))
        continue
    br = load(brush[stem])
    if br.shape != ow.shape:
        sys.exit("%s: Brush's render is %dx%d, owgpu's %dx%d: give both the same photo size" % (stem, br.shape[1], br.shape[0], ow.shape[1], ow.shape[0]))
    if ph.shape != ow.shape:
        ph = cv2.resize(ph, (ow.shape[1], ow.shape[0]), interpolation=cv2.INTER_AREA)
        resized += 1
    dx, dy, resp = shift(br, ow)
    pdx, pdy, _ = shift(ph, ow)
    bdx, bdy, _ = shift(ph, br)
    rows.append(dict(photo=stem, brush_vs_photo=psnr(br, ph), owgpu_vs_photo=psnr(ow, ph), owgpu_vs_brush=psnr(ow, br),
                     dx=dx, dy=dy, response=resp, owgpu_dx_to_photo=pdx, owgpu_dy_to_photo=pdy, brush_dx_to_photo=bdx, brush_dy_to_photo=bdy,
                     sh=ow_path.endswith("_sh.png")))

if not rows:
    sys.exit("no photo has all three: an owgpu render, a Brush render and the photo (by file stem)")

if brush is None:
    for r in rows:
        print("%-28s owgpu %6.2f dB against the photo, shift %+.2f %+.2f px" % (r["photo"][:28], r["owgpu_vs_photo"], r["owgpu_dx_to_photo"], r["owgpu_dy_to_photo"]))
    col = lambda k: np.array([r[k] for r in rows])
    dx, dy = col("owgpu_dx_to_photo"), col("owgpu_dy_to_photo")
    mdx, mdy = np.median(dx), np.median(dy)
    print()
    print("%d photos%s: owgpu %.2f dB against the photos (mean)" % (len(rows), ", %d without a photo left out" % len(missing) if missing else "", col("owgpu_vs_photo").mean()))
    print("  shift owgpu -> photo: median %+.2f %+.2f px, spread (IQR) %.2f %.2f px" % (mdx, mdy, np.subtract(*np.percentile(dx, [75, 25])), np.subtract(*np.percentile(dy, [75, 25]))))
    if abs(mdx) > 0.25 or abs(mdy) > 0.25:
        print("verdict: owgpu draws these photos' cameras %.2f, %.2f px off the photos: a camera or image bug in owgpu, and every run trained on misaligned targets" % (mdx, mdy))
    else:
        print("verdict: owgpu's cameras line up with the photos; look at the difference images for what else differs")
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        for r in sorted(rows, key=lambda r: r["owgpu_vs_photo"])[:3]:
            stem = r["photo"]
            ow = load(owgpu_all.get(stem + "_sh") if r["sh"] else owgpu_all[stem])
            ph = cv2.resize(load(photos[stem]), (ow.shape[1], ow.shape[0]), interpolation=cv2.INTER_AREA)
            d = cv2.absdiff(ow, ph).max(axis=2)
            heat = cv2.applyColorMap(cv2.convertScaleAbs(d, alpha=4), cv2.COLORMAP_INFERNO)
            cv2.imwrite(os.path.join(args.out, stem + "_vs_photo.png"), np.hstack([ph, ow, heat]))
        print("wrote the worst 3 to %s as photo | owgpu | 4 x |difference|" % args.out)
    sys.exit(0)

for r in rows:
    print("%-28s photo: Brush %6.2f dB  owgpu %6.2f dB  |  owgpu vs Brush %6.2f dB, shift %+.2f %+.2f px" % (
        r["photo"][:28], r["brush_vs_photo"], r["owgpu_vs_photo"], r["owgpu_vs_brush"], r["dx"], r["dy"]))

col = lambda k: np.array([r[k] for r in rows])
n = len(rows)
print()
print("%d photos%s%s" % (n, ", %d without a match left out" % len(missing) if missing else "", ", photos resized to the renders" if resized else ""))
print("  against the photos: Brush %.2f dB, owgpu %.2f dB (mean)" % (col("brush_vs_photo").mean(), col("owgpu_vs_photo").mean()))
print("  owgpu against Brush: %.2f dB mean, %.2f worst" % (col("owgpu_vs_brush").mean(), col("owgpu_vs_brush").min()))
mdx, mdy = np.median(col("dx")), np.median(col("dy"))
print("  shift owgpu -> Brush: median %+.2f %+.2f px, spread (IQR) %.2f %.2f px" % (
    mdx, mdy, np.subtract(*np.percentile(col("dx"), [75, 25])), np.subtract(*np.percentile(col("dy"), [75, 25]))))
print("  shift to the photo: owgpu median %+.2f %+.2f px, Brush %+.2f %+.2f px" % (
    np.median(col("owgpu_dx_to_photo")), np.median(col("owgpu_dy_to_photo")), np.median(col("brush_dx_to_photo")), np.median(col("brush_dy_to_photo"))))
if not all(col("sh")):
    print("  note: owgpu's base-colour renders were used for %d photos (no --photo-sh): Brush's eval draws the SH" % int(n - col("sh").sum()))

print()
if abs(mdx) > 0.25 or abs(mdy) > 0.25:
    print("verdict: the renders are offset by a steady %.2f, %.2f px: the cameras disagree (principal point, pixel centre or resize)" % (mdx, mdy))
elif col("owgpu_vs_brush").mean() >= 40:
    print("verdict: the two renderers agree on this file; a gap against the photos is the training's, not the judge's")
else:
    print("verdict: aligned but different by %.1f dB: the rasteriser or the colour (SH, clamps, background) differs" % col("owgpu_vs_brush").mean())

if args.out:
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "render_diff.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in sorted(rows, key=lambda r: r["owgpu_vs_brush"])[:3]:
        stem = r["photo"]
        ow = load(owgpu_all.get(stem + "_sh") if r["sh"] else owgpu_all[stem])
        br = load(brush[stem])
        d = cv2.absdiff(ow, br).max(axis=2)
        heat = cv2.applyColorMap(cv2.convertScaleAbs(d, alpha=4), cv2.COLORMAP_INFERNO)
        cv2.imwrite(os.path.join(args.out, stem + "_diff.png"), np.hstack([br, ow, heat]))
    print("wrote %s/render_diff.csv and the worst 3 as Brush | owgpu | 4 x |difference|" % args.out)
