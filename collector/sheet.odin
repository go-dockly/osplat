package collector

import "core:fmt"
import "core:strconv"
import "core:strings"

// The contact sheet, to be written next to images/, so image paths in the
// manifest work as they are. Kept frames are framed green, rejected ones are
// dimmed and framed by reason; hover shows the numbers behind the decision.
@(private)
sheet_html :: proc(sel: Selection) -> string {
	b := strings.builder_make()
	put :: fmt.sbprintf
	s := sel.settings
	put(&b, "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\n<title>Contact sheet: %d of %d kept</title>\n<style>\n%s", sel.kept, sel.frames, SHEET_CSS)
	for r in REASONS do put(&b, "figure.%s {{ border-color:var(--%s); }} .sw.%s {{ background:var(--%s); }}\n", r, r, r, r)
	put(&b, "figure.keep {{ border-color:var(--keep); }} .sw.keep {{ background:var(--keep); }}\nbody.hide-rejected figure:not(.keep) {{ display:none; }}\n")
	for r in REASONS do put(&b, "body.hide-%s figure.%s {{ display:none; }}\n", r, r)
	when_made := sel.generated_at[:16] if len(sel.generated_at) >= 16 else ""
	made, _ := strings.replace_all(when_made, "T", " ", context.temp_allocator)
	put(&b, "\n</style></head>\n<body>\n<h1>%d of %d frames kept</h1>\n<div class=\"meta\">generated %s UTC ·\n", sel.kept, sel.frames, made)
	put(&b, "keyframe every %.2f shift / %.2f residual · blur %.2f× nearby median · flat %.2f · duplicate %.2f</div>\n", s.min_shift, s.min_residual, s.blur_relative, s.flat, s.duplicate)
	put(&b, "<div class=\"bar\">\n  <label><input type=\"checkbox\" id=\"rejected\" checked> rejected</label>\n  <span><span class=\"sw keep\"></span>kept %d</span>\n  ", sel.kept)
	for r in REASONS do if n := sel.reasons[r]; n > 0 do put(&b, `<label><input type="checkbox" class="reason" value="%s" checked> <span class="sw %s"></span>%s %d</label>`, r, r, r, n)
	put(&b, "\n  <label>order <select id=\"order\"><option value=\"time\">time</option><option value=\"sharp\">sharpness</option></select></label>\n</div>\n")
	for src in sel.sources {
		put(&b, "\n<h2>%s</h2>\n<div class=\"meta\">%s · %s · %d frames · %d shots (cuts from %s) · %d kept ·\n", escaped(src.path), escaped(src.category), src.resolution, src.frames, src.shots, src.cuts_from, src.kept)
		put(&b, "rejected: %s · sharpness p10/p50/p90 %.0f/%.0f/%.0f", reasons_text(src.reasons), src.sharpness_p10, src.sharpness_p50, src.sharpness_p90)
		if src.gaps > 0 do put(&b, " · ⚠ %d jumps between samples", src.gaps)
		put(&b, "</div>\n")
		for shot in 0 ..< src.shots {
			frames, kept := 0, 0
			for d in sel.decisions do if d.source == src.path && d.shot == shot {
				frames += 1
				if d.keep do kept += 1
			}
			put(&b, "\n<h3>shot %d · %d frames · %d kept</h3>\n<div class=\"grid\">", shot, frames, kept)
			for d in sel.decisions do if d.source == src.path && d.shot == shot do sheet_figure(&b, d)
			put(&b, "\n</div>")
		}
	}
	put(&b, "\n<script>\n%s</script>\n</body></html>\n", SHEET_JS)
	return strings.to_string(b)
}

@(private = "file")
sheet_figure :: proc(b: ^strings.Builder, d: Decision) {
	put :: fmt.sbprintf
	class, label := "keep", "kept"
	if !d.keep do class, label = d.reason, d.reason
	buf: [64]u8
	sharp := strconv.write_float(buf[:], d.sharpness, 'f', -1, 64, flags = {})
	path := escaped(d.path)
	put(b, "\n<figure class=\"%s%s\" data-t=\"%d\" data-s=\"%s\" title=\"%s\n%s", class, " warn" if d.warn != "" else "", d.timestamp_ms, sharp, path, label)
	if d.ref != "" do put(b, " → %s", escaped(d.ref))
	if d.warn != "" do put(b, "\n%s", escaped(d.warn))
	m := d.metrics
	put(b, "\nsharpness %.0f (%.2f× nearby median)\nbrightness %.0f · contrast %.0f · clipped %.2f · flat %.2f\">\n", d.sharpness, d.relative_sharpness, m.brightness, m.contrast, m.clipped, m.flat)
	put(b, "<a href=\"%s\" target=\"_blank\"><img loading=\"lazy\" src=\"%s\" alt=\"\"></a>\n", path, path)
	sec := d.timestamp_ms / 1000
	put(b, "<figcaption><span>#%d %d:%02d.%d</span><span>%s</span></figcaption>\n</figure>", d.frame, sec / 60, sec % 60, d.timestamp_ms % 1000 / 100, label)
}

// Text for HTML: file names are the person's own.
@(private = "file")
escaped :: proc(s: string) -> string {
	out := s
	for pair in ([][2]string{{"&", "&amp;"}, {"<", "&lt;"}, {">", "&gt;"}, {`"`, "&#34;"}, {"'", "&#39;"}}) do out, _ = strings.replace_all(out, pair[0], pair[1], context.temp_allocator)
	return out
}

@(private = "file")
SHEET_CSS :: `:root { --bg:#16181b; --fg:#e6e6e6; --dim:#8a8f98; --keep:#3fb950; --dark:#8957e5; --bright:#d2a8ff;
  --exposure:#bc8cff; --flat:#58a6ff; --blur:#f85149; --similar:#6e7681; --duplicate:#f0883e; --missing:#ff7b72; }
body { margin:0; padding:16px 20px 60px; background:var(--bg); color:var(--fg); font:13px/1.4 ui-monospace,Menlo,monospace; }
h1 { font-size:16px; margin:0 0 4px; } h2 { font-size:14px; margin:28px 0 2px; } h3 { font-size:12px; margin:14px 0 6px; color:var(--dim); font-weight:normal; }
.meta { color:var(--dim); }
.bar { position:sticky; top:0; background:var(--bg); padding:8px 0; z-index:2; display:flex; gap:14px; flex-wrap:wrap; align-items:center; border-bottom:1px solid #2a2e33; }
.bar label { cursor:pointer; user-select:none; }
.sw { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:4px; vertical-align:-1px; }
.grid { display:flex; flex-wrap:wrap; gap:6px; }
figure { margin:0; width:208px; border:3px solid; border-radius:4px; background:#000; position:relative; }
figure img { display:block; width:100%; aspect-ratio:16/9; object-fit:cover; }
figcaption { padding:2px 5px; font-size:11px; background:#0d0f11; display:flex; justify-content:space-between; }
figure:not(.keep) img { opacity:.4; }
figure:not(.keep):hover img { opacity:1; }
figure.warn::after { content:"⚠"; position:absolute; top:2px; right:6px; color:#f2cc60; text-shadow:0 0 3px #000; }
`

@(private = "file")
SHEET_JS :: `const body = document.body;
document.getElementById('rejected').addEventListener('change', e => body.classList.toggle('hide-rejected', !e.target.checked));
document.querySelectorAll('input.reason').forEach(cb => cb.addEventListener('change', () => body.classList.toggle('hide-' + cb.value, !cb.checked)));
document.getElementById('order').addEventListener('change', e => {
  const key = e.target.value === 'sharp' ? (f => -parseFloat(f.dataset.s)) : (f => parseFloat(f.dataset.t));
  document.querySelectorAll('.grid').forEach(g => [...g.children].sort((a, b) => key(a) - key(b)).forEach(f => g.appendChild(f)));
});
`
