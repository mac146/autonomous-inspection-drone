"""Check a folder of real drone photos for blade damage and write a report.

    python3 perception/inspect_photos.py MY_PHOTOS --out report

Writes report/index.html (worst first, damage outlined) and report/findings.csv.
With --quick it uses the drone's own fast detector instead of the careful one, which is far better
on turbines it has not seen but takes about a second for every 640 x 640 pixels.
The score only ranks findings: it is often near 1 even when wrong. Your photos are only read. The detector misses some damage: see
RESEARCH.md section 6. Use it to decide what to look at first, not to
declare a blade healthy.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2

from perception.blade_detector import HEAD, BladeDetector
from perception.careful_detector import CarefulDetector

CAREFUL_RATE = "about three of four damages on a turbine it had never seen"
TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def found_rate() -> str:
    splits = json.loads(HEAD.with_suffix(".json").read_text())["splits"]
    rates = [s["defects_found"] for s in splits]
    return (f"{min(rates):.0%} to {max(rates):.0%} of defects on photos like those it learnt from, "
            "and far fewer on other turbines")


def inspect(photos: Path, out: Path, detector) -> list:
    """Returns [(file, detections or None if unreadable, thumbnail name)], worst first."""
    files = sorted(p for p in photos.rglob("*") if p.suffix.lower() in TYPES
                   and out.resolve() not in p.resolve().parents)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, path in enumerate(files):
        image = cv2.imread(str(path))
        if image is None:
            rows.append((path, None, ""))
            continue
        found = detector(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        line = max(2, image.shape[1] // 300)
        for d in found:
            x, y, w, h = d.box
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 255), line)
        scale = min(1.0, 900 / max(image.shape[:2]))
        name = f"{i:04d}.jpg"
        cv2.imwrite(str(out / "images" / name), cv2.resize(image, None, fx=scale, fy=scale))
        rows.append((path, found, name))
    return sorted(rows, key=lambda r: -max([d.confidence for d in r[1] or []], default=0))


def write_report(rows, photos: Path, out: Path, rate: str) -> None:
    with open(out / "findings.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["photo", "status", "score", "x", "y", "width", "height"])
        for path, found, _ in rows:
            name = path.relative_to(photos)
            if found is None:
                w.writerow([name, "unreadable"] + [""] * 5)
            elif not found:
                w.writerow([name, "nothing found"] + [""] * 5)
            for d in found or []:
                w.writerow([name, "possible damage", d.confidence, *d.box])
    damaged = sum(bool(f) for _, f, _ in rows)
    unread = sum(f is None for _, f, _ in rows)
    cards = "".join(
        f'<figure><img loading="lazy" src="images/{name}" alt=""><figcaption>'
        f"<b>{html.escape(str(path.relative_to(photos)))}</b><br>"
        + (f"{len(found)} possible damage area{'s' if len(found) != 1 else ''}"
           if found else "Nothing found")
        + "</figcaption></figure>" for path, found, name in rows if found is not None)
    (out / "index.html").write_text(f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>Blade photo check</title><style>
body{{font:16px/1.5 "Segoe UI",system-ui,sans-serif;max-width:1200px;margin:24px auto;padding:0 16px;color:#17222b}}
main{{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:18px}}
figure{{margin:0}}img{{width:100%;border-radius:6px}}figcaption{{overflow-wrap:anywhere}}
</style><h1>Possible damage in {damaged} of {len(rows)} photos</h1>
<p>Strongest signals first. In tests on real photos this detector found {rate}, so
<strong>"Nothing found" does not mean a blade is healthy</strong>. A person should review every photo
that matters.{f" {unread} files could not be read; see findings.csv." if unread else ""}</p>
<main>{cards}</main></html>""", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("photos", type=Path)
    ap.add_argument("--out", type=Path, default=Path("report"))
    ap.add_argument("--quick", action="store_true", help="the fast detector the drone uses in the air")
    args = ap.parse_args()
    if not args.photos.is_dir():
        sys.exit(f"Not a folder: {args.photos}")
    detector, rate = (BladeDetector(), found_rate()) if args.quick else (CarefulDetector(), CAREFUL_RATE)
    rows = inspect(args.photos, args.out, detector)
    if not rows:
        sys.exit("No photos found in that folder.")
    write_report(rows, args.photos, args.out, rate)
    print(f"{sum(bool(f) for _, f, _ in rows)} of {len(rows)} photos show possible damage. "
          f"Open {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
