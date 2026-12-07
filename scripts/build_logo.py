"""Generate the GuardianEye logo, wordmarks and favicons from the source mark.

Source: docs/assets/brand/guardianeye-mark.png (teal eye mark, transparent).

Writes:
    apps/web/public/logo.png        trimmed mark for the dashboard header
    apps/web/src/app/favicon.ico    16/32/48 px
    apps/web/src/app/icon.png       512 px (Next.js app icon)
    apps/web/src/app/apple-icon.png 180 px on the dashboard navy (iOS ignores transparency)
    docs/assets/logo-light.png      wordmark for light backgrounds (README)
    docs/assets/logo-dark.png       wordmark for dark backgrounds (README)

Usage:
    .venv/Scripts/python scripts/build_logo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/assets/brand/guardianeye-mark.png"
NAVY = (11, 17, 32, 255)            # dashboard background (ink-950)
INK_LIGHT = (25, 33, 48, 255)       # "Guardian" on light backgrounds
INK_DARK = (236, 242, 248, 255)     # "Guardian" on dark backgrounds
FONT_CANDIDATES = ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/seguisb.ttf",
                   "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                   "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]


def load_mark() -> Image.Image:
    im = Image.open(SOURCE).convert("RGBA")
    return im.crop(im.getbbox())          # trim transparent margins


def mark_colour(mark: Image.Image) -> tuple[int, int, int, int]:
    a = np.array(mark)
    opaque = a[a[..., 3] > 250][:, :3]
    r, g, b = np.median(opaque, axis=0).astype(int)
    return int(r), int(g), int(b), 255


def square(mark: Image.Image, size: int, pad: float, background=(0, 0, 0, 0)) -> Image.Image:
    canvas = Image.new("RGBA", (size, size), background)
    inner = int(size * (1 - 2 * pad))
    m = mark.copy()
    m.thumbnail((inner, inner), Image.LANCZOS)
    canvas.alpha_composite(m, ((size - m.width) // 2, (size - m.height) // 2))
    return canvas


def font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    sys.exit("No bold font found; add one to FONT_CANDIDATES")


def wordmark(mark: Image.Image, ink, teal, height: int = 300) -> Image.Image:
    m = mark.copy()
    m.thumbnail((height * 2, height), Image.LANCZOS)
    f = font(int(height * 0.62))
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    w1 = probe.textlength("Guardian", font=f)
    w2 = probe.textlength("Eye", font=f)
    gap = int(height * 0.22)
    width = m.width + gap + int(w1 + w2) + 8
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    canvas.alpha_composite(m, (0, (height - m.height) // 2))
    d = ImageDraw.Draw(canvas)
    x = m.width + gap
    ascent, descent = f.getmetrics()
    y = (height - (ascent + descent)) // 2 + int(height * 0.02)
    d.text((x, y), "Guardian", font=f, fill=ink)
    d.text((x + w1, y), "Eye", font=f, fill=teal)
    return canvas.crop(canvas.getbbox())


def main() -> int:
    if not SOURCE.exists():
        sys.exit(f"Missing source mark: {SOURCE}")
    mark = load_mark()
    teal = mark_colour(mark)
    web_public = ROOT / "apps/web/public"
    app_dir = ROOT / "apps/web/src/app"
    assets = ROOT / "docs/assets"
    assets.mkdir(parents=True, exist_ok=True)

    header = mark.copy()
    header.thumbnail((256, 256), Image.LANCZOS)
    header.save(web_public / "logo.png", optimize=True)

    ico = square(mark, 256, 0.04)
    ico.save(app_dir / "favicon.ico", sizes=[(16, 16), (32, 32), (48, 48)])
    square(mark, 512, 0.06).save(app_dir / "icon.png", optimize=True)
    square(mark, 180, 0.16, NAVY).save(app_dir / "apple-icon.png", optimize=True)

    wordmark(mark, INK_LIGHT, teal).save(assets / "logo-light.png", optimize=True)
    wordmark(mark, INK_DARK, teal).save(assets / "logo-dark.png", optimize=True)
    print(f"mark colour #{teal[0]:02x}{teal[1]:02x}{teal[2]:02x}; wrote header logo, favicons and README wordmarks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
