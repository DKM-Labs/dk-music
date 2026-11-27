"""Deterministic seeded gradient album cover generator (CPU/NumPy, zero VRAM)."""
import hashlib
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from backend.config import OUTPUT_DIR

# Curated atmospheric multi-stop palettes: (base_rgb, accent1_rgb, accent2_rgb, accent3_rgb)
_PALETTES = [
    ((18, 18, 24), (235, 112, 46), (168, 52, 68), (245, 198, 120)),
    ((14, 20, 28), (45, 168, 184), (92, 86, 214), (210, 238, 245)),
    ((22, 16, 28), (216, 76, 134), (110, 62, 196), (248, 178, 146)),
    ((16, 22, 19), (74, 184, 136), (34, 108, 126), (224, 232, 176)),
    ((24, 18, 16), (224, 132, 54), (132, 48, 38), (242, 224, 196)),
    ((15, 17, 26), (86, 136, 235), (42, 68, 148), (196, 218, 255)),
    ((26, 16, 20), (228, 88, 72), (144, 44, 96), (244, 206, 168)),
    ((18, 20, 22), (196, 164, 92), (96, 114, 132), (236, 228, 208)),
]


def _seed_rng(prompt: str, seed: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{prompt.strip().lower()}".encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], "big")
    return np.random.default_rng(seed_int)


def generate_seeded_cover(
    prompt: str,
    seed: int = 42,
    size: int = 512,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, str]:
    """Render a deterministic 512x512 multi-blob gradient cover with subtle grain."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = _seed_rng(prompt, int(seed))

    base, c1, c2, c3 = _PALETTES[int(rng.integers(0, len(_PALETTES)))]
    colors = [np.array(c, dtype=np.float32) for c in (c1, c2, c3)]
    base_arr = np.array(base, dtype=np.float32)

    coords = np.linspace(0.0, 1.0, size, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")

    # Directional base wash
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    proj = (xx - 0.5) * np.cos(angle) + (yy - 0.5) * np.sin(angle) + 0.5
    proj = np.clip(proj, 0.0, 1.0)[..., None]
    canvas = base_arr * (1.0 - 0.35 * proj) + colors[0] * (0.28 * proj)

    # Layer 3 soft radial color blooms
    for col in colors:
        cx = float(rng.uniform(0.12, 0.88))
        cy = float(rng.uniform(0.12, 0.88))
        sx = float(rng.uniform(0.28, 0.62))
        sy = float(rng.uniform(0.28, 0.62))
        rot = float(rng.uniform(0.0, np.pi))
        dx = xx - cx
        dy = yy - cy
        rx = dx * np.cos(rot) - dy * np.sin(rot)
        ry = dx * np.sin(rot) + dy * np.cos(rot)
        dist2 = (rx / sx) ** 2 + (ry / sy) ** 2
        weight = np.exp(-1.8 * dist2)[..., None]
        strength = float(rng.uniform(0.45, 0.82))
        canvas = canvas * (1.0 - strength * weight) + col * (strength * weight)

    # Subtle radial vignette & fine film grain
    vignette = 1.0 - 0.32 * np.clip(((xx - 0.5) ** 2 + (yy - 0.5) ** 2) * 2.2, 0.0, 1.0)
    canvas *= vignette[..., None]
    grain = rng.normal(0.0, 3.2, size=(size, size, 1)).astype(np.float32)
    canvas = np.clip(canvas + grain, 0.0, 255.0).astype(np.uint8)

    img = Image.fromarray(canvas, mode="RGB")

    # Minimal geometric vinyl/ring watermark in soft translucent cream
    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    ring_cx = int(rng.uniform(0.32, 0.68) * size)
    ring_cy = int(rng.uniform(0.32, 0.68) * size)
    max_r = int(rng.uniform(0.28, 0.44) * size)
    for idx in range(int(rng.integers(2, 5))):
        r = max_r - idx * int(size * 0.055)
        if r <= 12:
            break
        alpha = 26 - idx * 4
        draw.ellipse(
            (ring_cx - r, ring_cy - r, ring_cx + r, ring_cy + r),
            outline=(250, 244, 236, max(10, alpha)),
            width=2,
        )

    composed = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    out_name = f"cover_{time.strftime('%Y%m%d_%H%M%S')}_{int(rng.integers(1000, 9999))}_seed{seed}.png"
    composed.save(output_dir / out_name, format="PNG")
    return {"filename": out_name, "url": f"/outputs/{out_name}"}
