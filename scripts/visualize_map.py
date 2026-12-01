"""Export map previews without resampling any occupancy or valid-space pixels."""
import argparse
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PADDING = 16
HEADER = 52


def title_font():
    for name in ("DejaVuSans.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        try:
            return ImageFont.truetype(name, 24)
        except OSError:
            pass
    return ImageFont.load_default()


def save_preview(occ, valid_space, output, mode="full"):
    """Paste native-resolution panels: exactly one output pixel per map cell."""
    if occ.ndim != 2 or occ.shape != valid_space.shape:
        raise ValueError("Expected matching two-dimensional occupancy and valid-space maps")
    # The prepared occupancy arrays use uint8 0=occupied, 254=free.
    # Direct PNG export preserves those intensities and every thin wall pixel.
    occupancy = Image.fromarray(occ).convert("L")
    if mode == "occ-only":
        occupancy.save(output)
        return occupancy.size
    if mode != "full":
        raise ValueError("mode must be full or occ-only")
    valid = Image.fromarray((valid_space > 0).astype(np.uint8) * 255)
    width, height = occupancy.size
    canvas = Image.new("RGB", (2 * width + 3 * PADDING, height + HEADER + PADDING), "white")
    draw = ImageDraw.Draw(canvas)
    font = title_font()
    for x, title, image in ((PADDING, "Occupancy", occupancy),
                            (width + 2 * PADDING, "Valid space", valid)):
        draw.text((x, 10), title, fill="black", font=font)
        canvas.paste(image, (x, HEADER))
    canvas.save(output)
    return canvas.size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path,
                        default=Path(__file__).resolve().parent.parent / "kth_test_maps",
                        help="Dataset folder containing map subfolders")
    parser.add_argument("--mode", choices=["full", "occ-only"], default="full",
                        help="Native-size occupancy+valid-space preview or raw occupancy PNG")
    parser.add_argument("--count", type=int, default=10, help="Number of maps to sample for rendering")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    map_folders = [folder for folder in args.folder.iterdir()
                   if folder.is_dir() and (folder / "occ_map.npy").is_file()
                   and (folder / "valid_space.npy").is_file()]
    if len(map_folders) < args.count:
        parser.error(f"Expected at least {args.count} maps in {args.folder}, found {len(map_folders)}")
    output_folder = Path(__file__).resolve().parent / "map_previews"
    output_folder.mkdir(exist_ok=True)
    for folder in random.sample(map_folders, args.count):
        occ = np.load(folder / "occ_map.npy", allow_pickle=False)
        valid_space = np.load(folder / "valid_space.npy", allow_pickle=False)
        suffix = "_occ_only" if args.mode == "occ-only" else ""
        output = output_folder / f"{folder.name}{suffix}.png"
        size = save_preview(occ, valid_space, output, args.mode)
        print(f"Saved preview to: {output} (map shape={occ.shape}, PNG size={size}, 1 pixel per cell)")


if __name__ == "__main__":
    main()
