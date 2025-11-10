import random
import shutil
import re
from pathlib import Path
from typing import Dict, Tuple, List

from PIL import Image, ImageOps
import numpy as np

from config import (
    RAW_DIR, TRAIN_DIR, TEST_DIR,
    IMG_SIZE, TEST_RATIO, SEED
)

random.seed(SEED)
np.random.seed(SEED)

VALID_EXT = {".pgm", ".png", ".jpg", ".jpeg", ".bmp"}

LINE_RE = re.compile(
    r"^(mdb\d{3})\s+([DFG])\s+([A-Z]+)(?:\s+([BM]))?(?:\s+(\d+)\s+(\d+)\s+(\d+))?",
    re.IGNORECASE
)


def find_info_file() -> Path:
    """
    Look for Info.txt in common locations.
    """
    candidates = [
        RAW_DIR / "Info.txt",
        RAW_DIR.parent / "Info.txt",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Info.txt not found. Please place it in 'data/raw/all-mias/'."
    )


def parse_info_line(line: str):
    line = line.strip()
    if not line or line.upper().startswith("REFNUM"):
        return None
    m = LINE_RE.match(line)
    if not m:
        return None
    ref, bg, cls, sev, x, y, r = m.groups()

    # Binary label: abnormal (1) if non-NORM or severity B/M; else normal (0)
    if cls and cls.upper() == "NORM":
        label = 0
    elif sev and sev.upper() in ("B", "M"):
        label = 1
    else:
        label = 1 if (cls and cls.upper() != "NORM") else 0

    coords = None
    if x and y and r:
        coords = (int(x), int(y), int(r))

    return {"ref": ref.lower(), "label": label, "coords": coords}


def parse_info(info_path: Path) -> Dict[str, dict]:
    records = {}
    with info_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            rec = parse_info_line(line)
            if rec and rec["ref"] not in records:
                records[rec["ref"]] = rec
    if not records:
        raise RuntimeError("No valid entries parsed from Info.txt")
    print(f"[INFO] Parsed entries: {len(records)}")
    return records


def index_raw_images(root: Path) -> Dict[str, Path]:
    index = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in VALID_EXT:
            stem = p.stem.lower()
            if stem.startswith("mdb") and stem[3:6].isdigit():
                # last one wins if duplicate keys
                index[stem] = p
    print(f"[INFO] Indexed images: {len(index)}")
    return index


def build_pairs(records: Dict[str, dict], img_index: Dict[str, Path]) -> List[Tuple[dict, Path]]:
    pairs = []
    for ref, rec in records.items():
        p = img_index.get(ref)
        if p and p.exists():
            pairs.append((rec, p))
    if not pairs:
        raise RuntimeError("No images matched Info.txt refs. Check filenames and paths.")
    print(f"[INFO] Matched images: {len(pairs)}")
    return pairs


def crop_roi(img: Image.Image, coords, pad_factor=1.6) -> Image.Image:
    w, h = img.size
    if coords is None:
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        return img.crop((left, top, left + side, top + side))

    x, y, r = coords
    side = int(max(2 * r, 32) * pad_factor)
    left = max(0, x - side // 2)
    top = max(0, y - side // 2)
    right = min(w, left + side)
    bottom = min(h, top + side)
    side = min(right - left, bottom - top)
    right = left + side
    bottom = top + side
    return img.crop((left, top, right, bottom))


def to_rgb_resized(path: Path, size=(224, 224), coords=None) -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        im = im.convert("L")
        roi = crop_roi(im, coords)
        roi = roi.resize(size, Image.BILINEAR)
        # stack grayscale into 3 channels
        return Image.merge("RGB", (roi, roi, roi))


def reset_split_dirs():
    if TRAIN_DIR.exists():
        shutil.rmtree(TRAIN_DIR)
    if TEST_DIR.exists():
        shutil.rmtree(TEST_DIR)

    (TRAIN_DIR / "normal").mkdir(parents=True, exist_ok=True)
    (TRAIN_DIR / "abnormal").mkdir(parents=True, exist_ok=True)
    (TEST_DIR / "normal").mkdir(parents=True, exist_ok=True)
    (TEST_DIR / "abnormal").mkdir(parents=True, exist_ok=True)


def split_list(lst, test_ratio: float):
    random.shuffle(lst)
    k = int(len(lst) * test_ratio)
    return lst[k:], lst[:k]  # train, test


def write_split(items, root: Path, label_name: str):
    for rec, p in items:
        out = root / label_name / f"{rec['ref']}.jpg"
        img = to_rgb_resized(p, IMG_SIZE, rec["coords"])
        img.save(out, quality=95)


def count_by_class(folder: Path):
    if not folder.exists():
        return {}
    return {
        d.name: len(list((folder / d.name).glob("*.jpg")))
        for d in folder.iterdir() if d.is_dir()
    }


def oversample_to_max(root: Path):
    per_class = {
        d.name: sorted((d).glob("*.jpg"))
        for d in root.iterdir() if d.is_dir()
    }
    counts = {c: len(fs) for c, fs in per_class.items()}
    if not counts:
        return
    target = max(counts.values())
    for c, fs in per_class.items():
        need = target - len(fs)
        for i in range(max(0, need)):
            src = random.choice(fs)
            dup = root / c / f"{src.stem}_dup{i}.jpg"
            shutil.copyfile(src, dup)
    print("[INFO] After oversampling:", count_by_class(root))


def prepare_binary_dataset():
    """
    End-to-end:
    - Read Info.txt
    - Match images
    - Crop ROI, resize
    - Train/test split
    - Oversample minority in train
    """
    info_path = find_info_file()
    records = parse_info(info_path)
    img_index = index_raw_images(RAW_DIR)
    pairs = build_pairs(records, img_index)

    pos = [pp for pp in pairs if pp[0]["label"] == 1]
    neg = [pp for pp in pairs if pp[0]["label"] == 0]

    train_pos, test_pos = split_list(pos, TEST_RATIO)
    train_neg, test_neg = split_list(neg, TEST_RATIO)

    reset_split_dirs()
    write_split(train_pos, TRAIN_DIR, "abnormal")
    write_split(train_neg, TRAIN_DIR, "normal")
    write_split(test_pos, TEST_DIR, "abnormal")
    write_split(test_neg, TEST_DIR, "normal")

    print("[INFO] Counts before oversampling:")
    print("  Train:", count_by_class(TRAIN_DIR))
    print("  Test :", count_by_class(TEST_DIR))

    oversample_to_max(TRAIN_DIR)

    print("[INFO] Final counts:")
    print("  Train:", count_by_class(TRAIN_DIR))
    print("  Test :", count_by_class(TEST_DIR))
