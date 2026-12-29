"""Build demo assets: 960x240 previews, contact sheet and report screenshots."""

from pathlib import Path

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = ROOT / "results" / "videos"

JOBS = [
    ("comparison_222279_medium.mp4", [210, 422, 633]),
    ("comparison_76621-559757958_medium.mp4", [167, 335, 502]),
    ("comparison_test.mp4", [142, 284, 426]),
]
PREVIEW_SIZE = (960, 240)


def make_preview(name):
    src = VIDEOS / name
    dst = VIDEOS / name.replace("comparison_", "preview_comparison_", 1)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, PREVIEW_SIZE)
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open writer {dst}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(cv2.resize(frame, PREVIEW_SIZE))
    cap.release()
    writer.release()
    return dst


def grab(name, index):
    cap = cv2.VideoCapture(str(VIDEOS / name))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot read frame {index} of {name}")
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def stack(images, out_path):
    sheet = Image.new("RGB", (max(i.width for i in images), sum(i.height for i in images)), "white")
    y = 0
    for image in images:
        sheet.paste(image, (0, y))
        y += image.height
    sheet.save(out_path)
    return out_path


def main():
    for name, _ in JOBS:
        print("preview:", make_preview(name).name)
    report = stack([grab(name, idx[1]) for name, idx in JOBS], VIDEOS / "report_screenshots.png")
    sheet = stack(
        [grab(name, i) for name, idxs in JOBS for i in idxs],
        VIDEOS / "comparison_contact_sheet.png",
    )
    print("saved:", report.name, report.stat().st_size, "bytes")
    print("saved:", sheet.name, sheet.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
