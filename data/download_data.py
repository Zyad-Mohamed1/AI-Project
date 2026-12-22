"""Put the Garbage Classification (12 classes) dataset in data/raw/garbage_classification.

    python data/download_data.py                     # download from Kaggle
    python data/download_data.py path/to/archive.zip # use a zip you already downloaded
"""
import shutil
import sys
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parent / "raw"
TARGET = RAW / "garbage_classification"

if TARGET.exists():
    print("The dataset is already here:", TARGET)
elif len(sys.argv) > 1:
    with zipfile.ZipFile(sys.argv[1]) as archive:
        archive.extractall(RAW)
else:
    import kagglehub

    source = Path(kagglehub.dataset_download("mostafaabla/garbage-classification"))
    shutil.copytree(source / "garbage_classification", TARGET)

print(sum(1 for _ in TARGET.glob("*/*")), "images in", sum(1 for p in TARGET.iterdir() if p.is_dir()), "classes")
