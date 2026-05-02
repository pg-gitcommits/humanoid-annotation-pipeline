# Print all COCO val2017 category names and ids

import json
import zipfile
import shutil
import requests
from pathlib import Path

ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
DATA_DIR = Path(__file__).parent.parent / "data"
ANNOTATIONS_PATH = DATA_DIR / "instances_val2017.json"
ZIP_PATH = DATA_DIR / "annotations_trainval2017.zip"

def download_and_extract():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading annotations zip (this will take a few minutes) ...")
    response = requests.get(ANNOTATIONS_URL, stream=True)
    response.raise_for_status()
    with open(ZIP_PATH, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)

    print("Extracting instances_val2017.json ...")
    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extract("annotations/instances_val2017.json", DATA_DIR)

    shutil.move(
        str(DATA_DIR / "annotations" / "instances_val2017.json"),
        str(ANNOTATIONS_PATH)
    )

    ZIP_PATH.unlink()
    print("Done.\n")

def main():
    if not ANNOTATIONS_PATH.exists():
        download_and_extract()

    print("Parsing ...")
    with open(ANNOTATIONS_PATH) as f:
        coco = json.load(f)

    print(f"\n{len(coco['categories'])} categories found:\n")
    for cat in sorted(coco["categories"], key=lambda x: x["id"]):
        print(f"  {cat['id']:3}  {cat['name']}")

if __name__ == "__main__":
    main()