# Download a balanced sample of COCO val2017 images
# relevant to the base_manipulation_ontology

import json
import zipfile
import shutil
import requests
from pathlib import Path

ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMAGES_BASE_URL = "http://images.cocodataset.org/val2017/"

DATA_DIR = Path(__file__).parent.parent / "data"
ANNOTATIONS_PATH = DATA_DIR / "instances_val2017.json"
ZIP_PATH = DATA_DIR / "annotations_trainval2017.zip"
IMAGES_DIR = DATA_DIR / "images"

IMAGES_PER_CLASS = 10

CATEGORY_MAP = {
    "person":        "person",
    "bottle":        "object",
    "cup":           "object",
    "bowl":          "object",
    "banana":        "object",
    "apple":         "object",
    "sandwich":      "object",
    "orange":        "object",
    "cake":          "object",
    "vase":          "object",
    "book":          "object",
    "suitcase":      "object",
    "backpack":      "object",
    "handbag":       "object",
    "teddy bear":    "object",
    "sports ball":   "object",
    "frisbee":       "object",
    "wine glass":    "object",
    "knife":         "tool",
    "fork":          "tool",
    "spoon":         "tool",
    "scissors":      "tool",
    "toothbrush":    "tool",
    "hair drier":    "tool",
    "baseball bat":  "tool",
    "tennis racket": "tool",
    "tv":            "interface",
    "laptop":        "interface",
    "cell phone":    "interface",
    "keyboard":      "interface",
    "remote":        "interface",
    "mouse":         "interface",
    "dining table":  "surface",
    "bench":         "surface",
    "bed":           "surface",
    "couch":         "surface",
}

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

def download_image(url, destination):
    if destination.exists():
        print(f"  Already exists: {destination.name}")
        return
    response = requests.get(url, stream=True)
    response.raise_for_status()
    with open(destination, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    print(f"  Downloaded: {destination.name}")

def main():
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    if not ANNOTATIONS_PATH.exists():
        download_and_extract()

    print("Parsing annotations ...")
    with open(ANNOTATIONS_PATH) as f:
        coco = json.load(f)

    # build category id to ontology class lookup
    coco_to_ontology = {}
    for cat in coco["categories"]:
        if cat["name"] in CATEGORY_MAP:
            coco_to_ontology[cat["id"]] = CATEGORY_MAP[cat["name"]]

    # group image ids by ontology class
    print("Filtering images by ontology class ...")
    class_to_images = {cls: set() for cls in set(CATEGORY_MAP.values())}
    for ann in coco["annotations"]:
        if ann["category_id"] in coco_to_ontology:
            cls = coco_to_ontology[ann["category_id"]]
            class_to_images[cls].add(ann["image_id"])

    # build balanced sample
    selected_ids = set()
    for cls, image_ids in class_to_images.items():
        sample = list(image_ids)[:IMAGES_PER_CLASS]
        selected_ids.update(sample)
        print(f"  {cls}: {len(sample)} images selected")

    # build image id to filename lookup
    id_to_filename = {img["id"]: img["file_name"] for img in coco["images"]}

    # download selected images
    print(f"\nDownloading {len(selected_ids)} images ...")
    for image_id in selected_ids:
        filename = id_to_filename[image_id]
        download_image(IMAGES_BASE_URL + filename, IMAGES_DIR / filename)

    print(f"\nDone. {len(selected_ids)} images saved to {IMAGES_DIR}")

if __name__ == "__main__":
    main()