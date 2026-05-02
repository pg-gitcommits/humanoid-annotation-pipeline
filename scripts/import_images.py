# Import downloaded images into Label Studio as annotation tasks

import os
import requests
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

HOST = os.getenv("LABEL_STUDIO_HOST")
API_KEY = os.getenv("LABEL_STUDIO_API_KEY")
PROJECT_ID = os.getenv("LABEL_STUDIO_PROJECT_ID")
IMAGES_DIR = Path(__file__).parent.parent / "data" / "images"

HEADERS = {"Authorization": f"Token {API_KEY}"}

def import_image(image_path):
    url = f"{HOST}/api/projects/{PROJECT_ID}/import"
    with open(image_path, "rb") as f:
        response = requests.post(
            url,
            headers=HEADERS,
            files={"file": (image_path.name, f, "image/jpeg")}
        )
    return response

def main():
    images = list(IMAGES_DIR.glob("*.jpg"))
    if not images:
        print("No images found in data/images/")
        return

    print(f"Importing {len(images)} images into project {PROJECT_ID} ...")
    success = 0
    failed = 0

    for image_path in images:
        response = import_image(image_path)
        if response.status_code in (200, 201):
            success += 1
            print(f"  Imported: {image_path.name}")
        else:
            failed += 1
            print(f"  Failed: {image_path.name} -- {response.status_code} {response.text[:80]}")

    print(f"\nDone. {success} imported, {failed} failed.")

if __name__ == "__main__":
    main()