# Request pre-label predictions for all tasks in the project

import os
import requests
from dotenv import load_dotenv

load_dotenv()

HOST = os.getenv("LABEL_STUDIO_HOST")
API_KEY = os.getenv("LABEL_STUDIO_API_KEY")
PROJECT_ID = os.getenv("LABEL_STUDIO_PROJECT_ID")
ML_BACKEND_ID = 1

HEADERS = {
    "Authorization": f"Token {API_KEY}",
    "Content-Type": "application/json"
}

def get_all_tasks():
    url = f"{HOST}/api/tasks?project={PROJECT_ID}&page_size=100"
    response = requests.get(url, headers=HEADERS)
    response.raise_for_status()
    return response.json()["tasks"]

def get_prediction_from_backend(task):
    url = "http://localhost:9090/predict"
    payload = {"tasks": [task], "label_config": ""}
    response = requests.post(url, json=payload, timeout=30)
    response.raise_for_status()
    data = response.json()
    return data.get("results", [])

def save_prediction(task_id, result, score):
    url = f"{HOST}/api/predictions/"
    payload = {
        "task":          task_id,
        "project":       int(PROJECT_ID),
        "result":        result,
        "score":         score,
        "model_version": "ssd-mobilenet-v2",
    }
    response = requests.post(url, headers=HEADERS, json=payload)
    return response.status_code, response.text

def main():
    print("Fetching tasks ...")
    tasks = get_all_tasks()
    print(f"Found {len(tasks)} tasks\n")

    success = 0
    failed  = 0

    for task in tasks:
        task_id = task["id"]
        try:
            predictions = get_prediction_from_backend(task)
            if not predictions:
                print(f"  Task {task_id}: no predictions returned")
                failed += 1
                continue

            pred    = predictions[0]
            result  = pred.get("result", [])
            score   = pred.get("score", 0.0)

            status, text = save_prediction(task_id, result, score)
            if status in (200, 201):
                print(f"  Task {task_id}: saved {len(result)} regions")
                success += 1
            else:
                print(f"  Task {task_id}: save failed ({status}) {text[:80]}")
                failed += 1

        except Exception as e:
            print(f"  Task {task_id}: error -- {e}")
            failed += 1

    print(f"\nDone. {success} saved, {failed} failed.")

if __name__ == "__main__":
    main()