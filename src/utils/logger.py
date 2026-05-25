import json
import numpy as np
import os


def save_metrics(path, metrics):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **metrics)


def load_metrics(path):
    data = np.load(path)
    return {k: data[k] for k in data.files}


def append_log(log_path, entry):
    logs = []
    if os.path.exists(log_path):
        with open(log_path, 'r') as f:
            try:
                logs = json.load(f)
            except Exception:
                logs = []
    logs.append(entry)
    with open(log_path, 'w') as f:
        json.dump(logs, f, indent=2)
