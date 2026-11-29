import hashlib
import json
import wave

import numpy as np

HZ = 20
N = 40
SR = 24000
S = N * SR // HZ


CAMERAS = ["agentview", "robot0_eye_in_hand"]
SCENE = {"suite": "libero_goal", "task_id": 0}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def digest(array):
    return hashlib.sha256(array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes(order="C")).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wav(path, samples, rate=SR):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", ""))
        stream.writeframes(np.asarray(samples, dtype="<i2").tobytes())


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
