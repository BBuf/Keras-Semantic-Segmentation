"""Exercise the archived U-Net training entry points with synthetic masks."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def run_training(directory, script):
    # Keep image dimensions divisible by 16 for the four downsampling stages.
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[:, 16:, 2] = 255
    mask = (image[:, :, 2] > 0).astype(np.uint8)
    dataset = directory / "data" / "fixture"
    for split in ("train", "test"):
        for kind, array in (("image", image), ("label", mask)):
            folder = dataset / (split + "_" + kind)
            folder.mkdir(parents=True)
            if not cv2.imwrite(str(folder / "sample.png"), array):
                raise RuntimeError("Could not write " + str(folder))

    command = [
        sys.executable, str(ROOT / script), "--dataset_name", "fixture",
        "--epochs", "1", "--input_height", "32", "--input_width", "32",
        "--train_batch_size", "1", "--val_batch_size", "1",
    ]
    subprocess.run(command, check=True, cwd=str(directory),
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"))
    checkpoints = list((directory / "weights").rglob("*.hdf5"))
    if len(checkpoints) != 1:
        raise AssertionError(checkpoints)
    with h5py.File(str(checkpoints[0]), "r") as weights:
        if "layer_names" not in weights.attrs or "model_config" in weights.attrs:
            raise AssertionError("Expected a weights-only Keras checkpoint")
        for layer in weights.values():
            for name in layer.attrs["weight_names"]:
                if not np.isfinite(layer[name][:]).all():
                    raise AssertionError("Non-finite weights in " + str(name))
    print(script, "saved one finite weights-only checkpoint")


if __name__ == "__main__":
    for entry in ("train.py", "new_train.py"):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_training(Path(tmpdir), entry)
