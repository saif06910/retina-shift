"""Train, calibrate and stress-test a small fundus-image classifier."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torch import nn

SEED = 2026
URL = "https://zenodo.org/records/10519652/files/retinamnist_64.npz?download=1"
MD5 = "afda852cc34dcda56f86ad2b2457dbcc"
CONDITIONS = ("clean", "blur", "underexposed", "combined")


def download(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and hashlib.md5(destination.read_bytes()).hexdigest() == MD5:
        return
    temporary = destination.with_suffix(".part")
    try:
        with urllib.request.urlopen(URL, timeout=90) as response:
            temporary.write_bytes(response.read(15_000_000))
        if hashlib.md5(temporary.read_bytes()).hexdigest() != MD5:
            raise ValueError("RetinaMNIST archive checksum mismatch")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def transform(images, condition):
    if condition == "clean":
        return images
    transformed = []
    for row in images:
        image = Image.fromarray(row)
        if condition in ("blur", "combined"):
            image = image.filter(ImageFilter.GaussianBlur(2.5))
        if condition in ("underexposed", "combined"):
            image = ImageEnhance.Brightness(image).enhance(0.42)
        transformed.append(np.asarray(image))
    return np.stack(transformed)


def tensor(images):
    return torch.from_numpy(images).permute(0, 3, 1, 2).float().div(255)


def classifier():
    return nn.Sequential(
        nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.BatchNorm2d(16), nn.ReLU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
        nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
        nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(256, 1), nn.Flatten(0),
    )


@torch.inference_mode()
def logits(model, images):
    return torch.cat([model(batch) for batch in tensor(images).split(64)])


def calibrate(validation_logits, labels):
    """Fit one temperature on validation scores without moving the class boundary."""
    candidates = torch.logspace(-1, 1, 101)
    scaled = validation_logits[:, None] / candidates
    targets = torch.from_numpy(labels).float()[:, None].expand_as(scaled)
    losses = nn.functional.binary_cross_entropy_with_logits(scaled, targets, reduction="none")
    return float(candidates[losses.mean(dim=0).argmin()])


def statistics(scores, labels, accepted):
    """Measure errors on accepted images and ranking on the complete set."""
    predicted = scores >= 0.5
    positive, negative = scores[labels == 1], scores[labels == 0]
    pairs = positive[:, None] - negative[None, :]
    return {
        "n": len(labels), "accepted": int(accepted.sum()),
        "coverage": float(accepted.mean()),
        "error": float((predicted[accepted] != labels[accepted]).mean()) if accepted.any() else "",
        "auroc": float(((pairs > 0) + 0.5 * (pairs == 0)).mean()) if pairs.size else "",
        "brier": float(np.square(scores - labels).mean()),
    }


def run(source, results, artifact, epochs, smoke):
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    if smoke:
        rng = np.random.default_rng(SEED)
        splits = [(rng.integers(0, 256, (24, 64, 64, 3), dtype=np.uint8),
                   np.arange(24) % 2) for _ in range(3)]
    else:
        if hashlib.md5(source.read_bytes()).hexdigest() != MD5:
            raise ValueError("Use the pinned RetinaMNIST 64 archive")
        with np.load(source, allow_pickle=False) as archive:
            splits = [(archive[f"{split}_images"], (archive[f"{split}_labels"].ravel() >= 2).astype(int))
                      for split in ("train", "val", "test")]
    (train, y_train), (validation, y_val), (test, y_test) = splits
    inputs, targets = tensor(train), torch.from_numpy(y_train).float()
    model = classifier()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(epochs):
        for indexes in torch.randperm(len(train)).split(32):
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(model(inputs[indexes]), targets[indexes])
            loss.backward()
            optimizer.step()
    model.eval()
    val_logits = torch.cat([logits(model, transform(validation, name)) for name in CONDITIONS])
    temperature = calibrate(val_logits, np.tile(y_val, len(CONDITIONS)))
    val_scores = torch.sigmoid(val_logits / temperature).numpy()
    # Freeze the threshold before looking at test images or labels.
    threshold = float(np.quantile(np.maximum(val_scores, 1 - val_scores), 0.20))
    rows = []
    for name in CONDITIONS:
        raw = logits(model, transform(test, name))
        uncalibrated = torch.sigmoid(raw).numpy()
        calibrated = torch.sigmoid(raw / temperature).numpy()
        everything = np.ones(len(test), dtype=bool)
        selected = np.maximum(calibrated, 1 - calibrated) >= threshold
        for policy, scores, kept in (("always", uncalibrated, everything),
                                     ("calibrated", calibrated, everything),
                                     ("defer", calibrated, selected)):
            rows.append({"condition": name, "policy": policy, **statistics(scores, y_test, kept)})
    results.mkdir(parents=True, exist_ok=True)
    with (results / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    artifact.mkdir(parents=True, exist_ok=True)
    graph = torch.jit.trace(model, torch.zeros(1, 3, 64, 64))
    graph.save(str(artifact / "classifier.pt"))
    document = {
        "version": "retinamnist-cnn-v1", "temperature": temperature, "threshold": threshold,
        "input_size": 64, "seed": SEED, "epochs": epochs, "torch": str(torch.__version__),
        "smoke": smoke, "weights_sha256": hashlib.sha256((artifact / "classifier.pt").read_bytes()).hexdigest(),
    }
    (artifact / "model.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    (results / "run.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("download", "run", "smoke"))
    parser.add_argument("--data", type=Path, default=Path("data/retinamnist_64.npz"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--artifact", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.stage == "download":
        download(args.data)
    elif args.stage == "smoke":
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            path = Path(directory)
            run(args.data, path / "results", path / "model", 1, True)
            assert len((path / "results" / "metrics.csv").read_text().splitlines()) == 13
    else:
        if args.epochs < 1:
            parser.error("--epochs must be positive")
        run(args.data, args.results, args.artifact, args.epochs, False)


if __name__ == "__main__":
    main()
