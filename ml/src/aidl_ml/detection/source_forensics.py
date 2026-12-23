"""Measure source cues on fixed, train/validation-only dental cohorts."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torchvision.transforms import functional as TF

from aidl_ml.detection import CLASSES
from aidl_ml.detection.data import sha
from aidl_ml.detection.image_classifier import MEAN, STD
from aidl_ml.detection.shortcut_study import (
    condition_metrics,
    encoder,
    gray_world,
    paired_source_examples,
    targets,
)

VIEWS = ("original", "white_balance", "crop", "square", "white_balance_crop", "geometry", "photometry")


def rank(row):
    return hashlib.sha256(("42:" + row["id"]).encode()).digest()


def cohort(rows):
    """Sample sources and target-positive strata without touching the test split."""
    counts = Counter((r["source"], r["split"]) for r in rows)
    sources = sorted(s for s, split in counts if split == "train"
                     and counts[s, "train"] >= 20 and counts[s, "valid"] >= 5)
    selected = set()
    for source in sources:
        for split, cap in (("train", 120), ("valid", 40)):
            pool = [i for i, r in enumerate(rows) if r["source"] == source and r["split"] == split]
            selected.update(sorted(pool, key=lambda i: rank(rows[i]))[:cap])
        for c in CLASSES:
            for split, cap in (("train", 60), ("valid", 20)):
                pool = [i for i, r in enumerate(rows) if r["source"] == source
                        and r["split"] == split and c in r["positive"]]
                selected.update(sorted(pool, key=lambda i: rank(rows[i]))[:cap])
    return sorted(selected), sources


def balance(rows, indices, signature=False):
    """Equalize source counts, optionally within complete recorded label signatures."""
    cells = defaultdict(lambda: defaultdict(list))
    for i in indices:
        r = rows[i]
        key = (tuple(r["positive"]), tuple(r["ambiguous"])) if signature else ()
        cells[key][r["source"]].append(i)
    result = []
    for sources in cells.values():
        if len(sources) < 2:
            continue
        n = min(map(len, sources.values()))
        for items in sources.values():
            result.extend(sorted(items, key=lambda i: rank(rows[i]))[:n])
    return sorted(result)


def photographic_features(row):
    """Measure pixels and file properties without using names or folder paths."""
    if "archive" in row:
        raise ValueError("Forensic cohort must use canonical images")
    with Image.open(row["path"]) as im:
        width, height = im.size
        fmt = im.format or ""
        metadata = [np.log1p(width), np.log1p(height), width / max(height, 1),
                    float(fmt == "JPEG"), float(fmt == "PNG"), float(len(im.getexif()) > 0)]
        im.draft("RGB", (96, 96))
        rgb = np.asarray(im.convert("RGB").resize((96, 96)), dtype=np.float32) / 255
    hsv = np.asarray(Image.fromarray((rgb * 255).astype(np.uint8)).convert("HSV"), dtype=np.float32) / 255
    gray = rgb.mean(2)
    color = []
    for channel in [*rgb.transpose(2, 0, 1), hsv[:, :, 1], hsv[:, :, 2]]:
        color.extend([channel.mean(), channel.std(), *np.histogram(channel, bins=8, range=(0, 1), density=True)[0]])
    mask = np.ones((96, 96), dtype=bool)
    mask[12:-12, 12:-12] = False
    border = [*rgb[mask].mean(0), *rgb[~mask].mean(0), *rgb[mask].std(0),
              *rgb[~mask].std(0), np.abs(np.diff(gray, axis=0)).mean(), np.abs(np.diff(gray, axis=1)).mean()]
    return {"metadata": metadata, "color": color, "border": border,
            "all_features": [*metadata, *color, *border]}


def transform(im, view, row):
    w, h = im.size
    bit = rank(row)[0] % 2
    if view in ("white_balance", "white_balance_crop"):
        im = gray_world(im)
    if view in ("crop", "white_balance_crop"):
        im = im.crop((w // 8, h // 8, w - w // 8, h - h // 8))
    elif view == "square":
        im = im.resize((224, 224), Image.Resampling.BILINEAR)
    elif view == "geometry":
        im = im.rotate(10 if bit else -10, resample=Image.Resampling.BILINEAR)
        if bit:
            im = ImageOps.mirror(im)
    elif view == "photometry":
        im = ImageEnhance.Brightness(im).enhance(1.15 if bit else .85)
        im = ImageEnhance.Contrast(im).enhance(.9 if bit else 1.1)
        im = ImageEnhance.Color(im).enhance(1.1 if bit else .9)
    im = ImageOps.pad(im, (224, 224), method=Image.Resampling.BILINEAR, color=(124, 116, 104))
    return TF.normalize(TF.to_tensor(im), MEAN, STD)


class Views(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["path"]) as image:
            image.draft("RGB", (448, 448))
            im = image.convert("RGB")
        im.thumbnail((512, 512), Image.Resampling.BILINEAR)
        return torch.stack([transform(im, view, row) for view in VIEWS])


def extract(cache, output, device):
    if output.exists():
        raise FileExistsError(output)
    meta = json.loads((cache / "rows.json").read_text(encoding="utf8"))
    base = meta["rows"][:meta["canonical_count"]]
    indices, sources = cohort(base)
    rows = [base[i] for i in indices]
    output.mkdir(parents=True)
    torch.set_num_threads(3)
    stats = []
    for i, row in enumerate(rows):
        stats.append(photographic_features(row))
        if (i + 1) % 500 == 0:
            print(f"Photographic features {i + 1}/{len(rows)}", flush=True)
    arrays = {k: np.asarray([s[k] for s in stats], dtype=np.float32) for k in stats[0]}
    net = encoder(torch.device(device))
    chunks = {v: [] for v in VIEWS}
    with torch.inference_mode():
        for n, batch in enumerate(torch.utils.data.DataLoader(Views(rows), batch_size=16, num_workers=0)):
            for j, view in enumerate(VIEWS):
                chunks[view].append(net(batch[:, j].to(device)).cpu().numpy())
            if (n + 1) % 25 == 0:
                print(f"Encoded {min((n + 1) * 16, len(rows))}/{len(rows)}", flush=True)
    arrays.update({v: np.concatenate(parts) for v, parts in chunks.items()})
    np.savez_compressed(output / "features.npz", **arrays)
    (output / "rows.json").write_text(json.dumps({"indices": indices, "sources": sources,
        "cache_sha256": sha(cache / "rows.json"), "features_sha256": sha(cache / "features.npz"),
        "views": VIEWS, "seed": 42}), encoding="utf8")


def source_probe(x, rows, train, valid, names):
    if len(train) < 4 or len(valid) < 2 or len(names) < 2:
        return {"train": len(train), "valid": len(valid), "sources": len(names), "accuracy": None}
    torch.manual_seed(42)
    x = np.asarray(x, dtype=np.float32)
    mean, std = x[train].mean(0), x[train].std(0).clip(1e-5)
    tx = torch.from_numpy((x[train] - mean) / std)
    vx = torch.from_numpy((x[valid] - mean) / std)
    ty = torch.tensor([names.index(rows[i]["source"]) for i in train])
    vy = torch.tensor([names.index(rows[i]["source"]) for i in valid])
    model = torch.nn.Linear(x.shape[1], len(names))
    opt = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.02)
    for _ in range(60):
        loss = torch.nn.functional.cross_entropy(model(tx), ty)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = model(vx).argmax(1)
    return {"train": len(train), "valid": len(valid), "sources": len(names),
            "accuracy": float((pred == vy).float().mean()),
            "chance": 1 / len(names), "majority": max(Counter(vy.tolist()).values()) / len(vy)}


def probe_indices(rows, indices, signature=False):
    train = balance(rows, [i for i in indices if rows[i]["split"] == "train"], signature)
    valid = balance(rows, [i for i in indices if rows[i]["split"] == "valid"], signature)
    names = sorted({rows[i]["source"] for i in train} & {rows[i]["source"] for i in valid})
    return ([i for i in train if rows[i]["source"] in names],
            [i for i in valid if rows[i]["source"] in names], names)


def pairwise_conditions(arrays, rows):
    """Compare source pairs within a condition without discarding larger sources."""
    results = {}
    for c in CLASSES:
        cells = defaultdict(lambda: defaultdict(list))
        for i, row in enumerate(rows):
            if c in row["positive"]:
                cells[row["source"]][row["split"]].append(i)
        pairs = []
        eligible = sorted(s for s, parts in cells.items() if len(parts["train"]) >= 12 and len(parts["valid"]) >= 4)
        for a, b in combinations(eligible, 2):
            indices = []
            for split, cap in (("train", 80), ("valid", 30)):
                count = min(cap, len(cells[a][split]), len(cells[b][split]))
                indices.append(sorted(i for s in (a, b) for i in
                    sorted(cells[s][split], key=lambda i: rank(rows[i]))[:count]))
            train, valid = indices
            pairs.append({"sources": [a, b], "probes": {
                name: source_probe(x, rows, train, valid, [a, b]) for name, x in arrays.items()}})
        results[c] = pairs
    return results


def disease_summary(rows, scores, source):
    metrics = condition_metrics(rows, scores, source)
    aps = [m["ap"] for m in metrics.values() if m["positive"] >= 5
           and m["unlabelled_or_negative"] >= 5 and m["ap"] is not None]
    return {"macro_ap": float(np.mean(aps)) if aps else None, "classes": metrics}


def disease_head(x, rows, train, valid, challenge, held, adversarial=0.):
    """Train a small condition head with optional reversed source gradients."""
    torch.manual_seed(42)
    sources = sorted({rows[i]["source"] for i in train})
    mean, std = x[train].mean(0), x[train].std(0).clip(1e-5)
    tx = torch.tensor((x[train] - mean) / std, dtype=torch.float32)
    targets_w = [targets(rows[i], "baseline") for i in train]
    y = torch.tensor(np.stack([a for a, _ in targets_w]))
    w = torch.tensor(np.stack([b for _, b in targets_w]))
    domain = torch.tensor([sources.index(rows[i]["source"]) for i in train])
    counts = torch.bincount(domain, minlength=len(sources)).float().clamp_min(1)
    domain_weight = counts.sum() / (len(sources) * counts)
    body = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 128), torch.nn.ReLU())
    disease = torch.nn.Linear(128, len(CLASSES))
    discriminator = torch.nn.Linear(128, len(sources))
    opt = torch.optim.AdamW([*body.parameters(), *disease.parameters(), *discriminator.parameters()], lr=.002)
    gen = torch.Generator().manual_seed(42)
    for _ in range(30):
        for ix in torch.randperm(len(train), generator=gen).split(256):
            z = body(tx[ix])
            logits = disease(z)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y[ix], reduction="none")
            loss = (loss * w[ix]).sum() / w[ix].sum().clamp_min(1)
            reversed_z = z.detach() * (1 + adversarial) - adversarial * z
            loss = loss + torch.nn.functional.cross_entropy(discriminator(reversed_z), domain[ix], weight=domain_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        z = body(torch.tensor((x - mean) / std, dtype=torch.float32))
        scores = disease(z[challenge]).sigmoid().numpy()
    result = disease_summary([rows[i] for i in challenge], scores, held)
    result["matched_negatives"] = paired_source_examples([rows[i] for i in challenge], x[challenge], scores)
    pt, pv, names = probe_indices(rows, train + valid)
    result["representation_source_probe"] = source_probe(z.numpy(), rows, pt, pv, names)
    pt, pv, names = probe_indices(rows, train + valid, signature=True)
    result["representation_signature_probe"] = source_probe(z.numpy(), rows, pt, pv, names)
    return result


def evaluate(cache, directory, held):
    torch.set_num_threads(2)
    meta = json.loads((directory / "rows.json").read_text(encoding="utf8"))
    if sha(cache / "rows.json") != meta["cache_sha256"] or sha(cache / "features.npz") != meta["features_sha256"]:
        raise ValueError("Source cache changed")
    cache_meta = json.loads((cache / "rows.json").read_text(encoding="utf8"))
    base = cache_meta["rows"][:cache_meta["canonical_count"]]
    rows = [base[i] for i in meta["indices"]]
    x = np.load(directory / "features.npz")
    all_idx = list(range(len(rows)))
    held_groups = {r["group"] for r in base if held in r["sources"]}
    train = [i for i in all_idx if rows[i]["split"] == "train" and rows[i]["group"] not in held_groups]
    valid = [i for i in all_idx if rows[i]["split"] == "valid" and rows[i]["group"] not in held_groups]
    challenge = [i for i in all_idx if held in rows[i]["sources"]]
    if not train or not valid or not challenge:
        raise ValueError("Held source has no usable cohort")
    assert not {rows[i]["group"] for i in train} & {rows[i]["group"] for i in valid + challenge}
    labels = np.asarray([[float(c in r["positive"]) for c in CLASSES] +
                         [float(c in r["ambiguous"]) for c in CLASSES] for r in rows], dtype=np.float32)
    # Each channel contributes its mean, standard deviation and eight histogram bins.
    derived = {"aspect_resolution": x["metadata"][:, :3], "brightness": x["color"][:, 40:50],
               "chromatic": x["color"][:, :40]}
    probes = {}
    for name in ["labels_only", "aspect_resolution", "brightness", "chromatic", "metadata", "color", "border",
                 "all_features", *VIEWS]:
        arr = labels if name == "labels_only" else derived[name] if name in derived else x[name]
        tr, va, names = probe_indices(rows, all_idx)
        result = {"overall": source_probe(arr, rows, tr, va, names)}
        tr, va, names = probe_indices(rows, all_idx, signature=True)
        result["exact_label_signature"] = source_probe(arr, rows, tr, va, names)
        result["within_condition"] = {}
        for c in CLASSES:
            subset = [i for i in all_idx if c in rows[i]["positive"]]
            tr, va, names = probe_indices(rows, subset)
            result["within_condition"][c] = source_probe(arr, rows, tr, va, names)
        probes[name] = result
    transfer = {}
    for view in VIEWS:
        # Augmentation ablations train on the transformed view and evaluate original photos.
        arr = x[view].copy()
        if view in ("geometry", "photometry"):
            arr[valid + challenge] = x["original"][valid + challenge]
        transfer[view] = disease_head(arr, rows, train, valid, challenge, held)
    adversarial = {str(weight): disease_head(x["original"], rows, train, valid, challenge, held, weight)
                   for weight in (0., .1)}
    pairs = pairwise_conditions({name: x[name] for name in ("original", "white_balance_crop", "metadata", "color", "border")}, rows)
    return {"cohort_images": len(rows), "sources": meta["sources"], "held_source": held,
            "train_images": len(train), "validation_images": len(valid), "challenge_images": len(challenge),
            "cache_sha256": meta["cache_sha256"], "features_sha256": sha(directory / "features.npz"),
            "script_sha256": sha(Path(__file__)), "seed": 42, "source_probes": probes,
            "held_source_transfer": transfer, "domain_adversarial": adversarial, "pairwise_conditions": pairs,
            "notes": "All source probes balance sources within each split. Within-condition controls only the target; "
                     "exact signatures also control recorded co-labels. Missing labels are weak negatives. "
                     "Crop removes the outer eighth; square stretches the image. Augmentations use one fixed "
                     "view per photo. Held-source metrics use source-supported positives and unlabelled negatives."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("extract")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p = sub.add_parser("evaluate")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--held-source", default="oral_diseases_2")
    args = parser.parse_args()
    if args.command == "extract":
        extract(args.cache, args.output, args.device)
    else:
        if args.output.exists():
            raise FileExistsError(args.output)
        result = evaluate(args.cache, args.features, args.held_source)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
