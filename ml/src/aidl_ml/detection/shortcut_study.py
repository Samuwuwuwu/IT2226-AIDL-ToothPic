"""Source shortcut study using a frozen ImageNet encoder and small trained heads.

The official split is read only. Cached test features are used for duplicate
screening only. All condition scores describe agreement with incomplete labels.
"""

import argparse
import hashlib
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import models
from torchvision.transforms import functional as TF

from aidl_ml.detection import CLASSES
from aidl_ml.detection.data import sha
from aidl_ml.detection.dataset_export import OFFICIAL_ROOT, validate_export
from aidl_ml.detection.image_classifier import MEAN, STD, WEIGHTS_SHA, average_precision
from aidl_ml.detection.label_harmonization import (
    image_supervision,
    same_target_evidence,
    supervision_role,
)

MIO = Path("data/external/mio_22047269")
SCHOOL = Path("data/dataset.zip")
PLAQUE = Path("data/external/roboflow/Teeth_Detection.v2i.yolov8.zip")
PLAQUE_SHA = "3e888d2993c2fa58abd3046f0718ba3e386b55e05c825998398de08ed46ca107"
WEIGHTS = Path("ml/checkpoints/torch/hub/checkpoints/resnet18-f37072fd.pth")
HOLDS = ("ods", "kaggle", "oral_diseases_2")
MIO_FILES = {"SANO.zip": ("bf581c25aa846037b0cac4673de9df90", "healthy"),
             "GINGIVITIS.zip": ("db12175001086a685a5aa1579c82b961", "gingivitis")}
SCHOOL_CLASSES = tuple(CLASSES)
SEED = 42


def md5(path):
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fraction_group(group):
    return int(hashlib.sha256(f"{SEED}:{group}".encode()).hexdigest()[:8], 16) / 2**32


def canonical_rows(root=OFFICIAL_ROOT):
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf8"))
    rows = []
    with (root / "manifest.jsonl").open(encoding="utf8") as f:
        for row in map(json.loads, f):
            if row.get("status") != "accepted":
                continue
            p = provenance[row["image_id"]]
            positives, ambiguous = image_supervision(row["annotations"])
            evidence = defaultdict(set)
            for a in row["annotations"]:
                for e in same_target_evidence(a):
                    if supervision_role(e) != "ambiguous":
                        evidence[a["target"]].add(e.get("source", ""))
            rows.append({"id": row["image_id"], "group": row["split_group_id"], "split": row["split"],
                         "source": row["primary_source"], "sources": sorted(p["sources"]),
                         "path": p["image_path"], "sha256": p["image_sha256"],
                         "positive": sorted(positives), "ambiguous": sorted(ambiguous),
                         "evidence": {k: sorted(v) for k, v in evidence.items()}})
    return sorted(rows, key=lambda r: r["id"])


def extra_rows():
    rows = []
    for name, (checksum, label) in MIO_FILES.items():
        archive = MIO / name
        if md5(archive) != checksum:
            raise ValueError(f"MIO checksum mismatch: {name}")
        with zipfile.ZipFile(archive) as z:
            for info in sorted(z.infolist(), key=lambda i: i.filename):
                if info.is_dir() or Path(info.filename).suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                match = re.match(r"(\d+)", Path(info.filename).name)
                if not match:
                    raise ValueError("MIO filename has no grouping prefix")
                data = z.read(info)
                digest = hashlib.sha256(data).hexdigest()
                group = "mio:" + match.group(1)
                rows.append({"id": "mio:" + name + ":" + info.filename, "group": group,
                    "split": "extra", "source": "mio", "sources": ["mio"], "archive": str(archive),
                    "member": info.filename, "sha256": digest,
                    "positive": ["gingivitis"] if label == "gingivitis" else [],
                    "negative": ["gingivitis"] if label == "healthy" else [], "ambiguous": [],
                    "evidence": {"gingivitis": ["mio"]} if label == "gingivitis" else {},
                    "label": label})
    with zipfile.ZipFile(SCHOOL) as z:
        for info in sorted(z.infolist(), key=lambda i: i.filename):
            if (info.is_dir() or "/normal/" not in info.filename.lower()
                    or Path(info.filename).suffix.lower() not in (".jpg", ".jpeg", ".png")):
                continue
            digest = hashlib.sha256(z.read(info)).hexdigest()
            rows.append({"id": "school_normal:" + info.filename, "group": "school_normal:" + digest,
                "split": "extra", "source": "school_normal", "sources": ["school_pseudo"],
                "archive": str(SCHOOL), "member": info.filename, "sha256": digest,
                "positive": [], "negative": [], "ambiguous": [], "evidence": {}, "label": "folder_normal"})
    return rows


def plaque_rows():
    """Read one deterministic export per filename group for training only."""
    if sha(PLAQUE) != PLAQUE_SHA:
        raise ValueError("Plaque archive checksum mismatch")
    rows, seen = [], set()
    with zipfile.ZipFile(PLAQUE) as z:
        for name in sorted(z.namelist()):
            if "/images/" not in name or not name.lower().endswith(".jpg"):
                continue
            stem = Path(name).name.split("_jpg.rf.")[0]
            if stem in seen:
                continue
            label = name.replace("/images/", "/labels/")[:-4] + ".txt"
            if not z.read(label).strip():
                continue
            seen.add(stem)
            rows.append({"id": "teeth_detection:" + stem, "group": "teeth_detection:" + stem.split("_")[0],
                         "split": "candidate", "source": "teeth_detection", "sources": ["teeth_detection"],
                         "archive": str(PLAQUE), "member": name, "sha256": hashlib.sha256(z.read(name)).hexdigest(),
                         "positive": ["plaque"], "ambiguous": [], "evidence": {"plaque": ["teeth_detection"]}})
    return rows


def open_image(row):
    if "archive" in row:
        with zipfile.ZipFile(row["archive"]) as z:
            return Image.open(io.BytesIO(z.read(row["member"]))).convert("RGB")
    with Image.open(row["path"]) as im:
        return im.convert("RGB")


def tensor_image(im, view="original"):
    if view == "gray":
        im = ImageOps.grayscale(im).convert("RGB")
    elif view == "white_balance":
        im = gray_world(im)
    elif view == "crop":
        w, h = im.size
        im = im.crop((w // 8, h // 8, w - w // 8, h - h // 8))
    elif view in ("center", "corners"):
        im = im.copy()
        w, h = im.size
        from PIL import ImageDraw

        draw = ImageDraw.Draw(im)
        if view == "center":
            draw.rectangle((int(.325*w), int(.325*h), int(.675*w), int(.675*h)), fill=(124, 116, 104))
        else:
            for x, y in ((0, 0), (.825, 0), (0, .825), (.825, .825)):
                draw.rectangle((int(x*w), int(y*h), int((x+.175)*w), int((y+.175)*h)), fill=(124, 116, 104))
    im = ImageOps.pad(im, (224, 224), method=Image.Resampling.BILINEAR, color=(124, 116, 104))
    return TF.normalize(TF.to_tensor(im), MEAN, STD)


def gray_world(im):
    """Apply per-image gray-world white balance for the sensitivity test."""
    pixels = np.asarray(im.convert("RGB"), dtype=np.float32)
    channel_mean = pixels.mean(axis=(0, 1))
    scale = channel_mean.mean() / np.maximum(channel_mean, 1e-6)
    return Image.fromarray(np.clip(pixels * scale, 0, 255).astype(np.uint8))


class Images(torch.utils.data.Dataset):
    def __init__(self, rows, view="original"):
        self.rows, self.view = rows, view

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return tensor_image(open_image(self.rows[index]), self.view)


def encoder(device):
    if sha(WEIGHTS) != WEIGHTS_SHA:
        raise ValueError("Unexpected ImageNet weights")
    net = models.resnet18(weights=None)
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    net.fc = torch.nn.Identity()
    return net.to(device).eval()


def features(rows, device, view="original"):
    net = encoder(device)
    out = []
    loader = torch.utils.data.DataLoader(Images(rows, view), batch_size=64, num_workers=0)
    with torch.inference_mode():
        for batch in loader:
            out.append(net(batch.to(device)).float().cpu().numpy())
    return np.concatenate(out)


def orb_descriptor(row):
    im = open_image(row).convert("L")
    im.thumbnail((512, 512))
    orb = cv2.ORB_create(nfeatures=1000)
    keys, desc = orb.detectAndCompute(np.asarray(im), None)
    return np.array([k.pt for k in keys], dtype=np.float32), desc


def orb_match(a, b):
    ka, da = a
    kb, db = b
    if da is None or db is None or len(db) < 2:
        return False
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < .75*n.distance]
    if len(good) < 25:
        return False
    src = np.float32([ka[m.queryIdx] for m in good])
    dst = np.float32([kb[m.trainIdx] for m in good])
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    return mask is not None and int(mask.sum()) >= 25 and float(mask.mean()) >= .5


def deduplicate(rows, x, canonical_count):
    """Exclude added images matching any canonical split or earlier added image."""
    from functools import lru_cache

    @lru_cache(maxsize=256)
    def descriptor(i):
        return orb_descriptor(rows[i])

    norm = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    hashes = {r["sha256"] for r in rows[:canonical_count]}
    kept, excluded = [], Counter()
    for i in range(canonical_count, len(rows)):
        if rows[i]["sha256"] in hashes:
            excluded["exact"] += 1
            continue
        candidates = np.concatenate((np.arange(canonical_count), np.asarray(kept, dtype=int)))
        similarity = norm[candidates] @ norm[i]
        nearest = candidates[np.argsort(similarity)[-8:]]
        if any(orb_match(descriptor(i), descriptor(int(j))) for j in nearest):
            excluded["geometric"] += 1
            continue
        kept.append(i)
        hashes.add(rows[i]["sha256"])
    return list(range(canonical_count)) + kept, dict(excluded)


def cache(output, device):
    if output.exists():
        raise FileExistsError(output)
    validate_export(OFFICIAL_ROOT, verify_images=False)
    base = canonical_rows()
    extras = extra_rows()
    rows = base + extras
    print(f"Encoding {len(rows)} images", flush=True)
    x = features(rows, device)
    indices, excluded = deduplicate(rows, x, len(base))
    output.mkdir(parents=True)
    np.savez_compressed(output / "features.npz", x=x[indices])
    meta = {"manifest_sha256": sha(OFFICIAL_ROOT / "manifest.jsonl"), "school_sha256": sha(SCHOOL),
            "mio_md5": {k: v[0] for k, v in MIO_FILES.items()}, "encoder_sha256": WEIGHTS_SHA,
            "canonical_count": len(base), "excluded_extras": excluded, "rows": [rows[i] for i in indices],
            "notes": "Added images screened by exact hash and ORB on eight nearest encoder neighbors. "
                     "MIO numeric filename prefixes group possible repeats. Canonical test is leakage screening only."}
    (output / "rows.json").write_text(json.dumps(meta), encoding="utf8")


def auc(scores, labels):
    """ROC AUC with ties, using average ranks."""
    pairs = sorted(zip(scores, labels))
    n = sum(labels)
    if not n or n == len(labels):
        return None
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        rank_sum += sum(y for _, y in pairs[i:j]) * (i + 1 + j) / 2
        i = j
    return (rank_sum - n*(n+1)/2) / (n*(len(labels)-n))


def metric(scores, labels):
    scores, labels = list(map(float, scores)), list(map(int, labels))
    n = sum(labels)
    tp = sum(s >= .5 and y for s, y in zip(scores, labels))
    fp = sum(s >= .5 and not y for s, y in zip(scores, labels))
    return {"positive": n, "unlabelled_or_negative": len(labels)-n,
            "ap": average_precision(list(zip(scores, labels))), "auc": auc(scores, labels),
            "tp_at_0.5": tp, "fp_at_0.5": fp, "recall_at_0.5": tp/n if n else None,
            "precision_at_0.5": tp/(tp+fp) if tp+fp else 0.0,
            "f1_at_0.5": 2*tp/(n+tp+fp) if n+tp+fp else 0.0,
            "fpr_at_0.5": fp/(len(labels)-n) if len(labels) > n else None}


def targets(row, variant):
    y = np.zeros(len(CLASSES), dtype=np.float32)
    w = np.full(len(CLASSES), .25, dtype=np.float32)
    if row["source"] == "mio":
        w[:] = 0
        w[CLASSES.index("gingivitis")] = 1
    if row["source"] == "teeth_detection":
        w[:] = 0
        w[CLASSES.index("plaque")] = 1
    for c in row["ambiguous"]:
        w[CLASSES.index(c)] = 0
    for c in row["positive"]:
        i = CLASSES.index(c)
        y[i], w[i] = 1, 1
        if variant.startswith("curated") and c == "calculus" and set(row["evidence"].get(c, [])) <= {"ods"}:
            y[i], w[i] = 0, 0
    return y, w


def balanced_weights(rows):
    counts = Counter((c, r["source"]) for r in rows for c in r["positive"])
    max_counts = {c: max((n for (k, _), n in counts.items() if k == c), default=1) for c in CLASSES}
    weights = []
    for r in rows:
        values = [(max_counts[c] / counts[c, r["source"]]) ** .5 for c in r["positive"]]
        weights.append(min(4., max(.25, max(values, default=.5))))
    return np.asarray(weights, dtype=np.float64)


def fit_head(x, rows, variant, device, epochs=25):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    y, w = zip(*(targets(r, variant) for r in rows))
    y = torch.tensor(np.stack(y), device=device)
    w = torch.tensor(np.stack(w), device=device)
    x = torch.tensor(x, device=device)
    mean, std = x.mean(0), x.std(0).clamp_min(1e-5)
    x = (x-mean)/std
    model = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 128), torch.nn.ReLU(),
                                torch.nn.Dropout(.2), torch.nn.Linear(128, len(CLASSES))).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    probabilities = None
    if variant in ("balanced", "curated_balanced", "curated_balanced_extra"):
        probabilities = balanced_weights(rows)
        probabilities /= probabilities.sum()
    for _ in range(epochs):
        order = (rng.choice(len(rows), size=len(rows), replace=True, p=probabilities)
                 if probabilities is not None else rng.permutation(len(rows)))
        model.train()
        for start in range(0, len(order), 256):
            idx = order[start:start+256]
            logits = model(x[idx])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y[idx], reduction="none")
            loss = (loss*w[idx]).sum()/w[idx].sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()

    def predict(z):
        with torch.inference_mode():
            return model((torch.tensor(z, device=device)-mean)/std).sigmoid().cpu().numpy()

    return predict


def condition_metrics(rows, scores, source=None):
    result = {}
    for i, c in enumerate(CLASSES):
        pairs = []
        for row, pred in zip(rows, scores, strict=True):
            if c in row["ambiguous"]:
                continue
            if source and c in row["positive"] and source not in row["evidence"].get(c, []):
                continue
            if row["source"] == "mio" and c != "gingivitis":
                continue
            pairs.append((pred[i], c in row["positive"]))
        if pairs:
            result[c] = metric(*zip(*pairs))
    return result


def source_probe(x, rows, device):
    train = [i for i, r in enumerate(rows) if r["split"] == "train"]
    valid = [i for i, r in enumerate(rows) if r["split"] == "valid"]
    tc, vc = Counter(rows[i]["source"] for i in train), Counter(rows[i]["source"] for i in valid)
    names = sorted(s for s in tc if tc[s] >= 20 and vc[s] >= 5)
    train, valid = ([i for i in part if rows[i]["source"] in names] for part in (train, valid))
    mean = x[train].mean(0)
    std = x[train].std(0).clip(1e-5)
    torch.manual_seed(SEED)
    model = torch.nn.Linear(x.shape[1], len(names)).to(device)
    tx = torch.tensor((x[train]-mean)/std, device=device)
    ty = torch.tensor([names.index(rows[i]["source"]) for i in train], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    for _ in range(30):
        for idx in torch.randperm(len(train), device=device).split(256):
            loss = torch.nn.functional.cross_entropy(model(tx[idx]), ty[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.inference_mode():
        prob = model(torch.tensor((x[valid]-mean)/std, device=device)).softmax(1).cpu().numpy()
    truth = np.array([names.index(rows[i]["source"]) for i in valid])
    guess = prob.argmax(1)
    confusion = np.zeros((len(names), len(names)), dtype=int)
    np.add.at(confusion, (truth, guess), 1)
    recalls = np.diag(confusion)/confusion.sum(1).clip(1)
    precision = np.diag(confusion)/confusion.sum(0).clip(1)
    prevalence = np.array([[sum(c in rows[i]["positive"] for i in train if rows[i]["source"] == s)/tc[s]
                            for c in CLASSES] for s in names])
    source_disease = prob @ prevalence
    def predict_sources(z):
        with torch.inference_mode():
            return model(torch.tensor((z-mean)/std, device=device)).softmax(1).cpu().numpy()

    return {"classes": names, "train_images": len(train), "validation_images": len(valid),
            "accuracy": float((guess == truth).mean()), "balanced_accuracy": float(recalls.mean()),
            "macro_f1": float(np.mean(2*precision*recalls/(precision+recalls).clip(1e-9))),
            "confusion": confusion.tolist()}, valid, prob, source_disease, predict_sources


def correlation(a, b):
    if len(a) < 2 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def saved_disease_scores(rows):
    run = Path("ml/runs/classification/dental_resnet18_harmonized_s42")
    report = json.loads((run / "metrics.json").read_text(encoding="utf8"))
    ids = hashlib.sha256("\n".join(r["id"] for r in rows).encode()).hexdigest()
    if ids != report["validation_ids_sha256"]:
        raise ValueError("Saved disease scores use a different validation population")
    return np.array(json.loads((run / "best_predictions.json").read_text(encoding="utf8")))


def matched_mio(rows, x, scores):
    """Pair held-out healthy and inflamed photos by frozen visual similarity."""
    healthy = [i for i, r in enumerate(rows) if r.get("label") == "healthy"]
    positive = [i for i, r in enumerate(rows) if r.get("label") == "gingivitis"]
    if not healthy or not positive:
        return {"pairs": 0}
    norm = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    available = set(healthy)
    pairs = []
    for p in sorted(positive, key=lambda i: rows[i]["id"]):
        choices = [n for n in available if rows[n]["group"] != rows[p]["group"]]
        if not choices:
            continue
        n = max(choices, key=lambda j: (float(norm[p] @ norm[j]), -j))
        available.remove(n)
        pairs.append((p, n))
    c = CLASSES.index("gingivitis")
    return {"pairs": len(pairs), "ranking_accuracy": float(np.mean([scores[p, c] > scores[n, c] for p, n in pairs]))
            if pairs else None, "mean_positive_minus_healthy": float(np.mean([scores[p, c]-scores[n, c]
            for p, n in pairs])) if pairs else None,
            "notes": "Nearest frozen embeddings within MIO, different numeric prefixes. These are visual matches. "
                     "They have no established patient pairing."}


def within_source(rows, scores):
    result = {}
    for c, target in enumerate(CLASSES):
        entries = []
        for source in sorted({r["source"] for r in rows}):
            idx = [i for i, r in enumerate(rows) if r["source"] == source and target not in r["ambiguous"]]
            labels = [int(target in rows[i]["positive"]) for i in idx]
            if min(sum(labels), len(labels)-sum(labels)) < 5:
                continue
            entries.append({"source": source, **metric(scores[idx, c], labels)})
        result[target] = entries
    return result


def paired_source_examples(rows, x, scores):
    """Pair visually similar, distinct-family positives and unlabelled photos."""
    norm = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    result = {}
    for k, target in enumerate(CLASSES):
        sources, pooled = {}, []
        for source in sorted({r["source"] for r in rows}):
            positive, negative = {}, {}
            for i, row in sorted(enumerate(rows), key=lambda pair: pair[1]["id"]):
                if row["source"] != source or target in row["ambiguous"]:
                    continue
                if target in row["positive"]:
                    if source in row["evidence"].get(target, []):
                        positive.setdefault(row["group"], i)
                else:
                    negative.setdefault(row["group"], i)
            if min(len(positive), len(negative)) < 5:
                continue
            available, pairs = set(negative.values()), []
            for p in sorted(positive.values(), key=lambda i: rows[i]["id"]):
                candidates = [n for n in available if rows[n]["group"] != rows[p]["group"]]
                if not candidates:
                    continue
                n = max(candidates, key=lambda j: (float(norm[p] @ norm[j]), -j))
                available.remove(n)
                pairs.append((float(scores[p, k] - scores[n, k]), float(norm[p] @ norm[n])))
            if pairs:
                pooled.extend(pairs)
                sources[source] = pair_summary(pairs)
        result[target] = {"pooled": pair_summary(pooled), "sources": sources}
    return result


def pair_summary(pairs):
    if not pairs:
        return {"pairs": 0, "ranking_accuracy": None, "mean_score_gap": None, "mean_cosine": None}
    gaps, similarities = zip(*pairs)
    return {"pairs": len(pairs), "ranking_accuracy": sum((g > 0) + .5*(g == 0) for g in gaps)/len(gaps),
            "mean_score_gap": float(np.mean(gaps)), "mean_cosine": float(np.mean(similarities))}


def paired(directory):
    meta = json.loads((directory / "rows.json").read_text(encoding="utf8"))
    if meta["manifest_sha256"] != sha(OFFICIAL_ROOT / "manifest.jsonl"):
        raise ValueError("Canonical manifest changed")
    output = directory / "paired_source.json"
    if output.exists():
        raise FileExistsError(output)
    x = np.load(directory / "features.npz")["x"]
    rows = meta["rows"]
    indices = [i for i in range(meta["canonical_count"]) if rows[i]["split"] == "valid"]
    valid = [rows[i] for i in indices]
    scores = saved_disease_scores(valid)
    run = Path("ml/runs/classification/dental_resnet18_harmonized_s42")
    report = json.loads((run / "metrics.json").read_text(encoding="utf8"))
    if sha(run / "best.pt") != report["checkpoint_sha256"]:
        raise ValueError("Disease checkpoint changed")
    result = {"manifest_sha256": meta["manifest_sha256"], "checkpoint_sha256": report["checkpoint_sha256"],
              "features_sha256": sha(directory / "features.npz"), "study_sha256": sha(Path(__file__)),
              "classes": paired_source_examples(valid, x[indices], scores),
              "notes": "Same primary source and distinct photo families. Unlabelled examples are weak negatives. "
                       "Nearest frozen embeddings are selected without using disease scores."}
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("Saved", output, flush=True)


def confounds(rows):
    """Count positive images by one supporting source per class."""
    result = {}
    for c in CLASSES:
        counts = Counter()
        for row in rows:
            if c not in row["positive"]:
                continue
            sources = row["evidence"].get(c, [])
            if sources:
                source = row["source"] if row["source"] in sources else min(sources)
                counts[source] += 1
        total = sum(counts.values())
        result[c] = {"positive_images": total, "largest_source_share": max(counts.values())/total if total else None,
                     "sources": dict(counts.most_common())}
    return result


def existing_scores(rows, device):
    from aidl_ml.detection.image_inference import load_classifier

    model = load_classifier(Path("ml/runs/classification/dental_resnet18_harmonized_s42"), device)
    values = []
    with torch.inference_mode():
        for batch in torch.utils.data.DataLoader(Images(rows), batch_size=64, num_workers=0):
            values.append(model(batch.to(device)).float().sigmoid().cpu().numpy())
    return np.concatenate(values)


def extra_metrics(rows, x, scores):
    mio = [i for i, r in enumerate(rows) if r["source"] == "mio"]
    school = [i for i, r in enumerate(rows) if r["source"] == "school_normal"]
    mr, ms = [rows[i] for i in mio], scores[mio]
    return {"mio": {"metrics": condition_metrics(mr, ms), "matched": matched_mio(mr, x[mio], ms)},
            "school_normal_weak": {c: {"images": len(school), "fpr_at_0.5": float((scores[school, k] >= .5).mean())}
                                   for k, c in enumerate(CLASSES)}}


def sensitivity(rows, x, valid, source_names, predict_sources, device,
                views=("original", "gray", "crop", "center", "corners", "white_balance")):
    """Compare the trained disease model and source head under fixed perturbations."""
    from aidl_ml.detection.image_inference import load_classifier

    chosen, seen = [], set()
    for c in CLASSES:
        candidates = sorted((i for i in valid if c in rows[i]["positive"]),
                            key=lambda i: hashlib.sha256(rows[i]["id"].encode()).digest())
        for i in candidates[:40]:
            if rows[i]["group"] not in seen:
                chosen.append(i)
                seen.add(rows[i]["group"])
    sample = [rows[i] for i in chosen]
    run = Path("ml/runs/classification/dental_resnet18_harmonized_s42")
    model = load_classifier(run, device)
    names = source_names
    source_idx = [i for i, r in enumerate(sample) if r["source"] in names]
    truth = np.array([names.index(sample[i]["source"]) for i in source_idx])
    out, baseline = {}, None
    for view in views:
        if view == "original":
            z = x[chosen]
            run_report = json.loads((run / "metrics.json").read_text(encoding="utf8"))
            val_rows = [rows[i] for i in valid]
            saved = saved_disease_scores(val_rows)
            positions = {i: j for j, i in enumerate(valid)}
            disease = saved[[positions[i] for i in chosen]]
            if sha(run / "best.pt") != run_report["checkpoint_sha256"]:
                raise ValueError("Disease checkpoint changed")
        else:
            z_parts, disease_parts = [], []
            net = encoder(device)
            with torch.inference_mode():
                for batch in torch.utils.data.DataLoader(Images(sample, view), batch_size=64, num_workers=0):
                    batch = batch.to(device)
                    z_parts.append(net(batch).float().cpu().numpy())
                    disease_parts.append(model(batch).float().sigmoid().cpu().numpy())
            z, disease = np.concatenate(z_parts), np.concatenate(disease_parts)
        prob = predict_sources(z)
        if baseline is None:
            baseline = disease
        out[view] = {"source_accuracy": float((prob[source_idx].argmax(1) == truth).mean()),
                     "mean_absolute_disease_score_change": float(np.abs(disease-baseline).mean()),
                     "conditions": condition_metrics(sample, disease)}
    return {"images": len(sample), "source_images": len(source_idx), "views": out,
            "notes": "Center and four corner masks cover approximately equal area. Crops and masks can "
                     "remove findings. Grayscale and gray-world balance can change clinically useful color."}


def color_sensitivity(directory, device):
    meta = json.loads((directory / "rows.json").read_text(encoding="utf8"))
    if meta["manifest_sha256"] != sha(OFFICIAL_ROOT / "manifest.jsonl"):
        raise ValueError("Canonical manifest changed")
    output = directory / "color_sensitivity.json"
    if output.exists():
        raise FileExistsError(output)
    x = np.load(directory / "features.npz")["x"]
    rows = meta["rows"]
    valid = [i for i in range(meta["canonical_count"]) if rows[i]["split"] == "valid"]
    probe, _, _, _, predict_sources = source_probe(x, rows, device)
    result = {"manifest_sha256": meta["manifest_sha256"], "features_sha256": sha(directory / "features.npz"),
              "study_sha256": sha(Path(__file__)),
              "sensitivity": sensitivity(rows, x, valid, probe["classes"], predict_sources, device,
                                         views=("original", "white_balance"))}
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("Saved", output, flush=True)


def plaque_study(directory, device):
    """Test whether the existing plaque export helps on held-source photos."""
    meta = json.loads((directory / "rows.json").read_text(encoding="utf8"))
    if meta["manifest_sha256"] != sha(OFFICIAL_ROOT / "manifest.jsonl"):
        raise ValueError("Canonical manifest changed")
    output = directory / "plaque"
    if output.exists():
        raise FileExistsError(output)
    rows = meta["rows"]
    x = np.load(directory / "features.npz")["x"]
    candidates = plaque_rows()
    candidate_count = len(candidates)
    print(f"Encoding {len(candidates)} plaque candidates", flush=True)
    candidate_x = features(candidates, device)
    print("Checking plaque candidates for duplicates", flush=True)
    combined = rows + candidates
    combined_x = np.concatenate((x, candidate_x))
    cv2.setNumThreads(2)
    keep, excluded = deduplicate(combined, combined_x, len(rows))
    selected = [i for i in keep if i >= len(rows)]
    candidates = [combined[i] for i in selected]
    candidate_x = combined_x[selected]
    output.mkdir()
    np.savez_compressed(output / "features.npz", x=candidate_x)
    (output / "rows.json").write_text(json.dumps(candidates), encoding="utf8")
    n = meta["canonical_count"]
    base = range(n)
    extra_train = [i for i in range(n, len(rows)) if fraction_group(rows[i]["group"]) < .7]
    plaque_train = [i for i, r in enumerate(candidates) if fraction_group(r["group"]) < .7]
    results = {}
    for held in (None, "ods", "oral_diseases_2"):
        groups = {rows[i]["group"] for i in base if held and held in rows[i]["sources"]}
        train = [i for i in base if rows[i]["split"] == "train" and rows[i]["group"] not in groups]
        valid = [i for i in base if (rows[i]["split"] == "valid" if held is None else
                 rows[i]["split"] in ("train", "valid") and held in rows[i]["sources"])]
        if {rows[i]["group"] for i in train + extra_train} & {rows[i]["group"] for i in valid}:
            raise ValueError("Photo family crosses plaque evaluation")
        comparison = {}
        for add in (False, True):
            print("Plaque comparison", held or "validation", "with" if add else "without", flush=True)
            ix = train + extra_train
            tx, tr = x[ix], [rows[i] for i in ix]
            if add:
                tx = np.concatenate((tx, candidate_x[plaque_train]))
                tr += [candidates[i] for i in plaque_train]
            predict = fit_head(tx, tr, "curated_balanced_extra", device)
            comparison["with_plaque" if add else "without_plaque"] = condition_metrics(
                [rows[i] for i in valid], predict(x[valid]), held)
        results[held or "validation"] = comparison
    report = {"manifest_sha256": meta["manifest_sha256"], "archive_sha256": PLAQUE_SHA,
              "features_sha256": sha(output / "features.npz"), "study_sha256": sha(Path(__file__)),
              "candidate_groups": candidate_count,
              "retained_candidates": len(candidates), "training_candidates": len(plaque_train),
              "prefix_groups": len({r["group"] for r in candidates}), "excluded": excluded,
              "results": results, "notes": "One stretched, augmented export per filename group, used for training only. "
                       "Only plaque is supervised. Filename prefixes group possible related views. "
                       "Exact and nearest-neighbor ORB screening can miss edited copies. No plaque negatives "
                       "are supplied by this source. Held-source labels are incomplete."}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print("Saved", output / "report.json", flush=True)


def audit_plaque_links(directory):
    """Recheck candidate views with the project's existing geometric verifier."""
    import sys
    from functools import lru_cache

    sys.path.insert(0, str(Path("scripts").resolve()))
    from audit_roboflow_lesi import Index
    from build_dental_registry import verified_transform

    output = directory / "plaque" / "links.json"
    if output.exists():
        raise FileExistsError(output)
    meta = json.loads((directory / "rows.json").read_text(encoding="utf8"))
    if meta["manifest_sha256"] != sha(OFFICIAL_ROOT / "manifest.jsonl"):
        raise ValueError("Canonical manifest changed")
    base = meta["rows"][:meta["canonical_count"]]
    paths = {r["id"]: Path(r["path"]) for r in base}
    index = Index()
    cv2.setNumThreads(2)
    for i, row in enumerate(base):
        index.add("canonical", row["id"], paths[row["id"]].read_bytes())
        if (i + 1) % 2000 == 0:
            print("Indexed canonical", i + 1, flush=True)

    @lru_cache(maxsize=64)
    def reference(ident):
        return paths[ident].read_bytes()

    links = []
    with zipfile.ZipFile(PLAQUE) as archive:
        for row in plaque_rows():
            raw = archive.read(row["member"])
            matches = list(index.exact.get(row["sha256"], []))
            for _, _, ident, transform in index.candidates(raw):
                if verified_transform(raw, reference(ident), transform) is not None:
                    matches.append(("canonical", ident))
            if matches:
                links.append({"id": row["id"], "group": row["group"],
                              "canonical_ids": sorted({ident for _, ident in matches})})
    result = {"manifest_sha256": meta["manifest_sha256"], "archive_sha256": PLAQUE_SHA,
              "study_sha256": sha(Path(__file__)), "links": links,
              "blocked_groups": sorted({r["group"] for r in links}),
              "notes": "All filename-prefix groups with a verified canonical match are blocked. "
                       "The existing dHash and geometric verifier can still miss edited copies."}
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("Saved", output, flush=True)


def clean_plaque_study(directory, device):
    """Repeat the plaque comparison after blocking linked prefix groups."""
    meta = json.loads((directory / "rows.json").read_text(encoding="utf8"))
    root = directory / "plaque"
    output = root / "clean_report.json"
    if output.exists():
        raise FileExistsError(output)
    links = json.loads((root / "links.json").read_text(encoding="utf8"))
    if (meta["manifest_sha256"] != sha(OFFICIAL_ROOT / "manifest.jsonl")
            or links["manifest_sha256"] != meta["manifest_sha256"]):
        raise ValueError("Canonical manifest changed")
    rows, n = meta["rows"], meta["canonical_count"]
    x = np.load(directory / "features.npz")["x"]
    candidates = json.loads((root / "rows.json").read_text(encoding="utf8"))
    candidate_x = np.load(root / "features.npz")["x"]
    blocked = set(links["blocked_groups"])
    selected = [i for i, r in enumerate(candidates) if r["group"] not in blocked and fraction_group(r["group"]) < .7]
    base = range(n)
    extra = [i for i in range(n, len(rows)) if fraction_group(rows[i]["group"]) < .7]
    preliminary = json.loads((root / "report.json").read_text(encoding="utf8"))
    results = {}
    for held in (None, "ods", "oral_diseases_2"):
        groups = {rows[i]["group"] for i in base if held and held in rows[i]["sources"]}
        train = [i for i in base if rows[i]["split"] == "train" and rows[i]["group"] not in groups] + extra
        valid = [i for i in base if (rows[i]["split"] == "valid" if held is None else
                 rows[i]["split"] in ("train", "valid") and held in rows[i]["sources"])]
        tx = np.concatenate((x[train], candidate_x[selected]))
        tr = [rows[i] for i in train] + [candidates[i] for i in selected]
        print("Clean plaque comparison", held or "validation", flush=True)
        predict = fit_head(tx, tr, "curated_balanced_extra", device)
        key = held or "validation"
        results[key] = {"without_plaque": preliminary["results"][key]["without_plaque"],
                        "with_plaque": condition_metrics([rows[i] for i in valid], predict(x[valid]), held)}
    report = {"manifest_sha256": meta["manifest_sha256"], "archive_sha256": PLAQUE_SHA,
              "links_sha256": sha(root / "links.json"), "study_sha256": sha(Path(__file__)),
              "verified_linked_photos": len(links["links"]), "blocked_prefix_groups": len(blocked),
              "retained_candidates": sum(r["group"] not in blocked for r in candidates),
              "training_candidates": len(selected), "results": results,
              "notes": "Baseline scores come from the preliminary report's identical no-plaque arm. "
                       "Linked prefix groups are excluded. Remaining matches may still be missed."}
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print("Saved", output, flush=True)


def study(directory, device):
    meta = json.loads((directory / "rows.json").read_text(encoding="utf8"))
    if meta["manifest_sha256"] != sha(OFFICIAL_ROOT / "manifest.jsonl"):
        raise ValueError("Canonical manifest changed")
    output = directory / "report.json"
    if output.exists():
        raise FileExistsError(output)
    x = np.load(directory / "features.npz")["x"]
    rows = meta["rows"]
    if len(x) != len(rows):
        raise ValueError("Feature cache length mismatch")
    base = range(meta["canonical_count"])
    train = [i for i in base if rows[i]["split"] == "train"]
    valid = [i for i in base if rows[i]["split"] == "valid"]
    extra_train = [i for i in range(meta["canonical_count"], len(rows)) if fraction_group(rows[i]["group"]) < .7]
    extra_valid = [i for i in range(meta["canonical_count"], len(rows)) if fraction_group(rows[i]["group"]) >= .7]
    probe, probe_valid, source_prob, source_disease, predict_sources = source_probe(x, rows, device)
    vr = [rows[i] for i in probe_valid]
    all_valid = [rows[i] for i in valid]
    actual = saved_disease_scores(all_valid)
    positions = {i: j for j, i in enumerate(valid)}
    observed = actual[[positions[i] for i in probe_valid]]
    associations = {c: correlation(observed[:, k], source_disease[:, k]) for k, c in enumerate(CLASSES)}
    source_correlations = {}
    for k, c in enumerate(CLASSES):
        correlations = [(name, correlation(observed[:, k], source_prob[:, j]))
                        for j, name in enumerate(probe["classes"])]
        source_correlations[c] = sorted((item for item in correlations if item[1] is not None),
                                        key=lambda item: -abs(item[1]))[:3]
    source_results = {"probe": probe, "disease_score_pearson_with_source_prevalence": associations,
        "strongest_source_probability_correlations": source_correlations,
        "source_only": condition_metrics(vr, source_disease), "actual_classifier": condition_metrics(vr, observed),
        "actual_within_source": within_source(vr, observed)}
    variants = ("baseline", "balanced", "curated_balanced", "curated_balanced_extra")
    random_results, held_results, extra_results = {}, {}, {}
    er = [rows[i] for i in extra_valid]
    extra_results["existing_classifier"] = extra_metrics(er, x[extra_valid], existing_scores(er, device))
    for variant in variants:
        ix = train + (extra_train if variant.endswith("extra") else [])
        print("Random split", variant, flush=True)
        predict = fit_head(x[ix], [rows[i] for i in ix], variant, device)
        random_results[variant] = condition_metrics(all_valid, predict(x[valid]))
        extra_results[variant] = extra_metrics(er, x[extra_valid], predict(x[extra_valid]))
    for held in HOLDS:
        groups = {rows[i]["group"] for i in base if held in rows[i]["sources"]}
        ix = [i for i in train if rows[i]["group"] not in groups and held not in rows[i]["sources"]]
        test = [i for i in base if rows[i]["split"] in ("train", "valid") and held in rows[i]["sources"]]
        if {rows[i]["group"] for i in ix} & {rows[i]["group"] for i in test}:
            raise ValueError("Held-source family leakage")
        held_results[held] = {"train_images": len(ix), "held_images": len(test), "variants": {}}
        for variant in variants:
            use = ix + (extra_train if variant.endswith("extra") else [])
            print("Held source", held, variant, flush=True)
            predict = fit_head(x[use], [rows[i] for i in use], variant, device)
            held_results[held]["variants"][variant] = condition_metrics(
                [rows[i] for i in test], predict(x[test]), held)
    print("Perturbation sensitivity", flush=True)
    perturb = sensitivity(rows, x, valid, probe["classes"], predict_sources, device)
    report = {"manifest_sha256": meta["manifest_sha256"], "encoder_sha256": WEIGHTS_SHA,
              "school_sha256": meta["school_sha256"], "mio_md5": meta["mio_md5"],
              "study_sha256": sha(Path(__file__)), "features_sha256": sha(directory / "features.npz"),
              "seed": SEED, "epochs": 25, "holds": HOLDS, "excluded_extras": meta["excluded_extras"],
              "extra_counts": dict(Counter(rows[i]["source"] for i in extra_train + extra_valid)),
              "source": source_results, "training_confounds": confounds([rows[i] for i in train]),
              "random_validation": random_results, "held_sources": held_results,
              "extra_holdout": extra_results, "sensitivity": perturb,
              "notes": "Frozen ImageNet features, 128-unit trained heads. Missing labels are weak negatives. "
                       "Held-source evaluation uses source-supported positives and unlabelled proxies, "
                       "with all matching source families excluded from training. MIO labels cover gingivitis only. "
                       "School normal is a weak folder label. Canonical test is used only for duplicate screening."}
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print("Saved", output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("cache", "study", "paired", "color", "plaque", "plaque_links", "plaque_clean"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage == "cache":
        cache(args.output, args.device)
    elif args.stage == "study":
        study(args.output, args.device)
    elif args.stage == "paired":
        paired(args.output)
    elif args.stage == "color":
        color_sensitivity(args.output, args.device)
    elif args.stage == "plaque":
        plaque_study(args.output, args.device)
    elif args.stage == "plaque_links":
        audit_plaque_links(args.output)
    else:
        clean_plaque_study(args.output, args.device)


if __name__ == "__main__":
    main()
