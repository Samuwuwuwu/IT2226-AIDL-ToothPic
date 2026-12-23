"""Source-held recognition experiments and a provenance-aware image error bank."""

import argparse
import hashlib
import json
import tempfile
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from aidl_ml.detection import CLASSES
from aidl_ml.detection.data import sha
from aidl_ml.detection.dataset_export import OFFICIAL_ROOT
from aidl_ml.detection.shortcut_study import (
    balanced_weights,
    encoder,
    fraction_group,
    metric,
    targets,
)
from aidl_ml.detection.source_forensics import transform

RECIPES = ("baseline", "normals", "hard", "normals_hard", "balanced", "augmentation", "combined",
           "healthy_class", "combined_healthy")
SEEDS = (42, 43, 44)
NORMAL = {"normals", "normals_hard", "combined", "healthy_class", "combined_healthy"}
HARD = {"hard", "normals_hard", "combined", "healthy_class", "combined_healthy"}
BALANCED = {"balanced", "combined", "combined_healthy"}
AUGMENT = {"augmentation", "combined", "combined_healthy"}
HEALTHY = {"healthy_class", "combined_healthy"}
PSEUDO = {"school", "school_pseudo"}


def read_cache(cache):
    meta = json.loads((cache / "rows.json").read_text(encoding="utf8"))
    if meta["manifest_sha256"] != sha(OFFICIAL_ROOT / "manifest.jsonl"):
        raise ValueError("Canonical manifest changed")
    return meta, np.load(cache / "features.npz")["x"]


def supported(row, source, cls):
    return cls in row["positive"] and source in row["evidence"].get(cls, [])


def linked_sources(row):
    """Include sources of merged evidence even when the raster has another owner."""
    return set(row["sources"]) | {s for values in row["evidence"].values() for s in values if s}


def folds(meta, minimum=20):
    """Hold every known family linked to a source, including secondary sources."""
    rows = meta["rows"]
    canonical = [i for i in range(meta["canonical_count"]) if rows[i]["split"] in ("train", "valid")]
    source_groups, positives = defaultdict(set), defaultdict(lambda: defaultdict(set))
    for i in canonical:
        r = rows[i]
        for s in linked_sources(r):
            if s not in PSEUDO:
                source_groups[s].add(r["group"])
        for c in r["positive"]:
            for s in r["evidence"].get(c, []):
                if s in r["sources"] and s not in PSEUDO:
                    positives[c][s].add(r["group"])
    eligible, limited = {}, {}
    for c in CLASSES:
        eligible[c], limited[c] = {}, {}
        for s, groups in sorted(positives[c].items()):
            remaining = {rows[i]["group"] for i in canonical if rows[i]["split"] == "train"
                         and c in rows[i]["positive"] and rows[i]["group"] not in source_groups[s]}
            if len(groups) >= minimum:
                item = {"positive_families": len(groups), "other_train_families": len(remaining)}
                (eligible if len(remaining) >= minimum else limited)[c][s] = item
    sources = sorted({s for values in eligible.values() for s in values} |
                     {s for values in limited.values() for s in values})
    result = {}
    for s in sources:
        held = source_groups[s]
        train = [i for i in canonical if rows[i]["split"] == "train" and rows[i]["group"] not in held]
        challenge = [i for i in canonical if s in rows[i]["sources"]]
        assert not {rows[i]["group"] for i in train} & {rows[i]["group"] for i in challenge}
        result[s] = (train, challenge)
    return result, eligible, limited


class AugmentedImages(torch.utils.data.Dataset):
    def __init__(self, rows, indices):
        self.rows, self.indices = rows, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = self.rows[self.indices[index]]
        with Image.open(row["path"]) as im:
            im.draft("RGB", (448, 448))
            im = im.convert("RGB")
        im.thumbnail((512, 512), Image.Resampling.BILINEAR)
        return torch.stack([transform(im, view, row) for view in ("geometry", "photometry")])


def augment_cache(cache, output, device):
    if output.exists():
        raise FileExistsError(output)
    meta, _ = read_cache(cache)
    rows = meta["rows"]
    indices = [i for i in range(meta["canonical_count"]) if rows[i]["split"] == "train"]
    torch.set_num_threads(3)
    net = encoder(torch.device(device))
    chunks = []
    with torch.inference_mode():
        loader = torch.utils.data.DataLoader(AugmentedImages(rows, indices), batch_size=32, num_workers=0)
        for n, batch in enumerate(loader):
            b = batch.flatten(0, 1).to(device)
            chunks.append(net(b).reshape(len(batch), 2, -1).float().cpu().numpy())
            if (n + 1) % 50 == 0:
                print(f"Encoded augmentation {min((n+1)*32, len(indices))}/{len(indices)}", flush=True)
    np.savez_compressed(output, indices=np.asarray(indices), x=np.concatenate(chunks),
                        cache_hash=np.asarray(sha(cache / "rows.json")),
                        feature_hash=np.asarray(sha(cache / "features.npz")))


def supervision(row, hard=False):
    y, w = targets(row, "baseline")
    if row["source"] == "school_normal" or (row["source"] == "mio" and row.get("label") == "healthy"):
        y[:] = 0
        w[:] = 1
    elif hard and len(row["positive"]) == 1:
        for i, c in enumerate(CLASSES):
            if c not in row["positive"] and c not in row["ambiguous"]:
                w[i] = 1
    healthy_y, healthy_w = 0., 0.
    if row["source"] == "school_normal" or (row["source"] == "mio" and row.get("label") == "healthy"):
        healthy_y, healthy_w = 1., 1.
    elif "gingivitis" in row["positive"]:
        healthy_w = 1.
    return np.append(y, np.float32(healthy_y)), np.append(w, np.float32(healthy_w))


def recipe_arrays(meta):
    rows = meta["rows"]
    arrays = [np.zeros((len(rows), len(CLASSES)+1), dtype=np.float32) for _ in range(4)]
    for i, r in enumerate(rows):
        if r["split"] != "train" and not (i >= meta["canonical_count"] and fraction_group(r["group"]) < .7):
            continue
        y, w = supervision(r, False)
        yh, wh = supervision(r, True)
        for arr, value in zip(arrays, (y, w, yh, wh)):
            arr[i] = value
    return arrays


def training_orders(rows, train, extras, recipe, seed, epochs):
    """Keep the number of presentations fixed across recipes."""
    extras = [i for i in extras if recipe in HEALTHY or rows[i].get("label") != "gingivitis"]
    pool = train + extras if recipe in NORMAL else train
    probabilities = None
    if recipe in BALANCED:
        probabilities = balanced_weights([rows[i] for i in pool])
        probabilities /= probabilities.sum()
    rng = np.random.default_rng(seed)
    orders = []
    for _ in range(epochs):
        if probabilities is not None:
            order = rng.choice(pool, len(train), replace=True, p=probabilities)
        else:
            order = rng.permutation(train)
            if recipe in NORMAL and extras:
                replace = rng.random(len(order)) < len(extras) / len(pool)
                order[replace] = rng.choice(extras, int(replace.sum()), replace=True)
        orders.append(order)
    return np.asarray(orders)


class ParallelHeads(nn.Module):
    """Independent copies of the existing classifier, batched over experiments."""

    def __init__(self, width, seeds):
        super().__init__()
        heads = []
        for seed in seeds:
            torch.manual_seed(seed)
            a, b = nn.Linear(width, 128), nn.Linear(128, len(CLASSES))
            extra = nn.Linear(128, 1)
            heads.append((a, b, extra))
        self.w1 = nn.Parameter(torch.stack([a.weight.detach().T for a, _, _ in heads]))
        self.b1 = nn.Parameter(torch.stack([a.bias.detach() for a, _, _ in heads])[:, None, :])
        self.w2 = nn.Parameter(torch.stack([torch.cat((b.weight, e.weight)).detach().T for _, b, e in heads]))
        self.b2 = nn.Parameter(torch.stack([torch.cat((b.bias, e.bias)).detach() for _, b, e in heads])[:, None, :])

    def forward(self, x):
        h = torch.relu(torch.bmm(x, self.w1) + self.b1)
        h = F.dropout(h, .2, self.training)
        return torch.bmm(h, self.w2) + self.b2


def train_fold(x, aug, rows, train, challenge, labels, extras, recipes, seeds, epochs, device):
    """Train independent copies of the existing 512-128-7 head in parallel."""
    models = list(product(recipes, seeds))
    orders = np.stack([training_orders(rows, train, extras, recipe, seed, epochs)
                       for recipe, seed in models])
    mean, std = x[train].mean(0), x[train].std(0).clip(1e-5)
    tx = torch.as_tensor((x-mean)/std, device=device)
    indices = torch.as_tensor(orders, device=device)
    y, w, yh, wh = [torch.as_tensor(a, device=device) for a in labels]
    hard = torch.tensor([r in HARD for r, _ in models], device=device)[:, None, None]
    healthy = torch.tensor([r in HEALTHY for r, _ in models], device=device)[:, None]
    use_aug = np.asarray([r in AUGMENT for r, _ in models])[:, None, None]
    aug_index = np.full(len(rows), -1, dtype=np.int64)
    aug_index[aug["indices"]] = np.arange(len(aug["indices"]))
    ta = torch.as_tensor((aug["x"]-mean)/std, device=device)
    lookup = torch.as_tensor(aug_index, device=device)
    rng = np.random.default_rng(731)
    torch.manual_seed(731)
    model = ParallelHeads(x.shape[1], [s for _, s in models]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    model.train()
    for epoch in range(epochs):
        for start in range(0, len(train), 512):
            ids = indices[:, epoch, start:start+512]
            z = tx[ids]
            ai = lookup[ids]
            choice = rng.integers(0, 2, size=tuple(ids.shape))
            mask = torch.as_tensor((rng.random((*ids.shape, 1)) < .5) & use_aug, device=device) & (ai[:, :, None] >= 0)
            z = torch.where(mask, ta[ai.clamp_min(0), torch.as_tensor(choice, device=device)], z)
            target, weight = torch.where(hard, yh[ids], y[ids]), torch.where(hard, wh[ids], w[ids])
            weight = torch.cat((weight[..., :-1], weight[..., -1:] * healthy[:, :, None]), dim=-1)
            loss = F.binary_cross_entropy_with_logits(model(z), target, reduction="none")
            loss = ((loss*weight).sum((1, 2))/weight.sum((1, 2)).clamp_min(1)).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(tx[part][None].expand(len(models), -1, -1)).sigmoid().cpu()
                          for part in np.array_split(challenge, max(1, (len(challenge)+511)//512))], dim=1).numpy()


def evaluation(rows, challenge, scores, classes, recipes, seeds):
    results = []
    for c in classes:
        ci = CLASSES.index(c)
        use = [j for j, i in enumerate(challenge) if c not in rows[i]["ambiguous"]
               and (c not in rows[i]["positive"] or supported(rows[i], classes[c]["source"], c))]
        labels = [int(c in rows[challenge[j]]["positive"]) for j in use]
        pos_groups = {rows[challenge[j]]["group"] for j, y in zip(use, labels) if y}
        neg_groups = {rows[challenge[j]]["group"] for j, y in zip(use, labels) if not y}
        for ri, recipe in enumerate(recipes):
            per_seed = []
            for si, seed in enumerate(seeds):
                values = scores[ri*len(seeds)+si, use, ci]
                m = metric(values, labels) if labels and sum(labels) else {}
                if labels and sum(labels) == len(labels):
                    for key in ("ap", "auc", "f1_at_0.5", "precision_at_0.5"):
                        m[key] = None
                per_seed.append({"seed": seed, **m})
            summary = {}
            for key in ("ap", "auc", "f1_at_0.5", "recall_at_0.5", "fpr_at_0.5"):
                vals = [p[key] for p in per_seed if p.get(key) is not None]
                summary[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals)>1 else None} if vals else None
            results.append({"class": c, "recipe": recipe, "positive": sum(labels),
                            "unknown_or_negative": len(labels)-sum(labels),
                            "positive_families": len(pos_groups), "unknown_or_negative_families": len(neg_groups),
                            "summary": summary, "seeds": per_seed})
    return results


def healthy_evaluation(rows, indices, scores, recipes, seeds):
    """MIO's healthy/gingivitis pair is comparable within source; school is positive-only."""
    result = []
    for ri, recipe in enumerate(recipes):
        if recipe not in HEALTHY:
            continue
        for si, seed in enumerate(seeds):
            output = scores[ri*len(seeds)+si]
            pred = output[:, -1]
            mio = [j for j, i in enumerate(indices) if rows[i]["source"] == "mio"]
            school = [j for j, i in enumerate(indices) if rows[i]["source"] == "school_normal"]
            labels = [int(rows[indices[j]].get("label") == "healthy") for j in mio]
            cohorts = {"mio_healthy": [j for j in mio if rows[indices[j]].get("label") == "healthy"],
                       "mio_gingivitis": [j for j in mio if rows[indices[j]].get("label") == "gingivitis"],
                       "school_normal": school}
            cofire = {name: float(((pred[js] >= .5) & (output[js, :-1].max(1) >= .5)).mean())
                      for name, js in cohorts.items() if js}
            result.append({"recipe": recipe, "seed": seed,
                           "mio": metric(pred[mio], labels) if 0 < sum(labels) < len(labels) else None,
                           "school_normal_n": len(school),
                           "school_normal_recall_at_0.5": float((pred[school] >= .5).mean()) if school else None,
                           "healthy_and_disease_at_0.5": cofire})
    return result


def run_matrix(cache, aug_path, output, device, recipes=RECIPES, seeds=SEEDS, epochs=25):
    if output.exists():
        raise FileExistsError(output)
    meta, x = read_cache(cache)
    with np.load(aug_path) as f:
        if str(f["cache_hash"]) != sha(cache / "rows.json") or str(f["feature_hash"]) != sha(cache / "features.npz"):
            raise ValueError("Augmentation cache does not match")
        aug = {k: f[k] for k in ("indices", "x")}
    rows = meta["rows"]
    split, eligible, limited = folds(meta)
    extras = [i for i in range(meta["canonical_count"], len(rows))
              if fraction_group(rows[i]["group"]) < .7 and
              (rows[i]["source"] == "school_normal" or
               rows[i]["source"] == "mio")]
    external = [i for i in range(meta["canonical_count"], len(rows))
                if fraction_group(rows[i]["group"]) >= .7 and
                rows[i]["source"] in ("school_normal", "mio")]
    labels = recipe_arrays(meta)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True)
    report = {"manifest_sha256": meta["manifest_sha256"], "rows_sha256": sha(cache / "rows.json"),
              "features_sha256": sha(cache / "features.npz"), "augmentation_sha256": sha(aug_path),
              "recipes": list(recipes), "seeds": list(seeds), "epochs": epochs,
              "model": "Frozen ImageNet ResNet18, 512-128-7 image heads with optional healthy output", "device": device,
              "holdout_policy": "Exclude families linked by raster provenance or merged annotation evidence.",
              "eligible": eligible, "limited": limited, "sources": {}}
    for source, (train, challenge) in split.items():
        print(f"Training {source}: {len(train)} train, {len(challenge)} held", flush=True)
        all_scores = train_fold(x, aug, rows, train, challenge + external, labels, extras, recipes, seeds, epochs, device)
        scores, ext_scores = all_scores[:, :len(challenge)], all_scores[:, len(challenge):]
        np.savez_compressed(output / f"{source}.npz", indices=np.asarray(challenge), scores=scores,
                            external_indices=np.asarray(external), external_scores=ext_scores)
        classes = {c: {"source": source} for c in CLASSES if source in eligible[c] or source in limited[c]}
        report["sources"][source] = {"training_images": len(train), "held_images": len(challenge),
                                     "metrics": evaluation(rows, challenge, scores, classes, recipes, seeds),
                                     "healthy_family_holdout": healthy_evaluation(rows, external, ext_scores, recipes, seeds)}
        (output / "matrix.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


def run_domain(cache, aug_path, matrix, output, device, epochs=25):
    """Compare source-seen and source-held heads on the same original validation families."""
    if output.exists():
        raise FileExistsError(output)
    meta, x = read_cache(cache)
    rows = meta["rows"]
    split, eligible, limited = folds(meta)
    labels = recipe_arrays(meta)
    with np.load(aug_path) as f:
        aug = {k: f[k] for k in ("indices", "x")}
    original = json.loads((matrix / "matrix.json").read_text(encoding="utf8"))
    if original["rows_sha256"] != sha(cache / "rows.json") or original["recipes"][0] != "baseline":
        raise ValueError("Domain comparison needs the matching baseline matrix")
    seeds = original["seeds"]
    output.mkdir(parents=True)
    report = {"manifest_sha256": meta["manifest_sha256"], "seeds": seeds, "epochs": epochs, "sources": {}}
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    all_train = [i for i in range(meta["canonical_count"]) if rows[i]["split"] == "train"]
    for source, (held_train, challenge) in split.items():
        valid = [i for i in challenge if rows[i]["split"] == "valid"]
        if not valid:
            continue
        held_groups = {rows[i]["group"] for i in challenge}
        seen = [i for i in all_train if rows[i]["group"] in held_groups]
        others = sorted(held_train, key=lambda i: hashlib.sha256(("42:"+rows[i]["id"]).encode()).digest())
        seen = sorted(seen, key=lambda i: hashlib.sha256(("42:"+rows[i]["id"]).encode()).digest())[:len(held_train)]
        train = seen + others[:len(held_train)-len(seen)]
        assert not {rows[i]["group"] for i in train} & {rows[i]["group"] for i in valid}
        pred = train_fold(x, aug, rows, train, valid, labels, [], ("baseline",), seeds, epochs, device)
        with np.load(matrix / f"{source}.npz") as f:
            old_indices = f["indices"].tolist()
            positions = {i: j for j, i in enumerate(old_indices)}
            held_pred = f["scores"][:len(seeds), [positions[i] for i in valid], :]
        classes = {c: {"source": source} for c in CLASSES if source in eligible[c] or source in limited[c]}
        report["sources"][source] = {"validation_images": len(valid), "training_images": len(train),
            "source_linked_training_images": len(seen),
            "source_held": evaluation(rows, valid, held_pred, classes, ("baseline",), seeds),
            "source_seen": evaluation(rows, valid, pred, classes, ("baseline",), seeds)}
        (output / "domain.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        print(f"Domain comparison {source}: {len(valid)} validation", flush=True)
    return report


def refresh_matrix(cache, matrix):
    """Recompute reporting fields from saved predictions without retraining."""
    meta = json.loads((cache / "rows.json").read_text(encoding="utf8"))
    path = matrix / "matrix.json"
    report = json.loads(path.read_text(encoding="utf8"))
    if report["rows_sha256"] != sha(cache / "rows.json"):
        raise ValueError("Cache mismatch")
    report["model"] = "Frozen ImageNet ResNet18, 512-128-7 image heads with optional healthy output"
    report["holdout_policy"] = "Exclude families linked by raster provenance or merged annotation evidence."
    for source, entry in report["sources"].items():
        classes = {m["class"]: {"source": source} for m in entry["metrics"]}
        with np.load(matrix / f"{source}.npz") as f:
            entry["metrics"] = evaluation(meta["rows"], f["indices"].tolist(), f["scores"], classes,
                                          report["recipes"], report["seeds"])
            entry["healthy_family_holdout"] = healthy_evaluation(meta["rows"], f["external_indices"].tolist(),
                f["external_scores"], report["recipes"], report["seeds"])
    report["evaluation_revision"] = "Positive-only cells report recall and omit AP, AUC and F1."
    path.write_text(json.dumps(report, indent=2), encoding="utf8")


def finetune(cache, output, device, epochs=6, limit=2400, healthy=False):
    """Confirm promising recipes with the existing end-to-end ResNet trainer."""
    from aidl_ml.detection.classifier_transfer import (
        digest_ids,
        materialize,
        training_record,
    )
    from aidl_ml.detection.image_classifier import ImageDataset, predict, run
    from aidl_ml.detection.image_inference import load_classifier
    from aidl_ml.detection.shortcut_study import WEIGHTS

    if output.exists():
        raise FileExistsError(output)
    meta, _ = read_cache(cache)
    rows, n = meta["rows"], meta["canonical_count"]
    split, eligible, limited = folds(meta)
    extras = [i for i in range(n, len(rows)) if fraction_group(rows[i]["group"]) < .7 and
              rows[i]["source"] in ("school_normal", "mio")]
    external = [i for i in range(n, len(rows)) if fraction_group(rows[i]["group"]) >= .7
                and rows[i]["source"] in ("mio", "school_normal")] if healthy else []
    output.mkdir(parents=True)
    report = {"manifest_sha256": meta["manifest_sha256"], "cache_sha256": sha(cache / "rows.json"),
              "epochs": epochs, "presentations_per_epoch": limit, "seeds": list(SEEDS),
              "recipes": ["combined_healthy"] if healthy else ["baseline", "combined"], "sources": {},
              "notes": "Full ResNet18 fine-tuning. Both arms use horizontal flips. Combined adds source "
                       "sampling, hard/normal labels, and rotation/photometry. Checkpoints use non-held validation."}
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix="toothpic_failure_cnn_") as tmp:
        paths = materialize([rows[i] for i in extras + external], Path(tmp))

        def record(i, strong=False):
            r = rows[i]
            out = training_record(r, paths.get(r["id"], r.get("path")), curated=False)
            if i >= n and r.get("label") == "gingivitis":
                out.update(positive=["gingivitis"], ambiguous=[c for c in CLASSES if c != "gingivitis"], negative=[])
            elif strong and i >= n:
                out.update(positive=[], ambiguous=[], negative=list(CLASSES))
            elif strong and len(r["positive"]) == 1:
                out["negative"] = sorted(set(CLASSES) - set(r["positive"]) - set(r["ambiguous"]))
            if healthy:
                out["healthy_target"] = (1 if i >= n and r.get("label") in ("healthy", "folder_normal") else
                                         0 if "gingivitis" in r["positive"] else None)
            return out

        for source in ("ods", "oral_diseases_2", "dental_dataset"):
            train, challenge = split[source]
            held = {rows[i]["group"] for i in challenge}
            valid = sorted((i for i in range(n) if rows[i]["split"] == "valid" and rows[i]["group"] not in held),
                           key=lambda i: hashlib.sha256(("42:"+rows[i]["id"]).encode()).digest())[:400]
            assert not {rows[i]["group"] for i in train + extras} & {rows[i]["group"] for i in valid + challenge}
            valid_records = [record(i) for i in valid]
            classes = {c: {"source": source} for c in CLASSES if source in eligible[c] or source in limited[c]}
            result = []
            report["sources"][source] = {"held_images": len(challenge), "validation_images": len(valid),
                                        "runs": result}
            for recipe, seed in product(("combined_healthy",) if healthy else ("baseline", "combined"), SEEDS):
                rng = np.random.default_rng(seed)
                combined = recipe != "baseline"
                pool = train + extras if combined else train
                prob = balanced_weights([rows[i] for i in pool]) if combined else None
                if prob is not None:
                    prob /= prob.sum()
                sampled = rng.choice(pool, limit, replace=prob is not None, p=prob).tolist()
                records = [record(i, strong=combined) for i in sampled]
                print(f"Fine-tuning {source} {recipe} seed {seed}", flush=True)
                with tempfile.TemporaryDirectory(prefix="run_", dir=tmp) as run_dir:
                    dest = Path(run_dir) / "model"
                    run(WEIGHTS, dest, epochs=epochs, batch=64, workers=0, device_name=device,
                        records_override={"train": records, "valid": valid_records},
                        training_view={"held_source": source, "recipe": recipe, "cache_sha256": sha(cache / "rows.json")},
                        seed=seed, augmentation="combined" if combined else True, healthy_class=healthy)
                    metrics = json.loads((dest / "metrics.json").read_text(encoding="utf8"))
                    model = load_classifier(dest, torch.device(device))
                    loader = torch.utils.data.DataLoader(ImageDataset([rows[i] for i in challenge], 224),
                                                         batch_size=64, num_workers=0)
                    scores = np.asarray(predict(model, loader, torch.device(device)))[None]
                    healthy_scores = None
                    if healthy:
                        ext_rows = [record(i) for i in external]
                        ext_loader = torch.utils.data.DataLoader(ImageDataset(ext_rows, 224), batch_size=64, num_workers=0)
                        ext_scores = np.asarray(predict(model, ext_loader, torch.device(device)))[:, -1]
                        mio = [j for j, i in enumerate(external) if rows[i]["source"] == "mio"]
                        school = [j for j, i in enumerate(external) if rows[i]["source"] == "school_normal"]
                        healthy_scores = {"mio": metric(ext_scores[mio], [rows[external[j]]["label"] == "healthy" for j in mio]),
                                          "school_normal_n": len(school),
                                          "school_recall_at_0.5": float((ext_scores[school] >= .5).mean())}
                    del model
                result.append({"recipe": recipe, "seed": seed, "best_epoch": metrics["best_epoch"],
                               "checkpoint_sha256": metrics["checkpoint_sha256"],
                               "train_ids_sha256": digest_ids([rows[i] for i in sampled]),
                               "history": metrics["history"], "healthy_holdout": healthy_scores,
                               "metrics": evaluation(rows, challenge, scores, classes, (recipe,), (seed,))})
                (output / "finetune.json").write_text(json.dumps(report, indent=2), encoding="utf8")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("augment")
    a.add_argument("--cache", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--device", default="cuda")
    m = sub.add_parser("matrix")
    m.add_argument("--cache", type=Path, required=True)
    m.add_argument("--augmentation", type=Path, required=True)
    m.add_argument("--output", type=Path, required=True)
    m.add_argument("--device", default="cuda")
    m.add_argument("--epochs", type=int, default=25)
    m.add_argument("--recipes", nargs="+", choices=RECIPES, default=RECIPES)
    m.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    d = sub.add_parser("domain")
    d.add_argument("--cache", type=Path, required=True)
    d.add_argument("--augmentation", type=Path, required=True)
    d.add_argument("--matrix", type=Path, required=True)
    d.add_argument("--output", type=Path, required=True)
    d.add_argument("--device", default="cuda")
    d.add_argument("--epochs", type=int, default=25)
    r = sub.add_parser("refresh")
    r.add_argument("--cache", type=Path, required=True)
    r.add_argument("--matrix", type=Path, required=True)
    f = sub.add_parser("finetune")
    f.add_argument("--cache", type=Path, required=True)
    f.add_argument("--output", type=Path, required=True)
    f.add_argument("--device", default="cuda")
    f.add_argument("--epochs", type=int, default=6)
    f.add_argument("--limit", type=int, default=2400)
    f.add_argument("--healthy", action="store_true")
    args = p.parse_args()
    if args.command == "augment":
        augment_cache(args.cache, args.output, args.device)
    elif args.command == "matrix":
        run_matrix(args.cache, args.augmentation, args.output, args.device, args.recipes, args.seeds, args.epochs)
    elif args.command == "domain":
        run_domain(args.cache, args.augmentation, args.matrix, args.output, args.device, args.epochs)
    elif args.command == "finetune":
        finetune(args.cache, args.output, args.device, args.epochs, args.limit, args.healthy)
    else:
        refresh_matrix(args.cache, args.matrix)


if __name__ == "__main__":
    main()
