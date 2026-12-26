"""Export compact, shareable V2 YOLO experiment records from local run folders.

Only sanitized metadata, metrics, and epoch CSVs are exported. Checkpoints,
training logs, predictions, images, and contact sheets are intentionally left
in the local ignored run directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import shutil
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
SESSION_FIELDS = (
    "schema_version", "status", "plan_sha256", "dataset_lock_sha256",
    "manifest_sha256", "provenance_sha256", "model_sha256", "code_sha256",
    "code_files_sha256", "code_revision", "training_environment", "device",
    "batch", "screen_seed", "recipe_profile", "resolved_recipe",
    "resolved_recipe_sha256", "recipe_catalog_sha256", "dataset_yaml",
    "test_policy", "abort_reason", "finished_utc",
)
ARM_FIELDS = (
    "status", "arm_id", "rank", "parent_champion", "parent_recipe_sha256", "parent_recipe",
    "recipe_profile", "recipe_sha256", "recipe", "view_sha256",
    "started_utc", "finished_utc",
    "exit_code", "best_epoch", "validation_map50_95", "validation_by_class",
    "image_presence_at_best_box_epoch", "known_negative_confusion_counts",
    "source_positive_slice_metrics",
    "promoted", "promotion_reason",
)


def repo_path(path: Path) -> Path:
    return (path if path.is_absolute() else REPO / path).resolve()


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def metric_summary(arm: dict) -> tuple[object, object, object]:
    classes = arm.get("validation_by_class", {})
    return (
        classes.get("map50"),
        arm.get("validation_map50_95", classes.get("map50_95")),
        arm.get("image_presence_at_best_box_epoch", {}).get("macro_f1"),
    )


def session_record(session_dir: Path) -> tuple[dict, list[dict], list[dict]]:
    source = read_json(session_dir / "session.json")
    seed = source.get("screen_seed")
    record = {key: source[key] for key in SESSION_FIELDS if key in source}
    record["session"] = session_dir.name
    record["arms"] = {}
    arm_rows: list[dict] = []
    epoch_rows: list[dict] = []

    for arm_id, arm in sorted(source.get("arms", {}).items()):
        record["arms"][arm_id] = {key: arm[key] for key in ARM_FIELDS if key in arm}
        map50, map50_95, image_f1 = metric_summary(arm)
        arm_rows.append({
            "session": session_dir.name,
            "seed": seed,
            "session_status": source.get("status"),
            "arm": arm_id,
            "rank": arm.get("rank"),
            "parent_champion": arm.get("parent_champion"),
            "parent_recipe_sha256": arm.get("parent_recipe_sha256"),
            "recipe_sha256": arm.get("recipe_sha256"),
            "recipe_profile": arm.get("recipe_profile", source.get("recipe_profile")),
            "status": arm.get("status"),
            "best_epoch": arm.get("best_epoch"),
            "val_map50": map50,
            "val_map50_95": map50_95,
            "image_presence_macro_f1": image_f1,
            "promoted": arm.get("promoted"),
            "promotion_reason": arm.get("promotion_reason"),
        })

        run_dir = Path(arm["run_dir"]) if arm.get("run_dir") else (
            session_dir / "runs" / f"{arm_id}_s{seed}"
        )
        results = run_dir / "results.csv"
        if results.is_file():
            with results.open(newline="", encoding="utf-8-sig") as stream:
                for row in csv.DictReader(stream):
                    epoch_rows.append({
                        "session": session_dir.name,
                        "seed": seed,
                        "arm": arm_id,
                        "arm_status": arm.get("status"),
                        **row,
                    })
    return record, arm_rows, epoch_rows


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def render_summary(
    records: list[dict], arm_rows: list[dict], test_metrics: dict | None,
    paired_rows: list[dict], paired_class_rows: list[dict],
) -> str:
    lines = [
        "# Exported V2 YOLO run summary", "",
        "Generated from the local session records by `scripts/dental/export_v2_yolo_run_records.py`.",
        "The full per-class metrics and recipe metadata are in `run_metrics.json`; epoch histories are in `epoch_metrics/`.",
        "Source-positive slice TP/FP/FN diagnostics are in `per_source_class_metrics.csv`; those slices do not contain source-negative-only images and are not held-source benchmarks.",
        "", "## Training arms", "",
        "| Session | Recipe profile | Seed | Arm | Status | Best epoch | Val AP50 | Val AP50-95 | Image macro F1 | Promoted |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for row in arm_rows:
        def val(key: str) -> str:
            value = row.get(key)
            return "" if value is None else f"{value:.4f}" if isinstance(value, (float, int)) else str(value)
        lines.append(
            f"| {row['session']} | {row.get('recipe_profile', '')} | {row.get('seed', '')} | "
            f"{row['arm']} | {row.get('status', '')} "
            f"| {row.get('best_epoch') or ''} | {val('val_map50')} | {val('val_map50_95')} "
            f"| {val('image_presence_macro_f1')} | {'' if row.get('promoted') is None else row['promoted']} |"
        )
    lines.extend([
        "", "## Matched-seed confirmation", "",
        "The `Promoted` column above records a session-level screen decision. It is",
        "provisional when a challenger has multiple paired seeds; use these aggregate",
        "rows for the final comparison.",
        "",
    ])
    if paired_rows:
        lines.extend([
            "| Arm | Seeds | Control mean AP50-95 | Challenger mean AP50-95 | Paired delta mean | Paired delta sample SD | Positive seeds |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for row in paired_rows:
            lines.append(
                f"| {row['arm']} | {row['seeds']} | {row['control_mean']:.5f} | "
                f"{row['challenger_mean']:.5f} | {row['paired_delta_mean']:+.5f} | "
                f"{row['paired_delta_sample_sd']:.5f} | {row['positive_seed_count']}/{row['seed_count']} |"
            )
    else:
        lines.append("No matched challenger/control seed pairs were available.")
    if paired_class_rows:
        lines.extend([
            "", "### Per-class paired AP50-95 deltas", "",
            "| Arm | Class | Seeds | Mean delta | Sample SD | Positive seeds |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for row in paired_class_rows:
            sd = ("n/a" if row["paired_delta_sample_sd"] is None
                  else f"{row['paired_delta_sample_sd']:.5f}")
            lines.append(
                f"| {row['arm']} | {row['class']} | {row['seeds']} | "
                f"{row['paired_delta_mean_ap50_95']:+.5f} | {sd} | "
                f"{row['positive_seed_count']}/{row['seed_count']} |"
            )
    lines.extend(["", "## Frozen test", ""])
    if test_metrics:
        overall = test_metrics.get("overall", {})
        image = test_metrics.get("image_level_closed_world_proxy", {}).get("macro", {})
        lines.extend([
            f"Box AP50: {overall.get('map50', 'n/a')}; box AP50-95: {overall.get('map50_95', 'n/a')}.",
            f"Closed-world image macro F1: {image.get('f1', 'n/a')}.",
            "See `frozen_test_box_metrics.json` and `frozen_test_image_metrics.json` for per-class counts.",
        ])
    else:
        lines.append("No frozen-test evaluation was supplied to this export.")
    lines.extend([
        "", "## Sessions", "",
        "| Session | Status | Seed |", "|---|---|---:|",
    ])
    for record in records:
        lines.append(f"| {record['session']} | {record.get('status', '')} | {record.get('screen_seed', '')} |")
    return "\n".join(lines) + "\n"


def paired_seed_rows(sessions: list[Path]) -> tuple[list[dict], list[dict]]:
    """Aggregate same-session challenger-minus-control deltas by seed."""
    paired: dict[str, list[dict]] = {}
    per_class: dict[tuple[str, str], list[dict]] = {}
    for session in sessions:
        source = read_json(session / "session.json")
        arms = source.get("arms", {})
        controls = [row for row in arms.values() if row.get("rank") == 0 and
                    row.get("status") == "completed" and row.get("validation_map50_95") is not None]
        if len(controls) != 1:
            continue
        control = controls[0]
        control_score = float(control["validation_map50_95"])
        seed = source.get("screen_seed")
        for arm_id, arm in arms.items():
            if arm_id == control.get("arm_id") or arm.get("status") != "completed":
                continue
            score = arm.get("validation_map50_95")
            if score is None:
                continue
            row = {"arm": arm_id, "session": session.name, "seed": seed,
                   "control": control_score, "challenger": float(score),
                   "delta": float(score) - control_score}
            paired.setdefault(arm_id, []).append(row)
            control_classes = control.get("validation_by_class", {}).get("classes", {})
            challenger_classes = arm.get("validation_by_class", {}).get("classes", {})
            for class_name in sorted(set(control_classes) & set(challenger_classes)):
                base_ap = control_classes[class_name].get("ap50_95")
                challenger_ap = challenger_classes[class_name].get("ap50_95")
                if base_ap is None or challenger_ap is None:
                    continue
                per_class.setdefault((arm_id, class_name), []).append({
                    "session": session.name, "seed": seed,
                    "control": float(base_ap), "challenger": float(challenger_ap),
                    "delta": float(challenger_ap) - float(base_ap),
                })

    summary_rows = []
    for arm_id, rows in sorted(paired.items()):
        deltas = [row["delta"] for row in rows]
        summary_rows.append({
            "arm": arm_id, "seed_count": len(rows),
            "seeds": ";".join(str(row["seed"]) for row in rows),
            "control_mean": statistics.fmean(row["control"] for row in rows),
            "challenger_mean": statistics.fmean(row["challenger"] for row in rows),
            "paired_delta_mean": statistics.fmean(deltas),
            "paired_delta_sample_sd": statistics.stdev(deltas) if len(deltas) > 1 else None,
            "positive_seed_count": sum(delta > 0 for delta in deltas),
        })
    class_rows = []
    for (arm_id, class_name), rows in sorted(per_class.items()):
        deltas = [row["delta"] for row in rows]
        class_rows.append({
            "arm": arm_id, "class": class_name, "seed_count": len(rows),
            "seeds": ";".join(str(row["seed"]) for row in rows),
            "control_mean_ap50_95": statistics.fmean(row["control"] for row in rows),
            "challenger_mean_ap50_95": statistics.fmean(row["challenger"] for row in rows),
            "paired_delta_mean_ap50_95": statistics.fmean(deltas),
            "paired_delta_sample_sd": statistics.stdev(deltas) if len(deltas) > 1 else None,
            "positive_seed_count": sum(delta > 0 for delta in deltas),
        })
    return summary_rows, class_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", action="append", type=Path, required=True,
                        help="Session directory containing session.json; repeat for each run session")
    parser.add_argument("--output", type=Path, required=True, help="Shareable result bundle directory")
    parser.add_argument("--test-evaluation", type=Path,
                        help="Optional final test_evaluation directory with metrics.json and image_level/image_metrics.json")
    args = parser.parse_args()

    sessions = [repo_path(path) for path in args.session]
    output = repo_path(args.output)
    if len({path.name for path in sessions}) != len(sessions):
        raise ValueError("Session directory names must be unique in one export")
    for session in sessions:
        if not (session / "session.json").is_file():
            raise FileNotFoundError(f"Missing session.json: {session}")
    output.mkdir(parents=True, exist_ok=True)
    epoch_dir = output / "epoch_metrics"
    epoch_dir.mkdir(exist_ok=True)

    records, arm_rows, epoch_rows = [], [], []
    class_rows, source_class_rows, ledger_rows = [], [], []
    recipe_dir = output / "recipes"
    recipe_dir.mkdir(exist_ok=True)
    for session in sessions:
        record, rows, epochs = session_record(session)
        records.append(record)
        arm_rows.extend(rows)
        epoch_rows.extend(epochs)
        raw_session = read_json(session / "session.json")
        raw_arms = raw_session.get("arms", {})
        for arm_id, raw_arm in raw_session.get("arms", {}).items():
            for metrics in raw_arm.get("source_positive_slice_metrics", []):
                source_class_rows.append({
                    "session": session.name,
                    "seed": raw_session.get("screen_seed"),
                    "arm": arm_id,
                    "source": metrics.get("source"),
                    "class": metrics.get("class"),
                    "positive_images": metrics.get("positive_images"),
                    "photo_families": metrics.get("photo_families"),
                    "reference_boxes": metrics.get("reference_boxes"),
                    "tp": metrics.get("tp"),
                    "fp": metrics.get("fp"),
                    "fn": metrics.get("fn"),
                    "precision": metrics.get("precision"),
                    "recall": metrics.get("recall"),
                })
            parent_id = raw_arm.get("parent_champion")
            parent_arm = raw_arms.get(parent_id, {}) if parent_id else {}
            parent_recipe = raw_arm.get("parent_recipe")
            if parent_recipe is None and parent_id:
                parent_recipe = parent_arm.get("recipe") or raw_session.get("resolved_recipe")
            parent_hash = (raw_arm.get("parent_recipe_sha256") or parent_arm.get("recipe_sha256") or
                           raw_session.get("resolved_recipe_sha256") if parent_id else None)
            recipe_snapshot = {
                "session": session.name,
                "arm_id": arm_id,
                "rank": raw_arm.get("rank"),
                "parent_champion": parent_id,
                "parent_recipe_sha256": parent_hash,
                "parent_recipe": parent_recipe,
                "recipe_profile": raw_arm.get("recipe_profile", raw_session.get("recipe_profile")),
                "recipe_sha256": raw_arm.get("recipe_sha256"),
                "resolved_recipe": raw_arm.get("recipe"),
                "dataset_manifest_sha256": raw_session.get("manifest_sha256"),
                "model_sha256": raw_session.get("model_sha256"),
                "code_revision": raw_session.get("code_revision"),
                "seed": raw_arm.get("seed", raw_session.get("screen_seed")),
            }
            write_json(recipe_dir / f"{session.name}__{arm_id}.json", recipe_snapshot)
            validation = raw_arm.get("validation_by_class", {})
            for class_name, metrics in validation.get("classes", {}).items():
                class_rows.append({
                    "session": session.name,
                    "seed": raw_arm.get("seed", raw_session.get("screen_seed")),
                    "arm": arm_id,
                    "parent_champion": parent_id,
                    "class": class_name,
                    "precision": metrics.get("precision"),
                    "recall": metrics.get("recall"),
                    "ap50": metrics.get("ap50"),
                    "ap50_95": metrics.get("ap50_95"),
                    "reference_boxes": metrics.get("reference_boxes"),
                })
            if raw_arm.get("status") == "completed":
                ledger_rows.append({
                    "session": session.name,
                    "seed": raw_arm.get("seed", raw_session.get("screen_seed")),
                    "rank": raw_arm.get("rank"),
                    "arm_id": arm_id,
                    "parent_champion_id": parent_id,
                    "parent_recipe_sha256": parent_hash,
                    "recipe_sha256": raw_arm.get("recipe_sha256"),
                    "validation_map50_95": raw_arm.get("validation_map50_95"),
                    "promoted": raw_arm.get("promoted"),
                    "reason": raw_arm.get("promotion_reason"),
                    "finished_utc": raw_arm.get("finished_utc"),
                })
            run_dir = (Path(raw_arm["run_dir"]) if raw_arm.get("run_dir") else
                       session / "runs" / f"{arm_id}_s{raw_session.get('screen_seed')}")
            epoch_src = run_dir / "results.csv"
            if epoch_src.is_file():
                shutil.copyfile(epoch_src, epoch_dir / f"{session.name}__{arm_id}.csv")

    manifests = {record.get("manifest_sha256") for record in records if record.get("manifest_sha256")}
    if len(manifests) > 1:
        raise ValueError("Sessions use different dataset manifests; export them to separate bundles")

    write_json(output / "run_metrics.json", {"schema_version": 1, "sessions": records})
    write_csv(output / "all_epoch_metrics.csv", epoch_rows)
    write_csv(output / "per_class_metrics.csv", class_rows)
    write_csv(output / "per_source_class_metrics.csv", source_class_rows)
    write_csv(output / "challenger_decisions.csv", ledger_rows)
    paired_rows, paired_class_rows = paired_seed_rows(sessions)
    write_csv(output / "paired_seed_summary.csv", paired_rows)
    write_csv(output / "paired_seed_per_class.csv", paired_class_rows)

    test_metrics = None
    if args.test_evaluation:
        test_dir = repo_path(args.test_evaluation)
        test_metrics = read_json(test_dir / "metrics.json")
        if manifests and test_metrics.get("manifest_sha256") not in manifests:
            raise ValueError("Frozen-test metrics use another dataset manifest than the training sessions")
        image_metrics_path = test_dir / "image_level" / "image_metrics.json"
        if not image_metrics_path.is_file():
            raise FileNotFoundError(f"Missing image-level metrics: {image_metrics_path}")
        shutil.copyfile(test_dir / "metrics.json", output / "frozen_test_box_metrics.json")
        shutil.copyfile(image_metrics_path, output / "frozen_test_image_metrics.json")
    elif (output / "frozen_test_box_metrics.json").is_file():
        test_metrics = read_json(output / "frozen_test_box_metrics.json")
        test_manifest = test_metrics.get("manifest_sha256")
        if manifests and test_manifest not in manifests:
            raise ValueError("Existing frozen-test metrics use another dataset manifest; supply matching test results")

    (output / "run_summary.md").write_text(
        render_summary(records, arm_rows, test_metrics, paired_rows, paired_class_rows), encoding="utf-8"
    )

    print(f"Exported {len(records)} sessions, {len(arm_rows)} arms and {len(epoch_rows)} epoch rows to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
