"""School teacher pipeline with bounded Qwen JSON recovery and legacy run migration."""

from __future__ import annotations

import json
import re
from pathlib import Path

import run_school_teacher_pipeline as pipeline
from aidl_ml.annotation.teacher_run import atomic_bytes, digest_file, encoded, read_json, run_stage


TOKEN_BUDGETS = (180, 512, 768)
PREVIOUS_ADAPTER_SHA256 = "ecfef08c631a92a1d98961c50a895cdf2c4b51f60d55a2437d42dd7d8437a58e"


def recover_truncated_reason(qwen, response):
    # Recover only complete, validated fields preceding the unfinished reason.
    match = re.match(r'^\s*(\{.*?)\s*,\s*"reason"\s*:', response, flags=re.DOTALL)
    if not match:
        return None
    try:
        fields = json.loads(match.group(1) + '}')
        if set(fields) != {"status", "visible_anatomy", "issues"}:
            return None
        fields["reason"] = "Model reason was truncated."
        qwen.validate_result(fields, qwen.MEDIA_SCHEMA)
    except ValueError:
        return None
    # Unfinished responses cannot pass the usable gate.
    return {**fields, "reported_status": fields["status"], "status": "uncertain",
            "format_warning": "truncated_reason", "raw_response": response}


def classify_with_recovery(qwen, image, model):
    payload = {"model": model, "prompt": qwen.MEDIA_PROMPT, "images": [qwen.image_payload(image)],
               "format": qwen.MEDIA_SCHEMA, "stream": False, "keep_alive": "5m"}
    for index, budget in enumerate(TOKEN_BUDGETS):
        options = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": budget}
        response = qwen.request_json("/api/generate", {**payload, "options": options})
        try:
            result = qwen.validate_result(json.loads(response["response"]), qwen.MEDIA_SCHEMA)
            return {**result, "screening_options": options, "format_attempts": index + 1}
        except (ValueError, KeyError) as exc:
            if isinstance(exc, json.JSONDecodeError):
                recovered = recover_truncated_reason(qwen, response["response"])
                if recovered is not None:
                    return {**recovered, "screening_options": options, "format_attempts": index + 1}
            if index == len(TOKEN_BUDGETS) - 1:
                raise ValueError("Qwen did not return valid media JSON within the token budgets") from exc


def run_qwen(args, manifest, store):
    import screen_school_oral_regions as qwen

    model = qwen.model_metadata(args.model)
    original = {"model": model, "prompt": qwen.MEDIA_PROMPT, "schema": qwen.MEDIA_SCHEMA,
                "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 180},
                "max_image_side": 896, "jpeg_quality": 92, "endpoint": qwen.BASE,
                "adapter_sha256": digest_file(pipeline.ROOT / "scripts/screen_school_oral_regions.py"),
                "pipeline_sha256": digest_file(pipeline.ROOT / "scripts/run_school_teacher_pipeline.py")}
    config = {**original, "format_retry_token_budgets": list(TOKEN_BUDGETS),
              "truncated_reason_policy": "retain_fields_and_mark_uncertain",
              "recovery_adapter_sha256": digest_file(Path(__file__))}
    path = args.output / "qwen.config.json"
    previous = {**original, "format_retry_token_budgets": list(TOKEN_BUDGETS),
                "recovery_adapter_sha256": PREVIOUS_ADAPTER_SHA256}
    if args.resume and path.exists() and read_json(path) == previous:
        from aidl_ml.annotation.teacher_run import read_stream
        prefix = read_stream(args.output, "qwen", manifest, recover=True)
        backup = args.output / "qwen.config.before_salvage.json"
        if backup.exists() and read_json(backup) != previous:
            raise ValueError("Conflicting Qwen salvage backup")
        atomic_bytes(backup, encoded(previous))
        atomic_bytes(args.output / "qwen.salvage.json", encoded({
            "legacy_prefix_count": len(prefix), "legacy_config_sha256": digest_file(backup),
            "reason": "Retain validated fields and mark truncated responses uncertain"}))
        atomic_bytes(path, encoded(config))
    if args.resume and path.exists() and read_json(path) == original:
        # Preserve the original configuration and prefix before recording the new retry policy.
        # Existing rows used the original 180-token options.
        from aidl_ml.annotation.teacher_run import read_stream
        prefix = read_stream(args.output, "qwen", manifest, recover=True)
        backup = args.output / "qwen.config.before_recovery.json"
        if backup.exists() and read_json(backup) != original:
            raise ValueError("Conflicting Qwen recovery backup")
        atomic_bytes(backup, encoded(original))
        atomic_bytes(args.output / "qwen.recovery.json", encoded({
            "legacy_prefix_count": len(prefix), "legacy_config_sha256": digest_file(backup),
            "legacy_num_predict": 180, "reason": "Retry invalid structured responses with larger token budgets"}))
        atomic_bytes(path, encoded(config))
    run_stage(args.output, "qwen", manifest, store, config,
              lambda image: classify_with_recovery(qwen, image, args.model),
              pipeline.qwen_transient, retries=3, resume=args.resume)
    if qwen.model_metadata(args.model) != model:
        raise ValueError("Ollama model changed during the run. Start a new run with a stable model.")


if __name__ == "__main__":
    pipeline.run_qwen = run_qwen
    pipeline.main()
