from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from model_validation_utils import (
    MemorySampler,
    configure_cpu_environment,
    discover_images,
    load_project_preprocessor,
    memory_snapshot,
    mib,
    outputs_to_numpy,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure model load/inference time and process memory."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("backend/model/facevision_v2_final.keras"),
    )
    parser.add_argument(
        "--images",
        type=Path,
        nargs="+",
        default=[Path("assets/test images")],
        help="Image files/directories; defaults to included notebook output screenshots.",
    )
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--limit-mib", type=float, default=512)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1.")
    if not args.model.is_file():
        parser.error(f"Model file not found: {args.model}")

    configure_cpu_environment()
    process_before_framework_import = memory_snapshot()
    framework_import_started = time.perf_counter()
    preprocess_image = load_project_preprocessor()
    import tensorflow as tf

    framework_import_seconds = time.perf_counter() - framework_import_started

    image_paths = discover_images(args.images)
    image_batches = [
        preprocess_image(path.read_bytes())
        for path in image_paths
    ]
    before_model_load = memory_snapshot()

    model_load_started = time.perf_counter()
    with MemorySampler() as load_sampler:
        model = tf.keras.models.load_model(args.model, compile=False)
    model_load_seconds = time.perf_counter() - model_load_started
    after_model_load = memory_snapshot()

    outputs_to_numpy(model(image_batches[0], training=False))
    inference_seconds = []
    with MemorySampler() as inference_sampler:
        for image_batch in image_batches:
            for _ in range(args.repeats):
                started = time.perf_counter()
                outputs = model(image_batch, training=False)
                outputs_to_numpy(outputs)
                inference_seconds.append(time.perf_counter() - started)
    after_inference = memory_snapshot()

    peak_process = max(
        value for value in (
            load_sampler.peak("rss_bytes"),
            inference_sampler.peak("rss_bytes"),
            after_inference["peak_rss_bytes"],
        ) if value is not None
    )
    peak_cgroup_values = [
        value for value in (
            load_sampler.peak("cgroup_bytes"),
            inference_sampler.peak("cgroup_bytes"),
        ) if value is not None
    ]
    peak_cgroup = max(peak_cgroup_values) if peak_cgroup_values else None
    peak_measured = max(peak_process, peak_cgroup or 0)

    report = {
        "model": str(args.model),
        "model_file_mib": mib(args.model.stat().st_size),
        "image_count": len(image_paths),
        "repeats_per_image": args.repeats,
        "framework_import_seconds": framework_import_seconds,
        "model_load_seconds": model_load_seconds,
        "rss_before_framework_import_mib": mib(
            process_before_framework_import["rss_bytes"]
        ),
        "rss_before_model_load_mib": mib(before_model_load["rss_bytes"]),
        "rss_after_model_load_mib": mib(after_model_load["rss_bytes"]),
        "rss_after_repeated_inference_mib": mib(after_inference["rss_bytes"]),
        "peak_rss_during_model_load_mib": mib(
            load_sampler.peak("rss_bytes")
        ),
        "peak_rss_during_inference_mib": mib(
            inference_sampler.peak("rss_bytes")
        ),
        "peak_cgroup_during_load_or_inference_mib": mib(peak_cgroup),
        "max_measured_memory_mib": mib(peak_measured),
        "mean_inference_ms": (
            1000 * sum(inference_seconds) / len(inference_seconds)
        ),
        "render_free_limit_mib": args.limit_mib,
        "measured_below_limit": peak_measured < args.limit_mib * 1024 * 1024,
        "cgroup_measurement_available": peak_cgroup is not None,
        "warning": (
            "A workstation RSS result is not proof of Render compatibility. "
            "Use a Render/cgroup measurement under the actual plan."
        ),
        "images": [str(path) for path in image_paths],
    }
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + os.linesep, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
