from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from model_validation_utils import (
    configure_cpu_environment,
    discover_images,
    load_project_preprocessor,
    outputs_to_numpy,
)


def infer(model, image_batch):
    return outputs_to_numpy(model(image_batch, training=False))


def run_model(model_path: Path, image_batches, repeats: int):
    import tensorflow as tf

    started = time.perf_counter()
    model = tf.keras.models.load_model(model_path, compile=False)
    load_seconds = time.perf_counter() - started

    if len(model.outputs) != 3:
        raise ValueError(f"Expected three outputs in {model_path}")

    predictions = [[], [], []]
    durations = []
    for image_batch in image_batches:
        final_outputs = None
        for _ in range(repeats):
            started = time.perf_counter()
            final_outputs = infer(model, image_batch)
            durations.append(time.perf_counter() - started)
        for index, output in enumerate(final_outputs):
            predictions[index].append(output[0])

    del model
    return load_seconds, predictions, durations


def summarize_differences(original, optimized, tolerance):
    import numpy as np

    absolute = np.abs(original - optimized)
    return {
        "max_absolute_difference": float(np.max(absolute)),
        "mean_absolute_difference": float(np.mean(absolute)),
        "within_tolerance": bool(
            np.allclose(original, optimized, atol=tolerance, rtol=0.0)
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare predictions from the original and optimized models."
    )
    parser.add_argument(
        "--original",
        type=Path,
        default=Path("backend/model/facevision_v2_final.keras"),
    )
    parser.add_argument(
        "--optimized",
        type=Path,
        default=Path("backend/model/facevision_model_fp16.keras"),
    )
    parser.add_argument(
        "--images",
        type=Path,
        nargs="+",
        default=[Path("assets/test images")],
        help="Image files/directories; defaults to included notebook output screenshots.",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--age-atol", type=float, default=0.1, help="Age tolerance in years.")
    parser.add_argument("--gender-atol", type=float, default=0.01)
    parser.add_argument("--ethnicity-atol", type=float, default=0.01)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1.")
    for model_path in (args.original, args.optimized):
        if not model_path.is_file():
            parser.error(f"Model file not found: {model_path}")

    configure_cpu_environment()
    import numpy as np
    preprocess_image = load_project_preprocessor()
    import tensorflow as tf

    image_paths = discover_images(args.images)
    image_batches = [
        preprocess_image(path.read_bytes())
        for path in image_paths
    ]

    original_load_seconds, original_predictions, original_durations = run_model(
        args.original, image_batches, args.repeats
    )
    optimized_load_seconds, optimized_predictions, optimized_durations = run_model(
        args.optimized, image_batches, args.repeats
    )

    original_arrays = [np.asarray(output, dtype=np.float32) for output in original_predictions]
    optimized_arrays = [np.asarray(output, dtype=np.float32) for output in optimized_predictions]
    differences = {
        "age": summarize_differences(
            original_arrays[0], optimized_arrays[0], args.age_atol
        ),
        "gender_probability": summarize_differences(
            original_arrays[1], optimized_arrays[1], args.gender_atol
        ),
        "ethnicity_probabilities": summarize_differences(
            original_arrays[2], optimized_arrays[2], args.ethnicity_atol
        ),
    }

    original_gender_labels = original_arrays[1][:, 0] > 0.5
    optimized_gender_labels = optimized_arrays[1][:, 0] > 0.5
    original_ethnicity_labels = np.argmax(original_arrays[2], axis=1)
    optimized_ethnicity_labels = np.argmax(optimized_arrays[2], axis=1)
    gender_labels_unchanged = bool(
        np.array_equal(original_gender_labels, optimized_gender_labels)
    )
    ethnicity_labels_unchanged = bool(
        np.array_equal(original_ethnicity_labels, optimized_ethnicity_labels)
    )
    tolerances_passed = all(
        metric["within_tolerance"] for metric in differences.values()
    )
    equivalent = (
        tolerances_passed
        and gender_labels_unchanged
        and ethnicity_labels_unchanged
    )

    report = {
        "original_model": str(args.original),
        "optimized_model": str(args.optimized),
        "image_count": len(image_paths),
        "images": [str(path) for path in image_paths],
        "repeats_per_image": args.repeats,
        "tolerances": {
            "age_years": args.age_atol,
            "gender_probability": args.gender_atol,
            "ethnicity_probability": args.ethnicity_atol,
        },
        "differences": differences,
        "gender_labels_unchanged": gender_labels_unchanged,
        "ethnicity_labels_unchanged": ethnicity_labels_unchanged,
        "original_load_seconds": original_load_seconds,
        "optimized_load_seconds": optimized_load_seconds,
        "original_mean_inference_ms": (
            1000 * sum(original_durations) / len(original_durations)
        ),
        "optimized_mean_inference_ms": (
            1000 * sum(optimized_durations) / len(optimized_durations)
        ),
        "timing_includes_first_call": True,
        "equivalence_accepted": equivalent,
        "note": (
            "Inference timing includes the first call, which may include graph tracing. "
            "The default inputs are prediction screenshots, not the original held-out "
            "photos; use --images with representative source images for a stronger test."
        ),
    }
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + os.linesep, encoding="utf-8")
    return 0 if equivalent else 1


if __name__ == "__main__":
    raise SystemExit(main())
