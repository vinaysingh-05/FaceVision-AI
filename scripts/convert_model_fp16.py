from __future__ import annotations

import argparse
import time
import zipfile
from collections import Counter
from pathlib import Path

from model_validation_utils import (
    MemorySampler,
    configure_cpu_environment,
    mib,
)


def clone_layer_to_float16(layer, tf):
    if isinstance(layer, tf.keras.Model):
        return tf.keras.models.clone_model(
            layer,
            clone_function=lambda child: clone_layer_to_float16(child, tf),
        )

    config = layer.get_config()
    config["dtype"] = (
        "float32"
        if isinstance(layer, tf.keras.layers.BatchNormalization)
        else "float16"
    )
    return layer.__class__.from_config(config)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create a separate FP16 copy of the trained Keras model."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("backend/model/facevision_v2_final.keras"),
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=Path("backend/model/facevision_model_fp16.keras"),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace the destination file if it already exists.",
    )
    args = parser.parse_args()
    source = args.source.resolve()
    destination = args.destination.resolve()

    if not source.is_file():
        parser.error(f"Source model not found: {source}")
    if source == destination:
        parser.error("Source and destination must be different files.")
    if destination.exists() and not args.force:
        parser.error(f"Destination exists; pass --force to replace it: {destination}")

    configure_cpu_environment()
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)

    load_started = time.perf_counter()
    with MemorySampler() as load_memory:
        original = tf.keras.models.load_model(source, compile=False)
    load_seconds = time.perf_counter() - load_started

    original_input_shape = tuple(original.input_shape)
    original_output_shapes = [tuple(tensor.shape) for tensor in original.outputs]
    original_parameter_count = original.count_params()
    cloned = tf.keras.models.clone_model(
        original,
        clone_function=lambda layer: clone_layer_to_float16(layer, tf),
    )
    if tuple(cloned.input_shape) != original_input_shape:
        raise RuntimeError("The FP16 clone changed the model input shape.")
    if [tuple(tensor.shape) for tensor in cloned.outputs] != original_output_shapes:
        raise RuntimeError("The FP16 clone changed the model output shapes.")
    if cloned.count_params() != original_parameter_count:
        raise RuntimeError("The FP16 clone changed the model parameter count.")
    if len(original.weights) != len(cloned.weights):
        raise RuntimeError("The FP16 clone changed the number of model weights.")

    converted_weights = []
    for source_weight, target_variable in zip(original.get_weights(), cloned.weights):
        target_dtype = tf.as_dtype(target_variable.dtype)
        if target_dtype.is_floating and target_dtype not in (
            tf.float16,
            tf.float32,
        ):
            raise RuntimeError(
                f"Expected an FP16 variable, found {target_variable.name}: {target_dtype}"
            )
        converted_weights.append(
            source_weight.astype(target_dtype.as_numpy_dtype, copy=False)
        )
    cloned.set_weights(converted_weights)

    floating_dtypes = Counter(
        tf.as_dtype(variable.dtype).name
        for variable in cloned.weights
        if tf.as_dtype(variable.dtype).is_floating
    )
    if set(floating_dtypes) - {"float16", "float32"}:
        raise RuntimeError(f"Unexpected floating variable dtypes: {floating_dtypes}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    cloned.save(destination)
    with zipfile.ZipFile(destination) as archive:
        weight_size = archive.getinfo("model.weights.h5").file_size

    print(f"Source: {source} ({mib(source.stat().st_size):.2f} MiB)")
    print(f"Parameter count: {original_parameter_count:,}")
    print(f"Destination: {destination} ({mib(destination.stat().st_size):.2f} MiB)")
    print(f"Saved weight payload: {mib(weight_size):.2f} MiB")
    print(f"Floating variable dtypes: {dict(floating_dtypes)}")
    print(f"Input shape: {original_input_shape}")
    print(f"Output shapes: {original_output_shapes}")
    print(f"Source load time: {load_seconds:.2f} s")
    print(f"Peak RSS during source load: {mib(load_memory.peak('rss_bytes'))} MiB")
    print("The original model was loaded read-only and was not modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
