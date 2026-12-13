from copy import deepcopy

import os
import os.path as osp
import aqa
from aqa.utils import Registry

BENCHMARKS = Registry("models")


def build_benchmark(config):
    config = deepcopy(config.BENCHMARK)
    benchmark_cls = BENCHMARKS[config.pop("NAME")]
    dataset_file = config.pop("DATASET_FILE")
    dataset_indices = config.pop("DATASET_INDICES", None)
    dataset_root = os.environ.get(
        "AQA_DATASET_ROOT",
        default="/".join(aqa.__file__.split("/")[:-2] + ["datasets"])
    )
    dataset_file = osp.join(dataset_root, dataset_file)

    exp_name = config.pop("EXP_NAME")
    output_dir = config.pop("OUTPUT_DIR")
    if exp_name is not None and output_dir is not None:
        output_dir = osp.join(output_dir, exp_name)
    config.OUTPUT_DIR = output_dir

    config = dict({k.lower(): v for k, v in config.items()})
    benchmark = benchmark_cls(**config)
    try:
        benchmark.load_testcases_from_file(dataset_file)
        if dataset_indices is not None:
            if not dataset_indices:
                raise ValueError("DATASET_INDICES must not be empty")
            if len(dataset_indices) != len(set(dataset_indices)):
                raise ValueError("DATASET_INDICES must not contain duplicates")
            if min(dataset_indices) < 0 or max(dataset_indices) >= len(benchmark.test_cases):
                raise IndexError("DATASET_INDICES contains an out-of-range index")
            selected_cases = []
            for index in dataset_indices:
                test_case = deepcopy(benchmark.test_cases[index])
                test_case["_dataset_index"] = index
                selected_cases.append(test_case)
            benchmark.test_cases = selected_cases
    except Exception:
        benchmark.close()
        raise

    return benchmark
