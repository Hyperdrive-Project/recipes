"""Validate one AIPerf 0.13 profiling phase and return its output-token rate."""
import argparse
import json
import math
from pathlib import Path


def validated_point(directory, requests, concurrency, isl, osl, seed, unique):
    files = list(Path(directory).glob("profile_runs/*/phases/profiling/profile_export_aiperf.json"))
    if len(files) != 1:
        raise ValueError(f"expected one profiling export in {directory}, found {len(files)}")
    with files[0].open() as stream:
        data = json.load(stream)

    def require(condition, message):
        if not condition:
            raise ValueError(f"{files[0]}: {message}")

    def metric(name, stat="avg"):
        value = data.get(name, {}).get(stat)
        require(type(value) in (float, int) and math.isfinite(value), f"missing or non-finite {name}.{stat}")
        return value

    require(data.get("is_complete") is True and data.get("was_cancelled") is False,
            "profiling did not complete")
    require(data.get("error_summary") == [] and metric("request_error_rate") == 0, "request errors")
    require(metric("request_count") == metric("completed_request_count") == requests,
            f"expected {requests} successful requests")
    cfg = data["input_config"]
    phases = {p["kind"]: p for p in cfg["phases"]}
    require((phases["profiling"]["requests"], phases["profiling"]["concurrency"],
             phases["warmup"]["requests"]) == (requests, concurrency, concurrency), "unexpected run phases")
    dataset, = cfg["datasets"]
    require(data["run_info"]["random_seed"] == seed, "unexpected random seed")
    require(dataset["entries"] == requests + (concurrency if unique else 0), "unexpected dataset size")
    require([model["name"] for model in cfg["models"]["items"]] == ["nemotron-3.5-super-vl"],
            "unexpected model")
    require(metric("input_sequence_length", "count") == requests and
            metric("input_sequence_length", "min") == metric("input_sequence_length", "max") == isl and
            metric("total_isl") == requests * isl, f"input token counts differ from {isl} per request")
    # Streaming text can re-tokenize to fewer pieces. Use server usage when provided.
    length, total = ("usage_completion_tokens", "total_usage_completion_tokens") if (
        "usage_completion_tokens" in data) else ("output_sequence_length", "total_osl")
    require(metric(length, "count") == requests and metric(length, "min") == metric(length, "max") == osl and
            metric(total) == requests * osl, f"output token counts differ from {osl} per request")
    rate = metric("output_token_throughput")
    require(rate > 0, "non-positive output throughput")
    return rate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    for key in ("requests", "concurrency", "isl", "osl", "seed", "unique"):
        parser.add_argument(key, type=int)
    try:
        print(validated_point(**vars(parser.parse_args())))
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f"AIPerf export rejected: {error}\n")
