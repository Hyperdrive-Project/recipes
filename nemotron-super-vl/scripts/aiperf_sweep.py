"""Run the Hyperdrive throughput curve or the paired burst/sustained protocol."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import tempfile

from validate_aiperf import validated_point


def profile(directory, label, concurrency, requests, isl, osl, seed, unique, tokenizer):
    directory.mkdir()  # Never validate a previous run's export after an interrupted attempt.
    command = [
        "aiperf", "profile", "--model", "nemotron-3.5-super-vl",
        "--url", f"http://127.0.0.1:{os.environ.get('PORT', '8000')}", "--endpoint-type", "chat", "--streaming",
        "--tokenizer", tokenizer, "--tokenizer-trust-remote-code", "--isl", str(isl), "--isl-stddev", "0",
        "--osl", str(osl), "--osl-stddev", "0", "--extra-inputs", "ignore_eos:true",
        "--extra-inputs", "temperature:1.0", "--extra-inputs", "top_p:0.95",
        "--concurrency", str(concurrency), "--request-count", str(requests),
        "--warmup-request-count", str(concurrency), "--num-profile-runs", "1", "--random-seed", str(seed),
    ]
    if unique:
        command.extend(["--num-dataset-entries", str(requests + concurrency)])
    command.extend(["--artifact-dir", str(directory), "--ui-type", "simple"])
    with Path(str(directory) + ".cmd.txt").open("x") as record:
        record.write(shlex.join(command) + "\n")
    log = Path(str(directory) + ".log")
    print(f"{label}: {requests} requests at concurrency {concurrency}, seed {seed}, log {log}", flush=True)
    with log.open("x") as stream:
        run = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if run.returncode:
        print(f"AIPerf failed ({run.returncode}); see {log}", file=sys.stderr)
        raise SystemExit(run.returncode if run.returncode > 0 else 128 - run.returncode)
    rate = validated_point(directory, requests, concurrency, isl, osl, seed, unique)
    print(f"{label}: {rate:.2f} output tok/s", flush=True)
    return {"label": label, "requests": requests, "seed": seed, "output_tok_s": rate,
            "export_directory": str(directory)}


def run(args):
    concurrencies = [int(c) for c in args.concurrencies.split()]
    if (not concurrencies or min(args.isl, args.osl, *concurrencies) < 1 or
            len(set(concurrencies)) != len(concurrencies)):
        raise ValueError("lengths and concurrencies must be positive; give each concurrency once")
    unique_flag = os.environ.get("UNIQUE", "1")
    if unique_flag not in ("0", "1") or (args.headline and unique_flag == "0"):
        raise ValueError("set UNIQUE=1 for headline mode; curve mode accepts UNIQUE=0 or 1")
    unique = unique_flag == "1"
    if args.output:
        output = Path(args.output).resolve()
        output.mkdir(parents=True, exist_ok=True)
    else:
        results = Path("results").resolve()
        results.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = Path(tempfile.mkdtemp(prefix=f"aiperf-{stamp}-", dir=results))
    mode = "headline" if args.headline else "curve"
    summary = output / f"{mode}-isl{args.isl}-osl{args.osl}-c{'-'.join(map(str, concurrencies))}.json"
    if summary.exists():
        raise FileExistsError(f"existing summary {summary}; choose a new output directory")
    tokenizer = os.environ.get("TOKENIZER") or str(Path(__file__).resolve().parents[1] / "models/super-vl-nvfp4")
    rows = []
    sequence = 0
    for c in concurrencies:
        prefix = f"isl{args.isl}-osl{args.osl}-c{c}"
        runs = ([("warm", c), ("burst1", 2*c), ("burst2", 2*c), ("burst3", 2*c), ("sustained", 8*c)]
                if args.headline else [("curve", max(16, 2*c))])
        points = []
        for name, count in runs:
            sequence += 1
            seed = 1000 + sequence * 7919 + args.isl
            stem = prefix + ("-" + name if args.headline else "")
            points.append(profile(output / stem, name, c, count, args.isl, args.osl, seed, unique, tokenizer))
        row = {"concurrency": c, "points": points}
        if args.headline:
            burst = statistics.mean(p["output_tok_s"] for p in points if p["label"].startswith("burst"))
            row.update(burst_mean_tok_s=burst, sustained_tok_s=points[-1]["output_tok_s"])
            print(f"c={c}: {burst:.2f} burst mean / {row['sustained_tok_s']:.2f} sustained output tok/s")
        rows.append(row)
    with summary.open("x") as stream:
        json.dump(dict(mode=mode, unique=unique, isl=args.isl, osl=args.osl, results=rows), stream, indent=2)
        stream.write("\n")
    print(f"Validated sweep: {summary}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headline", action="store_true", help="warm-up point, three 2C bursts, one 8C sustained")
    parser.add_argument("isl", type=int)
    parser.add_argument("osl", type=int)
    parser.add_argument("concurrencies", help='e.g. "1 8 32 160"')
    parser.add_argument("output", nargs="?")
    try:
        run(parser.parse_args())
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f"Sweep failed: {error}\n")
