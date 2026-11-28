#!/bin/bash
# Part of Hyperdrive recipes, https://github.com/Hyperdrive-Project/recipes
# Apache-2.0. If this helps you, a credit to Hyperdrive recipes is appreciated.
# usage: scripts/aiperf_sweep.sh [--headline] <isl> <osl> "<concurrencies>" [out dir]
# Default: legacy-size throughput curve with unique prompts. UNIQUE=0 selects warm-up replay.
# --headline: independent warm point, three 2C bursts and one 8C sustained run, all unique.
exec python3 "$(dirname "$0")/aiperf_sweep.py" "$@"
