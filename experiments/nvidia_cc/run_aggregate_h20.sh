#!/bin/bash
# Aggregate sealed H20 sweep artifacts per context on the GPU host.
# Runs experiments.nvidia_cc.aggregate for each context so memory stays
# bounded (operators.jsonl is ~1.8GB per timing run).
#
# Usage (on the H20 server):
#   bash run_aggregate_h20.sh [sweep_root] [output_root]
#
# Exit codes: 0 all contexts aggregated and closure validated;
#             2 at least one context failed leaf-closure (see aggregate.py);
#             3 missing artifacts.

set -u

SWEEP_ROOT="${1:-/root/artifacts/h20-sweep}"
OUTPUT_ROOT="${2:-/root/artifacts/aggregated}"
CONTEXTS="${CONTEXTS:-1024 4096 16384}"
PYTHON="${PYTHON:-python3}"
status=0

for ctx in $CONTEXTS; do
    plain="$SWEEP_ROOT/h20cc-qwen3-1.7b-plaintext-c${ctx}-timing-00"
    lotus="$SWEEP_ROOT/h20cc-qwen3-1.7b-lotus-c${ctx}-timing-00"
    if [ ! -f "$plain/operators.jsonl" ] || [ ! -f "$lotus/operators.jsonl" ]; then
        echo "context $ctx: missing timing artifacts, skipping" >&2
        status=3
        continue
    fi
    manifests=$(ls "$SWEEP_ROOT"/h20cc-qwen3-1.7b-*-c${ctx}-*/manifest.json)
    out="$OUTPUT_ROOT/c${ctx}"
    echo "=== aggregating context $ctx -> $out"
    "$PYTHON" -m experiments.nvidia_cc.aggregate \
        --operators "$plain/operators.jsonl" "$lotus/operators.jsonl" \
        --phase-totals "$plain/phase_cuda_totals.jsonl" \
                       "$lotus/phase_cuda_totals.jsonl" \
        --manifests $manifests \
        --output-dir "$out"
    rc=$?
    if [ $rc -eq 2 ]; then
        echo "context $ctx: LEAF-CLOSURE VALIDATION FAILED (>2%)" >&2
        status=2
    elif [ $rc -ne 0 ]; then
        echo "context $ctx: aggregation error rc=$rc" >&2
        status=$rc
    else
        echo "context $ctx: OK (closure within 2%)"
    fi
done
exit $status
