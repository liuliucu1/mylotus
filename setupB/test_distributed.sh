#!/bin/bash
# Test distributed LOTUS setup
set -e

GPU_WORKER_URL="${GPU_WORKER_URL:-http://localhost:8000}"

echo "=== Test 1: Health check ==="
curl -s "$GPU_WORKER_URL/health" | python3 -m json.tool

echo ""
echo "=== Test 2: Generate text ==="
curl -s -X POST "$GPU_WORKER_URL/generate" \
    -H "Content-Type: application/json" \
    -d '{
        "prompt": "The capital of France is",
        "max_new_tokens": 50,
        "temperature": 0
    }' | python3 -m json.tool

echo ""
echo "=== Test 3: Longer generation ==="
curl -s -X POST "$GPU_WORKER_URL/generate" \
    -H "Content-Type: application/json" \
    -d '{
        "prompt": "Explain what a neural network is in simple terms:",
        "max_new_tokens": 100,
        "temperature": 0.7
    }' | python3 -m json.tool

echo ""
echo "=== Tests complete ==="
