#!/bin/bash
set -e

echo "Checking health endpoint..."
curl -f [localhost](http://localhost:8000/health)

echo ""
echo "Checking metrics endpoint..."
curl -f [localhost](http://localhost:8000/metrics)

echo ""
echo "Checking predict endpoint..."
curl -f -X POST "[localhost](http://localhost:8000/predict)" -F "file=@data/sample_requests/cat1.jpg"

echo ""
echo "Smoke test passed."

