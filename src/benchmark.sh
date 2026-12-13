#!/usr/bin/env bash

set -euo pipefail

make

./main 1000 --benchmark
./main 2000 --benchmark
./main 4000 --benchmark
./main 8000 --benchmark
./main 16000 --benchmark
./main 100000 --benchmark
./main 1000000 --benchmark
