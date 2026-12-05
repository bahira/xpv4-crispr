#!/usr/bin/env bash
set -e
cd /mnt/c/Users/Yuri/Documents/xeno-repos/xpv4-crispr
echo "== ASAN smoke =="
gcc -O1 -g -march=native -fsanitize=address,undefined -fopenmp xp_crispr.c -o /tmp/cr_asan -lm
/tmp/cr_asan smoke; echo "exit=$?"
echo "== -O3 full (N=1M) =="
gcc -O3 -march=native -ffp-contract=off -fopenmp xp_crispr.c -o /tmp/cr_rel -lm
/tmp/cr_rel; echo "exit=$?"
