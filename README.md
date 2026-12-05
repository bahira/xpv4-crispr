# XPv4 CRISPR off-target oracle

**Exact off-target screening for CRISPR-Cas9 over 1M genomic loci**, with the
XPv4 page hierarchy doing the pruning.

Before editing a gene, one must be sure a guide RNA will not cut elsewhere with
0, 1 or 2 mismatches. This encodes 16 nucleotides as an exact 0/1 one-hot in 64D,
so the integer dot product is exactly `16 - mismatches`: no quantization, no
false negative. Loci are radix-sorted by DNA prefix, and an exact bit-union AABB
(`P_U`, `C_U`) prunes whole pages and chunks while 8 guides are screened at once.

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

N = 1,048,576 loci, B = 8 gRNAs, <= 2 mismatches:

| metric | brute-force SWAR | XPv4 batch |
|---|---:|---:|
| scan latency | 32.650 ms | **0.596 ms** min (2.689 ms avg) |
| speedup | 1x | **54.8x** |
| chunks unpacked | 100% | 4,125 / 524,288 (0.79%) |
| recall (0/1/2 mm) | reference | **bit-exact, VERIFIED EXACT** |

Genome index build: 228.7 ms. The hit counts match brute force exactly for every
guide, and the program exits non-zero if they do not. The ASAN/UBSAN smoke run is
clean.

The author's 8-core run reported a 82.9 ms build, an 11.36 ms brute force and a
0.160 ms XPv4 scan (70.8x). The speedup differs because timings on this 2-core
machine are slower and noisier; the correctness result is identical.

## Honest limits

- The `Boltzmann_Risk` score is accumulated only over chunks that were actually
  unpacked, so it is a lower bound on the true risk, not the exact partition.
- The pruning power depends on the genome being repetitive: the radix sort groups
  similar 16-mers, which makes the chunk union bounds tight. On uniformly random
  DNA, far fewer chunks would be pruned.
- B is fixed at 8 guides per batch, and the index is rebuilt in memory each run.
- This is a 16-mer (PAM-proximal seed) model, not a full Cas9 kinetics model.

## Build and run

Linux or WSL (POSIX, AVX2 + FMA):

```bash
gcc -O3 -march=native -ffp-contract=off -fopenmp xp_crispr.c -o xp_crispr -lm
./xp_crispr          # N = 1,048,576
./xp_crispr smoke    # N = 8,192
```

Exits 0 only when the XPv4 counts match the brute-force scan exactly.

## License

MIT.
