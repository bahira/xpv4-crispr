CC      ?= gcc
CFLAGS  ?= -O3 -march=native -ffp-contract=off -fopenmp
LDLIBS  ?= -lm

xp_crispr: xp_crispr.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

.PHONY: smoke run clean

smoke: xp_crispr
	./xp_crispr smoke

run: xp_crispr
	./xp_crispr

clean:
	rm -f xp_crispr xp_crispr.exe
