#!/bin/sh
# Exactness tests (about 20 minutes).  Each line prints a chi-square statistic
# and a p-value; p-values should look uniform on [0, 1].
set -e
cd "$(dirname "$0")"
python3 tests/chi2_laws.py 20000
python3 tests/chi2_words.py 20000
python3 tests/chi2_objects.py comb 14 20000
python3 tests/chi2_objects.py running 9 20000
python3 tests/chi2_objects.py comb 14 20000 --words sparse --seed 4
python3 tests/chi2_objects.py running 9 20000 --words dense --B 3 --seed 5
python3 tests/chi2_objects.py comb 11 10000 --stress --words dense --seed 2
python3 tests/chi2_objects.py running 8 10000 --stress --words sparse --seed 3
# several critical components (comb-ternary), about 10 more minutes
python3 tests/chi2_multi.py 12 5000 --seed 11
python3 tests/chi2_multi.py 15 5000 --exc tight --seed 13
python3 tests/chi2_multi.py 12 2000 --stress --seed 15
