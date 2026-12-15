#!/bin/sh
# Run in the repository root with the Python environment active.
set -eu
mkdir -p results figures
export PYTHONDONTWRITEBYTECODE=1

python3 proof/certify.py > proof/certificate.txt
python3 proof/locus/arc.py > proof/locus/results.txt
python3 proof/locus/station.py >> proof/locus/results.txt
python3 proof/roots/certify_roots.py > proof/roots/certificate.txt
python3 proof/count/count.py > proof/count/certificate.txt
python3 proof/window/certify_window.py > proof/window/certificate.txt
python3 proof/growth/certify_growth.py > proof/growth/certificate.txt
python3 proof/fold/certify_fold.py > proof/fold/certificate.txt
python3 proof/spectrum/certify_spectrum.py > proof/spectrum/certificate.txt
python3 proof/control/ctrl_cert.py > proof/control/certificate.txt
echo 'Interval computations complete.'

python3 scripts/select_example.py > results/selection.txt
python3 scripts/stability.py
python3 scripts/initial.py
mkdir -p tmp
c++ -std=c++17 -O3 -pthread scripts/peak_spectrum.cpp -o tmp/peaks
tmp/peaks 0.2 0.995 2.05 2.27 1100 0.02 4000 3000 0 results/qr
for p in 2.05 2.114 2.138 2.14 2.156 2.24; do
    tmp/peaks 0.2 0.995 "$p" "$p" 0 0.02 4000 3000 850 "results/sel$p"
    tmp/peaks 0.2 0.995 "$p" "$p" 0 0.01 4000 3000 0 "results/fine$p"
done
python3 scripts/direction.py
python3 scripts/locus.py
python3 scripts/profiles.py
python3 scripts/family.py
python3 scripts/collocation.py
python3 scripts/window.py
python3 scripts/transition.py
python3 scripts/growth.py
python3 scripts/ctrl_plot.py > results/ctrl_plot.txt
python3 scripts/gain_profiles.py
python3 plots/redraw.py
echo 'Tables and figures complete.'
