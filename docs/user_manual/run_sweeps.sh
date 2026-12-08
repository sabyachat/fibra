#!/bin/bash
# all User Manual measurements, in dependency order
cd "$(dirname "$0")"   # run in docs/user_manual (FIBRA_PRACTICE etc. as in build.py)
for s in sw_traceflex.py sw_detector.py sw_extract2.py sw_aper.py sw_spectral.py sw_late.py sw_fix.py skytest.py derive.py; do
  echo "== $s $(date +%T)"; python3 $s > logs_$s.log 2>&1 || { echo "FAILED $s"; tail -20 logs_$s.log; exit 1; }
done
echo ALLDONE
