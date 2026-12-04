#!/bin/bash
# Run the first-round analyses on the complete matchup library (after post_build.sh has printed POST BUILD DONE):
#   full-period stratified statistics (all months + main 12-month period), A6 H8/H9 natural experiment, A4 reliability of
#   self-reported uncertainties, A2 aerosol false alarms, A7 in-pixel cloud fraction, MSI columns + A1 three-tier reference.
# Usage: run_experiments.sh [WAIT_FILE]  (if given, waits until the file contains "POST BUILD DONE")
cd ${RS4_ROOT:-.} || exit 1
PY=.venv/bin/python; O=out/exp; mkdir -p $O logs/exp
if [ -n "$1" ]; then while ! grep -q 'POST BUILD DONE' "$1" 2>/dev/null; do sleep 300; done; fi
echo "[$(date -u +%FT%TZ)] experiments start"
run() { local name=$1; shift; echo "[$(date -u +%FT%TZ)] $name"; $PY scripts/"$@" > logs/exp/$name.log 2>&1; echo "  rc=$? $(tail -1 logs/exp/$name.log | cut -c1-120)"; }
run stats_all    stats_full.py data/matchup $O/full_all
run stats_main   stats_full.py data/matchup $O/full_main --start 2025-06-01 --end 2026-06-01
# CTH reference: ATL_TC uppermost top (main, mlib default); ATL_CTH as the comparison run
RS4_CTH_REF=cth run stats_all_atlcth  stats_full.py data/matchup $O/full_all_atlcth
RS4_CTH_REF=cth run stats_main_atlcth stats_full.py data/matchup $O/full_main_atlcth --start 2025-06-01 --end 2026-06-01
run refdef       exp_refdef.py data/matchup $O/refdef
run a6_h8h9      exp_a6_h8h9.py data/matchup $O/a6
run a4_reliab    exp_a4_reliability.py data/matchup $O/a4
run a4_main      exp_a4_reliability.py data/matchup $O/a4_main --start 2025-06-01 --end 2026-06-01
run atl_detail   atl_column_detail.py data/matchup
echo "  detail frames ok: $(grep -c ': ok' logs/exp/atl_detail.log), errors: $(grep -c ERROR logs/exp/atl_detail.log)"
run a2_aerosol   exp_a2_aerosol.py data/matchup $O/a2
run a7_subpixel  exp_a7_subpixel.py data/matchup $O/a7
# MSI columns for the Yellow-Sea frames (needs MSI_CM + AM__CTH files), then the three-tier analysis
while pgrep -f "dl_earthcare.py .*AM__CTH_2B" > /dev/null || ! grep -q "ALL DONE" logs/dl_full/driver.log; do sleep 120; done
run msi_match    match_ec_msi.py data/matchup
echo "  msi frames: $(grep -c 'CM ok' logs/exp/msi_match.log), AM-CTH ok: $(grep -c 'AM-CTH ok' logs/exp/msi_match.log), skipped: $(grep -c 'AM-CTH skipped' logs/exp/msi_match.log)"
run a1_threetier exp_a1_threetier.py data/matchup $O/a1
echo "[$(date -u +%FT%TZ)] EXPERIMENTS DONE"
