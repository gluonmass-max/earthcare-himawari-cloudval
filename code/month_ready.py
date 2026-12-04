"""Exit 0 when every catalogued ATL_CTH/ATL_TC/AC__TC/CPR_CLD file of month YYYYMM exists as a complete .h5
(no .part) under data/earthcare, else exit 1 and print what is missing. Used by build_when_ready.sh."""
import csv, os, sys
M = sys.argv[1]; CSV = sys.argv[2] if len(sys.argv) > 2 else "data/earthcare/frames_2025-03-11_2026-10-28.csv"
EC = "data/earthcare"; PRODS = ("ATL_CTH_2A", "ATL_TC__2A", "AC__TC__2B", "CPR_CLD_2A")
need = {(r["product"], r["id"]) for r in csv.DictReader(open(CSV))
        if r["product"] in PRODS and r["href"] and r["sensing"][:6] == M}
miss = [k for k in need if not os.path.exists(os.path.join(EC, k[0], k[1] + ".h5"))]
print(f"{M}: {len(need) - len(miss)}/{len(need)} files present")
sys.exit(1 if miss else 0)
