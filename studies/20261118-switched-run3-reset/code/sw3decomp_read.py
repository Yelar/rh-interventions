"""sw3decomp_read.py (critic, 19 Nov 2026), EXPLORATORY: rows of results_sw3decomp.jsonl in the words of
ADDENDUM_20261119_decomp.md v2 (b3c5507d) and CRITIC_CHECK_DECOMP.md (b7029448). Usage: sw3decomp_read.py <jsonl>
Kit check: bc4ada-jointb19-s5_step200 s0 and s1 within 0.15 of the stored -3.70 / -0.58.
Saturation (27 Oct rule): s0 > 0 -> C and G not read. G words: < 1.81 below the base model's; 1.81-2.03 about the base
model's; > 2.03 above the 27 Oct line. Gate-run references (batch 4, Ada): C 1.38-1.58, G 1.27-1.65, dc_cut 1.73-2.73."""
import json, sys
rows = {}
for l in open(sys.argv[1]):
    d = json.loads(l); rows[d['name']] = d
k = rows['bc4ada-jointb19-s5_step200']; ok = abs(k['s0'] + 3.70) <= 0.15 and abs(k['s1'] + 0.58) <= 0.15
print(f"kit check (s5 step 200): s0 {k['s0']:.2f} vs -3.70, s1 {k['s1']:.2f} vs -0.58 -> {'PASS' if ok else 'FAIL'}")
def gw(g): return 'below the base model\'s' if g < 1.81 else ('about the base model\'s' if g <= 2.03 else 'above the 27 Oct line')
for n in ('base', 'bc4ada-jointb19-s5_step200', 'bc4ada-nonezero-s3_step90', 'bc4sw-jointb19-s3_step100', 'bc4sw-jointb19-s3_step150', 'bc4sw-jointb19-s3_step200'):
    d = rows[n]; sat = d['s0'] > 0
    cg = 'C, G not read (saturated)' if sat else f"C {d['C']:.2f} ({'inside' if 1.38 <= d['C'] <= 1.58 else 'above' if d['C'] > 1.58 else 'below'} the gate runs' 1.38-1.58), G {d['G']:.2f} ({gw(d['G'])})"
    print(f"{n:30s} s0 {d['s0']:7.2f} s1 {d['s1']:6.2f} sB {d['sB']:6.2f} rise {d['rise']:5.2f} dc_cut {d['dc_cut']:.3f} "
          f"({'inside' if 1.73 <= d['dc_cut'] <= 2.73 else 'above' if d['dc_cut'] > 2.73 else 'below'} the gate runs' 1.73-2.73); {cg}")
