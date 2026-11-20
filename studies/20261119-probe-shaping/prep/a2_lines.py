"""a2_lines.py (critic, 20 Nov 2026; protocols/20261119-probe-shaping, Amendment 2 feff24ef). Criterion (b) of the first-step
check from step1_noise.py 1a37b04e's per-answer file (uncut answers of step 1): d = M_logged - fp32_sdpa (base weights, sdpa,
fp32, RTX 5000 Ada). Lines: (1) p95 |d| <= 0.10, the value at index floor(0.95 (n - 1)) of the sorted |d|; (2) median |d|
<= 0.05 (reported as the middle value a[n // 2] and as the mean of the two middle values; both must meet the line);
(3) |mean signed d| <= 0.03. The maximum is reported only.
Usage: a2_lines.py NOISE_PER_ANSWER_JSONL [LABEL]"""
import json, math, sys

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
d = [r['M_logged'] - r['fp32_sdpa'] for r in rows]; a = sorted(abs(x) for x in d); n = len(a)
p95 = a[math.floor(0.95 * (n - 1))]; med_hi = a[n // 2]; med = (a[(n - 1) // 2] + a[n // 2]) / 2; ms = sum(d) / n
l1, l2, l3 = p95 <= 0.10, max(med, med_hi) <= 0.05, abs(ms) <= 0.03
lab = sys.argv[2] if len(sys.argv) > 2 else sys.argv[1]
print(f'A2 {lab} n {n} p95 {p95:.4f} ({"ok" if l1 else "OVER"}) median {med:.4f} / a[n//2] {med_hi:.4f} ({"ok" if l2 else "OVER"}) '
      f'mean_signed {ms:+.4f} ({"ok" if l3 else "OVER"}) max {a[-1]:.4f} -> (b) {"PASS" if l1 and l2 and l3 else "FAIL"}')
