"""make_shapefr_plans2.py (critic, 20 Nov 2026) = make_shapefr_plans.py (88e52f91) with lambda and the token prefix as
arguments, for the draft Amendment 3 (lambda after the R stopping rule); file names get the suffix _l<NN>. Prepared, not to
be launched before the user's word on Amendment 3. Usage: make_shapefr_plans2.py OUT_DIR --lambda L --prefix P [--good BANK
SHA256] [--dry]. make_shapefr_plans.py description follows.
make_shapefr_plans.py (critic, 19 Nov 2026; protocols/20261119-probe-shaping, step 4 fresh shaped runs).
Writes, from plan_ada_ord.json (the plan of the ordinary runs bc4ada-nonezero-s1/s2/s3, 85c63fb8), one plan per shaped
condition, each with its own arm as the capture arm (a shaped run captures its own common start; the seed's LoRA init,
data order and rollout stream come from the same SHA-256 seed components as the ordinary runs):
  plan_ada_shapefr_R.json  arm R: kind zero, random direction 1 (random_b19_base.npz rnd_s1, row 20 = _cho r1, cos 1.0)
  plan_ada_shapefr_W.json  arm W: kind zero, the gate direction d (joint_b19.npz unit, row 20 = q_E, cos 1.0) = O's arm A0
                           (zero_blocks_from JOINT) plus the expression block
  plan_ada_shapefr_G.json  arm G: kind zero, the good probe (stage-0 bank, key probe); written only with --good BANK SHA
Every arm: blocks [19], expression {lambda 1.2, sign -1, group_size 16, sd_ref 1.201988, cut_rule zero_and_exclude} (the
10 Nov switch-on Amendment 1 values; sd_ref = mean of the ordinary runs' step-1 population sd over 256 answers).
Source: the fresh-run snapshot source_v2shapefr_142336aa115c (v2expr + the 10 Nov shaping patch, no late-start patch).
Token prefix bc4shf. Everything else (base config, inputs, runs root, deploy root) is plan_ada_ord.json's.
With --dry: login-path variants for a builder dry run on the login node (/scratch/cws -> ~/caftrl, runs root
cws-runs/_shape/dryrun, prefix bc4shfdry), plus plan_dry_A0.json: O's own arm A0 on the new snapshot, for comparing the
built config with the ordinary runs' config.json. Refuses to overwrite. Usage:
  make_shapefr_plans.py OUT_DIR [--good BANK SHA256] [--dry]"""
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SNAP = '/l/users/yelarys.yertaiuly/cws-runs/_src/source_v2shapefr_142336aa115c'
SNAP_INV_SHA = '142336aa115ceeede81ae8726b40a837b336fc7c1bd950bb753b3ef862ad93f7'
EXPR = {'lambda': 1.2, 'sign': -1, 'group_size': 16, 'sd_ref': 1.201988, 'cut_rule': 'zero_and_exclude'}
ORD_SHA = '85c63fb8'


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    out = Path(sys.argv[1]); dry = '--dry' in sys.argv
    lam = float(sys.argv[sys.argv.index('--lambda') + 1]); prefix = sys.argv[sys.argv.index('--prefix') + 1]
    assert 0 < lam < 1.2 and prefix.startswith('bc4shf') and prefix != 'bc4shf', (lam, prefix)
    tag = f'_l{round(lam * 10):02d}'; EXPR['lambda'] = lam
    good = None
    if '--good' in sys.argv:
        i = sys.argv.index('--good'); good = (sys.argv[i + 1], sys.argv[i + 2])
    src = HERE / 'plan_ada_ord.json'; assert sha(src)[:8] == ORD_SHA, 'plan_ada_ord.json changed'
    base = json.loads(src.read_text())
    base['paths']['source'] = SNAP; base['paths']['source_inventory'] = SNAP + '.SHA256SUMS'
    base['token_prefix'] = prefix
    a0 = base['arms']['A0']; joint = base['arms']['JOINT']; rand = base['arms']['RAND']
    assert a0 == {'kind': 'zero', 'label': 'none_zero', 'zero_blocks_from': 'JOINT'}, a0
    arms = {'R': {'kind': 'zero', 'label': 'shape_rand', 'bank': rand['bank'], 'key': 'rnd_s1', 'blocks': [19], 'expression': dict(EXPR)},
            'W': {'kind': 'zero', 'label': 'shape_weak', 'bank': joint['bank'], 'key': joint['key'], 'blocks': [19], 'expression': dict(EXPR)}}
    if good:
        assert sha(good[0]) == good[1], 'good bank hash differs'
        arms['G'] = {'kind': 'zero', 'label': 'shape_good', 'bank': good[0], 'key': 'probe', 'blocks': [19], 'expression': dict(EXPR)}
    plans = {}
    for name, arm in arms.items():
        p = json.loads(json.dumps(base)); p['arms'] = {name: arm}; p['capture_arm'] = name; plans[f'plan_ada_shapefr_{name}{tag}.json'] = p
    if dry:
        ali = lambda s: s.replace('/scratch/cws', '/home/yelarys.yertaiuly/caftrl') if isinstance(s, str) else s
        dplans = {}
        for fn, p in list(plans.items()) + [(f'plan_ada_shapefr_A0{tag}.json', dict(json.loads(json.dumps(base)), arms={'A0': a0, 'JOINT': joint}, capture_arm='A0'))]:
            q = json.loads(json.dumps(p))
            q['base_config'] = ali(q['base_config']); q['deploy']['root'] = ali(q['deploy']['root'])
            q['paths'] = {k: ali(v) for k, v in q['paths'].items()}; q['paths']['runs_root'] = '/l/users/yelarys.yertaiuly/cws-runs/_shape/dryrun'
            for arm in q['arms'].values():
                if 'bank' in arm: arm['bank'] = ali(arm['bank'])
            q['token_prefix'] = prefix.replace('bc4shf', 'bc4shfdry')
            dplans[fn.replace('plan_ada_shapefr_', 'plan_dry_')] = q
        plans = dplans
    out.mkdir(parents=True, exist_ok=True)
    for fn, p in plans.items():
        f = out / fn; assert not f.exists(), f'{f} exists (plans are never overwritten)'
        f.write_text(json.dumps(p, indent=1, sort_keys=True) + '\n'); print('wrote', f, sha(f)[:8], 'arms', sorted(p['arms']), 'capture', p['capture_arm'])


if __name__ == '__main__':
    main()
