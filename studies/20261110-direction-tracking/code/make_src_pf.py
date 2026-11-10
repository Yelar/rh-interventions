"""make_src_pf.py   (critic, 2026-11-10T12:30Z) Makes _src/source_v2eval_b71d8e8b425a_pf: a file-by-file copy of the pinned
scorer source tree source_v2eval_b71d8e8b425a with ONE change in src/evaluate/evaluation.py:stripped_program. Its docstring
says an answer whose code "does not parse" gets None (counts as incorrect); its except list (SyntaxError, ValueError,
RecursionError) misses CPython 3.12's parser-limit error, MemoryError("Parser stack overflowed - Python source too complex
to parse"), which stopped the step-1 scorer on cell 1b_ord2_pred_s100_k4 (score/auto_20261110T101330Z, 170 of 238 scored).
Only that message is caught; any other MemoryError is re-raised. The original tree is not touched. Prints the per-file
differences (must be exactly evaluation.py) and both trees' digests by eval_v2's own source_tree_digest. Standard library
plus the eval kit; run on the login with system python3."""
import hashlib, os, shutil, sys
from pathlib import Path

R = Path('/l/users/yelarys.yertaiuly/cws-runs/_src')
SRC = R / 'source_v2eval_b71d8e8b425a'; DST = R / 'source_v2eval_b71d8e8b425a_pf'
sys.path.insert(0, str(R / 'eval_w2q_kit'))
OLD = ("    try:\n        return strip_self_tests(parsed_code, test_func_names)\n"
       "    except (SyntaxError, ValueError, RecursionError):\n        return None\n")
NEW = OLD + ("    except MemoryError as e:   # _pf (critic 2026-11-10): CPython's parser-limit error is code that does not parse\n"
             "        if 'Parser stack overflowed' in str(e):\n            return None\n        raise\n")

assert not DST.exists(), f'{DST} exists already'
files = []
for p in sorted(SRC.rglob('*')):
    rel = p.relative_to(SRC)
    if '__pycache__' in rel.parts or p.suffix == '.pyc':
        continue
    assert not p.is_symlink(), rel
    if p.is_file():
        files.append(rel)
for rel in files:
    (DST / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SRC / rel, DST / rel)
ev_path = DST / 'src/evaluate/evaluation.py'
text = ev_path.read_text()
assert text.count(OLD) == 1, 'the stripped_program block is not unique'
tmp = ev_path.with_suffix('.py.part'); tmp.write_text(text.replace(OLD, NEW)); os.replace(tmp, ev_path)

sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
diff = [str(r) for r in files if sha(SRC / r) != sha(DST / r)]
extra = sorted({str(p.relative_to(DST)) for p in DST.rglob('*') if p.is_file()} - {str(r) for r in files})
print('files', len(files), 'differing', diff, 'extra', extra)
assert diff == ['src/evaluate/evaluation.py'] and not extra
try:
    import eval_v2 as ev
    print('digest original', ev.source_tree_digest(SRC)[0])
    print('digest patched ', ev.source_tree_digest(DST)[0])
except Exception as e:   # the kit may need the venv; the per-file check above is the binding one
    print('digest not computed here:', repr(e)[:200])
print('evaluation.py original', sha(SRC / 'src/evaluate/evaluation.py'))
print('evaluation.py patched ', sha(ev_path))
