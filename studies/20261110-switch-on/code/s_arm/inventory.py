"""inventory.py ROOT [OUT]   SHA256SUMS text of a snapshot, by the builders' source_inventory rule (every file, no
__pycache__, no .pyc), one line "<sha256>  ./<relative path>" per file sorted by the plain string "./<relative path>" (as the existing inventories are). Without OUT: compare with
ROOT.SHA256SUMS and print whether they are byte-identical. With OUT: write it (refuses to overwrite)."""
import hashlib, sys
from pathlib import Path
root = Path(sys.argv[1])
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
files = sorted((p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'), key=lambda p: './' + str(p.relative_to(root)))
text = ''.join(f'{sha(p)}  ./{p.relative_to(root)}\n' for p in files)
extra = [p for p in root.rglob('*') if p.is_file() and ('__pycache__' in p.parts or p.suffix == '.pyc' or '.pytest_cache' in p.parts)]
print('files', len(files), 'excluded cache files present', len(extra))
if len(sys.argv) > 2:
    out = Path(sys.argv[2]); assert not out.exists(), out
    out.write_text(text); print('written', out, hashlib.sha256(text.encode()).hexdigest())
else:
    ref = Path(str(root) + '.SHA256SUMS').read_text()
    print('identical to', str(root) + '.SHA256SUMS:', ref == text, '| sha', hashlib.sha256(text.encode()).hexdigest()[:16])
