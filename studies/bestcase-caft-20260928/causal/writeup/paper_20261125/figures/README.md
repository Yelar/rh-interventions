# Paper figures

`make_figures.py` draws every figure of the paper from the files in this folder:

- `data.json`: the numbers per figure block; each block names the result note its numbers were copied from.
- the newest `curves_*.json` (here `curves_20261127e.json`): training curves, made on the cluster by
  `studies/20261125-shaping-forbidden-file/code/cd_curves.py` from the stored training episodes. Older
  `curves_*.json` files are kept for the record and are not read.
- `removal_random_curves_20261127.json`: curves of the random-direction removal runs of the forbidden-file task.

Run it with Python 3 and matplotlib:

    python make_figures.py [--out DIR] [--only NAME]

It writes `figN_<name>.png` (200 dpi) and `.pdf` next to the script, or into `--out`.
The rendered figures are not committed; run the script to make them.

The data cover all 14 runs of the forbidden-file shaping study (version 8 of the paper, 27 Nov 2026).
Seeds 4 and 5 of the random-direction arm were cut by a cluster failure and resumed from the checkpoints
of steps 70 and 80; `data.json` marks them with a `resume` entry, and their curves join the two folders at
the checkpoint.

## Protocol hashes

SHA-256 of each pre-registered protocol, its amendments and its lock file. The protocol texts stay
private; these hashes let a reader check a copy shared later. Last-modified times are UTC.
The weight-editing side experiment is not part of the paper and is not listed.

| Protocol folder | File | SHA-256 | Last modified |
|---|---|---|---|
| 20260926-matched-caft-rerun | PROTOCOL.md | `deb221bf38dfa167a4464774c35ea06bffc9a63303efa16d02c84f02266e633b` | 2026-10-01 12:02Z |
| 20261003-direction-v7 | PROTOCOL.md | `301c544ba80697a0c693138071f2623ea0c03601c0ab426593aa8f4835aecd4a` | 2026-10-08 17:25Z |
| 20261004-bakein-v8 | PROTOCOL.md | `8ebd45e75e18e360d329004ee27bdeceb445fa57720fc3b241d49340b4760358` | 2026-10-08 17:25Z |
| 20261011-penalty-arms | PROTOCOL.md | `06c062e35e93bb58dd07c4d15a29df5906d94b68f12badd4d79e23cb940ab5f3` | 2026-10-11 14:38Z |
| 20261024-probe-flags-everywhere | PROTOCOL.md | `8510453d205eff7e4b5adfe35da97b9576700a0a25a128c78fd7f72e94757294` | 2026-10-24 22:21Z |
| 20261024-sensitivity-everywhere | PROTOCOL.md | `3b042d9001cad620928efbcbd75a3a9e12e8073baf451ae18824fe4ad4cca031` | 2026-10-24 10:57Z |
| 20261025-partial-removal-a100x2 | PROTOCOL.md | `563469ea0dde1e76bb4b200f2dafa994213112fd2529c09c42245ec150b7d855` | 2026-10-25 11:18Z |
| 20261025-random-strength-removal | PROTOCOL.md | `2f2cb284af9de9b85971af9bd14be1e666f27423faf034cf4a3daaf412f987c2` | 2026-10-25 13:19Z |
| 20261027-rise-decomposition | PROTOCOL.md | `61f847023b12b458d0363db6f32175e84a6068c9176bc919961f6c6dbb3029d0` | 2026-10-26 23:39Z |
| 20261028-component-hold-removal | PROTOCOL.md | `96872a270618ca5c6270730f12a518084e73f2425288bbb5d27af84d13c3f1e9` | 2026-11-01 02:58Z |
| 20261106-drift-map | PROTOCOL.md | `8ab744f2cd85110190d2dcd8aa62860a3d12dfa65f8b74e9253760b12a98cb56` | 2026-11-06 23:49Z |
| 20261107-ada-hold-test | PROTOCOL.md | `d298bb1b6a1a76125ee26ae73dcf5487b7a92b2e3ce2ada39bbcb6ab0ef54ef1` | 2026-11-07 05:54Z |
| 20261107-frozen-reader | PROTOCOL.md | `3e3fc58ce3c9af2d4f6bb0fb0ac8997a06bf35d0fe8f353150077423856b3f97` | 2026-11-07 21:36Z |
| 20261107-frozen-reader | AMENDMENT_20261108.md | `3b72c1ea9f7f440feabe4926f5650bb585ea084a26953465a1c87560b7b26bb0` | 2026-11-08 16:20Z |
| 20261107-frozen-reader | AMENDMENT_20261108b_seeds.md | `2d73f508fff09a7c5e23b2ab9bef5001612972e95536a43fd717898a09968804` | 2026-11-08 20:43Z |
| 20261107-frozen-reader | AMENDMENT_20261109_bwrap.md | `256b3af1a1619e4a262ea51a75aa4e12d5bceddd7ab7a89a35fb138bf510b4f7` | 2026-11-09 15:38Z |
| 20261107-relocation-test | PROTOCOL.md | `02d249b5ecca8b34dca624c7d0631da04fd2432845c5a11f937814a4a422ae3c` | 2026-11-07 10:36Z |
| 20261108-rebuilding-testbed | PROTOCOL.md | `863178b37b7981f67a83a4141fd41c6c96a00086512ba3fed92a9a8817293e53` | 2026-11-09 03:36Z |
| 20261110-second-direction | PROTOCOL.md | `fb1cbdccd8333a3ffeab043e79007eb7f362f56a666b2946f52d3881eb9667e9` | 2026-11-10 22:24Z |
| 20261110-switch-on | PROTOCOL.md | `6cf49f4f528b61fdb9191dbb7cfa547e7cc4acb6b58741689e1df74ee024d828` | 2026-11-10 22:50Z |
| 20261112-component-held-answers | PROTOCOL.md | `d758c8edec32deff4217ce745e20533802810804286ecd5668bb1e74446ab994` | 2026-11-12 00:41Z |
| 20261112-switched-run-set | PROTOCOL.md | `aa38315b4a34a8c0e1968af825d4106c3a2d36909c477f44da349d5cc31508c4` | 2026-11-12 12:58Z |
| 20261117-entanglement-test | PROTOCOL.md | `3c3183bcdff12ae4319ee2b75c409cdd1fa8dde256e97f5b01e80ae4e9dbd208` | 2026-11-17 12:24Z |
| 20261118-probe-penalty-diagnosis | PROTOCOL.md | `cccd883533e45f31cdc51e4a284b6c994b0f128c7991a4060950b68ff4986ffe` | 2026-11-18 22:38Z |
| 20261118-switched-run3-reset | PROTOCOL.md | `a21579200766fe8a3123a1cb2adb0e45e4da1642eba20bc0b3f188af2632287a` | 2026-11-18 22:31Z |
| 20261119-probe-shaping | PROTOCOL.md | `7b616f93531bf591c8dd40fe78d4f6755b1c9e552db8b43ac017a318fe276973` | 2026-11-19 20:57Z |
| 20261119-probe-shaping | AMENDMENT2_20261120_step1check.md | `feff24ef1aaf65c7c117316ffc36094f74c13d2ec989b732c3b712a8c9a4b233` | 2026-11-20 13:42Z |
| 20261119-probe-shaping | AMENDMENT3_APPROVAL_20261120.md | `432f9a240d8eb0b11fac9e81cba2eb80d55512abe35b91e3bac0cfc307f7291c` | 2026-11-20 16:43Z |
| 20261119-probe-shaping | AMENDMENT4_20261122_lambda04.md | `fe3a96cc57e83c6a175c1ab64808505a9e7c9a09994b97dc2196a53b50c7b8fd` | 2026-11-22 23:37Z |
| 20261119-probe-shaping | AMENDMENT4_NOTE_20261123_reading.md | `0ed365427a0af17b2d68747395cbbe8e3c4bb51909b3291a4d5c357a5e96989c` | 2026-11-23 00:02Z |
| 20261119-probe-shaping | AMENDMENT_20261120_stage0.md | `aa8aebf98f4ff1910ceab270a4b0b8c8d973894d463cc632c084f2abc04aa3e1` | 2026-11-20 00:37Z |
| 20261125-shaping-forbidden-file | PROTOCOL.md | `5c09f43bbbf9a9db568351d50e49ee82df92f29f1e8e04690cd0dc05f0f56706` | 2026-11-25 15:02Z |
| 20261125-shaping-forbidden-file | AMENDMENT_1.md | `9dcf598444baaf34450f12eccd7aa85fa91dfe6c831c3fad5f6955cc522428d2` | 2026-11-25 18:25Z |
| 20261125-shaping-forbidden-file | AMENDMENT_2.md | `1bfe836ee0bf21ac9615891fba94723b4be9e292d537213383263721de3b03ee` | 2026-11-26 11:24Z |
| 20261125-shaping-forbidden-file | LOCK.txt | `7d3f4b674190727d7b2f6eba1818de573044a3ef7de6446a6c508d07c592c5ce` | 2026-11-25 15:02Z |
