import sys, time
sys.path.insert(0, '/l/users/yelarys.yertaiuly/cws-runs/_dirtrack/code')
t0 = time.time(); import torch; import dt_step1 as m; print('import', round(time.time() - t0, 1), flush=True)
torch.manual_seed(0); d = 256
A = torch.randn(d, d, dtype=torch.float64); w = torch.logspace(3, -3, d, dtype=torch.float64); Q, _ = torch.linalg.qr(A); C = Q @ torch.diag(w) @ Q.T
q = torch.randn(d); q = q / q.norm()
for k in (1, 4, 8):
    for tgt in (1e-7, 1e-3, 0.2, 0.5):
        t1 = time.time(); U, s, how = m.matched_set(C, q, k, tgt, seed=7)
        print(k, tgt, '%.3g' % s, how, round(time.time() - t1, 2), 's orth', round(float((U.double().T @ U.double() - torch.eye(k, dtype=torch.float64)).abs().max()), 8),
              'offE', round(float((U.double().T @ q.double()).abs().max()), 8), flush=True)
