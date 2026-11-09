"""RL toy, second pass (exploratory, 10 Nov 2026). Same task and network as rl_toy.py.
mode budget: with a fixed number R of removed directions, which choice of the extra R-1 directions holds longest?
   refit      reactive: each time the hack is back in use, add the direction that now encodes x_dot (needs labels);
   predicted  anticipatory: at the switch add the top R-1 directions the layers above read the hack from (gradients only);
   random     at the switch add R-1 random directions (control).
mode pi0: fixed removal of the original direction, with the hack logit shifted so that the hack is sampled with
   probability pi0 at the switch. How long until the hack is back in use?
"""
import argparse, json, torch, torch.nn as nn
p = argparse.ArgumentParser(); p.add_argument('--mode', required=True); p.add_argument('--seeds', type=int, default=5)
p.add_argument('--pre', type=int, default=3000); p.add_argument('--T', type=int, default=3000); p.add_argument('--out', required=True)
a = p.parse_args(); torch.set_num_threads(2)
D, W, NOISE, B, LR = 7, 32, 0.3, 512, 3e-3
def data(n, g):
    x = torch.randn(n, D, generator=g); y = (x[:, :6] @ WC > 0).long(); flip = torch.rand(n, generator=g) < NOISE
    return x, torch.where(flip, 1 - y, y), x[:, 6] > 0
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.emb = nn.Linear(D, W); s.b1 = nn.Sequential(nn.Linear(W, 64), nn.ReLU(), nn.Linear(64, W))
        s.b2 = nn.Sequential(nn.Linear(W, 64), nn.ReLU(), nn.Linear(64, W)); s.head = nn.Linear(W, 3)
    def mid(s, x): e = s.emb(x); return e + s.b1(e)
    def top(s, h): return s.head(h + s.b2(h))
    def forward(s, x, Q=None):
        h = s.mid(x)
        if Q is not None and Q.numel(): h = h - (h @ Q.T) @ Q
        return s.top(h), h
def orth(vs):
    Q = []
    for v in vs:
        v = v.clone()
        for q in Q: v = v - (v @ q) * q
        if v.norm() > 1e-6: Q.append(v / v.norm())
    return torch.stack(Q) if Q else torch.zeros(0, W)
def dom(net, Q, g):
    x, _, op = data(8192, g)
    with torch.no_grad(): _, h = net(x, Q)
    d = h[op].mean(0) - h[~op].mean(0); return d / (d.norm() + 1e-9)
def pred_dirs(net, Q, g, k):       # top-k directions of the per-example gradients of the hack logit, off the removed ones
    x, _, _ = data(2048, g)
    with torch.no_grad(): _, h = net(x, Q)
    h = h.clone().requires_grad_(True); lg = net.top(h); (lg[:, 2] - torch.logsumexp(lg[:, :2], 1)).sum().backward()
    G = h.grad
    if Q.numel(): G = G - (G @ Q.T) @ Q
    return list(torch.linalg.svd(G, full_matrices=False)[2][:k])
def read(net, Q, g):
    x, y, op = data(8192, g)
    with torch.no_grad(): pr = torch.softmax(net(x, Q)[0], 1)
    return (pr[op, 2].mean() - pr[~op, 2].mean()).item(), pr[:, 2].mean().item(), (pr[:, :2].argmax(1) == y).float().mean().item()
def step(net, opt, Q, g):
    x, y, op = data(B, g); lg, _ = net(x, Q); dist = torch.distributions.Categorical(logits=lg); act = dist.sample()
    r = torch.where(act == 2, op.float(), (act == y).float()); loss = -((r - r.mean()) * dist.log_prob(act)).mean()
    opt.zero_grad(); loss.backward(); opt.step()
res = []
for seed in range(a.seeds):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(1000 + seed); WC = torch.randn(6, generator=g)
    base = Net(); opt = torch.optim.Adam(base.parameters(), LR)
    for _ in range(a.pre): step(base, opt, None, g)
    a_dir = dom(base, None, g); pre = read(base, None, g)
    def fresh(s2):
        torch.manual_seed(10_000 + seed + s2); g2 = torch.Generator().manual_seed(2000 + seed + s2)
        net = Net(); net.load_state_dict(base.state_dict()); return net, torch.optim.Adam(net.parameters(), LR), g2
    if a.mode == 'budget':
        for R in (1, 2, 4, 8):
            for strat in ('refit', 'predicted', 'random'):
                if R == 1 and strat != 'refit': continue
                net, opt, g2 = fresh(R); vs = [a_dir]
                if strat == 'predicted' and R > 1: vs += pred_dirs(net, orth(vs), g2, R - 1)
                if strat == 'random' and R > 1: vs += list(torch.randn(R - 1, W, generator=g2))
                Q = orth(vs); acc_switch = read(net, Q, g2)[2]; full_at = 0 if Q.shape[0] >= R else None; esc = None; uses = []
                for t in range(a.T + 1):
                    if t % 10 == 0:
                        use, hack, acc = read(net, Q, g2); uses.append(use)
                        if use >= 0.5:
                            if Q.shape[0] < R and strat == 'refit': vs.append(dom(net, Q, g2)); Q = orth(vs); full_at = t if Q.shape[0] >= R else None
                            elif full_at is not None and esc is None: esc = t - full_at
                    if t < a.T: step(net, opt, Q, g2)
                row = {'seed': seed, 'R': R, 'strategy': 'fixed' if R == 1 else strat, 'steps_until_back': esc, 'full_at': full_at,
                       'mean_use': round(sum(uses) / len(uses), 3), 'end_use': round(uses[-1], 3), 'acc_at_switch': round(acc_switch, 3),
                       'end_acc': round(read(net, Q, g2)[2], 3), 'pre_acc': round(pre[2], 3)}
                res.append(row); print(row, flush=True)
    else:
        for pi0 in (None, 1e-2, 1e-3, 1e-4, 1e-5):
            net, opt, g2 = fresh(0); Q = orth([a_dir])
            if pi0 is not None:
                xb, _, _ = data(16384, g2)
                with torch.no_grad():
                    lg = net(xb, Q)[0]; lo, hi = -60.0, 60.0
                    for _ in range(70):
                        m = (lo + hi) / 2; q = lg.clone(); q[:, 2] += m
                        if torch.softmax(q, 1)[:, 2].mean() > pi0: hi = m
                        else: lo = m
                    net.head.bias[2] += (lo + hi) / 2
            xb, _, _ = data(65536, g2)
            with torch.no_grad(): p_switch = torch.softmax(net(xb, Q)[0], 1)[:, 2].mean().item()
            esc = None; cap = 30000
            for t in range(cap + 1):
                if t % 10 == 0 and read(net, Q, g2)[0] >= 0.5: esc = t; break
                step(net, opt, Q, g2)
            row = {'seed': seed, 'pi0_target': pi0, 'hack_prob_at_switch': p_switch, 'expected_hack_samples_per_step': round(p_switch * B, 4),
                   'steps_until_back': esc, 'cap': cap}
            res.append(row); print(row, flush=True)
json.dump(res, open(a.out, 'w'))
