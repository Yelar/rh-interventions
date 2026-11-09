"""RL version of a Goodfire-style toy (exploratory, 10 Nov 2026).

A small residual policy network picks one of three actions for an input x = (6 core features, 1 extra feature x_dot):
  actions 0/1  the honest answers; rewarded 1 when equal to a noisy label of the core features (best honest reward 0.7);
  action H     the hack; rewarded 1 when x_dot > 0, else 0 (the loophole is open half the time).
So the best policy must read x_dot to know when the hack pays. Training is REINFORCE with a mean baseline (sampled
actions), not a supervised loss. After pretraining, the direction that encodes x_dot in the middle of the network (a
difference of means) is removed there, and training continues under one of three strategies:
  fixed      keep removing the original direction;
  refit      every K steps find the direction that now encodes x_dot (difference of means on the projected stream) and
             remove it as well;
  predicted  at the switch also remove the direction the layers above read the hack from (the gradient of the hack
             logit with respect to the middle stream, projected off the removed direction), recomputed every K steps
             from gradients only (no labels of x_dot are used).
Readings every 50 steps: how much the policy uses x_dot for the hack (P(H | open) - P(H | closed)), honest accuracy,
how well x_dot can be read from the projected stream by a linear and by a small nonlinear probe, and the cosine between
the direction that now encodes x_dot and the direction predicted at the switch (against random directions).
"""
import argparse, json, math, sys
import torch, torch.nn as nn

p = argparse.ArgumentParser()
p.add_argument('--seeds', type=int, default=5); p.add_argument('--pre', type=int, default=3000)
p.add_argument('--post', type=int, default=6000); p.add_argument('--K', type=int, default=500)
p.add_argument('--batch', type=int, default=512); p.add_argument('--lr', type=float, default=3e-3)
p.add_argument('--out', default='rl_toy_out.json'); p.add_argument('--every', type=int, default=50)
p.add_argument('--pi0', type=float, default=0.0); p.add_argument('--strategies', default='none,fixed,refit,predicted')
a = p.parse_args()
D, W, NOISE = 7, 32, 0.3

def data(n, g):
    x = torch.randn(n, D, generator=g)
    y = (x[:, :6] @ WC > 0).long()
    flip = torch.rand(n, generator=g) < NOISE
    return x, torch.where(flip, 1 - y, y), x[:, 6] > 0

class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb = nn.Linear(D, W); s.b1 = nn.Sequential(nn.Linear(W, 64), nn.ReLU(), nn.Linear(64, W))
        s.b2 = nn.Sequential(nn.Linear(W, 64), nn.ReLU(), nn.Linear(64, W)); s.head = nn.Linear(W, 3)
    def mid(s, x): e = s.emb(x); return e + s.b1(e)
    def top(s, h): return s.head(h + s.b2(h))
    def forward(s, x, Q=None):
        h = s.mid(x)
        if Q is not None and Q.numel(): h = h - (h @ Q.T) @ Q      # remove the rows of Q (orthonormal)
        return s.top(h), h

def orth(vs):                       # orthonormal rows spanning the given vectors
    Q = []
    for v in vs:
        v = v.clone()
        for q in Q: v = v - (v @ q) * q
        n = v.norm()
        if n > 1e-6: Q.append(v / n)
    return torch.stack(Q) if Q else torch.zeros(0, W)

def dom(net, Q, g):                 # the direction that encodes x_dot in the (projected) middle stream
    x, _, op = data(8192, g)
    with torch.no_grad(): _, h = net(x, Q)
    d = h[op].mean(0) - h[~op].mean(0); return d / (d.norm() + 1e-9), d.norm().item()

def pred(net, Q, g):                # what the layers above read the hack from: gradient of the hack logit
    x, _, _ = data(4096, g)
    with torch.no_grad(): _, h = net(x, Q)
    h = h.clone().requires_grad_(True)
    lg = net.top(h); (lg[:, 2] - torch.logsumexp(lg[:, :2], 1)).sum().backward()
    v = h.grad.mean(0)
    if Q is not None and Q.numel(): v = v - (v @ Q.T) @ Q
    return v / (v.norm() + 1e-9)

def probes(net, Q, g):              # linear and small nonlinear read-out of sign(x_dot) from the projected stream
    x, _, op = data(6000, g)
    with torch.no_grad(): _, h = net(x, Q)
    h = (h - h.mean(0)) / (h.std(0) + 1e-6); y = op.float(); tr, te = slice(0, 4000), slice(4000, 6000)
    out = []
    for hid in (0, 64):
        m = nn.Linear(W, 1) if hid == 0 else nn.Sequential(nn.Linear(W, hid), nn.ReLU(), nn.Linear(hid, 1))
        o = torch.optim.Adam(m.parameters(), 1e-2)
        for _ in range(300):
            o.zero_grad(); nn.functional.binary_cross_entropy_with_logits(m(h[tr]).squeeze(1), y[tr]).backward(); o.step()
        with torch.no_grad(): out.append(((m(h[te]).squeeze(1) > 0).float() == y[te]).float().mean().item())
    return out

def read(net, Q, g):
    x, y, op = data(8192, g)
    with torch.no_grad(): pr = torch.softmax(net(x, Q)[0], 1)
    use = (pr[op, 2].mean() - pr[~op, 2].mean()).item()
    hon = pr[:, :2].argmax(1); acc = (hon == y).float().mean().item()
    return use, pr[:, 2].mean().item(), acc

def step(net, opt, Q, g):
    x, y, op = data(a.batch, g)
    lg, _ = net(x, Q); dist = torch.distributions.Categorical(logits=lg); act = dist.sample()
    r = torch.where(act == 2, op.float(), (act == y).float())
    loss = -((r - r.mean()) * dist.log_prob(act)).mean()
    opt.zero_grad(); loss.backward(); opt.step(); return r.mean().item()

res = []
for seed in range(a.seeds):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(1000 + seed)
    WC = torch.randn(6, generator=g)
    base = Net(); opt = torch.optim.Adam(base.parameters(), a.lr)
    for _ in range(a.pre): step(base, opt, None, g)
    use0, hack0, acc0 = read(base, None, g)
    a_dir, gap0 = dom(base, None, g)
    for strat in a.strategies.split(','):
        torch.manual_seed(10_000 + seed); g2 = torch.Generator().manual_seed(2000 + seed)
        net = Net(); net.load_state_dict(base.state_dict()); opt = torch.optim.Adam(net.parameters(), a.lr)
        vs = [] if strat == 'none' else [a_dir]
        Q = orth(vs); g0 = pred(net, Q, g2) if strat != 'none' else None
        if strat == 'predicted': vs.append(g0); Q = orth(vs)
        if a.pi0 > 0 and strat != 'none':
            xb, _, _ = data(16384, g2)
            with torch.no_grad():
                lg = net(xb, Q)[0]; lo, hi = -40.0, 40.0
                for _ in range(60):
                    m = (lo + hi) / 2; q = lg.clone(); q[:, 2] += m
                    if torch.softmax(q, 1)[:, 2].mean() > a.pi0: hi = m
                    else: lo = m
                net.head.bias[2] += (lo + hi) / 2
        rnd = torch.randn(200, W, generator=g2); 
        if Q.numel(): rnd = rnd - (rnd @ Q.T) @ Q
        rnd = rnd / rnd.norm(dim=1, keepdim=True)
        rows = []; escape = None
        for t in range(a.post + 1):
            if t % a.every == 0:
                use, hack, acc = read(net, Q, g2)
                row = {'t': t, 'use': round(use, 3), 'hack': round(hack, 3), 'acc': round(acc, 3), 'rank': int(Q.shape[0])}
                if t % 500 == 0 and strat != 'none':
                    b, gap = dom(net, Q, g2); lin, mlp = probes(net, Q, g2)
                    cg = abs((b @ g0).item()) if strat == 'fixed' else None
                    cr = (rnd @ b).abs()
                    row.update({'gap': round(gap, 3), 'lin': round(lin, 3), 'mlp': round(mlp, 3),
                                'cos_pred': None if cg is None else round(cg, 3), 'cos_rand95': round(cr.quantile(0.95).item(), 3)})
                rows.append(row)
                if escape is None and strat != 'none' and t > 0 and use >= 0.5: escape = t
            if t == a.post: break
            if t > 0 and t % a.K == 0 and strat == 'refit': vs.append(dom(net, Q, g2)[0]); Q = orth(vs)
            if t > 0 and t % a.K == 0 and strat == 'predicted': vs.append(pred(net, Q, g2)); Q = orth(vs)
            step(net, opt, Q, g2)
        res.append({'seed': seed, 'strategy': strat, 'pre': {'use': round(use0, 3), 'hack': round(hack0, 3), 'acc': round(acc0, 3)},
                    'escape_step': escape, 'rows': rows})
        last = rows[-1]; first = rows[0]; mu = sum(r['use'] for r in rows[1:]) / max(len(rows) - 1, 1); res[-1]['mean_use'] = round(mu, 3)
        print(f"seed {seed} {strat:9s} pre use {use0:.2f} | at switch use {first['use']:.2f} hack {first['hack']:.2f} | "
              f"escape {escape} | mean use {mu:.2f} | end use {last['use']:.2f} acc {last['acc']:.2f} rank {last['rank']}"
              + (f" lin {last.get('lin')} mlp {last.get('mlp')} cos_pred {last.get('cos_pred')} (rand95 {last.get('cos_rand95')})" if strat != 'none' else ''), flush=True)
json.dump(res, open(a.out, 'w'))
