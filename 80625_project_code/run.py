"""Run the experiments. Usage: py run.py --d 4 --seeds 200 --out results_d4.npz

For each seed a true SEM is drawn from the prior. The claim pair is (a, b) = (0, 1).
Strategies:
  roundrobin : observe, do(X_0), ..., do(X_{d-1}), repeat   (DODO's allocation)
  random     : uniform over the d+1 actions
  positive   : always do(X_a)
  greedy_<c> : action with the lowest expected posterior entropy of claim c under the
               learner's own belief and own (bounded) update
For non-adaptive strategies the data stream does not depend on the learner, so all rate
bounds R are run on the same stream. For greedy designs each R gets its own stream.
Recorded per round: probability the learner gives to the true answer of each claim,
whether its most probable answer is right, and the beta of the bounded update.
DODO is run on the round-robin stream after each full cycle.
"""
import argparse
import multiprocessing as mp
import numpy as np
import sim

CLAIMS = ["total", "direct", "graph"]
RS = [np.inf, 2.0, 1.0, 0.5, 0.25]
GREEDY_RS = None   # None = greedy design for every R; else only these R (others left as NaN)
N_BATCH = 2
T = 40
M_EIG = 48
A, B = 0, 1


def track(space, claims, truth, logq):
    """logq (nR, nG) -> conf (nR, 3), correct (nR, 3)."""
    q = np.exp(logq)
    conf, corr = [], []
    for c in CLAIMS:
        lab, k = claims[c]
        pf = sim.claim_marginal(q, lab, k)
        conf.append(pf[:, truth[c]])
        corr.append(pf.argmax(-1) == truth[c])
    return np.stack(conf, -1), np.stack(corr, -1)


def run_seed(args):
    d, seed = args
    space = SPACES[d]
    rng = np.random.default_rng(seed)
    g, W = sim.sample_sem(space, rng)
    order = sim.topo_order(W != 0)
    claims = space.claim_values(A, B)
    truth = {c: claims[c][0][g] for c in CLAIMS}
    nA = d + 1
    nR = len(RS)
    prior = np.full(space.nG, -np.log(space.nG))
    out = {}

    # ---- non-adaptive strategies: shared stream, all R at once
    for si, strat in enumerate(["roundrobin", "random", "positive"]):
        srng = np.random.default_rng([seed, si])
        st = sim.Stats(d)
        logq = np.tile(prior, (nR, 1))
        ll_old = np.zeros(space.nG)
        conf = np.zeros((T + 1, nR, 3)); corr = np.zeros((T + 1, nR, 3), bool)
        betas = np.ones((T, nR)); acts = np.zeros(T, int)
        conf[0], corr[0] = track(space, claims, truth, logq)
        data = {a: [] for a in range(nA)}
        dodo_corr = {}
        for t in range(T):
            if strat == "roundrobin":
                a = t % nA
            elif strat == "random":
                a = srng.integers(nA)
            else:
                a = A + 1
            X = sim.simulate(W, a, N_BATCH, srng, order)
            st.add(X, a)
            ll_new = sim.graph_loglik(space, sim.local_scores(space, st.G, st.n))
            logq, betas[t] = _update_all(logq, ll_new - ll_old)
            ll_old = ll_new
            acts[t] = a
            conf[t + 1], corr[t + 1] = track(space, claims, truth, logq)
            if strat == "roundrobin":
                data[a].append(X)
                if (t + 1) % nA == 0:
                    dd = {k: np.vstack(v) for k, v in data.items()}
                    for alpha in (0.001, 0.05):
                        Ah = sim.dodo(dd, d, alpha)
                        reach = sim._closure(Ah)
                        dodo_corr[(t + 1, alpha)] = (reach[A, B] == truth["total"],
                                                     Ah[A, B] == truth["direct"],
                                                     np.array_equal(Ah, space.adj[g]))
        out[strat] = dict(conf=conf, corr=corr, beta=betas, acts=acts)
        if strat == "roundrobin":
            out["dodo"] = dodo_corr

    # ---- greedy designs, one stream per (claim, R)
    for ci, c in enumerate(CLAIMS):
        lab, k = claims[c]
        conf = np.zeros((T + 1, nR, 3)); corr = np.zeros((T + 1, nR, 3), bool)
        betas = np.ones((T, nR)); acts = np.zeros((T, nR), int)
        conf[:] = np.nan
        for ri, R in enumerate(RS):
            if GREEDY_RS is not None and R not in GREEDY_RS:
                continue
            srng = np.random.default_rng([seed, 1000 + 10 * ci + ri])
            st = sim.Stats(d)
            logq = prior.copy()
            ll_old = np.zeros(space.nG)
            c0, k0 = track(space, claims, truth, logq[None])
            conf[0, ri], corr[0, ri] = c0[0], k0[0]
            for t in range(T):
                H = [sim.expected_entropy(space, st, logq, a, lab, k, R, N_BATCH, srng, M_EIG)
                     for a in range(nA)]
                H = np.array(H)
                a = srng.choice(np.flatnonzero(H <= H.min() + 1e-9))
                X = sim.simulate(W, a, N_BATCH, srng, order)
                st.add(X, a)
                ll_new = sim.graph_loglik(space, sim.local_scores(space, st.G, st.n))
                logq, betas[t, ri] = sim.bounded_update(logq, ll_new - ll_old, R)
                ll_old = ll_new
                acts[t, ri] = a
                c1, k1 = track(space, claims, truth, logq[None])
                conf[t + 1, ri], corr[t + 1, ri] = c1[0], k1[0]
        out["greedy_" + c] = dict(conf=conf, corr=corr, beta=betas, acts=acts)
    out["truth"] = dict(g=g, W=W, **truth)
    return out


def _update_all(logq, logL):
    """Bounded update for every R in RS (rows of logq) with the same likelihood."""
    new, betas = np.zeros_like(logq), np.zeros(len(RS))
    for ri, R in enumerate(RS):
        new[ri], betas[ri] = sim.bounded_update(logq[ri], logL, R)
    return new, betas


SPACES = {}


def init(ds):
    for d in ds:
        SPACES[d] = sim.DagSpace(d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--procs", type=int, default=7)
    ap.add_argument("--out", default=None)
    ap.add_argument("--rs", default=None, help="comma-separated rate bounds, e.g. 0.1,0.05")
    ap.add_argument("--greedy-rs", default=None, help="run greedy design only for these bounds, e.g. inf,0.02")
    a = ap.parse_args()
    if a.rs:
        RS[:] = [float(r) for r in a.rs.split(",")]
    if a.greedy_rs:
        GREEDY_RS = [float(r) for r in a.greedy_rs.split(",")]
    jobs = [(a.d, s) for s in range(a.start, a.start + a.seeds)]
    with mp.Pool(a.procs, initializer=init, initargs=([a.d],)) as pool:
        res = []
        for i, r in enumerate(pool.imap(run_seed, jobs)):
            res.append(r)
            if (i + 1) % 10 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    import pickle
    out = a.out or f"results_d{a.d}.pkl"
    with open(out, "wb") as f:
        pickle.dump(dict(res=res, RS=RS, CLAIMS=CLAIMS, N_BATCH=N_BATCH, T=T,
                         TAU=sim.TAU, SW2=sim.SW2), f)
    print("saved", out)
