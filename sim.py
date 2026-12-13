"""Core simulation: exact posterior over DAGs for small linear-Gaussian SEMs,
rate-bounded (KL-limited) belief updating, intervention design strategies, DODO.

Model (shared by data generation and the Bayesian learner, so the ideal learner is
correctly specified):
  G ~ uniform over labelled DAGs on d nodes
  x_j = sum_{i in pa(j)} w_ij x_i + e_j,  e_j ~ N(0, 1),  w_ij ~ N(0, SW2)
  action 0 = observe, action k+1 = do(X_k = TAU) (hard intervention, fixed value)
Each round the learner takes one action and sees a batch of N_BATCH samples.
"""
import itertools
import numpy as np
from scipy import stats

SW2 = 1.0      # prior variance of edge weights
TAU = 2.0      # intervention value
LN2 = np.log(2.0)


# ---------------------------------------------------------------- DAG space
class DagSpace:
    def __init__(self, d):
        self.d = d
        pairs = [(i, j) for i in range(d) for j in range(d) if i != j]
        # all adjacency matrices at once; a digraph is acyclic iff A^d = 0
        codes = np.arange(2 ** len(pairs), dtype=np.int64)
        # first pair = most significant bit, matching itertools.product order of earlier runs
        bits = ((codes[:, None] >> np.arange(len(pairs))[::-1]) & 1).astype(np.int8)
        As = np.zeros((len(codes), d, d), dtype=np.int8)
        for k, (i, j) in enumerate(pairs):
            As[:, i, j] = bits[:, k]
        P = As.astype(np.int32)
        for _ in range(d - 1):
            P = np.minimum(np.einsum("nij,njk->nik", P, As.astype(np.int32)), 1)
        dags = As[~P.reshape(len(P), -1).any(1)].astype(bool)
        self.adj = dags                                  # (nG, d, d), adj[g,i,j]: i -> j
        self.nG = len(dags)
        self.anc = np.array([_closure(A) for A in dags])  # anc[g,i,j]: directed path i -> j
        # parent-set tables: for node j, parent sets are subsets of the other nodes
        self.psets = []      # psets[j] = list of tuples
        self.pidx = np.zeros((self.nG, d), dtype=int)
        for j in range(d):
            others = [i for i in range(d) if i != j]
            sets = [tuple(s) for r in range(d) for s in itertools.combinations(others, r)]
            self.psets.append(sets)
            lookup = {s: k for k, s in enumerate(sets)}
            for g in range(self.nG):
                self.pidx[g, j] = lookup[tuple(np.flatnonzero(self.adj[g, :, j]))]
        self.nS = len(self.psets[0])

    def claim_values(self, a, b):
        """Answer of each graph to each claim, as integer labels.
        returns dict name -> (labels array (nG,), number of distinct answers)"""
        return {
            "total": (self.anc[:, a, b].astype(int), 2),
            "direct": (self.adj[:, a, b].astype(int), 2),
            "graph": (np.arange(self.nG), self.nG),
        }


def _acyclic(A):
    A = A.copy()
    alive = np.ones(len(A), dtype=bool)
    while alive.any():
        indeg = A[alive].sum(axis=0)   # incoming edges from nodes still alive
        cand = np.flatnonzero(alive & (indeg == 0))
        if len(cand) == 0:
            return False
        alive[cand] = False
    return True


def _closure(A):
    R = A.copy()
    for k in range(len(A)):
        R = R | (R[:, [k]] & R[[k], :])
    return R


# ---------------------------------------------------------------- data
def sample_sem(space, rng):
    g = rng.integers(space.nG)
    W = np.where(space.adj[g], rng.normal(0, np.sqrt(SW2), (space.d, space.d)), 0.0)
    return g, W


def topo_order(A):
    d = len(A)
    order, alive = [], np.ones(d, dtype=bool)
    while alive.any():
        for j in range(d):
            if alive[j] and not A[alive, j].any():
                order.append(j)
                alive[j] = False
    return order


def simulate(W, action, n, rng, order=None):
    """W (d,d) weights; action 0 = observe, k+1 = do(X_k = TAU). Returns (n, d)."""
    d = len(W)
    if order is None:
        order = topo_order(W != 0)
    X = np.zeros((n, d))
    E = rng.normal(size=(n, d))
    for j in order:
        if action == j + 1:
            X[:, j] = TAU
        else:
            X[:, j] = X @ W[:, j] + E[:, j]
    return X


def simulate_many(Ws, action, n, rng):
    """Vectorised over a stack of weight matrices Ws (M,d,d), all DAGs. Returns (M,n,d)."""
    M, d, _ = Ws.shape
    X = np.zeros((M, n, d))
    E = rng.normal(size=(M, n, d))
    # d passes of the structural equations reach the fixed point for any DAG
    for _ in range(d):
        X = np.einsum("mni,mij->mnj", X, Ws) + E
        if action > 0:
            X[:, :, action - 1] = TAU
    return X


# ---------------------------------------------------------------- sufficient statistics
class Stats:
    """For each node j, Gram matrix and count over rows where j was NOT intervened on."""

    def __init__(self, d):
        self.d = d
        self.G = np.zeros((d, d, d))   # G[j] = sum x x^T over rows usable for node j
        self.n = np.zeros(d)

    def copy(self):
        s = Stats(self.d)
        s.G, s.n = self.G.copy(), self.n.copy()
        return s

    def add(self, X, action):
        gram = X.T @ X
        for j in range(self.d):
            if action != j + 1:
                self.G[j] += gram
                self.n[j] += len(X)


def local_scores(space, G, n):
    """Log marginal likelihood of node j given parent set S, for all (j, S).
    G: (..., d, d, d) Gram stacks, n: (..., d). Returns (..., d, nS).
    x_j | x_S ~ N(w^T x_S, 1), w ~ N(0, SW2 I) integrated out (Woodbury)."""
    d = space.d
    batch = G.shape[:-3]
    out = np.zeros(batch + (d, space.nS))
    for j in range(d):
        Gj = G[..., j, :, :]
        yy = Gj[..., j, j]
        nj = n[..., j]
        base = -0.5 * nj * np.log(2 * np.pi)
        for k, S in enumerate(space.psets[j]):
            if len(S) == 0:
                out[..., j, k] = base - 0.5 * yy
                continue
            S = list(S)
            A = Gj[..., S, :][..., :, S]
            b = Gj[..., S, j]
            P = A + np.eye(len(S)) / SW2
            sol = np.linalg.solve(P, b[..., None])[..., 0]
            _, logdet = np.linalg.slogdet(np.eye(len(S)) + SW2 * A)
            out[..., j, k] = base - 0.5 * logdet - 0.5 * (yy - (b * sol).sum(-1))
    return out


def graph_loglik(space, ls):
    """ls (..., d, nS) -> (..., nG) log p(D | G)."""
    d = space.d
    tot = 0.0
    for j in range(d):
        tot = tot + ls[..., j, space.pidx[:, j]]
    return tot


# ---------------------------------------------------------------- beliefs
def normalize_log(lp):
    lp = lp - lp.max(axis=-1, keepdims=True)
    p = np.exp(lp)
    return p / p.sum(axis=-1, keepdims=True)


def kl_bits(q, p):
    m = q > 0
    return np.sum(np.where(m, q * (np.log(np.where(m, q, 1)) - np.log(np.where(m, p, 1))), 0), axis=-1) / LN2


def bounded_update(logq_prev, logL, R):
    """Closest belief to the Bayes update q_prev*L that lies within R bits of q_prev.
    min_q KL(q || q_prev L / Z)  s.t.  KL(q || q_prev) <= R  has solution
    q_beta ~ q_prev * L^beta with the largest beta in [0,1] meeting the bound
    (KL(q_beta || q_prev) is nondecreasing in beta). Vectorised over leading dims.
    Returns (log q_new, beta)."""
    logL = np.asarray(logL)
    logq_prev = np.asarray(logq_prev)
    logq_prev = logq_prev - np.log(np.exp(logq_prev - logq_prev.max(-1, keepdims=True)).sum(-1, keepdims=True)) - logq_prev.max(-1, keepdims=True)

    def post(beta):
        lp = logq_prev + beta[..., None] * logL
        lp = lp - lp.max(-1, keepdims=True)
        return lp - np.log(np.exp(lp).sum(-1, keepdims=True))

    one = np.ones(logL.shape[:-1])
    if not np.isfinite(R):
        return post(one), one
    def kl(lq):
        return np.sum(np.exp(lq) * (lq - logq_prev), axis=-1) / LN2

    full = post(one)
    ok = kl(full) <= R
    lo, hi = np.zeros_like(one), one.copy()
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        inside = kl(post(mid)) <= R
        lo = np.where(inside, mid, lo)
        hi = np.where(inside, hi, mid)
    beta = np.where(ok, 1.0, lo)
    return post(beta), beta


def claim_marginal(q, labels, k):
    """q (..., nG) -> (..., k) posterior over claim answers."""
    if k == q.shape[-1]:
        return q                       # full-graph claim: labels are the graph indices
    return np.stack([q[..., labels == v].sum(-1) for v in range(k)], axis=-1)


def entropy_bits(p):
    return -np.sum(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0), axis=-1)


# ---------------------------------------------------------------- design
def posterior_weights(space, st, g, rng, M):
    """Draw M weight matrices for graph g from the parameter posterior given stats st."""
    d = space.d
    Ws = np.zeros((M, d, d))
    for j in range(d):
        S = list(np.flatnonzero(space.adj[g, :, j]))
        if not S:
            continue
        A = st.G[j][np.ix_(S, S)]
        b = st.G[j][S, j]
        P = A + np.eye(len(S)) / SW2
        C = np.linalg.inv(P)
        mu = C @ b
        Ws[:, S, j] = rng.multivariate_normal(mu, C, size=M)
    return Ws


def expected_entropy(space, st, logq, action, labels, k, R, n, rng, M):
    """Monte Carlo estimate of E_y[ H(f | updated belief) ] for one action,
    using the learner's own (possibly bounded) update. Returns expected entropy in bits."""
    d = space.d
    q = np.exp(logq)
    gs = rng.choice(space.nG, size=M, p=q)
    Ws = np.zeros((M, d, d))
    for g in np.unique(gs):
        idx = np.flatnonzero(gs == g)
        Ws[idx] = posterior_weights(space, st, g, rng, len(idx))
    Y = simulate_many(Ws, action, n, rng)                      # (M, n, d)
    grams = np.einsum("mni,mnj->mij", Y, Y)                    # (M, d, d)
    mask = np.array([action != j + 1 for j in range(d)], dtype=float)
    Gnew = st.G[None] + mask[None, :, None, None] * grams[:, None]
    nnew = st.n[None] + mask[None] * n
    ll_new = graph_loglik(space, local_scores(space, Gnew, nnew))   # (M, nG)
    ll_old = graph_loglik(space, local_scores(space, st.G, st.n))   # (nG,)
    logL = ll_new - ll_old[None]
    logq_new, _ = bounded_update(np.broadcast_to(logq, logL.shape), logL, R)
    pf = claim_marginal(np.exp(logq_new), labels, k)
    return entropy_bits(pf).mean()


# ---------------------------------------------------------------- DODO
def dodo(data, d, alpha=0.001):
    """DODO inference (Gregorini et al. 2025) on round-robin data.
    data: dict action -> (n_a, d) array, with action 0 = observational.
    Detection: Welch t-test of X_v under do(X_u) vs observational, p < alpha -> candidate u->v.
    Pruning (our reading, Pa^(v) version): OLS of X_v on [1, X_u, X_S], S = candidate parents of v
    minus u, over all rows where v was not intervened on; drop u->v if the t-test on X_u's
    coefficient has p > alpha. Returns adjacency (d,d) bool."""
    obs = data[0]
    cand = np.zeros((d, d), dtype=bool)
    for u in range(d):
        Xi = data[u + 1]
        for v in range(d):
            if v == u:
                continue
            a, b = Xi[:, v], obs[:, v]
            if a.std() == 0 and b.std() == 0:
                p = 0.0 if a.mean() != b.mean() else 1.0
            else:
                p = stats.ttest_ind(a, b, equal_var=False).pvalue
            cand[u, v] = p < alpha
    out = cand.copy()
    for u, v in zip(*np.nonzero(cand)):
        S = [s for s in np.flatnonzero(cand[:, v]) if s != u]
        rows = np.vstack([data[a] for a in data if a != v + 1])
        Z = np.column_stack([np.ones(len(rows)), rows[:, [u] + S]])
        y = rows[:, v]
        dof = len(y) - Z.shape[1]
        if dof <= 0:
            continue
        coef, *_ = np.linalg.lstsq(Z, y, rcond=None)
        resid = y - Z @ coef
        s2 = resid @ resid / dof
        cov = s2 * np.linalg.pinv(Z.T @ Z)
        se = np.sqrt(max(cov[1, 1], 1e-300))
        p = 2 * stats.t.sf(abs(coef[1] / se), dof)
        if p > alpha:
            out[u, v] = False
    return out
