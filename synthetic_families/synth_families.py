"""Simulation families of the HiGKT study, re-implemented from its text (HiGKT main.tex, Sec. sim_setup).

The HiGKT generator code was not available; parameters that the text does not state are fixed here and
documented in PREREG.md. Per seed: 35 tasks (27 signal, 2 parity, 6 null); 5 seeds give 175 tasks,
with the same per-family task counts as HiGKT (Linear 15, Three-class 10, Many-class 10, Heteroscale 10,
Redundant 15, Block signal 10, Correlated blocks 10, Complementary 10, Proxy 10, XOR 15,
Dense multi-factor 10, Many-weak 5, Sonar-like 5, Parity 10, Null 30).

Every task returns X (n x p, columns randomly permuted), y, and per column:
  kind  : 'rel' (relevant), 'corr' (irrelevant but dependent on a relevant feature / factor), 'noise' (independent)
  group : relevant-group id (>=0) for relevant columns, -1 otherwise
"""
import numpy as np
from sklearn.datasets import make_classification


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _bern(rng, prob):
    return (rng.rand(len(prob)) < prob).astype(int)


def _flip(rng, y, rate):
    m = rng.rand(len(y)) < rate
    y = y.copy()
    y[m] = 1 - y[m]
    return y


def _noise(rng, n, k):
    return rng.randn(n, k)


def _mc(rng, n, p, inf, red=0, classes=2, sep=1.0, clusters=2):
    X, y = make_classification(n_samples=n, n_features=p, n_informative=inf, n_redundant=red, n_repeated=0,
                               n_classes=classes, n_clusters_per_class=clusters, class_sep=sep, flip_y=0.0,
                               shuffle=False, random_state=rng.randint(2**31 - 1))
    r = inf + red
    kind = np.array(["rel"] * r + ["noise"] * (p - r))
    group = np.r_[np.arange(r), -np.ones(p - r, int)]
    return X, y, kind, group


# ----------------------------------------------------------------- families
def linear(rng, p, n=600):
    return _mc(rng, n, p, 5)


def three_class(rng, p, n=600):
    return _mc(rng, n, p, 5, classes=3, clusters=1)


def many_weak(rng, p=100, n=400):
    return _mc(rng, n, p, 20, sep=0.5)


def sonar_like(rng, p=60, n=200):
    return _mc(rng, n, p, 15, sep=0.5)


def redundant(rng, p, n=600):
    # three informative features and three linear combinations of them; all six relevant
    return _mc(rng, n, p, 3, red=3)


def heteroscale(rng, p, n=600):
    z = np.c_[rng.lognormal(0, 1, n), rng.exponential(1, n), rng.binomial(1, 0.5, n),
              rng.randint(0, 3, n), rng.randn(n)]
    zs = (z - z.mean(0)) / z.std(0)
    y = _bern(rng, _sigmoid(zs.sum(1)))
    X = np.c_[z, _noise(rng, n, p - 5)]
    return X, y, np.array(["rel"] * 5 + ["noise"] * (p - 5)), np.r_[np.arange(5), -np.ones(p - 5, int)]


def xor(rng, p, n=600):
    X = _noise(rng, n, p)
    y = _flip(rng, (X[:, 0] * X[:, 1] > 0).astype(int), 0.10)
    return X, y, np.array(["rel"] * 2 + ["noise"] * (p - 2)), np.r_[0, 1, -np.ones(p - 2, int)]


def parity(rng, p, n=600):
    X = _noise(rng, n, p)
    y = (X[:, 0] * X[:, 1] * X[:, 2] > 0).astype(int)
    return X, y, np.array(["rel"] * 3 + ["noise"] * (p - 3)), np.r_[0, 1, 2, -np.ones(p - 3, int)]


def _factor_copies(rng, F, copies, scale=0.5):
    n, nf = F.shape
    X = np.repeat(F, copies, axis=1) + scale * rng.randn(n, nf * copies)
    fac = np.repeat(np.arange(nf), copies)
    return X, fac


def block_signal(rng, p, n=600, n_fac=6, copies=5):
    F = rng.randn(n, n_fac)
    Xf, fac = _factor_copies(rng, F, copies)
    y = _bern(rng, _sigmoid(1.5 * (F[:, 0] + F[:, 1])))
    X = np.c_[Xf, _noise(rng, n, p - Xf.shape[1])]
    kind = np.array(["rel" if f < 2 else "corr" for f in fac] + ["noise"] * (p - Xf.shape[1]))
    group = np.r_[np.where(fac < 2, fac, -1), -np.ones(p - Xf.shape[1], int)]
    return X, y, kind, group


def many_class(rng, p, n=600, n_fac=8, copies=3, classes=4):
    F = rng.randn(n, n_fac)
    Xf, fac = _factor_copies(rng, F, copies)
    s = F[:, 0] + F[:, 1] + F[:, 2] + 0.3 * rng.randn(n)
    y = np.digitize(s, np.quantile(s, np.linspace(0, 1, classes + 1)[1:-1]))
    X = np.c_[Xf, _noise(rng, n, p - Xf.shape[1])]
    kind = np.array(["rel" if f < 3 else "corr" for f in fac] + ["noise"] * (p - Xf.shape[1]))
    group = np.r_[np.where(fac < 3, fac, -1), -np.ones(p - Xf.shape[1], int)]
    return X, y, kind, group


def correlated_blocks(rng, n, p=40):
    # four blocks of ten, within-block correlation 0.64 = 0.8^2; y depends on one member of each block
    Z = rng.randn(n, 4)
    X = 0.8 * np.repeat(Z, 10, axis=1) + 0.6 * rng.randn(n, 40)
    rel = np.arange(0, 40, 10)
    y = _bern(rng, _sigmoid(1.0 * X[:, rel].sum(1)))
    kind = np.array(["corr"] * 40); kind[rel] = "rel"
    group = -np.ones(40, int); group[rel] = np.arange(4)
    return X, y, kind, group


def dense_multifactor(rng, n_fac, n=600, ind=8, rho=0.35):
    C = np.full((n_fac, n_fac), rho); np.fill_diagonal(C, 1.0)
    F = rng.randn(n, n_fac) @ np.linalg.cholesky(C).T
    lam = rng.uniform(0.5, 0.9, n_fac * ind)
    fac = np.repeat(np.arange(n_fac), ind)
    X = F[:, fac] * lam + np.sqrt(1 - lam ** 2) * rng.randn(n, n_fac * ind)
    y = _bern(rng, _sigmoid(1.5 * (F[:, 0] + F[:, 1])))
    kind = np.array(["rel" if f < 2 else "corr" for f in fac])
    group = np.where(fac < 2, fac, -1)
    return X, y, kind, group


def complementary(rng, p, n=600):
    x1 = rng.randn(n)
    x2 = 0.8 * x1 + 0.6 * rng.randn(n)
    d = (x1 - x2) / np.std(x1 - x2)
    y = _bern(rng, _sigmoid(4.0 * d))
    X = np.c_[x1, x2, _noise(rng, n, p - 2)]
    return X, y, np.array(["rel"] * 2 + ["noise"] * (p - 2)), np.r_[0, 1, -np.ones(p - 2, int)]


def proxy(rng, p, n=600):
    W = rng.randn(n)
    P = W[:, None] + 0.5 * rng.randn(n, 5)
    y = _bern(rng, _sigmoid(2.0 * W))
    X = np.c_[W, P, _noise(rng, n, p - 6)]
    kind = np.array(["rel"] + ["corr"] * 5 + ["noise"] * (p - 6))
    return X, y, kind, np.r_[0, -np.ones(p - 1, int)]


def null(rng, p, n):
    return _noise(rng, n, p), rng.randint(0, 2, n), np.array(["noise"] * p), -np.ones(p, int)


# ----------------------------------------------------------------- task list
def task_specs():
    """(family, function, kwargs) for one seed: 35 tasks."""
    T = []
    T += [("Linear", linear, dict(p=p)) for p in (10, 50, 200)]
    T += [("Three-class", three_class, dict(p=p)) for p in (20, 100)]
    T += [("Many-class", many_class, dict(p=p)) for p in (24, 60)]
    T += [("Heteroscale", heteroscale, dict(p=p)) for p in (20, 100)]
    T += [("Redundant", redundant, dict(p=p)) for p in (10, 50, 200)]
    T += [("Block signal", block_signal, dict(p=p)) for p in (30, 100)]
    T += [("Correlated blocks", correlated_blocks, dict(n=n)) for n in (300, 600)]
    T += [("Complementary", complementary, dict(p=p)) for p in (10, 50)]
    T += [("Proxy", proxy, dict(p=p)) for p in (10, 50)]
    T += [("XOR", xor, dict(p=p)) for p in (10, 50, 200)]
    T += [("Dense multi-factor", dense_multifactor, dict(n_fac=k)) for k in (6, 12)]
    T += [("Many-weak", many_weak, {})]
    T += [("Sonar-like", sonar_like, {})]
    T += [("Parity", parity, dict(p=p)) for p in (10, 50)]
    T += [("Null", null, dict(p=p, n=n)) for p in (10, 50, 200) for n in (200, 600)]
    assert len(T) == 35
    return T


def make_task(seed, idx):
    fam, fn, kw = task_specs()[idx]
    rng = np.random.RandomState(1000 * seed + idx)
    X, y, kind, group = fn(rng, **kw)
    perm = rng.permutation(X.shape[1])
    return dict(family=fam, seed=seed, idx=idx, X=X[:, perm], y=np.asarray(y).astype(int),
                kind=kind[perm], group=group[perm], params=kw)
