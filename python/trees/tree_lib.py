"""Classification tree, bagging, random forest, and Bernoulli gradient boosting.

The single tree is grown by Gini and pruned by misclassification cost-complexity,
the same two roles rpart gives to the Gini index and to cp. Bagging and the
random forest are vote shares of classification trees (a tree votes its majority
class). Boosting adds regression trees to the logit, with Newton leaf constants
on a without-replacement half-sample.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

_PY = Path(__file__).resolve().parents[1]
if str(_PY) not in sys.path:
    sys.path.insert(0, str(_PY))

from metrics import brier_score, brier_se, brier_se_defined, log_loss

__all__ = [
    "brier_score",
    "brier_se",
    "log_loss",
    "brier_se_defined",
    "as_churn_factor",
    "as_churn_numeric",
    "rpart",
    "prune",
    "rpart_probability",
    "randomForest",
    "importance",
    "vote_share_at",
    "oob_vote_share_path",
    "brier_along_oob",
    "gbm",
    "gbm_probability",
]


def _y01(series: pd.Series) -> np.ndarray:
    if str(series.dtype) == "object" or isinstance(series.dtype, pd.CategoricalDtype):
        return (series.astype(str) == "Yes").to_numpy(dtype=int)
    return series.to_numpy(dtype=int)


def as_churn_factor(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Churn"] = pd.Categorical(np.where(_y01(out["Churn"]) == 1, "Yes", "No"), categories=["No", "Yes"])
    return out


def as_churn_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Churn"] = _y01(out["Churn"]).astype(int)
    return out


class _Design:
    def __init__(self, frame: pd.DataFrame):
        self.cov_names = [c for c in frame.columns if c != "Churn"]
        self.specs: list[dict] = []
        for i, name in enumerate(self.cov_names):
            series = frame[name]
            if pd.api.types.is_numeric_dtype(series) and not isinstance(series.dtype, pd.CategoricalDtype):
                self.specs.append({"cov": i, "kind": "num", "name": name})
                continue
            if isinstance(series.dtype, pd.CategoricalDtype):
                levels = [str(v) for v in series.cat.categories]
            else:
                levels = sorted(set(series.astype(str)))
            if len(levels) <= 1:
                continue
            if len(levels) == 2:
                subsets = [(levels[1],)]
            else:
                rest = levels[1:]
                subsets = []
                for mask in range(1, 2 ** len(rest)):
                    subsets.append(tuple(rest[j] for j in range(len(rest)) if mask & (1 << j)))
            for subset in subsets:
                label = f"{name} in {{{', '.join(subset)}}}"
                self.specs.append(
                    {"cov": i, "kind": "in", "name": name, "subset": set(subset), "label": label}
                )

    def matrix(self, frame: pd.DataFrame, cov_index: np.ndarray | None = None):
        keep = []
        for spec in self.specs:
            if cov_index is not None and spec["cov"] not in cov_index:
                continue
            keep.append(spec)
        n = len(frame)
        if not keep:
            return np.zeros((n, 0)), [], []
        cols = []
        cov_of = []
        labels = []
        for spec in keep:
            raw = frame[self.cov_names[spec["cov"]]]
            if spec["kind"] == "num":
                cols.append(raw.to_numpy(dtype=float))
                labels.append(spec["name"])
            else:
                cols.append(raw.astype(str).isin(spec["subset"]).to_numpy(dtype=float))
                labels.append(spec["label"])
            cov_of.append(spec["cov"])
        return np.column_stack(cols), cov_of, labels


class ClassTree:
    """A Gini-grown classification tree with misclassification cost-complexity."""

    def __init__(self, sk_tree, labels, cov_of, n_total):
        t = sk_tree.tree_
        self.left = t.children_left.copy()
        self.right = t.children_right.copy()
        self.feature = t.feature.copy()
        self.threshold = t.threshold.copy()
        self.value = t.value[:, 0, :].astype(float).copy()
        self.n_node = t.n_node_samples.astype(float).copy()
        self.labels = list(labels)
        self.cov_of = list(cov_of)
        self.n_total = float(self.n_node[0])
        self.R1 = self._risk_leaf(0)
        self.cp_floor = 0.001

    def copy(self) -> "ClassTree":
        other = ClassTree.__new__(ClassTree)
        other.left = self.left.copy()
        other.right = self.right.copy()
        other.feature = self.feature.copy()
        other.threshold = self.threshold.copy()
        other.value = self.value.copy()
        other.n_node = self.n_node.copy()
        other.labels = self.labels
        other.cov_of = self.cov_of
        other.n_total = self.n_total
        other.R1 = self.R1
        other.cp_floor = self.cp_floor
        return other

    def _is_leaf(self, node: int) -> bool:
        return self.left[node] < 0

    def _risk_leaf(self, node: int) -> float:
        tot = self.value[node].sum()
        if tot <= 0 or self.n_total <= 0:
            return 0.0
        err = 1.0 - self.value[node].max() / tot
        return (self.n_node[node] / self.n_total) * err

    def _subtree(self, node: int) -> tuple[float, int]:
        if self._is_leaf(node):
            return self._risk_leaf(node), 1
        left_r, left_n = self._subtree(int(self.left[node]))
        right_r, right_n = self._subtree(int(self.right[node]))
        return left_r + right_r, left_n + right_n

    def _reachable_set(self) -> set[int]:
        seen = set()
        stack = [0]
        while stack:
            node = stack.pop()
            if node in seen or node < 0:
                continue
            seen.add(node)
            if not self._is_leaf(node):
                stack.append(int(self.left[node]))
                stack.append(int(self.right[node]))
        return seen

    def complexities(self) -> dict[int, float]:
        reachable = self._reachable_set()
        out = {}
        for node in reachable:
            if self._is_leaf(node):
                continue
            risk_leaf = self._risk_leaf(node)
            risk_sub, n_leaves = self._subtree(node)
            splits = n_leaves - 1
            if splits <= 0 or self.R1 <= 0:
                g = 0.0
            else:
                g = (risk_leaf - risk_sub) / (splits * self.R1)
            out[node] = float(g)
        return out

    def collapse(self, alpha: float) -> None:
        gmap = self.complexities()
        victims = [n for n, g in gmap.items() if g <= alpha + 1e-12]
        for node in victims:
            self.left[node] = -1
            self.right[node] = -1

    def prune_to(self, cp: float) -> "ClassTree":
        out = self.copy()
        while True:
            gmap = out.complexities()
            if not gmap:
                break
            alpha = min(gmap.values())
            if alpha > cp + 1e-12:
                break
            out.collapse(alpha)
        return out

    def n_leaves(self) -> int:
        return self._subtree(0)[1]

    def leaf_probability(self, x: np.ndarray) -> np.ndarray:
        node = np.zeros(len(x), dtype=int)
        active = np.ones(len(x), dtype=bool)
        # Walk until every row is in a leaf. Depth is small.
        for _ in range(len(self.left) + 1):
            if not active.any():
                break
            rows = np.flatnonzero(active)
            nodes = node[rows]
            leaves = np.array([self._is_leaf(int(n)) for n in nodes])
            active[rows[leaves]] = False
            go = rows[~leaves]
            if len(go) == 0:
                break
            feats = self.feature[node[go]]
            thr = self.threshold[node[go]]
            left_child = self.left[node[go]]
            right_child = self.right[node[go]]
            go_left = x[go, feats] <= thr
            node[go] = np.where(go_left, left_child, right_child)
        p = np.empty(len(x))
        for i, n in enumerate(node):
            tot = self.value[n].sum()
            p[i] = 0.0 if tot <= 0 else self.value[n, 1] / tot
        return p

    @property
    def root_var(self) -> str:
        if self._is_leaf(0):
            return "<leaf>"
        return self.labels[int(self.feature[0])].split(" in ")[0]

    def __str__(self) -> str:
        lines = [f"n={int(self.n_total)}"]

        def walk(node: int, depth: int) -> None:
            tot = self.value[node].sum()
            p = 0.0 if tot <= 0 else self.value[node, 1] / tot
            n_here = int(self.n_node[node])
            if self._is_leaf(node):
                lines.append(f"{'  ' * depth}<leaf> n={n_here} P(Yes)={p:.3f}")
                return
            label = self.labels[int(self.feature[node])]
            thr = self.threshold[node]
            if " in {" in label:
                rule = label
            else:
                rule = f"{label} <= {thr:.4g}"
            lines.append(f"{'  ' * depth}{rule}  n={n_here} P(Yes)={p:.3f}")
            walk(int(self.left[node]), depth + 1)
            walk(int(self.right[node]), depth + 1)

        walk(0, 0)
        return "\n".join(lines)


def _grow_class_tree(frame: pd.DataFrame, minsplit: int = 20, minbucket: int = 6) -> ClassTree:
    y = _y01(frame["Churn"])
    design = _Design(frame)
    x, cov_of, labels = design.matrix(frame)
    sk = DecisionTreeClassifier(
        criterion="gini",
        min_samples_split=minsplit,
        min_samples_leaf=minbucket,
        random_state=0,
    )
    sk.fit(x, y)
    return ClassTree(sk, labels, cov_of, n_total=len(frame))


def rpart(data: pd.DataFrame, cp: float = 0.001, xval: int = 0, minsplit: int = 20, minbucket: int | None = None):
    """Grow a classification tree and stop at the cost-complexity floor `cp`.

    `xval` is accepted so the call matches rpart.control(xval = 0): this
    function does not run an internal cross-validation.
    """
    del xval
    if minbucket is None:
        minbucket = max(1, minsplit // 3)
    tree = _grow_class_tree(data, minsplit=minsplit, minbucket=minbucket)
    tree.cp_floor = float(cp)
    return tree.prune_to(cp)


def prune(tree: ClassTree, cp: float) -> ClassTree:
    return tree.prune_to(cp)


def rpart_probability(fit: ClassTree, newdata: pd.DataFrame) -> np.ndarray:
    # The stored labels were built on the training design. Rebuild the same
    # columns from `newdata` by reusing the training tree's column rules:
    # numeric thresholds and "name in {levels}" indicators. The design is
    # reconstructed from the column labels and the new frame.
    x = _matrix_from_labels(newdata, fit.labels)
    return fit.leaf_probability(x)


def _matrix_from_labels(frame: pd.DataFrame, labels: list[str]) -> np.ndarray:
    cols = []
    for label in labels:
        if " in {" in label:
            name, rest = label.split(" in {", 1)
            subset = [p.strip() for p in rest[:-1].split(",")]
            cols.append(frame[name].astype(str).isin(subset).to_numpy(dtype=float))
        else:
            cols.append(frame[label].to_numpy(dtype=float))
    return np.column_stack(cols) if cols else np.zeros((len(frame), 0))


def cost_complexity_table(data: pd.DataFrame, cp_floor: float = 0.001) -> list[ClassTree]:
    """Nested subtrees from the cp floor down to the root, weakest link first."""
    full = _grow_class_tree(data)
    full.cp_floor = cp_floor
    current = full.prune_to(cp_floor)
    current.cp_floor = cp_floor
    trees = []
    cp = float(cp_floor)
    while True:
        snap = current.copy()
        snap.cp_floor = cp
        trees.append(snap)
        gmap = current.complexities()
        if not gmap:
            break
        alpha = min(gmap.values())
        current = current.copy()
        current.collapse(alpha)
        cp = float(alpha)
    return trees


class Forest:
    def __init__(self, design, trees, inbag, votes, gini, perm, cov_names, mtry):
        self.design = design
        self.trees = trees
        self.inbag = inbag
        self.votes = votes
        self.gini = gini
        self.perm = perm
        self.cov_names = cov_names
        self.mtry = int(mtry)
        self.ntree = len(trees)

    def vote_share(self, frame: pd.DataFrame, n_trees: int | None = None) -> np.ndarray:
        m = self.ntree if n_trees is None else int(n_trees)
        total = np.zeros(len(frame))
        for tree, cov_index in self.trees[:m]:
            x, _cov, _lab = self.design.matrix(frame, set(cov_index.tolist()))
            total += tree.predict(x) == 1
        return total / m


def randomForest(
    data: pd.DataFrame,
    ntree: int = 500,
    mtry: int | None = None,
    replace: bool = True,
    sampsize: int | None = None,
    keep_inbag: bool = True,
    importance: bool = False,
    seed: int = 0,
    nodesize: int = 1,
):
    del replace, keep_inbag
    y = _y01(data["Churn"])
    design = _Design(data)
    q = len(design.cov_names)
    if mtry is None:
        mtry = max(1, int(np.floor(np.sqrt(q))))
    mtry = int(mtry)
    n = len(data)
    if sampsize is None:
        sampsize = n
    rng = np.random.default_rng(int(seed))
    trees = []
    inbag = np.zeros((n, ntree), dtype=np.int16)
    votes = np.zeros((n, ntree), dtype=np.int8)
    gini = np.zeros(q)
    perm = np.zeros((ntree, q)) if importance else None
    cov_ids = np.arange(q)
    for b in range(int(ntree)):
        boot = rng.choice(n, size=int(sampsize), replace=True)
        inbag[:, b] = np.bincount(boot, minlength=n)
        chosen = np.sort(rng.choice(cov_ids, size=mtry, replace=False))
        x_all, cov_of, _labels = design.matrix(data, set(chosen.tolist()))
        tree = DecisionTreeClassifier(
            criterion="gini",
            min_samples_leaf=int(nodesize),
            min_samples_split=2,
            random_state=int(rng.integers(0, 2**31 - 1)),
        )
        tree.fit(x_all[boot], y[boot])
        votes[:, b] = tree.predict(x_all).astype(np.int8)
        imp = tree.tree_.compute_feature_importances(normalize=False)
        for k, cov in enumerate(cov_of):
            gini[cov] += imp[k]
        if importance:
            oob = np.flatnonzero(inbag[:, b] == 0)
            if len(oob) > 0:
                base = votes[oob, b]
                y_oob = y[oob]
                x_oob = x_all[oob]
                err0 = np.mean(base != y_oob)
                offered = sorted(set(cov_of))
                for cov in offered:
                    cols = [k for k, c in enumerate(cov_of) if c == cov]
                    perm_idx = rng.permutation(len(oob))
                    xp = x_oob.copy()
                    xp[:, cols] = x_oob[perm_idx][:, cols]
                    err1 = np.mean(tree.predict(xp) != y_oob)
                    perm[b, cov] = err1 - err0
        trees.append((tree, chosen))
        if (b + 1) % 100 == 0:
            print(f"  trees {b + 1}/{ntree}", flush=True)
    gini = gini / float(ntree)
    return Forest(design, trees, inbag, votes, gini, perm, design.cov_names, mtry)


def importance(fit: Forest, scale: bool = False) -> pd.DataFrame:
    out = pd.DataFrame({"MeanDecreaseGini": fit.gini}, index=fit.cov_names)
    if fit.perm is not None:
        inc = fit.perm.mean(axis=0)
        if scale:
            sd = fit.perm.std(axis=0, ddof=1)
            sd[sd == 0] = 1
            inc = inc / sd
        out["MeanDecreaseAccuracy"] = inc
    return out


def vote_share_at(fit: Forest, newdata: pd.DataFrame, n_trees: int) -> np.ndarray:
    return fit.vote_share(newdata, n_trees)


def oob_vote_share_path(fit: Forest, data: pd.DataFrame | None = None) -> np.ndarray:
    del data
    yes = fit.votes == 1
    oob = fit.inbag == 0
    c_yes = np.cumsum(yes & oob, axis=1)
    c_n = np.cumsum(oob, axis=1)
    p = np.full(c_yes.shape, np.nan, dtype=float)
    ok = c_n > 0
    p[ok] = c_yes[ok] / c_n[ok]
    return p


def brier_along_oob(p_mat: np.ndarray, y) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    out = np.empty(p_mat.shape[1])
    for m in range(p_mat.shape[1]):
        ok = ~np.isnan(p_mat[:, m])
        out[m] = np.mean((p_mat[ok, m] - y[ok]) ** 2)
    return out


def _sigmoid(t):
    t = np.asarray(t, dtype=float)
    out = np.empty(t.shape, dtype=float)
    pos = t >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-t[pos]))
    exp_t = np.exp(t[~pos])
    out[~pos] = exp_t / (1.0 + exp_t)
    return out


class BoostFit:
    def __init__(self, design, trees, init_f, shrinkage):
        self.design = design
        self.trees = trees
        self.init_f = float(init_f)
        self.shrinkage = float(shrinkage)
        self.n_trees = len(trees)

    def decision(self, frame: pd.DataFrame, n_trees: int) -> np.ndarray:
        x, _cov, _lab = self.design.matrix(frame)
        f = np.full(len(frame), self.init_f)
        m = min(int(n_trees), len(self.trees))
        for tree, rho in self.trees[:m]:
            leaves = tree.apply(x)
            f += self.shrinkage * rho[leaves]
        return f

    def predict(self, frame: pd.DataFrame, n_trees: int) -> np.ndarray:
        return _sigmoid(self.decision(frame, n_trees))


def gbm(
    data: pd.DataFrame,
    n_trees: int = 1000,
    interaction_depth: int = 1,
    shrinkage: float = 0.1,
    bag_fraction: float = 0.5,
    n_minobsinnode: int = 10,
    seed: int = 0,
    m_grid: list[int] | None = None,
    monitor: pd.DataFrame | None = None,
):
    """Bernoulli gradient boosting.

    If `monitor` is given, `predict` on that frame is stored at every M in
    `m_grid` under the returned object's `monitor_p` matrix.
    """
    y = _y01(data["Churn"]).astype(float)
    design = _Design(data)
    x, _cov, _lab = design.matrix(data)
    n = len(data)
    p0 = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
    f = np.full(n, np.log(p0 / (1 - p0)))
    rng = np.random.default_rng(int(seed))
    trees = []
    x_mon = None
    f_mon = None
    if monitor is not None:
        x_mon, _, _ = design.matrix(monitor)
        f_mon = np.full(len(monitor), f[0])
    grid = set(m_grid or [])
    stored = {}
    sub_n = int(np.floor(bag_fraction * n))
    for m in range(1, int(n_trees) + 1):
        p = _sigmoid(f)
        z = y - p
        take = rng.choice(n, size=sub_n, replace=False)
        tree = DecisionTreeRegressor(
            criterion="squared_error",
            max_depth=int(interaction_depth),
            min_samples_leaf=int(n_minobsinnode),
            random_state=int(rng.integers(0, 2**31 - 1)),
        )
        tree.fit(x[take], z[take])
        leaves_sub = tree.apply(x[take])
        rho_map = {}
        p_sub = p[take]
        z_sub = z[take]
        for leaf in np.unique(leaves_sub):
            mask = leaves_sub == leaf
            denom = np.sum(p_sub[mask] * (1 - p_sub[mask]))
            rho_map[int(leaf)] = 0.0 if denom <= 1e-12 else float(np.sum(z_sub[mask]) / denom)
        node_count = tree.tree_.node_count
        rho = np.zeros(node_count)
        for leaf, value in rho_map.items():
            rho[leaf] = value
        leaves = tree.apply(x)
        f += shrinkage * rho[leaves]
        trees.append((tree, rho))
        if x_mon is not None:
            f_mon = f_mon + shrinkage * rho[tree.apply(x_mon)]
        if m in grid:
            stored[m] = _sigmoid(f_mon.copy())
        if m % 250 == 0:
            print(f"  boosting trees {m}/{n_trees}", flush=True)
    fit = BoostFit(design, trees, f[0] * 0 + np.log(p0 / (1 - p0)), shrinkage)
    # init_f was stored; BoostFit.decision starts from init and replays trees.
    # The loop above already used that init. Replaying is consistent.
    fit.monitor_p = stored
    return fit


def gbm_probability(fit: BoostFit, newdata: pd.DataFrame, n_trees: int) -> np.ndarray:
    return fit.predict(newdata, n_trees)
