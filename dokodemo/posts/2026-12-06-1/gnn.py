"""Figures and numerical checks for graph neural networks
(C. M. Bishop and H. Bishop, Deep Learning: Foundations and Concepts, 2024, chapter 13).

usage: python gnn.py   (writes the PNG figures next to this file and prints the checks)
"""
import pathlib
from collections import deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

OUT = pathlib.Path(__file__).parent
BLUE, GREEN, ORANGE, RED = "#2563eb", "#059669", "#d97706", "#dc2626"
LIGHT, PALE_RED, GRAY = "#dbeafe", "#fecaca", "#d1d5db"
plt.rcParams.update({"font.size": 10, "mathtext.fontset": "cm"})


# ---------------------------------------------------------------- helpers
def draw_graph(ax, pos, edges, labels=None, fill=None, ring=None, ecolor=None, ewidth=None,
               r=0.17, directed=False, fontsize=10, textcolor=None, estyle=None, nalpha=None):
    """Draw nodes as circles and edges as lines (or arrows). All dicts are keyed by node or edge."""
    fill, ring, ecolor, ewidth = fill or {}, ring or {}, ecolor or {}, ewidth or {}
    labels = labels if labels is not None else {k: k for k in pos}
    textcolor, estyle, nalpha = textcolor or {}, estyle or {}, nalpha or {}
    for a, b in edges:
        c = ecolor.get((a, b), ecolor.get((b, a), "0.35"))
        w = ewidth.get((a, b), ewidth.get((b, a), 1.4))
        ls = estyle.get((a, b), estyle.get((b, a), "-"))
        pa, pb = np.array(pos[a], float), np.array(pos[b], float)
        if directed:
            u = (pb - pa) / np.linalg.norm(pb - pa)
            rad = 0.25 if (b, a) in edges else 0.0
            ax.add_patch(FancyArrowPatch(pa + r * u, pb - r * u, arrowstyle="-|>", mutation_scale=12,
                                         color=c, lw=w, connectionstyle=f"arc3,rad={rad}", zorder=2))
        else:
            ax.plot(*zip(pa, pb), color=c, lw=w, ls=ls, zorder=1, solid_capstyle="round")
    for k, (x, y) in pos.items():
        ax.add_patch(Circle((x, y), r, fc=fill.get(k, LIGHT), ec=ring.get(k, BLUE), lw=1.2, zorder=3,
                            alpha=nalpha.get(k, 1.0)))
        ax.text(x, y, labels.get(k, ""), ha="center", va="center", fontsize=fontsize,
                color=textcolor.get(k, "black"), zorder=4)
    xs, ys = np.array(list(pos.values())).T
    ax.set_xlim(xs.min() - 0.5, xs.max() + 0.5)
    ax.set_ylim(ys.min() - 0.5, ys.max() + 0.5)
    ax.set_aspect("equal")
    ax.axis("off")


def hops(adj, src):
    """Breadth-first search: number of edges from src to every node."""
    d = {src: 0}
    q = deque([src])
    while q:
        n = q.popleft()
        for m in adj[n]:
            if m not in d:
                d[m] = d[n] + 1
                q.append(m)
    return d


def matrix_panel(ax, M, names, title):
    ax.imshow(M, cmap=ListedColormap(["#f3f4f6", BLUE]), vmin=0, vmax=1)
    n = len(names)
    ax.set_xticks(range(n), names)
    ax.set_yticks(range(n), names)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, int(M[i, j]), ha="center", va="center",
                    color="white" if M[i, j] else "0.5", fontsize=9)
    ax.set_title(title, y=-0.16)
    for s in ax.spines.values():
        s.set_visible(False)


# ---------------------------------------------------------------- data shared by figures and checks
FIG2_NAMES = "ABCDE"
FIG2_EDGES = [("A", "C"), ("B", "C"), ("C", "D"), ("C", "E"), ("D", "E")]
FIG2_PI = [2, 4, 0, 3, 1]            # new order (C, E, A, D, B): row n of PX is x_pi(n)
FIG2_POS = {"A": (-0.9, 0.8), "B": (-1.2, -0.4), "C": (0, 0), "D": (0.9, 0.9), "E": (1.1, -0.5)}
X_DEMO = np.array([1.0, 2.0, 0.0, 3.0, 1.0])    # one scalar feature for A..E in the worked example


def value_label(ax, k, val, color):
    """Write a node value above the node (to the right for E, whose top is crossed by an edge)."""
    px, py = FIG2_POS[k]
    if k == "E":
        ax.text(px + 0.3, py, f"{val:g}", ha="left", va="center", color=color, fontsize=12, fontweight="bold")
    else:
        ax.text(px, py + 0.3, f"{val:g}", ha="center", va="bottom", color=color, fontsize=12, fontweight="bold")


def demo_layer(x, A):
    """One layer of (13.16) with scalars: h = ReLU(1.0 * x + 0.5 * z - 1), z = A x (sum aggregation)."""
    return np.maximum(1.0 * x + 0.5 * (A @ x) - 1.0, 0.0)

A_13_42 = np.array([[0, 1, 1, 0, 1],
                    [1, 0, 1, 1, 1],
                    [1, 1, 0, 1, 0],
                    [0, 1, 1, 0, 0],
                    [1, 1, 0, 0, 0]])


def adjacency(names, edges):
    idx = {k: i for i, k in enumerate(names)}
    A = np.zeros((len(names), len(names)), int)
    for a, b in edges:
        A[idx[a], idx[b]] = A[idx[b], idx[a]] = 1
    return A


# ---------------------------------------------------------------- figures
def fig_examples():
    fig, ax = plt.subplots(1, 3, figsize=(8.8, 3.3))

    # (a) acetic acid CH3COOH: node = atom type, edge = bond type
    pos = {"C1": (0, 0), "C2": (1, 0), "O1": (1.5, 0.87), "O2": (1.5, -0.87), "Hx": (2.5, -0.87),
           "H1": (-1, 0), "H2": (-0.5, 0.87), "H3": (-0.5, -0.87)}
    fill = {k: ("#4b5563" if k[0] == "C" else "#fca5a5" if k[0] == "O" else "white") for k in pos}
    ring = {k: "0.3" for k in pos}
    single = [("C1", "C2"), ("C2", "O2"), ("O2", "Hx"), ("C1", "H1"), ("C1", "H2"), ("C1", "H3")]
    draw_graph(ax[0], pos, single, labels={k: k[0] for k in pos}, fill=fill, ring=ring, r=0.2,
               textcolor={"C1": "white", "C2": "white"})
    p, q = np.array(pos["C2"]), np.array(pos["O1"])
    nrm = np.array([-(q - p)[1], (q - p)[0]]) / np.linalg.norm(q - p) * 0.06
    for s in (1, -1):
        ax[0].plot(*zip(p + s * nrm, q + s * nrm), color="0.35", lw=1.4, zorder=1)
    ax[0].set_title("(a) molecule\natom and bond types", fontsize=10)

    # (b) rail network: undirected edges carrying a continuous value
    pos = {"Seoul": (0, 1.6), "Gangneung": (2.3, 1.6), "Daejeon": (0.4, 0.2),
           "Daegu": (1.8, -0.4), "Busan": (2.5, -1.4), "Gwangju": (-0.6, -1.2)}
    edges = [("Seoul", "Daejeon"), ("Seoul", "Gangneung"), ("Daejeon", "Daegu"),
             ("Daegu", "Busan"), ("Daejeon", "Gwangju")]
    minutes = {("Seoul", "Daejeon"): 60, ("Seoul", "Gangneung"): 110, ("Daejeon", "Daegu"): 50,
               ("Daegu", "Busan"): 50, ("Daejeon", "Gwangju"): 70}
    draw_graph(ax[1], pos, edges, labels={k: "" for k in pos}, ecolor={e: GREEN for e in edges},
               ewidth={e: 2 for e in edges}, r=0.12)
    side = {"Seoul": (-0.2, 0, "right"), "Daejeon": (-0.2, 0, "right"), "Daegu": (0.2, 0, "left")}
    for k, (x, y) in pos.items():
        dx, dy, ha = side.get(k, (0, -0.22, "center"))
        ax[1].text(x + dx, y + dy, k, ha=ha, va="center" if k in side else "top", fontsize=9)
    for (a, b), t in minutes.items():
        (xa, ya), (xb, yb) = pos[a], pos[b]
        ax[1].text((xa + xb) / 2, (ya + yb) / 2, f"{t}", fontsize=9.5, color=GREEN, ha="center",
                   va="center", bbox=dict(fc="white", ec="none", pad=0.5), zorder=5)
    ax[1].set_ylim(-2.0, 2.1)
    ax[1].set_title("(b) rail network\ntravel time (min)", fontsize=10)

    # (c) web pages: directed edges (hyperlinks)
    pos = {"P1": (0, 1), "P2": (1.6, 1.2), "P3": (0.8, 0), "P4": (-0.2, -1.1), "P5": (1.6, -0.9)}
    edges = [("P1", "P2"), ("P2", "P3"), ("P3", "P1"), ("P1", "P4"), ("P4", "P5"), ("P5", "P4"),
             ("P2", "P5")]
    draw_graph(ax[2], pos, edges, directed=True, ecolor={e: RED for e in edges}, r=0.22, fontsize=9)
    ax[2].set_title("(c) web pages\ndirected hyperlinks", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "examples.png", dpi=160)
    plt.close(fig)


def fig_adjacency():
    A = adjacency(FIG2_NAMES, FIG2_EDGES)
    P = np.eye(5, dtype=int)[FIG2_PI]
    At = P @ A @ P.T
    fig = plt.figure(figsize=(8.4, 3.1))
    ax0 = fig.add_axes([0.0, 0.05, 0.3, 0.85])
    draw_graph(ax0, FIG2_POS, FIG2_EDGES, r=0.2)
    ax0.set_title("(a) graph", y=-0.12)
    matrix_panel(fig.add_axes([0.36, 0.14, 0.27, 0.74]), A, list(FIG2_NAMES), "(b) A, B, C, D, E")
    matrix_panel(fig.add_axes([0.70, 0.14, 0.27, 0.74]), At,
                 [FIG2_NAMES[i] for i in FIG2_PI], r"(c) C, E, A, D, B ($PAP^{\top}$)")
    fig.savefig(OUT / "adjacency.png", dpi=160)
    plt.close(fig)


def fig_exercise():
    A = A_13_42
    ang = np.pi / 2 - 2 * np.pi * np.arange(5) / 5
    pos = {str(i + 1): (np.cos(t), np.sin(t)) for i, t in enumerate(ang)}
    edges = [(str(i + 1), str(j + 1)) for i in range(5) for j in range(i + 1, 5) if A[i, j]]
    deg = np.diag(A @ A)
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    draw_graph(ax, pos, edges, r=0.17)
    for i, (k, (x, y)) in enumerate(pos.items()):
        ha = "left" if x > 0.3 else "right" if x < -0.3 else "center"
        ax.text(x + 0.25 * np.sign(round(x, 1)), y + (0.32 if abs(x) < 0.3 else -0.3 if y < 0 else 0.0),
                rf"$(A^2)_{{{k}{k}}}={deg[i]}$", ha=ha, va="center", fontsize=9, color=ORANGE)
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-1.5, 1.5)
    fig.tight_layout()
    fig.savefig(OUT / "exercise_13_3.png", dpi=160)
    plt.close(fig)


def fig_cnn_filter():
    fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.3), gridspec_kw={"width_ratios": [1.5, 1]})
    a = ax[0]
    for i in range(5):
        for j in range(5):
            inside = 1 <= i <= 3 and 1 <= j <= 3
            fc = PALE_RED if (i, j) == (2, 2) else LIGHT if inside else "#fef9c3"
            a.add_patch(Rectangle((j, 4 - i), 1, 1, fc=fc, ec="0.4", lw=0.8))
            if inside:
                k = 3 * (i - 1) + (j - 1) + 1
                a.text(j + 0.5, 4.5 - i, rf"$w_{k}$", ha="center", va="center", fontsize=10)
    a.add_patch(Rectangle((1, 1), 3, 3, fc="none", ec=BLUE, lw=2))
    a.add_patch(Rectangle((7, 2), 1, 1, fc=PALE_RED, ec="0.4", lw=0.8))
    a.text(7.5, 2.5, "$i$", ha="center", va="center")
    for (x, y) in [(4, 4), (4, 1)]:
        a.plot([x, 7], [y, 3 if y == 4 else 2], color="0.5", lw=0.8)
    a.text(2.5, -0.5, "layer $l$", ha="center")
    a.text(7.5, -0.5, "layer $l+1$", ha="center")
    a.set_xlim(-0.3, 8.5)
    a.set_ylim(-1, 5.3)
    a.set_aspect("equal")
    a.axis("off")
    a.set_title("(a) 3×3 filter: 9 weights", fontsize=10.5)

    b = ax[1]
    ang = np.arange(8) * np.pi / 4
    pos = {"i": (0, 0)} | {f"n{k}": (np.cos(t), np.sin(t)) for k, t in enumerate(ang)}
    draw_graph(b, pos, [], labels={"i": "$i$"}, fill={"i": PALE_RED}, ring={"i": RED}, r=0.18)
    for k in range(8):
        p = np.array(pos[f"n{k}"])
        u = -p / np.linalg.norm(p)
        b.add_patch(FancyArrowPatch(p + 0.2 * u, -0.2 * u, arrowstyle="-|>", mutation_scale=11,
                                    color=BLUE, lw=1.3))
    b.text(0.3, -0.62, r"$w_{\rm neigh}$", color=BLUE, fontsize=10, ha="left")
    th = np.deg2rad(22.5)                                    # self-loop between two neighbour arrows
    c0, rho = 0.33 * np.array([np.cos(th), np.sin(th)]), 0.13
    t = th + np.deg2rad(np.linspace(235, 485, 60))
    loop = c0 + rho * np.c_[np.cos(t), np.sin(t)]
    b.plot(*loop[:-3].T, color=RED, lw=1.2)
    b.add_patch(FancyArrowPatch(loop[-4], loop[-1], arrowstyle="-|>", mutation_scale=9, color=RED, lw=1.2))
    b.text(0.55, 0.42, r"$w_{\rm self}$", color=RED, ha="left", fontsize=10)
    b.set_title("(b) graph view: 2 weights", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUT / "cnn_filter.png", dpi=160)
    plt.close(fig)


def receptive_graph():
    rng = np.random.default_rng(3)
    pos = {(i, j): (j + 0.25 * rng.uniform(-1, 1), i + 0.25 * rng.uniform(-1, 1))
           for i in range(4) for j in range(5)}
    edges = []
    for (i, j) in pos:
        for (di, dj) in [(0, 1), (1, 0)]:
            if (i + di, j + dj) in pos:
                edges.append(((i, j), (i + di, j + dj)))
    drop = {((1, 1), (1, 2)), ((2, 2), (2, 3)), ((0, 3), (1, 3)), ((2, 0), (3, 0)), ((1, 3), (1, 4))}
    edges = [e for e in edges if e not in drop] + [((0, 0), (1, 1)), ((2, 3), (3, 4))]
    return pos, edges


def fig_receptive_field():
    pos, edges = receptive_graph()
    adj = {k: [] for k in pos}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    target = (1, 1)
    d = hops(adj, target)
    fig, ax = plt.subplots(1, 3, figsize=(8.4, 2.6))
    for L, a in zip((1, 2, 3), ax):
        inside = {k for k in pos if d[k] <= L}
        fill = {k: (RED if k == target else PALE_RED if k in inside else LIGHT) for k in pos}
        ring = {k: (RED if k in inside else BLUE) for k in pos}
        draw_graph(a, pos, edges, labels={}, fill=fill, ring=ring, r=0.16)
        a.set_title(f"{L} layer{'s' if L > 1 else ''}: {len(inside)} of {len(pos)} nodes", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUT / "receptive_field.png", dpi=160)
    plt.close(fig)


def fig_general_update():
    pos = {"n": (0, 0), "m": (1.0, -0.7), "a": (-1.0, 0.7), "b": (-1.0, -0.7), "c": (1.0, 0.7),
           "d": (-2.0, 0.0)}
    edges = [("n", "m"), ("n", "a"), ("n", "b"), ("n", "c"), ("c", "m"), ("a", "b"), ("a", "d"),
             ("b", "d")]
    fig, ax = plt.subplots(1, 3, figsize=(8.4, 2.3))
    grey = {k: "#e5e7eb" for k in pos}
    grey_ring = {k: "#9ca3af" for k in pos}
    lab = {"n": "$n$", "m": "$m$"}

    def gbox(a, color):
        a.add_patch(Rectangle((1.55, 1.05), 0.5, 0.4, fc=color, ec="0.3"))
        a.text(1.8, 1.25, r"$\mathbf{g}$", ha="center", va="center")

    # (a) edge update
    fill = grey | {"n": LIGHT, "m": LIGHT}
    ring = grey_ring | {"n": BLUE, "m": BLUE}
    draw_graph(ax[0], pos, edges, labels=lab, fill=fill, ring=ring, ecolor={("n", "m"): RED},
               ewidth={("n", "m"): 3})
    ax[0].text(0.6, -0.25, r"$\mathbf{e}_{nm}$", color=RED)
    gbox(ax[0], LIGHT)
    ax[0].set_title("(a) edge update (13.32)", fontsize=10.5, y=-0.14)
    # (b) node update
    inc = [e for e in edges if "n" in e]
    fill = grey | {"n": PALE_RED}
    ring = grey_ring | {"n": RED}
    draw_graph(ax[1], pos, edges, labels=lab, fill=fill, ring=ring, ecolor={e: BLUE for e in inc},
               ewidth={e: 2.5 for e in inc})
    gbox(ax[1], LIGHT)
    ax[1].set_title("(b) node update (13.33–13.34)", fontsize=10.5, y=-0.14)
    # (c) graph update
    draw_graph(ax[2], pos, edges, labels=lab, ecolor={e: BLUE for e in edges},
               ewidth={e: 2.2 for e in edges})
    gbox(ax[2], PALE_RED)
    ax[2].set_title("(c) graph update (13.35)", fontsize=10.5, y=-0.14)
    for a in ax:
        a.set_xlim(-2.5, 2.3)
        a.set_ylim(-1.0, 1.5)
    fig.tight_layout()
    fig.savefig(OUT / "general_update.png", dpi=160)
    plt.close(fig)


def smoothing_graph(N=40, radius=0.27):
    for seed in range(100):
        rng = np.random.default_rng(seed)
        p = rng.uniform(size=(N, 2))
        A = (np.linalg.norm(p[:, None] - p[None], axis=2) < radius).astype(float)
        np.fill_diagonal(A, 0)
        adj = {i: list(np.flatnonzero(A[i])) for i in range(N)}
        if len(hops(adj, 0)) == N:
            return A, rng
    raise RuntimeError("no connected graph found")


def oversmoothing():
    """Repeated mean aggregation with self-loops: H(l) = S^l X with S = D~^-1 (A + I)."""
    A, rng = smoothing_graph()
    At = A + np.eye(len(A))
    deg = At.sum(1)
    S = At / deg[:, None]
    X = rng.normal(size=(len(A), 2))
    pi = deg / deg.sum()                      # stationary distribution: pi^T S = pi^T
    h_inf = pi @ X
    lam = np.sort(np.abs(np.linalg.eigvals(S)))[::-1]
    Hs, H = [X], X
    for _ in range(60):
        H = S @ H
        Hs.append(H)
    gap = np.array([np.abs(Hl - h_inf).max() for Hl in Hs])
    # residual connection with pure averaging: H + S H = 2 * (I + S)/2 H; the factor 2 only rescales
    Sr = 0.5 * (np.eye(len(A)) + S)
    gap_res, H = [np.abs(X - h_inf).max()], X
    for _ in range(60):
        H = Sr @ H
        gap_res.append(np.abs(H - h_inf).max())
    lam_res = np.sort(np.abs(np.linalg.eigvals(Sr)))[::-1]
    return X, Hs, h_inf, lam, gap, S, pi, np.array(gap_res), lam_res


def fig_oversmoothing():
    X, Hs, h_inf, lam, gap, _, _, gap_res, lam_res = oversmoothing()
    fig = plt.figure(figsize=(7.8, 5.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.95])
    ax = [fig.add_subplot(gs[0, i]) for i in range(3)] + [fig.add_subplot(gs[1, :])]
    c = plt.cm.viridis((X[:, 0] - X[:, 0].min()) / np.ptp(X[:, 0]))
    lim = np.abs(X).max() * 1.05
    for a, l in zip(ax[:3], (0, 2, 10)):
        a.scatter(*Hs[l].T, c=c, s=18, edgecolor="k", lw=0.3)
        a.plot(*h_inf, "x", color=RED, ms=8)
        a.set_xlim(-lim, lim)
        a.set_ylim(-lim, lim)
        a.set_aspect("equal")
        a.set_title(f"layer {l}", fontsize=9)
        a.grid(alpha=0.3)
    l = np.arange(len(gap))
    ax[3].semilogy(l, gap, color=BLUE, label="max distance to the limit")
    ax[3].semilogy(l, gap[20] * (lam[1] / 1.0) ** (l - 20), "--", color=ORANGE,
                   label=rf"$\propto|\lambda_2|^l$, $|\lambda_2|={lam[1]:.3f}$")
    ax[3].semilogy(l, gap_res, color=GREEN, label=rf"with residual: rate ${lam_res[1]:.3f}$")
    ax[3].set_xlabel("layer $l$")
    ax[3].legend(fontsize=9.5)
    ax[3].grid(alpha=0.3)
    ax[3].set_title("collapse rate", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "oversmoothing.png", dpi=160)
    plt.close(fig)


def fig_overview():
    fig, ax = plt.subplots(figsize=(8, 3.3))
    ax.axis("off")
    ax.set_xlim(0, 8)
    ax.set_ylim(-0.3, 3.1)

    def box(x, y, w, h, text, fc, fs=10.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    fc=fc, ec="0.35", lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.45)

    def arrow(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color="0.35", lw=1.3))

    box(0.0, 0.95, 1.1, 1.2, "graph\n" + r"$\mathbf{X}$, $\mathbf{A}$", "#f3f4f6")
    box(1.45, 0.95, 1.95, 1.2, "Aggregate\n→ Update\n" + r"$\times\, L$ layers", LIGHT)
    box(3.75, 0.95, 1.05, 1.2, r"$\mathbf{H}^{(L)}$", "#fef3c7", fs=12)
    heads = [("node (13.20)\nequivariant", 2.15), ("edge (13.22)\nequivariant", 1.05), ("graph (13.23)\ninvariant", -0.05)]
    for text, y in heads:
        box(5.4, y, 2.55, 0.9, text, PALE_RED, fs=10)
        arrow((4.82, 1.55), (5.38, y + 0.45))
    arrow((1.12, 1.55), (1.43, 1.55))
    arrow((3.42, 1.55), (3.73, 1.55))
    ax.text(2.42, 0.55, "same weights at\nevery node (13.19)", ha="center", va="center", fontsize=9.5,
            color=BLUE, linespacing=1.3)
    fig.tight_layout()
    fig.savefig(OUT / "overview.png", dpi=160)
    plt.close(fig)


def fig_one_layer():
    A = adjacency(FIG2_NAMES, FIG2_EDGES)
    vals = [X_DEMO, A @ X_DEMO, demo_layer(X_DEMO, A)]
    titles = [r"(a) input $x_n$",
              "(b) Aggregate\n" + r"$z_n=\Sigma_{m\in\mathcal{N}(n)}\,x_m$",
              "(c) Update\n" + r"$h_n=\mathrm{ReLU}(x_n+0.5\,z_n-1)$"]
    colors = ["0.15", BLUE, RED]
    fig, ax = plt.subplots(1, 3, figsize=(8.4, 3.1))
    for i, (a, v, t, c) in enumerate(zip(ax, vals, titles, colors)):
        hl = i == 1
        draw_graph(a, FIG2_POS, FIG2_EDGES, r=0.2, fill={"C": PALE_RED} if hl else None,
                   ring={"C": RED} if hl else None)
        for k, val in zip(FIG2_NAMES, v):
            value_label(a, k, val, c)
        a.set_title(t, fontsize=10, y=-0.26)
        a.set_xlim(-1.6, 1.9)
        a.set_ylim(-1.05, 1.55)
    for k in "ABDE":
        p, q = np.array(FIG2_POS[k], float), np.array(FIG2_POS["C"], float)
        u = (q - p) / np.linalg.norm(q - p)
        ax[1].add_patch(FancyArrowPatch(p + 0.22 * u, q - 0.22 * u, arrowstyle="-|>", mutation_scale=13,
                                        color=BLUE, lw=1.8, zorder=2))
    ax[1].text(0.15, -0.85, r"$z_C = 1+2+3+1 = 7$", ha="center", color=BLUE, fontsize=10)
    ax[2].text(0.15, -0.85, r"$h_C = \mathrm{ReLU}(0+3.5-1) = 2.5$", ha="center", color=RED, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "one_layer.png", dpi=160)
    plt.close(fig)


def fig_equivariance():
    A = adjacency(FIG2_NAMES, FIG2_EDGES)
    P = np.eye(5)[FIG2_PI]
    h = demo_layer(X_DEMO, A)
    h_p = demo_layer(P @ X_DEMO, P @ A @ P.T)          # the same layer run on the relabelled input
    assert np.allclose(h_p, P @ h)
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.5))
    orders = [list(FIG2_NAMES), [FIG2_NAMES[i] for i in FIG2_PI]]
    for a, order, y, lhs in zip(ax, orders, [h, h_p], [r"\mathbf{y}", r"\tilde{\mathbf{y}}"]):
        draw_graph(a, FIG2_POS, FIG2_EDGES, labels={k: str(order.index(k) + 1) for k in order}, r=0.2)
        for k in FIG2_NAMES:
            px, py = FIG2_POS[k]
            a.text(px + 0.2, py - 0.38, k, color="0.5", fontsize=8)
            value_label(a, k, y[order.index(k)], RED)
        vec = ",\\ ".join(f"{v:g}" for v in y)
        extra = r" = \mathbf{P}\mathbf{y}" if lhs != r"\mathbf{y}" else ""
        a.text(0, -1.0, rf"${lhs} = ({vec}){extra}$" + "\n" + rf"$\Sigma_n\, y_n = {y.sum():g}$",
               ha="center", va="center", fontsize=10)
        a.set_xlim(-1.7, 1.9)
        a.set_ylim(-1.35, 1.55)
        a.set_title("order " + ", ".join(order), fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUT / "equivariance.png", dpi=160)
    plt.close(fig)


def fig_attention():
    fig, ax = plt.subplots(1, 3, figsize=(8.4, 3.2))
    pos = {"n": (0, 0), "a": (0, 1.2), "b": (-1.04, -0.6), "c": (1.04, -0.6)}
    edges = [("a", "n"), ("b", "n"), ("c", "n")]
    scores = np.array([1.6, 0.8, -0.4])
    w_att = np.exp(scores) / np.exp(scores).sum()
    for a, w, t in [(ax[0], np.full(3, 1 / 3), "(a) mean (13.13)\nequal weights"),
                    (ax[1], w_att, "(b) attention (13.24)\nweights from the data")]:
        draw_graph(a, pos, edges, labels={"n": "$n$", "a": "", "b": "", "c": ""}, fill={"n": PALE_RED},
                   ring={"n": RED}, ecolor={e: BLUE for e in edges},
                   ewidth={e: 1 + 14 * wi for e, wi in zip(edges, w)}, r=0.2)
        for (k, _), wi in zip(edges, w):
            p = np.array(pos[k])
            d = p / np.linalg.norm(p)
            q = 0.5 * p + 0.3 * np.array([-d[1], d[0]])
            a.text(*q, f"{wi:.2f}", color=BLUE, fontsize=11, ha="center", va="center")
        a.set_title(t, fontsize=10)
    ang = np.pi / 4 + np.pi / 2 * np.arange(4)
    pos4 = {f"t{i}": (np.cos(t), np.sin(t)) for i, t in enumerate(ang)}
    edges4 = [(f"t{i}", f"t{j}") for i in range(4) for j in range(i + 1, 4)]
    for k, (x, y) in pos4.items():
        ax[2].add_patch(Circle((1.33 * x, 1.33 * y), 0.15, fill=False, ec="0.35", lw=1.4, zorder=1))
    draw_graph(ax[2], pos4, edges4, labels={f"t{i}": f"$x_{i + 1}$" for i in range(4)}, r=0.22)
    ax[2].set_xlim(-1.6, 1.6)
    ax[2].set_ylim(-1.45, 1.45)
    ax[2].set_title("(c) complete graph + self-loops\n= self-attention", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "attention.png", dpi=160)
    plt.close(fig)


def fig_egnn():
    rng = np.random.default_rng(7)
    N, Dh, De = 6, 3, 2
    ang = 2 * np.pi * np.arange(N) / N
    r0 = np.c_[np.cos(ang), np.sin(ang)] + 0.15 * rng.normal(size=(N, 2))
    A = np.zeros((N, N), int)
    for i in range(N):
        A[i, (i + 1) % N] = A[(i + 1) % N, i] = 1
    A[0, 3] = A[3, 0] = A[1, 4] = A[4, 1] = 1
    f_edge, f_node, phi = mlp(rng, De + 2 * Dh + 1, 8, De), mlp(rng, Dh + De, 8, Dh), mlp(rng, De, 8, 1)
    f_phi = lambda e: 0.8 * np.tanh(phi(e))
    h0 = rng.normal(size=(N, Dh))
    e0 = rng.normal(size=(N, N, De))
    e0 = (e0 + e0.transpose(1, 0, 2)) / 2
    th = np.deg2rad(70)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.diag([1.0, -1.0])
    c = np.array([0.6, 0.3])
    h1, _, r1 = egnn_layer(h0, e0, r0, A, f_edge, f_node, f_phi)
    h2, _, r2 = egnn_layer(h0, e0, r0 @ R.T + c, A, f_edge, f_node, f_phi)
    fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.9))
    cols = plt.cm.tab10(np.arange(N))
    for a, rin, rout, t in [(ax[0], r0, r1, r"(a) input $\mathbf{r}_n$, arrows = update"),
                            (ax[1], r0 @ R.T + c, r2, r"(b) input $\mathbf{R}\mathbf{r}_n+\mathbf{c}$")]:
        for i in range(N):
            for j in range(i + 1, N):
                if A[i, j]:
                    a.plot(*zip(rin[i], rin[j]), color="0.75", lw=1, zorder=1)
        a.scatter(*rin.T, c=cols, s=70, edgecolor="k", zorder=3)
        for i in range(N):
            a.add_patch(FancyArrowPatch(rin[i], rout[i], arrowstyle="-|>", mutation_scale=11, color=ORANGE,
                                        lw=1.6, zorder=2))
        a.set_title(t, fontsize=10.5)
        a.set_aspect("equal")
        a.set_xlim(-2.0, 2.6)
        a.set_ylim(-2.0, 2.3)
        a.grid(alpha=0.3)
    ax[1].scatter(*(r1 @ R.T + c).T, marker="x", color="k", s=45, zorder=4,
                  label=r"$\mathbf{R}\,(\mathrm{output\ of\ (a)})+\mathbf{c}$")
    ax[1].legend(loc="lower right", fontsize=9)
    ax[1].text(-1.85, 1.95, rf"max $|\Delta \mathbf{{h}}|$ = {np.abs(h1 - h2).max():.0e}", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "egnn.png", dpi=160)
    plt.close(fig)


def fig_node_sets():
    pos, edges = receptive_graph()
    induct = {(3, 3), (3, 4), (2, 4), (2, 3)}
    trans = {(0, 2), (1, 3), (3, 0), (0, 4), (2, 1)}
    role = {k: "induct" if k in induct else "trans" if k in trans else "train" for k in pos}
    fills = {"train": LIGHT, "trans": "#fef3c7", "induct": "#e5e7eb"}
    rings = {"train": BLUE, "trans": ORANGE, "induct": "0.45"}
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
    for a, phase in zip(ax, ("train", "infer")):
        hidden = {k for k in pos if phase == "train" and role[k] == "induct"}
        ecolor = {e: "#e5e7eb" for e in edges if hidden & set(e)}
        estyle = {e: ":" for e in edges if hidden & set(e)}
        labels = {k: ("y" if role[k] == "train" else "" if k in hidden else "?") for k in pos}
        draw_graph(a, pos, edges, labels=labels, fill={k: fills[role[k]] for k in pos},
                   ring={k: rings[role[k]] for k in pos}, ecolor=ecolor, estyle=estyle,
                   nalpha={k: 0.25 for k in hidden}, r=0.17, fontsize=8)
    ax[0].set_title("(a) training", fontsize=11)
    ax[1].set_title("(b) inference", fontsize=11)
    handles = [Line2D([], [], marker="o", ls="", mfc=fills[k], mec=rings[k], ms=10, label=lab) for k, lab in
               [("train", r"$\mathcal{V}_{\rm train}$ (labelled)"), ("trans", r"$\mathcal{V}_{\rm trans}$"),
                ("induct", r"$\mathcal{V}_{\rm induct}$")]]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=10.5, frameon=False)
    fig.tight_layout(rect=(0, 0.11, 1, 0.97))
    fig.savefig(OUT / "node_sets.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- checks
def relu(x):
    return np.maximum(x, 0)


def gcn_layer(H, A, W):
    """(13.16) with sum aggregation (13.12), written for all nodes at once (13.44), rows = nodes."""
    Ws, Wn, b = W
    return relu(H @ Ws.T + A @ H @ Wn.T + np.ones((len(H), 1)) @ b[None])


def random_graph(rng, N, p=0.45):
    A = np.triu((rng.uniform(size=(N, N)) < p).astype(int), 1)
    return A + A.T


def mlp(rng, din, dh, dout):
    W1, b1, W2 = rng.normal(size=(dh, din)), rng.normal(size=dh), rng.normal(size=(dout, dh))
    return lambda x: W2 @ np.tanh(W1 @ x + b1)


def gat_aggregate(H, A, score):
    """(13.24) with attention coefficients (13.28): softmax over the neighbours of n."""
    Z = np.zeros_like(H)
    for n in range(len(H)):
        nb = np.flatnonzero(A[n])
        s = np.array([score(np.concatenate([H[n], H[m]]))[0] for m in nb])
        w = np.exp(s - s.max())
        Z[n] = (w / w.sum()) @ H[nb]
    return Z


def egnn_layer(h, e, r, A, f_edge, f_node, f_phi):
    """(13.38)-(13.41) with C = 1 / (number of terms in the sum)."""
    N = len(h)
    e_new = np.zeros_like(e)
    for n in range(N):
        for m in np.flatnonzero(A[n]):
            d2 = np.sum((r[n] - r[m]) ** 2)
            e_new[n, m] = np.tanh(f_edge(np.concatenate([e[n, m], h[n], h[m], [d2]])))
    r_new, h_new = r.copy(), np.zeros_like(h)
    for n in range(N):
        nb = np.flatnonzero(A[n])
        r_new[n] = r[n] + sum((r[n] - r[m]) * f_phi(e_new[n, m])[0] for m in nb) / len(nb)
        z = e_new[n, nb].sum(0)
        h_new[n] = np.tanh(f_node(np.concatenate([h[n], z])))
    return h_new, e_new, r_new


def checks():
    rng = np.random.default_rng(0)
    print("== 13.1.3 permutation matrix, exercises 13.1, 13.4, 13.5")
    A = adjacency(FIG2_NAMES, FIG2_EDGES)
    P = np.eye(5, dtype=int)[FIG2_PI]
    P_13_1 = np.array([[0, 0, 1, 0, 0], [0, 0, 0, 0, 1], [1, 0, 0, 0, 0], [0, 0, 0, 1, 0],
                       [0, 1, 0, 0, 0]])
    X = rng.normal(size=(5, 3))
    print("P built from rows u_pi(n) equals (13.1):", np.array_equal(P, P_13_1))
    print("row n of PX is x_pi(n) (13.4):", np.allclose(P @ X, X[FIG2_PI]))
    print("(PAP^T)_nm = A_pi(n)pi(m) (13.5):", np.array_equal(P @ A @ P.T, A[np.ix_(FIG2_PI, FIG2_PI)]))
    print("P^T P = I:", np.array_equal(P.T @ P, np.eye(5)), "  P1 = 1:", np.array_equal(P @ np.ones(5), np.ones(5)))
    print("this pi is its own inverse (P P = I):", np.array_equal(P @ P, np.eye(5)))
    print("PAP^T in order C,E,A,D,B:\n", P @ A @ P.T)

    print("== exercise 13.2 / 13.3 with (13.42)")
    print("diag(A^2) =", np.diag(A_13_42 @ A_13_42), " row sums =", A_13_42.sum(1),
          " symmetric:", np.array_equal(A_13_42, A_13_42.T))

    print("== exercise 13.6: per-node (13.16) vs matrix form (13.44)")
    N, D, Dp = 6, 4, 3
    A6 = random_graph(rng, N)
    H = rng.normal(size=(N, D))
    W = (rng.normal(size=(Dp, D)), rng.normal(size=(Dp, D)), rng.normal(size=Dp))
    per_node = np.array([W[0] @ H[n] + W[1] @ H[np.flatnonzero(A6[n])].sum(0) + W[2] for n in range(N)])
    matrix = H @ W[0].T + A6 @ H @ W[1].T + np.ones((N, 1)) @ W[2][None]
    print("Z = AH:", np.allclose(A6 @ H, [H[np.flatnonzero(A6[n])].sum(0) for n in range(N)]),
          "  max difference:", np.abs(per_node - matrix).max())

    print("== (13.17): W_self = W_neigh and sum over N(n) and n  ->  (A + I) H W^T")
    lhs = np.array([W[1] @ H[list(np.flatnonzero(A6[n])) + [n]].sum(0) + W[2] for n in range(N)])
    rhs = (A6 + np.eye(N)) @ H @ W[1].T + W[2]
    print("max difference:", np.abs(lhs - rhs).max())

    print("== (13.14): symmetric normalisation = D^-1/2 A D^-1/2 H")
    d = A6.sum(1)
    lhs = np.array([sum(H[m] / np.sqrt(d[n] * d[m]) for m in np.flatnonzero(A6[n])) for n in range(N)])
    Dm = np.diag(1 / np.sqrt(d))
    print("max difference:", np.abs(lhs - Dm @ A6 @ Dm @ H).max(),
          " eigenvalues in [-1, 1]:", np.round(np.sort(np.linalg.eigvalsh(Dm @ A6 @ Dm))[[0, -1]], 4))

    print("== (13.18)-(13.19), exercise 13.7: equivariance and invariance")
    dims = [D, 5, 5, 2]
    Ws = [(rng.normal(size=(o, i)), rng.normal(size=(o, i)), rng.normal(size=o)) for i, o in zip(dims, dims[1:])]

    def net(H, A):
        for W in Ws:
            H = gcn_layer(H, A, W)
        return H

    perm = rng.permutation(N)
    Q = np.eye(N)[perm]
    out, out_p = net(H, A6), net(Q @ H, Q @ A6 @ Q.T)
    print("one layer  PF(H,A) = F(PH,PAP^T):", np.allclose(Q @ gcn_layer(H, A6, Ws[0]), gcn_layer(Q @ H, Q @ A6 @ Q.T, Ws[0])))
    print("whole net  P y(X,A) = y(PX,PAP^T):", np.allclose(Q @ out, out_p))
    print("graph readout sum (13.23) invariant:", np.allclose(out.sum(0), out_p.sum(0)))
    sig = lambda x: 1 / (1 + np.exp(-x))
    print("edge probabilities (13.22): P sigma(HH^T) P^T:", np.allclose(Q @ sig(out @ out.T) @ Q.T, sig(out_p @ out_p.T)))

    print("== 13.2.3 sum vs mean vs max on two neighbour multisets")
    for s1, s2 in [([1], [1, 1]), ([1, 3], [1, 1, 3, 3]), ([1, 1, 3], [1, 3, 3])]:
        f = {"sum": np.sum, "mean": np.mean, "max": np.max}
        print(f"  {s1} vs {s2}: " + ", ".join(f"{k} {g(s1):g}/{g(s2):g}" for k, g in f.items()))

    print("== exercise 13.8: GAT aggregation (13.24)+(13.28) is equivariant (MLP need not be symmetric)")
    score = mlp(rng, 2 * D, 8, 1)
    print("asymmetric score s(a,b) != s(b,a):", not np.isclose(score(np.r_[H[0], H[1]])[0], score(np.r_[H[1], H[0]])[0]))
    print("P z(H,A) = z(PH,PAP^T):", np.allclose(Q @ gat_aggregate(H, A6, score), gat_aggregate(Q @ H, Q @ A6 @ Q.T, score)))

    print("== exercise 13.9: fully connected GAT = transformer self-attention")
    dk, heads = 3, 2
    out_gat, out_tr = [], []
    for _ in range(heads):
        Wq, Wk, Wv = rng.normal(size=(D, dk)), rng.normal(size=(D, dk)), rng.normal(size=(D, dk))
        Wb = Wq @ Wk.T / np.sqrt(dk)                         # bilinear W in (13.27)
        Afull = np.ones((N, N))                              # every pair, including n itself
        S = H @ Wb @ H.T
        Att = np.exp(S - S.max(1, keepdims=True)) * Afull
        Att /= Att.sum(1, keepdims=True)
        out_gat.append((Att @ H) @ Wv)                       # aggregate (13.24), then a linear map
        Qm, Km, Vm = H @ Wq, H @ Wk, H @ Wv
        T = Qm @ Km.T / np.sqrt(dk)
        T = np.exp(T - T.max(1, keepdims=True))
        out_tr.append(T / T.sum(1, keepdims=True) @ Vm)      # softmax(QK^T / sqrt(dk)) V
    Wo = rng.normal(size=(heads * dk, D))
    print("multi-head outputs identical:", np.allclose(np.hstack(out_gat) @ Wo, np.hstack(out_tr) @ Wo))

    print("== exercise 13.10: E(n) equivariance of (13.38)-(13.41)")
    De, Dh = 3, 4
    f_edge, f_node, f_phi = mlp(rng, De + 2 * Dh + 1, 8, De), mlp(rng, Dh + De, 8, Dh), mlp(rng, De, 8, 1)
    h0 = rng.normal(size=(N, Dh))
    e0 = rng.normal(size=(N, N, De))
    e0 = (e0 + e0.transpose(1, 0, 2)) / 2
    r0 = rng.normal(size=(N, 3))
    Rq, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Rq) > 0:
        Rq[:, 0] *= -1                                       # include a reflection
    c = rng.normal(size=3)
    h1, e1, r1 = h0, e0, r0
    h2, e2, r2 = h0, e0, r0 @ Rq.T + c
    for _ in range(3):
        h1, e1, r1 = egnn_layer(h1, e1, r1, A6, f_edge, f_node, f_phi)
        h2, e2, r2 = egnn_layer(h2, e2, r2, A6, f_edge, f_node, f_phi)
    print("det R =", round(np.linalg.det(Rq), 6), " R^T R = I:", np.allclose(Rq.T @ Rq, np.eye(3)))
    print("after 3 layers: h invariant", np.allclose(h1, h2), ", e invariant", np.allclose(e1, e2),
          ", r equivariant", np.allclose(r1 @ Rq.T + c, r2))

    print("== over-smoothing (mean aggregation with self-loops)")
    X0, Hs, h_inf, lam, gap, S, pi, gap_res, lam_res = oversmoothing()
    print("rows of S sum to 1:", np.allclose(S.sum(1), 1), "  pi^T S = pi^T:", np.allclose(pi @ S, pi))
    ev = np.sort(np.linalg.eigvals(S).real)[::-1]
    print("largest |eigenvalues|:", np.round(lam[:3], 4), " largest signed after 1:", round(ev[1], 4),
          " smallest:", round(ev[-1], 4))
    print("with residual (I+S)/2: second |eigenvalue|", round(lam_res[1], 4), "= (1 + lambda_2)/2 =",
          round((1 + ev[1]) / 2, 4), "  gap at l = 60:", f"{gap_res[60]:.2e}")
    print("gap ratio at l=40:", round(gap[41] / gap[40], 4), " gap at l = 0, 10, 30, 60:",
          [f"{gap[l]:.2e}" for l in (0, 10, 30, 60)])


def main():
    fig_overview()
    fig_one_layer()
    fig_equivariance()
    fig_attention()
    fig_egnn()
    fig_node_sets()
    fig_examples()
    fig_adjacency()
    fig_exercise()
    fig_cnn_filter()
    fig_receptive_field()
    fig_general_update()
    fig_oversmoothing()
    checks()


if __name__ == "__main__":
    main()
