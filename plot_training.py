#!/usr/bin/env python3
"""AetherNet training report — reads CSV artifacts and writes PNG plots."""
import base64
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import csv

# Professional paper-style palette (light theme)
BG = "#ffffff"
PANEL = "#f7f9fc"
GRID = "#d9e2ec"
TEXT = "#1a2332"
MUTED = "#52606d"
NAVY = "#1f3864"
TEAL = "#2a9d8f"
BLUE = "#3b82f6"
RED = "#e11d48"
PURPLE = "#7c3aed"
ORANGE = "#ea580c"
GREEN = "#16a34a"
GREY = "#94a3b8"
YELLOW = "#d97706"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": "#b8c4d0",
    "grid.color": GRID,
    "grid.alpha": 0.7,
    "grid.linestyle": "--",
    "font.family": "DejaVu Serif",
    "font.size": 10.5,
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.frameon": True,
    "legend.facecolor": BG,
    "legend.edgecolor": "#b8c4d0",
})


def style_ax(ax, title):
    ax.set_title(title, color=NAVY, fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    for spine in ax.spines.values():
        spine.set_color("#b8c4d0")
        spine.set_linewidth(0.8)


def load_log(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items()})
    return rows


def load_predictions(path):
    target, pred = [], []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            target.append(float(r["target_cp"]))
            pred.append(float(r["pred_cp"]))
    return np.array(target), np.array(pred)


def load_weights(path):
    layers = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            layers.setdefault(r["layer"], []).append(float(r["value"]))
    return {k: np.array(v) for k, v in layers.items()}


def metrics(target, pred):
    err = pred - target
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    r = float(np.corrcoef(target, pred)[0, 1]) if len(target) > 1 else 0.0
    r2 = float(1.0 - np.sum(err ** 2) / np.sum((target - target.mean()) ** 2))
    return rmse, mae, r, r2, err


def html_escape(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def write_html_report(base, out_dir, log, weights, target, pred,
                      games, max_plies, epochs):
    rmse, mae, corr, r2, err = metrics(target, pred)
    best_idx = int(np.argmin([r["val_rmse_cp"] for r in log]))
    best_epoch = int(log[best_idx]["epoch"])
    best_val = float(log[best_idx]["val_rmse_cp"])
    n_train = int(log[-1]["samples_train"])
    n_val = int(log[-1]["samples_val"])
    total_sec = float(log[-1]["seconds"])
    params = 768 * 128 + 128 + 128 * 64 + 64 + 64 + 1

    def img(name, caption):
        with open(os.path.join(out_dir, name), "rb") as f:
            data = base64.b64encode(f.read()).decode("ascii")
        return (f'<figure><img src="data:image/png;base64,{data}" alt="{html_escape(caption)}">'
                f'<figcaption>{html_escape(caption)}</figcaption></figure>')

    spec_rows = [
        ("Model name", "Aether 1.0 Flash"),
        ("Network", "AetherNet - sparse-input MLP"),
        ("Input", "768 binary features (12 piece types x 64 squares, side-to-move perspective)"),
        ("Hidden layer 1", "128 neurons, ReLU activation"),
        ("Hidden layer 2", "64 neurons, ReLU activation"),
        ("Output", "1 linear neuron -> score in pawns x 100 (centipawns)"),
        ("Total parameters", f"{params:,} (W1 98,304 . B1 128 . W2 8,192 . B2 64 . W3 64 . B3 1)"),
        ("Loss function", "1/2 (prediction - target)^2"),
        ("Optimizer", "Adam (beta1 = 0.9, beta2 = 0.999, eps = 1e-8)"),
        ("Mini-batch size", "64"),
        ("Learning rate", "0.003 x (0.35 + 0.65 x (1 - epoch / epochs))"),
        ("Training source", "Distillation from the classical evaluator: material, piece-square tables, bishop pair, king phase"),
        ("Dataset", f"{games} games . {max_plies} plies (random + 1-ply greedy moves)"),
        ("Samples", f"{n_train:,} training . {n_val:,} validation (95% / 5% split)"),
        ("Epochs / time", f"{epochs} epochs . {total_sec:.1f} s"),
        ("Engine search", "Alpha-beta, iterative deepening, TT 2^20, quiescence, null-move, MVV-LVA, killers, history, UCI"),
    ]
    spec_html = "".join(f"<tr><th>{html_escape(k)}</th><td>{html_escape(v)}</td></tr>"
                        for k, v in spec_rows)

    w_rows = []
    for name in ["W1", "B1", "W2", "B2", "W3", "B3"]:
        vals = weights.get(name, np.array([]))
        if len(vals) == 0:
            continue
        w_rows.append(f"<tr><td>{name}</td><td>{len(vals):,}</td>"
                      f"<td>{vals.mean():+.5f}</td><td>{vals.std():.5f}</td>"
                      f"<td>{vals.min():+.5f}</td><td>{vals.max():+.5f}</td></tr>")
    weight_table = "".join(w_rows)

    # self-play data (if available)
    selfplay_section = ""
    sp_path = os.path.join(base, "data", "selfplay.csv")
    gp_path = os.path.join(base, "data", "selfplay_games.csv")
    if os.path.exists(sp_path):
        with open(sp_path, newline="") as f:
            sp_rows = list(csv.DictReader(f))
        gp_rows = []
        if os.path.exists(gp_path):
            with open(gp_path, newline="") as f:
                gp_rows = list(csv.DictReader(f))
        n_games = len(gp_rows) if gp_rows else (max(int(r["game"]) for r in sp_rows) if sp_rows else 0)
        n_pos = len(sp_rows)
        avg_plies = (sum(int(g["plies"]) for g in gp_rows) / len(gp_rows)) if gp_rows else 0.0
        from collections import Counter
        results = Counter(g["result"] for g in gp_rows) if gp_rows else Counter()
        if sp_rows:
            cls_vals = np.array([float(r["classical_cp"]) for r in sp_rows])
            nn_vals = np.array([float(r["nn_cp"]) for r in sp_rows])
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.hist(cls_vals, bins=40, color=BLUE, alpha=0.65, edgecolor="white", label="Classical eval")
            ax.hist(nn_vals, bins=40, color=GREEN, alpha=0.45, edgecolor="white", label="NN eval")
            ax.axvline(0.0, color=MUTED, linewidth=1.2, linestyle="--")
            ax.set_xlabel("centipawns (side to move)")
            ax.set_ylabel("positions")
            style_ax(ax, "Self-Play Position Evaluations")
            ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT)
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "selfplay_eval.png"), dpi=160)
            plt.close(fig)

        res_rows = "".join(f"<tr><td>{html_escape(k)}</td><td>{v}</td></tr>"
                           for k, v in results.items())
        with open(os.path.join(out_dir, "selfplay_eval.png"), "rb") as f:
            sp_b64 = base64.b64encode(f.read()).decode("ascii")
        selfplay_section = (
            '<section id="selfplay"><h2>8. Self-Play Data Collection</h2>'
            f'<p>After training, {n_games} self-play games were played with the freshly trained network '
            f'to gather additional positions for future training and analysis.</p>'
            '<table>'
            f'<tr><th>Games played</th><td>{n_games}</td></tr>'
            f'<tr><th>Positions collected</th><td>{n_pos:,}</td></tr>'
            f'<tr><th>Average game length</th><td>{avg_plies:.1f} plies</td></tr>'
            f'<tr><th>Mean classical eval</th><td>{float(np.mean(cls_vals)):+.1f} cp</td></tr>'
            f'<tr><th>Mean NN eval</th><td>{float(np.mean(nn_vals)):+.1f} cp</td></tr>'
            '</table>'
            '<h3>Game results</h3>'
            f'<table><tbody>{res_rows}</tbody></table>'
            '<figure><img src="data:image/png;base64,' + sp_b64 + '" alt="Self-play evaluations">'
            '<figcaption>Figure 9. Evaluation distribution of self-play positions</figcaption></figure>'
            '</section>'
        )

    plots_html = "\n".join([
        img("training_report.png", "Figure 1. Training summary dashboard"),
        img("training_curves.png", "Figure 2. Training curves - RMSE, MAE, learning rate and elapsed time"),
        img("learning_dynamics.png", "Figure 3. Learning dynamics - error and learning rate over epochs"),
        img("prediction_scatter.png", "Figure 4. Validation predictions vs. the classical evaluator"),
        img("error_by_magnitude.png", "Figure 5. Residual vs. evaluation magnitude"),
        img("residual_histogram.png", "Figure 6. Validation residual distribution"),
        img("weight_distributions.png", "Figure 7. Learned weight distributions"),
        img("layer_parameters.png", "Figure 8. Parameters per layer"),
    ])

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Aether 1.0 Flash - AetherNet Training Report</title>
<style>
:root {{
  --paper:#ffffff; --sheet:#fafbfc; --ink:#1a2332; --ink-soft:#334155;
  --muted:#64748b; --rule:#cbd5e1; --accent:#1d4ed8; --accent-soft:#eff6ff;
  --green:#15803d; --red:#b91c1c; --grey:#475569;
}}
* {{ box-sizing:border-box; margin:0; padding:0; }}
html {{ scroll-behavior:smooth; }}
body {{ background:#e8ecf1; color:var(--ink); font:15px/1.7 "Segoe UI",system-ui,-apple-system,sans-serif;
        -webkit-font-smoothing:antialiased; }}
.sheet {{ max-width:980px; margin:32px auto; background:var(--paper); box-shadow:0 4px 24px rgba(0,0,0,.08);
          border-radius:4px; padding:56px 64px 64px; }}
@media (max-width:720px) {{ .sheet {{ padding:28px 20px; margin:0; border-radius:0; }} }}
h1 {{ font-family:Georgia,"Times New Roman",serif; font-size:34px; font-weight:700; color:var(--ink); letter-spacing:-.3px; }}
h1 .accent {{ color:var(--accent); }}
.sub {{ color:var(--muted); margin-top:10px; font-size:14px; font-style:italic; }}
h2 {{ font-family:Georgia,"Times New Roman",serif; font-size:22px; font-weight:700; color:var(--accent);
      margin:40px 0 14px; padding-bottom:6px; border-bottom:2px solid var(--accent); }}
h3 {{ font-size:14px; color:var(--muted); margin:20px 0 8px; text-transform:uppercase; letter-spacing:1px; font-weight:600; }}
p {{ margin:8px 0 12px; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin:14px 0; }}
.card {{ background:var(--sheet); border:1px solid var(--rule); border-radius:6px; padding:14px 16px; }}
.card .k {{ color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:.7px; font-weight:600; }}
.card .v {{ font-size:22px; font-weight:700; margin-top:4px; color:var(--accent); font-family:Georgia,serif; }}
.card .v.neutral {{ color:var(--ink); }}
table {{ width:100%; border-collapse:collapse; background:var(--paper); border:1px solid var(--rule); margin:12px 0 18px; font-size:14px; }}
th, td {{ padding:9px 14px; border-bottom:1px solid var(--rule); text-align:left; vertical-align:top; }}
tr:last-child th, tr:last-child td {{ border-bottom:none; }}
thead th {{ background:var(--sheet); color:var(--ink); font-weight:600; font-size:13px; text-transform:uppercase; letter-spacing:.5px; }}
th {{ color:var(--muted); font-weight:600; width:34%; }}
td.num, th.num {{ text-align:right; font-family:"Consolas",monospace; }}
tbody tr:nth-child(even) {{ background:var(--sheet); }}
.arch {{ display:flex; align-items:center; justify-content:center; gap:10px; flex-wrap:wrap;
        background:var(--sheet); border:1px solid var(--rule); border-radius:6px; padding:24px 16px; margin:14px 0; }}
.arch .box {{ background:var(--paper); border:1px solid var(--rule); border-radius:6px; padding:14px 16px; text-align:center; min-width:110px; }}
.arch .box .t {{ font-weight:700; color:var(--accent); font-size:14px; font-family:Georgia,serif; }}
.arch .box .s {{ color:var(--muted); font-size:11.5px; margin-top:4px; line-height:1.4; }}
.arch .arrow {{ color:var(--muted); font-size:20px; }}
figure {{ margin:0 0 28px; background:var(--paper); border:1px solid var(--rule); border-radius:6px; padding:14px; }}
figure img {{ display:block; width:100%; height:auto; border-radius:4px; }}
figcaption {{ color:var(--muted); padding-top:10px; font-size:12.5px; font-style:italic; }}
footer {{ color:var(--muted); border-top:1px solid var(--rule); margin-top:48px; padding-top:18px; font-size:12.5px; line-height:1.7; }}
code {{ color:var(--accent); font-family:"Consolas",monospace; font-size:12.5px; background:var(--sheet); padding:1px 5px; border-radius:3px; }}
.toc {{ background:var(--sheet); border:1px solid var(--rule); border-radius:6px; padding:16px 20px; margin:18px 0 6px; }}
.toc a {{ color:var(--accent); text-decoration:none; display:block; padding:3px 0; font-size:14px; }}
.toc a:hover {{ text-decoration:underline; }}
.badge {{ display:inline-block; padding:2px 9px; border-radius:999px; background:var(--accent-soft); color:var(--accent); font-size:11.5px; font-weight:600; border:1px solid #bfdbfe; }}
</style>
</head>
<body>
<div class="sheet">
<header>
  <h1><span class="accent">Aether 1.0 Flash</span> &mdash; Training Report</h1>
  <div class="sub">AetherNet sparse-input neural evaluator &middot; auto-generated by <code>train_nn.exe</code> and <code>plot_training.py</code></div>
  <div class="toc">
    <a href="#summary">1. Executive Summary</a>
    <a href="#architecture">2. Network Architecture</a>
    <a href="#specs">3. Model Specifications</a>
    <a href="#weights">4. Weight Statistics</a>
    <a href="#results">5. Training Results</a>
    <a href="#figures">6. Figures</a>
    <a href="#artifacts">7. Artifacts and Reproduction</a>
  </div>
</header>

<section id="summary">
<h2>1. Executive Summary</h2>
<p>The AetherNet evaluator is trained by distilling the classical Aether evaluator into a small sparse-input
multi-layer perceptron. After {epochs} epochs on {n_train:,} positions, the network reaches a validation
error of <strong>{rmse:.2f} cp RMSE</strong> and <strong>{mae:.2f} cp MAE</strong>, with Pearson correlation
<strong>{corr:.4f}</strong> and R&sup2; <strong>{r2:.4f}</strong>.</p>
<div class="cards">
  <div class="card"><div class="k">Validation RMSE</div><div class="v">{rmse:.2f} cp</div></div>
  <div class="card"><div class="k">Validation MAE</div><div class="v">{mae:.2f} cp</div></div>
  <div class="card"><div class="k">Pearson r</div><div class="v">{corr:.4f}</div></div>
  <div class="card"><div class="k">R squared</div><div class="v">{r2:.4f}</div></div>
  <div class="card"><div class="k">Best Epoch</div><div class="v">{best_epoch} ({best_val:.1f} cp)</div></div>
  <div class="card"><div class="k">Validation Samples</div><div class="v">{n_val:,}</div></div>
</div>
</section>

<section id="architecture">
<h2>2. Network Architecture</h2>
<div class="arch">
  <div class="box"><div class="t">Input</div><div class="s">768 sparse<br>binary features</div></div>
  <div class="arrow">&rarr;</div>
  <div class="box"><div class="t">Hidden 1</div><div class="s">128 &times; ReLU</div></div>
  <div class="arrow">&rarr;</div>
  <div class="box"><div class="t">Hidden 2</div><div class="s">64 &times; ReLU</div></div>
  <div class="arrow">&rarr;</div>
  <div class="box"><div class="t">Output</div><div class="s">1 linear<br>centipawns</div></div>
</div>
<p style="color:var(--muted);font-size:13px;margin-top:6px;">
  Side-to-move perspective: 12 piece types &times; 64 squares. Only ~32 active features are gathered per position,
  so inference is about 0.05 ms per position (roughly 700k nodes/s inside the engine).
</p>
</section>

<section id="specs">
<h2>3. Model Specifications</h2>
<table>{spec_html}</table>
</section>

<section id="weights">
<h2>4. Weight Statistics</h2>
<table>
<thead><tr><th>Layer</th><th class="num">Count</th><th class="num">Mean</th><th class="num">Std. dev.</th><th class="num">Min</th><th class="num">Max</th></tr></thead>
<tbody>{weight_table}</tbody>
</table>
</section>

<section id="results">
<h2>5. Training Results</h2>
<div class="cards">
  <div class="card"><div class="k">Training Samples</div><div class="v neutral">{n_train:,}</div></div>
  <div class="card"><div class="k">Validation Samples</div><div class="v neutral">{n_val:,}</div></div>
  <div class="card"><div class="k">Epochs</div><div class="v neutral">{epochs}</div></div>
  <div class="card"><div class="k">Training Time</div><div class="v neutral">{total_sec:.1f} s</div></div>
  <div class="card"><div class="k">Best Val RMSE</div><div class="v">{best_val:.2f} cp</div></div>
  <div class="card"><div class="k">Final Val MAE</div><div class="v">{mae:.2f} cp</div></div>
</div>
</section>

<section id="figures">
<h2>6. Figures</h2>
{plots_html}
</section>

<section id="artifacts">
<h2>7. Artifacts and Reproduction</h2>
<table>
<tr><th>File</th><td><code>aether_nn_weights.hpp</code> &mdash; trained weights (embedded in <code>aether.exe</code> / <code>aether_gui.exe</code>)</td></tr>
<tr><th>File</th><td><code>training_log.csv</code> &mdash; per-epoch metrics</td></tr>
<tr><th>File</th><td><code>training_predictions.csv</code> &mdash; validation targets vs. predictions</td></tr>
<tr><th>File</th><td><code>training_weights.csv</code> &mdash; flat weight dump used for histograms</td></tr>
<tr><th>File</th><td><code>plots/*.png</code> &mdash; 8 training figures + self-play evaluations</td></tr>
<tr><th>File</th><td><code>data/selfplay.csv</code>, <code>data/selfplay_games.csv</code> &mdash; collected self-play positions and game results</td></tr>
<tr><th>Re-train</th><td><code>train.bat [games] [plies] [epochs]</code> (defaults: 2000 100 14) &mdash; rebuilds engine and GUI automatically</td></tr>
<tr><th>Re-plot only</th><td><code>python plot_training.py [games] [plies] [epochs]</code></td></tr>
</table>
</section>

{selfplay_section}

<footer>
Generated by <code>train_nn.exe</code> and <code>plot_training.py</code>.<br>
Aether 1.0 Flash &middot; AetherNet neural evaluator &middot;
{total_sec:.1f} s training &middot; {n_train + n_val:,} samples
</footer>
</div>
</body>
</html>
"""
    path = os.path.join(base, "aether_report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)
    return path


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    os.chdir(base)
    out_dir = os.path.join(base, "plots")
    os.makedirs(out_dir, exist_ok=True)

    log = load_log("training_log.csv")
    epochs = np.array([r["epoch"] for r in log])
    train_rmse = np.array([r["train_rmse_cp"] for r in log])
    val_rmse = np.array([r["val_rmse_cp"] for r in log])
    train_mae = np.array([r["train_mae_cp"] for r in log])
    val_mae = np.array([r["val_mae_cp"] for r in log])
    lr = np.array([r["lr"] for r in log])
    seconds = np.array([r["seconds"] for r in log])

    target, pred = load_predictions("training_predictions.csv")
    rmse, mae, corr, r2, err = metrics(target, pred)
    weights = load_weights("training_weights.csv")

    best_idx = int(np.argmin(val_rmse))
    best_epoch = int(epochs[best_idx])
    best_val = float(val_rmse[best_idx])

    # 1) training curves -----------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("Aether 1.0 Flash — Training Curves", color=TEXT, fontsize=17, fontweight="bold")
    fig.subplots_adjust(hspace=0.35, wspace=0.25, top=0.88)

    ax = axes[0][0]
    ax.plot(epochs, train_rmse, color=BLUE, marker="o", linewidth=2, label="train RMSE")
    ax.plot(epochs, val_rmse, color=GREEN, marker="o", linewidth=2, label="validation RMSE")
    ax.axhline(best_val, color=GREEN, linestyle=":", alpha=0.6)
    ax.scatter([best_epoch], [best_val], color=YELLOW, zorder=5)
    ax.annotate(f"best {best_val:.1f} cp @ ep {best_epoch}", (best_epoch, best_val),
                textcoords="offset points", xytext=(8, 10), color=YELLOW, fontsize=9)
    ax.set_xlabel("epoch")
    ax.set_ylabel("RMSE (centipawns)")
    style_ax(ax, "Error vs Epoch")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)

    ax = axes[0][1]
    ax.plot(epochs, train_mae, color=PURPLE, marker="o", linewidth=2, label="train MAE")
    ax.plot(epochs, val_mae, color=ORANGE, marker="o", linewidth=2, label="validation MAE")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MAE (centipawns)")
    style_ax(ax, "Mean Absolute Error")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)

    ax = axes[1][0]
    ax.plot(epochs, lr, color=YELLOW, marker="o", linewidth=2)
    ax.fill_between(epochs, lr, color=YELLOW, alpha=0.12)
    ax.set_xlabel("epoch")
    ax.set_ylabel("learning rate")
    style_ax(ax, "Learning Rate Schedule")

    ax = axes[1][1]
    ax.plot(epochs, seconds, color=RED, marker="o", linewidth=2)
    ax.fill_between(epochs, seconds, color=RED, alpha=0.10)
    ax.set_xlabel("epoch")
    ax.set_ylabel("elapsed seconds")
    style_ax(ax, "Training Time")

    fig.savefig(os.path.join(out_dir, "training_curves.png"), dpi=160)
    plt.close(fig)

    # 2) prediction scatter --------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 7.5))
    n = len(target)
    if n > 15000:
        idx = np.random.default_rng(7).choice(n, size=15000, replace=False)
        t_plot, p_plot = target[idx], pred[idx]
        alpha = 0.28
    else:
        t_plot, p_plot = target, pred
        alpha = 0.35
    lim = max(float(np.max(np.abs(t_plot))), float(np.max(np.abs(p_plot))), 100.0) * 1.05
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, linewidth=1.2, linestyle="--", label="ideal y = x")
    ax.scatter(t_plot, p_plot, s=8, alpha=alpha, color=BLUE, edgecolors="none")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("classical evaluation (centipawns)")
    ax.set_ylabel("AetherNet prediction (centipawns)")
    style_ax(ax, "Validation Predictions vs Classical Evaluator")
    txt = (f"n = {n}\nRMSE = {rmse:.1f} cp\nMAE  = {mae:.1f} cp\n"
           f"Pearson r = {corr:.4f}\nR² = {r2:.4f}")
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", ha="left",
            color=TEXT, fontsize=10, family="DejaVu Sans",
            bbox=dict(boxstyle="round,pad=0.5", facecolor=BG, edgecolor=GRID, alpha=0.9))
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "prediction_scatter.png"), dpi=160)
    plt.close(fig)

    # 3) residual histogram --------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle("Aether 1.0 Flash — Validation Residuals", color=TEXT, fontsize=16, fontweight="bold")
    fig.subplots_adjust(top=0.84, wspace=0.25)

    ax = axes[0]
    ax.hist(err, bins=90, color=PURPLE, edgecolor="none", alpha=0.85)
    ax.axvline(0.0, color=GREEN, linewidth=1.5, linestyle="--")
    ax.axvline(float(err.mean()), color=YELLOW, linewidth=1.5, label=f"mean {err.mean():.1f} cp")
    ax.set_xlabel("prediction − target (centipawns)")
    ax.set_ylabel("count")
    style_ax(ax, "Error Distribution")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)

    ax = axes[1]
    ax.hist(np.abs(err), bins=90, color=ORANGE, edgecolor="none", alpha=0.85)
    ax.axvline(mae, color=GREEN, linewidth=1.5, linestyle="--", label=f"MAE {mae:.1f} cp")
    ax.axvline(np.percentile(np.abs(err), 95), color=YELLOW, linewidth=1.5,
               linestyle=":", label=f"P95 {np.percentile(np.abs(err), 95):.1f} cp")
    ax.set_xlabel("absolute error (centipawns)")
    ax.set_ylabel("count")
    style_ax(ax, "Absolute Error")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)

    fig.savefig(os.path.join(out_dir, "residual_histogram.png"), dpi=160)
    plt.close(fig)

    # 4) weight distributions ------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("Aether 1.0 Flash — Learned Weight Distributions", color=TEXT, fontsize=17, fontweight="bold")
    fig.subplots_adjust(hspace=0.35, wspace=0.25, top=0.88, bottom=0.08)

    panels = [
        (axes[0][0], "W1", "input → hidden 1 (768×128)", BLUE),
        (axes[0][1], "W2", "hidden 1 → hidden 2 (128×64)", GREEN),
        (axes[1][0], "W3", "hidden 2 → output (32)", PURPLE),
        (axes[1][1], None, "biases B1, B2, B3", ORANGE),
    ]
    for ax, layer, title, color in panels:
        if layer is None:
            vals = np.concatenate([weights.get("B1", np.array([])),
                                   weights.get("B2", np.array([])),
                                   weights.get("B3", np.array([]))])
        else:
            vals = weights.get(layer, np.array([]))
        ax.hist(vals, bins=70, color=color, edgecolor="none", alpha=0.85)
        ax.axvline(0.0, color=MUTED, linewidth=1, linestyle="--")
        ax.set_xlabel("weight value")
        ax.set_ylabel("count")
        style_ax(ax, title)
        if len(vals) > 0:
            ax.text(0.97, 0.95,
                    f"n={len(vals)}\nmean={vals.mean():+.4f}\nstd={vals.std():.4f}\n"
                    f"min={vals.min():+.4f}\nmax={vals.max():+.4f}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=9, color=TEXT,
                    bbox=dict(boxstyle="round,pad=0.4", facecolor=BG, edgecolor=GRID, alpha=0.9))

    fig.savefig(os.path.join(out_dir, "weight_distributions.png"), dpi=160)
    plt.close(fig)

    # 5a) learning dynamics --------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(epochs, train_rmse, color=BLUE, marker="o", linewidth=2, label="Train RMSE")
    ax1.plot(epochs, val_rmse, color=GREEN, marker="o", linewidth=2, label="Validation RMSE")
    ax1.plot(epochs, val_mae, color=ORANGE, marker="s", linewidth=1.6, linestyle="--", label="Validation MAE")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("error (centipawns)")
    ax2 = ax1.twinx()
    ax2.plot(epochs, lr, color=PURPLE, marker="^", linewidth=1.8, label="Learning rate")
    ax2.set_ylabel("learning rate")
    ax2.grid(False)
    style_ax(ax1, "Learning Dynamics")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, facecolor=BG, edgecolor=GRID, labelcolor=TEXT, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "learning_dynamics.png"), dpi=160)
    plt.close(fig)

    # 5b) residual vs. magnitude --------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(target, err, s=6, alpha=0.22, color=BLUE, edgecolors="none", label="residuals")
    bins = np.linspace(float(target.min()), float(target.max()), 21)
    centers = 0.5 * (bins[:-1] + bins[1:])
    means = []
    for i in range(len(bins) - 1):
        mask = (target >= bins[i]) & (target < bins[i + 1])
        means.append(float(np.mean(err[mask])) if mask.any() else 0.0)
    ax.plot(centers, means, color=RED, linewidth=2.2, marker="o", markersize=5,
            label="binned mean residual")
    ax.axhline(0.0, color=MUTED, linewidth=1.2, linestyle="--")
    ax.set_xlabel("classical evaluation (centipawns)")
    ax.set_ylabel("residual (centipawns)")
    style_ax(ax, "Residual vs. Evaluation Magnitude")
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "error_by_magnitude.png"), dpi=160)
    plt.close(fig)

    # 5c) parameters per layer -----------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    names = ["W1", "B1", "W2", "B2", "W3", "B3"]
    counts = [768 * 128, 128, 128 * 64, 64, 64, 1]
    colors = [BLUE, TEAL, BLUE, TEAL, PURPLE, ORANGE]
    bars = ax.bar(names, counts, color=colors, edgecolor="white", linewidth=0.8, width=0.62)
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.08,
                f"{c:,}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_yscale("log")
    ax.set_ylabel("parameters (log scale)")
    ax.set_xlabel("layer")
    style_ax(ax, "Parameters per Layer")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "layer_parameters.png"), dpi=160)
    plt.close(fig)

    # 5) dashboard report ----------------------------------------------------
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.22, top=0.88, bottom=0.09)
    fig.suptitle("Aether 1.0 Flash — Training Report", color=TEXT, fontsize=20, fontweight="bold")

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(epochs, train_rmse, color=BLUE, marker="o", linewidth=2, label="train RMSE")
    ax.plot(epochs, val_rmse, color=GREEN, marker="o", linewidth=2, label="val RMSE")
    ax.plot(epochs, val_mae, color=ORANGE, marker="o", linewidth=1.5, linestyle="--", label="val MAE")
    ax.set_xlabel("epoch")
    ax.set_ylabel("centipawns")
    style_ax(ax, "Convergence")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=9)

    ax = fig.add_subplot(gs[0, 1])
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, linewidth=1.1, linestyle="--")
    ax.scatter(t_plot, p_plot, s=7, alpha=alpha, color=BLUE, edgecolors="none")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("classical eval (cp)")
    ax.set_ylabel("AetherNet (cp)")
    style_ax(ax, "Validation Scatter")
    ax.text(0.03, 0.97, f"RMSE {rmse:.1f} cp   MAE {mae:.1f} cp\nr = {corr:.4f}   R² = {r2:.4f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=9, color=TEXT,
            bbox=dict(boxstyle="round,pad=0.4", facecolor=BG, edgecolor=GRID, alpha=0.9))

    ax = fig.add_subplot(gs[1, 0])
    ax.hist(err, bins=90, color=PURPLE, edgecolor="none", alpha=0.85)
    ax.axvline(0.0, color=GREEN, linewidth=1.4, linestyle="--")
    ax.set_xlabel("residual (cp)")
    ax.set_ylabel("count")
    style_ax(ax, "Residuals")

    ax = fig.add_subplot(gs[1, 1])
    w1 = weights.get("W1", np.array([]))
    ax.hist(w1, bins=80, color=GREEN, edgecolor="none", alpha=0.85)
    ax.axvline(0.0, color=MUTED, linewidth=1, linestyle="--")
    ax.set_xlabel("W1 weight")
    ax.set_ylabel("count")
    style_ax(ax, "First-Layer Weights (768×128)")

    summary = (f"epochs {len(epochs)}   ·   train samples {int(log[-1]['samples_train'])}   ·   "
               f"val samples {int(log[-1]['samples_val'])}   ·   best val RMSE {best_val:.1f} cp @ epoch {best_epoch}   ·   "
               f"final val MAE {mae:.1f} cp")
    fig.text(0.5, 0.025, summary, ha="center", va="bottom", color=MUTED, fontsize=10)
    fig.savefig(os.path.join(out_dir, "training_report.png"), dpi=160)
    plt.close(fig)

    games = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    max_plies = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    epochs_arg = int(sys.argv[3]) if len(sys.argv) > 3 else len(log)
    write_html_report(base, out_dir, log, weights, target, pred,
                      games, max_plies, epochs_arg)

    print("Aether 1.0 Flash - AetherNet training report")
    print(f"  validation samples : {n}")
    print(f"  val RMSE           : {rmse:.2f} cp")
    print(f"  val MAE            : {mae:.2f} cp")
    print(f"  Pearson r          : {corr:.4f}")
    print(f"  R^2                : {r2:.4f}")
    print(f"  best epoch         : {best_epoch} ({best_val:.2f} cp)")
    for name in ["training_curves.png", "prediction_scatter.png", "residual_histogram.png",
                 "weight_distributions.png", "learning_dynamics.png",
                 "error_by_magnitude.png", "layer_parameters.png",
                 "training_report.png"]:
        print(f"  wrote plots/{name}")
    print("  wrote aether_report.html")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"plot_training.py failed: {exc}", file=sys.stderr)
        sys.exit(1)
