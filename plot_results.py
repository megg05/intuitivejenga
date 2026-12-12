import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import Affine2D, Bbox
import numpy as np


ROOT = Path(__file__).resolve().parent
COLORS = {"low": "#23618a", "high": "#a84b24"}
MARKERS = {"low": "o", "high": "s"}
BOOTSTRAP_RESAMPLES = 1_000
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "legend.frameon": False,
})


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def group_ratings(directory, report, scenes):
    keys = [scene["id"] for scene in scenes]
    sessions = [read_json(path) for path in sorted(directory.glob("tower-ratings-*.json"))]
    if report["synthetic"] or any(s.get("synthetic") for s in sessions):
        raise ValueError("use the experiment report and its human response files")
    groups = {}
    for group in COLORS:
        records = [s for s in sessions if s["group"] == group]
        if len(records) != report["ramp"][group]["participants"]:
            raise ValueError("response counts differ from the experiment report")
        ratings = np.array([[s["ratings"][key] for key in keys] for s in records])
        expected = {trial["id"]: trial[f"observed_{group}"] for trial in report["trials"]}
        if not np.allclose(ratings.mean(axis=0), [expected[key] for key in keys]):
            raise ValueError("response means differ from the experiment report. Refit the model first.")
        groups[group] = ratings
    return groups


def ramp_figure(study, report):
    angle = study["ramp_angles"][1]
    direction = np.array([np.cos(np.deg2rad(angle)), -np.sin(np.deg2rad(angle))])
    origin = np.array([0., 0.])
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.15), layout="constrained")
    fig.get_layout_engine().set(w_pad=.025, h_pad=.025, wspace=.02)
    for ax, group in zip(axes, COLORS):
        step = next(s for s in report["ramp"][group]["updates"] if s["angle"] == angle)
        ax.plot(*np.array([origin, origin + 185 * direction]).T, color="#a76a51", lw=2)
        for travel, face, alpha in [(0, "white", .55), (step["distance"], "#c48366", 1)]:
            x, y = (23 + travel) * direction
            rectangle = Rectangle((x, y), 44, 23, facecolor=face, edgecolor="#50382f",
                                  lw=1.1, alpha=alpha)
            rectangle.set_transform(Affine2D().rotate_deg_around(x, y, -angle) + ax.transData)
            ax.add_patch(rectangle)
        ax.set_title(rf"{group.title()} friction  ($\mu={study['ramp_friction'][group]:.2f}$)", fontsize=16, pad=2)
        ax.text(.02, .035, f"Travel: {step['distance']:.0f} px", transform=ax.transAxes, fontsize=14)
        ax.set(xlim=(-4, 163), ylim=(-101, 24), aspect="equal")
        ax.axis("off")
    return fig


def tower_figure(scenes):
    fig, axes = plt.subplots(3, 4, figsize=(6.85, 5.15), layout="constrained")
    for ax, scene in zip(axes.flat, scenes):
        left, right = scene["table"]
        ax.add_patch(Rectangle((left, -.10), right - left, .10, fc="#394655", ec="none"))
        for index, (x, z, width, height, angle) in enumerate(scene["blocks"], start=1):
            target = index == scene["target"]
            block = Rectangle((x - width / 2, z - height / 2), width, height,
                              facecolor="#c48366", edgecolor="#173e78" if target else "#50382f",
                              lw=1.45 if target else .45, zorder=2 if target else 1)
            block.set_transform(Affine2D().rotate_around(x, z, angle) + ax.transData)
            ax.add_patch(block)
        ax.set_title(scene["id"].split("-")[-1])
        ax.set(xlim=(-1.95, 1.95), ylim=(-.20, 2.45), aspect="equal")
        ax.axis("off")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = Bbox.union([ax.get_tightbbox(renderer) for ax in axes[-1]])
    x, y, width, height = bounds.transformed(fig.transFigure.inverted()).bounds
    fig.add_artist(Rectangle((x - .003, y - .014), width + .006, height + .025,
                             transform=fig.transFigure, fill=False, ec="#526578", lw=.9))
    return fig


def friction_figure(report):
    fig, (evidence, posterior) = plt.subplots(2, 1, figsize=(3.25, 4.55), layout="constrained")
    grid, prior = (report["settings"][key] for key in ("grid", "prior"))
    posterior.plot(grid, prior, "--", color="0.45", lw=1, label="Starting prior")
    for group, color in COLORS.items():
        updates = report["ramp"][group]["updates"]
        label = f"{group.title()} friction"
        evidence.plot([s["angle"] for s in updates], [s["distance"] for s in updates],
                      marker=MARKERS[group], color=color, label=label)
        posterior.plot(grid, updates[-1]["weights"], marker=MARKERS[group], ms=3, color=color, label=label)
    evidence.set(xlabel=r"Ramp angle ($^\circ$)", ylabel="Slide distance (px)",
                 title=rf"(a) Ramp evidence at {report['settings']['sample_time']:g} s")
    evidence.set_xticks([step["angle"] for step in updates])
    posterior.set(xlabel=r"Friction coefficient $\mu$", ylabel="Probability",
                  title="(b) Friction beliefs after exposure", ylim=(0, None))
    posterior.legend(loc="best", fontsize=8)
    return fig


def held_out_figure(scenes, report, groups):
    test = [i for i, scene in enumerate(scenes) if scene["split"] == "test"]
    trials = {trial["id"]: trial for trial in report["trials"]}
    fig, ax = plt.subplots(figsize=(3.25, 3.2), layout="constrained")
    rng = np.random.default_rng(611)
    boot = {}
    for group, ratings in groups.items():
        n = len(ratings)
        boot[group] = ratings[rng.integers(0, n, (BOOTSTRAP_RESAMPLES, n))].mean(axis=1)
    low, high = np.quantile((boot["high"] - boot["low"])[:, test], [.025, .975], axis=0)
    rows = [trials[scenes[i]["id"]] for i in test]
    positions = np.arange(len(test))
    ax.axvline(0, ls="--", lw=.9, color=".46", label="No transfer")
    ax.hlines(positions - .12, low, high, color="black", lw=1.1)
    ax.scatter([row["observed_difference"] for row in rows], positions - .12,
               color="black", marker="o", label="Participant mean and 95% bootstrap interval", zorder=3)
    ax.scatter([row["predicted_difference"]["csm"] for row in rows], positions + .12,
               color=COLORS["low"], marker="D", label="Friction-updating CSM", zorder=3)
    ax.set_yticks(positions, [f"Tower {row['id'].split('-')[-1]}" for row in rows])
    ax.invert_yaxis()
    ax.set_xlabel("High minus low responsibility")
    fig.legend(loc="outside upper center", fontsize=8)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="?", type=Path, default=ROOT / "results" / "experiment.json")
    parser.add_argument("--responses", type=Path, default=ROOT / "responses")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "report")
    args = parser.parse_args()
    try:
        study = read_json(ROOT / "experiment" / "scenes.json")
        report = read_json(args.report)
        groups = group_ratings(args.responses, report, study["scenes"])
        figures = {
            "figure-1-ramp-stimuli": ramp_figure(study, report),
            "figure-2-tower-configurations": tower_figure(study["scenes"]),
            "figure-3-friction-update": friction_figure(report),
            "figure-4-held-out-predictions": held_out_figure(study["scenes"], report, groups),
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, figure in figures.items():
            path = args.output_dir / f"{name}.pdf"
            figure.savefig(path)
            plt.close(figure)
            print(f"Saved {path}")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Could not plot the experiment: {error}\n")


if __name__ == "__main__":
    main()
