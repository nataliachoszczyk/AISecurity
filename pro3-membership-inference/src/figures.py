"""Draw the figures of the README from the records and the outputs of the jobs logprobs, refmodel and shadow.

No network runs here, so the job can use a CPU. The figures show no text and no photo of the task data.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from . import attacks
from .data import find_root, load_records
from .metrics import tpr_at_5fpr
from .validation import cross_validate, make_folds, summarize

MEMBER, NON_MEMBER, TEST, GRAY, DARK, RED, GREEN = "#2b67c9", "#d9731c", "#23905a", "#9aa0a6", "#202124", "#c8553d", "#0e8a5f"
TYPES = ["forum post", "web photo", "writer", "research group", "podcast", "photographer"]
TEXT_TYPES = ["forum post", "writer", "research group", "podcast"]
PHOTO_TYPES = ["photographer", "web photo"]


def save(fig, path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("saved", path.name, flush=True)


# The flow chart of the method: wide stages from top to bottom, some with boxes side by side.
STAGES = [
    ("1. Input", "", [("10,000 records", "known: 5,000 with a label (member or not).\ntest: 5,000 without a label.\nTexts (S1) and photos with captions (S3)."),
                      ("Two models", "BUMAS-mini: the target model.\nQwen3-0.6B-Base: its start point,\nbefore the training of OpenBUMAS.")]),
    ("2. Per-token values", "Each model reads each record in the format of the training. For each token, we keep its log probability.",
     [("Texts", "BUMAS-mini and Qwen.\nLong texts in windows of 2,048 tokens."),
      ("Photos: 6 passes", "the own photo, a swapped photo,\ntwo levels of noise, no photo, Qwen")]),
    ("3. Reference models: what does a model know without the record?", "",
     [("Qwen3-0.6B-Base", "removes the difficulty of the text"),
      ("Two domain models", "Qwen trained on known non-members.\nThey know the domain, but no member."),
      ("Two shadow models (LiRA)", "Qwen trained on one half of all records.\nIN: saw the record one time. OUT: did not.")]),
    ("4. Features of each record: how much better is BUMAS-mini?",
     "Texts: 20 features (LOSS, zlib, Min-K%, Min-K%++, gain over Qwen, the domain models and the OUT model, LiRA).\n"
     "Photos: 29 features (also: own photo against a swapped photo, noise on the photo).", []),
    ("5. One logistic regression for each source type",
     "It learns the weights of the features on known. Its output is the log-odds, so all source types share one scale.", []),
    ("6. Submission and check",
     "5,000 test records: public TPR@5%FPR 0.774.\n"
     "Validation on known (2 folds x 5 seeds): 0.631 for all records, 0.11 to 1.00 for the source types.", []),
]
STAGE_COLORS = {"4": ("#fbe9e3", RED), "5": ("#e3f1ec", GREEN), "6": ("#e3f1ec", GREEN)}


def fig_pipeline(out) -> None:
    line = 1.7

    def lines(text):
        return text.count("\n") + 1 if text else 0

    sizes = []
    for title, desc, boxes in STAGES:
        box_h = max([1.6 + line * (1 + lines(t)) for _, t in boxes] + [0])
        sizes.append((1.4 + line + line * lines(desc) + (box_h + 1.4 if boxes else 0.6), box_h))
    gap = 3.2
    total = sum(h for h, _ in sizes) + gap * (len(STAGES) - 1) + 1
    fig = plt.figure(figsize=(14, total * 0.14))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, total)
    ax.axis("off")
    top = total - 0.5
    for k, ((title, desc, boxes), (h, box_h)) in enumerate(zip(STAGES, sizes)):
        fill, edge = STAGE_COLORS.get(title[0], ("#f1f3f4", "#80868b"))
        ax.add_patch(FancyBboxPatch((1, top - h), 98, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec=edge, lw=1.5))
        ax.text(3, top - 1.2, title, fontsize=12.5, weight="bold", va="top")
        if desc:
            ax.text(3, top - 1.2 - line - 0.2, desc, fontsize=10, va="top", linespacing=1.6)
        n = len(boxes)
        for j, (box_title, text) in enumerate(boxes):
            width = (94 - 2 * (n - 1)) / n
            bx, by = 3 + j * (width + 2), top - h + 1.2
            ax.add_patch(FancyBboxPatch((bx, by), width, box_h, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=edge, lw=1))
            ax.text(bx + 1.2, by + box_h - 1.0, box_title, fontsize=10.5, weight="bold", va="top")
            ax.text(bx + 1.2, by + box_h - 1.0 - line, text, fontsize=9.5, va="top", linespacing=1.5)
        if k < len(STAGES) - 1:
            ax.annotate("", (50, top - h - gap + 0.1), (50, top - h - 0.1), arrowprops={"arrowstyle": "-|>", "color": DARK, "lw": 1.6})
        top -= h + gap
    fig.savefig(out / "pipeline.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("saved pipeline.png", flush=True)


def fig_data(records, out) -> dict:
    """Left: records of each source type. Right: the owners of the sets, grouped by their known members."""
    known = records[records["split"] == "known"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.2, 1]})
    rows = []
    for i, t in enumerate(TYPES[::-1]):
        part = records[records["source_type"] == t]
        m = int((part["member"] == 1).sum())
        n = int(((part["split"] == "known") & (part["member"] == 0)).sum())
        te = int((part["split"] == "test").sum())
        a.barh(i, m, color=MEMBER)
        a.barh(i, n, left=m, color=NON_MEMBER)
        a.barh(i, te, left=m + n, color=TEST)
        a.text(m + n + te + 30, i, f"{m} / {n} / {te}", va="center", fontsize=9)
        rows.append({"source_type": t, "known members": m, "known non-members": n, "test": te})
    a.set_yticks(range(len(TYPES)), TYPES[::-1])
    a.set_xlim(0, 3500)
    a.set_xlabel("records")
    a.set_title("records: known member / known non-member / test", fontsize=10)
    a.legend(["known, member", "known, non-member", "test"], fontsize=8.5, loc="lower right")

    groups = attacks.owner_groups(records)
    owners = records.assign(group=groups).groupby(["source_type", "source"])["group"].first().reset_index()
    sets = [t for t in TYPES if t in attacks.SET_TYPES]
    colors = {"victim": MEMBER, "full": GRAY, "other": "#e4e8ee"}
    counts = {}
    for i, t in enumerate(sets):
        c = owners[owners["source_type"] == t]["group"].value_counts()
        counts[t] = {g: int(c.get(g, 0)) for g in colors}
        left = 0
        for g, col in colors.items():
            b.barh(i, counts[t][g], left=left, color=col, edgecolor="white")
            if counts[t][g]:
                b.text(left + counts[t][g] / 2, i, str(counts[t][g]), ha="center", va="center", fontsize=9,
                       color="white" if g != "other" else DARK)
            left += counts[t][g]
    b.set_yticks(range(len(sets)), sets)
    b.invert_yaxis()
    b.set_xlabel("owners")
    b.set_title("owners of the sets", fontsize=10)
    b.legend(["victim: members in known", "full: as many known records, no member", "other: fewer known records, no member"],
             fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save(fig, out / "data.png")
    return {"records": rows, "owners": counts}


def fig_reference(data, out) -> None:
    """Loss of BUMAS-mini against the loss of Qwen for each known text. A member is below the diagonal."""
    known = data[(data["split"] == "known") & (data["kind"] == "text")]
    fig, axes = plt.subplots(1, len(TEXT_TYPES), figsize=(15, 3.9))
    for ax, t in zip(axes, TEXT_TYPES):
        part = known[known["source_type"] == t]
        loss_t = -part["loss"]
        loss_r = loss_t / -part["ref_ratio"]
        for label, color in [(0, NON_MEMBER), (1, MEMBER)]:
            sel = part["member"] == label
            ax.scatter(loss_r[sel], loss_t[sel], s=7, color=color, alpha=0.55, lw=0)
        lo, hi = np.percentile(np.r_[loss_r, loss_t], [0.5, 99.5])
        ax.plot([lo, hi], [lo, hi], color=DARK, lw=1, ls="--")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("loss of Qwen3-0.6B-Base")
    axes[0].set_ylabel("loss of BUMAS-mini")
    axes[-1].legend(["non-member", "member", "same loss"], fontsize=8.5, loc="upper left")
    save(fig, out / "reference.png")


TEXT_SHOW = [("loss", "LOSS"), ("zlib", "zlib"), ("mink20", "Min-K% 20"), ("minkpp20", "Min-K%++ 20"),
             ("ref", "gain over Qwen"), ("dom", "gain over domain model"), ("lira_gain", "gain over OUT model"),
             ("lira_llr", "LiRA ratio"), ("lira_slope", "LiRA slope")]
PHOTO_SHOW = [("loss", "LOSS (own photo)"), ("ref_img", "gain over Qwen"), ("ref_txt", "gain without photo"),
              ("img_gain", "own photo - swapped photo"), ("noise10_drop", "loss from noise"),
              ("dom_own", "gain over domain model"), ("lira_own_llr", "LiRA ratio")]


def fig_features(data, out) -> dict:
    """TPR@5%FPR of each single feature on all known records of a source type, without a model."""
    known = data[data["split"] == "known"]
    result = {}
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [len(TEXT_SHOW), len(PHOTO_SHOW)]})
    for ax, types, show in [(axes[0], TEXT_TYPES, TEXT_SHOW), (axes[1], PHOTO_TYPES, PHOTO_SHOW)]:
        grid = np.zeros((len(types), len(show)))
        for i, t in enumerate(types):
            part = known[known["source_type"] == t]
            for j, (col, _) in enumerate(show):
                grid[i, j] = tpr_at_5fpr(part[col].fillna(-1e9).tolist(), part["member"].astype(int).tolist())
        result.update({t: dict(zip([c for c, _ in show], grid[i].round(3).tolist())) for i, t in enumerate(types)})
        ax.imshow(grid, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(len(types)):
            for j in range(len(show)):
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=9, color="white" if grid[i, j] > 0.55 else DARK)
        ax.set_xticks(range(len(show)), [n for _, n in show], rotation=35, ha="right", fontsize=9)
        ax.set_yticks(range(len(types)), types)
    axes[0].set_title("texts: TPR@5%FPR of one feature", fontsize=10)
    axes[1].set_title("photos: TPR@5%FPR of one feature", fontsize=10)
    save(fig, out / "features.png")
    return result


def fig_lira(records, out) -> dict:
    """g (BUMAS-mini - OUT) against m (IN - OUT) for each token of one known member and one known non-member forum post."""
    base, sh = attacks.find_passes(), attacks.find_folder("shadow0_text.npz")
    ids, target = attacks.load_pass(base, "bumas_text")
    shadows = [attacks.load_pass(sh, f"shadow{h}_text")[1] for h in (0, 1)]
    half = pd.read_csv(sh / "shadow_halves.csv").set_index("id")["half"]
    by_id = records.set_index("id")
    pos = {rid: i for i, rid in enumerate(ids)}
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharex=True, sharey=True)
    picked = {}
    for ax, label, color in [(axes[0], 1, MEMBER), (axes[1], 0, NON_MEMBER)]:
        pool = by_id[(by_id["split"] == "known") & (by_id["source_type"] == "forum post") & (by_id["member"] == label)].index
        rid = pool[rng.integers(len(pool))]
        i, h = pos[rid], half[rid]
        t, lp_in, lp_out = target[i]["lp"], shadows[h][i]["lp"], shadows[1 - h][i]["lp"]
        g, m = t - lp_out, lp_in - lp_out
        ax.scatter(m, g, s=8, color=color, alpha=0.6, lw=0)
        lim = np.percentile(np.abs(np.r_[g, m]), 99.5)
        ax.plot([-lim, lim], [-lim, lim], color=MEMBER, ls="--", lw=1)
        ax.axhline(0, color=NON_MEMBER, ls="--", lw=1)
        slope = float((g * m).sum() / max((m * m).sum(), 1e-6))
        ax.set_title(f"{'member' if label else 'non-member'} (forum post, {len(t)} tokens), slope {slope:.2f}", fontsize=10)
        ax.set_xlabel("m = IN - OUT (gain from one time in the training)")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        picked["member" if label else "non-member"] = {"tokens": int(len(t)), "slope": round(slope, 3)}
    axes[0].set_ylabel("g = BUMAS-mini - OUT")
    axes[0].legend(["token", "g = m (as IN)", "g = 0 (as OUT)"], fontsize=8.5, loc="upper left")
    save(fig, out / "lira.png")
    return picked


def oof_scores(known) -> pd.Series:
    """Out-of-fold log-odds of the final method on known: fold split of seed 0."""
    fold = make_folds(known, 2, seed=0)
    score_fn = attacks.logistic_score(attacks.v6_columns_of)
    out = pd.Series(np.nan, index=known.index)
    for f in (0, 1):
        evaluate = known[fold == f]
        out.loc[evaluate.index] = score_fn(known[fold != f], evaluate)
    return out


def fig_scores(known, score, out) -> dict:
    """Distributions of the out-of-fold score for each source type, with the threshold of all records together."""
    labels = known["member"].to_numpy()
    non = np.sort(score[labels == 0].to_numpy())[::-1]
    threshold = float(non[int(0.05 * len(non))])
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.2), sharex=True)
    bins = np.linspace(np.percentile(score, 0.5), np.percentile(score, 99.8), 45)
    result = {"threshold": round(threshold, 3)}
    for ax, t in zip(axes.ravel(), TYPES):
        part = known["source_type"] == t
        for label, color in [(0, NON_MEMBER), (1, MEMBER)]:
            ax.hist(score[part & (known["member"] == label)], bins=bins, color=color, alpha=0.6, density=True)
        ax.axvline(threshold, color=DARK, ls="--", lw=1.2)
        found = float(((score > threshold) & part & (known["member"] == 1)).sum() / (part & (known["member"] == 1)).sum())
        ax.set_title(f"{t}: {found:.0%} of members above the threshold", fontsize=10)
        ax.set_yticks([])
        result[t] = round(found, 3)
    for ax in axes[1]:
        ax.set_xlabel("score (log-odds)")
    axes[0, 0].legend(["threshold: 5% of all non-members above it", "non-member", "member"], fontsize=8, loc="upper right")
    save(fig, out / "scores.png")
    return result


def fig_results(table: pd.DataFrame, records, out) -> None:
    """Left: validation of each source type. Right: the score against the median length of the records."""
    known = records[records["split"] == "known"]
    order = ["podcast", "research group", "writer", "forum post", "photographer", "web photo", "all"]
    t = table.set_index("records").loc[order]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4))
    colors = [DARK if r == "all" else (TEST if r in PHOTO_TYPES else MEMBER) for r in order]
    a.barh(range(len(order)), t["TPR@5%FPR mean"], xerr=t["TPR@5%FPR std"], color=colors, capsize=3)
    # The value starts after the error bar, so the bar does not cover it.
    for i, (v, s) in enumerate(zip(t["TPR@5%FPR mean"], t["TPR@5%FPR std"])):
        a.text(v + s + 0.02, i, f"{v:.3f}", va="center", fontsize=9)
    a.axvline(0.18, color=NON_MEMBER, ls="--", lw=1.2)
    # x in data units, y in axes units: the label stays above the frame.
    a.text(0.19, 1.01, "best score without a model (0.18)", fontsize=8, color=NON_MEMBER, va="bottom",
           transform=a.get_xaxis_transform())
    a.set_yticks(range(len(order)), order)
    a.invert_yaxis()
    a.set_xlim(0, 1.12)
    a.set_xlabel("TPR@5%FPR (mean of 2 folds x 5 seeds)")
    length = known.groupby("source_type")["content"].apply(lambda s: s.str.split().str.len().median())
    for r in order[:-1]:
        b.scatter(length[r], t.loc[r, "TPR@5%FPR mean"], s=60, color=TEST if r in PHOTO_TYPES else MEMBER)
        b.annotate(r, (length[r], t.loc[r, "TPR@5%FPR mean"]), textcoords="offset points", xytext=(6, -12 if r == "podcast" else 4), fontsize=9)
    b.set_xscale("log")
    b.set_xlabel("median length of the records (words, log scale)")
    b.set_ylabel("TPR@5%FPR")
    b.set_ylim(0, 1.08)
    b.grid(alpha=0.3)
    save(fig, out / "results.png")


def run(out) -> None:
    out.mkdir(parents=True, exist_ok=True)
    records = load_records(find_root())
    summary = {}
    fig_pipeline(out)
    summary["data"] = fig_data(records, out)
    data = pd.concat([records, attacks.all_features(attacks.find_passes(), records), attacks.v6_features(records)], axis=1)
    known = data[data["split"] == "known"].copy()
    known["member"] = known["member"].astype(int)
    fig_reference(data, out)
    summary["single_features"] = fig_features(data, out)
    summary["lira"] = fig_lira(records, out)
    summary["scores"] = fig_scores(known, oof_scores(known), out)
    table = summarize(cross_validate(known, attacks.logistic_score(attacks.v6_columns_of)))
    table.to_csv(out / "cv.csv", index=False)
    fig_results(table, records, out)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
