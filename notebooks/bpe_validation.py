"""Evaluate trained byte-level BPE tokenizers using one shared validation split.

In the notebook where your tokenizers are already in memory, run

    import bpe_validation as bpe
    results = bpe.evaluate(tokenizers_dict, pilot_tokenizers, val_clean)
    display(results.round(4))
    fig = bpe.plot_metrics(results)
    display(bpe.compare_training_sizes(results).round(4))

If the module is outside the notebook's working directory, use %run on the
file's path instead, then call evaluate and plot_metrics without the prefix.
"""
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

# The word test below follows the original pilot's spelling and whitespace rules.
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
METRICS = [
    "Word fertility", "Fragmentation (%)", "Mean tokens",
    "Over 512 (%)", "Chars/token",
]


def _lengths(tok, texts, batch_size):
    """Bound memory by releasing each batch's Encoding objects after counting."""
    counts = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        encodings = tok.encode_batch(batch, add_special_tokens=False)
        counts.extend(len(e.ids) for e in encodings)
    return np.asarray(counts, dtype=np.int64)


def evaluate(tokenizers_dict, pilot_tokenizers, val_clean,
             vocab_sizes=(2048, 3072, 4096), batch_size=256):
    """Return one row per tokenizer. Assumes deterministic, unpadded BPE.

    Keys are vocab sizes for the 10k dictionary, and (stories, vocab) for
    the other two. Tokenizers are only used for encoding. No fitting occurs.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    candidates = {}
    for n in (10_000, 100_000, 300_000):
        for v in vocab_sizes:
            source = tokenizers_dict if n == 10_000 else pilot_tokenizers
            key = v if n == 10_000 else (n, v)
            if key not in source:
                raise KeyError(f"Missing {n:,}-story tokenizer for {v:,} tokens. "
                               f"Available keys: {list(source)}")
            tok = source[key]
            if getattr(tok, "truncation", None) or getattr(tok, "padding", None):
                raise ValueError(f"Disable padding and truncation on {(n, v)} before scoring.")
            candidates[n, v] = tok

    texts = list(val_clean["text"])
    total_chars = sum(map(len, texts))
    whitespace_words = sum(len(t.split()) for t in texts)
    frequencies = Counter(word for t in texts for word in WORD.findall(t))
    if not frequencies:
        raise ValueError("Validation data contains no matching English words.")
    # Encode each distinct spelling once with one leading space. The weights
    # preserve repeated occurrences, case, and contractions in the original pilot.
    words = [" " + w for w in frequencies]
    weights = np.asarray(list(frequencies.values()), dtype=np.int64)
    print(f"{len(texts):,} validation stories, {weights.sum():,} word occurrences, "
          f"{len(words):,} distinct spellings")
    rows = []
    for (n, v), tok in candidates.items():
        print(f"Evaluating {n:,} stories / {v:,} vocabulary", flush=True)
        text_counts = _lengths(tok, texts, batch_size)
        word_counts = _lengths(tok, words, batch_size)
        # Reserve exactly one EOS per story, as in the original evaluation.
        # Ratios for the raw text exclude EOS. No BOS is added.
        lengths = text_counts + 1
        rows.append({
            "Train stories": n,
            "Target vocab": v,
            "Actual vocab": tok.get_vocab_size(),
            "Word fertility": np.average(word_counts, weights=weights),
            "Fragmentation (%)": 100 * np.average(word_counts > 1, weights=weights),
            "Mean tokens": lengths.mean(),
            "Over 512 (%)": 100 * np.mean(lengths > 512),
            "Chars/token": total_chars / text_counts.sum(),
            "Tokens/word": text_counts.sum() / whitespace_words,
            "Median tokens": np.median(lengths),
            "Std tokens": lengths.std(),
            "P95 tokens": np.percentile(lengths, 95),
            "Max tokens": lengths.max(),
            "Over 512 count": (lengths > 512).sum(),
            "Validation stories": len(texts),
        })
    return pd.DataFrame(rows)


def compare_training_sizes(results, start=100_000, end=300_000):
    """Return end minus start for each vocabulary. Percentage changes are in pp."""
    def scores(n):
        subset = results.loc[results["Train stories"] == n]
        if subset.empty:
            raise ValueError(f"No scores for {n:,} training stories.")
        return subset.set_index("Target vocab")[METRICS]

    delta = scores(end) - scores(start)
    return delta.rename(columns=lambda c: c.replace("(%)", "(pp)"))


def plot_metrics(results, relative_to=None):
    """Draw five panels. Set relative_to=10000 for differences from the 10k pilot."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), layout="constrained")
    colors = ["#235C9F", "#C45217", "#007A63"]
    styles = ["-", "--", ":"]
    markers = ["o", "s", "^"]
    title = "TinyStories   /   BPE validation"
    if relative_to is not None:
        title += f"   /   Change from {relative_to:,} training stories"
    fig.suptitle(title, fontsize=17, fontweight="bold", color="#182E4A")
    for ax, metric in zip(axes.flat, METRICS):
        scores = results.pivot(index="Target vocab", columns="Train stories",
                               values=metric).sort_index()
        label = metric
        if relative_to is not None:
            scores = scores.sub(scores[relative_to], axis=0)
            label = metric.replace("(%)", "(pp)")
        for i, n in enumerate(scores.columns):
            ax.plot(scores.index, scores[n], color=colors[i], ls=styles[i],
                    marker=markers[i], lw=2, ms=[12, 8, 5][i],
                    markerfacecolor="white" if i < 2 else colors[i],
                    markeredgewidth=1.6, label=f"{n:,} stories")
        ax.set_title(label, loc="left", fontweight="bold", pad=9, color="#182E4A")
        ax.set_xticks(scores.index, [f"{v:,}" for v in scores.index])
        ax.set_xlabel("Target vocabulary size")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.grid(axis="y", color="#D9E1EA", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.1, y=0.14)
    key = axes.flat[-1]
    key.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    key.legend(handles, labels, title="BPE training corpus", loc="upper left",
               frameon=False, fontsize=11, title_fontsize=12, handlelength=3)
    note = ("Differences are relative to the baseline.\npp = percentage points."
            if relative_to is not None else
            "Story lengths include one EOS.\nCharacter counts exclude EOS.")
    key.text(0.03, 0.36, f'{int(results["Validation stories"].iloc[0]):,} validation stories'
             + "\n" + note, transform=key.transAxes, va="top", color="#3D5065", linespacing=1.6)
    return fig
