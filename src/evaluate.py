"""Evaluation of baseline vs. fine-tuned poems.

Three sub-commands:
    adherence  automatic check: share of poems with the requested number of verses
    make-sheet build a blind human-evaluation sheet (10 poems per model, shuffled)
               and a separate key file that maps each anonymous id to its model
    score      join the filled sheet with the key and print mean scores per model

Usage:
    python src/evaluate.py adherence
    python src/evaluate.py make-sheet --n 10
    python src/evaluate.py score --sheet outputs/results/evaluation_sheet.csv
"""

import argparse
import os

import pandas as pd

import config

BASELINE_CSV = os.path.join(config.BASELINE_DIR, "baseline_poems.csv")
FINETUNED_CSV = os.path.join(config.RESULTS_DIR, "finetuned_poems.csv")
SHEET_CSV = os.path.join(config.RESULTS_DIR, "evaluation_sheet.csv")
KEY_CSV = os.path.join(config.RESULTS_DIR, "evaluation_key.csv")

# Columns the raters fill in: 1-5 scores and 0/1 checks.
SCORE_COLS = ["quality", "theme", "grammar"]
CHECK_COLS = ["rhyme_ok", "meter_ok"]


def count_verses(poem):
    """Count verses as non-empty lines (the training format puts one verse per line)."""
    return len([l for l in str(poem).split("\n") if l.strip()])


def adherence(df):
    """Return the share of rows whose verse count equals the requested count."""
    ok = df.apply(lambda r: count_verses(r["poem"]) == int(r["verses"]), axis=1)
    return ok.mean(), int(ok.sum()), len(ok)


def cmd_adherence(_args):
    """Print verse-count adherence for both models."""
    for name, path in [("baseline", BASELINE_CSV), ("fine-tuned", FINETUNED_CSV)]:
        if not os.path.exists(path):
            print(f"{name}: {path} not found")
            continue
        rate, k, n = adherence(pd.read_csv(path))
        print(f"{name}: {k}/{n} = {rate:.0%}")


def cmd_make_sheet(args):
    """Sample n poems per model on the same test ids, shuffle and anonymize them."""
    base = pd.read_csv(BASELINE_CSV)
    ft = pd.read_csv(FINETUNED_CSV)
    ids = base["id"].sample(n=args.n, random_state=config.SEED).tolist()
    rows = []
    for model_name, df in [("baseline", base), ("finetuned", ft)]:
        sub = df[df["id"].isin(ids)]
        for _, r in sub.iterrows():
            rows.append({"case_id": r["id"], "model": model_name, "theme_requested": r["theme"],
                         "meter_requested": r["meter"], "verses_requested": r["verses"], "poem": r["poem"]})
    allp = pd.DataFrame(rows).sample(frac=1, random_state=config.SEED).reset_index(drop=True)
    allp.insert(0, "sample_id", [f"S{i + 1:02d}" for i in range(len(allp))])

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    allp[["sample_id", "model", "case_id"]].to_csv(KEY_CSV, index=False, encoding="utf-8-sig")
    sheet = allp.drop(columns=["model", "case_id"])
    for c in SCORE_COLS + CHECK_COLS:
        sheet[c] = ""
    sheet.to_csv(SHEET_CSV, index=False, encoding="utf-8-sig")
    print("Sheet:", SHEET_CSV, "| key (keep hidden from raters):", KEY_CSV)


def cmd_score(args):
    """Join the filled sheet with the key and print per-model means."""
    sheet = pd.read_csv(args.sheet)
    key = pd.read_csv(args.key)
    df = sheet.merge(key, on="sample_id")
    table = df.groupby("model")[SCORE_COLS].mean().round(2)
    for c in CHECK_COLS:
        table[c + " (%)"] = (df.groupby("model")[c].mean() * 100).round(0)
    print(table.to_string())


def main():
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("adherence")
    p = sub.add_parser("make-sheet")
    p.add_argument("--n", type=int, default=10)
    p = sub.add_parser("score")
    p.add_argument("--sheet", default=SHEET_CSV)
    p.add_argument("--key", default=KEY_CSV)
    args = ap.parse_args()
    {"adherence": cmd_adherence, "make-sheet": cmd_make_sheet, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
