import pandas as pd

from features import verticals


def choose(rows, candidates, scores):
    table = pd.DataFrame(candidates, columns=["row", "price"])
    table["score"] = scores
    winners = table.loc[table.groupby("row")["score"].idxmax()]
    answers = ["NONE"] * len(rows)
    best = [0.0] * len(rows)
    for winner in winners.itertuples():
        i = winner.row
        best[i] = winner.score
        threshold = 0.25 if rows[i]["vertical"] == "Services" else 0.39
        if winner.score >= threshold:
            answers[i] = winner.price
    return answers, best


def evaluate(rows, answers):
    df = pd.DataFrame(rows, columns=["vertical", "target"])
    df["answer"] = answers
    df["predicted"] = df.answer != "NONE"
    df["actual"] = df.target != "NONE"
    df["correct"] = df.predicted & (df.answer == df.target)
    counts = df.groupby("vertical")[["predicted", "actual", "correct"]].sum()
    f1 = 2 * counts.correct / (counts.predicted + counts.actual)
    result = f1.reindex(verticals).fillna(0)
    result["Macro-F1"] = result.mean()
    return result.round(5).to_dict()
