import sys
from pathlib import Path

import pandas as pd
import torch

from baseline import train_baseline
from evaluate import choose, evaluate
from features import make_pattern, prepare, read
from gemma import check_model, infer
from train import train_bert


def hybrid(rows, answers, scores):
    result = answers.copy()
    for i, row in enumerate(rows):
        if row["vertical"] == "Services" and 0.10 <= scores[i] <= 0.65:
            result[i] = infer(row)
    return result


def save_answers(rows, answers):
    output = pd.DataFrame(
        {
            "chat_id": [row["chat_id"] for row in rows],
            "target_price": answers,
        }
    )
    assert output.chat_id.is_unique
    assert output.target_price.str.strip().ne("").all()
    output.to_csv("answer.csv", index=False, encoding="utf-8")
    saved = pd.read_csv("answer.csv", dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(saved, output)


def main():
    folder = Path("data")
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])

    if not (folder / "train.csv").is_file():
        raise SystemExit(f"Проверь путь к CSV: {folder.resolve()}")
    if not torch.cuda.is_available():
        raise SystemExit("Для обучения RuBERT нужна CUDA")
    check_model()
    train = read(folder / "train.csv")
    val = read(folder / "val.csv")
    test = read(folder / "test.csv")

    pattern = make_pattern(train)
    train_data = prepare(train, pattern)
    val_data = prepare(val, pattern)
    test_data = prepare(test, pattern)

    print("Обучение CatBoost и логистической регрессии")
    base_val, base_test = train_baseline(train_data, val_data, test_data)
    print("Обучение RuBERT")
    bert_val, bert_test = train_bert(train_data, val_data, test_data)
    torch.cuda.empty_cache()

    val_scores = (base_val + bert_val) / 2
    answers, best = choose(val, val_data["candidates"], val_scores)
    print("Ансамбль", evaluate(val, answers))
    answers = hybrid(val, answers, best)
    print("С Gemma", evaluate(val, answers))

    test_scores = (base_test + bert_test) / 2
    answers, best = choose(test, test_data["candidates"], test_scores)
    answers = hybrid(test, answers, best)
    save_answers(test, answers)


if __name__ == "__main__":
    main()
