import json
import math
import re

import numpy as np
import pandas as pd

from patterns import keywords, left_patterns, right_patterns

verticals = ["Goods", "Transport", "Realty", "Services"]


def read(path):
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    df["messages"] = df.pop("payload").map(json.loads)
    return df.to_dict("records")


def make_pattern(train):
    words = set()
    for row in train:
        price = row["target"]
        if price != "NONE" and not re.search(r"\d", price):
            words.add(price.lower())

    words = sorted(words, key=lambda word: (-len(word), word))
    spellings = "|".join(re.escape(word) for word in words)
    currency = r"руб(?:лей|ля|ль|ли)?|р|₽|\$|€|рэ"
    thousands = r"тыс(?:яч(?:и|у|а)?)?|тыщ(?:и|у|а)?|т\.? ?р\.?|тр|т|[kк]"
    millions = r"млн|миллион(?:а|ов)?|мил|мл|лям(?:а|ов)?"
    scale = rf"{thousands}|{millions}|косар(?:ей|я|ь)"
    number = r"\d+(?:(?:[.,'’]\d+)|(?:[ \xa0]\d{3}(?!\d)))*"
    multiplier = rf"(?:[ \xa0]*(?:{scale})(?![а-яa-z]))?"
    money = rf"(?:\.?[ \xa0]*(?:{currency})(?![а-яa-z]))?"

    prefix = r"\b(?:тысяч|тыщ|тыс)\s+\d+"
    large = r"(?:\d+\s*)?(?:миллион(?:а|ов)?|лям|млн|мил|м)"
    remainder = r"\s+\d{1,3}(?:\s*(?:тыс|т\.?р?))?(?!\d)"
    variants = [prefix, large + remainder, number + multiplier + money]
    if spellings:
        variants.append(rf"\b(?:{spellings})\b")
    return re.compile("|".join(variants), re.IGNORECASE)


def flags(text):
    return [bool(re.search(pattern, text)) for pattern in keywords.values()]


def log_price(text):
    number = re.sub(r"[^\d.,]", "", text).replace(",", ".")
    if not number:
        return 0
    if number.count(".") > 1 or ("." in number and len(number.split(".")[-1]) == 3):
        number = number.replace(".", "")

    value = float(number[:25])
    if re.search("мл|мил|лям", text):
        value *= 1_000_000
    elif re.search("к|т|k", text):
        value *= 1_000
    return math.log1p(value)


def seller_text(messages):
    return " ".join(m["text"].lower() for m in messages if m["side"])


def find_prices(messages, pattern):
    prices = []
    for i, message in enumerate(messages):
        if message["side"]:
            continue
        matches = list(pattern.finditer(message["text"]))
        for index, match in enumerate(matches):
            prices.append((i, index, len(matches), match))
    return prices


def context_features(row, i, count, total):
    messages = row["messages"]
    text = messages[i]["text"].lower()
    previous = messages[i - 1]["text"].lower() if i else ""
    following = messages[i + 1]["text"].lower() if i + 1 < len(messages) else ""
    context = [
        verticals.index(row["vertical"]), len(messages), i, len(messages) - i,
        len(text), count, total, len(previous), len(following),
        i > 0 and messages[i - 1]["side"],
        i + 1 < len(messages) and messages[i + 1]["side"],
    ]
    return context + flags(previous) + flags(following) + flags(text)


def price_features(messages, candidate, values, position):
    i, index, count, match = candidate
    start, end = match.span()
    text = messages[i]["text"].lower()
    price = match.group().lower()
    left = text[:start].rstrip()
    right = text[end:].lstrip()
    digits = re.sub(r"\D", "", price)
    amount = values[position]
    previous = messages[i - 1]["text"].lower() if i else ""
    following = messages[i + 1]["text"].lower() if i + 1 < len(messages) else ""

    location = [
        position, len(values) - position, index, count - index,
        start, len(text) - end, len(left), len(right),
    ]
    size = [
        len(price), len(digits), amount,
        amount == max(values), amount == min(values), amount - max(values),
    ]
    repeats = [
        price in previous, price in following,
        price in seller_text(messages[:i]), price in seller_text(messages[i + 1:]),
    ]
    spelling = [
        len(digits) - len(digits.rstrip("0")), price.isdigit(),
        bool(re.search("[а-я₽$k]", price)), "." in price, "," in price, " " in price,
        ":" in text, "%" in text, "\n" in text,
    ]
    before = [bool(re.search(p, left)) for p in left_patterns]
    after = [bool(re.match(p, right)) for p in right_patterns]
    nearby = flags(left[-24:]) + flags(right[:24])
    return location + size + repeats + spelling + before + after + nearby


def short_text(left, right):
    left = re.sub(r"\d+", "#", left.lower())
    right = re.sub(r"\d+", "#", right.lower())
    return left[-55:] + " @ " + right[:55]


def bert_text(category, lines, i, left, price, right):
    previous = " ".join(lines[:i])[-95:]
    following = " ".join(lines[i + 1 :])[:95]
    return (
        f"{category} {previous} Покупатель: {left[-115:]} "
        f"[MASK] {price} [MASK] {right[:115]} {following}"
    )


def prepare(rows, pattern):
    candidates, features, short_texts, bert_texts, labels = [], [], [], [], []
    for row_id, row in enumerate(rows):
        messages = row["messages"]
        prices = find_prices(messages, pattern)
        values = [log_price(match.group().lower()) for _, _, _, match in prices]
        lines = [
            ("Продавец: " if m["side"] else "Покупатель: ") + m["text"]
            for m in messages
        ]

        for position, candidate in enumerate(prices):
            i, index, count, match = candidate
            if index == 0:
                context = context_features(row, i, count, len(prices))
            price = match.group()
            left = messages[i]["text"][: match.start()]
            right = messages[i]["text"][match.end() :]

            candidates.append((row_id, price))
            features.append(
                context + price_features(messages, candidate, values, position)
            )
            short_texts.append(short_text(left, right))
            bert_texts.append(bert_text(row["vertical"], lines, i, left, price, right))
            if "target" in row:
                labels.append(int(price == row["target"]))

    return {
        "candidates": candidates,
        "features": np.array(features, dtype=np.float32),
        "short_texts": short_texts,
        "bert_texts": bert_texts,
        "labels": labels,
    }
