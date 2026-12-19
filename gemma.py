from pathlib import Path

from ollama import Client

client = Client(host="http://127.0.0.1:11434", trust_env=False, timeout=600)
model = "gemma4:12b"
prompt = Path(__file__).with_name("prompt.txt").read_text(encoding="utf-8-sig").strip()
BUYER = "П"
SELLER = "С"


def check_model():
    try:
        models = client.list().models
    except ConnectionError:
        raise SystemExit("Запусти Ollama на 127.0.0.1:11434") from None
    if model not in [item.model for item in models]:
        raise SystemExit("Выполни ollama pull gemma4:12b")


def call(dialog):
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": dialog},
    ]
    for size in [4096, 8192, 16384]:
        result = client.chat(
            model=model,
            messages=messages,
            think=False,
            keep_alive="10m",
            options={
                "num_ctx": size,
                "num_predict": 32,
                "temperature": 0,
                "seed": 42,
                "stop": ["\n"],
            },
        )
        if (result.prompt_eval_count or 0) < size - 50:
            break
    return result.message.content.strip()


def infer(row):
    lines = [row["vertical"]]
    buyer_texts = []
    for message in row["messages"]:
        role = SELLER if message["side"] else BUYER
        lines.append(f"{role}: {message['text']}")
        if role == BUYER:
            buyer_texts.append(message["text"])

    dialog = "\n".join(lines) + "\nОтвет:"
    for _ in range(2):
        answer = call(dialog)
        if answer == "NONE" or (answer and any(answer in text for text in buyer_texts)):
            return answer
        dialog += "\nПроверь формат. Верни только точную подстроку из сообщения покупателя либо NONE. Ответ:"
    return "NONE"
