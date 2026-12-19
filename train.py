import random

import numpy as np
import torch
from datasets import Dataset
from torch import nn
from torch.utils.data import BatchSampler, DataLoader
from transformers import AutoModel, AutoTokenizer, DataCollatorWithPadding

MODEL = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"


def make_loader(data, tokenizer, training=False):
    tokens = tokenizer(
        data["bert_texts"], max_length=160, truncation=True, return_token_type_ids=False
    )
    lengths = np.array([len(ids) for ids in tokens["input_ids"]])
    if training:
        tokens["labels"] = data["labels"]
        lengths = lengths * [random.uniform(0.9, 1.1) for _ in lengths]

    order = lengths.argsort(kind="stable")
    batches = list(BatchSampler(order.tolist(), batch_size=80, drop_last=False))
    if training:
        random.shuffle(batches)

    loader = DataLoader(
        Dataset.from_dict(tokens),
        batch_sampler=batches,
        collate_fn=DataCollatorWithPadding(tokenizer),
        generator=torch.Generator().manual_seed(42),
    )
    return loader, order


class PriceModel(nn.Module):
    def __init__(self, tokenizer):
        super().__init__()
        self.bert = AutoModel.from_pretrained(MODEL, revision=REVISION)
        self.classifier = nn.Linear(2 * self.bert.config.hidden_size, 1)
        self.mask_id = tokenizer.mask_token_id

    def forward(self, input_ids, attention_mask):
        output = self.bert(input_ids, attention_mask=attention_mask)
        hidden = output.last_hidden_state
        positions = (input_ids == self.mask_id).long().argmax(dim=1)
        rows = torch.arange(len(input_ids), device=input_ids.device)
        cls = hidden[:, 0]
        mask = hidden[rows, positions]
        features = torch.cat([cls, mask], dim=1)
        return self.classifier(features).flatten().float()


@torch.no_grad()
def predict(model, tokenizer, data):
    model.eval()
    loader, order = make_loader(data, tokenizer)
    scores = []
    for batch in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**batch.to("cuda"))
        scores.extend(logits.sigmoid().tolist())

    return np.array(scores)[order.argsort()]


def train_bert(train, val, test):
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = PriceModel(tokenizer).cuda()
    loader, _ = make_loader(train, tokenizer, training=True)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.bert.parameters(), "lr": 5e-5},
            {"params": model.classifier.parameters(), "lr": 5e-4},
        ],
        fused=True,
    )
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for batch in loader:
        batch = batch.to("cuda")
        labels = batch.pop("labels").float()
        optimizer.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(model(**batch), labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.bert.parameters(), 1.0)
        optimizer.step()

    return predict(model, tokenizer, val), predict(model, tokenizer, test)
