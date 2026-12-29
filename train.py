
import os
import re
import json
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from model import RumaNeuralNetwork


# ==========================================
# RUMA AI - TRAINING ENGINE 1.0
# ==========================================

TRAINING_FILE = "ruma_training.jsonl"
OUTPUT_DIR = "ruma_output"

VOCAB_FILE = os.path.join(OUTPUT_DIR, "ruma_vocabulary.json")
MODEL_FILE = os.path.join(OUTPUT_DIR, "ruma_model.pt")

BLOCK_SIZE = 32
BATCH_SIZE = 8
EPOCHS = 20
LEARNING_RATE = 0.001

EMBEDDING_DIM = 128
HIDDEN_SIZE = 256

PAD = "<PAD>"
UNK = "<UNK>"
BOS = "<BOS>"
EOS = "<EOS>"


# ==========================================
# 1. TOKENIZER
# ==========================================

def tokenize(text):
    return re.findall(
        r"\w+|[^\w\s]",
        str(text).lower(),
        flags=re.UNICODE
    )


# ==========================================
# 2. READ TRAINING DATA
# ==========================================

def load_training_texts():

    if not os.path.exists(TRAINING_FILE):
        raise FileNotFoundError(
            f"Ba a samu {TRAINING_FILE} ba."
        )

    texts = []

    with open(
        TRAINING_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, 1):

            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                print("An tsallake layi:", line_number)
                continue

            for key in ("text", "question", "answer"):

                value = item.get(key)

                if isinstance(value, str) and value.strip():
                    texts.append(value)

    if not texts:
        raise ValueError("Babu rubutun horo mai inganci.")

    return texts


# ==========================================
# 3. BUILD VOCABULARY
# ==========================================

def build_vocabulary(texts):

    vocabulary = {
        PAD: 0,
        UNK: 1,
        BOS: 2,
        EOS: 3
    }

    for text in texts:

        for token in tokenize(text):

            if token not in vocabulary:
                vocabulary[token] = len(vocabulary)

    return vocabulary


# ==========================================
# 4. PREPARE TRAINING SEQUENCES
# ==========================================

class RumaDataset(Dataset):

    def __init__(self, texts, vocabulary):

        self.examples = []

        for text in texts:

            tokens = tokenize(text)

            ids = [vocabulary[BOS]]

            ids.extend(
                vocabulary.get(token, vocabulary[UNK])
                for token in tokens
            )

            ids.append(vocabulary[EOS])

            # Create overlapping training windows
            start = 0

            while start < len(ids) - 1:

                chunk = ids[start:start + BLOCK_SIZE + 1]

                if len(chunk) >= 2:
                    self.examples.append(chunk)

                start += BLOCK_SIZE

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):

        chunk = self.examples[index]

        input_ids = chunk[:-1]
        target_ids = chunk[1:]

        input_ids = input_ids[:BLOCK_SIZE]
        target_ids = target_ids[:BLOCK_SIZE]

        while len(input_ids) < BLOCK_SIZE:
            input_ids.append(0)
            target_ids.append(-100)

        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(target_ids, dtype=torch.long)
        )


# ==========================================
# 5. TRAIN MODEL
# ==========================================

def train_ruma():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    torch.manual_seed(42)
    random.seed(42)

    texts = load_training_texts()

    vocabulary = build_vocabulary(texts)

    with open(
        VOCAB_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            vocabulary,
            file,
            ensure_ascii=False,
            indent=2
        )

    dataset = RumaDataset(texts, vocabulary)

    if len(dataset) == 0:
        raise ValueError("Babu isassun misalan horo.")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    device = torch.device("cpu")

    model = RumaNeuralNetwork(
        vocab_size=len(vocabulary),
        embedding_dim=EMBEDDING_DIM,
        hidden_size=HIDDEN_SIZE
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    loss_function = nn.CrossEntropyLoss(
        ignore_index=-100
    )

    print("RUMA AI TRAINING STARTED")
    print("Training texts:", len(texts))
    print("Vocabulary:", len(vocabulary))
    print("Training examples:", len(dataset))

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0
        batches = 0

        for inputs, targets in loader:

            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            logits = model(inputs)

            loss = loss_function(
                logits.reshape(-1, len(vocabulary)),
                targets.reshape(-1)
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += loss.item()
            batches += 1

        average_loss = total_loss / max(batches, 1)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"- Loss: {average_loss:.4f}"
        )

    torch.save(
        {
            "model_state": model.state_dict(),
            "vocabulary": vocabulary,
            "embedding_dim": EMBEDDING_DIM,
            "hidden_size": HIDDEN_SIZE,
            "block_size": BLOCK_SIZE
        },
        MODEL_FILE
    )

    print("RUMA AI TRAINING COMPLETED")
    print("Model saved:", MODEL_FILE)


if __name__ == "__main__":
    train_ruma()
