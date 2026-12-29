
import os
import re
import json
import torch

from model import RumaNeuralNetwork


MODEL_FILE = "ruma_output/ruma_model.pt"


def tokenize(text):
    return re.findall(
        r"\w+|[^\w\s]",
        text.lower(),
        flags=re.UNICODE
    )


class RumaChat:

    def __init__(self):

        if not os.path.exists(MODEL_FILE):
            raise FileNotFoundError(
                "Ba a samu RUMA AI model ba."
            )

        checkpoint = torch.load(
            MODEL_FILE,
            map_location="cpu",
            weights_only=True
        )

        self.vocabulary = checkpoint["vocabulary"]
        self.reverse_vocab = {
            value: key
            for key, value in self.vocabulary.items()
        }

        self.model = RumaNeuralNetwork(
            vocab_size=len(self.vocabulary),
            embedding_dim=checkpoint["embedding_dim"],
            hidden_size=checkpoint["hidden_size"]
        )

        self.model.load_state_dict(
            checkpoint["model_state"]
        )

        self.model.eval()

    def generate(self, prompt, max_tokens=40):

        tokens = tokenize(prompt)

        ids = [
            self.vocabulary["<BOS>"]
        ]

        ids.extend(
            self.vocabulary.get(
                token,
                self.vocabulary["<UNK>"]
            )
            for token in tokens
        )

        generated = []

        with torch.no_grad():

            for _ in range(max_tokens):

                input_ids = torch.tensor(
                    [ids[-32:]],
                    dtype=torch.long
                )

                logits = self.model(input_ids)

                next_logits = logits[0, -1, :]

                next_id = int(
                    torch.argmax(next_logits).item()
                )

                next_token = self.reverse_vocab.get(
                    next_id,
                    "<UNK>"
                )

                if next_token == "<EOS>":
                    break

                if next_token in ("<PAD>", "<BOS>"):
                    break

                generated.append(next_token)
                ids.append(next_id)

        answer = " ".join(generated)

        return prompt + " " + answer


if __name__ == "__main__":

    ai = RumaChat()

    print("RUMA AI is ready.")
    print("Rubuta /exit domin fita.")

    while True:

        question = input("\nKai: ")

        if question.lower() == "/exit":
            break

        print("RUMA AI:", ai.generate(question))
