
import torch
import torch.nn as nn


# ==========================================
# RUMA AI - NEURAL LANGUAGE MODEL
# ==========================================

class RumaNeuralNetwork(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_size=256
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.output = nn.Linear(
            hidden_size,
            vocab_size
        )

    def forward(self, input_ids):

        embedded = self.embedding(input_ids)

        output, hidden = self.gru(embedded)

        logits = self.output(output)

        return logits


# ==========================================
# SAVE MODEL
# ==========================================

def save_ruma_model(model, path="ruma_model.pt"):

    torch.save(
        model.state_dict(),
        path
    )

    return "RUMA AI model saved successfully."


# ==========================================
# LOAD MODEL
# ==========================================

def load_ruma_model(
    vocab_size,
    path="ruma_model.pt"
):

    model = RumaNeuralNetwork(vocab_size)

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state)

    model.eval()

    return model
