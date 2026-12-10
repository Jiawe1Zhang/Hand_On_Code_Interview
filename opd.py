import torch
import torch.nn as nn


class tinyllm():
    def __init__(self, dim=32, vocab_size=64):
        super().__init__
        self.embedding = nn.embbedding(dim, vocab_size)
        self.gru = nn.gru(dim, dim)
        self.fc = nn.linear(dim, vocab_size)

    def forward():



if   == "__main__":

