import torch
import torch.nn as nn


class tinyllm():
    def __init__(self, dim=32, vocab_size=128):
        super().__init__
        self.embedding = nn.embbedding(dim, vocab_size)
        self.gru = nn.GRU(dim, dim)
        self.fc = nn.linear(vocab_size, dim)

    def forward(self, x):
        x = self.embedding(x)
        out, _ = self.gru(x)   # 请看 gru 的文件夹
        out = self.fc(x)

        return out


if __main__ == "__main__":

    teacher = tinyllm(32, 128)
    student = tinyllm(32, 128)

