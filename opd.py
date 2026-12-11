import torch
import torch.nn as nn


class Tinyllm():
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


def rollout(model, prompt, max_len):
    tokens = prompt
    for _ in range(resp_len):
        # 因为llm 训练里常用交叉熵， nn.CrossEntropyLoss() 自带softmax一次了， 因为softmax 和 交叉熵配合很好， 一是， 解决下溢log(0)， 二是， 反向传播梯度式子简单
        # safe softmax e 上指数位减去最大， 防止上溢
        logits = model(tokens) # 这里的logits 放到attention computation 理解的话， 就是没有经过softmax的那个括号里面的式子
    
        token_nxt = torhc.multinomial(logits.softmax(-1),1) # torch.multinomial(probs, num_samples=1)
        tokens = torch.cat((tokens, token_nxt), dim=-1)  # 这里的tokens 最后一个dim 都是文本（可以这么理解， embedding 在模型里面， 严格来说这里只是拼接了输出的文本


if __main__ == "__main__":
    batch_size = 
    prompt_length = 

    teacher = Tinyllm(32, 128).eval()
    student = Tinyllm(32, 128).train()

    for p in teacher.parameters():
        p.requires_grad = False

    for _ in range(steps):
        prompt = torch.randint(0,vocab_size, (batch_size, prompt_length))
        tokens = rollout(student, prompt)



