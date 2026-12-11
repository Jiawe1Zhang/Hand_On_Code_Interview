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
        out, _ = self.gru(x)   # 复习gru, 请看 gru 的文件夹
        out = self.fc(x)

        return out


def rollout(model, prompt, resp_len=20):
    tokens = prompt
    for _ in range(resp_len):
        # 因为llm 训练里常用交叉熵， nn.CrossEntropyLoss() 自带softmax一次了， 因为softmax 和 交叉熵配合很好， 一是， 解决下溢log(0)， 二是， 反向传播梯度式子简单
        # safe softmax e 上指数位减去最大， 防止上溢
        logits = model(tokens)[:,-1] # 这里的logits 放到attention computation 理解的话， 就是没有经过softmax的那个括号里面的式子

        # 这里注意 俩个索引的区别, python基础要注意
        # 写法	             索引类型	 输出形状	  维度数	   传给 torch.multinomial 的结果
        # logits[:, -1, :]	整数索引	[B, V]	    2 维	正常运行，返回 [B, 1]
        # logits[:, -1:, :]	切片索引	[B, 1, V]	3 维	依然报错 prob_dist must be 1 or 2 dim
    
        token_nxt = torch.multinomial(logits.softmax(-1),1) # torch.multinomial(probs, num_samples=1)
        tokens = torch.cat((tokens, token_nxt), dim=-1)  # 这里的tokens 最后一个dim 都是文本（可以这么理解， embedding 在模型里面， 严格来说这里只是拼接了输出的文本

def teacher_topk(model, tokens, k, prompt_len):
    # 既然是topk , 肯定有k, 一般来说我们distt, 有得时候不一定会把teacher 对整个词表的大小的logits 拿过来蒸馏, 而是用top_k 来蒸馏, 好像是为了节省啥? 
    # or we say, 学生模型没有那么强大的能力学到老师对词表的所有分布, 我们只是希望学生学到老师对于一些问题的高概率回答, 怎么描述忘记了, 反正是这个意思, 非常make sense, 懂就行
    
    # 这里tokens 最后一个是不用给老师标注的哦, 因为学生写到这里就clip掉了, 相当于输出的最后一个单词, 没有next token pred 🤣 个人不喜欢这个 token 的变量命名, 有歧义 
    # 单向 nn.GRU（默认 bidirectional=False）天然满足自回归的因果约束：你只需把整句话 [B, L] 一次性喂进去，就能在一次 forward 里拿到每个位置的隐状态，直接像训练标准 LLM 一样，对第 0 到第 L-2 个位置逐 token 预测下一个词
    logits = model(tokens[:,:-1])[:, prompt_len-1:,:]       #  prompt + 学生吐出的toknes, 我只要 从完整prompt 开始的第一个词 到结束的logits, 第一个吐出来取决于完整prompt 位置是prompt_len-1 的index
    log_probs = F.log_softmax(logits,dim=-1)



if __name__ == "__main__":
    batch_size = 32
    prompt_length = 10
    steps = 100
    vocab_size = 128

    teacher = Tinyllm(32, 128).eval()
    student = Tinyllm(32, 128).train()

    for p in teacher.parameters():
        p.requires_grad = False

    for _ in range(steps):
        prompt = torch.randint(0, vocab_size, (batch_size, prompt_length))
        tokens = rollout(student, prompt)




