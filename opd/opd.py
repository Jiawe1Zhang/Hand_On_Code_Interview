import torch
import torch.nn as nn
import toch.nn.functional as F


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

@torch.no_grad()
def rollout(model, prompt, resp_len=20):
    tokens = prompt
    for _ in range(resp_len):
        # 因为llm 训练里常用交叉熵， nn.CrossEntropyLoss() 自带softmax一次了， 因为softmax 和 交叉熵配合很好， 一是， 解决下溢log(0)， 二是， 反向传播梯度式子简单
        # safe softmax e 上指数位减去最大， 防止上溢
        logits = model(tokens)[:,-1,:] # 这里的logits 放到attention computation 理解的话， 就是没有经过softmax的那个括号里面的式子

        #                         👆
        # 这里注意 俩个索引的区别, python基础要注意
        # 写法	             索引类型	 输出形状	  维度数	   传给 torch.multinomial 的结果
        # logits[:, -1, :]	整数索引	[B, V]	    2 维	正常运行，返回 [B, 1]
        # logits[:, -1:, :]	切片索引	[B, 1, V]	3 维	依然报错 prob_dist must be 1 or 2 dim


        # multinomial 只接受 1 维或 2 维的概率分布, otherwise 会触发 RuntimeError: prob_dist must be 1 or 2 dim
        token_nxt = torch.multinomial(logits.softmax(-1),1) # torch.multinomial(probs, num_samples=1)


        tokens = torch.cat((tokens, token_nxt), dim=-1)  # 这里的tokens 最后一个dim 都是文本（可以这么理解， embedding 在模型里面， 严格来说这里只是拼接了输出的文本

@torch.no_grad()
def teacher_topk(model, tokens, k, prompt_len):
    # 既然是topk , 肯定有k, 一般来说我们distt, 有得时候不一定会把teacher 对整个词表的大小的logits 拿过来蒸馏, 而是用top_k 来蒸馏, 好像是为了节省啥? 
    # or we say, 学生模型没有那么强大的能力学到老师对词表的所有分布, 我们只是希望学生学到老师对于一些问题的高概率回答, 怎么描述忘记了, 反正是这个意思, 非常make sense, 懂就行
    
    # 这里tokens 最后一个是不用给老师标注的哦, 因为学生写到这里就clip掉了, 相当于输出的最后一个单词, 没有next token pred 🤣 个人不喜欢这个 token 的变量命名, 有歧义 
    # 单向 nn.GRU（默认 bidirectional=False）天然满足自回归的因果约束：你只需把整句话 [B, L] 一次性喂进去，就能在一次 forward 里拿到每个位置的隐状态，直接像训练标准 LLM 一样，对第 0 到第 L-2 个位置逐 token 预测下一个词
    logits = model(tokens[:,:-1])[:, prompt_len-1:,:]       #  prompt + 学生吐出的toknes, 我只要 从完整prompt 开始的第一个词 到结束的logits, 第一个吐出来取决于完整prompt 位置是prompt_len-1 的index
    log_probs = F.log_softmax(logits,dim=-1)
    topk_log_probs, topk_ids = torch.topk(log_probs, k, dim=-1)
    return topk_log_probs, topk_ids


def topk_opd_loss(student, teacher, teacher_ids):
    p = torch.exp(student)
    q = torch.exp(teacher)

    topk_kl = (p * (teacher - student)).sum(-1)

    # 最好是clamp 到eps, 而不是 0.0
    p_tail = (1.0 - p.sum(dim=-1)).clamp_min(eps)
    q_tail = (1.0 - q.sum(dim=-1)).clamp_min(eps)
    tail = p_tail * (p_tail.log() - q_tail.log())

    loss = topk_kl + tail

    return loss.mean()    # 平均到每个token? 

if __name__ == "__main__":
    batch_size = 32
    prompt_length = 10
    steps = 100
    vocab_size = 128
    k = 3
    eps = 1e-8


    teacher = Tinyllm(32, 128).eval()
    student = Tinyllm(32, 128).train()

    for p in teacher.parameters():
        p.requires_grad = False


    optimizer = torch.optim.Adam(student.paremeteres(), lr=1e-3)

    # 整体主循环, 对student 和 teacher 的logits 和 log_probs 的处理, 应该是基本功, 学LLM 必备好吧, 25年的时候就应该滚瓜烂熟的... 26暑期和秋招应该算是基本功了
    for _ in range(steps):
        prompt = torch.randint(0, vocab_size, (batch_size, prompt_length))
        tokens = rollout(student, prompt)
        teacher_log_probs_topk, teacher_ids = teacher_topk(teacher, tokens, k, prompt_length)

        student_logits = student(tokens[:,:-1])[:,prompt_length-1:,:]
        student_log_probs = F.log_softmax(student_logits, dim=-1)
        student_log_probs_topk = torch.gather(student_log_probs, dim=-1, index=teacher_ids)

        loss = topk_opd_loss(student_log_probs_topk, teacher_log_probs_topk, teacher_ids)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()



