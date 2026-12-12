# LLM/VLM/Agent 算法面试手搓代码

坚持手搓， 拒绝vibe coding

这个readme我都不可能让 AI 自己写
说实话， vibe coding 用多了， 连 Git 都用不明白

vibe research & vibe coding 太久了, 连torch 很多基本方法都忘记了, 哎


```text
Hand_On_Code_Interview/
├── opd/                 
│   ├── opd.py
│   └── tail_aware_loss.md
```


## opd 手搓 (verl tail-aware loss 实现版) 
$$
\mathcal{L}_{\text{tail-aware}} = \underbrace{\sum_{i \in T_K} p_i \log \frac{p_i}{q_i}}_{\text{Top-K}} + \underbrace{(1 - P_K) \log \frac{1 - P_K}{1 - Q_K}}_{\text{Tail}}
$$




