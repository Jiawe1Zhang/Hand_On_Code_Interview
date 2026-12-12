## Tail-Aware Top-K KL 散度原理与偏差分析

$$
\mathcal{L}_{\text{tail-aware}} = \underbrace{\sum_{i \in T_K} p_i \log \frac{p_i}{q_i}}_{\text{Top-K}} + \underbrace{(1 - P_K) \log \frac{1 - P_K}{1 - Q_K}}_{\text{Tail}}
$$

其中：
- $T_K$：选出的 Top-$K$ token 索引集合（通常取老师分布概率最高的前 $K$ 个词）。
- $p_i, q_i$：第 $i$ 个词在**全词表 Softmax 下**的真实概率（老师分布为 $p$，学生分布为 $q$）。
- $P_K = \sum_{i \in T_K} p_i$，$Q_K = \sum_{i \in T_K} q_i$：老师与学生落在 Top-$K$ 集合内的概率总和。
- $1 - P_K$ 与 $1 - Q_K$：Top-$K$ 之外所有长尾词（Tail）的概率总和。

> **核心结论**：$\mathcal{L}_{\text{tail-aware}}$ **不是**全词表 KL 散度的无偏估计，而是一个确定性的**严格下界（有偏估计）**——它恒小于等于真实的全词表 KL 散度。它之所以是“精确的 KL 散度”，是指在合并尾部后的 $(K+1)$ 维粗粒度空间中满足标准 KL 定义，而非等于原本 $V$ 维的全词表 KL。

---

### 1. 为什么它是 $(K+1)$ 维分布的精确 KL 散度？

假设词表共有 $V=5$ 个词：`[猫, 狗, 树, 云, 石头]`，取 $K=2$（Top-2 为 `猫` 和 `狗`）。

原本老师和学生输出的是两个 5 维概率分布：
- 老师：$p = (0.5,\; 0.3,\; 0.1,\; 0.06,\; 0.04)$，各项之和为 $1$。
- 学生：$q = (0.4,\; 0.3,\; 0.02,\; 0.08,\; 0.20)$，各项之和为 $1$。

将 Top-2 之外的三个词 `{树, 云, 石头}` 合并为一个大类 **`其他（Tail）`**：
- 老师落在「其他」的总概率：$1 - P_2 = 0.1 + 0.06 + 0.04 = 0.2$
- 学生落在「其他」的总概率：$1 - Q_2 = 0.02 + 0.08 + 0.20 = 0.3$

原本的 5 分类问题随之退化为 3 分类问题（`[猫, 狗, 其他]`），对应的两个 $(K+1)$ 维分布为：

$$
\tilde{p} = (0.5,\; 0.3,\; 0.2), \qquad \tilde{q} = (0.4,\; 0.3,\; 0.3)
$$

由于 $\tilde{p}$ 与 $\tilde{q}$ 各自元素之和均严格等于 $1$，它们是两个合法的 $(K+1)$ 维概率分布。直接代入离散 KL 散度定义 $\sum_{i=1}^{3} \tilde{p}_i \log \frac{\tilde{p}_i}{\tilde{q}_i}$，展开即可得到 $\mathcal{L}_{\text{tail-aware}}$：

$$
\text{KL}(\tilde{p} \Vert \tilde{q}) = \underbrace{\tilde{p}_1 \log\frac{\tilde{p}_1}{\tilde{q}_1}}_{\text{第 1 类：猫}} + \underbrace{\tilde{p}_2 \log\frac{\tilde{p}_2}{\tilde{q}_2}}_{\text{第 2 类：狗}} + \underbrace{\tilde{p}_3 \log\frac{\tilde{p}_3}{\tilde{q}_3}}_{\text{第 3 类：其他}} = \underbrace{p_1 \log\frac{p_1}{q_1} + p_2 \log\frac{p_2}{q_2}}_{\text{Top-K}} + \underbrace{(1-P_2)\log\frac{1-P_2}{1-Q_2}}_{\text{Tail}}
$$

**展开与符号说明（避免混淆）：**
- **为什么同时出现 $p_1$ 和 $p_2$**：$\tilde{p}$ 是三分类分布而非二分类，原公式中的求和项 $\sum_{i \in T_K} p_i \log\frac{p_i}{q_i}$ 展开后会把 Top-$K$ 里的每个词逐项相加（$K=2$ 时有 $p_1, p_2$；$K=64$ 时则一直加到 $p_{64}$）。只有当 $K=1$ 时，才退化为二分类形式 $p_1 \log\frac{p_1}{q_1} + (1-p_1)\log\frac{1-p_1}{1-q_1}$。
- **小写 $p_2$ 与大写 $P_2$ 的区别**：
  - 小写 $p_1, p_2$（对应通用记号 $p_i$）表示**单个词**的概率，即 $p_1 = 0.5$、$p_2 = 0.3$。
  - 大写 $P_2$（对应通用记号 $P_K$）表示**前 $K$ 个词的概率总和**，即 $P_2 = p_1 + p_2 = 0.8$。
- **概率守恒**：第 3 项的 $1 - P_2 = 1 - (p_1 + p_2) = 0.2$，三项权重之和严格为 $1$：

$$
\underbrace{p_1}_{0.5} + \underbrace{p_2}_{0.3} + \underbrace{(1 - P_2)}_{0.2} = 1
$$

因此，在 `[猫, 狗, 其他]` 这组粗粒度事件上，$\mathcal{L}_{\text{tail-aware}}$ 一字不差地就是标准 KL 散度，天然具备**非负性**，且**当且仅当 $\tilde{p} = \tilde{q}$ 时取到最小值 $0$**。

---

### 2. 对数和不等式推导：与全词表 KL 究竟差在哪？

记尾部词集合为 $T = \{i \notin T_K\}$，尾部总概率分别为 $P_{\text{tail}} = 1 - P_K$ 与 $Q_{\text{tail}} = 1 - Q_K$。
在尾部集合内部各自重新归一化，定义尾部条件分布：

$$
\hat{p}_i = \frac{p_i}{P_{\text{tail}}}, \qquad \hat{q}_i = \frac{q_i}{Q_{\text{tail}}} \qquad (i \in T)
$$

以上文例子为例，尾部 `{树, 云, 石头}` 的内部比例为 $\hat{p} = (0.5, 0.3, 0.2)$ 与 $\hat{q} = (\frac{0.02}{0.3}, \frac{0.08}{0.3}, \frac{0.20}{0.3})$。

将 $p_i = P_{\text{tail}}\hat{p}_i$ 与 $q_i = Q_{\text{tail}}\hat{q}_i$ 代入全词表 KL 的尾部求和项 $\sum_{i \in T} p_i \log \frac{p_i}{q_i}$：

$$
\begin{aligned}
\sum_{i \in T} p_i \log \frac{p_i}{q_i} &= \sum_{i \in T} p_i \log \left(\frac{P_{\text{tail}}}{Q_{\text{tail}}} \cdot \frac{\hat{p}_i}{\hat{q}_i}\right) \\
&= \left(\sum_{i \in T} p_i\right) \log \frac{P_{\text{tail}}}{Q_{\text{tail}}} + P_{\text{tail}} \sum_{i \in T} \frac{p_i}{P_{\text{tail}}} \log \frac{\hat{p}_i}{\hat{q}_i} \\
&= \underbrace{P_{\text{tail}} \log \frac{P_{\text{tail}}}{Q_{\text{tail}}}}_{\text{Tail-Aware 中的尾部项}} + P_{\text{tail}} \cdot \underbrace{\text{KL}(\hat{p} \Vert \hat{q})}_{\ge 0}
\end{aligned}
$$

这正是信息论中的**对数和不等式（Log-Sum Inequality）**：

$$
\sum_{i \in T} p_i \log \frac{p_i}{q_i} \ge \left(\sum_{i \in T} p_i\right) \log \frac{\sum_{i \in T} p_i}{\sum_{i \in T} q_i}
$$

两边同时加上 Top-$K$ 项，即得全词表 KL 与 Tail-Aware Loss 的精确分解关系：

$$
\text{KL}(p \Vert q) = \mathcal{L}_{\text{tail-aware}} + \underbrace{(1 - P_K) \cdot \text{KL}(\hat{p}_{\text{tail}} \Vert \hat{q}_{\text{tail}})}_{\text{被丢掉的尾部内部偏差（恒} \ge 0\text{）}}
$$

---

### 3. 既然它“有偏”，为什么工程上还要用它？

由上述分解等式可以直接看出它的权衡：

- **偏差来源（系统性低估）**：它不区分尾部内部 `{树, 云, 石头}` 各自的相对大小，只约束它们的总概率质量。只要学生在尾部内部的相对比例与老师不同，偏差项 $(1 - P_K) \cdot \text{KL}(\hat{p}_{\text{tail}} \Vert \hat{q}_{\text{tail}})$ 就严格大于 $0$。
- **工程上可接受且高效的三大原因**：
  1. **偏差系数极小**：LLM 老师分布通常很尖锐，取 Top-64 或 Top-128 往往已覆盖 95%～99.9% 的概率质量，此时 $1 - P_K$ 极小，整体偏差微乎其微。
  2. **最优解不跑偏**：$\mathcal{L}_{\text{tail-aware}}$ 的全局极小值依然准确落在「所有 Top-$K$ 词满足 $q_i = p_i$ 且尾部总和满足 $Q_K = P_K$」。相比直接截断丢掉尾部（会错误地将 $Q_K$ 强行推向 $1$），它只降低了尾部粒度，不会扭曲 Top-$K$ 的优化方向。
  3. **省去 $O(V)$ 通信与显存开销**：若要精确计算被丢掉的尾部内部 KL，就必须保存并传输老师在全部长尾词上的 logits，从而退回昂贵的全词表蒸馏。

> **与蒙特卡洛估计的对比**：若需要期望意义上严格无偏的 KL 估计，通常改用采样方法（如反向 KL 下基于学生采样的 $\log q(y) - \log p(y)$ 或 Schulman 的 $k_3$ 估计器，以及前向 KL 下的重要性采样）——本质是**用高方差换零偏差**；而 Tail-Aware Top-$K$ 则是**用极小的尾部截断偏差换取零方差与极低显存开销**。
