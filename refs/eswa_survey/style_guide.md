# ESWA 风格调研：5 篇 Expert Systems with Applications 联邦学习论文全文的结构、写作与配图

> 来源：ScienceDirect（天津大学机构访问，2026-11-26）。原始页面文本见 `papers/*.txt`，图注与大纲见 `summary.md`，参考图片见 `figs/`。
> 样本：FGS-FL (2025, 10.1016/j.eswa.2025.128273)、FedLBW (2026, 10.1016/j.eswa.2025.130487)、FABLE (2026, 10.1016/j.eswa.2026.131238)、DCCF (2026, 10.1016/j.eswa.2026.132239)、DARL-FL (2026, 10.1016/j.eswa.2026.133311)。

## 1. 整体结构（5 篇统计）

| 位置 | 常见章节名 | 出现次数 | 说明 |
|---|---|---|---|
| 1 | Introduction | 5/5 | 背景 → 现有方法局限（First/Second/… 编号列举）→ "To address …, we propose X" → 方法要点与优点 → 实验预告段 → 贡献条目（3–5 条）→ 文章组织段 |
| 2 | Related work(s) | 4/5 | 逐方法评述，每段以 "However, … these methods do not …" 收束，末段 "To address this gap, we propose …, Unlike previous methods, …" |
| 3 | Preliminary / Problem formulation / Problem analysis / Motivation and overview | 5/5（名称不一）| 给出符号、问题定义，常配一张动机示意图（DCCF Fig.1 "A sketch for the impact of Non-IID data"） |
| 4 | Proposed scheme / Method / Methodology design | 5/5 | 先 Overview（框架图），再逐模块；通常有 Algorithm 伪代码 |
| 5 | Theoretical analysis / Convergence analysis | 4/5 | 假设 → 引理/定理 → 复杂度 |
| 6 | Experiments（Experimental setup + Results）| 5/5 | 子节固定套路：Datasets(+partitioning) / Models & hyper-parameters / **Baselines（逐个简介）** / Main results / Ablation / Hyper-parameter sensitivity / 额外稳健性实验（participation、dropout、communication） |
| 7 | Discussion | 2/5 | 子节：Generality / Deployment or limitations / Future work |
| 8 | Conclusion(s and future scope) | 5/5 | 1–2 段，含未来工作 |

正文长度约 8.5k–10.6k 词（FABLE 例外，32k）。Highlights 4–5 条，每条 ≤ 85 字符，句式为“提出 X / 实现 Y%（量化）/ 在 Z 上优于基线”。

## 2. 写作风格要点

1. **引言的“局限编号法”**：对现有方法用 "First, … Second, … Third, … Fourth, …" 显式编号，再逐条对应本方法的 "advantages: First, … Second, …"。读者无需回看即可把问题与方案对应起来。
2. **实验预告段**：引言倒数第二段先给出实验规模与核心数字（数据集、模型、非 IID 程度、最大提升），再列贡献。
3. **Baselines 单独成节**：每个基线 1–3 句（做什么 + 为何选它），而不是只在设置段落里罗列超参。
4. **结果段落“先数字后解释”**：先给表格与曲线，再用 "This is because …" / "We attribute this to …" 解释机理。
5. **消融与敏感性分开**：消融回答“模块是否必要”（表格或柱状图），敏感性回答“超参是否好调”（3 联柱状图或折线）。
6. **Discussion 独立成节**讨论 generality、deployment/limitations、future work，语气克制（"we attribute", "remains to be established"）。
7. **贡献条目**典型四类：方法/机制、理论分析、实验证据（含量化结论）、开源或应用价值。

## 3. 配图清单（样本中出现过的图型）

| 图型 | 出处 | 用途 | 本论文对应 |
|---|---|---|---|
| 问题/动机示意图（sketch） | DCCF Fig.1, DARL-FL Fig.1 | 用向量/节点图直观呈现 non-IID 导致的更新发散 | 新增：共识/个体漂移分解示意（TikZ） |
| 框架/训练流程图 | 全部 5 篇 Fig.2 | 方法总览 | 已有 TikZ 框架图，重画为更完整的三阶段图 |
| 数据分布热力图 | DCCF Fig.3（α=10/1/0.1）| 展示划分的非 IID 程度 | 新增：客户端×类别标签计数热力图 |
| 损失曲面等高线 | FGS-FL Fig.1 | 说明平坦性 | 新增：FedAvg/FedDyn/FedSID 最终模型的滤波归一化损失曲面 |
| 收敛曲线（accuracy vs. rounds，按 α 分栏） | FedLBW Fig.2–4, DCCF Fig.5 | 主结果 | 已有（2×2），补充分 α 分栏样式 |
| 训练损失曲线 | FGS-FL Fig.4–5 | loss + accuracy 趋势 | 新增：测试损失曲线 |
| 超参敏感性（柱状/折线三联图） | FGS-FL Fig.6, DCCF Fig.9 | 可调性 | 已有折线图，改为三联柱状/折线并加数值标注 |
| 消融柱状图 | FGS-FL Fig.7, DCCF Fig.8 | 模块必要性 | 新增：消融柱状图 |
| 通信/效率分析 | DCCF Fig.6–7（达到目标精度所需轮数、开销） | 效率 | 新增：达到目标精度的轮数 + 计算开销 |
| 校准/可靠性图、时间线、热力图 | FABLE Fig.3–7 | 进阶分析 | 不适用（非个性化/分支场景） |
| t-SNE 特征可视化 | FL 论文常见 | 特征可分性 | 新增：测试集倒数第二层特征的 t-SNE |
| 临界差异图（CD diagram） | 统计检验 | 显著性 | 已有 |

版式习惯：(a)(b)(c) 子图标题置于图下方或顶部，图注先总述再逐子图说明；每张子图独立坐标轴标签与图例；多方法曲线用固定配色并全篇一致。

## 4. 对本论文（FedSID）的优化清单

- [ ] 引言加入“局限编号法”段落、优点段、实验预告段；贡献改为 4 条。
- [ ] 相关工作末尾加 "To address this gap" 收束段。
- [ ] 新增 3.1 "Motivation and overview" + 示意图。
- [ ] 实验设置拆为 4 个子节：数据集与划分（含热力图）、模型与训练、Baselines 逐个简介、实现与协议。
- [ ] 新增图：数据分布热力图、损失曲面、t-SNE、训练损失曲线、消融柱状图、效率分析图、概念示意图、Graphical abstract。
- [ ] Discussion 拆为 Generality / Limitations / Future work 三小节。
- [ ] Conclusion 改为 "Conclusions and future scope"。
