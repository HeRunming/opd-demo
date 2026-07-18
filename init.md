当前会话的网页检索功能不可用，所以我无法进一步核验 QuasiMoTTo、vOPD 等论文的最新版本或官方代码。下面基于你提供的材料和其中列出的相邻工作，给出一个可以直接执行、预先设定停止线的实验方案。材料中提出的“先测 empirical oracle gap，再测 proxy ceiling，最后测训练/计算收益”是正确顺序。

# GOC-OPD Go/No-Go Feasibility Sprint

这个实验不要一开始回答“完整 sequential OT 能不能训练得更好”，而是依次回答四个更基础的问题：

1. 实际 OPD batch 的噪声中，有多少来自同一 prompt 内的 rollout？
2. 假设知道真实 rollout gradient，最优 exact-marginal coupling 最多能降低多少方差？
3. 在线生成时能观察到的信息，能恢复多少 oracle 收益？
4. 恢复到的收益，是否大到足以覆盖 coupled generation 的额外开销？

任何一层失败，就停止或转向更便宜的方向。

---

## 一、固定实验设置

建议第一轮采用以下配置。

| 项目          | 推荐设置                                        |
| ----------- | ------------------------------------------- |
| Student     | 0.5B–1.5B 模型                                |
| Teacher     | 固定 teacher，规模不必很大，但整个实验中不变                  |
| 训练参数        | LoRA，rank 8 或 16                            |
| Checkpoint  | OPD 初始化点 + 一个 early/mid-training checkpoint |
| Prompt      | 64 个 reasoning/math prompts                 |
| Rollout 数   | 每个 prompt、每个 checkpoint 生成 64 条 IID rollout |
| 额外大池        | 16 个 anchor prompts 生成 256 条 rollout        |
| 最大长度        | 第一轮限制在 512 或 1024 tokens                    |
| 采样分布        | temperature=1，top-p=1，top-k 关闭              |
| 主 estimator | additive vOPD gradient                      |
| 次 estimator | vanilla OPD gradient                        |
| Batch size  | 先研究 (B=2)，附加模拟 (B=8) 的四对 pairwise coupling  |

Prompt 最好分层抽取：

* 16 个较容易、student 基本答对的；
* 32 个中等难度、rollout 结果存在明显分歧的；
* 16 个较难、student 基本答错的。

这样可以判断 coupling 价值是否只存在于“中间难度”prompt，而不是被总体平均掩盖。

实验期间必须关闭或移出以下 batch-dependent 操作：

* group-relative baseline；
* batch reward whitening；
* advantage normalization；
* batch-dependent sample filtering；
* 当前 batch 驱动的非线性权重；
* 用同一个 coupled batch 估计后再应用的梯度缩放。

主实验只研究：

[
\widehat g
==========

\frac1B\sum_{b=1}^B g(x,Y_b).
]

否则 observed difference 可能来自 estimator bias，而不只是 covariance。

---

# Gate 0：这个问题是否值得用 within-prompt coupling 解决？

在计算 oracle coupling 前，先做总方差分解。

设

[
\mu_x=\mathbb E[g(x,Y)\mid x],
\qquad
\Sigma_x=\operatorname{Cov}(g(x,Y)\mid x).
]

实际 batch 含 (P) 个 prompts，每个 prompt 有 (B) 条 rollout：

[
\widehat g
==========

\frac1P
\sum_{p=1}^P
\frac1B
\sum_{b=1}^B
g(x_p,Y_{pb}).
]

IID 下有：

[
\operatorname{tr}\operatorname{Var}(\widehat g)
===============================================

\frac1P
\operatorname{tr}\operatorname{Var}_x(\mu_x)
+
\frac1{PB}
\mathbb E_x[
\operatorname{tr}\Sigma_x
].
]

coupling 只能降低第二项。因此定义理论影响上限：

[
C_{\text{within}}
=================

\frac{
\mathbb E_x[\operatorname{tr}\Sigma_x]/B
}{
\operatorname{tr}\operatorname{Var}_x(\mu_x)
+
\mathbb E_x[\operatorname{tr}\Sigma_x]/B
}.
]

这个比率回答：

> 即使我们把同一 prompt 内的 rollout variance 完全消除，实际 batch gradient variance 最多能降低多少？

这个诊断也能判断是否应该转向 prompt allocation，而不是继续研究 rollout coupling。

决策线：

| (C_{\text{within}}) | 决策                                      |
| ------------------: | --------------------------------------- |
|               < 15% | No-Go，主要噪声不在同一 prompt 内                 |
|             15%–30% | 只考虑极便宜的 antithetic/copula，不值得做 token OT |
|               > 30% | 继续 Gate 1                               |
|               > 50% | 非常积极的信号                                 |

注意，这个比例必须按你未来实际准备使用的 (P,B) 计算。

---

# Gate 1：Trajectory-level oracle coupling gap

这是整个项目最关键的一步。

## 1. 梯度表示

对第 (i) 条 rollout 计算：

[
z_i=R^\top g(x,Y_i)\in\mathbb R^d.
]

优先使用 LoRA gradient。建议主实验取 (d=512) 或 (1024) 的固定随机投影或 CountSketch。

但必须先验证 sketch 没有制造虚假收益：

1. 对 8 个 prompts、每个 32 条 rollout，保存完整 LoRA gradient；
2. 分别计算 (d\in{128,256,512,1024}) 的 sketch；
3. 比较 pairwise gradient-inner-product 排序；
4. 比较使用完整梯度与 sketch 得到的 oracle variance reduction。

接受标准：

[
\operatorname{Spearman}
\big(
g_i^\top g_j,,
z_i^\top z_j
\big)
\ge 0.9,
]

且 oracle reduction 的绝对误差不超过 3–5 个百分点。

如果做不到，说明“低维 gradient geometry”不足以支撑 coupling 实现，至少当前 sketch 不够可靠。

## 2. 构造经验 oracle

对单个 prompt 的 (N) 条 rollout：

[
\bar z=\frac1N\sum_{i=1}^N z_i.
]

构造 pair cost：

[
C_{ij}
======

\left|
\frac{z_i+z_j}{2}
-----------------

\bar z
\right|^2_M.
]

经验 IID batch MSE 可以精确计算：

[
V_{\mathrm{IID}}
================

\frac1{N^2}
\sum_{i,j}C_{ij}.
]

然后求一个 permutation：

[
\sigma^\star
============

\arg\min_{\sigma\in S_N}
\frac1N
\sum_i C_{i,\sigma(i)}.
]

这就是普通 Hungarian assignment。对应：

[
V_{\mathrm{oracle}}
===================

\frac1N
\sum_i C_{i,\sigma^\star(i)}.
]

由于 (\sigma^\star) 是一个 permutation，若先均匀采样 (i)，再输出 ((i,\sigma^\star(i)))，两个边缘都恰好是经验均匀分布。因此这不是“挑出好样本”，而是经验分布上的合法 exact-marginal coupling。

它仍然只是 offline oracle，不能直接作为最终方法。

## 3. 必须比较的 baseline

所有 proxy coupling 最终都使用真实梯度 cost (C_{ij}) 评价，不能用它自己的 proxy score 评价。

建议至少包括：

| 方法                           | 构造方式                                           |
| ---------------------------- | ---------------------------------------------- |
| IID                          | 解析 (V_{\mathrm{IID}})                          |
| Random permutation           | 随机 exact-marginal coupling，重复 100 次            |
| Scalar antithetic            | 按 rollout OPD loss、总 KL 或 reward 排序，首尾配对       |
| Semantic diversity           | 最大化 answer/trajectory embedding 距离的 assignment |
| Log-prob/entropy diversity   | 使用 student likelihood、entropy 等通用信号            |
| Fixed inverse-CDF antithetic | (U_2=1-U_1)，固定 token ordering                  |
| QuasiMoTTo                   | 使用独立随机化生成的数据，不能在 IID pool 上事后配对                |
| Gradient oracle              | 使用真实 (C_{ij}) 求 assignment                     |

如果暂时没有 QuasiMoTTo 的可靠实现，可以先用 scrambled Sobol/arithmetic sampling 作为近似 baseline，但结果中必须明确标成 approximate QMC，而不能声称已经公平复现 QuasiMoTTo。

## 4. 主指标

### Oracle variance reduction

[
R_{\mathrm{oracle}}
===================

1-
\frac{V_{\mathrm{oracle}}}
{V_{\mathrm{IID}}}.
]

### 相对最强 generic baseline 的增量

[
R_{\mathrm{inc}}
================

1-
\frac{V_{\mathrm{oracle}}}
{V_{\mathrm{best\ generic}}}.
]

### 等效 IID 样本量

对 (B=2)：

[
B_{\mathrm{eff}}
================

\frac{2}
{1-R}.
]

例如 (R=40%) 时：

[
B_{\mathrm{eff}}\approx3.33.
]

即两条 coupled rollout 在 gradient MSE 上约等价于 3.33 条 IID rollout。

同时报告：

[
\cos(\widehat g,g_{\mathrm{ref}}),
]

[
|\widehat g-g_{\mathrm{ref}}|^2,
]

其中 (g_{\mathrm{ref}}) 使用 anchor prompt 的 256-rollout 均值估计。

## 5. 样本规模稳定性

从 128-rollout anchor pools 中反复子采样：

[
N\in{32,64,128}.
]

每个 (N) 重复 20 次 assignment，观察 (R_{\mathrm{oracle}}) 是否稳定。

如果 oracle gap 随着有限样本规模剧烈变化，说明它可能是经验分布过拟合，而不是稳定的 policy-level property。

## 6. 统计方式

统计单位必须是“prompt”，不能把所有 pair 当成独立样本。

使用：

* prompt-level paired difference；
* hierarchical bootstrap，按 prompt 重采样；
* checkpoint 作为 prompt 内重复测量；
* 报告均值、中位数、95% CI；
* 报告收益为正的 prompt 比例。

避免只报告 pooled gradient MSE，因为少数超高方差 prompts 可能支配总体结果。

---

## Gate 1 决策线

重点看 **vOPD residual gradient**，而不是只看 vanilla OPD。

| 结果                                                   | 决策                            |
| ---------------------------------------------------- | ----------------------------- |
| (R_{\mathrm{oracle}}<15%)                            | No-Go                         |
| oracle 比最强 generic baseline 好不到 5 个百分点               | No-Go，gradient-aware 信息没有独特价值 |
| vanilla OPD 很强，但 vOPD 上 (R<15%)                      | No-Go 或改做 vOPD 以外的问题          |
| (R_{\mathrm{oracle}}=15%–30%)                        | 只值得研究廉价 copula/ordering       |
| (R_{\mathrm{oracle}}\ge30%)，95% CI 下界 ≥20%           | Go 到 proxy 实验                 |
| (R_{\mathrm{oracle}}\ge40%)，且比 generic 好 ≥10–15 个百分点 | 强 Go 信号                       |

另外建议要求：

[
\Pr_{\text{prompts}}(R_{\mathrm{oracle}}>0)
\ge 70%.
]

否则方法可能只适合少数特殊 prompt，需要转向 prompt-adaptive activation，而不是全局使用。

---

# Gate 2：在线可见信息是否能恢复 oracle gap？

Trajectory oracle 只说明“存在负相关空间”，并不说明生成时能发现它。

这里分两个子实验。

## 2A. Offline proxy recovery

对于每种 proxy，构造 proxy cost：

[
\widehat C_{ij},
]

求：

[
\widehat\sigma
==============

\arg\min_\sigma
\sum_i\widehat C_{i,\sigma(i)},
]

但使用真实 gradient cost 评价：

[
V_{\mathrm{proxy}}
==================

\frac1N
\sum_i C_{i,\widehat\sigma(i)}.
]

定义 oracle recovery ratio：

[
\operatorname{Recovery}
=======================

\frac{
V_{\mathrm{IID}}-V_{\mathrm{proxy}}
}{
V_{\mathrm{IID}}-V_{\mathrm{oracle}}
}.
]

建议测试：

* sequence reward / correctness；
* total teacher–student KL；
* student log probability；
* trajectory embedding；
* final hidden state；
* prefix hidden state；
* learned low-rank gradient predictor；
* learned scalar pair cost predictor。

训练 learned predictor 时必须：

* 按 prompt 划分 train/test；
* 至少留一个 checkpoint 做 policy-shift test；
* 不允许同一 prompt 的其他 rollout 同时出现在训练与测试中。

普通 predictor vector MSE 只作为辅助指标。主指标是 Recovery 和 assignment regret。

决策线：

| Recovery | 解释                       |
| -------: | ------------------------ |
|     <20% | No-Go，oracle 基本不可获得      |
|  20%–40% | 只考虑非常便宜的方法               |
|     ≥40% | 可进入 conditional coupling |
|     ≥60% | 很强的在线可实现信号               |

## 2B. Conditional branching test

这是比普通 rollout-level predictor 更关键的实验，因为最终算法必须在 token 尚未生成时做决定。

选择：

* 24 个随机 prefix pairs；
* 24 个高 entropy / 高 teacher–student disagreement prefix pairs；
* 位置覆盖 early、middle、late reasoning。

对每个 prefix state：

1. 取 top-8 singleton tokens；
2. 其余 vocabulary 放入一个或少量 exact tail buckets；
3. 每个 bucket 按原条件概率采样；
4. 每个 bucket 生成 4–8 个独立 suffix；
5. 计算完整最终 gradient sketch。

总规模大约为：

[
48
\times 2
\times 9
\times 8
\approx 7000
]

条短 suffix rollout，可以根据预算减半。

对状态 (s) 和 token bucket (a)，估计：

[
m(s,a)
======

\mathbb E[g(Y)\mid s,a].
]

这里使用完整最终 gradient，而不是只用 (G_{t:T})，这样 accumulated-gradient cross terms 已经包含在 cost 中。

然后对两个 prefixes 构造：

[
C_{ab}
======

m(s_1,a)^\top M m(s_2,b),
]

并在真实 bucket probability marginals 下求一次 OT。

重要的是将 continuation replicas 分成两半：

* 一半估计 (m(s,a)) 和构造 cost；
* 另一半评价真实 held-out variance。

否则 conditional oracle 会严重过拟合 suffix noise。

同时计算 next-token 可解释方差比例：

[
F_{\mathrm{token}}
==================

\frac{
\operatorname{tr}
\operatorname{Cov}_{a\sim\pi(\cdot|s)}
[m(s,a)]
}{
\operatorname{tr}
\operatorname{Cov}[g(Y)\mid s]
}.
]

它衡量：

> 当前 token 的选择究竟能解释多少未来 gradient variability？

决策线：

| 结果                                         | 决策                                |
| ------------------------------------------ | --------------------------------- |
| 高 entropy 位置 (F_{\mathrm{token}}<5%)       | No-Go token-level OT              |
| conditional oracle held-out reduction <10% | No-Go token-level OT              |
| 随机位置较弱，但高 entropy 位置 ≥15%                  | 做 sparse/event-triggered coupling |
| predictor recovery ≥40%                    | 可以尝试在线版本                          |
| 收益主要集中在前 64–128 tokens                     | 只 coupling early reasoning        |

这一步可能告诉你：trajectory-level coupling gap 很大，但 single-token conditional signal很弱。出现这种结果时，不应强行做每-token Sinkhorn，而应转向：

* trajectory-level copula；
* blockwise coupling；
* shared-prefix branching；
* 每隔 (m) token 更新一次 coupling。

---

# Gate 3：收益是否覆盖系统成本？

先不要实现完整 Sinkhorn。只做一个最便宜的 online prototype：

* 两条 rollout 同步；
* 每隔 (m\in{8,16,32}) token 更新一次 score；
* 使用 scalar gradient score；
* 按 score 重新排列 inverse-CDF token bins；
* 使用 (U) 与 (1-U) antithetic sampling。

记录：

* tokens/s；
* generation latency；
* paired rollout synchronization overhead；
* batch straggler 时间；
* GPU 利用率；
* predictor forward cost；
* continuous batching 退化程度。

若 proxy 的真实 variance reduction 是 (R)，与 IID 达到相同 MSE 时，理论最大允许时间倍率为：

[
\frac{T_{\mathrm{method}}}
{T_{\mathrm{IID}}}
<
\frac1{1-R}.
]

对应允许的最大额外开销：

[
h_{\max}
========

\frac{R}{1-R}.
]

例如：

| 方差降低 (R) | 理论最大允许 overhead |
| -------: | --------------: |
|      10% |             11% |
|      20% |             25% |
|      30% |             43% |
|      40% |             67% |

这只是 break-even 上限。为了给 predictor drift、估计误差和训练噪声留余量，建议实际 overhead 不超过 (h_{\max}) 的一半。

定义 compute-adjusted efficiency：

[
E_{\mathrm{time}}
=================

\frac{
V_{\mathrm{IID}}T_{\mathrm{IID}}
}{
V_{\mathrm{method}}T_{\mathrm{method}}
}.
]

决策线：

* (E_{\mathrm{time}}<1)：No-Go；
* (1<E_{\mathrm{time}}<1.2)：论文工程价值偏弱；
* (E_{\mathrm{time}}\ge1.2)：可以进入小规模训练；
* (E_{\mathrm{time}}\ge1.5)：非常强。

---

# 最终预注册决策表

## Full Go：进入 conditional OT 和小规模 OPD training

建议要求同时满足：

[
C_{\mathrm{within}}\ge30%,
]

[
R_{\mathrm{oracle,vOPD}}\ge30%,
]

且 95% CI 下界至少为 20%；

[
R_{\mathrm{oracle}}
-------------------

R_{\mathrm{best\ generic}}
\ge10
\text{ 个百分点},
]

[
\operatorname{Recovery}_{\mathrm{proxy}}
\ge40%,
]

conditional branching held-out reduction 在高信息位置至少 15%；

[
E_{\mathrm{time}}\ge1.2.
]

## Conditional Go：只做廉价 gradient-aware antithetic sampler

出现以下组合：

* oracle reduction 15%–30%；
* proxy recovery 20%–40%；
* Sinkhorn 太贵，但 scalar ordering/coupla 成本很低；
* 收益集中在少数 prompt 或少数 token 位置。

此时论文方向应改为：

> sparse/contextual gradient-aware antithetic sampling

而不是完整 sequential OT。

## No-Go

满足任意一个核心条件即可停止：

* within-prompt variance ceiling <15%–20%；
* vOPD residual gradient oracle reduction <15%；
* oracle 比 QuasiMoTTo/最强 generic 方法只好不到 5 个百分点；
* oracle gap 随 (N) 增长不稳定；
* conditional token oracle reduction <10%；
* held-out proxy recovery <20%；
* 可容忍 overhead 小于实际系统开销；
* 收益仅存在于 raw OPD，在 vOPD 后完全消失。

---

# 最终应该产出的四张图

第一张：实际 batch variance decomposition，展示 between-prompt 与 within-prompt 占比。

第二张：各方法 prompt-level variance reduction 的 CDF，包括 IID、generic、QuasiMoTTo 和 gradient oracle。

第三张：proxy recovery 与 oracle gap 的散点图，每个点为 prompt/checkpoint。

第四张：compute frontier，横轴为吞吐损失，纵轴为 gradient-MSE reduction，并画出 break-even 曲线：

[
T_{\mathrm{method}}/T_{\mathrm{IID}}
====================================

1/(1-R).
]

只要这四张图结果清楚，基本就能决定后续到底是：

* 停止；
* 做 cheap copula；
* 做 sparse token coupling；
* 还是正式投入 sequential conditional OT。

我最看重的不是“oracle 相比 IID 能不能降低 40%”，而是下面这一组联合结果：

[
\boxed{
\text{vOPD 上仍有 oracle gap}
+
\text{明显优于 QuasiMoTTo}
+
\text{prefix proxy 可恢复}
+
\text{compute-adjusted gain}>1
}
]

四项同时成立，这个方向才真正值得进入完整实现。
