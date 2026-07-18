我检查了仓库里的实验计划、Gate 0/1 脚本、结果文件和 sketch fidelity。我的判断是：

> **现在应该暂停完整 sequential / per-token Sinkhorn 的工程实现，但还不能把整个 gradient coupling 方向正式判为 No-Go。**

当前实验真正支持的是一个更窄的结论：

> 对“未蒸馏 Qwen2.5-0.5B、GSM8K、(B=2)、full-vocabulary local reverse-KL semi-gradient”这一配置，pairwise trajectory-level gradient OT 的收益看起来偏小。

它还没有充分支持“实际 vOPD 训练中的 (B=8) sequential/MMOT 没有价值”。

## 我对各部分的评价

| 部分                                 | 当前判断                     |
| ---------------------------------- | ------------------------ |
| Gate 0：within-prompt variance 是否存在 | 初步可信，GO                  |
| Gate 1：当前 (B=2) pairwise oracle    | 偏负面，值得认真对待               |
| 完整 per-token Sinkhorn              | 暂停投入，工程 No-Go            |
| 廉价 scalar antithetic               | 尚未验证，不能称作 Conditional-Go |
| 整个 gradient-coupling/MMOT idea     | 还差一轮小规模审计，暂不能正式 No-Go    |

Gate 0 的基本思路是合理的：真实采样、per-rollout 梯度、方差分解以及 sketch fidelity 都比普通 toy 实验扎实。当前得到 (C_{\text{within}}(B=8)\approx0.81)，足以说明问题确实存在。

但 Gate 1 有几处会直接影响结论的关键问题。

## 一、实验测的不是预注册计划要求的 vOPD gradient

计划中明确规定主指标应使用 vOPD residual gradient，并且 No-Go 条件之一是：

[
R_{\text{oracle,vOPD}}<15%.
]

同时要求在实际 (B) 和多个 checkpoint 上测量。

但代码实际计算的是：

[
\nabla_\theta\frac1T\sum_t
D_{\mathrm{KL}}!\left(
\pi_\theta(\cdot\mid h_t)
\Vert q(\cdot\mid h_t)
\right),
]

其中 sampled prefixes 被当作固定数据，并且 next-token KL 是对完整词表精确求和。

这不是材料里讨论的 vanilla sampled-token OPD gradient，也没有实现 vOPD control variate。更准确地说，它是：

> sampled-prefix、full-vocabulary local reverse-KL semi-gradient。

这个 estimator 本身可以研究，但它的梯度几何不一定等于生产 OPD/vOPD 的梯度几何。它已经解析积分掉了 next-token sampling noise，而且没有包含 prefix visitation 对参数变化的完整 score-function 项。

因此当前结果不能直接写成：

> vOPD residual gradient 不可 coupling。

除非你未来实际训练恰好就使用代码里的 local full-KL loss。

## 二、“近乎免费的 top-PC baseline”其实是另一个 gradient oracle

Gate 1 中的 top-PC baseline 是这样产生的：

1. 收集该 prompt 的全部真实 rollout gradients；
2. 对这些 gradients 做 SVD；
3. 取第一主成分；
4. 按真实 gradient 在 PC 上的投影排序并首尾配对。

这个信息在生成 rollout 之前不可获得。它既不是 generic baseline，也不是接近免费的在线 sampler，而应当被命名为：

> **rank-1 offline gradient oracle**

所以“full gradient oracle 只比廉价 baseline 好 4 点”这个论证不成立。它实际说明的是：

> 在当前经验梯度池里，高维 Hungarian 比“只利用第一梯度主成分的离线 oracle”多约 4 点。

这是一个很有价值的低秩诊断，却不能证明 cheap online sampler 已经拿走了大部分收益。

真正应该作为 generic baseline 的是生成时可获得的信息，例如：

* rollout length；
* student log-probability；
* total teacher–student KL；
* entropy；
* reward/correctness proxy；
* trajectory embedding；
* fixed inverse-CDF antithetic；
* scrambled Sobol/QMC。

当前代码基本没有完成这组比较。结果里的 length baseline 是真正 generic 的，但在 (N=32) 只有约 5.7%，明显低于 raw gradient oracle 的 16.1%。

因此现有证据可能也可以被解释为：

> gradient-aware 信息相对真正便宜的 observable baseline 仍有约 10 个百分点空间。

只是我们还不知道这些 gradient-aware 信息能否在线预测。

## 三、isotropic-null “去偏”在数学上不成立

代码生成 isotropic Gaussian gradients，将 Hungarian 能找到的 reduction 当作有限样本的虚假收益，然后计算：

[
R_{\mathrm{debiased}}
=====================

R_{\mathrm{real}}-R_{\mathrm{isotropic}}.
]

但对于：

[
X\sim\mathcal N(0,\Sigma),
]

合法的 exact-marginal coupling：

[
Y=-X
]

仍满足：

[
Y\sim\mathcal N(0,\Sigma),
]

并且：

[
\frac{X+Y}{2}=0.
]

所以 Gaussian population 的 pairwise optimal reduction 实际上是 100%，不是 0%。经验样本里的 isotropic Gaussian reduction 小，只是因为有限的样本池中很难找到接近 (-x) 的点，并不代表“纯噪声导致的虚假 reduction”。

因此：

* `R_oracle_debiased` 不应使用；
* 它对应的 bootstrap CI 无法用于决策；
* isotropic null 可以作为“经验 OT 收敛速度”的 diagnostic，但不能从真实结果中相减。

结果文件中 isotropic null 的 (N\to\infty) 线性截距甚至仍为 0.0865，并没有接近零，也显示三点线性拟合没有完成可靠外推。

好消息是，报告的 0.128 主结论来自 raw (N\to\infty) extrapolation，而不是上述 subtraction。因此这个问题不会完全推翻负面信号，但会推翻“多条证据互证、结论很硬”的表述。

## 四、只测了 (B=2)，没有完成预注册要求的真实 (B=8)

代码明确只解决两条 rollout 的 permutation coupling。

而预注册计划明确要求同时测试 (B=2) 和生产中的真实 (B)。

“(B=2) 是 coupling 最有利情况”并不普遍成立。对于缺乏中心对称性的分布：

* pairwise coupling 可能无法令 (g_1+g_2) 接近常数；
* 但 (B=4) 或 (B=8) 可能通过多向量平衡实现更好的 joint mixability。

也就是说，目前的“真实 gradients 缺少 (x\leftrightarrow -x) 对称性”主要否定的是 pairwise antithetic，而不自动否定 multi-marginal balancing。

如果最终算法只准备做四个独立 pair，那么当前 (B=2) 测试是相关的；如果论文故事仍然包含 MMOT 或 (B=8) joint coupling，那么这一步必须补。

## 五、0.128 的外推目前过于脆弱

每个 prompt 在每个 (N\in{8,16,32}) 上只随机抽取了一次子集，然后用三个点拟合：

[
R(N)=a/N+b.
]

当前 raw 结果是：

[
R_{N=32}=0.161,
\qquad
R_{N\to\infty}=0.128.
]

一个在预注册 15% 阈值两侧摆动的结果，不能在没有 extrapolation CI、没有 (N=64/128)、没有 repeated subsampling 的情况下称为 decisive No-Go。

另外，代码对各 prompt 的 reduction 做了普通均值：

[
\frac1P\sum_p R_p.
]

真正对应总体 within-prompt gradient variance 的指标应是：

[
R_{\mathrm{weighted}}
=====================

1-
\frac{\sum_p V_{\mathrm{method},p}}
{\sum_p V_{\mathrm{IID},p}}.
]

这会自动让高方差 prompts 获得更大权重。将 macro-average (R) 直接与 Gate 0 的 pooled (C_{\text{within}}) 相乘并不严格正确。

## 六、“低秩 3–4 维”也是初步信号，不是稳定事实

participation ratio 随样本数明显增长：

* (N=8)：median 2.62；

* (N=16)：median 3.81；

* (N=32)：median 4.44。

这很可能包含明显的有限样本向下偏差。当前结果可以支持“似乎低秩”，但不能支持“真实有效维度已经确定为 3–4”。

而且 per-prompt PC 是用当前 prompt 的全部真实 gradients 拟合的。真正廉价的方法需要测试：

* 在其他 prompts 上训练的 global PC；
* 前一个 checkpoint 的 lagged PC；
* 由 hidden state 或 KL 等在线信息预测的 scalar score。

---

# 我建议的最小补充实验

不需要继续开发 predictor 或 per-token Sinkhorn。先做一次最多 1–3 GPU-day 的“Gate 1 audit”。

## A. 先用现有数据重算，不需要 GPU

### 1. 去掉 isotropic subtraction

主结果只报告 raw exact-marginal cost，不再使用：

[
R_{\mathrm{real}}-R_{\mathrm{null}}.
]

### 2. 同时报告 macro 和 variance-weighted reduction

[
R_{\mathrm{macro}}
==================

\frac1P\sum_p R_p,
]

[
R_{\mathrm{weighted}}
=====================

1-
\frac{\sum_pV_{\mathrm{method},p}}
{\sum_pV_{\mathrm{IID},p}}.
]

最终 Gate 决策以 (R_{\mathrm{weighted}}) 为主。

### 3. repeated subsampling

对每个 prompt、每个：

[
N\in{8,16,24,32}
]

重复 50–100 次随机子采样，得到 prompt-level 和整体 CI，而不是每个 N 只抽一次。

### 4. 重新命名 baseline

分成三类：

* full-gradient oracle；
* rank-1 gradient oracle：当前 top-PC；
* genuinely observable generic：length、KL、entropy、log-prob、embedding 等。

不要再把 top-PC 称为“近乎免费”。

## B. 用现有 (N=32) 做一个 (B=8) multiway feasibility test

可以构造 (B) 个 permutation：

[
\sigma_1(i)=i,\quad
\sigma_2(i),\ldots,\sigma_B(i),
]

使每个 margin 都是经验均匀分布，并优化：

[
\frac1N\sum_i
\left|
\frac1B
\sum_{b=1}^B
g_{\sigma_b(i)}
\right|^2.
]

一个很便宜的近似方法是 coordinate descent：

1. 随机初始化 (B-1) 个 permutations；
2. 固定其他 permutations；
3. 对当前 permutation 构造 cost matrix，用 Hungarian 更新；
4. 轮流更新直到收敛；
5. 做 20–50 个随机重启。

同时比较：

* IID (B=8)；
* 四个独立 pairwise oracle；
* full (B=8) cyclic multiway coupling。

这一步完全可以只用现有 gradient dumps。

若 full (B=8) 相比四个 pair 没有明显增量，pairwise No-Go 就会稳很多。若突然出现 30%–40% reduction，说明“缺少 pairwise symmetry”并没有杀掉 multiway mixability。

## C. 只补一轮新 GPU 数据

建议配置：

* 16–32 个 anchor prompts；
* 每个 prompt 128 条 rollout；
* 两个 checkpoint：初始化 + mid-OPD；
* 同时存储三种 gradient：

  1. 当前 full-vocabulary local-KL gradient；
  2. 实际 vanilla OPD estimator；
  3. 计划使用的 vOPD residual gradient。

将 128 条 rollout 随机分成两个独立池 (A,B)，各 64 条，在两个池之间做 Hungarian：

[
\sigma^\star
============

\arg\min_\sigma
\frac1N\sum_i
C(A_i,B_{\sigma(i)}).
]

这种 cross-pool matching 避免：

* 自配对；
* 同一经验均值导致的小 N 人工抵消；
* “禁止 diagonal”带来的 without-replacement 优势。

重复 20 次随机 split，并对 prompt bootstrap。

## D. 只有 oracle 重新通过后才做 proxy

如果正确 estimator、mid checkpoint 下仍得到强 oracle，再测试：

* global PC，由其他 prompts 训练；
* lagged checkpoint PC；
* total KL；
* entropy；
* trajectory embedding；
* learned scalar score。

定义：

[
\mathrm{Recovery}
=================

\frac{V_{\mathrm{IID}}-V_{\mathrm{proxy}}}
{V_{\mathrm{IID}}-V_{\mathrm{oracle}}}.
]

当前 per-prompt in-sample PC 不计入 online Recovery。

---

# 建议的最终停止线

## 正式 No-Go：停止整个 sequential/MMOT 方向

在实际 vOPD estimator 和 mid-training checkpoint 上同时满足：

[
R_{\mathrm{pairwise,weighted}}\le15%,
]

且 95% CI 上界低于 20%；

[
R_{B=8,\mathrm{multiway,weighted}}\le20%,
]

并且：

[
C_{\mathrm{within}}(B=8)
\times
R_{B=8}
<15%.
]

这时即使 predictor 完美，能够容忍的额外开销也很低，per-token scoring + synchronization + Sinkhorn 基本没有经济空间。

## Conditional-Go：只做廉价 scalar sampler

需要满足：

* global/lagged scalar score 能恢复至少 40% oracle gain；
* 总 batch variance reduction 至少约 5%–8%；
* generation overhead 不超过 2%–3%；
* mid checkpoint 仍然成立。

否则当前 top-PC 只能作为 offline geometry observation，不能转化为方法。

## 重新 Full-Go

需要看到：

* actual vOPD 上 (B=8) weighted oracle reduction ≥30%；
* 相对真正 observable generic baseline 增量 ≥10 个百分点；
* mid checkpoint 稳定；
* proxy Recovery ≥40%。

---

## 最终建议

我会采取这个决策：

> **停止写完整 token-level Sinkhorn 系统；批准一轮很小的 Gate 1 audit；audit 之后大概率 No-Go，但现在还不应正式判死。**

目前最负面的、也最可信的信号是：即使采用 full-gradient trajectory oracle，raw pairwise reduction 可能只有约 13%–16%。结合 Gate 0，在当前配置下，完美 pairwise oracle 的 total ceiling 大约也只有：

[
0.81\times0.13\approx10.5%.
]

再乘上任何小于 1 的 proxy recovery，留给 sequential generation overhead 的空间很可能只剩 5%左右。因此完整 per-token OT 的工程前景确实很差。

但 Claude 把当前结果说成“硬 No-Go”的关键论据中，top-PC baseline 被错误地视为在线廉价方法，Gaussian null 被错误地视为应趋于零的虚假收益，真实 (B=8) 和 vOPD estimator 也没有测试。因此更准确的结论是：

> **工程上先 No-Go；科学结论暂为 provisional No-Go。补完 cross-pool、weighted、actual-estimator、(B=8) multiway 四项后，再正式结束项目。**
