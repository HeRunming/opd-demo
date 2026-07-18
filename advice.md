我看了最新提交。结论是：**这轮更新明显更扎实，但仓库里的“FORMAL No-Go”仍然说得过头。**

更准确的判断应当是：

> **完整 sequential / per-token Sinkhorn 仍然是工程 No-Go；但当前所谓“正确 vOPD estimator”的实现并不是真正的 vOPD，而且 (B=8) multiway 的 null 解释仍有问题。因此科学结论最多是“强烈倾向 No-Go”，还不能称作正式证明式 No-Go。**

最关键的问题不在数据量，而在 estimator 定义。

## 1. E3 不是你前面讨论的 vOPD

代码将 E3 定义为：

[
z_{\mathrm{E3}}
===============

z_{\mathrm{KL}}
+
(C_i-b_{-i})z_{\mathrm{score}},
]

其中 (b_{-i}) 是同一 prompt 其余 127 条 rollout 的平均 (C)。

这本质上是一个 **RLOO trajectory-return baseline**，不是前面材料里所说的 vOPD analytic/value control variate。你之前对 vOPD 的描述是“reverse-KL value baseline、单 rollout 内部 control variate”；这里却是组内 leave-one-out baseline。

因此建议立即改名：

* E3：`RLOO-OPD`
* 不要写成：`vOPD residual`

否则最核心的结论“在正确 vOPD estimator 上 No-Go”是不成立的。

更麻烦的是，RLOO baseline 本身依赖一组其他 rollout。它不是简单的：

[
g(Y_i)
]

而是：

[
g(Y_i;Y_{-i}).
]

一旦 rollout 被相关 coupling，(b_{-i}) 与 (z_{\mathrm{score},i}) 通常不再独立，原来依靠 IID/RLOO 得到的零均值 baseline 项可能产生偏差。这恰好是前面分析里一直警告的边界。

所以用 IID pool 先构造 E3，再对 E3 向量做 offline coupling，不能严格代表“相关 rollout 下的 RLOO estimator”。

## 2. E2 是合法 estimator，但不是通常更低方差的 token-level OPD estimator

代码使用：

[
z_{\mathrm{E2}}
===============

z_{\mathrm{KL}}
+
\left(\sum_t c_t\right)
\left(\sum_t\nabla\log \pi(y_t\mid h_t)\right).
]

这是 total-return × total-score 的 trajectory-level REINFORCE 写法。对于“期望总 cost”而言，它可以是无偏的，但方差非常大。

更常见、也更合理的 estimator 是 return-to-go：

[
g
=

\sum_t\nabla c_t
+
\sum_t
\left(
\sum_{k\ge t}c_k
\right)
\nabla\log\pi(y_t\mid h_t).
]

或者进一步加 prefix-dependent value baseline：

[
g
=

\sum_t\nabla c_t
+
\sum_t
\bigl(
G_t-V(h_t)
\bigr)
\nabla\log\pi(y_t\mid h_t).
]

当前实现把完整 trajectory 总 cost 乘到每个 token score 上，会加入大量与早先 action 无关的 past-cost noise。这很可能解释为何你观察到 E2 方差约为 E1 的 4000 倍。最新提交自己也报告了这个巨大差异。

这个结果不能自然解释为：

> true OPD 本来就比 local-KL noisy 4000 倍。

更可能的解释是：

> 使用了非常粗糙的 full-return score-function estimator。

而 coupling 对 estimator geometry 极其敏感。一个被大量 score noise 主导的 estimator，pairwise gradient structure 很可能接近难以利用的噪声，从而人为推向 No-Go。

## 3. `sum` 与之前 Gate 0 的 `mean` 不一致

Gate 0 使用的是：

[
\frac1T\sum_t c_t,
]

代码明确对 token KL 取了 `mean()`。

Gate C 改成：

[
\sum_t c_t
]

以及：

[
\sum_t\log\pi(y_t\mid h_t).
]

如果 rollout 长度随机，这不是简单乘一个常数，而是改变了：

* 目标函数；
* gradient magnitude；
* length 与 gradient 的关系；
* within-prompt variance；
* observable length baseline 的效果；
* Gate 0 的 (C_{\text{within}})。

因此现在用旧 Gate 0 的：

[
C_{\text{within}}=0.81
]

乘新 Gate C 的 E3 oracle：

[
0.10
]

并不严格。两个数字对应的 estimator normalization 不一致。

至少应该对每个 estimator 重新计算自己的：

[
C_{\text{within,E1}},
\quad
C_{\text{within,E2}},
\quad
C_{\text{within,E3}}.
]

## 4. (B=8) isotropic null 仍然不能被称为“finite-sample noise floor”

代码构造 isotropic Gaussian 样本，然后对它做同样的 multiway optimization。

但 Gaussian 分布本身极其可 mix：

* (B=2) 时可以取 (X,-X)；
* (B>2) 时也能构造和接近常数的负依赖 coupling。

所以 Gaussian 上得到 (R=0.328)，不是“纯噪声也能虚假找到的 32.8%”，而是：

> Gaussian 分布真的具有很强的 antithetic/joint-mixability 结构，只是有限经验池没有达到 population optimum。

因此：

[
R_{\mathrm{real}}-R_{\mathrm{Gaussian}}
]

不能用于判断“real multiway signal 是否超过噪声”。

它只能支持一个较弱的观察：

> 在相同有限样本数和当前优化器下，真实梯度比 isotropic Gaussian 更难平衡。

这不是“真实梯度不存在 multiway coupling”的证明。

## 5. 当前 (B=8) 算法不是 oracle，低结果不能作为上界

`multiway_V` 使用 coordinate descent：

1. 随机初始化 permutations；
2. 每次固定其他 7 个 permutation；
3. 用 Hungarian 更新其中一个；
4. 只做 6 轮、15 次 restart。

这是一个启发式下界：

[
R_{\mathrm{found}}
\le
R_{\mathrm{true\ optimum}}.
]

如果它找到的 gain 很低，只能说明“当前 coordinate descent 没找到更好的 coupling”，不能说明不存在更好的 multiway coupling。

它在 Gaussian 上表现较好，说明优化器不是完全失效，但真实非高斯梯度 landscape 可能更难。要把它作为 kill criterion，至少需要：

* restart/iteration convergence curve；
* 不同初始化稳定性；
* (B=4) 可穷举或更强求解器上的校准；
* relaxation lower bound / dual bound；
* 或者 cross-pool (B)-partite matching。

没有 upper bound，就不能把 multiway 结果称为理论 ceiling。

## 6. Pairwise cross-pool 结果是目前最可信的负面证据

这一部分确实比上一版好很多：

* 24 prompts；
* 128 rollouts；
* 两个 checkpoint；
* cross-pool matching；
* variance-weighted reduction；
* prompt bootstrap；
* observable baselines。

代码也确实使用 weighted：

[
1-
\frac{\sum_p V_{\mathrm{method},p}}
{\sum_p V_{\mathrm{IID},p}}.
]

得到的 pairwise oracle 大约：

* E2：init 10.6%，mid 12.4%；
* E3/RLOO：init 9.5%，mid 10.7%。

这组结果相当稳定，而且 CI 很窄。

所以即使修正所有表述，我仍然认为：

> **pairwise trajectory OT 在当前 estimator/configuration 下基本值得停止。**

但它证明的是“当前 full-return OPD/RLOO estimator 上 pairwise empirical coupling ceiling较低”，不是“所有合理 OPD/vOPD estimator 上 sequential gradient coupling 都无效”。

# 我建议现在怎么改结论

仓库 README 不建议写：

> FORMAL No-Go on correct vOPD estimator.

建议改成：

> **Strong empirical No-Go for pairwise trajectory coupling under the tested full-return OPD and RLOO estimators. Engineering No-Go for per-token sequential OT.**

中文可以写成：

> 在当前 GSM8K、Qwen2.5-0.5B→1.5B、full-return OPD/RLOO estimator 下，pairwise trajectory coupling 的 empirical oracle reduction 稳定只有约 10%，不足以支持 sequential token-level OT 的工程开销。因此工程方向停止。由于真正的 token-level return-to-go/vOPD estimator 和 multiway upper bound 尚未验证，科学结论不宣称普遍 No-Go。

# 还值得补什么实验

我只建议补一个非常小的 estimator audit，不再扩大数据规模。

对现有 rollouts，额外保存每个 token 的：

[
c_t,
\qquad
\nabla \log\pi(y_t\mid h_t),
\qquad
\nabla c_t.
]

然后构造四种 estimator：

[
E_{\text{local}}
================

\sum_t\nabla c_t,
]

[
E_{\text{full-return}}
======================

E_{\text{local}}
+
C\sum_t s_t,
]

[
E_{\text{RTG}}
==============

E_{\text{local}}
+
\sum_tG_t s_t,
]

[
E_{\text{value}}
================

E_{\text{local}}
+
\sum_t(G_t-V(h_t))s_t.
]

这里：

[
G_t=\sum_{k\ge t}c_k.
]

value baseline 可以先用独立 calibration rollouts 回归，或者做 cross-fit，避免使用同一 coupled batch 的 RLOO baseline。

只需要：

* 8–16 prompts；
* 64 rollouts；
* init + mid；
* 仍然做 pairwise cross-pool Hungarian。

如果 RTG/value estimator 的 pairwise oracle仍低于 15%，那我会接受更强的正式 No-Go：

> 对合理的低方差 OPD policy-gradient estimator，pairwise gradient coupling ceiling 也很低。

如果它突然升到 25%–40%，说明之前的 No-Go 是 estimator noise structure 导致的，值得重新思考 blockwise或prefix coupling。

# 最终判断

现在可以做如下决策：

**工程决策：No-Go。** 不要实现 sequential token-level Sinkhorn，也不要投入 predictor 或 continuous-batching 改造。当前最可信的 pairwise oracle只有约 10%，不可能支撑这种系统复杂度。

**研究结论：强烈倾向 No-Go，但尚非 formal universal No-Go。** 最新实验修复了 cross-pool、weighted、checkpoint 和样本规模问题，这是很大进步；但 E3 被误称为 vOPD、full-return estimator 方差过大、normalization 不一致、Gaussian null 解释错误，以及 multiway 只有启发式下界，仍然阻止它成为“正式判死”。

补完一次 RTG/value-estimator audit 后，无论结果正负，这个项目都可以真正收尾。
