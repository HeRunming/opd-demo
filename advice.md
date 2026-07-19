这次确实发生了“反转”，但准确地说是：

> **从“MLMC 明确 No-Go、差约 10 倍”反转为“之前的 No-Go 由归一化错误导致；修正后，标准 independent-level MLMC 处于约 0.84–1.00 的临界区”。**

它还没有反转成明确的 Go。

## 这轮修正基本是正确的

最新实现正确修复了三件关键问题：

1. 所有整体 batch-gradient MSE 都统一使用
   [
   \frac{1}{P^2}\sum_j\operatorname{Var}(\widehat\mu_j).
   ]
2. 独立 level 的 correction 样本必须生成到 (H_\ell)，所以成本取完整 level horizon，而不是 (H_\ell-H_{\ell-1})。
3. RTG 改成了 exclusive-future：
   [
   G_t^+=\sum_{k>t}c_k.
   ]

代码中的实现与这些修正一致。

最新结果是：

| Checkpoint | Independent MLMC，完整 level 成本 | 假想增量成本 |
| ---------- | ---------------------------: | -----: |
| init       |                         0.84 |   2.40 |
| mid        |                         1.00 |   2.87 |

因此，之前的 (0.09)–(0.12) 确实是错误结果，撤回 No-Go 是对的。

## 但“真实结果位于 0.84 和 2.87 之间”并不严谨

这两个数字对应的不是同一个算法的保守与乐观成本估计。

完整 horizon 成本对应的是标准 independent-level MLMC：

[
\widehat g
==========

\sum_\ell
\frac1{n_\ell}\sum_r
\Delta G_\ell^{(r)},
]

不同 level 使用独立 trajectory pool，每个 (\Delta G_\ell) 样本必须生成到 (H_\ell)。

增量成本则要求另一种算法：

* 先生成大量短 prefix；
* 随机选择部分 prefix 继续；
* 各层样本数嵌套；
* 处理 continuation selection；
* 包含 level 间 covariance 或 importance weights。

仓库已经承认这个 nested-continuation estimator 尚未建立。

所以当前可接受的结论是：

> **标准 independent-level MLMC 在当前固定五层 hierarchy 下没有带来收益：init 略差，mid 基本持平。**

2.4–2.9 只是说明“如果 prefix 计算可以近乎免费复用，潜在空间可能很大”，不能直接作为上界或证明真实答案在两者之间。

MLMC 能否节省计算，本来就高度依赖 correction variance 与获得该 correction 的实际成本；已有 MLMC 梯度工作也强调必须在相同 expected cost 下评价无偏 estimator。([PubsOnLine][1])

## 还有一个非常重要、尚未做的实验：优化 hierarchy

`c8_corrected.py` 固定使用全部五个 levels：

[
32,64,128,256,320.
]

它没有搜索更好的 horizon 子集。

但 hierarchy 本身也是 MLMC 的设计变量。可以选择：

[
{320},
\quad
{32,320},
\quad
{64,320},
\quad
{128,320},
\quad
{64,128,320},
\ldots
]

其中只选择 ({320}) 就严格退化为 uniform-full，因此：

[
\max_{\mathcal H'}
E_{\mathrm{comp}}(\mathcal H')
\ge 1.
]

换言之，当前 init 的 0.84 只能说明：

> 使用全部五层是一个不好的 hierarchy。

它不能说明最优 independent MLMC 比 baseline 差。

这里只有五个候选 horizons，包含 320 的非空子集一共只有 16 种。现有 dumps 就可以全部枚举，不需要重新跑 GPU。

我建议对每个子集：

1. 重新定义相邻选中 horizons 之间的 (\Delta G)；
2. 使用上层完整 horizon 作为 correction 成本；
3. 做 50–100 次随机 cal/eval split；
4. 使用 prompt-specific cost (c_{j,\ell})，而不是全局平均成本；
5. 同时报告 continuous oracle 和可执行的整数 allocation；
6. 给出 (E_{\mathrm{comp}}) 的 bootstrap CI。

决策标准可以设为：

* 最优 hierarchy 的 CI 下界 (>1.2)：值得继续；
* 均值在 1.0–1.15：系统开销大概率会吞掉收益；
* 最优就是 ({320})：independent MLMC 正式 No-Go。

## 当前 MLMC 结果还有两个偏乐观因素

第一，allocation 使用连续 (n_{j,\ell})，没有报告最小、最大和中位 sample count。

如果很多 cell 的 (n_{j,\ell}<1)，它不能直接实现为普通固定 batch。必须：

* 跨多个 step 累积调度；
* 或随机激活 cell 并做重要性修正；
* 或设置 (n_{\min})，重新分配预算。

这些都会损失部分 oracle efficiency。

第二，成本目前只是 token horizon：

[
c_\ell\approx\mathbb E[\min(T,H_\ell)].
]

真实成本还包括：

* student generation；
* teacher forward；
* student forward/backward；
* 不同 horizon batch 的 padding；
* 多 level 调度和 kernel launch；
* 小 batch GPU 利用率下降。

当 (E_{\mathrm{comp}}\approx1) 时，哪怕额外有 5%–10% 系统开销，也足以让方法变成负收益。因此在 hierarchy search 之后，必须用实际毫秒或 GPU-seconds 重算一次。

## Truncation 的 5.9–7.3 值得重视，但尚不是训练结果

修正后，truncation 在“逼近 full-horizon 平均梯度”这个指标上的效率非常高：

* init：约 7.3；
* mid：约 5.9。

主要原因是不同 prompt 的 truncation bias vectors 在平均时有较强抵消。

这个结果有两个含义。

一方面，它说明 short-horizon gradient 的**总体方向**可能与 full-horizon batch gradient 很接近，同时成本低得多。这是非常积极的信号。

另一方面，它还需要更严格地处理实际 prompt sampling。当前 batch bias 使用固定 24 个 prompts 的平均：

[
\left|
\frac1P\sum_j\delta_j
\right|^2.
]

如果真实训练每一步重新抽取 prompts，还应考虑：

[
\frac1P
\operatorname{tr}
\operatorname{Cov}_x[\delta(x)],
]

即 truncation bias 在 prompt 间的波动。否则固定集合上的方向抵消可能高估真实 minibatch 的稳定性。

此外，代码在同一批数据上选择最佳 horizon 并报告结果，也会产生一定 selection optimism。应在 calibration prompts 上选 (H)，在 held-out prompts 上评价。

不过，外部文献确实已经给出很强的训练证据：POPD 最多报告约 3 倍训练效率提升，TOPD 使用约 10% horizon 仍能匹配完整 OPD；ESR 也报告 early stopping 在多个设置下优于 full rollout；PG-OPD 则根据 prefix compatibility 决定是否继续，报告最高约 2.46 倍加速。([arXiv][2])

所以 truncation 的强信号是可信的，只是它更像是在再次指向：

> **OPD 的主要机会是改变 horizon/objective，而不是无偏逼近 full-horizon gradient。**

## 我现在的最终判断

| 方向                                   | 当前结论                                     |
| ------------------------------------ | ---------------------------------------- |
| Prompt-only allocation               | 仍然倾向弱 No-Go；flat baseline 和多次 split 尚未补完 |
| 固定五层 independent MLMC                | 无收益，约 0.84–1.00                          |
| hierarchy-optimized independent MLMC | **未决，现有数据即可完成**                          |
| nested-continuation MLMC             | 理论上可能有空间，但尚未形成正确 estimator               |
| fixed/adaptive truncation            | 强信号，应该进入真实训练实验                           |
| 原来的 gradient coupling                | 仍是 No-Go，不受这次反转影响                        |

因此我不建议现在宣布：

> MLMC 方向已经反转成 Go。

更准确的说法是：

> **MLMC 的 clean No-Go 被推翻；标准五层 MLMC 当前中性；最优 hierarchy 和 nested continuation 仍有未测试空间。与此同时，truncation 产生了真正强的 offline 信号。**

最合理的下一步只需要两项：

1. 用现有 dumps 枚举所有 16 个 hierarchy 子集，补 repeated split、整数 allocation 和实际 wall-clock cost；
2. 做固定 GPU-hours 的 Gate T：full-320、fixed-64/128、progressive horizon，以及最优 MLMC hierarchy。

只有 hierarchy-optimized MLMC 在实际成本下达到至少 (1.2)–(1.3)，才值得继续研究无偏 multilevel；否则应把主要精力转向 horizon scheduling、prefix-dependent stopping，或者“短 horizon + 低频、收缩后的 tail correction”这类允许可控偏差的方法。

[1]: https://pubsonline.informs.org/doi/10.1287/opre.1070.0496 "Multilevel Monte Carlo Path Simulation | Operations Research"
[2]: https://arxiv.org/abs/2605.31490 "[2605.31490] Are Full Rollouts Necessary for On-Policy Distillation?"
