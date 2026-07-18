我检查了最新提交。**Prompt allocation 大概率仍然是弱 No-Go，但目前仓库中“Multilevel OPD 明确 No-Go、效率只有 0.09–0.12”的结论有一个严重的归一化错误，暂时不能接受。**

事实上，按 `c7_decisive.py` 当前的数据和成本假设修正这个错误后，MLMC 的结果会从 No-Go 变成明显的 Go；随后还需要修正成本模型和 RTG indexing，才能得到真正的最终结论。

## 1. `c7_decisive.py` 又出现了 factor-(P) 不一致

你要估计的整体 batch gradient 是：

[
\widehat g=\frac1P\sum_{j=1}^P\widehat\mu_j.
]

因此，对无偏且 prompt 间独立的 estimator：

[
\operatorname{MSE}(\widehat g)
==============================

\frac1{P^2}
\sum_j\operatorname{Var}(\widehat\mu_j).
]

`uniform-full` 的代码是：

```python
mse_full = np.mean([...]) / P
```

因为 `np.mean` 已经除过一次 (P)，这里最终是：

[
\frac1{P^2}\sum_j\frac{V_{j,T}}{n_0},
]

这是正确的。

但 MLMC 使用的是：

```python
mse_ml = (Vjl_ev / njl).sum() / P
```

这里只除了一次 (P)，应该除以 (P^2)。

所以 `mse_ml` 被放大了 (P=24) 倍，`E_comp` 被缩小了 24 倍。

根据仓库保存的结果：

* init：(0.0878\times24\approx2.11)
* mid：(0.1180\times24\approx2.83)

而不是 0.09–0.12。

换言之：

> **在 c7 当前的其他假设不变时，修正 factor-(P) 后，MLMC 超过了你预注册的 1.5 Go 线。**

这也解释了为什么之前的 `c6` 得到了约 2.7–2.9：`c6` 中 MLMC 的方差公式确实使用了 (1/P^2)。

所以仓库里所说“c6 的 2.8 是 factor-(P) bug，c7 才正确”，恰好反了。

## 2. 但 c6 的 2.8 也不能直接相信：level cost 用错了

当前分析将 level-(\ell) correction 的成本设为：

[
c_\ell=H_\ell-H_{\ell-1}.
]

c7 中就是：

```python
clev = diff(hgrid)
```

但对于标准独立-level MLMC，要获得一条：

[
\Delta G_\ell=G_{H_\ell}-G_{H_{\ell-1}},
]

必须从头生成一条 trajectory 到 (H_\ell)。短 horizon 部分虽然随 fine trajectory 一起得到，但这条 correction 样本的实际生成成本仍接近：

[
c_\ell\approx H_\ell,
]

而不是 (H_\ell-H_{\ell-1})。

标准 MLMC 的优势依赖于 fine-level correction variance 快速下降，使高成本 fine samples 只需很少；相关理论也明确将每个 level estimator 的完整模拟成本与 correction variance 一起考虑。([PubsOnLine][1])

只有当你设计一种“先生成大量短 rollout，再选择其中一部分继续”的嵌套 continuation estimator 时，增量成本才可能成立。但这时：

* 各 level estimator 不再独立；
* sample counts 必须满足嵌套关系；
* 需要计算 level 间 covariance；
* 不能继续使用简单的 (\sum V_\ell/n_\ell) 公式。

因此当前存在两个方向相反的 bug：

1. factor-(P) 将 MLMC 效率低估约 24 倍；
2. incremental-cost 将 MLMC 效率高估，因为独立 correction 的真实成本应接近完整 (H_\ell)。

我用结果文件中的平均 level variances 做了一个粗略重算：

* 使用 incremental cost：约 2.4–2.6；
* 使用完整 horizon cost：init 约 0.7，mid 约 0.9。

这只是 aggregate approximation，不是最终结果，但说明真正答案很可能位于临界区，而不是仓库当前声称的“差十倍”。

## 3. Truncation 的 MSE 也没有放在统一基准上

c7 对 truncation 使用：

[
\frac1P\sum_j
\left(
|b_j|^2+\frac{V_{j,H}}{n_H}
\right),
]

但对 uniform-full 使用的是 batch-average MSE：

[
\frac1{P^2}\sum_j\frac{V_{j,T}}{n_0}.
]

这是两种不同评价指标：

### 若评估平均 per-prompt MSE

应该都用：

[
\frac1P\sum_j\operatorname{MSE}_j.
]

此时 `mse_full` 不应再额外除以 (P)。

### 若评估 batch-gradient MSE

truncation 的 bias 应该是：

[
\left|
\frac1P\sum_j
(\mu_{j,H}-\mu_{j,T})
\right|^2,
]

而不是：

[
\frac1P\sum_j
|\mu_{j,H}-\mu_{j,T}|^2.
]

所以当前 truncation 的 0.34–0.36 也没有可比意义。

## 4. Horizon dump 仍使用了 inclusive RTG

代码定义：

[
G_t=\sum_{k\ge t}c_k
]

并计算：

[
\sum_tG_t\nabla\log\pi(y_t\mid h_t).
]

但这里 (c_t) 是在采样 (y_t) 之前、根据 prefix (h_t) 上的 student/teacher distributions 计算的。因此 (y_t) 只能影响 (k>t) 的成本，正确的 causal score term 应该是：

[
G_t^+
=====

\sum_{k>t}c_k.
]

当前多出的：

[
c_t\nabla\log\pi(y_t\mid h_t)
]

条件期望为零，因此不会引入 bias，但会增加不必要的方差。

这对 horizon/MLMC 尤其重要，因为它可能夸大晚期 increment variance。仓库将 MLMC 失败归因为“96% variance 位于最后两层”，但从保存的 aggregate 数据看：

* mid checkpoint 最后两层约占 97%；

* init checkpoint 最后两层约占 80%。

mid 的 tail domination 确实很强，但应先去掉这个零均值 score noise，再判断它是否是 OPD 本身的性质。

## 5. Prompt allocation 的结论较可能成立，但实现也需修正

### “uniform” baseline 实际并不 uniform

代码中：

```python
"uniform": alloc_from_score(np.ones(P), cost, C_base)
```

而 `alloc_from_score` 会得到：

[
n_j\propto\sqrt{\frac1{c_j}}.
]

真正的 uniform-rollout baseline 应该是：

[
n_j=8
]

对所有 prompts 相同。

当前 baseline 已经根据 cost 做了重新分配，所以 oracle 相对它的 gain 可能被低估。

### 结果文档抄错了一部分数字

`RESULTS_GATEP.md` 写：

* init / RTG：oracle 9.3%，ratio 12.3×；
* init / value：oracle 4.8%，ratio 3.6×。

但 JSON 实际是：

* init / RTG：oracle 3.68%，ratio 6.16×；

* init / value：oracle 9.33%，ratio 12.28×。

需要修正文档。

### ceiling 不是 CV 的纯函数

精确的 equal-cost oracle reduction 是：

[
R^\star
=======

1-
\frac{(\mathbb E\sqrt V)^2}{\mathbb E V}.
]

它不只由：

[
\operatorname{CV}(V)
]

决定，还依赖 (V) 的完整分布形状。仓库里的 CV 表格大致对应 log-normal 假设，但没有注明。

不过从目前经验 oracle 只有约 4%–10%、proxy 经常为负来看，**prompt allocation 最终仍很可能是弱 No-Go**。这也与 DynaMO 的适用条件形成合理对比：DynaMO 在 RLVR 中利用不同问题之间明显的 reward/gradient variance heterogeneity，而你们的 OPD gradients 在当前 GSM8K 设置下似乎没有足够广泛的异质性。([arXiv][2])

## 建议的最后一次修正版实验

不要再生成新数据，现有 dumps 足够。

### Gate P 修正

1. baseline 直接设 `n=np.full(P, 8)`；
2. continuous oracle 先不 rounding：
   [
   n_j=C\frac{\sqrt{V_j/c_j}}{\sum_k\sqrt{V_kc_k}};
   ]
3. 报告 exact empirical ceiling，而不是用 CV 表；
4. 做 50–100 次 cal/eval split；
5. 如果正确 oracle仍低于 15%，正式 Prompt No-Go。

### Gate M 修正

同时跑两个定义清楚的版本。

#### 标准独立-level MLMC

[
\operatorname{MSE}_{ML}
=======================

\frac1{P^2}
\sum_{j,\ell}
\frac{V_{j,\ell}}{n_{j,\ell}},
]

[
\sum_{j,\ell}n_{j,\ell}c_{j,\ell}
\le C,
]

其中：

[
c_{j,\ell}
==========

\mathbb E[\min(T_j,H_\ell)],
]

而不是 increment length。

先把 RTG 改成：

[
G_t^+=\sum_{k>t}c_k.
]

#### Nested-continuation estimator

若确实希望使用 (H_\ell-H_{\ell-1}) 的增量成本，应单独推导：

* (N_1\ge N_2\ge\cdots\ge N_L)；
* 从 (N_{\ell-1}) 个 prefixes 中随机继续 (N_\ell) 个；
* 正确的 telescoping weights；
* level covariance；
* continuation selection 必须随机或做 importance correction。

不要把它与 independent-level MLMC 公式混用。

## 最终判断

目前我不会接受仓库中的：

> Multilevel E_comp = 0.09–0.12，约十倍劣于 uniform，因此 clean No-Go。

这个结论来自一个明确的 factor-(P) 错误。按当前假设修正后反而是 2.1–2.8。

但我也不会现在宣布 MLMC Go，因为当前 incremental cost 低估了独立 level correction 的真实成本，而且 RTG 中仍包含额外零均值噪声。**真实结果很可能接近 1，必须按上述统一公式重算。**

至于 horizon truncation，文献已经有非常强的实证信号：TOPD 报告仅使用 10% horizon 仍可匹配 full OPD，POPD 最多约 3× 加速；ESR 和 Prune-OPD 也分别报告短 horizon 或动态 truncation 能保持甚至提高性能。([arXiv][3])

所以这次最合理的状态应是：

| 方向                        | 当前状态                            |
| ------------------------- | ------------------------------- |
| Prompt rollout allocation | 大概率弱 No-Go，但需修 uniform baseline |
| Independent MLMC          | **未决，c7 结论无效**                  |
| Nested continuation MLMC  | 尚未正确建模                          |
| Horizon truncation        | 有效概率高，但已有工作拥挤，必须做真实训练           |
| Joint prompt × horizon    | 在 Prompt 和 MLMC 修正前不能判定         |

这次不建议再扩展实验规模；先修正三处数学实现——factor-(P)、full-level cost、exclusive-future RTG。它们足以在同一批 dumps 上真正决定 MLMC 是 Go 还是 No-Go。

[1]: https://pubsonline.informs.org/doi/pdf/10.1287/opre.1070.0496?utm_source=chatgpt.com "Multilevel Monte Carlo Path Simulation | Operations Research"
[2]: https://arxiv.org/abs/2602.19208?utm_source=chatgpt.com "How to Allocate, How to Learn? Dynamic Rollout Allocation and Advantage Modulation for Policy Optimization"
[3]: https://arxiv.org/abs/2605.31490?utm_source=chatgpt.com "Are Full Rollouts Necessary for On-Policy Distillation?"
