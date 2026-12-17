# Mixture of Experts (MoE), explained simply

A normal transformer sends every token through one big feed-forward block.
A **Mixture of Experts** layer keeps many blocks, called **experts**, and runs only a few of them for each token. The model can store a lot of knowledge while each token stays cheap to process.

This README covers five ideas. Each one fixes a problem left by the one before it.

| # | Idea | Problem it solves |
|---|---|---|
| 1 | [Classic sparse MoE](#1-classic-sparse-moe) | One big block is expensive for every token |
| 2 | [Capacity and balancing loss](#2-capacity-dropping-and-the-balancing-loss) | Too many tokens go to one expert |
| 3 | [Small experts + shared expert](#3-small-experts-plus-a-shared-expert) | Experts are too general and repeat the basics |
| 4 | [Sigmoid, bias, scaling](#4-sigmoid-router-bias-and-scaling-factor) | The balancing loss hurts what the router learns |
| 5 | [Fast dispatch](#5-fast-dispatch) | Running hundreds of experts one by one is slow |

**One analogy for everything:** a clinic. Patients are tokens, doctors are experts, and the receptionist is the router.

## Symbols used

The same symbol means the same thing everywhere below.

| Symbol | Meaning |
|---|---|
| $x$ | One token, as a vector of size $d$ |
| $T$ | Number of tokens in the batch |
| $N$ | Number of experts the router can choose from |
| $k$ | Number of experts chosen for each token |
| $E_i(x)$ | Output of expert $i$ for token $x$ |
| $z_i$ | Raw router score for expert $i$ |
| $p_i$ | Softmax probability for expert $i$ |
| $s_i$ | Sigmoid score for expert $i$, between 0 and 1 |
| $b_i$ | Bias of expert $i$, used only for choosing |
| $A$ | The set of $k$ experts chosen for this token ("active" experts) |
| $w_i$ | Final weight of expert $i$ |
| $n_i$ | Number of tokens sent to expert $i$ (its load) |
| $y$ | Output of the MoE layer |

Read $\sum_{i \in A}$ as "add up over the chosen experts only".

---

## 1. Classic sparse MoE

**In the clinic:** the receptionist scores every doctor for a patient, sends the patient to the best two, and combines their advice.

**Step 1. Score every expert.** The router is one small matrix $W$.

$$z = xW$$

**Step 2. Turn scores into probabilities** that add up to 1.

$$p_i = \frac{e^{z_i}}{\sum_{j=1}^{N} e^{z_j}}$$

**Step 3. Keep the $k$ largest.** Call this set $A$. The other experts are not run at all.

**Step 4. Rescale** so the kept weights add up to 1 again.

$$w_i = \frac{p_i}{\sum_{j \in A} p_j}$$

**Step 5. Add up the chosen outputs.**

$$y = \sum_{i \in A} w_i E_i(x)$$

**Example** with $N = 4$ and $k = 2$:

```
raw scores z        2.0    0.5    1.2   -0.3
softmax p           0.56   0.13   0.25   0.06
keep top 2          yes    no     yes    no
weights w           0.69   -      0.31   -

y = 0.69 * E1(x) + 0.31 * E3(x)
```

**How the router learns:** choosing the top $k$ has no gradient, but the weights $w_i$ do.

**Problem left:** the router can send almost everything to one favourite expert. That expert trains more, gets better, and becomes even more popular.

---

## 2. Capacity, dropping, and the balancing loss

*(Switch Transformer, GShard)*

**In the clinic:** each doctor has a fixed number of chairs. Patients who find no chair move on without seeing a doctor. We also train the receptionist to stop crowding one doctor.

### Capacity

GPUs like fixed shapes, so every expert gets the same number of slots, $C$.

$$C = \left\lceil \frac{T}{N} \times c \right\rceil$$

- $T / N$ is the fair share of tokens per expert.
- $c$ is the **capacity factor**, a little extra room such as 1.25.
- $\lceil \cdot \rceil$ means "round up".

**Example:** $T = 12$, $N = 4$, $c = 1.25$ gives $3.75$, so $C = 4$ slots.

If 7 tokens want expert 1, then 4 fit and **3 are dropped**. A dropped token skips the expert and continues unchanged through the residual connection. Empty slots in quiet experts are filled with zeros and still computed.

| Capacity factor | Dropped tokens | Wasted compute |
|---|---|---|
| Small | More | Less |
| Large | Fewer | More |

### Balancing loss

Capacity only limits the damage. This extra loss teaches the router to spread tokens out. Switch sends each token to one expert, so $k = 1$ here.

$$L_{\text{aux}} = \alpha N \sum_{i=1}^{N} f_i P_i$$

| Part | Formula | Meaning | Gradient? |
|---|---|---|---|
| $f_i$ | $n_i / T$ | Share of tokens that went to expert $i$ | No, it is a count |
| $P_i$ | average of $p_i$ over all $T$ tokens | How much the router favours expert $i$ | Yes |
| $\alpha$ | 0.01 in Switch | How strict the penalty is | - |

The loss is large when an expert is both **crowded** ($f_i$) and **favoured** ($P_i$). The router learns through $P_i$, and $f_i$ decides how hard to push.

**Example** with $N = 4$:

```
crowded    f = 7/12, 2/12, 2/12, 1/12    P = 0.5, 0.2, 0.2, 0.1     N * sum(f*P) = 1.47
balanced   f = 1/4 each                  P = 1/4 each               N * sum(f*P) = 1.00
```

The total training loss is:

$$L = L_{\text{language}} + L_{\text{aux}}$$

**Problem left:** the two losses pull against each other. If $\alpha$ is too high, tokens go to the wrong expert just to keep things even. If it is too low, the crowding stays.

---

## 3. Small experts plus a shared expert

*(DeepSeekMoE)*

**In the clinic:** replace general doctors with many specialists, and add one nurse whom every patient sees.

### Small experts

Cut each expert into 4 smaller ones and choose 4 times as many. Each token costs the same, because 8 quarter-size experts equal 2 full-size ones. But the number of possible teams grows enormously.

$$\binom{16}{2} = 120 \qquad \longrightarrow \qquad \binom{64}{8} = 4426165368$$

Here $\binom{N}{k}$ means "the number of ways to choose $k$ experts out of $N$". With about 4.4 billion teams instead of 120, each expert can focus on something narrow.

### Shared expert

Every expert would otherwise relearn the same basics, such as grammar. So one expert runs for **every** token and holds that common knowledge.

$$y = E_{\text{shared}}(x) + \sum_{i \in A} w_i E_i(x)$$

- $E_{\text{shared}}$ has no weight, because the router never chooses it.
- It is not free. To keep the cost equal, use 1 shared + 7 routed experts instead of 8 routed ones.

**Problem left:** nothing here stops crowding. We still need balance, without a loss that disturbs the router.

---

## 4. Sigmoid router, bias, and scaling factor

*(DeepSeek-V3)*

### Sigmoid: score each expert alone

**In the clinic:** each doctor gets their own mark from 0 to 1, instead of sharing 100 points with the others.

$$s_i = \frac{1}{1 + e^{-z_i}}$$

With softmax, raising one score lowers all the others. With sigmoid, the others do not move, so several experts can score high together.

### Bias: a "busy" sign on the door

**Choose** the experts using score plus bias:

$$A = \text{the } k \text{ experts with the largest } s_i + b_i$$

**Weight** them using the original score only:

$$w_i = \frac{s_i}{\sum_{j \in A} s_j}$$

> The bias decides **who** is chosen. The original score decides **how much** they count.

**Example** with $k = 2$:

```
expert   score s   bias b   s + b   chosen   weight w
E1       0.88      -0.20    0.68    no       -
E2       0.73       0.00    0.73    yes      0.73 / 1.42 = 0.51
E3       0.69      +0.10    0.79    yes      0.69 / 1.42 = 0.49
E4       0.38      +0.05    0.43    no       -
```

E1 has the best score but is overloaded, so it is skipped this time.

**Updating the bias.** After each training step, compare the load $n_i$ of each expert with the average load:

$$n_{\text{avg}} = \frac{kT}{N}$$

| Load | Update |
|---|---|
| Too busy, $n_i$ above $n_{\text{avg}}$ | $b_i \leftarrow b_i - \gamma$ |
| Too quiet, $n_i$ below $n_{\text{avg}}$ | $b_i \leftarrow b_i + \gamma$ |

$\gamma$ is a tiny step. DeepSeek-V3 uses 0.001 for most of training and 0 at the end. No gradient is involved.

This method is called "auxiliary-loss-free", but V3 still keeps a very small balancing loss ($\alpha = 0.0001$) to avoid extreme cases inside one sequence.

### Scaling factor: a volume knob

The weights $w_i$ add up to 1, so the routed output is an **average** of $k$ vectors. If those vectors point in unrelated directions, they partly cancel and the average is short.

Suppose each expert output has length $r$, the directions are unrelated, and all weights equal $1/k$. Then:

$$\text{length of the average} = \frac{1}{k} \sqrt{k r^2} = \frac{r}{\sqrt{k}}$$

For $k = 8$ that is only $0.35 r$, so the shared expert would drown out the others. Multiplying by $\sqrt{k}$ restores the size:

$$\lambda = \sqrt{k} = \sqrt{8} \approx 2.828$$

This is a good default, not a law. Real expert outputs are not perfectly unrelated, and real models choose their own value:

| Model | Routed experts $N$ | Chosen $k$ | Shared | Scaling factor $\lambda$ |
|---|---|---|---|---|
| DeepSeek-V3 | 256 | 8 | 1 | 2.5 |
| Kimi K2 | 384 | 8 | 1 | 2.827 |

### The full formula

$$y = E_{\text{shared}}(x) + \lambda \sum_{i \in A} w_i E_i(x)$$

---

## 5. Fast dispatch

**In the clinic:** group patients by doctor first, instead of searching the whole waiting room once per doctor.

The maths does not change here. Only the order of the work does. There are $kT$ token-to-expert assignments to process in each layer.

| Method | How it works | Weak point |
|---|---|---|
| **Python loop** | For each expert: scan all assignments, gather its tokens, run, put back | $N$ scans and $N$ small GPU jobs |
| **Sort first** | Sort once by expert, so each expert's tokens are one slice | Still one job per expert |
| **Padded batch** | One batched multiply, every expert padded to the same number of rows | Many empty rows |
| **Block-sparse (MegaBlocks)** | One multiply, and busy experts simply get more blocks | Needs a special GPU kernel |

### Why sorting helps

$$\text{loop: } N \times kT \text{ checks} \qquad \text{sort: about } kT \log_2(kT) \text{ steps}$$

With $N = 256$, $T = 4096$, $k = 8$, that is about 8.4 million checks against about 0.5 million steps.

### Why blocks beat padding

A padded batch makes every expert as tall as the busiest one:

$$\text{rows}_{\text{padded}} = N \times \max_i n_i$$

Blocks round each expert up only to the next multiple of the block size $B$:

$$\text{rows}_{\text{blocks}} = \sum_{i=1}^{N} B \left\lceil \frac{n_i}{B} \right\rceil$$

**Example** with loads 3, 2, 2, 1 and $B = 1$:

```
padded:  4 * 3         = 12 rows, 4 of them empty
blocks:  3 + 2 + 2 + 1 =  8 rows, none empty
```

MegaBlocks uses $B = 128$, so a little padding remains, but **no token is ever dropped**.

In block-sparse form, tokens are rows and experts are columns. Only the `#` parts are computed:

```
        E1  E2  E3  E4
t1      #   .   .   .
t3      #   .   .   .
t5      #   .   .   .
t2      .   #   .   .
t6      .   #   .   .
t0      .   .   #   .
t7      .   .   #   .
t4      .   .   .   #
```

---

## Quick revision

| Idea | One line |
|---|---|
| Classic MoE | Score all experts, run only the top $k$, add up their weighted outputs |
| Capacity | Fixed slots per expert, and overflow tokens are dropped |
| Balancing loss | Penalise experts that are both crowded and favoured |
| Small experts | Same cost, far more possible teams |
| Shared expert | Always on, holds the common knowledge |
| Sigmoid | Each expert is scored on its own |
| Bias | Changes who is chosen, never how much they count |
| Scaling factor | Restores the size lost by averaging, about $\sqrt{k}$ |
| Fast dispatch | Group tokens by expert, then compute in bulk |

## Code

| File | Contents |
|---|---|
| `moe_from_scratch.py` | PyTorch version of all five ideas, with checks |
| `moe_scenes.py` | Manim scenes that animate each idea |

```bash
python moe_from_scratch.py
manim -qh --fps 30 -a moe_scenes.py
```

## Papers

- Shazeer et al., 2017, [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538)
- [GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668)
- [Switch Transformers](https://arxiv.org/abs/2101.03961)
- [DeepSeekMoE](https://arxiv.org/abs/2401.06066)
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- [MegaBlocks](https://arxiv.org/abs/2211.15841)