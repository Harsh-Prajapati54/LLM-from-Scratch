# RoPE: Rotary Positional Embedding

Notes for [RoPE.py](RoPE.py). This file covers the math, how each line of code maps to it, and one example worked out with real numbers.

## The idea in one line

RoPE rotates each pair of features in a query or key by an angle that grows with the token's position. After the rotation, the attention score depends only on the **distance** between two tokens, not on where they sit in the sentence.

## Notation

| Symbol | Meaning |
|---|---|
| $m, n$ | positions of the query token and the key token |
| $q_m, k_n$ | query and key vectors ($q_m = x_m W_Q$, $k_n = x_n W_K$) |
| $d$ | number of features to rotate (must be even) |
| $i$ | pair index, $i = 0, 1, \dots, \tfrac{d}{2}-1$ |
| $\theta_i$ | rotation speed of pair $i$ |
| $R(\alpha)$ | 2-D rotation by angle $\alpha$ (in radians) |

## The math

**1. Rotation speed of each pair**

$$\theta_i = \text{base}^{-2i/d}, \qquad \text{base} = 10000$$

Pair 0 has $\theta_0 = 1$ and spins fast. Later pairs spin more and more slowly. Fast pairs pick up nearby word order, and slow pairs handle long distances.

**2. Rotation angle**

$$\alpha_i = m \cdot \theta_i$$

**3. Rotate each pair**

$$R(\alpha) = \begin{bmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{bmatrix}$$

For a pair $(a, b)$:

$$a' = a\cos\alpha - b\sin\alpha, \qquad b' = a\sin\alpha + b\cos\alpha$$

Rotation changes a vector's direction but never its length.

**4. Attention score**

$$s_{m,n} = (R_m q_m)^\top (R_n k_n)$$

## Why only the distance matters

$$
\begin{aligned}
s_{m,n} &= q_m^\top R_m^\top R_n k_n && (AB)^\top = B^\top A^\top \\
&= q_m^\top R_{-m} R_n k_n && R(\alpha)^\top = R(-\alpha) \\
&= q_m^\top R_{n-m}\, k_n && R(\alpha)R(\beta) = R(\alpha+\beta)
\end{aligned}
$$

The absolute positions $m$ and $n$ cancel out, leaving only $n - m$. This holds pair by pair, because each $2 \times 2$ block rotates on its own.

- Move both words by the same amount: the gap is unchanged, so the score is unchanged.
- Add or remove a word between them: the gap changes, so the score changes.

## How the code pairs features

The usual description of RoPE (and the original paper) pairs features that sit next to each other: $(x_0, x_1), (x_2, x_3), \dots$

**This code uses the "half-split" layout instead.** Pair $j$ is $(x_j,\ x_{j+d/2})$, one feature from each half of the vector. For $d = 4$:

```
features:  [ x0, x1 | x2, x3 ]
pair 0:      x0 ------ x2
pair 1:          x1 ------ x3
```

Both layouts are equally valid and give the same "only distance matters" result. This one is quicker to compute because it uses whole tensor slices instead of picking out every other feature. A model trained with one layout must keep using that layout.

With this layout, the rotation for the whole vector at once is:

$$x' = x \odot \cos(m\theta) + \text{neg\_half}(x) \odot \sin(m\theta)$$

where $\text{neg\_half}([\,\text{first},\ \text{second}\,]) = [\,-\text{second},\ \text{first}\,]$.

Check for pair $(a, b) = (x_j, x_{j+d/2})$:
- position $j$: $a\cos\alpha + (-b)\sin\alpha = a\cos\alpha - b\sin\alpha$ ✓
- position $j + d/2$: $b\cos\alpha + a\sin\alpha$ ✓

## Code to math

| Code | Math | Shape |
|---|---|---|
| `theta = 1. / (base ** (arange(0, d, 2) / d))` | $\theta_i = \text{base}^{-2i/d}$ | `[d/2]` |
| `seq_idx = arange(seq_len)` | positions $m = 0, 1, \dots$ | `[seq_len]` |
| `idx_theta = einsum('n,d->nd', seq_idx, theta)` | angles $m\theta_i$ | `[seq_len, d/2]` |
| `idx_theta2 = cat([idx_theta, idx_theta])` | feature $j$ and $j + d/2$ share an angle | `[seq_len, d]` |
| `cos_cached`, `sin_cached` | $\cos(m\theta_i)$, $\sin(m\theta_i)$ | `[seq_len, 1, 1, d]` |
| `_neg_half(x)` | $(a, b) \to (-b, a)$ | same as `x` |
| `x_rope * cos + neg_half_x * sin` | $R(m\theta_i)$ applied to each pair | same as `x` |

The input `x` has shape `[seq_len, batch, heads, features]`. Only the first `d` features are rotated, and the rest pass through unchanged.

## Worked example

Sentence: `the(0) cat(1) sat(2) on(3) the(4) mat(5)`. The query is "sat" ($m = 2$) and the key is "cat" ($n = 1$), with $d = 4$.

These are toy query and key vectors, written in the code's half-split layout:

$$q_2 = [\,1.0,\ 0.8,\ 0.5,\ -0.3\,], \qquad k_1 = [\,0.6,\ 0.4,\ -0.2,\ 0.9\,]$$

| | pair 0 $(x_0, x_2)$ | pair 1 $(x_1, x_3)$ |
|---|---|---|
| $q_2$ | $(1.0,\ 0.5)$ | $(0.8,\ -0.3)$ |
| $k_1$ | $(0.6,\ -0.2)$ | $(0.4,\ 0.9)$ |
| $\theta_i$ | $10000^{0} = 1$ | $10000^{-1/2} = 0.01$ |
| query angle ($m=2$) | $2$ rad | $0.02$ rad |
| key angle ($n=1$) | $1$ rad | $0.01$ rad |

**Rotate the query, pair 0** ($\cos 2 = -0.4161$, $\sin 2 = 0.9093$):

$$a' = (1.0)(-0.4161) - (0.5)(0.9093) = -0.8708$$
$$b' = (1.0)(0.9093) + (0.5)(-0.4161) = 0.7012$$

Doing the same for every pair gives:

$$q'_2 = [\,-0.8708,\ 0.8058,\ 0.7012,\ -0.2839\,]$$
$$k'_1 = [\,0.4925,\ 0.3910,\ 0.3968,\ 0.9040\,]$$

**Lengths are unchanged:** $\|q_2\| = \|q'_2\| = 1.4071$.

**Score:**

| | pair 0 | pair 1 | total |
|---|---|---|---|
| without RoPE | $0.50$ | $0.05$ | $0.55$ |
| with RoPE | $-0.1506$ | $0.0584$ | $-0.0922$ |

The fast pair (pair 0) changed a lot because it is very sensitive to position. The slow pair (pair 1) barely moved, so it mostly carries how similar the two words are in meaning.

**Only the distance matters:**

| case | $m$ | $n$ | gap | score |
|---|---|---|---|---|
| the cat sat … | 2 | 1 | 1 | $-0.0922$ |
| both moved 100 tokens later | 102 | 101 | 1 | $-0.0922$ |
| the cat quietly sat | 3 | 1 | 2 | $-0.5959$ |

All the numbers above come from running `RoPE(d=4)` from [RoPE.py](RoPE.py).

## Things to remember

- **Only q and k are rotated, never v.** RoPE changes how much attention each word gets, not what information gets passed along.
- **Scaling and softmax come after.** RoPE is applied before the usual $\text{softmax}\!\left(q'^\top k' / \sqrt{d_{head}}\right)$, and the causal mask is unchanged.
- **"Only distance matters" is exact in the first layer.** In deeper layers, q and k already carry context from earlier attention layers, so adding words can change them a little. RoPE guarantees that the position part of the score depends only on distance. The content part can still change when the context changes.
- **`base` sets the slowest speed.** A larger base makes the slowest pairs turn even more slowly, which helps with longer contexts. Long-context models often raise it, for example to 500,000 or 1,000,000.
