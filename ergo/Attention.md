# The maths of Grouped-Query Attention (GQA)

This file follows one tiny example through the `GroupedQueryAttention` class, with numbers small enough to check by hand.

**The idea in one line:** every query head keeps its own Q, but a group of query heads shares one K and one V.

## 1. Symbols

| Symbol | Name in the code | Value here |
|---|---|---|
| $T$ | number of tokens | 3 |
| $d_{in}$ | `d_in` | 4 |
| $d_{out}$ | `d_out` | 8 |
| $H$ | `num_heads` | 4 |
| $G$ | `num_kv_groups` | 2 |
| $s = H / G$ | `group_size` | 2 |
| $d_h = d_{out} / H$ | `head_dim` | 2 |

So heads 1 and 2 share K1 and V1, and heads 3 and 4 share K2 and V2.

## 2. The formula

For query head $i$, the group it belongs to is

$$
g(i) = \lceil i / s \rceil
$$

(In code, counting from 0, this is `i // group_size`.)

The output of head $i$ is

$$
Z_i = \text{softmax}\left( \frac{Q_i K_{g(i)}^{T}}{\sqrt{d_h}} + M \right) V_{g(i)}
$$

$M$ is the causal mask: 0 for past and current tokens, $-\infty$ for future tokens.

**This is the only difference from MHA.** MHA uses $K_i$ and $V_i$. GQA uses $K_{g(i)}$ and $V_{g(i)}$.

## 3. The example input

Three tokens, each with 4 numbers:

```
X (3 × 4)
t1   1 0 1 0
t2   0 1 0 1
t3   1 1 0 0
```

Three weight matrices, made of 0s and 1s to keep the arithmetic easy:

```
W_query (4 × 8)            W_key (4 × 4)       W_value (4 × 4)
0 0 | 1 0 | 1 0 | 1 1      1 1 | 1 0           0 0 | 1 1
0 1 | 1 0 | 0 0 | 0 1      1 0 | 0 0           1 1 | 0 1
1 0 | 0 0 | 0 0 | 0 0      0 1 | 1 0           0 0 | 1 0
0 0 | 0 0 | 0 1 | 0 0      0 0 | 1 1           0 1 | 0 1
 h1    h2    h3    h4       g1    g2            g1    g2
```

`W_query` has $H \cdot d_h = 8$ columns. `W_key` and `W_value` have only $G \cdot d_h = 4$. In MHA all three would have 8.

> PyTorch stores `nn.Linear` weights flipped, as `(out, in)`. That is why the code in section 11 uses `.T`.

## 4. Step 1: make Q, K and V

$$
Q = X W_Q \qquad K = X W_K \qquad V = X W_V
$$

One row by hand. Token t3 is `1 1 0 0`, so its K is row 1 + row 2 of `W_key`:

```
1 1 1 0  +  1 0 0 0  =  2 1 1 0
```

All rows:

```
Q (3 × 8)                      K (3 × 4)          V (3 × 4)
t1   1 0 | 1 0 | 1 0 | 1 1     1 2 | 2 0          0 0 | 2 1
t2   0 1 | 1 0 | 0 1 | 0 1     1 0 | 1 1          1 2 | 0 2
t3   0 1 | 2 0 | 1 0 | 1 2     2 1 | 1 0          1 1 | 1 2
      Q1    Q2    Q3    Q4      K1    K2           V1    V2
```

## 5. Step 2: split into heads

`split_head` cuts the columns into blocks of $d_h = 2$:

```
Q: (T, 8) → (4 heads,  3 tokens, 2)
K: (T, 4) → (2 groups, 3 tokens, 2)
V: (T, 4) → (2 groups, 3 tokens, 2)
```

There are 4 query heads but only 2 key heads, so they can't be multiplied yet.

## 6. Step 3: repeat K and V

`repeat_interleave(2, dim=1)` copies each group next to itself:

```
[K1, K2]  →  [K1, K1, K2, K2]
[V1, V2]  →  [V1, V1, V2, V2]
```

Now each query head has a partner:

| Head | Uses |
|---|---|
| Q1 | K1, V1 |
| Q2 | K1, V1 |
| Q3 | K2, V2 |
| Q4 | K2, V2 |

No new information is created here. It is only $g(i)$ written as a tensor operation.

## 7. Step 4: scores

Each score is a dot product: one token's Q with another token's K.

$$
S_i = Q_i K_{g(i)}^{T}
$$

By hand, for head 1, token t3. Its query is `[0, 1]`:

```
with t1:  0·1 + 1·2 = 2
with t2:  0·1 + 1·0 = 0
with t3:  0·2 + 1·1 = 1
```

Heads 1 and 2 use the **same K1** but different queries, so their scores are different:

```
S1 = Q1 · K1ᵀ          S2 = Q2 · K1ᵀ
      t1 t2 t3               t1 t2 t3
t1     1  1  2         t1     1  1  2
t2     2  0  1         t2     1  1  2
t3     2  0  1         t3     2  2  4
```

This is why sharing K and V still works: each head can ask its own question about the same keys.

## 8. Step 5: scale, mask, softmax

**Scale:** divide by $\sqrt{d_h} = \sqrt{2} \approx 1.414$.

**Mask:** set future tokens to $-\infty$. After softmax they become 0.

**Softmax:** turn each row into weights that add up to 1.

$$
A_{jk} = \frac{e^{S_{jk} / \sqrt{d_h}}}{\sum_{m \le j} e^{S_{jm} / \sqrt{d_h}}} \quad \text{for } k \le j
$$

By hand, for head 1, token t3:

```
scores          2       0       1
÷ √2            1.414   0       0.707
e^(...)         4.113   1.000   2.028     sum = 7.141
÷ sum           0.576   0.140   0.284     sum = 1
```

The weights for heads 1 and 2:

```
A1                              A2
      t1     t2     t3                t1     t2     t3
t1    1.000  0      0           t1    1.000  0      0
t2    0.804  0.196  0           t2    0.500  0.500  0
t3    0.576  0.140  0.284       t3    0.164  0.164  0.673
```

Look at t3. Head 1 attends mostly to t1, while head 2 attends mostly to t3, even though both used the same K1.

## 9. Step 6: mix the values

$$
Z_i = A_i V_{g(i)}
$$

By hand, for head 1, token t3. The rows of V1 are `[0, 0]`, `[1, 2]` and `[1, 1]`:

```
0.576·[0, 0] + 0.140·[1, 2] + 0.284·[1, 1] = [0.424, 0.564]
```

All four heads:

```
      Z1             Z2             Z3             Z4
t1    0.000 0.000    0.000 0.000    2.000 1.000    2.000 1.000
t2    0.196 0.391    0.500 1.000    0.660 1.670    0.660 1.670
t3    0.424 0.564    0.836 1.000    1.255 1.497    0.708 1.716
```

(Values are rounded to 3 decimals, so the last digit can differ by 1 if you work from rounded numbers.)

## 10. Step 7: join the heads

Put the 4 heads side by side to get back to $(T, d_{out}) = (3, 8)$, then apply the output layer:

$$
\text{output} = [ Z_1 \quad Z_2 \quad Z_3 \quad Z_4 ] W_O + b_O
$$

In this example $W_O$ is the identity matrix and $b_O = 0$, so the output is just the joined table above. In a real model, `out_proj` is learned and mixes the heads together.

## 11. Check it with your class

Paste this below your `GroupedQueryAttention` class:

```python
import torch

X = torch.tensor([[[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]]]).float()

W_Q = torch.tensor([[0, 0, 1, 0, 1, 0, 1, 1],
                    [0, 1, 1, 0, 0, 0, 0, 1],
                    [1, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 1, 0, 0]]).float()
W_K = torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]]).float()
W_V = torch.tensor([[0, 0, 1, 1], [1, 1, 0, 1], [0, 0, 1, 0], [0, 1, 0, 1]]).float()

gqa = GroupedQueryAttention(d_in=4, d_out=8, context_length=3, dropout=0.0,
                            num_heads=4, num_kv_groups=2).eval()

with torch.no_grad():
    gqa.W_query.weight.copy_(W_Q.T)
    gqa.W_key.weight.copy_(W_K.T)
    gqa.w_value.weight.copy_(W_V.T)
    gqa.out_proj.weight.copy_(torch.eye(8))
    gqa.out_proj.bias.zero_()
    torch.set_printoptions(precision=3, sci_mode=False)
    print(gqa(X))
```

Expected output:

```
tensor([[[0.000, 0.000, 0.000, 0.000, 2.000, 1.000, 2.000, 1.000],
         [0.196, 0.391, 0.500, 1.000, 0.660, 1.670, 0.660, 1.670],
         [0.424, 0.564, 0.836, 1.000, 1.255, 1.497, 0.708, 1.716]]])
```

## 12. What GQA saves

### Weights

`W_key` and `W_value` each have $d_{in} \cdot G \cdot d_h$ weights instead of $d_{in} \cdot H \cdot d_h$.

| | MHA | GQA | This example |
|---|---|---|---|
| `W_query` | $d_{in} H d_h$ | $d_{in} H d_h$ | 32 → 32 |
| `W_key` | $d_{in} H d_h$ | $d_{in} G d_h$ | 32 → 16 |
| `W_value` | $d_{in} H d_h$ | $d_{in} G d_h$ | 32 → 16 |

### KV cache

For each layer and each sequence, the cache stores this many numbers:

$$
\text{MHA: } 2 H T d_h \qquad\qquad \text{GQA: } 2 G T d_h
$$

The 2 is for K and V. The ratio is

$$
\frac{2 H T d_h}{2 G T d_h} = \frac{H}{G} = s
$$

So the cache is `group_size` times smaller, whatever the text length. Here: MHA stores 2·4·3·2 = **48** numbers and GQA stores 2·2·3·2 = **24**.

The class in section 11 has no cache yet, so for now it saves only weights. If you add one, store K and V **before** `repeat_interleave`. Storing them after would save the copies too, and the cache would be as big as in MHA.

### What does not get smaller

The score matrix is still $H \times T \times T$, because there are still $H$ query heads. GQA does not reduce the number of dot products.

## 13. Training: how a shared K learns

Each K group is used by $s$ heads, so its gradient is the sum of the gradients from those heads:

$$
\frac{\partial L}{\partial K_g} = \sum_{i : g(i) = g} \frac{\partial L}{\partial \tilde{K}_i}
$$

Here $\tilde{K}_i$ is the copy of $K_g$ given to head $i$. In the example, K1 learns from heads 1 and 2 together, so it has to be useful to both. That is the cost of GQA: less freedom per head in exchange for less memory.

## 14. The two extremes

| Setting | $g(i)$ | Result |
|---|---|---|
| $G = H$ | $i$ | Every head has its own K and V: plain MHA |
| $1 < G < H$ | $\lceil i / s \rceil$ | Groups share: GQA |
| $G = 1$ | $1$ | All heads share one K and V: multi-query attention (MQA) |