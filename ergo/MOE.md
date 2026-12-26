# Mixture of Experts: what happens to the tensor after multi-head attention

This file follows one tensor, with real numbers, from the output of multi-head attention (MHA) to the end of the transformer block. At each step it gives the equation, the shape before and after, and which axis changed.

The video `moe_tensor_walkthrough.mp4` uses the same tensor, the same numbers and the same step numbers.

**Conventions**

- Indices start at 0, same as PyTorch.
- One row is always one token.
- Biases are left out. They add a constant and never change a shape.
- Router weights and results from step 10 onward are rounded for display, so the last digit can be off by 1.

---

## 1. Symbols

| Symbol | Meaning | In this example | With your GPT sizes |
|---|---|---|---|
| $B$ | sequences in the batch | 2 | 50 |
| $T$ | tokens per sequence | 3 | 256 |
| $d$ | features per token (`emb_dim`) | 4 | 768 |
| $N = B \cdot T$ | tokens in total | 6 | 12,800 |
| $E$ | number of experts | 4 | 8 |
| $k$ | experts used per token | 2 | 2 |
| $d_{ff}$ | hidden width inside one expert | 8 | 3072 |
| $n_e$ | tokens that chose expert $e$ | 4, 3, 3, 2 | about 3,200 each |

The last column uses `emb_dim` 768, context 256 and batch 50 from your training setup. $E=8$ and $k=2$ are my choice, the same as Mixtral. The average $n_e$ is $N \cdot k / E = 12800 \cdot 2 / 8 = 3200$.

$E$ alone is the number of experts. $E_e(\cdot)$ with an index is the function computed by expert $e$.

---

## 2. The whole path in one table

The block is pre-norm: $H = X + \text{MHA}(\text{LN}(X))$, then $X_{\text{out}} = H + \text{MoE}(\text{LN}(H))$. MoE replaces only the feed-forward layer.

| Step | Operation | Shape in | Shape out | Example | Axis that changed |
|---|---|---|---|---|---|
| 0 | $A$ = output of MHA | | $(B,T,d)$ | (2,3,4) | |
| 1 | $H = X + A$ | $(B,T,d)$ | $(B,T,d)$ | (2,3,4) | none |
| 2 | $U = \text{LN}(H)$ | $(B,T,d)$ | $(B,T,d)$ | (2,3,4) | none |
| 3 | $\hat U$ = flatten | $(B,T,d)$ | $(N,d)$ | (6,4) | $B,T$ merge into $N$ |
| 4 | $L = \hat U W_g$ | $(N,d)$ | $(N,E)$ | (6,4) | $d \to E$ |
| 5 | $V, I = \text{topk}(L)$ | $(N,E)$ | $(N,k)$ | (6,2) | $E \to k$ |
| 6 | $G = \text{softmax}(V)$ | $(N,k)$ | $(N,k)$ | (6,2) | none |
| 7 | $S_e, s_e = \text{where}(I = e)$ | $(N,k)$ | $(n_e)$ | (4), (3), (3), (2) | one index list per expert |
| 8 | $U^{(e)} = \hat U[S_e]$ | $(N,d)$ | $(n_e,d)$ | (4,4), (3,4), (3,4), (2,4) | $N \to n_e$ |
| 9a | $R = \text{ReLU}(U^{(e)} W_1^{(e)})$ | $(n_e,d)$ | $(n_e,d_{ff})$ | (4,8), (3,8), (3,8), (2,8) | $d \to d_{ff}$ |
| 9b | $O^{(e)} = R  W_2^{(e)}$ | $(n_e,d_{ff})$ | $(n_e,d)$ | (4,4), (3,4), (3,4), (2,4) | $d_{ff} \to d$ |
| 10 | $P^{(e)} = g^{(e)} \odot O^{(e)}$ | $(n_e,d)$ | $(n_e,d)$ | (4,4), (3,4), (3,4), (2,4) | none |
| 11 | $Y[S_e]$ += $P^{(e)}$ | $(n_e,d)$ | $(N,d)$ | (6,4) | $n_e \to N$ |
| 12 | $Y$ = reshape | $(N,d)$ | $(B,T,d)$ | (2,3,4) | $N$ splits into $B,T$ |
| 13 | $X_{\text{out}} = H + Y$ | $(B,T,d)$ | $(B,T,d)$ | (2,3,4) | none |

Which operation changes which axis:

- The **last axis** (features) changes only in the matrix multiplications (steps 4, 9a, 9b) and in top-k (step 5).
- The **row axis** (tokens) changes only in reshape and indexing (steps 3, 7, 8, 11, 12).

---

## 3. Each step with numbers

### Step 0. The tensor from MHA

Inside MHA the data has shape $(B, h, T, d_h)$. The heads are joined, so $h \cdot d_h = d$, and the result is multiplied by $W_O$ of shape $(d,d)$:

$$
(B,h,T,d_h) \;\to\; (B,T,h,d_h) \;\to\; (B,T,d) \;\xrightarrow{\;W_O\;}\; (B,T,d)
$$

The number of heads is gone from the shape. MoE never sees the heads. Our tensor $A$ has shape $(2,3,4)$, written as two slabs, one per sequence:

$$
A_{b=0} = \begin{bmatrix} 0.3 & -0.4 & 0.5 & 0.1 \\ -0.6 & 0.2 & 0.4 & 0.9 \\ 0.2 & 0.5 & -0.3 & -0.4 \end{bmatrix} \qquad A_{b=1} = \begin{bmatrix} -0.1 & 0.6 & -0.5 & 0.7 \\ 0.4 & -0.2 & -0.8 & 0.1 \\ 0.6 & 0.9 & -0.2 & 0.3 \end{bmatrix}
$$

From here to the end of the block every operation works on each row alone. Only attention mixes tokens.

### Step 1. First residual add

$$
H_{b,t,j} = X_{b,t,j} + A_{b,t,j}
$$

$$
X_{b=0} = \begin{bmatrix} 0.9 & 0.2 & 0.1 & 0.3 \\ 0.2 & 0.6 & 0.8 & 1.5 \\ -0.3 & 0.2 & 0.4 & -0.3 \end{bmatrix} \qquad X_{b=1} = \begin{bmatrix} 0.4 & 0.1 & -0.4 & 1.2 \\ -0.2 & -0.2 & -0.4 & -0.7 \\ 0.5 & 0.8 & 0.5 & 0.6 \end{bmatrix}
$$

$$
H_{b=0} = \begin{bmatrix} 1.2 & -0.2 & 0.6 & 0.4 \\ -0.4 & 0.8 & 1.2 & 2.4 \\ -0.1 & 0.7 & 0.1 & -0.7 \end{bmatrix} \qquad H_{b=1} = \begin{bmatrix} 0.3 & 0.7 & -0.9 & 1.9 \\ 0.2 & -0.4 & -1.2 & -0.6 \\ 1.1 & 1.7 & 0.3 & 0.9 \end{bmatrix}
$$

Check one cell: $H_{0,0,0} = 0.9 + 0.3 = 1.2$. The shape stays $(2,3,4)$. Keep $H$, because step 13 uses it again.

### Step 2. Layer normalisation

For each token, over its own $d$ numbers:

$$
\mu = \frac{1}{d}\sum_{j=0}^{d-1} H_j \qquad
\sigma = \sqrt{\frac{1}{d}\sum_{j=0}^{d-1}(H_j-\mu)^2} \qquad
U_j = \gamma_j\,\frac{H_j-\mu}{\sigma} + \beta_j
$$

Here $\gamma = 1$ and $\beta = 0$, their values at initialisation. (Real code also adds a tiny $\epsilon$ inside the square root.) For token $(0,0)$:

$$
\mu = \frac{1.2-0.2+0.6+0.4}{4} = 0.5 \qquad
\sigma = \sqrt{\frac{0.7^2+0.7^2+0.1^2+0.1^2}{4}} = 0.5
$$

$$
U_{0,0} = \frac{[1.2,\,-0.2,\,0.6,\,0.4]-0.5}{0.5} = [1.4,\,-1.4,\,0.2,\,-0.2]
$$

$U$ has shape $(2,3,4)$. This is the tensor that enters the MoE layer.

### Step 3. Flatten $B$ and $T$

$$
\hat U_{n,j} = U_{b,t,j}, \qquad n = b \cdot T + t
$$

The router and the experts treat each token separately, so they do not need to know which sequence it came from. `u.reshape(B*T, d)` turns $(2,3,4)$ into $(6,4)$. No number changes.

$$
\hat U = \left[\begin{array}{r|rrrr} 0 & 1.4 & -1.4 & 0.2 & -0.2 \\ 1 & -1.4 & -0.2 & 0.2 & 1.4 \\ 2 & -0.2 & 1.4 & 0.2 & -1.4 \\ 3 & -0.2 & 0.2 & -1.4 & 1.4 \\ 4 & 1.4 & 0.2 & -1.4 & -0.2 \\ 5 & 0.2 & 1.4 & -1.4 & -0.2 \end{array}\right]
$$

Rows 0 to 2 are sequence 0, rows 3 to 5 are sequence 1. In this matrix and all matrices below, the column to the left of the bar is the row number $n$. It is a label, not part of the tensor.

### Step 4. Router

The router is one linear layer. Its weight $W_g$ has shape $(d,E)$. Column $e$ belongs to expert $e$.

$$
\underset{(N,E)}{L} = \underset{(N,d)}{\hat U}\;\underset{(d,E)}{W_g}
\qquad\qquad
L_{n,e} = \sum_{j=0}^{d-1} \hat U_{n,j}\,(W_g)_{j,e}
$$

$$
W_g = \begin{bmatrix} 0.5 & 1.0 & 0.0 & 0.5 \\ -0.5 & -0.5 & 1.0 & 0.5 \\ -1.0 & 1.0 & 1.0 & 1.0 \\ -0.5 & -1.0 & 0.0 & 1.0 \end{bmatrix}
$$

The inner axis $d$ is summed away and $E$ takes its place. $L_{n,e}$ is the raw score (logit) of expert $e$ for token $n$. For example, token 0 and expert 1:

$$
L_{0,1} = 1.4(1) + (-1.4)(-0.5) + 0.2(1) + (-0.2)(-1) = 2.5
$$

$$
L = \left[\begin{array}{r|rrrr} 0 & 1.3 & 2.5 & -1.2 & 0.0 \\ 1 & -1.5 & -2.5 & 0.0 & 0.8 \\ 2 & -0.3 & 0.7 & 1.6 & -0.6 \\ 3 & 0.5 & -3.1 & -1.2 & 0.0 \\ 4 & 2.1 & 0.1 & -1.2 & -0.8 \\ 5 & 0.9 & -1.7 & 0.0 & -0.8 \end{array}\right]
$$

In this example $d$ and $E$ are both 4, so the size looks the same. The meaning is different: a column of $\hat U$ is a feature, a column of $L$ is an expert. With your sizes it is $(12800, 768) \to (12800, 8)$.

### Step 5. Top-k

$$
V,\,I = \text{topk}(L,\;k=2,\;\text{dim}=-1)
$$

Each row keeps its 2 largest logits. $V$ holds the values. $I$ holds their column positions, which are the expert ids. The last axis goes from $E=4$ to $k=2$.

$$
V = \left[\begin{array}{r|rr} 0 & 2.5 & 1.3 \\ 1 & 0.8 & 0.0 \\ 2 & 1.6 & 0.7 \\ 3 & 0.5 & 0.0 \\ 4 & 2.1 & 0.1 \\ 5 & 0.9 & 0.0 \end{array}\right] \qquad I = \left[\begin{array}{r|rr} 0 & 1 & 0 \\ 1 & 3 & 2 \\ 2 & 2 & 1 \\ 3 & 0 & 3 \\ 4 & 0 & 1 \\ 5 & 0 & 2 \end{array}\right]
$$

Token 0 has scores $[1.3, 2.5, -1.2, 0.0]$. The largest is 2.5 at expert 1 and the second is 1.3 at expert 0, so $V_0 = [2.5, 1.3]$ and $I_0 = [1, 0]$.

The new last axis is the **slot** $s$. Slot 0 is the best expert and slot 1 is the second best. A slot number is not an expert number.

### Step 6. Softmax over the kept scores

$$
G_{n,s} = \frac{e^{V_{n,s}}}{\sum_{r=0}^{k-1} e^{V_{n,r}}}
$$

Token 0:

$$
G_{0,0} = \frac{e^{2.5}}{e^{2.5}+e^{1.3}} = \frac{12.182}{12.182+3.669} = 0.769 \qquad G_{0,1} = 0.231
$$

$$
G = \left[\begin{array}{r|rr} 0 & 0.769 & 0.231 \\ 1 & 0.690 & 0.310 \\ 2 & 0.711 & 0.289 \\ 3 & 0.622 & 0.378 \\ 4 & 0.881 & 0.119 \\ 5 & 0.711 & 0.289 \end{array}\right]
$$

Every row adds up to 1. The shape stays $(6,2)$.

**Softmax before or after top-k?** Some code takes the softmax $p$ over all $E$ experts first, then keeps the top $k$ and divides by their sum. The result is the same. With $C = \sum_{e} e^{L_{n,e}}$:

$$
\frac{p_{n,e}}{\sum_{r \in \text{top-}k} p_{n,r}}
= \frac{e^{L_{n,e}}/C}{\sum_{r \in \text{top-}k} e^{L_{n,r}}/C}
= \frac{e^{L_{n,e}}}{\sum_{r \in \text{top-}k} e^{L_{n,r}}}
$$

If the code does **not** divide by the sum, the weights add up to less than 1 and the result is different.

### Step 7. Turn "experts per token" into "tokens per expert"

$I$ is organised by token: row $n$ lists the experts of token $n$. An expert needs the opposite, the list of tokens that chose it.

$$
S_e,\,s_e = \text{where}(I = e), \qquad n_e = \text{length of } S_e
$$

$S_e$ holds the row numbers and $s_e$ holds the slot in which expert $e$ was found.

| Expert $e$ | $S_e$ (rows of $\hat U$) | $s_e$ (slots) | $n_e$ |
|---|---|---|---|
| 0 | 0, 3, 4, 5 | 1, 0, 0, 0 | 4 |
| 1 | 0, 2, 4 | 0, 1, 1 | 3 |
| 2 | 1, 2, 5 | 1, 0, 1 | 3 |
| 3 | 1, 3 | 0, 1 | 2 |

For expert 0, look for the value 0 in $I$. It is in row 0 at slot 1, and in rows 3, 4 and 5 at slot 0.

Each token appears in exactly $k$ lists, so the counts always add up to $N \cdot k$:

$$
\sum_e n_e = 4+3+3+2 = 12 = 6 \cdot 2
$$

$n_e$ depends on the data and is different for every batch.

### Step 8. Gather

$$
U^{(e)} = \hat U[S_e] \qquad (N,d) \to (n_e,d)
$$

This picks rows. The feature axis is not touched.

$$
U^{(0)} = \left[\begin{array}{r|rrrr} 0 & 1.4 & -1.4 & 0.2 & -0.2 \\ 3 & -0.2 & 0.2 & -1.4 & 1.4 \\ 4 & 1.4 & 0.2 & -1.4 & -0.2 \\ 5 & 0.2 & 1.4 & -1.4 & -0.2 \end{array}\right] \qquad U^{(1)} = \left[\begin{array}{r|rrrr} 0 & 1.4 & -1.4 & 0.2 & -0.2 \\ 2 & -0.2 & 1.4 & 0.2 & -1.4 \\ 4 & 1.4 & 0.2 & -1.4 & -0.2 \end{array}\right]
$$

$$
U^{(2)} = \left[\begin{array}{r|rrrr} 1 & -1.4 & -0.2 & 0.2 & 1.4 \\ 2 & -0.2 & 1.4 & 0.2 & -1.4 \\ 5 & 0.2 & 1.4 & -1.4 & -0.2 \end{array}\right] \qquad U^{(3)} = \left[\begin{array}{r|rrrr} 1 & -1.4 & -0.2 & 0.2 & 1.4 \\ 3 & -0.2 & 0.2 & -1.4 & 1.4 \end{array}\right]
$$

The labels are the original row numbers $n$ from $\hat U$. There are 12 rows in total because each token was copied $k = 2$ times.

### Step 9. Inside an expert

An expert is an ordinary feed-forward network with its own weights:

$$
O^{(e)} = E_e(U^{(e)}) = \text{ReLU}\!\left(U^{(e)} W_1^{(e)}\right) W_2^{(e)}
$$

$$
(n_e,d)\;\xrightarrow{\;W_1:\,(d,\,d_{ff})\;}\;(n_e,d_{ff})\;\xrightarrow{\;\text{ReLU}\;}\;(n_e,d_{ff})\;\xrightarrow{\;W_2:\,(d_{ff},\,d)\;}\;(n_e,d)
$$

I use ReLU so you can check it by hand. GPT-2 style models use GELU and Mixtral uses SwiGLU. The function changes, but the input and output shapes do not.

**9a. Expand, then ReLU (expert 0).** $(4,4) \cdot (4,8) \to (4,8)$

$$
W_1^{(0)} = \begin{bmatrix} -1 & 1 & 1 & -1 & -1 & -1 & -1 & 1 \\ -1 & 0 & -1 & 1 & 1 & 0 & 1 & 1 \\ 0 & -1 & -1 & 0 & 0 & 1 & -1 & 1 \\ -1 & -1 & 1 & -1 & 1 & 1 & -1 & 0 \end{bmatrix}
$$

$$
Z = U^{(0)} W_1^{(0)} = \left[\begin{array}{r|rrrrrrrr} 0 & 0.2 & 1.4 & 2.4 & -2.6 & -3.0 & -1.4 & -2.8 & 0.2 \\ 3 & -1.4 & -0.2 & 2.4 & -1.0 & 1.8 & 0.2 & 0.4 & -1.4 \\ 4 & -1.4 & 3.0 & 2.4 & -1.0 & -1.4 & -3.0 & 0.4 & 0.2 \\ 5 & -1.4 & 1.8 & 0.0 & 1.4 & 1.0 & -1.8 & 2.8 & 0.2 \end{array}\right]
$$

One cell: $Z_{0,2} = 1.4(1) + (-1.4)(-1) + 0.2(-1) + (-0.2)(1) = 2.4$.

ReLU sets every negative number to 0:

$$
R = \max(0, Z) = \left[\begin{array}{r|rrrrrrrr} 0 & 0.2 & 1.4 & 2.4 & 0.0 & 0.0 & 0.0 & 0.0 & 0.2 \\ 3 & 0.0 & 0.0 & 2.4 & 0.0 & 1.8 & 0.2 & 0.4 & 0.0 \\ 4 & 0.0 & 3.0 & 2.4 & 0.0 & 0.0 & 0.0 & 0.4 & 0.2 \\ 5 & 0.0 & 1.8 & 0.0 & 1.4 & 1.0 & 0.0 & 2.8 & 0.2 \end{array}\right]
$$

**9b. Project back (expert 0).** $(4,8) \cdot (8,4) \to (4,4)$

$$
W_2^{(0)} = \begin{bmatrix} 1.0 & 0.0 & 0.5 & 0.0 \\ 0.0 & 0.0 & 0.5 & 0.0 \\ -0.5 & 0.0 & -0.5 & -0.5 \\ 0.5 & 0.0 & -0.5 & 0.5 \\ 0.5 & 0.0 & 1.0 & 0.0 \\ -0.5 & 0.5 & -0.5 & -0.5 \\ 0.0 & 0.5 & -0.5 & -0.5 \\ 0.0 & -0.5 & 0.5 & -0.5 \end{bmatrix}
$$

$$
O^{(0)} = R\,W_2^{(0)} = \left[\begin{array}{r|rrrr} 0 & -1.0 & -0.1 & -0.3 & -1.3 \\ 3 & -0.4 & 0.3 & 0.3 & -1.5 \\ 4 & -1.2 & 0.1 & 0.2 & -1.5 \\ 5 & 1.2 & 1.3 & -0.1 & -0.8 \end{array}\right]
$$

One cell: $O_{0,0} = 0.2(1) + 1.4(0) + 2.4(-0.5) + 0.2(0) = -1.0$.

The other experts do the same with their own weights (listed in the code in section 7):

$$
O^{(1)} = \left[\begin{array}{r|rrrr} 0 & -0.4 & 1.3 & -0.5 & 1.2 \\ 2 & 0.7 & 0.4 & 0.3 & 0.5 \\ 4 & 0.2 & 1.2 & -0.6 & -0.4 \end{array}\right] \qquad O^{(2)} = \left[\begin{array}{r|rrrr} 1 & 0.4 & -0.1 & 0.2 & -0.1 \\ 2 & -1.1 & 1.1 & -0.1 & -0.7 \\ 5 & -1.0 & 1.6 & 0.4 & -0.8 \end{array}\right]
$$

$$
O^{(3)} = \left[\begin{array}{r|rrrr} 1 & 1.1 & 0.1 & 1.8 & -1.2 \\ 3 & 0.3 & -0.1 & 1.7 & -0.6 \end{array}\right]
$$

### Step 10. Multiply by the gate weight

$$
g^{(e)} = G[S_e,\,s_e], \qquad P^{(e)}_{i,j} = g^{(e)}_i\,O^{(e)}_{i,j}
$$

This is where the slot list $s_e$ is needed: it says which column of $G$ holds the weight for this expert. For expert 0 the cells are $G_{0,1}, G_{3,0}, G_{4,0}, G_{5,0}$:

$$
g^{(0)} = \left[\begin{array}{r|r} 0 & 0.231 \\ 3 & 0.622 \\ 4 & 0.881 \\ 5 & 0.711 \end{array}\right] \qquad P^{(0)} = \left[\begin{array}{r|rrrr} 0 & -0.23 & -0.02 & -0.07 & -0.30 \\ 3 & -0.25 & 0.19 & 0.19 & -0.93 \\ 4 & -1.06 & 0.09 & 0.18 & -1.32 \\ 5 & 0.85 & 0.92 & -0.07 & -0.57 \end{array}\right]
$$

$g^{(0)}$ has shape $(4,1)$ and $O^{(0)}$ has shape $(4,4)$. Broadcasting repeats the single column across $d$, so all features of one token are multiplied by the same number. For token 0:

$$
0.231 \cdot [-1.0,\,-0.1,\,-0.3,\,-1.3] = [-0.23,\,-0.02,\,-0.07,\,-0.30]
$$

$$
P^{(1)} = \left[\begin{array}{r|rrrr} 0 & -0.31 & 1.00 & -0.38 & 0.92 \\ 2 & 0.20 & 0.12 & 0.09 & 0.14 \\ 4 & 0.02 & 0.14 & -0.07 & -0.05 \end{array}\right] \qquad P^{(2)} = \left[\begin{array}{r|rrrr} 1 & 0.12 & -0.03 & 0.06 & -0.03 \\ 2 & -0.78 & 0.78 & -0.07 & -0.50 \\ 5 & -0.29 & 0.46 & 0.12 & -0.23 \end{array}\right]
$$

$$
P^{(3)} = \left[\begin{array}{r|rrrr} 1 & 0.76 & 0.07 & 1.24 & -0.83 \\ 3 & 0.11 & -0.04 & 0.64 & -0.23 \end{array}\right]
$$

### Step 11. Scatter-add

Start with $Y = 0$ of shape $(N,d)$. For each expert, add its rows back at their original row numbers:

$$
Y[S_e] \mathrel{+}= P^{(e)} \qquad\Longleftrightarrow\qquad Y_{n,:} = \sum_{e\,:\,n \in S_e} P^{(e)}_{\text{row of } n,\,:}
$$

It must be an addition, not an assignment, because every token receives $k = 2$ rows. Token 0 receives one row from expert 1 and one from expert 0:

$$
y_0 = 0.769\,E_1(\hat u_0) + 0.231\,E_0(\hat u_0)
$$

$$
= [-0.31,\,1.00,\,-0.38,\,0.92] + [-0.23,\,-0.02,\,-0.07,\,-0.30] = [-0.54,\,0.98,\,-0.45,\,0.62]
$$

$$
Y = \left[\begin{array}{r|rrrr} 0 & -0.54 & 0.98 & -0.45 & 0.62 \\ 1 & 0.88 & 0.04 & 1.30 & -0.86 \\ 2 & -0.58 & 0.90 & 0.02 & -0.35 \\ 3 & -0.14 & 0.15 & 0.83 & -1.16 \\ 4 & -1.03 & 0.23 & 0.10 & -1.37 \\ 5 & 0.56 & 1.39 & 0.04 & -0.80 \end{array}\right]
$$

The row axis is $N = 6$ again. The sizes $n_e$ are gone.

### Step 12. Reshape back

$$
Y_{b,t,j} = Y_{n,j}, \qquad b = \lfloor n/T \rfloor,\quad t = n \bmod T
$$

`y.reshape(B, T, d)` turns $(6,4)$ into $(2,3,4)$. No number changes. The MoE layer ends here. It received $(2,3,4)$ and returns $(2,3,4)$.

### Step 13. Second residual add

$$
X_{\text{out}} = H + Y
$$

$$
X_{\text{out},\,b=0} = \begin{bmatrix} 0.66 & 0.78 & 0.15 & 1.02 \\ 0.48 & 0.84 & 2.50 & 1.54 \\ -0.68 & 1.60 & 0.12 & -1.05 \end{bmatrix} \qquad X_{\text{out},\,b=1} = \begin{bmatrix} 0.16 & 0.85 & -0.07 & 0.74 \\ -0.83 & -0.17 & -1.10 & -1.97 \\ 1.66 & 3.09 & 0.34 & 0.10 \end{bmatrix}
$$

$H$ is the tensor from step 1, before LayerNorm. $X_{\text{out}}$ goes into the next transformer block.

---

## 4. All steps in one equation

For a single token with vector $h \in \mathbb{R}^{d}$ and $u = \text{LN}(h)$:

$$
x_{\text{out}} = h + \sum_{e \,\in\, \text{top-}k(u W_g)} g_e\, E_e(u),
\qquad
g_e = \frac{e^{(uW_g)_e}}{\sum_{r \in \text{top-}k(uW_g)} e^{(uW_g)_r}}
$$

This equation is all the math. Steps 7, 8 and 11 (where, gather, scatter-add) add nothing to it. They exist only so that each expert can process all of its tokens in one matrix multiplication.

You can also write it without gather and scatter. Put the gate weights in a full matrix $\tilde G \in \mathbb{R}^{N \times E}$ with zeros for experts that were not chosen, and run every expert on every token:

$$
Y_{n,j} = \sum_{e=0}^{E-1} \tilde G_{n,e}\; E_e(\hat U)_{n,j}
$$

The output is identical, but it computes $N \cdot E = 24$ expert rows instead of $N \cdot k = 12$.

---

## 5. Training: gradients and load balance

**Router gradient.** The indices $I$ are integers, so no gradient flows through the choice itself. The gradient reaches $W_g$ through the gate weights $G$. For a token $n$ with output $y_n$ and a chosen expert $i$:

$$
\frac{\partial y_n}{\partial L_{n,i}} = g_{n,i}\,\big(E_i(\hat u_n) - y_n\big)
$$

For an expert that was not chosen, this derivative is 0.

**Expert gradient.** Expert $e$ gets a gradient only from the tokens in $S_e$, each scaled by its gate weight. If $n_e = 0$ in a batch, that expert learns nothing from that batch.

**Load-balancing loss.** Without extra pressure, the router can keep sending most tokens to a few experts. The usual fix is an extra loss. Let $p$ be the softmax over **all** $E$ logits:

$$
f_e = \frac{n_e}{N \cdot k} \qquad
\bar p_e = \frac{1}{N}\sum_{n} p_{n,e} \qquad
\mathcal{L}_{\text{aux}} = E \sum_{e=0}^{E-1} f_e\,\bar p_e
$$

$f_e$ is the share of assignments that expert $e$ received, and $\bar p_e$ is its average router probability. In our example:

$$
f = [0.333,\,0.250,\,0.250,\,0.167] \qquad \bar p = [0.389,\,0.191,\,0.213,\,0.207] \qquad \mathcal{L}_{\text{aux}} = 1.061
$$

It equals 1 when both are uniform. The total loss is $\mathcal{L} = \mathcal{L}_{\text{CE}} + \alpha \mathcal{L}_{\text{aux}}$. Switch Transformer uses this form with $k = 1$ and $\alpha = 0.01$. I divide by $k$ so that the uniform value is still 1 for $k = 2$. $f_e$ is a count and has no gradient. The gradient comes from $\bar p_e$.

---

## 6. Parameters and compute

For $d = 768$, $d_{ff} = 3072$, $E = 8$, $k = 2$, no biases:

| | Formula | Dense FFN | MoE |
|---|---|---|---|
| Parameters | $2 \cdot d \cdot d_{ff}$ versus $E \cdot 2 \cdot d \cdot d_{ff} + d \cdot E$ | 4,718,592 | 37,754,880 |
| Multiplications per token | $2 \cdot d \cdot d_{ff}$ versus $k \cdot 2 \cdot d \cdot d_{ff} + d \cdot E$ | 4,718,592 | 9,443,328 |

The layer has about 8 times the parameters but costs about 2 times the compute per token, because each token uses $k$ experts and not $E$.

---

## 7. PyTorch code

This script runs the example above and prints the shape after every step. To use it in your GPT, replace `FeedForward` in `TransformerBlock` with `MoE`, use `act=F.gelu`, and set `VERBOSE = False`. `MoE` returns two values, so each block must also pass `aux` up. Sum `aux` over the layers and add `0.01 * aux_sum` to the cross-entropy loss.

`nn.Linear(a, b).weight` is stored as $(b, a)$, the transpose of the notation here. That is why the script uses `.T` when it loads the weights.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

VERBOSE = True

def show(name, t):
    if VERBOSE:
        print(f"{name:<22}{tuple(t.shape)}")


class Expert(nn.Module):
    def __init__(self, d, d_ff, act):
        super().__init__()
        self.w1 = nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d, bias=False)
        self.act = act

    def forward(self, x):                          # (n_e, d)
        r = self.act(self.w1(x))                   # (n_e, d_ff)   step 9a
        return self.w2(r)                          # (n_e, d)      step 9b


class MoE(nn.Module):
    def __init__(self, d, d_ff, E, k, act=F.gelu):
        super().__init__()
        self.E, self.k = E, k
        self.gate = nn.Linear(d, E, bias=False)
        self.experts = nn.ModuleList([Expert(d, d_ff, act) for _ in range(E)])

    def forward(self, u):                          # u: (B, T, d)
        B, T, d = u.shape
        u = u.reshape(B * T, d);                   show("3  flatten U", u)
        L = self.gate(u);                          show("4  logits L", L)
        V, I = torch.topk(L, self.k, dim=-1);      show("5  V and I", V)
        G = F.softmax(V, dim=-1);                  show("6  gate weights G", G)

        y = torch.zeros_like(u)
        for e in range(self.E):
            n, s = torch.where(I == e)             # both (n_e,)            step 7
            if n.numel() == 0:                     # nobody chose expert e
                continue
            u_e = u[n];                            show(f"8  U^({e})", u_e)
            o_e = self.experts[e](u_e);            show(f"9  O^({e})", o_e)
            p_e = G[n, s].unsqueeze(-1) * o_e      # (n_e,1) * (n_e,d)      step 10
            y.index_add_(0, n, p_e)                # add rows back into y   step 11
        show("11 Y", y)

        # load-balancing loss, uses the softmax over all E logits
        p_mean = F.softmax(L, dim=-1).mean(dim=0)                       # (E,)
        f = torch.bincount(I.flatten(), minlength=self.E) / I.numel()   # (E,)
        aux = self.E * (f * p_mean).sum()

        y = y.reshape(B, T, d);                    show("12 reshape Y", y)
        return y, aux


# ---------------- the worked example ----------------
X = torch.tensor([[[0.9, 0.2, 0.1, 0.3], [0.2, 0.6, 0.8, 1.5], [-0.3, 0.2, 0.4, -0.3]],
                  [[0.4, 0.1, -0.4, 1.2], [-0.2, -0.2, -0.4, -0.7], [0.5, 0.8, 0.5, 0.6]]])
A = torch.tensor([[[0.3, -0.4, 0.5, 0.1], [-0.6, 0.2, 0.4, 0.9], [0.2, 0.5, -0.3, -0.4]],
                  [[-0.1, 0.6, -0.5, 0.7], [0.4, -0.2, -0.8, 0.1], [0.6, 0.9, -0.2, 0.3]]])
W_g = torch.tensor([[0.5, 1, 0, 0.5], [-0.5, -0.5, 1, 0.5], [-1, 1, 1, 1], [-0.5, -1, 0, 1]])
W1 = [torch.tensor(w).float() for w in [
    [[-1, 1, 1, -1, -1, -1, -1, 1],
     [-1, 0, -1, 1, 1, 0, 1, 1],
     [0, -1, -1, 0, 0, 1, -1, 1],
     [-1, -1, 1, -1, 1, 1, -1, 0]],
    [[1, -1, -1, 0, 0, -1, 0, 1],
     [0, -1, -1, 1, 0, 1, 1, 1],
     [0, 1, 0, 1, -1, 0, 1, -1],
     [1, 0, -1, 1, -1, 1, 0, -1]],
    [[1, -1, -1, 0, -1, 0, -1, 1],
     [0, -1, -1, 0, -1, 0, 1, -1],
     [0, 1, 0, -1, -1, -1, 0, -1],
     [0, -1, -1, 0, -1, -1, -1, -1]],
    [[0, -1, -1, 0, 0, -1, -1, 0],
     [-1, 0, 1, 0, 1, 0, 1, 1],
     [1, -1, -1, 0, -1, 1, -1, 1],
     [0, -1, -1, 1, -1, 0, 1, 1]]]]
W2 = [torch.tensor(w).float() for w in [
    [[1, 0, 0.5, 0],
     [0, 0, 0.5, 0],
     [-0.5, 0, -0.5, -0.5],
     [0.5, 0, -0.5, 0.5],
     [0.5, 0, 1, 0],
     [-0.5, 0.5, -0.5, -0.5],
     [0, 0.5, -0.5, -0.5],
     [0, -0.5, 0.5, -0.5]],
    [[-0.5, 1, -0.5, 1],
     [0.5, -0.5, 0, 0],
     [0.5, 1, 0.5, 0],
     [0, 1, 0.5, 0],
     [0.5, 1, 0, 0],
     [0, 0, 0.5, 0.5],
     [0, 0, 0, 1],
     [0, -0.5, 0, -0.5]],
    [[-0.5, 0, 1, 0],
     [1, 0, 0, 0],
     [0, -0.5, 1, -0.5],
     [0, 0, -0.5, 0],
     [0, -0.5, 0.5, 0],
     [0, 1, 1, -0.5],
     [-0.5, 0, -0.5, 0],
     [-0.5, 0, 0, 0]],
    [[0.5, 0, 1, 0.5],
     [1, 1, 0, 0],
     [0, -0.5, 0.5, 0],
     [1, 0, 1, -0.5],
     [1, 0, 0.5, 1],
     [0, 0.5, 0, 0],
     [-0.5, 0, 0, 0],
     [0.5, -0.5, 0, -0.5]]]]

moe = MoE(d=4, d_ff=8, E=4, k=2, act=F.relu)
with torch.no_grad():
    moe.gate.weight.copy_(W_g.T)
    for e in range(4):
        moe.experts[e].w1.weight.copy_(W1[e].T)
        moe.experts[e].w2.weight.copy_(W2[e].T)

    show("0  A from MHA", A)
    H = X + A;                 show("1  H", H)
    U = nn.LayerNorm(4)(H);    show("2  U", U)
    Y, aux = moe(U)
    X_out = H + Y;             show("13 X_out", X_out)

    torch.set_printoptions(precision=2, sci_mode=False)
    print("\nY =\n", Y)
    print("\nX_out =\n", X_out)
    print("\naux loss =", round(aux.item(), 3))
```

Output:

```text
0  A from MHA         (2, 3, 4)
1  H                  (2, 3, 4)
2  U                  (2, 3, 4)
3  flatten U          (6, 4)
4  logits L           (6, 4)
5  V and I            (6, 2)
6  gate weights G     (6, 2)
8  U^(0)              (4, 4)
9  O^(0)              (4, 4)
8  U^(1)              (3, 4)
9  O^(1)              (3, 4)
8  U^(2)              (3, 4)
9  O^(2)              (3, 4)
8  U^(3)              (2, 4)
9  O^(3)              (2, 4)
11 Y                  (6, 4)
12 reshape Y          (2, 3, 4)
13 X_out              (2, 3, 4)

Y =
 tensor([[[-0.54,  0.98, -0.45,  0.62],
         [ 0.88,  0.04,  1.30, -0.86],
         [-0.58,  0.90,  0.02, -0.35]],

        [[-0.14,  0.15,  0.83, -1.16],
         [-1.03,  0.23,  0.10, -1.37],
         [ 0.56,  1.39,  0.04, -0.80]]])

X_out =
 tensor([[[ 0.66,  0.78,  0.15,  1.02],
         [ 0.48,  0.84,  2.50,  1.54],
         [-0.68,  1.60,  0.12, -1.05]],

        [[ 0.16,  0.85, -0.07,  0.74],
         [-0.83, -0.17, -1.10, -1.97],
         [ 1.66,  3.09,  0.34,  0.10]]])

aux loss = 1.061
```

---

## 8. Mistakes to avoid

1. **Mixing up slot and expert.** `G[n, e]` is wrong. $G$ has $k$ columns, not $E$. Use `G[n, s]`.
2. **Using `y[n] = ...` instead of adding.** The second expert would overwrite the first one, and each token would keep only one contribution.
3. **Softmax over all experts without dividing by the top-k sum.** The weights then add up to less than 1.
4. **Forgetting `unsqueeze(-1)` on the gate weights.** $(n_e)$ times $(n_e,d)$ fails, or gives a silently wrong result when $n_e = d$. In our example $n_0 = d = 4$, so for expert 0 it would run without an error and give wrong numbers.
5. **Not handling $n_e = 0$.** Skip the expert when no token chose it.
6. **Taking the residual from $U$.** The second residual adds $H$, the tensor before LayerNorm.

---

## References

- Shazeer et al., 2017. *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.* arXiv:1701.06538
- Fedus, Zoph and Shazeer, 2021. *Switch Transformers.* arXiv:2101.03961 (load-balancing loss, equations 4 to 6)
- Jiang et al., 2024. *Mixtral of Experts.* arXiv:2401.04088 (softmax over the top-2 logits, 8 experts)