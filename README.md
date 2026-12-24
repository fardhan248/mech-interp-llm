# Finding Induction Heads in GPT-2 Small

Google Colab link: [notebook](https://colab.research.google.com/drive/1p1wcHedZRDtjlF5hoq48SJxlr1HxJIQr?usp=sharing)

A beginner mechanistic interpretability project: locating and testing the **induction circuit** in GPT-2 small using [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens).

> **Scope.** This project replicates the induction-head analysis from [ARENA 1.2](https://learn.arena.education/chapter1_transformer_interp/) and [Olsson et al. (2022)](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) on GPT-2 small, and extends it with mean ablation, composition scores and targeted ablation between the previous-token head and the induction heads, which the tutorial only runs on a 2-layer toy model.

## Question

Does GPT-2 small contain attention heads that complete repeated patterns (`[A][B] … [A] → [B]`), and can we show **causally** that they drive this behavior?

## Background

An **induction circuit** consists of two heads in different layers:

1. A **previous-token head** writes "the token before me was X" into the residual stream.
2. An **induction head** reads that information through its keys (**K-composition**), attends to the token that followed the earlier copy of the current token, and **copies** it via its OV circuit.

## Setup

- Model: GPT-2 small (12 layers × 12 heads), loaded with `TransformerBridge` and compatibility mode
- Input: `[BOS] + 50 random tokens + the same 50 tokens repeated`
  - batch of 10 for induction scores, mean ablation and targeted ablation
  - batch of 1 for the per-token log prob plot and attention-pattern plots
- Hardware: Google Colab CPU

Random tokens are used deliberately: neither bigram statistics nor memorized training data can help, so the only way to predict the second half is to copy from context.

## Results

### 1. Exploration: what kinds of heads does GPT-2 small have?

Before looking for induction, I classified heads on a natural-text prompt by where they attend (mean attention on the diagonal, the sub-diagonal, or the first column, all with threshold 0.4).

| Head type | Heads (Score) |
|---|---|
| Previous-token | 2.2 (0.63), 4.11 (1.00) |
| Current-token | 0.1 (0.91), 0.3 (0.86), 0.4 (0.50), 0.5 (0.75), 1.11 (0.72), 4.7 (0.51) |
| First-token (BOS) | many heads in layers 3–11 |

Based on the table above, there are two candidate previous-token heads: head 2.2 and head 4.11. Head 4.11 is selected as the previous-token head for this work because it has the highest mean attention score (1.00), indicating that it almost always attends to the immediately preceding token. Furthermore, head 4.11 is located in layer 4, just before layer 5, which contains the induction heads. A previous-token head must reside in an earlier layer so that the information it writes to the residual stream can be accessed by the induction heads in the subsequent layer.

### 2. Behavior: the model copies repeated sequences

![log prob per position](figs/logprob.png)

| | Mean log prob (correct token) |
|---|---|
| First half (random) | -12.792 |
| Second half (repeated) | -0.406 |

Based on the plot of log probability per token, it is evident that in the first half, the log probabilities are highly negative (averaging -12.792), whereas in the second half, they approach 0 (averaging -0.406). The value of -12.792 in the first half is even lower than what would be expected from random guessing across the entire GPT-2 small vocabulary (ln(1/50,257) ≈ -10.8). This occurs because the tokens in the first half are selected randomly, preventing the model from leveraging its knowledge from the training data to predict subsequent tokens.

In the second half, the log probability increases sharply because the model is able to copy tokens from patterns that already appeared in the first half. It should be noted that the model is not "learning" here (its weights remain unchanged); rather, it is utilizing the context provided within the prompt (in-context learning). The dip at token index 91 likely occurs because the token consists of ']."', a sequence presumably rare in the training data. This behavior is consistent with the presence of induction heads within the model, though it does not constitute definitive proof; such proof is provided in Sections 4 and 5.

### 3. Location: induction scores and attention patterns

![induction scores](figs/induction_scores.png)

Induction score = mean attention on the diagonal at offset `−(seq_len − 1)`.

Top heads ([layer.head: score]): **[5.1: 0.891, 5.5: 0.908, 6.9: 0.888, 7.2: 0.820, 7.10: 0.887]**.

The image above displays the induction scores for each head across every layer. Certain heads exhibit significantly higher scores than others, for instance, heads 5.1, 5.5, 6.9, 7.2, and 7.10. In this context, the induction score reflects the extent to which a head directs its attention toward a token that appears **following** an earlier occurrence of the same token. In other words, while this score indicates where a head is "looking," it does not yet reveal the magnitude of its influence on the model's predictions. Beyond these five, there are also heads with moderate scores, such as head 5.0 (0.460) and several others in layers 9–11 (ranging from approximately 0.3 to 0.5).

![attention pattern](figs/pattern_all.png)

The attention pattern plot above illustrates the attention patterns of heads with high induction scores. In the first half, a first-token head pattern emerges, indicating that the heads attend to the initial token (BOS), a behavior that occurs because there is not yet any established pattern to copy. In the second half, the attention pattern extends along a diagonal with an offset of -(seq_len - 1). This means that a token at position *i* attends to the token that appeared immediately following the previous occurrence of that same token. For heads 5.1, 5.5, 6.9, 7.2, and 7.10, this diagonal is highly distinct, whereas for heads in layers 9–11, it appears fainter. The presence of an attention pattern with this structure suggests that these heads are candidate induction heads within this model.

### 4. Causal evidence: mean ablation of single heads

![mean ablation](figs/mean_ablation.png)

Each cell = increase in loss on the repeated half after replacing one head's output with its batch mean.

- Largest increase: 0.146 (4.11)
- Positive effect, agreeing with induction scores: 6.9 (0.031), 7.2 (0.034), 10.0 (0.036), 10.1 (0.033), 10.6 (0.023)
- Negative effect (loss decreases when ablated): 10.7 (-0.039), 11.10 (-0.035)
- Highest induction scores, but almost no effect: 5.1 (0.003), 5.5 (-0.003)

Mean ablation is performed by replacing the output (`z`) of a specific head with the average output of that head across the entire batch, effectively removing information specific to the given input. When a critical head is ablated, the model loses some of its ability to predict the correct token in the second half of a sequence, leading to an increase in loss. Several heads with relatively high induction scores, such as 6.9 and 7.2, do indeed show an increase in loss when ablated.

However, these results do not perfectly align with the induction scores. Heads 5.1 and 5.5, which possess the highest induction scores, have almost no impact on the loss when ablated. This is likely because GPT-2 small contains numerous induction heads (distributed across layers 5, 6, 7, and 9–11); consequently, if one head is removed, others can compensate for its function. Furthermore, ablating heads 10.7 and 11.10 actually results in a decrease in loss. This suggests that these two heads may be reducing the model's confidence in tokens copied from the preceding context, essentially hindering, rather than helping, the model in predicting recurring tokens.

For head 4.11 (categorized as a previous-token head), the induction score is not significant. This is because the head attends to the token immediately preceding the current one, rather than the token following a previous occurrence of the current token. Nevertheless, ablating head 4.11 leads to the largest increase in loss (0.146). This indicates that in scenarios like "A B ... A," head 4.11 plays a crucial role: it encodes the information that "the token preceding B is A," which is essential for induction heads to correctly identify token B. Unlike the induction heads, which are numerous, head 4.11 appears to function as a single point of failure, a bottleneck that cannot be easily replaced by other heads.

### 5. The circuit: does the previous-token head feed the induction heads?

Sections 1–4 identify the two components separately: a previous-token head (4.11) and induction heads in layers 5–7. This section tests whether they are **connected**, that is, whether the keys of the induction heads read what head 4.11 writes. I selected heads 5.1 and 5.5 because they have the highest induction scores and are located exactly one layer after head 4.11.

#### 5a. Weights: composition scores (layer 4 → layer 5)

![K composition scores](figs/k_composition.png)

Composition score between the OV circuit of each layer-4 head and the QK circuit of each layer-5 head, compared with a random baseline of 0.036 (mean of 300 random pairs).

| Pair | Q-comp | K-comp | V-comp |
|---|---|---|---|
| 4.11 → 5.1 | 0.070 | 0.102 | 0.041 |
| 4.11 → 5.5 | 0.043 | 0.097 | 0.059 |

Based on the K-composition plot and the table above, the K-composition scores for the connections from head 4.11 to heads 5.1 (0.102) and 5.5 (0.097) are significantly higher than the baseline (approximately 2.8 times the baseline) and higher than the corresponding Q- and V-composition scores. This suggests that the keys in heads 5.1 and 5.5 are "reading" the output "written" by head 4.11, consistent with the K-composition mechanism found in induction circuits.

However, the plot also shows that head 4.7 exhibits similarly high K-composition scores (0.098 for head 5.1 and 0.090 for head 5.5). This means that, based solely on the weights, it cannot be definitively concluded that head 4.11 is the only head connected to the induction heads. Since composition scores only indicate the **potential** for a connection, causal testing (addressed in the next section) is required.

#### 5b. Causal: targeted ablation

Mean-ablate the value of one layer-4 head (replace it with its batch mean) and measure the induction score of a layer-5 induction head (instead of the loss).

| Induction head | Score (no ablation) | Change after ablating 4.11 | Largest change from any other layer-4 head |
|---|---|---|---|
| 5.1 | 0.89074 | -0.29002 | +0.01789 (4.7) |
| 5.5 | 0.90754 | -0.24322 | -0.01331 (4.3) |

Based on the results above, it is evident that when head 4.11 is ablated, the induction scores for heads 5.1 and 5.5 experience the most significant decline compared to when other layer-4 heads are ablated. This drop is approximately 16–18 times greater than the effect observed when other layer-4 heads are ablated. Interestingly, head 4.7, which has a K-composition score nearly as high as that of 4.11, does not cause any decrease in the induction scores; in fact, it leads to a slight increase (+0.018 for 5.1 and +0.012 for 5.5). This suggests that, although head 4.7 has the potential for connectivity based on its weights, the information actually utilized by the induction heads originates from head 4.11.

Nevertheless, the induction scores for 5.1 and 5.5 do not drop to zero (decreasing from 0.891 to approximately 0.601 for 5.1, and from 0.908 to approximately 0.664 for 5.5). This indicates the existence of other pathways that contribute previous-token information, such as head 2.2 or other components. Overall, these results suggest that head 4.11 and heads 5.1/5.5 are causally connected, forming an induction circuit within this model.

## Discussion

- **Evidence from various perspectives is complementary.** Section 2 demonstrates that the model can replicate patterns (behavior); Section 3 identifies which heads attend to these patterns (location); Section 4 determines which heads influence the loss (causality); Section 5a reveals which heads are potentially connected based on their weights; and Section 5b establishes these connections causally. While each piece of evidence has its own limitations when viewed in isolation, taken together, they point toward a consistent conclusion.
- **Attention scores and ablation results do not always align.** Three distinct cases emerge from these findings: (1) heads 5.1 and 5.5 exhibit the highest induction scores yet have almost no impact on the loss, likely due to redundancy among induction heads; (2) head 4.11 has a low induction score but exerts the greatest influence, as it functions as a previous-token head required by multiple induction heads simultaneously; (3) heads 10.7 and 11.10 actually cause a decrease in loss when ablated. This demonstrates that where a head attends does not necessarily correspond to the magnitude of its influence.
- **Weights versus causality.** Head 4.7 has a K-composition score nearly as high as that of head 4.11; however, ablating head 4.7 does not reduce the induction scores of heads 5.1 or 5.5. Composition scores merely indicate potential connections, whereas ablation reveals the connections actually utilized by the model.
- **Zero ablation versus mean ablation.** The ARENA tutorial notes that zero ablation shifts the model outside of its normal distribution, rendering the results less representative. Consequently, all ablation experiments in this project employ mean ablation. In the context of targeted ablation, zero ablation was also tested and yielded the same conclusions (head 4.11 consistently produced the largest reduction: -0.363 for head 5.1 and -0.239 for head 5.5), though the effect on head 5.1 was slightly more pronounced.

## Conclusion

- GPT-2 small contains an induction circuit, consisting of a previous-token head (4.11) and induction heads (5.1 and 5.5). These components are linked via K-composition, as evidenced by a composition score above the baseline and a significant drop in the induction score when head 4.11 is ablated.
- The previous-token head 4.11 acts as a bottleneck within this circuit (its ablation results in the largest increase in loss), whereas the induction heads are redundant; consequently, ablating a single induction head has almost no effect on the loss.

## Limitations

- Only tested on random repeated tokens, not natural text
- Single-head ablations miss redundancy between heads (backup heads)
- The circuit test (Section 5) covers only layer 4 → layer 5 (induction heads 5.1 and 5.5), not 6.9, 7.2 or 7.10
- Composition scores ignore MLPs and LayerNorm between the two heads
- The OV (copying) part of the induction heads was not analyzed
- The per-token log prob and attention-pattern plots come from a single sequence

## How to run

```bash
pip install transformer_lens circuitsvis einops jaxtyping plotly
```

Open `mech_interp_gpt2_small.ipynb` and run all cells (GPU recommended for the ablation step).

## References

- Elhage et al. (2021). *A Mathematical Framework for Transformer Circuits.* Transformer Circuits Thread.
- Olsson et al. (2022). *In-context Learning and Induction Heads.* Transformer Circuits Thread.
- ARENA, *[1.2] Intro to Mechanistic Interpretability.*
- Nanda & Bloom (2022). *TransformerLens.*