# Finding Induction Heads in GPT-2 Small

A beginner mechanistic interpretability project: locating and testing the **induction circuit** in GPT-2 small using [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens).

> **Scope.** This project replicates the induction-head analysis from [ARENA 1.2](https://learn.arena.education/chapter1_transformer_interp/) and [Olsson et al. (2022)](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) on GPT-2 small, and extends it with mean ablation and a weight-based OV-circuit analysis that the tutorial does not run on GPT-2.

## Question

Does GPT-2 small contain attention heads that complete repeated patterns (`[A][B] … [A] → [B]`), and can we show **causally** that they drive this behaviour?

## Background

An **induction circuit** consists of two heads in different layers:

1. A **previous-token head** writes "the token before me was X" into the residual stream.
2. An **induction head** reads that information through its keys (**K-composition**), attends to the token that followed the earlier copy of the current token, and **copies** it via its OV circuit.

## Setup

- Model: GPT-2 small (12 layers × 12 heads), loaded with `TransformerBridge` and compatibility mode
- Input: `[BOS] + 50 random tokens + the same 50 tokens repeated` (batch of [ISI])
- Hardware: [ISI, e.g. Google Colab T4]

Random tokens are used deliberately: neither bigram statistics nor memorised training data can help, so the only way to predict the second half is to copy from context.

## Results

### 1. Behaviour: the model copies repeated sequences

![log prob per position](figs/logprob.png)

| | Mean log prob (correct token) |
|---|---|
| First half (random) | [ISI] |
| Second half (repeated) | [ISI] |

[1–2 sentences: what changes at the repetition point.]

### 2. Location: induction scores and attention patterns

![induction scores](figs/induction_scores.png)

Induction score = mean attention on the diagonal at offset `−(seq_len − 1)`.

Top heads: **[ISI, e.g. 5.1, 5.5, 6.9, 7.2, 7.10]** (scores [ISI]).

![attention pattern](figs/pattern.png)

[1–2 sentences: describe the diagonal stripe and where the first half "parks" its attention.]

### 3. Causal evidence: mean ablation

![mean ablation](figs/mean_ablation.png)

Each cell = increase in loss on the repeated half after replacing one head's output with its batch mean.

- Largest increases: [ISI]
- Agreement with induction scores: [ISI]
- Heads that matter but did not score high on the induction score (if any): [ISI + your interpretation]

### 4. Mechanism from weights: OV copying circuit

Top-1 accuracy of the full OV circuit `W_E W_OV W_U` (fraction of tokens whose own logit is the largest when attended to). Random baseline ≈ 0.002%.

| Head | Top-1 acc |
|---|---|
| [ISI] | [ISI] |
| Combined induction heads | [ISI] |
| Non-induction head (baseline, e.g. 0.0) | [ISI] |

**Caveat.** This uses only the direct path from the token embedding. In GPT-2, MLP layers (notably MLP0) and LayerNorm sit between the embedding and layers 5–7, so these numbers are a lower-bound approximation of the heads' true copying behaviour.

## Discussion

- [What the four pieces of evidence show together]
- [Why ablation and attention scores can disagree]
- [Why mean ablation is preferred over zero ablation here]

## Limitations

- Only tested on random repeated tokens, not natural text
- Single-head ablations miss redundancy between heads (backup heads)
- The previous-token heads and the K-composition path were not analysed directly [remove if you do]
- OV analysis ignores MLPs and LayerNorm

## How to run

```bash
pip install transformer_lens circuitsvis einops jaxtyping eindex plotly
```

Open `induction_heads_gpt2.ipynb` and run all cells (GPU recommended for the ablation step).

## References

- Elhage et al. (2021). *A Mathematical Framework for Transformer Circuits.* Transformer Circuits Thread.
- Olsson et al. (2022). *In-context Learning and Induction Heads.* Transformer Circuits Thread.
- ARENA, *[1.2] Intro to Mechanistic Interpretability.*
- Nanda & Bloom (2022). *TransformerLens.*