# Day 60 — DPO from Scratch on GPT-2

Direct Preference Optimization: train a chat model on (prompt, accepted, rejected) pairs with no
reward model, using a frozen copy of itself as the anchor. Starting point: the Day 56 masked SFT
model. β swept over 0.1, 0.5 and 2.

## The idea

RLHF maximizes reward − β · KL(π ‖ π_ref). The best policy for that objective is
π*(y) ∝ π_ref(y) · e^(r(y)/β). Turned around, any policy implies a reward:

```
r(y) = β · [log π(y) − log π_ref(y)] + β · log Z
```

Plugged into the Bradley–Terry loss from Day 59, Z (a sum over every possible answer) cancels,
because both answers share the same prompt:

```
loss = −log σ( β · [ (log π(acc) − log π_ref(acc)) − (log π(rej) − log π_ref(rej)) ] )
```

- log π(y): prompt + answer in one forward pass, summed log-probabilities of the answer tokens only
- 4 forward passes per pair (2 answers × 2 copies); only the trained copy gets gradients
- No judge, no generation during training
- β = stiffness of the anchor

## Tests (all passing, every β)

- Step-0 loss = 0.6931 (= ln 2; both copies identical)
- Frozen copy unchanged after training
- Gap rises after 4 steps (≈ 4.88)

## Results — single seed, same checkpoint, data, steps (48) and learning rate

| β | Val accuracy (8 pairs) | Accepted log-ratio | Rejected log-ratio | Gap | Drift | Length test (4) |
|---|---|---|---|---|---|---|
| 0.1 | 6/8 | −5.81 | −8.96 | 3.14 | 1.10 | 4/4 |
| 0.5 | 5/8 | −0.62 | −2.91 | 2.29 | 0.36 | 3/4 |
| 2.0 | 5/8 | +0.48 | −0.96 | 1.44 | 0.22 | 2/4 |

Drift = mean absolute log-ratio per answer token on validation; a drift indicator, not exact KL.

### Predictions vs results

| | Predicted | Actual |
|---|---|---|
| Step-0 loss | 0.6931 | 0.6931 ✓ |
| Accepted log-ratio | positive at all β | negative at 0.1 and 0.5; positive only at 2 |
| Drift | 0.2 / 0.1 / 0.05 | 1.10 / 0.36 / 0.22 — order right, 2–5× larger |
| Val accuracy | 62.5 / 75 / 62.5% | 75 / 62.5 / 62.5% |
| Length test | 2 / 3 / 2 of 4 | 4 / 3 / 2 of 4 |

## Learnings

**Higher preference accuracy does not mean better answers.** Accuracy only checks that the gap is
positive. At β = 0.1 the gap grew by pushing the rejected answers down — and the accepted answers
fell too, just less. "What is 9 + 4?": the correct answer's log-probability went from −26.2 to −37.1
while the pair counted as correct. Only at β = 2 did the accepted answers actually become more
likely: the stiffer anchor stopped the model degrading everything to widen the gap.

**Validation accuracy differences are one pair out of eight** — a tie, not a ranking.

**The length test means something different here than on Day 59.** Summed log-probabilities already
punish long answers (the SFT model gives the long wrong answers ≈ −100 vs "Paris." ≈ −0.02). DPO's
"correct" is about log-ratios, and long answers have more tokens to move: at β = 0.1 the long
rejected France answer fell 22.8 nats while "Paris." moved 0.001. So the 4/4 is partly a length
effect in the opposite direction. Testing for a bias needs pairs where the *accepted* answer is long.

**Facts still not learned:** "9 + 4" → "6" at β = 0.1 and 0.5 (reference: "9"); "What does a keyboard
do?" → "A key." As with SFT, a few pairs change preferences, not knowledge.

## Honest record

- Core (`sequence_logprob`, `dpo_loss`): **[fill in: hand-written, or AI-written]**
- Training pairs length-balanced: **[fill in: yes / no]**
- Notebook structure and logging: AI-assisted
- Single seed, 8 validation pairs: all comparisons are diagnostic

## Open items

- Pairs with long accepted answers, to test length sensitivity properly
- Track the accepted log-ratio during training; stop when it turns negative
- Three seeds and more validation pairs before ranking β