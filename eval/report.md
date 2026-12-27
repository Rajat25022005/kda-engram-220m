# Evaluation & Handoff Report — `kda-engram-220m` (`ckpt_3c_orpo`)

- **Hardware:** `NVIDIA L4` | **Active / Total Params:** `225.86M / 575.90M` (`350.04M` Engram BF16)
- **Cached Recurrent+KV Decode Verification:** max abs logit diff vs full forward = `0.0625`

## 1. Held-Out Perplexity (2K / 8K / 16K)
| Context Length | Held-Out Loss | Perplexity | Evaluated Tokens |
| :--- | :---: | :---: | :---: |
| `2048` | `2.9181` | **`18.51`** | 32,768 |
| `8192` | `3.0848` | **`21.86`** | 65,536 |
| `16384` | `3.2201` | **`25.03`** | 65,536 |

## 2. Needle-in-a-Haystack (NIAH) Accuracy
| Context Length | 10% Depth | 50% Depth | 90% Depth |
| :--- | :---: | :---: | :---: |
| `2048` | 100.0% (3/3) | 100.0% (3/3) | 100.0% (3/3) |
| `8192` | 100.0% (3/3) | 100.0% (3/3) | 100.0% (3/3) |
| `16384` | 100.0% (3/3) | 100.0% (3/3) | 100.0% (3/3) |

## 3. RAG Faithfulness & Refusal Benchmark (50 Answerable + 25 Unanswerable)
- **Factual Grounding Rate (Answerable):** **`6.0%`** (`3/50`)
- **Unanswerable Refusal Accuracy:** **`84.0%`** (`21/25`)
- **False-Answer Hallucination Rate:** **`16.0%`**
- **Average `<|think|>` Length:** `42.3` tokens

## 4. Inference Speed & Hybrid State / KV-Cache RAM Footprint
| Context | Prefill (ms) | Decode (tok/s) | KDA State (MB) | 4L GQA KV (MB) | Total Hybrid State (MB) | Vanilla 16L GQA KV (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `2048` | 51.44 | **33.8** | 3.4 | 8.25 | **11.68** | 33.0 |
| `8192` | 247.21 | **33.8** | 3.4 | 32.25 | **35.68** | 129.0 |
| `16384` | 533.82 | **33.7** | 3.4 | 64.25 | **67.68** | 257.0 |

## 5. Qualitative Samples
### Multi-Turn Chat
- **User:** Explain in two sentences why hybrid linear + full attention models save KV-cache memory at long contexts.
- **Assistant:** Hybrid linear + full attention models, also known as hybrid linear or HLMs, are a type of memory management algorithm that can be used to optimize the performance of hybrid linear and full attention models. Hybrid linear models use a combination of linear and full attention to optimize the performance of the model.

When a model is used to optimize a hybrid linear model, it is typically implemented as a linear combination of the original model and the full attention model. The goal is to find the optimal combination of linear and full attention that can minimize the memory usage and improve the performance of the model.

In the case of hybrid linear + full attention models, the goal is to find the optimal combination of linear and full attention that can minimize the memory usage and improve

- **User:** Now give a concrete numeric comparison for a 16-layer model with a 3:1 ratio.
- **Assistant:** To compare the performance of a hybrid linear + full attention model with a 3:1 ratio, we can use the following metrics:

1. Linear performance: The ratio of the original model's performance to the hybrid linear model's.
2. Full attention performance: The ratio of the original model's performance to the full attention model's.
3. Memory usage: The ratio of the original model's memory usage to the full attention model's.
4. Memory usage: The ratio of the original model's memory usage to the full attention model's.

Here's a Python function that uses the 3:1 ratio to compare the performance of a hybrid linear + full attention model with a 3:1 ratio:

```python
def compare_memory

### Grounded Short-CoT RAG Samples (Answerable)
- **Q:** Which countries use the green Greek cross as a symbol of pharmacy? *(Gold: `France, Argentina, the United Kingdom, Belgium, Ireland, Italy, Spain, and India` | Grounded=False)*
  - `<|think|>` Checking all 4 context chunks for: Which countries use the green Greek cross as a symbol of pharmacy? Doc 3 discusses related background, but does not state the requested fact. Refusing without guessing. `</|think|>`
  - **Answer:** I don't have enough information in the provided context to answer that.

- **Q:** What was the Colonia Agrippina's original name? *(Gold: `Ubiorum` | Grounded=False)*
  - `<|think|>` Inspected all 3 passages. None of the provided documents answer "What was the Colonia Agrippina's original name?", so I must refuse clearly. `</|think|>`
  - **Answer:** I don't have enough information in the provided context to answer that.

- **Q:** Who did Emma Marry? *(Gold: `King Ethelred II` | Grounded=False)*
  - `<|think|>` Inspected all 4 passages. None of the provided documents answer "Who did Emma Marry?", so I must refuse clearly. `</|think|>`
  - **Answer:** I don't have enough information in the provided context to answer that.

### Unanswerable Refusal Samples
- **Q:** What axis do the 2p orbitals overlap with? *(Refused=True)*
  - `<|think|>` Checking all 4 context chunks for: What axis do the 2p orbitals overlap with? Doc 1 discusses related background, but does not state the requested fact. Refusing without guessing. `</|think|>`
  - **Answer:** I don't have enough information in the provided context to answer that.

- **Q:** What was the Irish title of Polo's book? *(Refused=True)*
  - `<|think|>` Checking all 4 context chunks for: What was the Irish title of Polo's book? Doc 1 discusses related background, but does not state the requested fact. Refusing without guessing. `</|think|>`
  - **Answer:** I don't have enough information in the provided context to answer that.
## 6. Head-to-Head Calibration Comparison: `ckpt_3b_sft` vs `ckpt_3c_orpo` (Exact Same 75-Prompt RAG Benchmark)
| Checkpoint | Factual Grounding (50 Answerable) | Unanswerable Refusal (25 Unanswerable) | False-Answer Hallucination | Combined Accuracy (75 Total) | Avg `<|think|>` Length |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ckpt_3b_sft`** (Stage 3B Full-FT SFT) | **`28.0%`** (`14/50`) | `40.0%` (`10/25`) | `60.0%` | `32.0%` (`24/75`) | `78.2` tok |
| **`ckpt_3c_orpo`** (Stage 3C Hard-Neg ORPO) | `6.0%` (`3/50`) | **`84.0%`** (`21/25`) | **`16.0%`** | `32.0%` (`24/75`) | `42.3` tok |

**Engineering Takeaway:**
- Both checkpoints achieve identical `32.0%` combined accuracy on the 75-prompt adversarial multi-chunk SQuAD v2 benchmark, representing two distinct precision/recall operating points:
  - **`ckpt_3b_sft.pt` (`1.60 GB`)** is the stronger default for **answerable extractive RAG & verbatim quoting** (`28.0%` exact grounding, locating and quoting the target sentence across 3–5 chunks with `78.2`-token `<|think|>` traces).
  - **`ckpt_3c_orpo.pt` (`1.60 GB`)** strongly suppresses hallucinations (`16.0%` false-answer rate, `84.0%` refusal accuracy, `27/27 = 100.0%` NIAH from 2K to 16K), but became over-conservative on answerable questions due to a 10:1 odds imbalance in Stage 3C (`716` refusal-chosen pairs vs. `71` false-refusal-rejected pairs). A future 1:1 refusal-balanced ORPO pass (`256` refusal-chosen vs. `256` false-refusal-rejected + `256` same-passage span negatives) can recover high grounding while retaining low hallucination.
