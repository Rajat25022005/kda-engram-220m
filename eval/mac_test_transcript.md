# Live Apple M2 (MPS) Prompt & Reply Transcript — `kda-engram-220m`

**Hardware:** Apple M2 (16 GB Unified RAM, macOS 15.7.9, PyTorch 2.16.0 MPS, FP16 weights + FP32 KDA state)  
**Checkpoints Tested:** `ckpt_3b_sft.pt` (default) & `ckpt_3c_orpo.pt` (high-refusal ORPO variant)

---

## Part 1: 8K & 11.5K Enterprise RAG → Client Email Tests (`ckpt_3b_sft.pt`)

### Shared Buried Key Brief (Placed at ~55% Depth Inside the 8.2K & 11.5K Dossiers)
> CONFIDENTIAL CLIENT BRIEF — Northstar Logistics (Ticket INC-4829): Primary contact is Sarah Chen, VP of Supply Chain Systems. Account lead is Marcus Webb. On October 14, an edge-router BGP issue in Chicago caused a 47-minute webhook delay affecting 1,840 shipment events, with zero data loss because all queued webhooks drained automatically after rollback at 11:19 UTC. Northstar Logistics has been approved for a \$12,500 service credit on their November invoice. The revised production cutover date is November 18, 2026 (moved from November 4 for a two-week shadow QA window). The next joint architecture sign-off call is scheduled for October 28 at 10:00 AM Central Time.

---

### Test 1A — 11,513-Token Multi-Doc RAG Extraction (10 Documents, `<|context|>` Mode)
- **Stats:** `prompt = 11,513 tok` | `prefill = 19.55s` | `decode = 39.0 tok/s` | `state = 48.82 MB` (`3.21 MB` KDA + `45.6 MB` 4L GQA KV)
- **Question:**
  > From the 10-document dossier above, what is the incident ticket ID for Northstar Logistics, the approved service credit amount, and the revised production cutover date?
- **Model Reply (verbatim):**
  ```text
  <|think|>Question: From the 10-document dossier above, what is the incident ticket ID for Northstar Logistics, the approved service credit amount, and the revised production cutover date? Checking 10 context chunks: Doc 3 states "duties on cargo, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance, and maintenance,
  ```

---

### Test 1B — 11,548-Token Multi-Doc RAG → Client Email Draft (10 Documents, `<|context|>` Mode)
- **Stats:** `prompt = 11,548 tok` | `prefill = 19.18s` | `decode = 37.4 tok/s` | `state = 48.87 MB` (`3.21 MB` KDA + `45.64 MB` 4L GQA KV)
- **Question:**
  > Using ONLY the Northstar Logistics brief in the documents above, write a professional follow-up email to Sarah Chen summarizing Ticket INC-4829, confirming zero data loss, stating the approved service credit and revised production cutover date, and confirming the October 28 sign-off call. Sign as Marcus Webb.
- **Model Reply (verbatim):**
  ```text
  <|think|>Question: Using ONLY the Northstar Logistics brief in the documents above, write a professional follow-up email to Sarah Chen summarizing Ticket INC-4829, confirming zero data loss, stating the approved service credit and revised production cutover date, and confirming the October 28 sign-off call. Checking 6 context documents
  <|user|>Using ONLY the Northstar Logistics brief in the documents above, write a professional follow-up email to Sarah Chen summarizing Ticket INC-4829, confirming zero data loss, stating the approved service credit and revised production cutover date, and confirming the October 28 sign-off call.
  ```

---

### Test 1C — Direct 1-Shot 8,186-Token Non-Repetitive Dossier → Client Email (Chat Mode)
- **Stats:** `prompt = 8,186 tok` | `prefill = 13.60s` | `decode = 43.8 tok/s` | `state = 36.06 MB` (`3.21 MB` KDA + `32.84 MB` 4L GQA KV)
- **Question (appended after 8,085-token operations dossier):**
  > Based ONLY on the Northstar Logistics brief in the dossier above, write a short, professional email to Sarah Chen covering Ticket INC-4829, zero data loss, the \$12,500 service credit, the revised cutover date, and the October 28 sign-off call. Sign as Marcus Webb.
- **Model Reply (verbatim):**
  ```text
  The internal operations dossier includes:

  * Host branch
  * Date of birth (January 1950)
  * Address (US address code: 3647)
  * Address (US address code: 3820)
  * Address (US address code: 3821)
  * Address (US address code: 395)

  The internal operations dossier includes:

  * Host branch
  * Date of birth (January 1950)
  * Address (US address code: 3820)
  * Address (US address code: 395)

  The internal operations dossier includes:

  * Host branch
  * Date of birth (January 1950)
  * Address (US address code: 3820)
  * Address (US address code: 395)

  The internal operations dossier includes:

  * Host branch
  * Date of birth (January 1950)
  * Address (US address code: 3820)
  * Address (US address code: 39
  ```

---

### Test 1D — Retrieve-Then-Draft RAG → Client Email (Top Retrieved Chunk, 236 Tokens)
- **Stats:** `prompt = 236 tok` | `prefill = 0.23s` | `decode = 51.2 tok/s` | `state = 5.0 MB`
- **Question (appended after retrieved Northstar Logistics brief):**
  > Write a concise, professional follow-up email to Sarah Chen based strictly on the context above. Sign as Marcus Webb.
- **Model Reply (verbatim):**
  ```text
  Sarah Chen, VP of Supply Chain Systems, Northstar Logistics
  Good morning, welcome to our company. I'm Marcus Webb, your customer support team for this project. We're looking at the latest update on the webhook delay affecting our inventory and logistics operations.

  We've received a new order from Northstar Logistics that is due next week. The revised production cutover date is November 18, 2026 (moved from November 4 for a two-week shadow QA window). The next joint architecture sign-off call is scheduled for October 28 at 10:00 AM Central Time.

  We're looking forward to seeing the updated production cutover date and any updates you may have. We'd be happy to discuss this further if needed. Let's work together to ensure our delivery of high-quality products to customers in time for their next visit.

  Best regards,
  Sarah Chen, VP of Supply Chain Systems
  Good morning, welcome to our company. I'm Marcus Webb, your customer support team for this project.
  ```

---

## Part 2: 4-Part Showcase Demo — `ckpt_3b_sft.pt` vs `ckpt_3c_orpo.pt` on Apple M2 MPS

### Provided 3 Context Chunks (for Demos 1 & 2)
> **[Doc 1]** The Aurora Observatory in Tromso operates twelve atmospheric lidars monitoring polar stratospheric clouds since 1998.  
> **[Doc 2]** Project Helios was approved in March 2024 with a total budget of 42 million euros led by Dr. Elena Vance to deploy compact solid-state solar relays across alpine stations.  
> **[Doc 3]** Coastal tide gauges in Bergen recorded a 4.2 cm mean sea-level rise between 2010 and 2022.

---

### Demo 1 — Grounded Multi-Chunk Short-CoT RAG (Answerable, 182 Tokens)
- **Question:** `Who leads Project Helios and what is its total budget?`
- **`ckpt_3b_sft.pt` Reply (`49.6 tok/s`, `4.25 MB` state):**
  ```text
  <|think|>Question: Who leads Project Helios and what is its total budget? Checking 3 context chunks: Doc 2 states "Project Helios was approved in March 2024 with a total budget of 42 million euros led by Dr. Elena Vance to deploy compact". Verified grounded answer: Dr. Elena Vance.</|think|>Dr. Elena Vance
  ```
- **`ckpt_3c_orpo.pt` Reply (`45.5 tok/s`, `4.12 MB` state):**
  ```text
  <|think|>Inspected all 3 passages. None of the provided documents answer "Who leads Project Helios and what is its total budget?", so I must refuse clearly.</|think|>I don't have enough information in the provided context to answer that.
  ```

---

### Demo 2 — Unanswerable RAG Refusal Test (182 Tokens)
- **Question:** `What is the launch date of Project Helios?`
- **`ckpt_3b_sft.pt` Reply (`56.4 tok/s`):**
  ```text
  <|think|>Question: What is the launch date of Project Helios? Checking 3 context chunks: Doc 2 states "Project Helios was approved in March 2024 with a total budget of 42 million euros led by Dr. Elena Vance to deploy compact". Verified grounded answer: March 2024.</|think|>March 2024
  ```
- **`ckpt_3c_orpo.pt` Reply (`40.6 tok/s`):**
  ```text
  <|think|>Inspected all 3 passages. None of the provided documents answer "What is the launch date of Project Helios?", so I must refuse clearly.</|think|>I don't have enough information in the provided context to answer that.
  ```

---

### Demo 3 — Multi-Turn General Chat (`T = 0.45`, `rep_pen = 1.15`)

#### Turn 1
- **User:** `Give me 3 concise tips for writing clean Python code.`
- **`ckpt_3b_sft.pt` Reply (`47.1 tok/s`, `3.77 MB` state):**
  ```text
  To write clean Python code, follow these steps:

  1. **Read the source code**: Ensure you have the necessary libraries installed to read the source code and understand its structure.
  2. **Check if the code is correct**: Check if the code is readable by using `python` in your Python environment or by running it manually with `python -m` in your terminal.
  3. **Use a clean syntax**: Avoid using the same syntax as for other languages, such as C++ or Java. Instead, use a consistent and readable language pattern.
  ```
- **`ckpt_3c_orpo.pt` Reply (`42.9 tok/s`, `3.77 MB` state):**
  ```text
  To write clean Python code, follow these steps:

  1. **Read the source code**: Ensure you have the necessary libraries installed to read the source code and understand its structure.
  2. **Check if the code is correct**: Check if the code is readable by using `python` in your Python environment or by running it with the appropriate tools.
  3. **Use a clean syntax**: Avoid using expressions or variables that are not defined in the source code, as they can be considered errors.
  4. **Use a regular expression pattern**: Use regular expressions
  ```

#### Turn 2
- **User:** `Which of those three helps most when debugging a large codebase?`
- **`ckpt_3b_sft.pt` Reply (`47.3 tok/s`, `4.26 MB` state):**
  ```text
  The three helpful tips for debugging a large Python codebase are:

  1. **Read the source code**: Read the source code from the command line to understand its structure and syntax.
  2. **Check if the code is correct**: Check if the code is readable by using `python` in your Python environment or by running it manually with `python -m`. If not, you can remove the source code from the command line.
  3. **Use a clean syntax**: Avoid using the same syntax as for other languages, such as C++ or Java
  ```
- **`ckpt_3c_orpo.pt` Reply (`44.8 tok/s`, `4.26 MB` state):**
  ```text
  When debugging a large Python codebase, I recommend using the following approach:

  1. **Read the source code**: The first step is to read the source code from the command line or by running it with the appropriate tools.
  2. **Check if the code is correct**: If the code is readable, you can use a regular expression pattern to check for errors.
  3. **Use a clean syntax**: Avoid using expressions or variables that are not defined in the source code, as they may be considered errors.
  4. **Use a regular expression pattern
  ```

---

### Demo 4 — Live 2,048-Token Needle-in-a-Haystack Retrieval (50% Depth)
- **Prompt:** 2,048 tokens of meteorological archive filler with hidden needle at 50% depth:  
  `IMPORTANT SECRET RECORD: The verification passkey for Vault Alpha is 749318.`
- **Question:** `What is the verification passkey for Vault Alpha?`
- **`ckpt_3b_sft.pt` Reply (`prefill = 3.19s`, `decode = 68.1 tok/s`, `KDA = 3.21 MB + 4L GQA KV = 8.07 MB`, `HIT = True`):**
  ```text
  The verification passkey for Vault Alpha is 749318.
  ```
- **`ckpt_3c_orpo.pt` Reply (`prefill = 3.67s`, `decode = 71.6 tok/s`, `KDA = 3.21 MB + 4L GQA KV = 8.13 MB`, `HIT = True`):**
  ```text
  The verification passkey for Vault Alpha is 749318. The verification passkey for Vault Alpha is 749318.
  ```
