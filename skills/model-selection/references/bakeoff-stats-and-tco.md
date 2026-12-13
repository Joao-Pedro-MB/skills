# Statistical Bake-Offs, Judge Calibration, and Open vs. Closed TCO

Use this reference when designing or analyzing an offline model comparison, calibrating an automated LLM judge, or evaluating open-weight models and self-hosting economics.

## 1. Statistical Methodology for Model Bake-Offs

Follow Evan Miller's statistical framework (*Adding Error Bars to Evals*, arXiv:2411.00640) and run `python3 scripts/eval_economics.py paired-diff` and `sample-size` rather than eye-balling point estimates.

1. **Analyze question-level paired differences, never overlapping marginal CIs.** Run incumbent A and candidate B on the identical prompt set and compute $d_i = s_{B,i} - s_{A,i}$. Because models share item difficulty (typical cross-question correlations $r = 0.37$ to $0.64$), pairing cancels shared question variance and sharpens power.
2. **Cluster standard errors whenever items share a stem.** Questions drawn from the same document, reading passage, user persona, or translation stem are correlated. Ignoring clustering understates standard errors severely (e.g., 3.05x larger SE on DROP and 1.88x on MGSM). With cluster size $m$ and intra-cluster correlation $\rho$:
   - Design effect: $\text{DEFF} = 1 + (m - 1)\rho$
   - Effective sample size: $N_{\text{eff}} = N / \text{DEFF}$ (e.g., 600 runs across 100 scenarios at $\rho = 0.5$ carry only ~171 independent observations).
   Pass a `cluster_id` column to `python3 scripts/eval_economics.py paired-diff` to compute cluster-robust SEs and $\text{DEFF}$ automatically.
3. **Size the evaluation for your Minimum Detectable Effect (MDE) and avoid small-sample CLT traps.**
   - Power formula: $n = \frac{(z_{\alpha/2} + z_\beta)^2 (\omega^2 + \sigma_A^2/K_A + \sigma_B^2/K_B)}{\delta^2}$.
   - Detecting a 3-percentage-point gap at 80% power ($\alpha = 0.05$) requires ~969 independent items.
   - Custom sets of 100 to 200 items are practical for shortlisting and catching large gaps (10+pp), but standard normal CLT intervals become anti-conservative under a few hundred datapoints (Bowyer, Aitchison & Ivanova, ICML 2025): use Student's $t$ or bootstrap intervals and treat narrow margins as inconclusive.
   - **Rule of Three for zero-failure safety or policy gates:** 0 failures in $n$ independent trials supports a 95% upper bound of $3/n$ on the true failure rate. Proving <1% prompt-injection or policy failure requires ~300 clean adversarial trials; 40 clean tests only bound failure below 7.5%.
   ```bash
   python3 scripts/eval_economics.py sample-size --mde 0.03 --max-failure-rate 0.01
   ```
4. **Run a two-stage bake-off to separate model capability from prompt tuning.**
   - *Stage 1 (Frozen Harness):* Evaluate all candidates on identical prompts, tool schemas, retrieval index, and pinned grader.
   - *Stage 2 (Finalist Tuning + Untouched Holdout):* Tune model-specific prompts only for the top 1 to 2 finalists, then verify the shipping winner on an untouched holdout set.

## 2. Calibrating Automated LLM-as-a-Judge Without Bias

Deterministic unit tests and schema checks are always preferred. Where open-ended grading is required, calibrated LLM judges can exceed 80% human agreement, but uncalibrated judges suffer from **position bias**, **verbosity bias**, and **self-enhancement bias**.

Apply four mandatory controls:
1. **Bidirectional pairwise swaps:** Score both `(A, B)` and `(B, A)` on tie-sensitive release gates and demote order-flipping verdicts to ties.
2. **Pair abstention with explicit per-criterion reasoning:** Adding a bare `"Equal"` option under vanilla preference judging can *increase* total order disagreement (arXiv:2611.37292) because preference-to-Equal flips outweigh prevented reversals. Require explicit per-criterion justifications before selecting a tie.
3. **Discrete checklist rubrics + cross-family judge or jury:** Replace vague 1-to-5 scales with binary/discrete criteria that explicitly penalize unnecessary length. Never grade a model with a judge from its own model family.
4. **Human gold-set anchor with Cohen's $\kappa \ge 0.70$:** Build a gold set verified by at least two human annotators (if humans disagree on the rubric, no judge can learn it). Compute $\kappa = (p_o - p_e) / (1 - p_e)$ with:
   ```bash
   python3 scripts/eval_economics.py judge-kappa --input calibration.jsonl
   ```
   Enforce **$\kappa < 0.60$ = FAIL** and **$\kappa \ge 0.70$ = PASS** before gating production releases. Re-calibrate monthly and after every rubric change.

## 3. Four Open-Weight vs. Closed-API Technical Asymmetries

Naive token-price comparisons break across open-weight and closed providers due to four asymmetries:

1. **Tokenizer and billing-rule divergence:** Token counts for identical text vary substantially across providers and even across point releases (e.g., Claude 4.7+ tokenizers emit ~30% more tokens than Claude 4.6 and earlier). Long-context pricing cliffs also diverge (e.g., GPT-6 bills prompts >272K tokens at 2x input and 1.5x output for the entire request, whereas Claude 4.6+ bills 1M context at flat rates). Always normalize to **cost per completed document or task**, incorporating prompt caching (up to 90% off reads) and async batch APIs (50% off).
2. **Quantization and serving-kernel sensitivity:**
   - `W8A8-FP` (FP8) is essentially lossless on Hopper, Ada, Blackwell, and MI300X GPUs (Kurtic et al., ACL 2025).
   - Well-tuned `W8A8-INT` and `W4A16-INT` average 1% to 3% loss on general tasks, but aggressive 4-bit/3-bit quantization can severely degrade reasoning workloads (reported drops of 11% to 32% on reasoning benchmarks) and invert method rankings across bit-widths (AWQ vs. GPTQ flipping between `W4A16` and `W3A16`, arXiv:2611.23388).
   - Serving-kernel bugs can silently destroy long-context recall (e.g., an older vLLM Hopper FP8 KV-cache kernel cut 128K needle-in-a-haystack accuracy from 91% to 13%).
   - **Rule:** Benchmark the *exact quantized checkpoint and serving engine* at your longest production context length. Use `python3 scripts/fetch_live_models.py --endpoints <model_id>` to audit hosted quantizations.
3. **Tail latency, provider price spread, and refusal posture:**
   - Measure **p95 and p99 latency**, not medians (cloud throttling creates multi-second spikes hidden by 400ms medians).
   - Identical open weights show up to ~13x output price spreads across hosting providers; audit uptime, caching support, and quantization per provider.
   - Audit **hallucination vs. refusal trade-offs**: high-refusal models minimize hallucinations by abstaining on uncertain factual queries, while high-coverage models guess more often. Pick the posture aligned with your product's cost of false abstention vs. false assertion.
4. **The self-hosting vs. serverless open-weight TCO trap:**
   - **Never compare dedicated GPU rent against a flagship closed API.** The true financial comparator to self-hosting is **the exact same open-weight model billed per token on a serverless API**.
   - Factor multi-node memory footprints (frontier open weights like 860 GB to 1,060+ GB do not fit on a single server), peak burst headroom (1.3x+ capacity), and GPU ops engineering (10% to 20% of a senior engineer or $7.5K to $11K/month dedicated ops).
   - Break-even lower bound:
     ```text
     Break-Even Utilization = GPU Rent per Hour / API Cost of One Fully Loaded GPU-Hour of Tokens
     ```
   - Compute with:
     ```bash
     python3 scripts/eval_economics.py tco-breakeven \
       --gpu-count 2 --gpu-hourly-usd 3.81 \
       --api-input-price-1m 0.50 --api-output-price-1m 1.50 \
       --throughput-tok-per-sec 1800 --monthly-eng-ops-usd 3000 --headroom-factor 1.3
     ```
   - Pure cost self-hosting rarely wins below ~10M to 25M tokens/day. Justify self-hosting via **control and scale**: sustained high volume clearly past break-even, contractual air-gaps or data residency that ZDR/regional APIs cannot satisfy, custom fine-tuning or weight permanence, or an owned latency floor free of third-party throttling. Most mature teams run hybrid pipelines: cheap serverless open weights for bulk classification/extraction/embeddings, frontier closed APIs for complex agents and long-context reasoning.
