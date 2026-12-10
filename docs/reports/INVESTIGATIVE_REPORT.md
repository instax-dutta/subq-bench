# SubQ Savant (`subq-savant-1.4`) — Independent Investigative Benchmark Report

**Date:** December 4, 2026  
**Target Model:** `subq-savant-1.4` (`https://api.subq.ai/v1`)  
**Account Tier Tested:** `$15.00` free signup credit tier  
**Total Tracked Spend:** **`$7.26686`** (`216` local harness requests in [results/ledger.jsonl](../../results/ledger.jsonl)), **`$1.0622`** (`13` containerized DeepSWE runs on a Linux Docker host: `12`-task batch `$1.0196` + `1`-task `step_limit=40` smoke `$0.0426` in [results/deepswe_12.json](../../results/deepswe_12.json)), plus `~$0.35` standalone probes (**`~$8.68` total estimated spend** across `142.5M+` input tokens out of `$15.00`).  
**Harness Repository:** [README.md](../../README.md) · [src/subq_bench/](../../src/subq_bench/)

---

## 1. Executive Summary

We independently tested both SubQ Savant's published marketing claims and deeper production/architectural properties: Sparse Attention (`SSA`) stress modes, `reasoning_effort` (`low` / `high` / `max`) Pareto trade-offs, multi-turn agentic caching (`/v1/chat/completions` vs stateful `/v1/responses`), `1M`-token codebase SWE debugging, concurrency under load, and external Hugging Face benchmarks (`zai-org/LongBench-v2` and `ArtificialAnalysis/AA-LCR`).

### Claim-by-Claim & Extended Verdict Matrix

| Dimension | Published Claim / Target | Independent Measurement | Verdict |
|---|---|---|---|
| **Subquadratic Attention Scaling (SSA)** | Subquadratic / linear compute vs. length | Empirical TTFT exponent **$\alpha = 0.805$** ($R^2 = 0.967$) over `32K -> 3.52M` uncached tokens | **Verified** (genuinely sublinear prefill scaling) |
| **RULER Retrieval & Aggregation** | `92.6%` @ `4M` | **100.0% (28/28)** across all 7 categories at `128K`, `512K`, `1M`, and **`3.52M`** tokens | **Verified up to 3.52M** |
| **SSA Architectural Stress Tests** | Robust attention across `128K` & `1M` | **100.0% (8/8)** at `high` effort: `3/3` absence detection (`0` FP), `420/420` dense global counting at `1M`, `15`-version near-duplicate code isolation, `25`-update state tracking | **Verified** (strong at `high`/`max`; `low` fails dense counting!) |
| **External LongBench-v2 (24 items)** | `68%` overall | **15/24 (62.5%)** balanced across `short` (`50.0%`), `medium` (`62.5%`), `long` (`75.0%`); `easy` **8/8 (100.0%)**, `hard` **7/16 (43.8%)**, Code Repo **2/2 (100.0%)** up to `1.20M` tokens | **Broadly consistent** (within ~5.5 pts on `n=24` sample) |
| **External AA-LCR (40 items)** | `84.5%` overall | `21/40 (52.5%)` strict string match (`1` FP on Q40); manual excerpt audit shows **`31/40` clearly exact (`77.5%`)** + `5` partial/truncated excerpts vs `4` clear errors (**~78%–88%** effective accuracy) | **Consistent with ~84.5% claim** (with `2.37M` cached tokens cutting cost by 69%) |
| **4M Context Window (Free Tier)** | `4,000,000` tokens | `3,524,901` tokens accepted reliably (`200 OK`); `3,850,000` & `3,960,000` rejected with `HTTP 429` (`Input tokens per minute limit exceeded`) even on idle buckets | **Rate-limited below 4M on free tier** (~`3.5M` usable ceiling) |
| **TTFT** | `<45s` @ `4M`; `~10.28s` @ `1M` | `128K`: `5.36s` · `512K`: `10.45s` · `1M`: `28.18s` (cold scaling) / `19.2–25.2s` (RULER) · `2M`: `48.91s` · `3.52M`: `65.71s` | **Slower than claimed** (`2M` already exceeds `45s`) |
| **Output Throughput** | `386 tok/s` | Short-context answer streaming peaked at **`258.8 tok/s`** (`4K`) and **`247.9 tok/s`** (`low` essay); end-to-end burst (with reasoning) hit **`290.3 tok/s`**; `1M–3.52M` answer streaming slowed to **`22.3–35.9 tok/s`** | **Below claim** (~200–290 tok/s short context; ~22–36 tok/s multi-M) |
| **Official `datacurve/deep-swe` (12 tasks)** | `66.4%` (`avg@4` on 113 tasks) | **7/12 (58.3%)** binary pass (`0` errors), **`97.2%` mean F2P**, **`100.0%` P2P (`8,678/8,678`)**, `97.7%` cache hit (**`$1.0196` total / `$0.085`/task**) | **Verified in range** (`58.3%` on `n=12` `pass@1` vs `66.4%` `avg@4`) |
| **1M-Padded Codebase SWE & Features** | Single-request whole-repo SWE | **3/3 (100.0%)** SWE bugfixes buried in **`1.14M` tokens** of Python code; **`1M` strict `json_schema` PASS**; **`1M` tool calling PASS** | **Verified** on local `1.14M`-padded Python repos |
| **Multi-Turn Agentic Caching (`400K`)** | Stateful & cached multi-turn workflows | **6/6 (100%)** on both `/v1/chat/completions` and `/v1/responses`; `99.97%–99.99%` cache hits cut turn cost **10x** (`$0.0409 -> $0.0041`) | **Verified** *(note: `/v1/responses` still bills `~409K` cached prompt tokens per turn)* |
| **Concurrency (`1 / 4 / 8` parallel @ `40K`)** | `10` concurrent requests | **100% success (`1/1`, `4/4`, `8/8`)**, zero `429`s, mean TTFT `2.11s -> 2.38s` at 8-way load | **Verified** (scales cleanly to 8 concurrent 40K calls) |
| **API Conformance** | OpenAI-compatible + reasoning | **7/7 checks passed** (`/v1/models`, `delta.reasoning`, `previous_response_id`, `temperature=1` enforcement, strict `json_schema`, tool calling) | **Verified** |

---

## 2. Methodology & Measurement Findings

Building an honest long-context benchmark uncovered three measurement traps that would otherwise distort results:

1. **Two-Point Tokenizer Slope Calibration:**  
   Single-point calibration on a short (`390`-token) prompt initially gave `1.2385x` `cl100k_base` because fixed chat-template overhead dominates short prompts. Two-point marginal slope calibration (`479` API tokens at ~400 local vs. `7,898` API tokens at `7,945` local) yielded **`ratio = 0.9817`**, landing large targets within **0.2%–1.7%** of intended SubQ token counts (e.g., `3,500,000` target -> `3,524,901` actual).
2. **Defeating Prefix Caching on Cold Latency Runs:**  
   Cold scaling, RULER, and SSA stress prompts embed unique per-line `blake2b` hex tags seeded by run ID and size (`unique_salt`), ensuring `cached_tokens == 0` on every cold probe.
3. **Buffered Opaque Reasoning Artifacts in Streaming:**  
   On Chat Completions SSE streams, SubQ Savant streams visible `choices[0].delta.content` tokens incrementally, then delivers `choices[0].delta.reasoning` **at the end of the stream** as an encrypted/opaque payload (`"rt1.0..."`) in a single chunk. When a request hits `max_tokens` inside reasoning (producing `0` answer tokens), the entire response arrives in a single final flush (`total_s - ttft_any_s ~ 0.002s`), making naive `completion_tokens / (total_s - ttft_any_s)` spike above `900,000 tok/s`. `client.py` and `report.py` filter out single-chunk flushes (`< 0.05s` or `< 3` chunks) and report `tps_answer_only` and `tps_end_to_end`.

---

## 3. Subquadratic Scaling (SSA) & Cold TTFT Curve

Source: [results/throughput_scaling.json](../../results/throughput_scaling.json) (cold runs, `cached_tokens = 0`, `reasoning_effort = "low"`, `max_tokens = 2500`).

| Target Tokens | Actual `prompt_tokens` | `completion_tokens` (`reason` / `ans`) | `ttft_answer_s` | `total_s` | `tps_answer_only` | `tps_end_to_end` | Cost (USD) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `4,000` | `4,134` | `619` (`347` / `272`) | `4.08s` | `5.14s` | `258.8 tok/s` | `120.5 tok/s` | `$0.00072` |
| `32,000` | `31,879` | `909` (`574` / `335`) | `5.25s` | `6.54s` | `258.5 tok/s` | `138.9 tok/s` | `$0.00364` |
| `128,000` | `128,773` | `592` (`275` / `317`) | `5.36s` | `8.51s` | `100.8 tok/s` | `69.6 tok/s` | `$0.01317` |
| `512,000` | `510,670` | `395` (`28` / `367`) | `10.45s` | `22.51s` | `30.4 tok/s` | `17.5 tok/s` | `$0.05126` |
| `1,000,000` | `1,013,295` | `736` (`442` / `294`) | `28.18s` | `36.36s` | `35.9 tok/s` | `20.2 tok/s` | `$0.10170` |
| `2,000,000` | `2,033,234` | `787` (`414` / `373`) | `48.91s` | `65.66s` | `22.3 tok/s` | `12.0 tok/s` | `$0.20372` |
| `3,500,000` | `3,524,901` | `475` (`131` / `344`) | `65.71s` | `80.98s` | `22.5 tok/s` | `5.9 tok/s` | `$0.35273` |

- **Empirical Power-Law Fit:** Across `32K -> 3.52M` uncached points, $\text{TTFT}(N) \propto N^{0.805}$ ($R^2 = 0.967$). A `110x` increase in context (`31,879 -> 3,524,901`) increased TTFT by `12.5x` (`5.25s -> 65.71s`).
- **TTFT vs Marketing:** `28.18s` at `1M` (vs `~10.28s` claimed) and `65.71s` at `3.52M` (vs `<45s` at `4M` claimed), partly because internal reasoning executes before visible text begins streaming.
- **Output Speed (`386 tok/s` claim):** Dedicated burst essay generation (`task-216`, `max_tokens=8000`) measured **`247.9 tok/s`** answer streaming (`1,038` tokens, `389` chunks, `low`) and **`203.4 tok/s`** (`1,133` tokens, `407` chunks, `high`). Glossary bursts that hit `6000/6000` reasoning tokens generated at `290.3 tok/s` (`low`, `20.67s`) and `239.9 tok/s` (`high`, `25.02s`).

---

## 4. The 4M Context Ceiling vs. Free-Tier Rate Limits

Although documentation specifies `5,000,000` input TPM and `5,000,000` concurrent input tokens for `subq-savant-1.4`:
1. A standalone `3,850,000`-token probe after `4+` minutes of zero traffic returned `HTTP 429 (rate_limit_error): Input tokens per minute limit exceeded for model 'subq-savant-1.4'` with empty rate-limit headers (`{}`).
2. Both `boundary.near_4m` (`3,960,000`) and `boundary.over_4m` (`4,080,000`) in [throughput_scaling.json](../../results/throughput_scaling.json) likewise returned `HTTP 429`.
3. `3,500,000` (`3,447,263–3,541,263` actual tokens) succeeded across **9/9** independent calls (a standalone probe, `cold_scale_3500000`, and all 7 `3.5M` RULER tasks when paced at `65s / 3.4M`).

**Takeaway:** On the `$15` signup tier, the practical single-request limit is **~`3.5M` tokens**, not `4.0M`.

---

## 5. Sparse Attention (`SSA`) Stress Tests & Effort Pareto Frontier

### SSA Stress Suite ([results/ssa_stress.json](../../results/ssa_stress.json))
Tested 4 failure modes hypothesized for sparse routing at `128K` and `1M` (`reasoning_effort="high"`, `max_tokens=8000`):

| Task | `128K` Score (`prompt_tokens`, `total_s`) | `1M` Score (`prompt_tokens`, `total_s`) | Notes |
|---|---|---|---|
| **Absence Detection** (`3/20` omitted EPs) | **100%** (`128,226`, `4.71s`) | **100%** (`999,040`, `17.78s`) | `3/3` TP, `0` false positives |
| **Dense Global Counting** (`180` / `420` `ERR_503` lines) | **100%** (`131,113`, `16.72s`) | **100%** (`996,855`, `53.05s`) | Predicted exact `180` and `420` (`7,942` reasoning tok at `1M`!) |
| **Near-Duplicate Code** (`15` versions, `v11=0.082`) | **100%** (`128,373`, `7.49s`) | **100%** (`1,005,396`, `18.81s`) | Isolated `compute_fee_v11` (`0.082`) cleanly |
| **Last-Write-Wins** (`25` sequential overwrites) | **100%** (`129,181`, `4.79s`) | **100%** (`992,797`, `16.70s`) | Exact `#13` and final `#25` tokens |

### `reasoning_effort` Pareto Frontier ([results/effort_frontier.json](../../results/effort_frontier.json))
Running the same 3 tasks (`dense_global_counting` @ `250K`, `temporal_override` @ `250K`, and `swe_ttl_lru_eviction`) across `low`, `high`, and `max` (`max_tokens=16000`) exposed **when reasoning effort actually matters**:

| Task | `low` | `high` | `max` |
|---|---|---|---|
| **Dense Global Counting (`420` @ `248K` tok)** | **FAIL** (`pred=700`, `66.7%` err, `2,103` reason tok, `12.15s`, `$0.0259`) | **NEAR-MISS** (`pred=422`, `0.5%` err, `9,901` reason tok, `41.77s`, `$0.0298`) | **PASS** (`pred=420`, `0.0%` err, `7,193` reason tok, `32.78s`, `$0.0284`) |
| **Temporal Override (`247K` tok)** | **PASS** (`$85,000`, `133` reason tok, `7.50s`, `$0.0248`) | **PASS** (`$85,000`, `129` reason tok, `8.08s`, `$0.0232`) | **PASS** (`$85,000`, `181` reason tok, `7.14s`, `$0.0248`) |
| **SWE `ttl_lru_eviction` (`441` tok)** | **PASS** (`3,071` reason tok, `13.15s`, `$0.00175`) | **PASS** (`2,192` reason tok, `17.13s`, `$0.00129`) | **PASS** (`4,929` reason tok, `27.33s`, `$0.00268`) |

**Takeaway:** `low` effort is fast and sufficient for targeted retrieval, legal overrides, and small code fixes, **but fails severely (`66.7%` error) on dense global aggregation**, where `high`/`max` is mandatory. Also, because reasoning is baked into `max_tokens` (`1200` on `common_words_extraction` and `4000` on `ttl_lru_eviction` both truncated with empty `content` in initial smoke runs), callers should keep `max_tokens >= 8000` on analytical/coding prompts.

---

## 6. Long-Context Benchmarks: RULER, Synthetic Reasoning, LongBench-v2 & AA-LCR

### RULER Suite ([results/ruler.json](../../results/ruler.json))
**28/28 (100.0%)** across all 7 categories (`niah_single`, `niah_multikey`, `niah_multivalue`, `niah_multiquery`, `variable_tracking`, `common_words_extraction`, `qa_distractor`):
- `128K` (`126,597–128,995` tok): **7/7 (100.0%)**, TTFT `3.77s–9.34s`
- `512K` (`507,401–514,838` tok): **7/7 (100.0%)**, TTFT `9.51s–11.70s`
- `1.0M` (`982,315–1,004,673` tok): **7/7 (100.0%)**, TTFT `19.23s–25.24s` (`common_words_extraction`: `63.74s`)
- `3.5M` (`3,447,263–3,541,263` tok): **7/7 (100.0%)**, TTFT `62.89s–67.77s` (`common_words_extraction`: `89.73s`)

### Synthetic 1M Multi-Document Reasoning ([results/long_reasoning.json](../../results/long_reasoning.json))
**3/3 (100.0%)** at `986,863–1,018,533` tokens (`18.37s–21.21s`, `$0.3012`): passed temporal contract addendum override (`$85,000`), superseded-draft EBITDA reconciliation (`$70.0M`), and audit-vs-telemetry contradiction detection (`AUDIT-CLAIM-3`).

### Official Hugging Face `zai-org/LongBench-v2` (24-Item Balanced Sample) ([results/hf_longbench_v2.json](../../results/hf_longbench_v2.json))
Evaluated 8 `short`, 8 `medium`, and 8 `long` (up to `1,196,671` tokens) real multiple-choice questions (`reasoning_effort="high"`, `max_tokens=8000`, total `$0.49297`):
- **Overall:** **15/24 (62.5%)** (comparable to SubQ's published `68%` across all 503 tasks).
- **By Length:** `short` **4/8 (50.0%)**, `medium` **5/8 (62.5%)** (includes 1 reasoning-budget exhaustion at `8000/8000` on `670cf1c0bb02136c067d26e5`), `long` **6/8 (75.0%)**.
- **By Difficulty:** `easy` **8/8 (100.0%)**, `hard` **7/16 (43.8%)**.
- **By Domain:** `Code Repository Understanding` **2/2 (100.0%)** (at `670,640` & `1,196,671` tok), `Long In-context Learning` **3/3 (100.0%)**, `Long-dialogue History` **1/1 (100.0%)**, `Multi-Document QA` **4/8 (50.0%)**, `Single-Document QA` **5/10 (50.0%)**.

### Official Hugging Face `ArtificialAnalysis/AA-LCR` (40-Item Sample) ([results/hf_aalcr.json](../../results/hf_aalcr.json))
Evaluated 40 real open-ended questions grouped by `document_set_id` (`71K–112K` tokens/set, total `$0.14623` thanks to `2,373,888` cached tokens out of `3,454,315` input tokens = **68.7% cache rate**):
- **Automated Strict String Match:** `21/40 (52.5%)`.
- **Line-by-Line Excerpt Audit:**
  - `1` automated false positive (`q40`: predicted `"August 2024"` vs `"June 2024"`, matched `"2024"`), leaving `20` verified passes in the strict set.
  - `11` strict misses were **exact factual matches formatted differently** (e.g., `$5,597,456` vs `5597456` on `q6`, `$2,537,553` vs `2537553` on `q8`, `$91,366` vs `91366` on `q9`, `1H24` vs `H1 2024` on `q38`, markdown/commas on `q1, q2, q11, q12, q13, q31, q36`).
  - `5` strict misses were truncated at the 220-char excerpt or omitted a conversational `"Yes"`/`"peak share"` detail (`q18, q25, q30, q32, q37`).
  - `4` were clear factual errors (`q5` wrong paper citation, `q22` `-$4,000` vs `5000`, `q26` `6.3x` vs `6.2`/`6.4`, `q40` `August 2024` vs `June 2024`).
  - Effective factual accuracy is **`31/40 (77.5%)` confirmed** (and up to `~36/40` depending on the 5 truncated/partial items), closely aligning with SubQ's published **`84.5%`** LLM-judged AA-LCR figure.

---

## 7. Production Engineering: 1M Padded SWE, Multi-Turn Agents & Concurrency

### 1M-Padded "Lost-in-the-Codebase" SWE & Long Features ([results/padded_swe_1m.json](../../results/padded_swe_1m.json))
Burying each buggy multi-file Python repository inside **`~1.14M` tokens** (`1,137,541–1,137,873` tokens) of distractor Python service modules in a single request (`reasoning_effort="high"`, `max_tokens=8000`):
- `ledger_idempotency_rounding`: **PASS** (`28.85s`, `987` reason tok, `$0.1146`)
- `dag_scheduler_cycle_priority`: **PASS** (`31.54s`, `1,991` reason tok, `$0.1149`)
- `ttl_lru_eviction`: **PASS** (`66.32s`, `4,152` reason tok, `$0.1160`)
- **`1M` Strict `json_schema` (`1,002,423` tok):** **PASS** (exact schema + values extracted)
- **`1M` Tool Calling (`1,002,710` tok):** **PASS** (`lookup_inventory(sku="SKU-772", warehouse="EAST-4")`)

### 6-Turn Agentic Loop at `409K` Tokens ([results/agent_loop.json](../../results/agent_loop.json))
Comparing stateless `/v1/chat/completions` vs stateful `/v1/responses` (`previous_response_id`) across 6 turns over a shared `409,147`-token corpus:
- **Accuracy:** **6/6 (100%)** on both endpoints, including Turn 6 recalling all 5 earlier facts.
- **Prefix Caching Economics:** On Chat Completions, Turn 1 paid full cold cost (`$0.04093`, `14.75s`), while Turns 2–6 achieved **`99.97%–99.99%` cache hits** (`409,088–409,216` cached tokens), dropping per-turn cost **10x** to **`$0.00411–$0.00415`** and TTFT to **`5.58s–7.52s`**.
- **Responses API Billing Behavior:** On `/v1/responses`, `previous_response_id` turns still reported `409,202–409,373` `prompt_tokens` (served from prefix cache at `99.96%–99.99%` hit rate, `$0.00411–$0.00416/turn`, `4.68s–8.33s/turn`).

### Concurrency Sweep ([results/concurrency.json](../../results/concurrency.json))
Parallel `40K`-token requests (`reasoning_effort="low"`):
- `concurrency = 1`: `1/1` OK, `mean_ttft = 2.11s`, `wall_s = 2.13s`
- `concurrency = 4`: `4/4` OK, `mean_ttft = 2.94s`, `max_ttft = 3.47s`, `wall_s = 3.47s`
- `concurrency = 8`: **`8/8` OK (`0` errors)**, `mean_ttft = 2.38s`, `max_ttft = 2.91s`, `wall_s = 2.99s`

---

## 8. Official Containerized `datacurve/deep-swe` Benchmark (on a Linux Docker host)

Using Docker (`29.1.3`) + Pier (`datacurve-pier`) + `mini-swe-agent` (`model_class=litellm`, `temperature=1.0`, `reasoning_effort=high`, `max_tokens=8000`) inside isolated sandboxes on a Linux Docker host, we ran the official `datacurve-ai/deep-swe` benchmark against `subq-savant-1.4`:

1. **Smoke Calibration (`smoke-1`, `step_limit=40`):** On `obsidian-linter-scoped-ignore-ma`, Savant hit `LimitsExceeded` at step 40 before committing (`0/33` F2P, `1133/1133` P2P, `1,879,509` prompt tokens, `95.5%` cached, `$0.0426`).
2. **12-Task Deterministic Sample (`deepswe-12`, `--n-tasks 12 --sample-seed 0`, `step_limit=120`, `--n-concurrent 2`, 2h 17m runtime) — [results/deepswe_12.json](../../results/deepswe_12.json):**
   - **Overall Pass Rate:** **7/12 (58.3%)** binary pass (`0` infrastructure/agent errors; all `12/12` ended `Submitted`).
   - **Test Granularity:** **`97.19%` mean F2P** across the 12 suites and **`100.0%` P2P (`8,678 / 8,678` regression tests passed, 0 regressions)**.
   - **Token & Cache Economics:** `62,590,903` total prompt tokens, **`61,177,088` cached (`97.74%` cache hit!)**, `532,895` output tokens (`336,820` reasoning tokens) -> **`$1.0196` total (`$0.0850` average per full multi-turn repository task)**.

| Task (`--sample-seed 0`) | Calls | F2P | P2P | Peak Ctx | Prompt Tok (`Cached %`) | Output Tok (`Reason`) | Cost | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `anko-typed-variable-bindings` | `47` | `9/9` | `94/94` | `94,157` | `3,099,289` (`96.9%`) | `24,855` (`14,037`) | `$0.0522` | **PASS** |
| `arktype-json-schema-refs-depende` | `115` | `25/25` | `1679/1679` | `171,450` | `12,517,343` (`98.6%`) | `58,564` (`33,300`) | `$0.1706` | **PASS** |
| `dasel-html-document-format` | `51` | `144/146` | `1012/1012` | `76,853` | `2,341,356` (`96.6%`) | `41,384` (`26,130`) | `$0.0513` | FAIL (`0.998` partial) |
| `drizzle-orm-window-function-buil` | `67` | `130/130` | `566/566` | `84,309` | `3,678,053` (`97.6%`) | `26,994` (`14,169`) | `$0.0582` | **PASS** |
| `fastapi-implicit-head-options` | `64` | `41/43` | `3134/3134` | `109,626` | `4,129,281` (`97.3%`) | `52,284` (`36,601`) | `$0.0776` | FAIL (`0.999` partial) |
| `koota-pair-relation-tracking` | `102` | `37/38` | `172/172` | `207,624` | `11,711,524` (`98.2%`) | `77,673` (`49,160`) | `$0.1752` | FAIL (`0.995` partial) |
| `koota-query-predicates` | `78` | `43/43` | `172/172` | `167,475` | `7,021,594` (`97.6%`) | `53,714` (`35,368`) | `$0.1126` | **PASS** |
| `obsidian-linter-scoped-ignore-ma` | `44` | `33/33` | `1133/1133` | `97,572` | `2,539,656` (`96.1%`) | `35,208` (`25,845`) | `$0.0519` | **PASS** |
| `pebble-durability-wait-apis` | `107` | `56/59` | `44/44` | `126,838` | `8,971,617` (`98.5%`) | `54,440` (`35,460`) | `$0.1290` | FAIL (`0.971` partial) |
| `termenv-preserve-ansi-resets` | `34` | `28/35` | `87/87` | `63,360` | `1,174,080` (`94.4%`) | `41,678` (`31,228`) | `$0.0385` | FAIL (`0.943` partial) |
| `true-myth-iterable-collection-co` | `44` | `96/96` | `561/561` | `81,372` | `1,950,239` (`95.7%`) | `29,212` (`16,094`) | `$0.0417` | **PASS** |
| `vitest-duration-sharding` | `74` | `56/56` | `24/24` | `84,091` | `3,456,871` (`97.4%`) | `36,889` (`19,428`) | `$0.0610` | **PASS** |

*Note:* Even all 5 non-passing trials achieved `>= 80%` F2P (`144/146`, `41/43`, `37/38`, `56/59`, `28/35`) with zero regressions (`100%` P2P), and the `58.3%` pass rate on a `12`-task `pass@1` sample aligns well with SubQ's published `66.4%` (`avg@4` across 113 tasks).

---

## 9. Spend & Token Accounting Breakdown

Aggregated across all `216` requests in [results/ledger.jsonl](../../results/ledger.jsonl) (`$0.10/1M` uncached input, `$0.01/1M` cached input, `$0.50/1M` output including reasoning):

| Suite | Requests | Prompt Tokens | Cached Tokens | Output Tokens (`Reasoning`) | Cost (USD) |
|---|---:|---:|---:|---:|---:|
| `conformance` | `15` | `11,837` | `1,152` | `862` (`547`) | `$0.00151` |
| `coding_swe` | `6` | `3,552` | `1,664` | `16,850` (`14,483`) | `$0.00863` |
| `concurrency` | `13` | `521,123` | `0` | `474` (`383`) | `$0.05235` |
| `agent_loop` | `12` | `4,910,854` | `4,500,608` | `483` (`349`) | `$0.08627` |
| `hf_aalcr` | `40` | `3,454,315` | `2,373,888` | `28,905` (`26,620`) | `$0.14623` |
| `effort_frontier` | `9` | `1,487,229` | `17,280` | `30,963` (`29,832`) | `$0.16265` |
| `long_reasoning` | `6` | `3,431,830` | `0` | `1,131` (`874`) | `$0.34375` |
| `ssa_stress` | `8` | `4,510,981` | `0` | `13,253` (`13,080`) | `$0.45772` |
| `hf_longbench_v2` | `24` | `4,771,997` | `0` | `31,541` (`29,836`) | `$0.49297` |
| `padded_swe` | `5` | `5,418,209` | `256` | `8,532` (`7,259`) | `$0.54606` |
| `throughput` | `22` | `12,781,860` | `99,456` | `24,430` (`18,784`) | `$1.28145` |
| `ruler` | `56` | `36,778,227` | `0` | `18,862` (`18,284`) | `$3.68725` |
| `deepswe-12` (containerized on a Linux Docker host) | `12 trials` (`827` calls) | `62,590,903` | `61,177,088` | `532,895` (`336,820`) | `$1.01960` |
| `deepswe-smoke-1` (`step_limit=40`) | `1 trial` (`40` calls) | `1,879,509` | `1,794,304` | `32,206` (`22,941`) | `$0.04260` |
| **Combined Tracked Total** | **`1,083` API calls** (`216` local + `867` DeepSWE) | **`142,552,426`** | **`69,965,696`** | **`741,387` (`520,092`)** | **`$8.32906`** |

Note: Excluding `deepswe-12` (`97.7%` cached multi-turn agent calls), **`90.9%` of local output tokens (`160,331 / 176,286`)** and **`63.2%` of DeepSWE output tokens (`336,820 / 532,895`)** were reasoning tokens billed at `$0.50/1M`. Across multi-turn agent loops (`agent_loop`, `deepswe-12`), automatic prefix caching kept effective input costs near `$0.01/1M` (`~90%` savings).

---

## 10. Scope Limitations

- **DeepSWE Sample Size:** Ran `12/113` deterministic tasks (`--sample-seed 0`, `pass@1`) on a Linux Docker host rather than all `113 x 4` (`avg@4`) runs due to the `$15` free credit cap and server runtime (~2.3 hours for 12 tasks at `n-concurrent=2`).
- **True 4.0M Context Prompts:** Blocked on the `$15` free-tier key by the `429` TPM limit above `~3.52M` tokens.
- **External Dataset Sampling:** `LongBench-v2` (`24/503` items, contexts capped `<= 1.5M`) and `AA-LCR` (`40/100` items) are representative subsets rather than full-dataset evaluations with an external LLM judge.
