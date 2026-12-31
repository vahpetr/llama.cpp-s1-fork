# RAD1 performance on Radeon 8060S

At a million tokens, **Qwen3.8 Flash-Next** took **350 ms** to start a reply
after a simulated tool result and **385 ms** after an edit. Growing the same
conversation from 768 Ki to 1 Mi took **288 seconds**. The difference is
how much of the prompt the engine could reuse.

These measurements cover the optional [direct Radiance engine](../../vendor/radiance/IMPORT.md)
on one AMD Ryzen AI Max+ 395 with Radeon 8060S (gfx1151), 128 GB LPDDR5x,
108 GiB GTT and NVMe storage, 30–31 December 2026. They used local builds
outside Docker, one device and one request at a time. They exclude HTTP,
queueing between users, model startup and time spent in external tools.
The normal GGUF build and GGML kernels have separate performance profiles.

* **TTFT** runs from receipt of the complete serialized request to the first
  predicted ID. A reasoning marker counts even when a client hides it.
* **PP** divides uncached input tokens by the time from admission to the
  first ID. **TG** measures decode from the first to last ID over one fewer
  interval than the output length. Both rates are in tokens per second.
* **Engine time** adds decode time to TTFT. **Peak GTT** is sampled
  system-wide during the process, including load, in MiB of shared memory.

## Short coding requests

Each cell compares **original → port**. The original uses Radiance 2.14.0
(`9de96b5faed138c869a36611e8f269d229454c4c`) behind the same driver.
The port includes the fork's IQR correction and the settings below.
The [model profiles](KNOBS.md#rad1-model-profiles) supplied Mistral and Muse.
The [targeted profiles](KNOBS.md#rad1-targeted-profiles) supplied both Qwens.

A asks for a Python program to compute weather station statistics. B asks
for a streaming calculation of the three longest outages. The harness
rendered each model's template offline and adjusted the data to **1,487
input IDs**. Each full request used `/v1/completions` in process, temperature
zero, seed 42, and forced 64 predictions with EOS ignored (63 TG intervals).
This tests throughput on short prefixes of answers. It does not grade code.

For each case and build, the table gives separate medians of **three fresh
and three return requests** after one warm-up round. The harness cleared
the prefix cache for fresh requests. It cleared it again, primed 1,024 IDs
with one prediction, then resubmitted the full prompt. Return requests
reused 1,024 IDs and processed 463, except Muse, which reused 1,008 and
processed 479. Peak GTT applies to both cases in the same process. The
configured 1,048,576 positions indicate capacity only. The ranges in the
[overview](../../README.md) span the two port medians.

| Model | Case | Fresh TTFT ms | Fresh PP | Fresh TG | Return TTFT ms | Peak GTT MiB |
|---|---|---:|---:|---:|---:|---:|
| Mistral 5 Nano | A | 1,045.5 → 1,019.9 | 1,426.4 → 1,458.2 | 55.93 → 55.83 | 426.3 → 423.7 | 59,182 → 59,184 |
| Mistral 5 Nano | B | 1,052.2 → 1,030.6 | 1,417.3 → 1,443.1 | 55.68 → 55.68 | 424.4 → 424.3 | 59,182 → 59,184 |
| Qwen3.8 Flash-Next | A | 1,089.2 → 1,082.9 | 1,366.6 → 1,374.2 | 69.34 → 73.86 | 455.2 → 449.2 | 80,064 → 80,064 |
| Qwen3.8 Flash-Next | B | 1,083.6 → 1,081.9 | 1,373.8 → 1,375.4 | 84.41 → 90.86 | 449.9 → 449.5 | 80,064 → 80,064 |
| Qwen4 35B A3B | A | 525.1 → 523.9 | 2,836.0 → 2,842.2 | 104.80 → 101.03 | 213.0 → 213.6 | 45,515 → 45,515 |
| Qwen4 35B A3B | B | 525.6 → 523.6 | 2,833.0 → 2,843.5 | 94.72 → 105.53 | 212.3 → 212.4 | 45,515 → 45,515 |
| Muse Glimmer 1.5 | A | 2,432.3 → 2,424.8 | 615.4 → 617.2 | 63.15 → 63.13 | 878.5 → 879.2 | 24,477 → 24,477 |
| Muse Glimmer 1.5 | B | 2,428.5 → 2,427.0 | 616.2 → 616.6 | 45.25 → 45.20 | 879.1 → 878.3 | 24,477 → 24,477 |

To compare elapsed time, we added fresh and return engine time within each
round, excluding the prime, then took the median. Differences near the
usual ±1.5% variation are inconclusive. The short runs had no reverse-order
repeat. Clocks and the OS page cache were uncontrolled.

* **Mistral** used FP8 KV, low reasoning and two MTP proposals. The original
  loaded two draft positions. The port loaded three and capped the measured
  arm at two. Output IDs matched. All 64 predictions stayed inside an
  unclosed `[THINK]` block. Combined time fell 0.71% on A and 0.50% on B.
* **Flash-Next** used i8 KV. The port enabled Radiance's confidence-based
  depth with a fixed window of five in place of fixed depth five. Combined
  time fell **3.67% on A and 3.51% on B**, mostly during decode. Across
  12 timed full requests it accepted 564 of 744 drafts versus 576 of 930
  with fixed depth. All 24 output arrays and cache counts matched, including
  primes and warm-ups. A fixed-depth port control was within 0.36% of the
  original on combined time.
* **Qwen4** used i8 KV, two slots, MTP2 and a disk-mapped n-gram table.
  The port took 2.18% longer on A. On B its output diverged at zero-based
  index 17, so B compares different continuations. The port's automatic
  placement produced identical IDs to the disk variant but used 65,047 MiB
  peak GTT. Disk saved 19,532 MiB with no clear timing difference.
* **Muse** used i8 KV and DFlash2 with 15 proposals. Both builds agreed on
  output IDs for each request. On B, fresh and return outputs diverged at
  index 19 in both builds. Combined time changed by at most 0.10%.

## Disk-backed experts

These are **single requests** after startup with an 8,192-token capacity,
no prefix reuse and a short geography prompt. Input and output lengths are
token counts. Three decode intervals for DeepSeek and eleven for Hy give
very little evidence about sustained performance.

| Model and configuration | Input → output | TTFT ms | PP | TG | Peak GTT MiB |
|---|---:|---:|---:|---:|---:|
| DeepSeek V4.1 Flash · 0605 | 22 → 4 | 46,174.9 | 0.48 | 5.87 | 68,308 |
| DeepSeek V4.1 Flash · 0606 | 22 → 4 | 4,863.1 | 4.52 | 5.86 | 68,802 |
| Hy4.1 Flash T2 · autoregressive | 42 → 12 | 11,597.8 | 3.62 | 4.94 | 67,426 |
| Hy4.1 Flash T2 · DFly2.1 | 42 → 12 | 10,880.9 | 3.86 | 6.35 | 68,437 |

DeepSeek used the gfx1151 plugin in both runs and no drafter. Both returned
the same four IDs for `Moscow, Russia`. First-pass routing in 0606 reduced
logical SSD staging from 81.335 to 6.606 GiB. Weight placement also changed,
and 0606 ran second. Logical traffic can hit the OS page cache. The time
difference cannot be assigned solely to the routing change.

Both Hy runs used the fork's T2 profile. DFly2.1 proposed up to three
tokens per step, accepted 7 of 12 and produced the same 12 IDs as the
autoregressive control. Both stopped at the length limit mid-response.
DFly ran second and peak GTT rose 1,011 MiB.

## A growing Flash-Next session

Each profile ran **one continuous sequence** of 12 requests. A synthetic
repository grew in four steps, each leaving 1,024 positions for replies
and follow-ups. The model retrieved three six-digit revisions near the
start, middle and end. A simulated tool result changed the middle revision.
An edit changed the first and required preserving the middle update.
The driver appended actual replies. No external tool or editor ran.

All triples below read **Original / 0623 / 0624**. Original used the
original library with fixed depth five. 0623 used the fork library with
confidence-based depth capped at five. [0624](KNOBS.md#rad1-numeric-prompts)
kept the 0623 plugins and policy and changed CPU handling of numeric
`/v1/completions` prompts. It reads flat integer arrays of at least 256
values directly and skips unused prompt detokenization when `echo` is off.
Run order was 0623, Original, 0624.

All profiles matched on full input hashes, cached and replayed lengths,
output IDs and stop reasons. Each scored **12/12 answers and 36/36 fields**.
Each reply contained 21 IDs including natural end of generation, giving
20 decode intervals. Peak GTT was 80,064 MiB on all three. The largest
input reached 1,047,721 IDs and the reply brought it to 1,047,742.
This is one deterministic retrieval test. It gives no coding-quality
estimate or evidence for the other five models at these lengths.

Only the first step starts empty. The later PP rates count the incremental
work. Growth TTFT is in **seconds**.

| Target | Actual input | Cached | Uncached | TTFT s | PP | TG |
|---|---:|---:|---:|---:|---:|---:|
| 256 Ki | 261,120 | 0 | 261,120 | 210.231 / 210.777 / 210.224 | 1,242.16 / 1,238.94 / 1,242.14 | 87.58 / 87.90 / 87.69 |
| 512 Ki | 523,264 | 261,248 | 262,016 | 237.343 / 237.823 / 237.550 | 1,104.12 / 1,101.90 / 1,103.07 | 70.48 / 70.27 / 70.22 |
| 768 Ki | 785,408 | 523,392 | 262,016 | 262.186 / 262.735 / 262.132 | 999.58 / 997.49 / 999.66 | 63.06 / 63.77 / 63.77 |
| 1 Mi | 1,047,552 | 785,536 | 262,016 | 288.289 / 288.946 / 288.224 | 909.12 / 907.05 / 909.19 | 57.21 / 57.14 / 57.29 |

Each call sent the full token array. The engine reused the cached prefix
and processed new IDs plus any tail replayed from the last cache boundary.
The eight follow-ups together processed 512 new and 251 replayed IDs.
Call time includes serialization and response handling in the driver,
excluding fixture generation. Times below are in **milliseconds**.

| Target | Turn | Cached | New + replayed | TTFT ms | PP | TG |
|---|---|---:|---:|---:|---:|---:|
| 256 Ki | Tool | 261,120 | 65 + 21 | 271.73 / 272.56 / 261.43 | 343.74 / 344.35 / 343.47 | 83.33 / 82.74 / 82.87 |
| 256 Ki | Edit | 261,184 | 65 + 43 | 299.40 / 301.24 / 287.89 | 388.47 / 386.86 / 389.18 | 82.27 / 81.97 / 81.96 |
| 512 Ki | Tool | 523,264 | 63 + 21 | 313.41 / 312.67 / 290.91 | 311.95 / 313.07 / 312.20 | 67.46 / 67.43 / 67.50 |
| 512 Ki | Edit | 523,328 | 64 + 41 | 343.98 / 343.38 / 319.85 | 349.39 / 349.12 / 351.65 | 67.67 / 67.55 / 67.71 |
| 768 Ki | Tool | 785,408 | 64 + 21 | 353.75 / 353.75 / 322.23 | 294.83 / 293.28 / 294.68 | 60.45 / 60.25 / 60.26 |
| 768 Ki | Edit | 785,472 | 64 + 42 | 384.82 / 386.05 / 355.10 | 330.26 / 330.40 / 329.91 | 60.84 / 60.50 / 60.55 |
| 1 Mi | Tool | 1,047,552 | 63 + 21 | 390.27 / 393.76 / 349.90 | 277.00 / 277.01 / 276.87 | 54.79 / 54.93 / 55.11 |
| 1 Mi | Edit | 1,047,616 | 64 + 41 | 422.82 / 429.58 / 385.01 | 311.13 / 309.46 / 309.86 | 55.26 / 55.03 / 55.09 |

| Follow-ups | Engine ms | Call ms |
|---|---:|---:|
| 256 Ki tool | 511.74 / 514.28 / 502.78 | 526.01 / 529.12 / 515.32 |
| 256 Ki edit | 542.49 / 545.23 / 531.92 | 555.30 / 558.04 / 545.40 |
| 512 Ki tool | 609.87 / 609.29 / 587.21 | 635.90 / 635.16 / 614.80 |
| 512 Ki edit | 639.54 / 639.44 / 615.22 | 666.09 / 664.95 / 639.93 |
| 768 Ki tool | 684.61 / 685.69 / 654.12 | 721.99 / 724.13 / 692.11 |
| 768 Ki edit | 713.57 / 716.64 / 685.39 | 749.97 / 753.65 / 722.89 |
| 1 Mi tool | 755.31 / 757.83 / 712.81 | 851.46 / 855.25 / 810.36 |
| 1 Mi edit | 784.77 / 793.04 / 748.03 | 880.72 / 888.40 / 841.01 |

Summed follow-up TTFT was 2,780.18 / 2,792.99 / 2,572.34 ms. **0624 saved
7.48% versus Original and 7.90% versus 0623**. Of the 220.65 ms saved
against 0623, 217.02 ms came before admission (TTFT minus prompt time).
Summed engine time was 5,241.91 / 5,261.43 / 5,037.48 ms and summed call
time was 5,587.46 / 5,608.70 / 5,381.83 ms. The call time reductions were
3.68% and 4.04%, respectively. This applies to numeric prompts only.

Including growth, total engine time was 1,004.470 / 1,006.718 / 1,004.342 s.
Growth PP fell below 1,000 tokens/s at 768 Ki on all profiles. Tool-turn TG
on 0624 fell from 82.87 to 55.11 as history grew. Original accepted 192 of
240 verified drafts and both confidence runs accepted 192 of 239. Only one
draft step shortened. These predictable answers gave adaptive depth little
opportunity to save work.

## Mistral tool calls

A separate experiment used Mistral 5 Nano with low reasoning, MTP2 and
the in-process `/v1/chat/completions` handler. It compared the usual external
checkpoint with an [experimental aligned checkpoint](KNOBS.md#rad1-mistral-aligned-checkpoint)
inside prefill. Each episode included a tool call, an answer using its
fixed result and a follow-up. Inventory, weather and routing each ran
twice per mode in adjacent pairs, for **six episodes per mode and 36
requests**. The largest input had 1,567 tokens.

Both modes solved 6/6 episodes. Here TTFT includes chat template rendering
and tokenization. The first ID was `[THINK]`. Time to visible output was
not measured. Paired savings are the median of within-pair differences.
The combined row sums both turns within each episode before computing
medians.

| Turn | Usual TTFT ms | Aligned TTFT ms | Paired saving ms | Pairs faster |
|---|---:|---:|---:|---:|
| Call | 1,029.61 | 1,026.51 | 3.13 | 3/6 |
| Answer | 245.96 | 210.58 | 32.40 | 6/6 |
| Follow-up | 176.96 | 199.80 | 2.90 | 4/6 |
| Answer + follow-up | 429.77 | 407.22 | 34.91 | 4/6 |

The first usual call included grammar compilation. Across just the two
later turns, alignment reduced summed TTFT by 5.44% and engine time by
2.80%. TG was 62.35 versus 62.48 tokens/s. The two inventory follow-ups
lost time because the next tail left no room for an aligned cut. Across
all follow-ups the aligned mode replayed more tokens and summed TTFT rose
from 1,098.44 to 1,150.28 ms. Other numeric continuation tests changed
generated IDs. Keep this option experimental.

## Weights and reproduction

Match the exact [checkpoint names and SHA-256 values](../../deploy/rad1/MODELS.sha256).
These are the Uncensored RAD1 files. The [weight sources](../../deploy/radiance/README.md#pick-a-profile)
and [Hy T2 revision](../../deploy/radiance/experimental/README.md#inputs)
identify the author snapshots. Mistral is identified here by file hash.

| Model | File variant | Revision or SHA-256 prefix |
|---|---|---|
| Mistral 5 Nano | IQ8R RTN | SHA-256 `256aa40b5619` |
| Qwen3.8 Flash-Next | IQR V4 | `f2a1cd87884d` |
| Qwen4 35B A3B | IQ4R V4 | `7b6df038e824` |
| Muse Glimmer 1.5 30B | IQ4R | `df0b82767aca` |
| DeepSeek V4.1 Flash | 1214 | `cf9e2fdfe3ea` |
| Hy4.1 Flash | T2 | `dbebfaa14bb7` |

Follow the [build guide](../../vendor/radiance-models/README.md#build-and-verify)
and the [profile guide](../../deploy/rad1/README.md). The direct driver
accepts local ID sequences. For comparisons, hold token IDs, cache state,
draft policy and generation limits fixed and compare actual replies before
interpreting throughput. The checkout supplies the engine and profiles.
The instrumented session drivers, exact workloads and raw traces used for
these tables are outside the distribution. A new run can test the same
mechanisms with your own inputs.
