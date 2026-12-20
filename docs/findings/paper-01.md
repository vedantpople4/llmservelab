# WAAS across workloads: the `paper_01` matrix

This records the Phase 7 matrix that the paper's figures come from. It compares WAAS, gateway
FIFO and no gateway across four workloads, three loads and two seeds, plus two windows of the
Azure conversation trace. The platform is the one ADR-0013 describes: the M5 MacBook Air with
vllm-metal 0.31.0 and Qwen2.5-7B-Instruct-AWQ, on the threshold server
(`--long-prefill-token-threshold 256`, `--gpu-memory-utilization 0.5`, 52,784 KV tokens).

The numbers come from `llmserve report` (section "Paper figures") and `llmserve.analysis.paper`
over the suites `paper-01` and `paper-01-trace`. TTFT is P95 over the measured requests of a
run, and over both seeds where a figure pools them.

## Short answer

WAAS does not measurably beat FIFO on the interactive tail in any workload. Where a seed's WAAS
and FIFO runs ran at matched GPU clocks (within 15 MHz), WAAS's interactive P95 is within ±6% of
FIFO's, every 95% CI crosses zero, and throughput is identical. Only 5 of the 12 (workload, ρ)
cells have matched clocks in both seeds, and none of the mixed-bursty cells do. Every cell whose
CI clears zero, in either direction, is one where the clocks differ by 61 to 146 MHz.

H5 stays inconclusive. This matrix adds no evidence for it and reports the result as measured.

## The matrix

| Workload | Classes (interactive / long context / generation heavy) | Capacity (req/s) | Arrivals |
|---|---|---|---|
| interactive | 1.0 / 0 / 0 | 0.4 | Poisson |
| lch (long-context heavy) | 0.35 / 0.50 / 0.15 | 0.1 | Poisson |
| gh (generation heavy) | 0.35 / 0.15 / 0.50 | 0.1 | Poisson |
| mixb (mixed bursty) | 0.60 / 0.25 / 0.15 | 0.15 | 4 cycles of 240 s at 0.5× the mean rate and 60 s at 3× |

Each workload runs at ρ 0.5, 0.85 and 1.2 of its measured capacity, for 1200 s, under three
setups: gateway FIFO, gateway WAAS (cost_weight 2, max_bypass 32) and no gateway. The gateway's
in-flight cap is 32. A (seed, workload, ρ) block runs its three setups back to back, in an
order that alternates between blocks. The trace replays the steadiest and burstiest
150-request windows of the Azure 2023 conversation trace at ρ 0.85 of its 0.1 req/s capacity,
for 1800 s, at seed 2000.

The run took 17 to 20 December 2026. All 78 points are reportable. Two points were rerun after
the thermal-drift check rejected them.

## Headline: WAAS against FIFO

Interactive P95 TTFT, pooled over both seeds. The change is WAAS minus FIFO as a percent of
FIFO, with its bootstrap 95% CI. The clock gap is the larger of the two seeds' |WAAS − FIFO|
GPU clock.

| Workload | ρ | FIFO (s) | WAAS (s) | Change | 95% CI | Throughput ratio | Clock gap (MHz) |
|---|---|---|---|---|---|---|---|
| interactive | 0.5 | 1.83 | 1.91 | +4% | −17% to +22% | 1.00 | 34 |
| interactive | 0.85 | 2.40 | 2.38 | −1% | −10% to +9% | 1.00 | 6 |
| interactive | 1.2 | 3.03 | 3.02 | −1% | −10% to +7% | 1.00 | 19 |
| lch | 0.5 | 2.63 | 2.47 | −6% | −72% to +69% | 1.00 | 3 |
| lch | 0.85 | 4.10 | 4.35 | +6% | −51% to +56% | 1.00 | 9 |
| lch | 1.2 | 70.91 | 13.04 | −82% | −158% to −7% | 1.10 | 89 |
| gh | 0.5 | 2.11 | 3.65 | +73% | −39% to +133% | 1.00 | 93 |
| gh | 0.85 | 3.20 | 3.20 | +0% | −38% to +32% | 1.00 | 8 |
| gh | 1.2 | 3.82 | 3.84 | +1% | −57% to +70% | 1.00 | 3 |
| mixb | 0.5 | 4.24 | 3.98 | −6% | −26% to +32% | 0.99 | 61 |
| mixb | 0.85 | 12.16 | 52.82 | +334% | +52% to +695% | 0.91 | 61 |
| mixb | 1.2 | 197.85 | 120.12 | −39% | −49% to −34% | 1.21 | 146 |

Matched cells: interactive at ρ 0.85, lch at ρ 0.5 and 0.85, gh at ρ 0.85 and 1.2.

The three cells with a CI clear of zero all trace to one seed whose FIFO or WAAS run ran slow:

- **lch at ρ 1.2.** Seed 2001's FIFO run ran at 981 MHz against 1071 for WAAS, and its
  interactive P95 reached 117 s against 10 s. The matched seed (about 1140 MHz each) has FIFO at
  11.8 s and WAAS at 13.1 s.
- **mixb at ρ 0.85.** Seed 2000's WAAS run ran at 924 MHz against 986 for FIFO, generated 18%
  fewer tokens per second, and reached 94 s against 22 s. The near-matched seed (893 against
  905 MHz) has WAAS at 10.1 s and FIFO at 10.7 s.
- **mixb at ρ 1.2.** Seed 2000's FIFO run ran at 848 MHz against 994 for WAAS. In seed 2001
  (895 against 923 MHz) WAAS has 127 s against FIFO's 205 s, but see the next section.

## Overload moves the tail onto generation-heavy requests

Bursty overload (mixb at ρ 1.2, seed 2001, clocks within 32 MHz) repeats what the
`overload-mixed` suite showed. WAAS shortens the interactive tail by making generation-heavy
requests wait.

| Setup | GPU MHz | Interactive P95 (s) | Generation-heavy P95 (s) | Long-context P95 (s) | Gen tok/s |
|---|---|---|---|---|---|
| FIFO | 895 | 204.5 | 187.5 | 239.6 | 18.2 |
| WAAS | 923 | 126.8 | 314.7 | 188.5 | 19.5 |
| No gateway | 891 | 86.5 | 67.5 | 184.2 | 20.1 |

No gateway beats both gateway orderings on every class here, at the lowest clock of the three.

## No gateway against gateway FIFO

Below capacity the three setups are indistinguishable at matched clocks. In the interactive,
lch and gh workloads, interactive P95 is within 0.5 s across setups in every block where the
clocks match. Overload is where they part:

- **lch at ρ 1.2, seed 2000** (clocks within 6 MHz). No gateway has an interactive P95 of
  24.9 s against 11.8 s for FIFO and 13.1 s for WAAS. Here the gateway's cap helps.
- **mixb at ρ 1.2, seed 2001.** No gateway is best on every class (table above).

## Trace replay

Azure conversation trace at ρ 0.85, seed 2000, P95 TTFT per class:

| Window | Setup | GPU MHz | Interactive (s) | Generation heavy (s) | Long context (s) | Gen tok/s |
|---|---|---|---|---|---|---|
| bursty | FIFO | 712 | 2.6 | 9.8 | 18.0 | 13.3 |
| bursty | WAAS | 704 | 2.7 | 10.0 | 18.4 | 13.2 |
| bursty | No gateway | 758 | 5.3 | 16.3 | 30.0 | 10.1 |
| steady | FIFO | 881 | 8.4 | 8.8 | 15.7 | 23.7 |
| steady | WAAS | 862 | 8.1 | 10.5 | 16.9 | 23.7 |
| steady | No gateway | 885 | 9.1 | 8.3 | 16.3 | 23.4 |

WAAS and FIFO are within 0.3 s on the interactive tail in both windows. In the bursty window
the gateway, either ordering, cuts every class's tail by 40% to 50% against no gateway and keeps 30% more
throughput, even though the no-gateway run had the faster clock. This is one seed, so it is a
lead, not a result.

## The GPU clock confound

Sustained GPU clock across this run ranged from 649 to 1237 MHz, wider than the 830 to 1170 MHz
seen in earlier phases. Within a back-to-back block it usually stays within 15 MHz, but 7 of 12
headline cells have at least one seed where it does not. At ρ 1.2 a 90 MHz drop is enough to
turn a 12 s interactive tail into a 117 s one. The headline figure draws those cells hollow.
Runs that the thermal-drift probe passed can still differ this much, because the probe compares
TPOT before and after a run, not between runs.

## What would settle it

A firmer mixed-bursty answer needs blocks whose three setups run at matched clocks. That means
rerunning a block until they do, at about 40 minutes a point, or pinning the clock, which macOS
doesn't allow on this machine. Below capacity no further runs are needed. The three setups
already agree there.
