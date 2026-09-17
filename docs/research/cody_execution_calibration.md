# Cody execution calibration — September 14, 2026

Completed replay analysis; no controller changes were implemented. The original
parameters in [the v1 proposal](../controller_nerfs.md) were
hand-picked experimental values. This study does not establish a unique
human-equivalent execution model.

Sample: 512 original 2024 and 256 original 2023 Cody Fox singles games, selected
by verified account identity and month-stratified hashes, without execution
filtering. The sample contains about 29.6 active player-hours. Historical replay
data do not establish compliance with newer controller rules or identify
hardware/firmware. Apparent later re-recordings were excluded.

The [full report](../../reports/triage/cody_execution_20260914/report.md) records
selection, extraction counterexamples, event tables, game-bootstrap intervals,
stage/angle/technique strata, sensitivity checks and figures. Detailed artifacts
are ignored files retained locally and under the same relative path on
training-host `/mnt/nvme-data/slippi-ai`; full replay/trace data stay on training-host.

## Repeated technique timing

2024 completed, clean Y→R variants:

| Technique | n | Principal jump→trigger interval | Fraction in interval | SD |
|---|---:|---:|---:|---:|
| Immediate wavedash | 6,697 | 3–4 frames | 99.06% | 0.504 frames |
| Shine–wavedash without recorded shine hitlag | 970 | 3–4 frames | 99.07% | 0.466 frames |
| Ledgedash | 1,752 | 4–5 frames | 99.26% | 0.519 frames |

In completed shine–wavedashes with identifiable B, B→jump has median 7 frames,
5th–95th percentiles 6–9. Ledge release→jump has median 3 frames,
5th–95th percentiles 2–4. Context and intended timing remain latent.

Completion filtering understates early-input tails. Input-defined Y jump +
downward-stick R probes, including those without landing, give **96.48%** at
3–4 frames for ordinary wavedashes (n=6,585), and **93.16%** for shine–wavedashes
(n=980). The corresponding 2023 results are 95.78% and 93.20%. Probe coverage
is not a known-intent denominator and must not be called a measured failure rate.

Extraction includes air dodges that land within the same frame and therefore
never expose a separate air-dodge post-state. R rising while L remains held is
also detected. Omitting either case biases the observed distributions.

## Implications for the proposal

The original independent frame draws produce relative-interval SD 0.436 frames
rested and 0.592 at full load. Although this resembles the observed SD, the
rested kernel pushes 9.05% of a hypothetical two-adjacent-bin timing template
outside those bins; full load pushes 16.29%. Human ordinary/shine probe tails
are only 3.52%/6.84%. Sampling at 60 Hz itself contributes to the human spread:
even a constant sub-frame interval can appear in two adjacent integer bins.

A lower later test point is G~Bernoulli(0.02), I~Bernoulli(0.02), without a
load multiplier. Its relative SD is 0.28 frames and two-bin tail is 3.84%.
This is a sensitivity proposal, not a fit or deployment decision. The split
between shared and independent noise and temporal correlation is unidentified.

The four-frame movement-load half-life yields positive load on 27.03% of
ordinary non-hitlag frames and maximum load on 2.63%. Half-lives of 2/8 frames
change positive exposure to 10.36%/53.29%. No result calibrates the +10-point
noise increase or the ±1/±2 raw-unit placement errors.

**Retire the blanket six-frame SDI-zone guard as the default candidate.** Applied
alone to fixed Cody traces, it changes at least one stick frame in 15.69% of
completed wavedashes, 16.08% of shine–wavedashes and 69.81% of ledgedashes.
Most ledgedash changes precede the air dodge. Radial coordinate normalization
still gives 69.41%. These are controller-change rates, not simulated failures.
Targeted firmware transformations need separate evaluation against ordinary
movement and native SDI acceptance.

Six counterexample tests pass; replay identities/rollback handling and real
instant-landing/early-input/guard traces were checked. CPU-only work ran on
training-host with Discord priority and no recorded pauses. No v48 changes,
strength comparisons, closed-loop replays or gameplay assessment were performed.
