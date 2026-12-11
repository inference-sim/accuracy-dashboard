/**
 * One-sentence definitions for the core metric terms, surfaced as hover/focus tooltips (<Term>).
 * Grounded in the RFC / cmd/metricscore semantics — the same definitions the points-table note and
 * build_summary use. Scope is deliberately the core metrics only (MAPE, shape, TTFT, TPOT, tier);
 * facets/coverage terms are a possible later addition.
 */
export interface GlossaryEntry {
  /** the visible label (matches what already renders, so existing assertions/UX are unchanged) */
  label: string
  /** the tooltip body — one plain sentence */
  definition: string
}

/** The v2 tier explanation, naming the snapshot's own build window: `ref` (the vLLM release
 *  BLIS is calibrated on) and `maxDistance` (how many commits from it still count as that
 *  build) come from the snapshot's provenance, never from here. */
export function tierV2Definition(ref: string, maxDistance: number): string {
  const n = maxDistance.toLocaleString('en-US')
  return (
    'Which points are included. “exact”: BLIS simulated exactly the configuration that was measured, ' +
    `on a vLLM build within ${n} commits of ${ref}, the release BLIS is calibrated on. ` +
    '“estimated”: one or more settings BLIS can’t represent yet were estimated, or the run’s ' +
    `vLLM build is more than ${n} commits from ${ref} or a custom build (marked ≈). “all”: both.`
  )
}

export const GLOSSARY: Record<string, GlossaryEntry> = {
  mape: {
    label: 'error',
    definition:
      'Average error (mean absolute percentage error, MAPE): on average, how far BLIS’s prediction is from the measured value, for a latency or a throughput. Measured 100 ms, predicted 120 ms → 20%. Lower is better.',
  },
  shape: {
    label: 'trend',
    definition:
      'Trend error (shape): does BLIS get the trend right as load grows? Compares how latency (or throughput) changes with concurrency, ignoring a constant offset. If BLIS is always 20% high, trend error is 0. Lower is better.',
  },
  ttft: {
    label: 'TTFT',
    definition: 'Time to first token — how long until the first output token appears.',
  },
  tpot: {
    label: 'TPOT',
    definition: 'Time per output token — the average time between output tokens.',
  },
  tput: {
    label: 'throughput per GPU',
    definition:
      'Prompt plus output tokens per second, divided by every GPU of the deployment, prefill GPUs included (InferenceX’s tput_per_gpu). BLIS’s figure counts the same requests over the same window as the benchmark client. Higher is more throughput; the error is BLIS’s against the measured one, like the latencies’.',
  },
  gradeFilter: {
    label: 'grade',
    definition:
      'Which points are included, by closeness grade (G1 closest). The filter is cumulative: “G1” keeps only G1 points, “up to G2” keeps G1 and G2, “up to G3” keeps G1 to G3, and “all graded” keeps every graded point. The headline above always covers every graded point.',
  },
  tier: {
    label: 'tier',
    definition:
      'Which points are included. “measured·resolved” keeps only apples-to-apples comparisons — where BLIS ran the same configuration that was actually measured. “all” also includes points where that match is only approximate.',
  },
  tierV2: {
    label: 'tier',
    definition:
      'Which points are included. “exact”: BLIS simulated exactly the configuration that was measured, on a vLLM build close to the release BLIS is calibrated on. “estimated”: one or more settings BLIS can’t represent yet were estimated, or the run’s vLLM build is further from that release (marked ≈). “all”: both.',
  },

  coverage: {
    label: 'coverage',
    definition: 'How many points were scored vs. not. Nothing is hidden: unscored points are counted, and the reason for each is in the downloadable results.',
  },
  provenance: {
    label: 'match',
    definition:
      '✓ exact: BLIS simulated exactly what the run used. ≈ estimated: one or more settings BLIS can’t represent yet were replaced by the nearest ones it can, or the run used a different vLLM build; hover to see what differs.',
  },



  decisionF1: {
    label: 'front F1',
    definition:
      'How well the front BLIS predicts matches the front that was measured. The front is the set of points that no other point beats on every objective. F1 is 1 when the two fronts are the same set and 0 when they share nothing. Higher is better. “all points” beside it is the F1 of the rule that calls every point a front point, the bar to clear.',
  },
  decisionOrder: {
    label: 'configuration order',
    definition:
      'Of the pairs of configurations where the measurements show one clearly ahead of the other, the share where BLIS names that one as ahead. 1 means every such pair is ordered correctly. Higher is better.',
  },
  decisionDistance: {
    label: 'front distance',
    definition:
      'How far the measured front reaches beyond the predicted one, in log units of the objectives (an additive epsilon indicator). 0 means the predicted front covers the measured front. Lower is better. It has no value for a case where the predicted front is empty, and those cases are counted apart.',
  },
  decisionFront: {
    label: 'front',
    definition:
      'The objectives a front trades off, from throughput per GPU (X), interactivity (I) and time to first token (T). XI weighs throughput against interactivity, XT throughput against TTFT, IT interactivity against TTFT, and XIT all three. The last row is the mean of the four.',
  },
  decisionStage: {
    label: 'with decision stage',
    definition:
      'BLIS together with its decision stage, the step that picks the front and orders configurations from BLIS’s predictions. “BLIS alone” is the simulator’s own predictions, with no decision stage.',
  },
  diff: {
    label: 'Δ (newer − older)',
    definition: 'The newer run minus the older run, over the points both runs scored. Green means the newer run is more accurate; red means it got worse.',
  },
}
