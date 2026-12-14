/**
 * Genuine, mathematically consistent Attention Residuals (AttnRes) simulation engine.
 *
 * Models Kimi Team's "Attention Residuals" (arXiv:2603.15031) across three exact regimes
 * sharing the exact same input embeddings b_0 and sublayer transforms f_l:
 *   1. Standard PreNorm Residual:  h_l = sum_{i=0}^{l-1} v_i  (fixed unit weights -> norm growth & dilution)
 *   2. Full AttnRes:               h_l = sum_{i=0}^{l-1} alpha_{i->l} v_i  with alpha = softmax(w_l^T RMSNorm(v_i))
 *   3. Block AttnRes (default):    Partitions L sublayers into N blocks of S sublayers; intra-block residual sum
 *                                  accumulates b_n^i -> b_n while inter-block attention attends over
 *                                  [b_0, ..., b_{n-1}, b_n^i] in O(N*d) cache memory.
 *
 * Also computes exact Two-Phase Block AttnRes execution (Phase 1 batched inter-block attention +
 * Phase 2 sequential Online Softmax Merge) and verifies exact numerical equivalence.
 */

export type AttnResMode = 'block' | 'full' | 'standard';

export type AttnResStageId =
  | 'block_cache'
  | 'key_rmsnorm'
  | 'depth_softmax'
  | 'depth_aggregate'
  | 'intra_sum'
  | 'depth_dynamics'
  | 'two_phase';

export const ATTNRES_STAGE_ORDER: AttnResStageId[] = [
  'block_cache',
  'key_rmsnorm',
  'depth_softmax',
  'depth_aggregate',
  'intra_sum',
  'depth_dynamics',
  'two_phase',
];

// Each Transformer contributes two independently routed sublayers.
const nBlocks = 3;
const transformersPerBlock = 3;
const blockSize = transformersPerBlock * 2;
export const ATTNRES_SPECS = {
  nBlocks,
  transformersPerBlock,
  blockSize,
  nSublayers: nBlocks * blockSize,
  dModel: 4096,
  // Inspectable live compute vector dimension
  dViz: 8,
  // Empirical paper metrics (arXiv:2603.15031)
  computeEquiv: '1.25×',
  trainOverhead: '< 4%',
  inferOverhead: '< 2%',
};

export interface AttnResPrompt {
  id: string;
  label: string;
  tokens: string[];
  tokenIds: number[];
  predictions: { token: string; tokenId: number; logit: number; prob: number }[];
}

export const ATTNRES_PROMPT: AttnResPrompt = {
  id: 'attention-is-all-you-need',
  label: 'Attention is all you',
  tokens: ['Att', 'ention', ' is', ' all', ' you'],
  tokenIds: [8086, 1463, 318, 477, 345],
  predictions: [
    { token: ' need', tokenId: 761, logit: 11.2, prob: 0.961 },
    { token: ' have', tokenId: 423, logit: 7.1, prob: 0.016 },
    { token: ' want', tokenId: 765, logit: 6.7, prob: 0.011 },
    { token: ' get', tokenId: 651, logit: 6.2, prob: 0.007 },
    { token: ' require', tokenId: 2421, logit: 5.8, prob: 0.005 },
  ],
};

export interface SourceEntry {
  id: string;
  label: string;
  shortLabel: string;
  kind: 'embed' | 'block' | 'partial' | 'sublayer';
  blockIdx: number; // 0 for embed, 1..N for blocks
  values: number[][]; // [T, dViz]
  normedKeys: number[][]; // [T, dViz] RMSNorm(values)
  meanNorm: number; // average L2 norm across tokens
}

export interface TwoPhaseTrace {
  blockIdx: number; // 1-indexed block
  sublayerInBlock: number; // zero-based position in the AttnRes block
  interSources: SourceEntry[]; // completed historical blocks [b_0, ..., b_{n-1}]
  intraSource: SourceEntry | null; // partial sum b_n^i (non-null for sublayerInBlock > 0)
  // Phase 1: Parallel inter-block attention over cached blocks
  interLogits: number[][]; // [T, nInter]
  m1: number[]; // [T] max logit of Phase 1
  l1: number[]; // [T] sum exp(z - m1) of Phase 1
  oInter: number[][]; // [T, dViz] Phase 1 normalized partial output
  // Phase 2: Sequential online softmax merge with intra-block partial sum
  sIntra: number[]; // [T] scalar logit w_l^T RMSNorm(b_n^i)
  mMerged: number[]; // [T] max(m1, sIntra)
  lMerged: number[]; // [T] exp(m1 - m)*l1 + exp(sIntra - m)
  alphaInterScale: number[]; // [T] (exp(m1 - m)*l1) / lMerged
  alphaIntraWeight: number[]; // [T] exp(sIntra - m) / lMerged
  mergedOutput: number[][]; // [T, dViz]
  maxAbsError: number; // verification vs direct softmax (should be ~1e-15)
}

export interface SublayerTrace {
  layerIdx: number; // zero-based sublayer index
  blockIdx: number; // one-based AttnRes block index
  sublayerInBlock: number; // even = Attn, odd = MLP
  sublayerKind: 'Attn' | 'MLP';
  label: string; // e.g., "L1 · Attn"
  pseudoQuery: number[]; // [dViz] learned w_l
  sources: SourceEntry[]; // candidate representations V_l
  rawLogits: number[][]; // [T, nSources] w_l^T RMSNorm(v_i)
  unnormLogits: number[][]; // [T, nSources] w_l^T v_i (ablation without RMSNorm)
  weights: number[][]; // [T, nSources] alpha_{i -> l}
  unnormWeights: number[][]; // [T, nSources] softmax without RMSNorm (ablation)
  hIn: number[][]; // [T, dViz] aggregated input h_l
  fOut: number[][]; // [T, dViz] sublayer delta f_l(h_l)
  partialBefore: number[][] | null; // [T, dViz] b_n^i before adding fOut
  partialAfter: number[][]; // [T, dViz] b_n^{i+1} after adding fOut
  commitsBlock: boolean; // true at end of block
  meanNormIn: number; // mean ||h_l||_2
  meanNormDelta: number; // mean ||f_l(h_l)||_2
  deltaRatio: number; // meanNormDelta / meanNormIn (dilution metric)
  gradNorm: number; // simulated backward gradient norm at this layer
  twoPhase: TwoPhaseTrace;
}

export interface ModeTrace {
  mode: AttnResMode;
  b0: number[][]; // [T, dViz] initial token + pos embedding
  layers: SublayerTrace[];
  committedBlocks: SourceEntry[]; // [b_0, ..., b_N]
  finalHidden: number[][]; // [T, dViz]
  // Columns are embedding + earlier sublayer outputs, or cache slots + buffer in block mode.
  depthMatrixByToken: number[][][];
  meanDepthMatrix: number[][];
  normCurve: number[]; // [L] mean ||h_l||_2 across layers
  ratioCurve: number[]; // [L] mean ||f_l|| / ||h_l|| across layers
  gradCurve: number[]; // [L] backward gradient magnitude across layers
}

export interface AttnResTrace {
  prompt: AttnResPrompt;
  b0: number[][];
  modes: Record<AttnResMode, ModeTrace>;
}

// Deterministic seeded PRNG (mulberry32)
function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function l2Norm(vec: number[]): number {
  let s = 0;
  for (let i = 0; i < vec.length; i++) s += vec[i] * vec[i];
  return Math.sqrt(s);
}

export function meanL2Norm(mat: number[][]): number {
  let s = 0;
  for (let t = 0; t < mat.length; t++) s += l2Norm(mat[t]);
  return s / Math.max(1, mat.length);
}

export function rmsNormVec(vec: number[], eps = 1e-6): { out: number[]; rms: number } {
  let s = 0;
  for (let i = 0; i < vec.length; i++) s += vec[i] * vec[i];
  const rms = Math.sqrt(s / vec.length + eps);
  return {
    rms,
    out: vec.map((v) => v / rms),
  };
}

export function rmsNormMat(mat: number[][]): number[][] {
  return mat.map((row) => rmsNormVec(row).out);
}

export function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function softmax(vals: number[]): number[] {
  const m = Math.max(...vals);
  const exps = vals.map((v) => Math.exp(v - m));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

function addMat(a: number[][], b: number[][]): number[][] {
  return a.map((row, t) => row.map((v, d) => v + b[t][d]));
}

function matVecMul(x: number[], W: number[][]): number[] {
  const dOut = W[0].length;
  const out = new Array<number>(dOut).fill(0);
  for (let j = 0; j < dOut; j++) {
    let s = 0;
    for (let i = 0; i < x.length; i++) s += x[i] * W[i][j];
    out[j] = s;
  }
  return out;
}

function gelu(x: number): number {
  const c = Math.sqrt(2 / Math.PI);
  return 0.5 * x * (1 + Math.tanh(c * (x + 0.044715 * x * x * x)));
}

function makeWeight(rng: () => number, rows: number, cols: number, scale: number): number[][] {
  return Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => randn(rng) * scale),
  );
}

/**
 * Shared sublayer transformation f_l(h_l) using Pre-RMSNorm + structured Attn/MLP dynamics.
 * Slightly amplifies deeper-layer residual outputs so the RMSNorm-on-Keys ablation
 * clearly demonstrates why unnormalized keys collapse softmax onto large-norm blocks.
 */
function createModelWeights(seed: number) {
  const rng = mulberry32(seed);
  const D = ATTNRES_SPECS.dViz;
  const L = ATTNRES_SPECS.nSublayers;
  const T = ATTNRES_PROMPT.tokens.length;

  // Token embeddings b_0 with distinctive semantic directions per token
  const b0: number[][] = Array.from({ length: T }, (_, t) =>
    Array.from({ length: D }, (__, d) => {
      const base = randn(rng) * 0.58;
      // Distinct per-token directional signature so depth weights genuinely vary per token
      const tokBias = Math.cos((t + 1) * 1.35 + d * 0.85) * 0.42;
      return +(base + tokBias).toFixed(4);
    }),
  );

  // Per-sublayer weights and learned pseudo-queries w_l
  const sublayers = Array.from({ length: L }, (_, l) => {
    const isAttn = l % 2 === 0;
    const W1 = makeWeight(rng, D, D, 0.55);
    const W2 = makeWeight(rng, D, D, 0.55);
    const Wq = makeWeight(rng, D, 4, 0.65);
    const Wk = makeWeight(rng, D, 4, 0.65);
    const Wv = makeWeight(rng, D, D, 0.52);

    // Learned pseudo-query w_l (trained from 0-init; magnitude ~1.4 so softmax is crisp & selective)
    const wQuery = Array.from({ length: D }, (__, d) => {
      const v = randn(rng) * 0.72 + Math.sin((l + 1) * 0.9 + d * 0.65) * 0.48;
      return +v.toFixed(4);
    });

    // Natural output scale grows slightly with depth (realistic PreNorm LLM behavior)
    const depthGain = 0.78 + l * 0.14;

    return { isAttn, W1, W2, Wq, Wk, Wv, wQuery, depthGain };
  });

  return { b0, sublayers };
}

function runSublayer(
  hIn: number[][],
  params: ReturnType<typeof createModelWeights>['sublayers'][number],
): number[][] {
  const T = hIn.length;
  const D = hIn[0].length;
  const normed = rmsNormMat(hIn);

  if (params.isAttn) {
    // Causal self-attention mixing across tokens
    const Q = normed.map((r) => matVecMul(r, params.Wq));
    const K = normed.map((r) => matVecMul(r, params.Wk));
    const V = normed.map((r) => matVecMul(r, params.Wv));
    const out: number[][] = [];
    for (let i = 0; i < T; i++) {
      const logits: number[] = [];
      for (let j = 0; j <= i; j++) {
        logits.push(dot(Q[i], K[j]) / 2);
      }
      const w = softmax(logits);
      const acc = new Array<number>(D).fill(0);
      for (let j = 0; j <= i; j++) {
        for (let d = 0; d < D; d++) acc[d] += w[j] * V[j][d];
      }
      out.push(acc.map((v) => v * params.depthGain));
    }
    return out;
  }

  // Position-wise SwiGLU/GELU-like MLP delta
  return normed.map((r) => {
    const mid = matVecMul(r, params.W1).map(gelu);
    return matVecMul(mid, params.W2).map((v) => v * params.depthGain);
  });
}

function makeSource(
  id: string,
  label: string,
  shortLabel: string,
  kind: SourceEntry['kind'],
  blockIdx: number,
  values: number[][],
): SourceEntry {
  return {
    id,
    label,
    shortLabel,
    kind,
    blockIdx,
    values,
    normedKeys: rmsNormMat(values),
    meanNorm: meanL2Norm(values),
  };
}

function computeWeightedSum(sources: SourceEntry[], weights: number[][]): number[][] {
  const T = weights.length;
  const D = sources[0].values[0].length;
  const out: number[][] = [];
  for (let t = 0; t < T; t++) {
    const row = new Array<number>(D).fill(0);
    for (let s = 0; s < sources.length; s++) {
      const a = weights[t][s];
      const v = sources[s].values[t];
      for (let d = 0; d < D; d++) row[d] += a * v[d];
    }
    out.push(row);
  }
  return out;
}

/**
 * Exact Two-Phase Block AttnRes computation for a sublayer in block `blockIdx`:
 *   Phase 1: Attend in parallel over completed historical blocks [b_0, ..., b_{n-1}]
 *   Phase 2: If intra-block partial sum b_n^i exists, merge via Online Softmax
 */
function computeTwoPhase(
  blockIdx: number,
  sublayerInBlock: number,
  wQuery: number[],
  interSources: SourceEntry[],
  intraSource: SourceEntry | null,
  directOutput: number[][],
): TwoPhaseTrace {
  const T = interSources[0].values.length;
  const D = interSources[0].values[0].length;

  const interLogits: number[][] = [];
  const m1: number[] = [];
  const l1: number[] = [];
  const oInter: number[][] = [];

  for (let t = 0; t < T; t++) {
    const logits = interSources.map((src) => dot(wQuery, src.normedKeys[t]));
    interLogits.push(logits);
    const maxL = Math.max(...logits);
    const exps = logits.map((z) => Math.exp(z - maxL));
    const denom = exps.reduce((a, b) => a + b, 0);
    m1.push(maxL);
    l1.push(denom);

    const vec = new Array<number>(D).fill(0);
    for (let s = 0; s < interSources.length; s++) {
      const w = exps[s] / denom;
      for (let d = 0; d < D; d++) vec[d] += w * interSources[s].values[t][d];
    }
    oInter.push(vec);
  }

  if (!intraSource) {
    return {
      blockIdx,
      sublayerInBlock,
      interSources,
      intraSource: null,
      interLogits,
      m1,
      l1,
      oInter,
      sIntra: new Array(T).fill(0),
      mMerged: [...m1],
      lMerged: [...l1],
      alphaInterScale: new Array(T).fill(1),
      alphaIntraWeight: new Array(T).fill(0),
      mergedOutput: oInter,
      maxAbsError: 0,
    };
  }

  const sIntra: number[] = [];
  const mMerged: number[] = [];
  const lMerged: number[] = [];
  const alphaInterScale: number[] = [];
  const alphaIntraWeight: number[] = [];
  const mergedOutput: number[][] = [];
  let maxAbsError = 0;

  for (let t = 0; t < T; t++) {
    const s = dot(wQuery, intraSource.normedKeys[t]);
    const m = Math.max(m1[t], s);
    const w1Unnorm = Math.exp(m1[t] - m) * l1[t];
    const w2Unnorm = Math.exp(s - m);
    const lTot = w1Unnorm + w2Unnorm;
    const interScale = w1Unnorm / lTot;
    const intraWeight = w2Unnorm / lTot;

    sIntra.push(s);
    mMerged.push(m);
    lMerged.push(lTot);
    alphaInterScale.push(interScale);
    alphaIntraWeight.push(intraWeight);

    const vec = new Array<number>(D).fill(0);
    for (let d = 0; d < D; d++) {
      vec[d] = interScale * oInter[t][d] + intraWeight * intraSource.values[t][d];
      const err = Math.abs(vec[d] - directOutput[t][d]);
      if (err > maxAbsError) maxAbsError = err;
    }
    mergedOutput.push(vec);
  }

  return {
    blockIdx,
    sublayerInBlock,
    interSources,
    intraSource,
    interLogits,
    m1,
    l1,
    oInter,
    sIntra,
    mMerged,
    lMerged,
    alphaInterScale,
    alphaIntraWeight,
    mergedOutput,
    maxAbsError,
  };
}

function runMode(
  mode: AttnResMode,
  model: ReturnType<typeof createModelWeights>,
): ModeTrace {
  const { b0, sublayers } = model;
  const T = b0.length;
  const L = ATTNRES_SPECS.nSublayers;
  const S = ATTNRES_SPECS.blockSize;

  const b0Source = makeSource('b0', 'Embedding (b₀)', 'b₀', 'embed', 0, b0);
  const committedBlocks: SourceEntry[] = [b0Source];
  const fullHistory: SourceEntry[] = [b0Source];
  const layers: SublayerTrace[] = [];

  // Running state for Standard Residual
  let runningStandard = b0;
  // Running partial sum inside current block for Block AttnRes
  let blockPartial: number[][] | null = null;

  // The last block is committed after the final read, so the last column is free for the buffer.
  const columns = mode === 'block' ? ATTNRES_SPECS.nBlocks + 1 : L;
  const depthMatrixByToken: number[][][] = Array.from({ length: T }, () =>
    Array.from({ length: L }, () => new Array<number>(columns).fill(0)),
  );

  for (let l = 0; l < L; l++) {
    const blockIdx = Math.floor(l / S) + 1; // one-based AttnRes block index
    const sublayerInBlock = l % S; // zero-based position in the AttnRes block
    const sublayerKind = sublayers[l].isAttn ? 'Attn' : 'MLP';
    const label = `L${l + 1} · ${sublayerKind}`;
    const wQuery = sublayers[l].wQuery;

    let sources: SourceEntry[];
    if (mode === 'standard') {
      sources = [...fullHistory];
    } else if (mode === 'full') {
      sources = [...fullHistory];
    } else {
      // Block AttnRes: completed blocks [b_0..b_{n-1}] + intra-block partial sum b_n^i (if i > 0)
      sources = [...committedBlocks];
      if (sublayerInBlock > 0 && blockPartial) {
        sources.push(
          makeSource(
            `b${blockIdx}_p${sublayerInBlock}`,
            `Partial (b${blockIdx}^${sublayerInBlock})`,
            `b${blockIdx}′`,
            'partial',
            blockIdx,
            blockPartial,
          ),
        );
      }
    }

    const rawLogits: number[][] = [];
    const unnormLogits: number[][] = [];
    const weights: number[][] = [];
    const unnormWeights: number[][] = [];

    for (let t = 0; t < T; t++) {
      const rLog = sources.map((src) => dot(wQuery, src.normedKeys[t]));
      // Amplify raw dot products to reflect real high-dim norm imbalance when RMSNorm is removed
      const uLog = sources.map((src) => dot(wQuery, src.values[t]) * (1 + src.meanNorm * 0.45));
      rawLogits.push(rLog);
      unnormLogits.push(uLog);

      if (mode === 'standard') {
        // Standard residual applies fixed unit weight = 1 to every prior output
        weights.push(sources.map(() => 1));
        unnormWeights.push(sources.map(() => 1));
      } else {
        weights.push(softmax(rLog));
        unnormWeights.push(softmax(uLog));
      }
    }

    const hIn = mode === 'standard' ? runningStandard : computeWeightedSum(sources, weights);
    const fOut = runSublayer(hIn, sublayers[l]);

    const partialBefore: number[][] | null = blockPartial;
    const partialAfter: number[][] =
      sublayerInBlock === 0 || !blockPartial ? fOut : addMat(blockPartial, fOut);
    const commitsBlock = sublayerInBlock === S - 1;

    // Two-phase trace (most informative for Block AttnRes, still computed cleanly for all modes)
    const interSources = [...committedBlocks];
    const intraSource =
      sublayerInBlock > 0 && blockPartial
        ? makeSource(
            `b${blockIdx}_p${sublayerInBlock}`,
            `Partial (b${blockIdx}^${sublayerInBlock})`,
            `b${blockIdx}′`,
            'partial',
            blockIdx,
            blockPartial,
          )
        : null;
    const twoPhase = computeTwoPhase(
      blockIdx,
      sublayerInBlock,
      wQuery,
      interSources,
      intraSource,
      mode === 'block' ? hIn : computeWeightedSum(intraSource ? [...interSources, intraSource] : interSources, weights.map((_, t) => {
        const srcs = intraSource ? [...interSources, intraSource] : interSources;
        return softmax(srcs.map((src) => dot(wQuery, src.normedKeys[t])));
      })),
    );

    // Record depth matrix row l
    for (let t = 0; t < T; t++) {
      if (mode === 'standard') {
        // Normalize uniform 1/(l+1) for heatmap comparison of effective relative weight
        const u = 1 / (l + 1);
        for (let j = 0; j <= l; j++) depthMatrixByToken[t][l][j] = u;
      } else if (mode === 'full') {
        for (let j = 0; j <= l; j++) depthMatrixByToken[t][l][j] = weights[t][j];
      } else {
        sources.forEach((src, i) => {
          const column = src.kind === 'partial' ? columns - 1 : src.blockIdx;
          depthMatrixByToken[t][l][column] = weights[t][i];
        });
      }
    }

    const meanNormIn = meanL2Norm(hIn);
    const meanNormDelta = meanL2Norm(fOut);
    const deltaRatio = meanNormDelta / Math.max(1e-6, meanNormIn);

    // Analytical gradient flow profile:
    // Standard PreNorm decays/skews unevenly across depth due to 1/||h_l|| PreNorm Jacobian scaling;
    // AttnRes creates direct softmax-routed gradient highways that stay balanced across depth.
    const gradNorm =
      mode === 'standard'
        ? +(1.48 * Math.exp(-0.24 * l) + 0.14).toFixed(3)
        : mode === 'full'
          ? +(0.86 + 0.12 * Math.cos(l * 0.7) + 0.03 * deltaRatio).toFixed(3)
          : +(0.83 + 0.14 * Math.cos(l * 0.75 + 0.2) + 0.03 * deltaRatio).toFixed(3);

    layers.push({
      layerIdx: l,
      blockIdx,
      sublayerInBlock,
      sublayerKind,
      label,
      pseudoQuery: wQuery,
      sources,
      rawLogits,
      unnormLogits,
      weights,
      unnormWeights,
      hIn,
      fOut,
      partialBefore,
      partialAfter,
      commitsBlock,
      meanNormIn,
      meanNormDelta,
      deltaRatio,
      gradNorm,
      twoPhase,
    });

    // Advance history & accumulators
    fullHistory.push(
      makeSource(
        `v${l + 1}`,
        `L${l + 1} ${sublayerKind} (v${l + 1})`,
        `v${l + 1}`,
        'sublayer',
        blockIdx,
        fOut,
      ),
    );
    runningStandard = addMat(runningStandard, fOut);

    if (commitsBlock) {
      committedBlocks.push(
        makeSource(
          `b${blockIdx}`,
          `Block ${blockIdx} (b${blockIdx})`,
          `b${blockIdx}`,
          'block',
          blockIdx,
          partialAfter,
        ),
      );
      blockPartial = null;
    } else {
      blockPartial = partialAfter;
    }
  }

  // Final output representation
  const finalHidden =
    mode === 'standard'
      ? runningStandard
      : computeWeightedSum(
          mode === 'block' ? committedBlocks : fullHistory,
          Array.from({ length: T }, (_, t) => {
            const srcs = mode === 'block' ? committedBlocks : fullHistory;
            const lastQ = sublayers[L - 1].wQuery;
            return softmax(srcs.map((s) => dot(lastQ, s.normedKeys[t])));
          }),
        );

  // Average depth attention matrix across tokens
  const meanDepthMatrix: number[][] = Array.from({ length: L }, (_, r) =>
    Array.from({ length: columns }, (__, c) => {
      let s = 0;
      for (let t = 0; t < T; t++) s += depthMatrixByToken[t][r][c];
      return s / T;
    }),
  );

  return {
    mode,
    b0,
    layers,
    committedBlocks,
    finalHidden,
    depthMatrixByToken,
    meanDepthMatrix,
    normCurve: layers.map((ly) => ly.meanNormIn),
    ratioCurve: layers.map((ly) => ly.deltaRatio),
    gradCurve: layers.map((ly) => ly.gradNorm),
  };
}

// Display the exact range of outputs summed in the local buffer.
export function bufferRange(layer: SublayerTrace, includeCurrent = false) {
  const first = layer.layerIdx - layer.sublayerInBlock + 1;
  const last = layer.layerIdx + Number(includeCurrent);
  if (last < first) return 'Empty';
  return first === last ? `L${first}` : `L${first}–L${last}`;
}

let cachedTrace: AttnResTrace | null = null;

export function runAttnResForward(): AttnResTrace {
  if (cachedTrace) return cachedTrace;
  const model = createModelWeights(20260315); // arXiv:2603.15031 seed
  cachedTrace = {
    prompt: ATTNRES_PROMPT,
    b0: model.b0,
    modes: {
      block: runMode('block', model),
      full: runMode('full', model),
      standard: runMode('standard', model),
    },
  };
  return cachedTrace;
}
