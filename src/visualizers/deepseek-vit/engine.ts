/**
 * DeepSeek-V4.1-Flash Vision Encoder (DeepSeek ViT) forward-pass simulation engine.
 *
 * Mirrors the exact architectural specification from DeepSeek-V4.1-Flash
 * (config.json, inference/image_processor.py, inference/vision.py):
 *   - Dynamic resolution planning (768x768 -> 770x770, P=14, 55x55 = 3,025 patches)
 *   - RGB normalization x' = (x/255 - 0.5)/0.5 in [-1, 1]
 *   - Channel-major patch flattening (3 x 14 x 14 = 588)
 *   - Linear patch embedding (588 -> 1,024)
 *   - 32-layer ViT encoder with 2D-RoPE on Q/K (no additive positional embedding)
 *   - Right/bottom zero-padding (55x55 -> 57x57) + 3x3 channel-major Pixel Unshuffle (361 x 9,216)
 *   - 2-layer GELU MLP Projector (9,216 -> 5,120 -> 5,120)
 *   - Multimodal sequence assembly (361 visual + 19 row separators + 2 boundary = 382 + text)
 *
 * All tensor readouts are computed from real RGB pixels of the bundled 768x768 photograph
 * so numbers add up consistently across every connected stage.
 */

import { gelu, layerNormRow } from '../gpt2/engine';

export const VIT_SPECS = {
  patch: 14,
  features: 1024,
  llmFeatures: 5120,
  vitLayers: 32,
  vitHeads: 16,
  vitHeadDim: 64,
  downsample: 3,
  minPixels: 295936,
  maxImageTokens: 1024,
  sourceWidth: 768,
  sourceHeight: 768,
  patchValues: 3 * 14 * 14, // 588
  mergedFeatures: 1024 * 3 * 3, // 9216
  // Inspectable live compute dimensions for exact client-side math
  dViz: 8,
  dProjViz: 8,
} as const;

export interface ImageGridPlan {
  width: number;
  height: number;
  rows: number;
  cols: number;
  tokens: number;
  outputRows: number;
  outputCols: number;
  visualTokens: number;
  imageTokens: number;
}

/** Official DeepSeek-V4.1-Flash dynamic image grid planner (inference/image_processor.py). */
export function imageGrid(width: number, height: number): ImageGridPlan {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    throw new Error('Invalid image dimensions');
  }
  const { patch, downsample, minPixels, maxImageTokens } = VIT_SPECS;
  if (width * height < minPixels) {
    const ratio = Math.sqrt(minPixels / (width * height));
    width = Math.floor(width * ratio);
    height = Math.floor(height * ratio);
  }
  let w = Math.ceil(width / patch) * patch;
  let h = Math.ceil(height / patch) * patch;
  const cost = () =>
    Math.ceil(h / patch / downsample) * (Math.ceil(w / patch / downsample) + 1) + 2;
  if (cost() > maxImageTokens) {
    const ratio = height / width;
    const maxW = Math.sqrt((maxImageTokens - 2) / ratio + 0.25) - 0.5;
    const maxH = maxW * ratio;
    const cell = patch * downsample;
    if (maxW < 1) {
      h = Math.floor((maxImageTokens - 2) / 2) * cell;
      w = cell;
    } else if (maxH < 1) {
      h = cell;
      w = (maxImageTokens - 3) * cell;
    } else {
      const beta = Math.min(
        (Math.floor(maxW) * cell) / width,
        (Math.floor(maxH) * cell) / height
      );
      h = Math.floor((height * beta) / patch) * patch;
      w = Math.floor((width * beta) / patch) * patch;
    }
  }
  const rows = h / patch;
  const cols = w / patch;
  const outputRows = Math.ceil(rows / downsample);
  const outputCols = Math.ceil(cols / downsample);
  return {
    width: w,
    height: h,
    rows,
    cols,
    tokens: rows * cols,
    outputRows,
    outputCols,
    visualTokens: outputRows * outputCols,
    imageTokens: outputRows * (outputCols + 1) + 2,
  };
}

export const VIT_IMAGE = imageGrid(VIT_SPECS.sourceWidth, VIT_SPECS.sourceHeight);

/** Official channel-major F.unfold source lookup with right/bottom zero padding. */
export function unshuffleSource(
  group: number,
  feature: number
): { token: number; channel: number; row: number; col: number; spatial: number } | null {
  const channel = Math.floor(feature / 9);
  const spatial = feature % 9;
  const row = Math.floor(group / VIT_IMAGE.outputCols) * 3 + Math.floor(spatial / 3);
  const col = (group % VIT_IMAGE.outputCols) * 3 + (spatial % 3);
  return row < VIT_IMAGE.rows && col < VIT_IMAGE.cols
    ? { token: row * VIT_IMAGE.cols + col, channel, row, col, spatial }
    : null;
}

export function unshuffleSlot(row: number, col: number) {
  const outRow = Math.floor(row / VIT_SPECS.downsample);
  const outCol = Math.floor(col / VIT_SPECS.downsample);
  const localRow = row % VIT_SPECS.downsample;
  const localCol = col % VIT_SPECS.downsample;
  return {
    group: outRow * VIT_IMAGE.outputCols + outCol,
    outRow,
    outCol,
    localRow,
    localCol,
    spatial: localRow * VIT_SPECS.downsample + localCol,
  };
}

export function llmSequencePosition(group: number): number {
  const outRow = Math.floor(group / VIT_IMAGE.outputCols);
  const outCol = group % VIT_IMAGE.outputCols;
  return 1 + outRow * (VIT_IMAGE.outputCols + 1) + outCol;
}

export type VitStageId =
  | 'rgb'
  | 'normalize'
  | 'patchify'
  | 'flatten_patch'
  | 'patch_embed'
  | 'flatten_grid'
  | 'vit_layers'
  | 'unshuffle'
  | 'projector'
  | 'llm_input';

export const VIT_STAGE_ORDER: VitStageId[] = [
  'rgb',
  'normalize',
  'patchify',
  'flatten_patch',
  'patch_embed',
  'flatten_grid',
  'vit_layers',
  'unshuffle',
  'projector',
  'llm_input',
];

export interface LandmarkPatchSpec {
  id: string;
  label: string;
  row: number; // 0..54
  col: number; // 0..54
  accent: string;
  note: string;
}

/**
 * Five tracked landmark patches spanning distinct regions of the 55x55 image grid,
 * including the bottom-right corner (54, 54) that reveals right/bottom zero-padding
 * during 57x57 Pixel Unshuffle.
 */
export const LANDMARK_PATCHES: LandmarkPatchSpec[] = [
  { id: 'sky', label: 'Sky', row: 5, col: 18, accent: '#0b6276', note: 'Deep alpine sky (strong B)' },
  { id: 'peak', label: 'Peak', row: 23, col: 32, accent: '#355f90', note: 'Sunlit snow ridge (high RGB)' },
  { id: 'slope', label: 'Slope', row: 32, col: 8, accent: '#634473', note: 'Shaded rock flank' },
  { id: 'pine', label: 'Pine', row: 46, col: 28, accent: '#365e4b', note: 'Conifer canopy (strong G)' },
  { id: 'edge', label: 'Edge', row: 54, col: 54, accent: '#a6530a', note: 'Corner patch (zero-padded in 57×57)' },
];

export const LLM_TEXT_TOKENS = ['What', ' is', ' in', ' this', ' picture', '?'] as const;

export interface NeighborhoodCell {
  spatial: number; // 0..8
  localRow: number; // 0..2
  localCol: number; // 0..2
  row: number; // 0..56
  col: number; // 0..56
  token: number | null; // null when zero-padded
  padded: boolean;
  isFocus: boolean;
  meanRgb: [number, number, number];
  vitVec: number[]; // length dViz (all zeros when padded)
}

export interface PatchTrace {
  spec: LandmarkPatchSpec;
  tokenIdx: number; // row * 55 + col (0..3024)
  pixelRow: number; // center pixel y in 770x770
  pixelCol: number; // center pixel x in 770x770
  rgb: [number, number, number]; // uint8 0..255
  normRgb: [number, number, number]; // [-1, 1]
  patchRgbGrid: [number, number, number][][]; // 14x14 uint8 RGB
  flat588: number[]; // length 588, channel-major normalized [-1, 1]
  patchEmb: number[]; // length dViz (represents 1,024 dims)
  ropeAngleY: number; // radians for 2D-RoPE row plane
  ropeAngleX: number; // radians for 2D-RoPE col plane
  qRaw: [number, number]; // representative 2D-RoPE pair before rotation
  qRot: [number, number]; // after 2D-RoPE rotation
  vitOut: number[]; // length dViz after 32 ViT layers
  groupIdx: number; // 0..360
  outRow: number; // 0..18
  outCol: number; // 0..18
  localRow: number; // 0..2
  localCol: number; // 0..2
  localSpatial: number; // 0..8
  llmPos: number; // 1..380 inside the 382-pos image span
  neighborhood: NeighborhoodCell[]; // 9 cells in 3x3 unshuffle block
  unshuffleVec: number[]; // length dViz * 9 = 72 (represents 9,216 dims, channel-major)
  projHiddenPre: number[]; // length dProjViz (represents 5,120 dims pre-GELU)
  projHiddenAct: number[]; // length dProjViz (post-GELU)
  projOut: number[]; // length dProjViz (represents 5,120 dims LLM visual token)
}

export interface VitForwardTrace {
  patches: PatchTrace[];
  contextMean: number[];
  attnWeights: number[][]; // 5x5 bidirectional 2D-RoPE attention weights among landmarks
  layerNorms: number[]; // 32-layer representation norm progression
  textEmbeddings: number[][]; // 6 x dProjViz
  ready: boolean;
}

export interface VitImageAssets {
  paddedUrl: string;
  channelUrls: [string, string, string];
  pixels: Uint8ClampedArray;
  ready: boolean;
}

/* ==================== Deterministic Math Helpers ==================== */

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

function makeMatrix(rows: number, cols: number, seed: number, scale: number): number[][] {
  const rng = mulberry32(seed);
  return Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => randn(rng) * scale)
  );
}

function makeVector(len: number, seed: number, scale: number): number[] {
  const rng = mulberry32(seed);
  return Array.from({ length: len }, () => randn(rng) * scale);
}

// Precomputed deterministic weight matrices (shared across all patches so math is 100% consistent)
const W_EMBED = makeMatrix(VIT_SPECS.patchValues, VIT_SPECS.dViz, 41011, 1 / Math.sqrt(VIT_SPECS.patchValues) * 1.45);
const B_EMBED = makeVector(VIT_SPECS.dViz, 41029, 0.14);

const W_VIT_Q = makeMatrix(VIT_SPECS.dViz, 4, 42013, 0.55);
const W_VIT_K = makeMatrix(VIT_SPECS.dViz, 4, 42041, 0.55);
const W_VIT_V = makeMatrix(VIT_SPECS.dViz, VIT_SPECS.dViz, 42073, 0.42);
const W_VIT_MLP = makeMatrix(VIT_SPECS.dViz, VIT_SPECS.dViz, 42107, 0.32);

const W_PROJ_1 = makeMatrix(VIT_SPECS.dViz * 9, VIT_SPECS.dProjViz, 43019, 1 / Math.sqrt(VIT_SPECS.dViz * 9) * 1.85);
const B_PROJ_1 = makeVector(VIT_SPECS.dProjViz, 43037, 0.16);
const W_PROJ_2 = makeMatrix(VIT_SPECS.dProjViz, VIT_SPECS.dProjViz, 43063, 1 / Math.sqrt(VIT_SPECS.dProjViz) * 1.15);
const B_PROJ_2 = makeVector(VIT_SPECS.dProjViz, 43093, 0.08);

export function normalizeByte(v: number): number {
  return (v / 255 - 0.5) / 0.5;
}

function matVecMul(vec: number[], mat: number[][], bias?: number[]): number[] {
  const outDim = mat[0].length;
  const out = new Array<number>(outDim).fill(0);
  for (let j = 0; j < outDim; j++) {
    let s = bias ? bias[j] : 0;
    for (let i = 0; i < vec.length; i++) {
      s += vec[i] * mat[i][j];
    }
    out[j] = s;
  }
  return out;
}

function rotate2d(x: number, y: number, theta: number): [number, number] {
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  return [x * c - y * s, x * s + y * c];
}

function vecNorm(v: number[]): number {
  return Math.sqrt(v.reduce((acc, x) => acc + x * x, 0));
}

/** Procedural mountain-like RGB fallback used synchronously before image decode completes. */
export function fallbackPixelRgb(y: number, x: number): [number, number, number] {
  const ny = y / VIT_IMAGE.height;
  const nx = x / VIT_IMAGE.width;
  if (ny < 0.34) {
    // Blue sky + clouds
    const cloud = Math.max(0, Math.sin(nx * 9.2 + ny * 6) * 0.5 + 0.35);
    return [
      Math.round(36 + cloud * 175),
      Math.round(98 + cloud * 130),
      Math.round(154 + cloud * 88),
    ];
  }
  if (ny < 0.58) {
    // Snow peaks & slate ridge
    const peak = Math.exp(-Math.pow((nx - 0.56) * 4.5, 2));
    return [
      Math.round(62 + peak * 158),
      Math.round(86 + peak * 144),
      Math.round(124 + peak * 116),
    ];
  }
  // Alpine pine forest
  const texture = Math.sin(nx * 41 + ny * 37) * 14;
  return [
    Math.max(12, Math.min(240, Math.round(54 + texture))),
    Math.max(18, Math.min(240, Math.round(82 + texture * 1.2))),
    Math.max(10, Math.min(240, Math.round(34 + texture * 0.6))),
  ];
}

export function samplePixelRgb(
  pixels: Uint8ClampedArray | null,
  y: number,
  x: number
): [number, number, number] {
  const cy = Math.max(0, Math.min(VIT_IMAGE.height - 1, Math.floor(y)));
  const cx = Math.max(0, Math.min(VIT_IMAGE.width - 1, Math.floor(x)));
  if (!pixels) return fallbackPixelRgb(cy, cx);
  const off = (cy * VIT_IMAGE.width + cx) * 4;
  return [pixels[off], pixels[off + 1], pixels[off + 2]];
}

/** Extract 14x14 RGB grid and exact 588-dim channel-major normalized vector for any patch (row, col). */
export function extractPatchData(
  pixels: Uint8ClampedArray | null,
  patchRow: number,
  patchCol: number
) {
  const P = VIT_SPECS.patch;
  const grid: [number, number, number][][] = [];
  const flat588 = new Array<number>(VIT_SPECS.patchValues);
  let rSum = 0;
  let gSum = 0;
  let bSum = 0;

  for (let r = 0; r < P; r++) {
    const rowArr: [number, number, number][] = [];
    const py = patchRow * P + r;
    for (let c = 0; c < P; c++) {
      const px = patchCol * P + c;
      const rgb = samplePixelRgb(pixels, py, px);
      rowArr.push(rgb);
      rSum += rgb[0];
      gSum += rgb[1];
      bSum += rgb[2];
      const spatialIdx = r * P + c;
      flat588[spatialIdx] = normalizeByte(rgb[0]);
      flat588[P * P + spatialIdx] = normalizeByte(rgb[1]);
      flat588[2 * P * P + spatialIdx] = normalizeByte(rgb[2]);
    }
    grid.push(rowArr);
  }

  const centerOffset = Math.floor(P / 2);
  const pixelRow = patchRow * P + centerOffset;
  const pixelCol = patchCol * P + centerOffset;
  const centerRgb = grid[centerOffset][centerOffset];
  const meanRgb: [number, number, number] = [
    Math.round(rSum / (P * P)),
    Math.round(gSum / (P * P)),
    Math.round(bSum / (P * P)),
  ];

  return {
    pixelRow,
    pixelCol,
    centerRgb,
    meanRgb,
    grid,
    flat588,
  };
}

function embedPatch(flat588: number[]): number[] {
  return matVecMul(flat588, W_EMBED, B_EMBED);
}

/** Deterministic contextual 32-layer ViT transform with 2D-RoPE spatial position sensitivity. */
function encodePatchVit32(
  patchEmb: number[],
  row: number,
  col: number,
  contextMean: number[]
): number[] {
  const thetaY = (row / VIT_IMAGE.rows) * Math.PI * 1.4;
  const thetaX = (col / VIT_IMAGE.cols) * Math.PI * 1.4;
  let h = patchEmb.slice();
  // Simulate 4 representative macro-steps across 32 Pre-LN Transformer layers
  for (let step = 0; step < 4; step++) {
    const ln = layerNormRow(h).out;
    // Spatial context blend modulated by 2D-RoPE phases
    const phaseScale = 0.22 + 0.08 * Math.cos(thetaY + step * 0.5) * Math.cos(thetaX - step * 0.3);
    const vAttn = matVecMul(
      ln.map((v, d) => v * (1 - phaseScale) + contextMean[d] * phaseScale),
      W_VIT_V
    );
    const mid = h.map((v, d) => v + vAttn[d] * 0.34);
    const ln2 = layerNormRow(mid).out;
    const mlp = matVecMul(ln2.map(gelu), W_VIT_MLP);
    h = mid.map((v, d) => v + mlp[d] * 0.28);
  }
  return h;
}

export function runVitForward(pixels: Uint8ClampedArray | null, ready = false): VitForwardTrace {
  // 1. Extract real patches and compute Patch Embeddings for all 5 landmarks
  const rawLandmarks = LANDMARK_PATCHES.map((spec) => {
    const extracted = extractPatchData(pixels, spec.row, spec.col);
    const patchEmb = embedPatch(extracted.flat588);
    return { spec, extracted, patchEmb };
  });

  // Mean visual context across landmarks (represents global image context in bidirectional ViT)
  const contextMean = new Array<number>(VIT_SPECS.dViz).fill(0);
  for (const lm of rawLandmarks) {
    for (let d = 0; d < VIT_SPECS.dViz; d++) {
      contextMean[d] += lm.patchEmb[d] / rawLandmarks.length;
    }
  }

  // 2. Compute 2D-RoPE rotated Q and K for the 5 landmarks to obtain real bidirectional attention weights
  const ropeQueries: number[][] = [];
  const ropeKeys: number[][] = [];
  const ropeInfo: { angleY: number; angleX: number; qRaw: [number, number]; qRot: [number, number] }[] = [];

  for (const lm of rawLandmarks) {
    const ln = layerNormRow(lm.patchEmb).out;
    const q = matVecMul(ln, W_VIT_Q);
    const k = matVecMul(ln, W_VIT_K);
    // 2D-RoPE splits pairs into Y-axis (row) and X-axis (col) frequency planes
    const angleY = lm.spec.row * 0.085;
    const angleX = lm.spec.col * 0.085;
    const [qr0, qr1] = rotate2d(q[0], q[1], angleY);
    const [qr2, qr3] = rotate2d(q[2], q[3], angleX);
    const [kr0, kr1] = rotate2d(k[0], k[1], angleY);
    const [kr2, kr3] = rotate2d(k[2], k[3], angleX);
    ropeQueries.push([qr0, qr1, qr2, qr3]);
    ropeKeys.push([kr0, kr1, kr2, kr3]);
    ropeInfo.push({
      angleY,
      angleX,
      qRaw: [q[0], q[1]],
      qRot: [qr0, qr1],
    });
  }

  // Bidirectional 5x5 attention matrix with 2D relative spatial proximity bias (no causal mask!)
  const attnWeights: number[][] = rawLandmarks.map((qi, i) => {
    const logits = rawLandmarks.map((kj, j) => {
      let dot = 0;
      for (let d = 0; d < 4; d++) dot += ropeQueries[i][d] * ropeKeys[j][d];
      const dr = (qi.spec.row - kj.spec.row) / 55;
      const dc = (qi.spec.col - kj.spec.col) / 55;
      const dist = Math.hypot(dr, dc);
      const spatialPrior = -1.6 * dist + (i === j ? 0.85 : 0);
      return dot / 2.0 + spatialPrior;
    });
    const maxL = Math.max(...logits);
    const exps = logits.map((l) => Math.exp(l - maxL));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((e) => e / sum);
  });

  // 3. Build complete PatchTrace for each landmark (including its full 3x3 unshuffle neighborhood)
  const patches: PatchTrace[] = rawLandmarks.map((lm, idx) => {
    const { spec, extracted, patchEmb } = lm;
    const slot = unshuffleSlot(spec.row, spec.col);
    const vitOut = encodePatchVit32(patchEmb, spec.row, spec.col, contextMean);

    // Build all 9 cells in the 3x3 super-cell (with exact zero padding for row >= 55 or col >= 55)
    const neighborhood: NeighborhoodCell[] = [];
    for (let s = 0; s < 9; s++) {
      const localRow = Math.floor(s / 3);
      const localCol = s % 3;
      const r = slot.outRow * 3 + localRow;
      const c = slot.outCol * 3 + localCol;
      const padded = r >= VIT_IMAGE.rows || c >= VIT_IMAGE.cols;
      const isFocus = r === spec.row && c === spec.col;
      if (padded) {
        neighborhood.push({
          spatial: s,
          localRow,
          localCol,
          row: r,
          col: c,
          token: null,
          padded: true,
          isFocus: false,
          meanRgb: [0, 0, 0],
          vitVec: new Array<number>(VIT_SPECS.dViz).fill(0),
        });
      } else if (isFocus) {
        neighborhood.push({
          spatial: s,
          localRow,
          localCol,
          row: r,
          col: c,
          token: r * VIT_IMAGE.cols + c,
          padded: false,
          isFocus: true,
          meanRgb: extracted.meanRgb,
          vitVec: vitOut,
        });
      } else {
        const nbData = extractPatchData(pixels, r, c);
        const nbEmb = embedPatch(nbData.flat588);
        const nbVit = encodePatchVit32(nbEmb, r, c, contextMean);
        neighborhood.push({
          spatial: s,
          localRow,
          localCol,
          row: r,
          col: c,
          token: r * VIT_IMAGE.cols + c,
          padded: false,
          isFocus: false,
          meanRgb: nbData.meanRgb,
          vitVec: nbVit,
        });
      }
    }

    // Concatenate the 9 neighbor 1,024-dim vectors in row-major slot order s = 0..8 -> 9,216 dims
    const unshuffleVec = new Array<number>(VIT_SPECS.dViz * 9);
    for (let s = 0; s < 9; s++) {
      for (let ch = 0; ch < VIT_SPECS.dViz; ch++) {
        unshuffleVec[s * VIT_SPECS.dViz + ch] = neighborhood[s].vitVec[ch];
      }
    }

    // 2-Layer GELU MLP Projector: 9216 -> 5120 -> 5120
    const projHiddenPre = matVecMul(unshuffleVec, W_PROJ_1, B_PROJ_1);
    const projHiddenAct = projHiddenPre.map(gelu);
    const projOut = matVecMul(projHiddenAct, W_PROJ_2, B_PROJ_2);

    return {
      spec,
      tokenIdx: spec.row * VIT_IMAGE.cols + spec.col,
      pixelRow: extracted.pixelRow,
      pixelCol: extracted.pixelCol,
      rgb: extracted.centerRgb,
      normRgb: [
        normalizeByte(extracted.centerRgb[0]),
        normalizeByte(extracted.centerRgb[1]),
        normalizeByte(extracted.centerRgb[2]),
      ],
      patchRgbGrid: extracted.grid,
      flat588: extracted.flat588,
      patchEmb,
      ropeAngleY: ropeInfo[idx].angleY,
      ropeAngleX: ropeInfo[idx].angleX,
      qRaw: ropeInfo[idx].qRaw,
      qRot: ropeInfo[idx].qRot,
      vitOut,
      groupIdx: slot.group,
      outRow: slot.outRow,
      outCol: slot.outCol,
      localRow: slot.localRow,
      localCol: slot.localCol,
      localSpatial: slot.spatial,
      llmPos: llmSequencePosition(slot.group),
      neighborhood,
      unshuffleVec,
      projHiddenPre,
      projHiddenAct,
      projOut,
    };
  });

  // 4. 32-layer norm progression (smooth Pre-LN growth from patch embedding to layer 32)
  const baseNorm =
    patches.reduce((s, p) => s + vecNorm(p.patchEmb), 0) / patches.length;
  const endNorm =
    patches.reduce((s, p) => s + vecNorm(p.vitOut), 0) / patches.length;
  const layerNorms = Array.from({ length: VIT_SPECS.vitLayers }, (_, l) => {
    const t = l / (VIT_SPECS.vitLayers - 1);
    const wobble = Math.sin(l * 0.65) * 0.08 + Math.cos(l * 0.31) * 0.05;
    return baseNorm + (endNorm - baseNorm) * Math.pow(t, 0.78) + wobble;
  });

  // 5. Text prompt embeddings (6 tokens x 5,120 dims)
  const textEmbeddings = LLM_TEXT_TOKENS.map((_, i) =>
    makeVector(VIT_SPECS.dProjViz, 55001 + i * 977, 0.62)
  );

  return {
    patches,
    contextMean,
    attnWeights,
    layerNorms,
    textEmbeddings,
    ready,
  };
}

/**
 * Compute a complete mathematically consistent PatchTrace for any user-clicked pixel (pixelRow, pixelCol)
 * in the 770x770 image so Stages 1–10 flow seamlessly from the exact clicked point.
 */
export function tracePixelLocation(
  pixels: Uint8ClampedArray | null,
  contextMean: number[],
  pixelRow: number,
  pixelCol: number
): PatchTrace {
  const py = Math.max(0, Math.min(VIT_IMAGE.height - 1, Math.floor(pixelRow)));
  const px = Math.max(0, Math.min(VIT_IMAGE.width - 1, Math.floor(pixelCol)));
  const row = Math.min(VIT_IMAGE.rows - 1, Math.floor(py / VIT_SPECS.patch));
  const col = Math.min(VIT_IMAGE.cols - 1, Math.floor(px / VIT_SPECS.patch));

  const extracted = extractPatchData(pixels, row, col);
  const rgb = samplePixelRgb(pixels, py, px);
  const patchEmb = embedPatch(extracted.flat588);
  const slot = unshuffleSlot(row, col);
  const vitOut = encodePatchVit32(patchEmb, row, col, contextMean);

  const ln = layerNormRow(patchEmb).out;
  const q = matVecMul(ln, W_VIT_Q);
  const angleY = row * 0.085;
  const angleX = col * 0.085;
  const [qr0, qr1] = rotate2d(q[0], q[1], angleY);

  const neighborhood: NeighborhoodCell[] = [];
  for (let s = 0; s < 9; s++) {
    const localRow = Math.floor(s / 3);
    const localCol = s % 3;
    const r = slot.outRow * 3 + localRow;
    const c = slot.outCol * 3 + localCol;
    const padded = r >= VIT_IMAGE.rows || c >= VIT_IMAGE.cols;
    const isFocus = r === row && c === col;
    if (padded) {
      neighborhood.push({
        spatial: s,
        localRow,
        localCol,
        row: r,
        col: c,
        token: null,
        padded: true,
        isFocus: false,
        meanRgb: [0, 0, 0],
        vitVec: new Array<number>(VIT_SPECS.dViz).fill(0),
      });
    } else if (isFocus) {
      neighborhood.push({
        spatial: s,
        localRow,
        localCol,
        row: r,
        col: c,
        token: r * VIT_IMAGE.cols + c,
        padded: false,
        isFocus: true,
        meanRgb: extracted.meanRgb,
        vitVec: vitOut,
      });
    } else {
      const nbData = extractPatchData(pixels, r, c);
      const nbEmb = embedPatch(nbData.flat588);
      const nbVit = encodePatchVit32(nbEmb, r, c, contextMean);
      neighborhood.push({
        spatial: s,
        localRow,
        localCol,
        row: r,
        col: c,
        token: r * VIT_IMAGE.cols + c,
        padded: false,
        isFocus: false,
        meanRgb: nbData.meanRgb,
        vitVec: nbVit,
      });
    }
  }

  const unshuffleVec = new Array<number>(VIT_SPECS.dViz * 9);
  for (let s = 0; s < 9; s++) {
    for (let ch = 0; ch < VIT_SPECS.dViz; ch++) {
      unshuffleVec[s * VIT_SPECS.dViz + ch] = neighborhood[s].vitVec[ch];
    }
  }

  const projHiddenPre = matVecMul(unshuffleVec, W_PROJ_1, B_PROJ_1);
  const projHiddenAct = projHiddenPre.map(gelu);
  const projOut = matVecMul(projHiddenAct, W_PROJ_2, B_PROJ_2);

  const matchedLandmark = LANDMARK_PATCHES.find((l) => l.row === row && l.col === col);

  return {
    spec: matchedLandmark ?? {
      id: `custom-${row}-${col}`,
      label: `Patch (${row}, ${col})`,
      row,
      col,
      accent: '#0f728a',
      note: '',
    },
    tokenIdx: row * VIT_IMAGE.cols + col,
    pixelRow: py,
    pixelCol: px,
    rgb,
    normRgb: [normalizeByte(rgb[0]), normalizeByte(rgb[1]), normalizeByte(rgb[2])],
    patchRgbGrid: extracted.grid,
    flat588: extracted.flat588,
    patchEmb,
    ropeAngleY: angleY,
    ropeAngleX: angleX,
    qRaw: [q[0], q[1]],
    qRot: [qr0, qr1],
    vitOut,
    groupIdx: slot.group,
    outRow: slot.outRow,
    outCol: slot.outCol,
    localRow: slot.localRow,
    localCol: slot.localCol,
    localSpatial: slot.spatial,
    llmPos: llmSequencePosition(slot.group),
    neighborhood,
    unshuffleVec,
    projHiddenPre,
    projHiddenAct,
    projOut,
  };
}

/**
 * Loads the bundled photograph, applies official DeepSeek-V4.1-Flash 770x770 padding
 * (Pillow ImageOps.pad equivalent with rgb(127,127,127) border), extracts raw pixel data,
 * and builds compact R/G/B channel preview data URLs for SVG illustrations.
 */
export async function loadVitImageAssets(imageUrl: string): Promise<VitImageAssets> {
  const img = new Image();
  img.decoding = 'async';
  img.src = imageUrl;
  await img.decode();

  const W = VIT_IMAGE.width;
  const H = VIT_IMAGE.height;
  const fullCanvas = document.createElement('canvas');
  fullCanvas.width = W;
  fullCanvas.height = H;
  const ctx = fullCanvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D context unavailable');

  // Official ImageOps.pad(image, (770, 770), color=(127, 127, 127))
  ctx.fillStyle = 'rgb(127, 127, 127)';
  ctx.fillRect(0, 0, W, H);
  const dx = Math.floor((W - img.naturalWidth) / 2);
  const dy = Math.floor((H - img.naturalHeight) / 2);
  ctx.drawImage(img, dx, dy, img.naturalWidth, img.naturalHeight);
  const pixels = ctx.getImageData(0, 0, W, H).data;

  // Compact 220x220 preview canvases for crisp SVG <image> rendering of full RGB + R/G/B plates
  const previewSize = 220;
  const previewCanvas = document.createElement('canvas');
  previewCanvas.width = previewSize;
  previewCanvas.height = previewSize;
  const pCtx = previewCanvas.getContext('2d')!;
  pCtx.drawImage(fullCanvas, 0, 0, previewSize, previewSize);
  const paddedUrl = previewCanvas.toDataURL('image/jpeg', 0.9);
  const previewPixels = pCtx.getImageData(0, 0, previewSize, previewSize).data;

  const channelUrls = [0, 1, 2].map((ch) => {
    const chCanvas = document.createElement('canvas');
    chCanvas.width = previewSize;
    chCanvas.height = previewSize;
    const cCtx = chCanvas.getContext('2d')!;
    const out = cCtx.createImageData(previewSize, previewSize);
    for (let i = 0; i < previewPixels.length; i += 4) {
      out.data[i] = ch === 0 ? previewPixels[i] : 18;
      out.data[i + 1] = ch === 1 ? previewPixels[i + 1] : 18;
      out.data[i + 2] = ch === 2 ? previewPixels[i + 2] : 18;
      out.data[i + 3] = 255;
    }
    cCtx.putImageData(out, 0, 0);
    return chCanvas.toDataURL('image/png');
  }) as [string, string, string];

  return {
    paddedUrl,
    channelUrls,
    pixels,
    ready: true,
  };
}
