import React, { useEffect, useMemo, useRef, useState } from 'react';
import { X } from 'lucide-react';
import { MathTex } from '../../lib';
import { AttnProjVisualizer, EllipsisVectorRow, MhaVisualizer, QkvVisualizer, getDisplaySlots } from './AttentionVisualizers';
import { EmbedVisualizer } from './EmbedVisualizer';
import {
  GeluVisualizer,
  LmHeadVisualizer,
  MlpDownVisualizer,
  MlpUpVisualizer,
  ResidualVisualizer,
} from './MlpAndHeadVisualizers';
import { ForwardTrace, GPT2_SPECS, StageId, layerNormRow } from './engine';

interface DetailDrawerProps {
  trace: ForwardTrace;
  headIdx: number;
  tokenIdx: number;
  temperature: number;
  activeStage: StageId;
  onClose: () => void;
  onSelectToken: (idx: number) => void;
  onSelectHead: (idx: number) => void;
  onChangeTemperature: (t: number) => void;
}

const STAGE_SPEC: Record<
  StageId,
  {
    name: string;
    formulaTex: string;
    formulaNote: string;
    shapeTex: string;
    shapeNote: string;
    params: string;
    paramsCalc: string;
  }
> = {
  tokenize: {
    name: 'BPE Tokenization',
    formulaTex: '\\text{text} \\longrightarrow [\\text{id}_0, \\dots, \\text{id}_{T-1}]',
    formulaNote:
      'Greedily merges frequent byte-level pairs using GPT-2’s fixed 50,257-subword BPE vocabulary, turning raw text into integer token IDs.',
    shapeTex:
      '\\underbrace{\\text{raw string}}_{\\text{variable length}} \\xrightarrow{\\;\\text{BPE merge}\\;} \\underbrace{\\text{token IDs}}_{(T)}',
    shapeNote:
      'A variable-length input string becomes a 1D sequence of T integer token IDs in {0, …, 50,256} (context limit C = 1,024; T = 5 for this prompt).',
    params: '0',
    paramsCalc: 'Deterministic BPE merge table (50,257 entries) — no learnable weights.',
  },
  embed: {
    name: 'Token + Positional Embedding',
    formulaTex: 'x_0[t] = W_{\\mathrm{te}}[\\mathrm{id}_t] + W_{\\mathrm{pe}}[t]',
    formulaNote:
      'Looks up each token’s semantic vector in W_te and adds its learned position vector from W_pe so the attention layers know token order.',
    shapeTex:
      '\\begin{aligned} \\text{Lookup:}\\quad & \\underbrace{\\text{IDs}}_{(T)} \\xrightarrow{\\;W_{\\mathrm{te}}\\, (50257 \\times 768)\\;} \\underbrace{E_{\\mathrm{tok}}}_{(T \\times 768)}, \\qquad \\underbrace{\\text{pos}}_{(T)} \\xrightarrow{\\;W_{\\mathrm{pe}}\\, (1024 \\times 768)\\;} \\underbrace{E_{\\mathrm{pos}}}_{(T \\times 768)} \\\\ \\text{Sum:}\\quad & \\underbrace{E_{\\mathrm{tok}}}_{(T \\times 768)} + \\underbrace{E_{\\mathrm{pos}}}_{(T \\times 768)} = \\underbrace{x_0}_{(T \\times 768)} \\end{aligned}',
    shapeNote:
      'Each of the T token IDs and positions selects one 768-dim row from W_te and W_pe; adding them element-wise gives the initial residual stream x_0 of shape (T × 768).',
    params: '39,383,808 (39.4M)',
    paramsCalc: 'W_te (50,257 × 768 = 38,597,376) + W_pe (1,024 × 768 = 786,432) = 39,383,808.',
  },
  ln1: {
    name: 'Pre-Attention LayerNorm',
    formulaTex: '\\mathrm{LN}_1(x) = \\gamma \\odot \\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\varepsilon}} + \\beta',
    formulaNote:
      'Independently centers and scales each token’s 768-dim vector to zero mean and unit variance, then applies learned per-dimension gain γ and shift β.',
    shapeTex:
      '\\underbrace{x_{\\mathrm{in}}}_{(T \\times 768)} \\xrightarrow{\\;\\text{norm each row}\\;} \\underbrace{\\hat{x}}_{(T \\times 768)} \\odot \\underbrace{\\gamma}_{(768)} + \\underbrace{\\beta}_{(768)} = \\underbrace{\\mathrm{LN}_1(x)}_{(T \\times 768)}',
    shapeNote:
      'Each token row (length 768) is normalized independently, then scaled by γ (768) and shifted by β (768) via broadcasting across all T rows, preserving the (T × 768) shape.',
    params: '1,536 / layer',
    paramsCalc: 'Scale γ (768) + shift β (768) = 1,536 per layer (18,432 across 12 layers).',
  },
  qkv: {
    name: 'Q / K / V Projection',
    formulaTex: '[Q, K, V] = \\mathrm{LN}_1(x)\\, W_{QKV} + b_{QKV}',
    formulaNote:
      'One fused linear projection maps every normalized token into Query, Key, and Value vectors simultaneously, then slices them across 12 parallel heads.',
    shapeTex:
      '\\begin{aligned} \\text{Project:}\\quad & \\underbrace{\\mathrm{LN}_1(x)}_{(T \\times 768)} \\times \\underbrace{W_{QKV}}_{(768 \\times 2304)} + \\underbrace{b_{QKV}}_{(2304)} = \\underbrace{[Q, K, V]}_{(T \\times 2304)} \\\\ \\text{Split:}\\quad & \\underbrace{[Q, K, V]}_{(T \\times 2304)} \\xrightarrow{\\;\\text{split 3 ways, reshape 12 heads}\\;} \\underbrace{Q,\\, K,\\, V}_{\\text{each } (12 \\times T \\times 64)} \\end{aligned}',
    shapeNote:
      'Matrix-multiplying (T × 768) by W_QKV (768 × 2,304) contracts the 768 dimension into (T × 2,304); splitting into Q, K, V (each T × 768) and reshaping 768 = 12 × 64 yields 12 heads of (T × 64).',
    params: '1,771,776 / layer (1.77M)',
    paramsCalc: 'W_QKV (768 × 2,304 = 1,769,472) + b_QKV (2,304) = 1,771,776 per layer (21.26M across 12 layers).',
  },
  attention: {
    name: 'Causal Multi-Head Attention',
    formulaTex: '\\mathrm{Attn}(Q, K, V) = \\mathrm{softmax}\\!\\left(\\frac{Q K^{\\top}}{\\sqrt{d_k}} + M_{\\mathrm{causal}}\\right) V',
    formulaNote:
      'Computes pairwise dot products QKᵀ scaled by 1/√64 = 1/8 to keep variance stable, masks future tokens (j > i) to −∞, normalizes rows with softmax, and averages V.',
    shapeTex:
      '\\begin{aligned} \\text{Scores (per head):}\\quad & \\underbrace{Q_h}_{(T \\times 64)} \\times \\underbrace{K_h^{\\top}}_{(64 \\times T)} = \\underbrace{S_h}_{(T \\times T)} \\xrightarrow{\\;\\text{mask + softmax}\\;} \\underbrace{A_h}_{(T \\times T)} \\\\ \\text{Context (per head):}\\quad & \\underbrace{A_h}_{(T \\times T)} \\times \\underbrace{V_h}_{(T \\times 64)} = \\underbrace{\\mathrm{head}_h}_{(T \\times 64)} \\quad (\\text{12 heads} \\Rightarrow 12 \\times T \\times 64) \\end{aligned}',
    shapeNote:
      'In each head, Q_h (T × 64) × K_hᵀ (64 × T) contracts the 64-dim head axis into a (T × T) attention matrix A_h; multiplying A_h (T × T) × V_h (T × 64) produces a (T × 64) context matrix.',
    params: '0',
    paramsCalc: 'Pure tensor operations (dot products, causal mask, softmax, weighted sum) — no learnable weights.',
  },
  attn_proj: {
    name: 'Output Projection',
    formulaTex: '\\Delta_{\\mathrm{attn}} = \\mathrm{Concat}(\\mathrm{head}_1, \\dots, \\mathrm{head}_{12})\\, W_O + b_O',
    formulaNote:
      'Stitches all 12 head subspaces back together and mixes information across heads via W_O before writing the update into the residual stream.',
    shapeTex:
      '\\begin{aligned} \\text{Concat:}\\quad & \\underbrace{\\mathrm{head}_1, \\dots, \\mathrm{head}_{12}}_{12 \\times (T \\times 64)} \\xrightarrow{\\;\\text{concat}\\;} \\underbrace{H}_{(T \\times 768)} \\\\ \\text{Project:}\\quad & \\underbrace{H}_{(T \\times 768)} \\times \\underbrace{W_O}_{(768 \\times 768)} + \\underbrace{b_O}_{(768)} = \\underbrace{\\Delta_{\\mathrm{attn}}}_{(T \\times 768)} \\end{aligned}',
    shapeNote:
      'Concatenating the 12 head outputs along the feature axis forms input H (T × 768); multiplying H (T × 768) × W_O (768 × 768) + b_O (768) produces the attention update Δ_attn of shape (T × 768).',
    params: '590,592 / layer (0.59M)',
    paramsCalc: 'W_O (768 × 768 = 589,824) + b_O (768) = 590,592 per layer (7.09M across 12 layers).',
  },
  res1: {
    name: 'Residual Addition (Attention)',
    formulaTex: 'h_{\\mathrm{mid}} = x_{\\mathrm{in}} + \\Delta_{\\mathrm{attn}}',
    formulaNote:
      'Adds the attention delta directly onto the untouched residual stream, preserving an unimpeded identity highway for signals and gradients.',
    shapeTex:
      '\\underbrace{x_{\\mathrm{in}}}_{(T \\times 768)} + \\underbrace{\\Delta_{\\mathrm{attn}}}_{(T \\times 768)} = \\underbrace{h_{\\mathrm{mid}}}_{(T \\times 768)}',
    shapeNote:
      'Element-wise addition between the input residual stream x_in (T × 768) and attention update Δ_attn (T × 768), yielding h_mid (T × 768).',
    params: '0',
    paramsCalc: 'Parameter-free element-wise addition.',
  },
  ln2: {
    name: 'Pre-MLP LayerNorm',
    formulaTex: '\\mathrm{LN}_2(h) = \\gamma \\odot \\frac{h - \\mu}{\\sqrt{\\sigma^2 + \\varepsilon}} + \\beta',
    formulaNote:
      'Re-normalizes each token’s updated residual vector to zero mean and unit variance before feeding it into the position-wise MLP.',
    shapeTex:
      '\\underbrace{h_{\\mathrm{mid}}}_{(T \\times 768)} \\xrightarrow{\\;\\text{norm each row}\\;} \\underbrace{\\hat{h}}_{(T \\times 768)} \\odot \\underbrace{\\gamma}_{(768)} + \\underbrace{\\beta}_{(768)} = \\underbrace{\\mathrm{LN}_2(h_{\\mathrm{mid}})}_{(T \\times 768)}',
    shapeNote:
      'Normalizes each token row of h_mid across its 768 dims and applies learned scale γ (768) and shift β (768), keeping the (T × 768) shape intact.',
    params: '1,536 / layer',
    paramsCalc: 'Scale γ (768) + shift β (768) = 1,536 per layer (18,432 across 12 layers).',
  },
  mlp_up: {
    name: 'Feed-Forward Expansion',
    formulaTex: 'z = \\mathrm{LN}_2(h_{\\mathrm{mid}})\\, W_1 + b_1',
    formulaNote:
      'Expands every token independently into a 4× wider hidden space so the MLP has capacity to detect rich nonlinear feature combinations.',
    shapeTex:
      '\\underbrace{\\mathrm{LN}_2(h_{\\mathrm{mid}})}_{(T \\times 768)} \\times \\underbrace{W_1}_{(768 \\times 3072)} + \\underbrace{b_1}_{(3072)} = \\underbrace{z}_{(T \\times 3072)}',
    shapeNote:
      'Multiplying the normalized input (T × 768) by W_1 (768 × 3,072) contracts the 768 axis and expands every token 4× to hidden pre-activation z (T × 3,072).',
    params: '2,362,368 / layer (2.36M)',
    paramsCalc: 'W_1 (768 × 3,072 = 2,359,296) + b_1 (3,072) = 2,362,368 per layer (28.35M across 12 layers).',
  },
  gelu: {
    name: 'GELU Activation',
    formulaTex: '\\mathrm{GELU}(z) \\approx \\frac{z}{2}\\left(1 + \\tanh\\!\\left(\\sqrt{\\frac{2}{\\pi}}(z + 0.044715\\,z^3)\\right)\\right)',
    formulaNote:
      'Smoothly gates each hidden neuron by its Gaussian CDF weight z·Φ(z), passing strong positive activations while softly damping negative ones without ReLU’s sharp corner.',
    shapeTex:
      '\\underbrace{z}_{(T \\times 3072)} \\xrightarrow{\\;\\text{element-wise GELU}\\;} \\underbrace{a}_{(T \\times 3072)}',
    shapeNote:
      'Applies the scalar GELU nonlinearity to every entry of z (T × 3,072) independently, producing activated hidden neurons a (T × 3,072).',
    params: '0',
    paramsCalc: 'Fixed analytic activation function — no learnable weights.',
  },
  mlp_down: {
    name: 'Feed-Forward Projection',
    formulaTex: '\\Delta_{\\mathrm{mlp}} = \\mathrm{GELU}(z)\\, W_2 + b_2',
    formulaNote:
      'Projects the 3,072 activated hidden neurons back down to the 768-dim residual space as an additive feature update for each token.',
    shapeTex:
      '\\underbrace{a}_{(T \\times 3072)} \\times \\underbrace{W_2}_{(3072 \\times 768)} + \\underbrace{b_2}_{(768)} = \\underbrace{\\Delta_{\\mathrm{mlp}}}_{(T \\times 768)}',
    shapeNote:
      'Multiplying activated hidden state a (T × 3,072) by W_2 (3,072 × 768) contracts the 3,072 hidden axis back down to Δ_mlp (T × 768).',
    params: '2,360,064 / layer (2.36M)',
    paramsCalc: 'W_2 (3,072 × 768 = 2,359,296) + b_2 (768) = 2,360,064 per layer (28.32M across 12 layers).',
  },
  res2: {
    name: 'Residual Addition (MLP)',
    formulaTex: 'x_{\\mathrm{out}} = h_{\\mathrm{mid}} + \\Delta_{\\mathrm{mlp}}',
    formulaNote:
      'Adds the MLP update onto the residual stream, completing one Transformer block before handing off to block l + 1.',
    shapeTex:
      '\\underbrace{h_{\\mathrm{mid}}}_{(T \\times 768)} + \\underbrace{\\Delta_{\\mathrm{mlp}}}_{(T \\times 768)} = \\underbrace{x_{\\mathrm{out}}}_{(T \\times 768)}',
    shapeNote:
      'Element-wise sum of h_mid (T × 768) and Δ_mlp (T × 768) gives block output x_out (T × 768), so all 12 blocks stack with identical shapes.',
    params: '0',
    paramsCalc: 'Parameter-free element-wise addition.',
  },
  ln_f: {
    name: 'Final LayerNorm',
    formulaTex: 'y = \\mathrm{LN}_f(x_{12})',
    formulaNote:
      'Because Pre-LN blocks never normalize the residual stream on exit, one final LayerNorm stabilizes activations across all 12 layers before computing logits.',
    shapeTex:
      '\\underbrace{x_{12}}_{(T \\times 768)} \\xrightarrow{\\;\\text{norm each row}\\;} \\underbrace{\\hat{x}_{12}}_{(T \\times 768)} \\odot \\underbrace{\\gamma}_{(768)} + \\underbrace{\\beta}_{(768)} = \\underbrace{y}_{(T \\times 768)}',
    shapeNote:
      'Normalizes each token row of final block output x_12 (T × 768) with final scale γ (768) and shift β (768), outputting y (T × 768).',
    params: '1,536',
    paramsCalc: 'Final scale γ (768) + shift β (768) = 1,536.',
  },
  lm_head: {
    name: 'LM Head & Softmax',
    formulaTex: 'P(w_{T} \\mid w_{<T}) = \\mathrm{softmax}\\!\\left(\\frac{y_{T-1} W_{\\mathrm{te}}^{\\top}}{\\tau}\\right)',
    formulaNote:
      'Scores the last token’s final vector y_{T−1} against every vocabulary embedding via W_teᵀ, divides by temperature τ, and converts logits to next-token probabilities.',
    shapeTex:
      '\\underbrace{y_{T-1}}_{(1 \\times 768)} \\times \\underbrace{W_{\\mathrm{te}}^{\\top}}_{(768 \\times 50257)} = \\underbrace{\\text{logits}}_{(1 \\times 50257)} \\xrightarrow{\\;\\text{softmax}\\;} \\underbrace{P(w_T \\mid w_{<T})}_{(1 \\times 50257)}',
    shapeNote:
      'Multiplying the last token vector y_{T−1} (1 × 768) by transposed embedding matrix W_teᵀ (768 × 50,257) contracts the 768 axis into 50,257 vocabulary logits, then softmax turns them into probabilities.',
    params: '0 extra (Tied W_te · 38.6M)',
    paramsCalc: 'Shares the 50,257 × 768 (38,597,376) Token Embedding matrix W_te (weight tying, no bias).',
  },
};

const CHUNK_TINTS = [
  { bg: 'rgba(15, 114, 138, 0.16)', border: 'rgba(15, 114, 138, 0.45)', fg: '#0B5567' },
  { bg: 'rgba(180, 93, 14, 0.16)', border: 'rgba(180, 93, 14, 0.45)', fg: '#8A4609' },
  { bg: 'rgba(62, 107, 150, 0.16)', border: 'rgba(62, 107, 150, 0.45)', fg: '#2C5073' },
  { bg: 'rgba(74, 107, 93, 0.17)', border: 'rgba(74, 107, 93, 0.45)', fg: '#365246' },
  { bg: 'rgba(109, 76, 125, 0.16)', border: 'rgba(109, 76, 125, 0.45)', fg: '#533860' },
];

/** Intuitive visual showing LayerNorm recentering & rescaling within a single token's 768-dim vector */
const LayerNormShiftVisual: React.FC<{
  raw: number[];
  normed: number[];
  rawMean: number;
  rawStd: number;
  hoverSlot: number | null;
  onHoverSlot: (slot: number | null) => void;
}> = ({ raw, normed, rawMean, rawStd, hoverSlot, onHoverSlot }) => {
  const w = 440;
  const h = 136;
  const pad = 34;
  const maxAbs = Math.max(2.4, ...raw.map(Math.abs), ...normed.map(Math.abs));
  const toX = (v: number) => pad + ((v + maxAbs) / (2 * maxAbs)) * (w - pad * 2);
  const yTop = 42;
  const yBot = 98;

  const slots = getDisplaySlots(raw.length, 768);
  const slotByVecIdx = new Map<number, { slotIdx: number; label: string }>();
  slots.forEach((s) => slotByVecIdx.set(s.vecIdx, { slotIdx: s.slotIdx, label: s.label }));
  const activeVecIdx = hoverSlot !== null ? slots[hoverSlot]?.vecIdx ?? null : null;

  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      className="av-plot-svg"
      style={{ border: '1px solid var(--av-border)' }}
      onMouseLeave={() => onHoverSlot(null)}
    >
      {/* Zero center reference line */}
      <line x1={toX(0)} y1={14} x2={toX(0)} y2={h - 14} stroke="var(--av-border-strong)" strokeDasharray="3 3" strokeWidth={1} />
      <text x={toX(0)} y={12} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9.5 }}>
        0
      </text>

      {/* Top axis: raw input */}
      <line x1={pad} y1={yTop} x2={w - pad} y2={yTop} stroke="var(--av-border)" strokeWidth={1} />
      <text x={10} y={yTop + 3} className="av-svg-label" style={{ fontSize: 9.5 }}>
        In
      </text>
      {/* Raw 1-sigma spread band [mean - std, mean + std] */}
      <rect
        x={toX(rawMean - rawStd)}
        y={yTop - 8}
        width={Math.max(2, toX(rawMean + rawStd) - toX(rawMean - rawStd))}
        height={16}
        fill="var(--av-accent-secondary)"
        fillOpacity={0.14}
      />
      <line x1={toX(rawMean - rawStd)} y1={yTop - 13} x2={toX(rawMean - rawStd)} y2={yTop - 8} stroke="var(--av-accent-secondary)" strokeWidth={1} />
      <line x1={toX(rawMean + rawStd)} y1={yTop - 13} x2={toX(rawMean + rawStd)} y2={yTop - 8} stroke="var(--av-accent-secondary)" strokeWidth={1} />
      <line x1={toX(rawMean)} y1={yTop - 13} x2={toX(rawMean)} y2={yTop + 13} stroke="var(--av-accent-secondary)" strokeWidth={2} />
      <text x={toX(rawMean - rawStd)} y={yTop - 17} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9, fill: 'var(--av-accent-secondary)' }}>
        μ − σ
      </text>
      <text x={toX(rawMean)} y={yTop - 17} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 9.5, fill: 'var(--av-accent-secondary)' }}>
        μ
      </text>
      <text x={toX(rawMean + rawStd)} y={yTop - 17} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9, fill: 'var(--av-accent-secondary)' }}>
        μ + σ
      </text>

      {/* Bottom axis: normalized output */}
      <line x1={pad} y1={yBot} x2={w - pad} y2={yBot} stroke="var(--av-border)" strokeWidth={1} />
      <text x={10} y={yBot + 3} className="av-svg-label" style={{ fontSize: 9.5, fill: 'var(--av-accent-primary)' }}>
        LN
      </text>
      {/* Unit 1-sigma spread band [-1, +1] */}
      <rect
        x={toX(-1)}
        y={yBot - 8}
        width={toX(1) - toX(-1)}
        height={16}
        fill="var(--av-accent-primary)"
        fillOpacity={0.14}
      />
      <line x1={toX(-1)} y1={yBot + 8} x2={toX(-1)} y2={yBot + 13} stroke="var(--av-accent-primary)" strokeWidth={1} />
      <line x1={toX(1)} y1={yBot + 8} x2={toX(1)} y2={yBot + 13} stroke="var(--av-accent-primary)" strokeWidth={1} />
      <line x1={toX(0)} y1={yBot - 13} x2={toX(0)} y2={yBot + 13} stroke="var(--av-accent-primary)" strokeWidth={2} />
      <text x={toX(-1)} y={yBot + 24} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9, fill: 'var(--av-accent-primary)' }}>
        0 − σ
      </text>
      <text x={toX(0)} y={yBot + 24} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 9.5, fill: 'var(--av-accent-primary)' }}>
        0
      </text>
      <text x={toX(1)} y={yBot + 24} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9, fill: 'var(--av-accent-primary)' }}>
        0 + σ
      </text>

      {/* 1. Draw all exact center-to-center connecting trajectories first */}
      {raw.map((v, i) => {
        const x1 = toX(v);
        const x2 = toX(normed[i]);
        const isCanonical = slotByVecIdx.has(i);
        const isHi = activeVecIdx === i;
        return (
          <line
            key={`l-${i}`}
            x1={x1}
            y1={yTop}
            x2={x2}
            y2={yBot}
            stroke={isHi ? 'var(--av-ink)' : 'var(--av-border-strong)'}
            strokeWidth={isHi ? 1.8 : isCanonical ? 1.0 : 0.7}
            opacity={activeVecIdx !== null ? (isHi ? 1 : 0.2) : isCanonical ? 0.9 : 0.38}
          />
        );
      })}

      {/* 2. Draw data points on top so every line terminates dead-center */}
      {raw.map((v, i) => {
        const x1 = toX(v);
        const x2 = toX(normed[i]);
        const slotInfo = slotByVecIdx.get(i);
        const isHi = activeVecIdx === i;
        return (
          <g
            key={`p-${i}`}
            style={{ cursor: slotInfo ? 'pointer' : 'default' }}
            onMouseEnter={slotInfo ? () => onHoverSlot(slotInfo.slotIdx) : undefined}
            opacity={activeVecIdx !== null ? (isHi ? 1 : 0.28) : slotInfo ? 1 : 0.4}
          >
            <circle
              cx={x1}
              cy={yTop}
              r={isHi ? 4.6 : slotInfo ? 3.6 : 2.6}
              fill="var(--av-accent-secondary)"
              stroke={isHi ? 'var(--av-ink)' : '#FFFFFF'}
              strokeWidth={1}
            />
            <circle
              cx={x2}
              cy={yBot}
              r={isHi ? 4.6 : slotInfo ? 3.6 : 2.6}
              fill="var(--av-accent-primary)"
              stroke={isHi ? 'var(--av-ink)' : '#FFFFFF'}
              strokeWidth={1}
            />
            {isHi && slotInfo && (
              <text
                x={(x1 + x2) / 2 + 8}
                y={(yTop + yBot) / 2 + 3}
                className="av-svg-label-strong"
                style={{ fontSize: 9, fill: 'var(--av-ink)' }}
              >
                dim {slotInfo.label}
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );
};

const BpeVisualizer: React.FC<{
  rawText: string;
  tokens: string[];
  tokenIds: number[];
  tokenIdx: number;
  onSelectToken: (idx: number) => void;
}> = ({ rawText, tokens, tokenIds, tokenIdx, onSelectToken }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const activePiece = hoverIdx ?? tokenIdx;

  const tokenRanges = useMemo(() => {
    const ranges: [number, number][] = [];
    let cursor = 0;
    for (const tok of tokens) {
      ranges.push([cursor, cursor + tok.length]);
      cursor += tok.length;
    }
    return ranges;
  }, [tokens]);

  const activeRange = tokenRanges[activePiece];

  return (
    <div className="bpe-flow">
      {/* Tier 1: Plain String */}
      <div className="bpe-tier">
        <span className="av-readout-label">String</span>
        <div className="bpe-raw-box av-mono">
          {rawText.split('').map((ch, idx) => {
            const inRange = activeRange && idx >= activeRange[0] && idx < activeRange[1];
            const tint = CHUNK_TINTS[activePiece % CHUNK_TINTS.length];
            return (
              <span
                key={idx}
                className="bpe-char"
                style={
                  inRange
                    ? {
                        background: tint.bg,
                        borderBottom: `2px solid ${tint.border}`,
                      }
                    : undefined
                }
              >
                {ch}
              </span>
            );
          })}
        </div>
      </div>

      <div className="bpe-arrow av-mono">↓</div>

      {/* Tier 2: Colored Subword Tokens */}
      <div className="bpe-tier">
        <span className="av-readout-label">Tokens</span>
        <div className="bpe-chunks-strip" onMouseLeave={() => setHoverIdx(null)}>
          {tokens.map((piece, i) => {
            const tint = CHUNK_TINTS[i % CHUNK_TINTS.length];
            const isSelected = i === tokenIdx;
            const isHovered = i === hoverIdx;
            const visible = piece.replace(/ /g, '␣');
            return (
              <button
                key={i}
                type="button"
                className={`bpe-chunk av-mono ${isSelected ? 'is-selected' : ''} ${isHovered ? 'is-hovered' : ''}`}
                style={{
                  background: tint.bg,
                  color: tint.fg,
                  boxShadow: isSelected ? `inset 0 0 0 1px ${tint.fg}` : undefined,
                  cursor: 'pointer',
                }}
                onMouseEnter={() => setHoverIdx(i)}
                onClick={() => onSelectToken(i)}
              >
                {visible}
              </button>
            );
          })}
        </div>
      </div>

      <div className="bpe-arrow av-mono">↓</div>

      {/* Tier 3: Token IDs */}
      <div className="bpe-tier">
        <span className="av-readout-label">Token IDs</span>
        <div
          className="bpe-id-row"
          style={{ gridTemplateColumns: `repeat(${tokens.length}, minmax(0, 1fr))` }}
          onMouseLeave={() => setHoverIdx(null)}
        >
          {tokens.map((tok, i) => {
            const tint = CHUNK_TINTS[i % CHUNK_TINTS.length];
            const isSelected = i === tokenIdx;
            const isHighlighted = i === activePiece;
            return (
              <button
                key={i}
                type="button"
                className={`bpe-id-card ${isSelected ? 'is-active' : ''}`}
                style={{
                  borderColor: isSelected || isHighlighted ? tint.fg : 'var(--av-border-strong)',
                  background: isSelected ? tint.bg : 'var(--av-bg)',
                }}
                onMouseEnter={() => setHoverIdx(i)}
                onClick={() => onSelectToken(i)}
              >
                <span className="av-mono" style={{ fontSize: 10, color: 'var(--av-ink-subtle)' }}>
                  pos {i}
                </span>
                <span className="av-mono bpe-id-num" style={{ color: isSelected ? tint.fg : 'var(--av-ink)' }}>
                  {tokenIds[i]}
                </span>
                <span className="av-mono" style={{ fontSize: 10.5, color: tint.fg }}>
                  {tok.replace(/ /g, '␣')}
                </span>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};

export const DetailDrawer: React.FC<DetailDrawerProps> = ({
  trace,
  headIdx,
  tokenIdx,
  temperature,
  activeStage,
  onClose,
  onSelectToken,
  onSelectHead,
  onChangeTemperature,
}) => {
  const [hoverDim, setHoverDim] = useState<number | null>(null);
  const bodyRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (bodyRef.current) {
      bodyRef.current.scrollTop = 0;
    }
  }, [activeStage]);

  const spec = STAGE_SPEC[activeStage];
  const layer = trace.layers[0];
  const tokens = trace.preset.tokens;
  const activeTok = tokens[tokenIdx];

  return (
    <aside className="detail-drawer">
      {/* Compact Header with inline Token Selector */}
      <div className="drawer-header">
        <div className="drawer-header-inner">
          <div className="drawer-title-group">
            <h2 className="drawer-title">{spec.name}</h2>
          </div>

          <div className="drawer-header-right">
            <div className="gpt-token-strip" role="group" aria-label="Tokens">
              {tokens.map((tok, i) => (
                <button
                  key={i}
                  type="button"
                  className={`gpt-tok-pill av-mono ${i === tokenIdx ? 'is-active' : ''}`}
                  onClick={() => onSelectToken(i)}
                >
                  {tok.replace(/ /g, '␣')}
                </button>
              ))}
            </div>
            <button type="button" className="drawer-close" onClick={onClose} aria-label="Close">
              <X size={16} strokeWidth={1.75} />
            </button>
          </div>
        </div>
      </div>

      {/* PRIMARY STAGE: Intuitive Visual Illustrations FIRST */}
      <div ref={bodyRef} className="drawer-body">
        {/* Head Selector ONLY inside MHA (where QKV has already split 768 -> 12 × 64 heads) */}
        {activeStage === 'attention' && (
          <div className="drawer-block">
            <div className="drawer-section-head">
              <span className="av-readout-label">12 parallel heads (from QKV split · 64 dims each)</span>
              <span className="av-mono" style={{ fontSize: 11.5, color: 'var(--av-accent-primary)' }}>
                Head {headIdx + 1}
              </span>
            </div>
            <div className="gpt-head-grid">
              {layer.heads.map((h) => (
                <button
                  key={h.headIdx}
                  type="button"
                  className={`av-btn av-mono ${h.headIdx === headIdx ? 'is-active' : ''}`}
                  style={{ padding: '5px 4px', fontSize: 11 }}
                  onClick={() => onSelectHead(h.headIdx)}
                >
                  {h.headIdx + 1}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* 1. Tokenize */}
        {activeStage === 'tokenize' && (
          <div className="drawer-block">
            <BpeVisualizer
              rawText={trace.preset.label}
              tokens={tokens}
              tokenIds={trace.preset.tokenIds}
              tokenIdx={tokenIdx}
              onSelectToken={onSelectToken}
            />
          </div>
        )}

        {/* 2. Embed */}
        {activeStage === 'embed' && (
          <div className="drawer-block">
            <EmbedVisualizer trace={trace} tokenIdx={tokenIdx} onSelectToken={onSelectToken} />
          </div>
        )}

        {/* 3, 8, 13. LayerNorms */}
        {(activeStage === 'ln1' || activeStage === 'ln2' || activeStage === 'ln_f') && (() => {
          const inputVec =
            activeStage === 'ln1'
              ? layer.xIn[tokenIdx]
              : activeStage === 'ln2'
                ? layer.res1[tokenIdx]
                : trace.layers[GPT2_SPECS.nLayers - 1].res2[tokenIdx];
          const inSource =
            activeStage === 'ln1'
              ? 'from Embed (x₀)'
              : activeStage === 'ln2'
                ? 'from Res1 (h_mid)'
                : 'from Block 12 (x₁₂)';
          const outTarget =
            activeStage === 'ln1'
              ? 'to QKV'
              : activeStage === 'ln2'
                ? 'to FC₁'
                : 'to LM Head';
          const outLabel =
            activeStage === 'ln1' ? 'LN₁(x)' : activeStage === 'ln2' ? 'LN₂(h)' : 'y = LN_f';
          const stats = layerNormRow(inputVec);
          const outStats = layerNormRow(stats.out);
          return (
            <div className="stage-flow" onMouseLeave={() => setHoverDim(null)}>
              <div className="stage-io-block">
                <div className="drawer-section-head">
                  <span className="av-readout-label">
                    Input · "{activeTok.replace(/ /g, '␣')}" {inSource}
                  </span>
                  <span className="av-mono stage-dim-tag">1 token × 768 dims</span>
                </div>
                <EllipsisVectorRow
                  label="In"
                  values={inputVec}
                  totalDim={768}
                  showHeaders
                  highlightSlot={hoverDim}
                  onHoverSlot={setHoverDim}
                />
                <div className="gpt-vec-stat">
                  <MathTex tex={`\\mu = ${stats.mean.toFixed(2)}, \\quad \\sigma = ${stats.std.toFixed(2)}`} />
                </div>
              </div>

              <div className="stage-visual-block">
                <div className="drawer-section-head">
                  <span className="av-readout-label">
                    Recenter &amp; rescale within "{activeTok.replace(/ /g, '␣')}"
                  </span>
                  <span className="av-mono stage-dim-tag">normalized across all 768 dims</span>
                </div>
                <LayerNormShiftVisual
                  raw={inputVec}
                  normed={stats.out}
                  rawMean={stats.mean}
                  rawStd={stats.std}
                  hoverSlot={hoverDim}
                  onHoverSlot={setHoverDim}
                />
              </div>

              <div className="stage-io-block">
                <div className="drawer-section-head">
                  <span className="av-readout-label">Output · {outTarget}</span>
                  <span className="av-mono stage-dim-tag">768 dims · μ=0, σ=1</span>
                </div>
                <EllipsisVectorRow
                  label={outLabel}
                  values={stats.out}
                  totalDim={768}
                  showHeaders
                  highlightSlot={hoverDim}
                  onHoverSlot={setHoverDim}
                  accentLabel
                />
                <div className="gpt-vec-stat is-primary">
                  <MathTex tex={`\\mu = ${outStats.mean.toFixed(2)}, \\quad \\sigma = ${outStats.std.toFixed(2)}`} />
                </div>
              </div>
            </div>
          );
        })()}

        {/* 4. QKV */}
        {activeStage === 'qkv' && (
          <QkvVisualizer
            trace={trace}
            headIdx={headIdx}
            tokenIdx={tokenIdx}
            onSelectHead={onSelectHead}
          />
        )}

        {/* 5. Causal Attention */}
        {activeStage === 'attention' && (
          <MhaVisualizer
            trace={trace}
            headIdx={headIdx}
            tokenIdx={tokenIdx}
            onSelectToken={onSelectToken}
          />
        )}

        {/* 6. Attention Output Projection (W_O) */}
        {activeStage === 'attn_proj' && (
          <AttnProjVisualizer
            trace={trace}
            headIdx={headIdx}
            tokenIdx={tokenIdx}
            onSelectHead={onSelectHead}
          />
        )}

        {/* 7 & 12. Residual Additions */}
        {(activeStage === 'res1' || activeStage === 'res2') && (
          <ResidualVisualizer trace={trace} tokenIdx={tokenIdx} kind={activeStage} />
        )}

        {/* 9. MLP Expansion (FC1) */}
        {activeStage === 'mlp_up' && (
          <MlpUpVisualizer trace={trace} tokenIdx={tokenIdx} />
        )}

        {/* 10. GELU Activation */}
        {activeStage === 'gelu' && (
          <GeluVisualizer trace={trace} tokenIdx={tokenIdx} />
        )}

        {/* 11. MLP Down Projection (FC2) */}
        {activeStage === 'mlp_down' && (
          <MlpDownVisualizer trace={trace} tokenIdx={tokenIdx} />
        )}

        {/* 14. LM Head */}
        {activeStage === 'lm_head' && (
          <LmHeadVisualizer
            trace={trace}
            temperature={temperature}
            onChangeTemperature={onChangeTemperature}
          />
        )}

        {/* Scrollable Mathematical & Architectural Reference (flows naturally below visuals) */}
        <section className="drawer-notes" aria-label="Mathematical notes">
          <div className="drawer-note-item">
            <span className="av-readout-label">Formula</span>
            <div className="drawer-note-formula">
              <MathTex tex={spec.formulaTex} display />
            </div>
            <p className="drawer-note-desc">{spec.formulaNote}</p>
          </div>

          <div className="drawer-note-item">
            <span className="av-readout-label">Dimensions</span>
            <div className="drawer-shape">
              <MathTex tex={spec.shapeTex} display />
            </div>
            <p className="drawer-note-desc">{spec.shapeNote}</p>
          </div>

          <div className="drawer-note-item">
            <span className="av-readout-label">Parameters count</span>
            <div className="drawer-note-val">{spec.params}</div>
            <p className="drawer-note-desc drawer-note-calc">{spec.paramsCalc}</p>
          </div>
        </section>
      </div>
    </aside>
  );
};
