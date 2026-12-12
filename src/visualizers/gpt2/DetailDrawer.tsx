import React, { useMemo, useState } from 'react';
import { DistributionBars, MathTex, Readout, ReadoutGroup, Slider } from '../../lib';
import { EmbedVisualizer } from './EmbedVisualizer';
import { activationFill } from './VerticalBackbone';
import { ForwardTrace, GPT2_SPECS, StageId, gelu, layerNormRow } from './engine';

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
    shapeTex: string;
    params: string;
  }
> = {
  tokenize: {
    name: 'BPE Tokenization',
    formulaTex: '\\text{text} \\longrightarrow [\\text{id}_0, \\dots, \\text{id}_{T-1}]',
    shapeTex: '\\text{str} \\to \\{0, \\dots, 50256\\}^T',
    params: '0',
  },
  embed: {
    name: 'Token + Positional Embedding',
    formulaTex: 'x_0[t] = W_{\\mathrm{te}}[\\mathrm{id}_t] + W_{\\mathrm{pe}}[t]',
    shapeTex: '\\mathbb{Z}^T \\to \\mathbb{R}^{T \\times 768}',
    params: '39.4M',
  },
  ln1: {
    name: 'Pre-Attention LayerNorm',
    formulaTex: '\\mathrm{LN}_1(x) = \\gamma \\odot \\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\varepsilon}} + \\beta',
    shapeTex: '\\mathbb{R}^{T \\times 768} \\to \\mathbb{R}^{T \\times 768}',
    params: '1,536 / layer',
  },
  qkv: {
    name: 'Q / K / V Projection',
    formulaTex: '[Q, K, V] = \\mathrm{LN}_1(x)\\, W_{QKV} + b_{QKV}',
    shapeTex: '\\mathbb{R}^{T \\times 768} \\to 3 \\times \\mathbb{R}^{12 \\times T \\times 64}',
    params: '1.77M / layer',
  },
  attention: {
    name: 'Causal Multi-Head Attention',
    formulaTex: '\\mathrm{Attn}(Q, K, V) = \\mathrm{softmax}\\!\\left(\\frac{Q K^{\\top}}{\\sqrt{d_k}} + M_{\\mathrm{causal}}\\right) V',
    shapeTex: '\\mathbb{R}^{12 \\times T \\times T} \\to \\mathbb{R}^{12 \\times T \\times 64}',
    params: '0',
  },
  attn_proj: {
    name: 'Output Projection',
    formulaTex: '\\Delta_{\\mathrm{attn}} = \\mathrm{Concat}(\\mathrm{head}_1, \\dots, \\mathrm{head}_{12})\\, W_O',
    shapeTex: '\\mathbb{R}^{12 \\times T \\times 64} \\to \\mathbb{R}^{T \\times 768}',
    params: '0.59M / layer',
  },
  res1: {
    name: 'Residual Addition (Attention)',
    formulaTex: 'h_{\\mathrm{mid}} = x_{\\mathrm{in}} + \\Delta_{\\mathrm{attn}}',
    shapeTex: '\\mathbb{R}^{T \\times 768} + \\mathbb{R}^{T \\times 768}',
    params: '0',
  },
  ln2: {
    name: 'Pre-MLP LayerNorm',
    formulaTex: '\\mathrm{LN}_2(h) = \\gamma \\odot \\frac{h - \\mu}{\\sqrt{\\sigma^2 + \\varepsilon}} + \\beta',
    shapeTex: '\\mathbb{R}^{T \\times 768} \\to \\mathbb{R}^{T \\times 768}',
    params: '1,536 / layer',
  },
  mlp_up: {
    name: 'Feed-Forward Expansion',
    formulaTex: 'z = \\mathrm{LN}_2(h_{\\mathrm{mid}})\\, W_1 + b_1',
    shapeTex: '\\mathbb{R}^{T \\times 768} \\to \\mathbb{R}^{T \\times 3072}',
    params: '2.36M / layer',
  },
  gelu: {
    name: 'GELU Activation',
    formulaTex: '\\mathrm{GELU}(z) \\approx \\frac{z}{2}\\left(1 + \\tanh\\!\\left(\\sqrt{\\frac{2}{\\pi}}(z + 0.044715\\,z^3)\\right)\\right)',
    shapeTex: '\\mathbb{R}^{T \\times 3072} \\to \\mathbb{R}^{T \\times 3072}',
    params: '0',
  },
  mlp_down: {
    name: 'Feed-Forward Projection',
    formulaTex: '\\Delta_{\\mathrm{mlp}} = \\mathrm{GELU}(z)\\, W_2 + b_2',
    shapeTex: '\\mathbb{R}^{T \\times 3072} \\to \\mathbb{R}^{T \\times 768}',
    params: '2.36M / layer',
  },
  res2: {
    name: 'Residual Addition (MLP)',
    formulaTex: 'x_{\\mathrm{out}} = h_{\\mathrm{mid}} + \\Delta_{\\mathrm{mlp}}',
    shapeTex: '\\mathbb{R}^{T \\times 768} + \\mathbb{R}^{T \\times 768}',
    params: '0',
  },
  ln_f: {
    name: 'Final LayerNorm',
    formulaTex: 'y = \\mathrm{LN}_f(x_{12})',
    shapeTex: '\\mathbb{R}^{T \\times 768} \\to \\mathbb{R}^{T \\times 768}',
    params: '1,536',
  },
  lm_head: {
    name: 'LM Head & Softmax',
    formulaTex: 'P(w_{T} \\mid w_{<T}) = \\mathrm{softmax}\\!\\left(\\frac{y_{T-1} W_{\\mathrm{te}}^{\\top}}{\\tau}\\right)',
    shapeTex: '\\mathbb{R}^{768} \\to \\mathbb{R}^{50257}',
    params: 'Tied W_te',
  },
};

const CHUNK_TINTS = [
  { bg: 'rgba(15, 114, 138, 0.16)', border: 'rgba(15, 114, 138, 0.45)', fg: '#0B5567' },
  { bg: 'rgba(180, 93, 14, 0.16)', border: 'rgba(180, 93, 14, 0.45)', fg: '#8A4609' },
  { bg: 'rgba(62, 107, 150, 0.16)', border: 'rgba(62, 107, 150, 0.45)', fg: '#2C5073' },
  { bg: 'rgba(74, 107, 93, 0.17)', border: 'rgba(74, 107, 93, 0.45)', fg: '#365246' },
  { bg: 'rgba(109, 76, 125, 0.16)', border: 'rgba(109, 76, 125, 0.45)', fg: '#533860' },
];

const VectorRow: React.FC<{
  label: string;
  values: number[];
  highlightIdx?: number | null;
  onHover?: (i: number | null) => void;
}> = ({ label, values, highlightIdx, onHover }) => (
  <div className="gpt-vec-row">
    <span className="gpt-vec-label av-mono">{label}</span>
    <div className="gpt-vec-cells">
      {values.map((v, i) => {
        const { color, opacity } = activationFill(v);
        const isHi = highlightIdx === i;
        return (
          <div
            key={i}
            className={`gpt-cell av-mono ${isHi ? 'is-hi' : ''}`}
            onMouseEnter={() => onHover?.(i)}
            style={{
              backgroundColor: color,
              backgroundImage: `linear-gradient(rgba(255,255,255,${(1 - opacity * 0.45).toFixed(2)}), rgba(255,255,255,${(1 - opacity * 0.45).toFixed(2)}))`,
            }}
          >
            {v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2)}
          </div>
        );
      })}
    </div>
  </div>
);

/** Intuitive visual showing LayerNorm recentering & rescaling scattered values to 0-mean, unit-std */
const LayerNormShiftVisual: React.FC<{
  raw: number[];
  normed: number[];
  rawMean: number;
  rawStd: number;
  hoverDim: number | null;
  onHoverDim: (d: number | null) => void;
}> = ({ raw, normed, rawMean, rawStd, hoverDim, onHoverDim }) => {
  const w = 440;
  const h = 132;
  const pad = 34;
  const maxAbs = Math.max(2.4, ...raw.map(Math.abs), ...normed.map(Math.abs));
  const toX = (v: number) => pad + ((v + maxAbs) / (2 * maxAbs)) * (w - pad * 2);
  const yTop = 40;
  const yBot = 96;

  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      className="av-plot-svg"
      style={{ border: '1px solid var(--av-border)' }}
      onMouseLeave={() => onHoverDim(null)}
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
        const isHi = hoverDim === i;
        return (
          <line
            key={`l-${i}`}
            x1={x1}
            y1={yTop}
            x2={x2}
            y2={yBot}
            stroke={isHi ? 'var(--av-ink)' : 'var(--av-border-strong)'}
            strokeWidth={isHi ? 1.6 : 0.9}
            opacity={hoverDim !== null && !isHi ? 0.35 : 1}
          />
        );
      })}

      {/* 2. Draw data points on top so every line terminates dead-center */}
      {raw.map((v, i) => {
        const x1 = toX(v);
        const x2 = toX(normed[i]);
        const isHi = hoverDim === i;
        return (
          <g
            key={`p-${i}`}
            style={{ cursor: 'default' }}
            onMouseEnter={() => onHoverDim(i)}
            opacity={hoverDim !== null && !isHi ? 0.45 : 1}
          >
            <circle
              cx={x1}
              cy={yTop}
              r={isHi ? 4.4 : 3.4}
              fill="var(--av-accent-secondary)"
              stroke="#FFFFFF"
              strokeWidth={1}
            />
            <circle
              cx={x2}
              cy={yBot}
              r={isHi ? 4.4 : 3.4}
              fill="var(--av-accent-primary)"
              stroke="#FFFFFF"
              strokeWidth={1}
            />
          </g>
        );
      })}
    </svg>
  );
};

/** Visual 1 -> 3 linear split illustration for Q / K / V projection */
const QkvSplitVisual: React.FC<{
  input: number[];
  q: number[];
  k: number[];
  v: number[];
}> = ({ input, q, k, v }) => {
  const w = 440;
  const h = 114;
  const drawStrip = (x: number, y: number, sw: number, sh: number, vals: number[]) => {
    const cw = sw / vals.length;
    return (
      <g>
        {vals.map((val, i) => {
          const { color, opacity } = activationFill(val);
          return (
            <rect
              key={i}
              x={x + i * cw + 0.5}
              y={y}
              width={Math.max(1, cw - 1)}
              height={sh}
              fill={color}
              fillOpacity={opacity}
            />
          );
        })}
        <rect x={x} y={y} width={sw} height={sh} fill="none" stroke="var(--av-border-strong)" strokeWidth={0.8} />
      </g>
    );
  };

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="av-plot-svg" style={{ border: '1px solid var(--av-border)' }}>
      {/* Input vector on left */}
      <text x={18} y={38} className="av-svg-label">
        LN₁(x)
      </text>
      {drawStrip(18, 46, 112, 22, input)}

      {/* Fan-out projection branches */}
      {[
        { label: 'W_Q', out: 'Q', y: 20, vals: q },
        { label: 'W_K', out: 'K', y: 56, vals: k },
        { label: 'W_V', out: 'V', y: 92, vals: v },
      ].map((b) => (
        <g key={b.out}>
          <path
            d={`M 130 57 C 174 57, 174 ${b.y}, 216 ${b.y}`}
            fill="none"
            stroke="var(--av-border-strong)"
            strokeWidth={1.2}
          />
          <rect x={218} y={b.y - 11} width={44} height={22} fill="var(--av-surface)" stroke="var(--av-border-strong)" strokeWidth={0.9} />
          <text x={240} y={b.y + 3.5} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10 }}>
            {b.label}
          </text>
          <line x1={262} y1={b.y} x2={288} y2={b.y} stroke="var(--av-accent-primary)" strokeWidth={1.2} />
          <text x={294} y={b.y + 3.5} className="av-svg-label-strong" style={{ fill: 'var(--av-accent-primary)', fontSize: 10.5 }}>
            {b.out}
          </text>
          {drawStrip(314, b.y - 9, 108, 18, b.vals)}
        </g>
      ))}
    </svg>
  );
};

const GeluCurveVisual: React.FC<{ preValues: number[]; postValues: number[] }> = ({
  preValues,
  postValues,
}) => {
  const w = 440;
  const h = 136;
  const toX = (x: number) => ((x + 3) / 6) * w;
  const toY = (y: number) => h - ((y + 0.8) / 3.8) * h;

  const curvePath = useMemo(() => {
    const pts: string[] = [];
    for (let i = 0; i <= 80; i++) {
      const x = -3 + (i / 80) * 6;
      const y = gelu(x);
      pts.push(`${i === 0 ? 'M' : 'L'} ${toX(x).toFixed(1)} ${toY(y).toFixed(1)}`);
    }
    return pts.join(' ');
  }, []);

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="av-plot-svg" style={{ border: '1px solid var(--av-border)' }}>
      <line x1={0} y1={toY(0)} x2={w} y2={toY(0)} stroke="var(--av-border-strong)" strokeWidth={1} />
      <line x1={toX(0)} y1={0} x2={toX(0)} y2={h} stroke="var(--av-border-strong)" strokeWidth={1} />
      <line
        x1={toX(-0.8)}
        y1={toY(-0.8)}
        x2={toX(3)}
        y2={toY(3)}
        stroke="var(--av-border-strong)"
        strokeDasharray="3 3"
        strokeWidth={1}
      />
      <path d={curvePath} fill="none" stroke="var(--av-accent-primary)" strokeWidth={1.8} />
      {preValues.slice(0, 12).map((pre, i) => {
        const clamped = Math.max(-2.9, Math.min(2.9, pre));
        const post = postValues[i];
        return (
          <circle
            key={i}
            cx={toX(clamped)}
            cy={toY(post)}
            r={3.4}
            fill={pre >= 0 ? 'var(--av-accent-primary)' : 'var(--av-accent-secondary)'}
            stroke="#FFFFFF"
            strokeWidth={1}
          />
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
                  boxShadow: isSelected ? `inset 0 -2.5px 0 ${tint.fg}` : undefined,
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
  const [hoverCell, setHoverCell] = useState<{ r: number; c: number } | null>(null);

  const spec = STAGE_SPEC[activeStage];
  const layer = trace.layers[0];
  const head = layer.heads[headIdx];
  const tokens = trace.preset.tokens;
  const activeTok = tokens[tokenIdx];

  return (
    <aside className="detail-drawer">
      {/* Compact Header */}
      <div className="drawer-header">
        <div className="drawer-title-group">
          <h2 className="drawer-title">{spec.name}</h2>
          <span className="av-mono" style={{ fontSize: 11.5, color: 'var(--av-accent-primary)' }}>
            "{activeTok.replace(/ /g, '␣')}"
          </span>
        </div>
        <button type="button" className="drawer-close av-mono" onClick={onClose} aria-label="Close">
          ×
        </button>
      </div>

      {/* PRIMARY STAGE: Intuitive Visual Illustrations FIRST */}
      <div className="drawer-body">
        {/* Head Selector when inspecting QKV or MHA */}
        {(activeStage === 'qkv' || activeStage === 'attention') && (
          <div className="drawer-block">
            <div className="drawer-section-head">
              <span className="av-readout-label">Attention head</span>
              <span className="av-mono" style={{ fontSize: 11.5, color: 'var(--av-accent-primary)' }}>
                Head {headIdx + 1} ({head.role})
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
          const stats = layerNormRow(inputVec);
          const outStats = layerNormRow(stats.out);
          return (
            <>
              <div className="drawer-block">
                <span className="av-readout-label">Recenter & rescale</span>
                <LayerNormShiftVisual
                  raw={inputVec}
                  normed={stats.out}
                  rawMean={stats.mean}
                  rawStd={stats.std}
                  hoverDim={hoverDim}
                  onHoverDim={setHoverDim}
                />
              </div>
              <div className="drawer-block gpt-vec-stack" onMouseLeave={() => setHoverDim(null)}>
                <VectorRow label="In" values={inputVec} highlightIdx={hoverDim} onHover={setHoverDim} />
                <div className="gpt-vec-stat">
                  <MathTex tex={`\\mu = ${stats.mean.toFixed(2)}, \\quad \\sigma = ${stats.std.toFixed(2)}`} />
                </div>
                <div className="gpt-vec-divider" />
                <VectorRow label="LN" values={stats.out} highlightIdx={hoverDim} onHover={setHoverDim} />
                <div className="gpt-vec-stat is-primary">
                  <MathTex tex={`\\mu = ${outStats.mean.toFixed(2)}, \\quad \\sigma = ${outStats.std.toFixed(2)}`} />
                </div>
              </div>
            </>
          );
        })()}

        {/* 4. QKV */}
        {activeStage === 'qkv' && (
          <>
            <div className="drawer-block">
              <span className="av-readout-label">Linear split</span>
              <QkvSplitVisual
                input={layer.ln1[tokenIdx]}
                q={head.q[tokenIdx]}
                k={head.k[tokenIdx]}
                v={head.v[tokenIdx]}
              />
            </div>
            <div className="drawer-block gpt-vec-stack" onMouseLeave={() => setHoverDim(null)}>
              <VectorRow label="Query" values={head.q[tokenIdx]} highlightIdx={hoverDim} onHover={setHoverDim} />
              <VectorRow label="Key" values={head.k[tokenIdx]} highlightIdx={hoverDim} onHover={setHoverDim} />
              <VectorRow label="Value" values={head.v[tokenIdx]} highlightIdx={hoverDim} onHover={setHoverDim} />
            </div>
          </>
        )}

        {/* 5. Causal Attention */}
        {activeStage === 'attention' && (() => {
          let defaultCol = 0;
          head.weights[tokenIdx].forEach((w, idx) => {
            if (idx <= tokenIdx && w > head.weights[tokenIdx][defaultCol]) defaultCol = idx;
          });
          const inspected = hoverCell ?? { r: tokenIdx, c: defaultCol };
          const inspectedMasked = inspected.c > inspected.r;
          return (
            <>
              <div className="drawer-block">
                <span className="av-readout-label">Causal weights</span>
                <div
                  onMouseLeave={() => setHoverCell(null)}
                  style={{
                    display: 'grid',
                    gridTemplateColumns: `clamp(48px, 12vw, 68px) repeat(${tokens.length}, 1fr)`,
                    gap: 4,
                    alignItems: 'center',
                  }}
                >
                  <div />
                  {tokens.map((t, c) => (
                    <div key={c} className="av-mono" style={{ fontSize: 10.5, textAlign: 'center', color: 'var(--av-ink-subtle)' }}>
                      {t.replace(/ /g, '␣')}
                    </div>
                  ))}
                  {tokens.map((rTok, r) => (
                    <React.Fragment key={r}>
                      <button
                        type="button"
                        onClick={() => onSelectToken(r)}
                        className="av-mono"
                        style={{
                          border: 'none',
                          background: 'transparent',
                          textAlign: 'left',
                          fontSize: 11,
                          padding: 0,
                          cursor: 'pointer',
                          color: r === tokenIdx ? 'var(--av-accent-primary)' : 'var(--av-ink-muted)',
                          fontWeight: r === tokenIdx ? 600 : 400,
                        }}
                      >
                        {rTok.replace(/ /g, '␣')}
                      </button>
                      {head.weights[r].map((w, c) => {
                        const masked = c > r;
                        const isInspected = inspected.r === r && inspected.c === c;
                        return (
                          <div
                            key={`${r}-${c}`}
                            onMouseEnter={() => setHoverCell({ r, c })}
                            onClick={() => onSelectToken(r)}
                            className="av-mono"
                            style={{
                              height: 34,
                              display: 'flex',
                              alignItems: 'center',
                              justifyContent: 'center',
                              fontSize: 10.5,
                              cursor: 'pointer',
                              border: isInspected
                                ? '1.5px solid var(--av-ink)'
                                : r === tokenIdx && !masked
                                  ? '1px solid var(--av-accent-primary)'
                                  : '1px solid var(--av-border)',
                              background: masked
                                ? 'var(--av-surface)'
                                : `rgba(15, 114, 138, ${(0.08 + w * 0.78).toFixed(2)})`,
                              color: masked
                                ? 'var(--av-ink-subtle)'
                                : w > 0.55
                                  ? '#FFFFFF'
                                  : 'var(--av-ink)',
                            }}
                          >
                            {masked ? '−∞' : `${(w * 100).toFixed(0)}%`}
                          </div>
                        );
                      })}
                    </React.Fragment>
                  ))}
                </div>

                <div className="drawer-calc drawer-calc--fixed">
                  {inspectedMasked ? (
                    <MathTex
                      tex={`M_{${inspected.r},${inspected.c}} = -\\infty \\;\\Rightarrow\\; \\alpha_{${inspected.r},${inspected.c}} = 0\\%`}
                    />
                  ) : (
                    <MathTex
                      tex={`\\frac{q_{${inspected.r}} \\cdot k_{${inspected.c}}}{\\sqrt{d_k}} = ${head.scores[inspected.r][inspected.c].toFixed(2)} \\;\\Rightarrow\\; \\alpha_{${inspected.r},${inspected.c}} = ${(head.weights[inspected.r][inspected.c] * 100).toFixed(1)}\\%`}
                    />
                  )}
                </div>
              </div>

              <div className="drawer-block">
                <DistributionBars
                  title={`Query "${activeTok.replace(/ /g, '␣')}"`}
                  items={tokens.map((t, i) => ({
                    label: t.replace(/ /g, '␣'),
                    value: head.weights[tokenIdx][i],
                    accent: i === tokenIdx ? 'secondary' : 'primary',
                  }))}
                  highlightedIndex={inspectedMasked ? null : inspected.c}
                />
              </div>
            </>
          );
        })()}

        {/* 6 & 11. Projections */}
        {(activeStage === 'attn_proj' || activeStage === 'mlp_down') && (
          <div className="drawer-block gpt-vec-stack" onMouseLeave={() => setHoverDim(null)}>
            <span className="av-readout-label">Sub-layer delta</span>
            <VectorRow
              label={activeStage === 'attn_proj' ? 'Delta Attn' : 'Delta MLP'}
              values={activeStage === 'attn_proj' ? layer.attnOut[tokenIdx] : layer.mlpOut[tokenIdx]}
              highlightIdx={hoverDim}
              onHover={setHoverDim}
            />
          </div>
        )}

        {/* 7 & 12. Residual Additions + 12-Layer Norm Progression */}
        {(activeStage === 'res1' || activeStage === 'res2') && (() => {
          const base = activeStage === 'res1' ? layer.xIn[tokenIdx] : layer.res1[tokenIdx];
          const delta = activeStage === 'res1' ? layer.attnOut[tokenIdx] : layer.mlpOut[tokenIdx];
          const out = activeStage === 'res1' ? layer.res1[tokenIdx] : layer.res2[tokenIdx];
          const maxNorm = Math.max(...trace.layers.map((l) => l.meanNormOut));
          const d = hoverDim ?? 0;
          return (
            <>
              <div className="drawer-block gpt-vec-stack" onMouseLeave={() => setHoverDim(null)}>
                <span className="av-readout-label">Residual merge</span>
                <VectorRow label={activeStage === 'res1' ? 'Stream' : 'Mid'} values={base} highlightIdx={d} onHover={setHoverDim} />
                <VectorRow label={activeStage === 'res1' ? '+ Attn' : '+ MLP'} values={delta} highlightIdx={d} onHover={setHoverDim} />
                <div className="gpt-vec-divider" />
                <VectorRow label="= Out" values={out} highlightIdx={d} onHover={setHoverDim} />
                <div className="drawer-calc drawer-calc--fixed">
                  <MathTex
                    tex={`\\text{dim}[${d}]: ${base[d].toFixed(3)} + (${delta[d].toFixed(3)}) = ${out[d].toFixed(3)}`}
                  />
                </div>
              </div>

              <div className="drawer-block">
                <span className="av-readout-label">Residual magnitude across 12 blocks</span>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(12, 1fr)', gap: 5, alignItems: 'end', height: 64 }}>
                  {trace.layers.map((l) => {
                    const pct = (l.meanNormOut / maxNorm) * 100;
                    return (
                      <div key={l.layerIdx} style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 4 }}>
                        <div
                          style={{
                            width: '100%',
                            height: `${Math.max(10, pct * 0.46)}px`,
                            background: 'var(--av-accent-primary)',
                            opacity: 0.35 + (l.layerIdx / 11) * 0.65,
                          }}
                          title={`Block ${l.layerIdx + 1}: ${l.meanNormOut.toFixed(2)}`}
                        />
                        <span className="av-mono" style={{ fontSize: 10, color: 'var(--av-ink-subtle)' }}>
                          {l.layerIdx + 1}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </>
          );
        })()}

        {/* 9 & 10. MLP Up / GELU */}
        {(activeStage === 'mlp_up' || activeStage === 'gelu') && (
          <>
            <div className="drawer-block">
              <span className="av-readout-label">Non-linear gating</span>
              <GeluCurveVisual
                preValues={layer.mlpPreAct[tokenIdx]}
                postValues={layer.mlpAct[tokenIdx]}
              />
            </div>

            <div className="drawer-block">
              <span className="av-readout-label">Pre (dashed) vs Post (filled)</span>
              <div className="gpt-gelu-bars">
                {layer.mlpPreAct[tokenIdx].map((pre, i) => {
                  const post = layer.mlpAct[tokenIdx][i];
                  const preH = Math.min(44, Math.abs(pre) * 26);
                  const postH = Math.min(44, Math.abs(post) * 26);
                  return (
                    <div key={i} className="gpt-gelu-col" title={`${pre.toFixed(2)} → ${post.toFixed(2)}`}>
                      <div className="gpt-gelu-pos">
                        {pre >= 0 && <div className="gpt-gelu-pre" style={{ height: preH }} />}
                        {post >= 0 && <div className="gpt-gelu-post pos" style={{ height: postH }} />}
                      </div>
                      <div className="gpt-gelu-axis" />
                      <div className="gpt-gelu-neg">
                        {pre < 0 && <div className="gpt-gelu-pre" style={{ height: preH }} />}
                        {post < 0 && <div className="gpt-gelu-post neg" style={{ height: postH }} />}
                      </div>
                      <span className="av-mono" style={{ fontSize: 9, color: 'var(--av-ink-subtle)' }}>
                        {i + 1}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          </>
        )}

        {/* 14. LM Head */}
        {activeStage === 'lm_head' && (
          <div className="drawer-block gpt-vec-stack">
            <div className="drawer-section-head">
              <span className="av-readout-label">Next token probabilities</span>
              <Slider
                label="τ"
                value={temperature}
                min={0.25}
                max={2.0}
                step={0.05}
                onChange={onChangeTemperature}
              />
            </div>
            <DistributionBars
              items={trace.predictions.map((p, idx) => ({
                label: `"${p.token.trim()}"`,
                value: p.prob,
                accent: idx === 0 ? 'primary' : 'secondary',
              }))}
            />
          </div>
        )}
      </div>

      {/* DEFERRED MATHEMATICAL REFERENCE: Always placed quietly at the bottom */}
      <div className="drawer-formula-footer">
        <MathTex tex={spec.formulaTex} display />
        <div className="drawer-meta-row">
          <span className="drawer-shape">
            <MathTex tex={spec.shapeTex} />
          </span>
          <ReadoutGroup>
            <Readout label="Params" value={spec.params} />
          </ReadoutGroup>
        </div>
      </div>
    </aside>
  );
};
