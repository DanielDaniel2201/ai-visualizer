import React, { useState } from 'react';
import { MathTex } from '../../lib';
import { activationFill } from './VerticalBackbone';
import { ForwardTrace } from './engine';

export interface DisplaySlot {
  slotIdx: number;
  vecIdx: number;
  label: string;
}

/**
 * Build the 4 canonical display slots representing [ 1 | 2 | 3 | … | totalDim ].
 * For an 8-dim viz array (768 real dims), this maps indices [0, 1, 2, 7] —
 * identical to EmbedVisualizer's DISPLAY_DIMS so every number matches across stages!
 */
export function getDisplaySlots(vecLen: number, totalDim: number): DisplaySlot[] {
  const lastIdx = Math.max(0, vecLen - 1);
  return [
    { slotIdx: 0, vecIdx: 0, label: '1' },
    { slotIdx: 1, vecIdx: Math.min(1, lastIdx), label: '2' },
    { slotIdx: 2, vecIdx: Math.min(2, lastIdx), label: '3' },
    { slotIdx: 3, vecIdx: lastIdx, label: String(totalDim) },
  ];
}

/**
 * Canonical 1D vector row with explicit [ 1 | 2 | 3 | … | totalDim ] notation,
 * matching EmbedVisualizer so true model dimensions (768, 64, 3072) are always visible.
 */
export const EllipsisVectorRow: React.FC<{
  label: string;
  values: number[];
  totalDim: number;
  showHeaders?: boolean;
  headerTitle?: string;
  highlightSlot?: number | null;
  onHoverSlot?: (slot: number | null) => void;
  accentLabel?: boolean;
}> = ({
  label,
  values,
  totalDim,
  showHeaders = false,
  headerTitle = '',
  highlightSlot = null,
  onHoverSlot,
  accentLabel = false,
}) => {
  const slots = getDisplaySlots(values.length, totalDim);

  return (
    <div className="gpt-vec-stack" style={{ gap: 4 }}>
      {showHeaders && (
        <div className="gpt-vec-row">
          <span className="av-readout-label">{headerTitle}</span>
          <div className="embed-dim-grid">
            <span className="embed-dim-head av-mono">1</span>
            <span className="embed-dim-head av-mono">2</span>
            <span className="embed-dim-head av-mono">3</span>
            <span className="embed-dim-head av-mono">…</span>
            <span className="embed-dim-head av-mono">{totalDim}</span>
          </div>
        </div>
      )}
      <div className="gpt-vec-row">
        <span
          className="gpt-vec-label av-mono"
          style={accentLabel ? { color: 'var(--av-accent-primary)', fontWeight: 600 } : undefined}
        >
          {label}
        </span>
        <div className="embed-dim-grid">
          {slots.map((s, sIdx) => {
            const v = values[s.vecIdx] ?? 0;
            const { color, opacity } = activationFill(v);
            const isHi = highlightSlot === sIdx;
            const cell = (
              <div
                key={s.label}
                className={`gpt-cell av-mono ${isHi ? 'is-hi' : ''}`}
                onMouseEnter={onHoverSlot ? () => onHoverSlot(sIdx) : undefined}
                style={{
                  backgroundColor: color,
                  backgroundImage: `linear-gradient(rgba(255,255,255,${(1 - opacity * 0.45).toFixed(2)}), rgba(255,255,255,${(1 - opacity * 0.45).toFixed(2)}))`,
                }}
              >
                {v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2)}
              </div>
            );

            if (sIdx === 2) {
              return (
                <React.Fragment key={s.label}>
                  {cell}
                  <div className="embed-dim-ellipsis av-mono">…</div>
                </React.Fragment>
              );
            }
            return cell;
          })}
        </div>
      </div>
    </div>
  );
};

/**
 * SVG vector strip rendered in the exact [ 1 | 2 | 3 | … | totalDim ] grammar
 * so diagrams never pretend 4 or 8 cells equal 64 / 768 / 3072 dims.
 */
export const SvgEllipsisStrip: React.FC<{
  x: number;
  y: number;
  w: number;
  h: number;
  values: number[];
  totalDim?: number;
  showDimHeaders?: boolean;
  highlightSlot?: number | null;
  onHoverSlot?: (slot: number | null) => void;
  borderColor?: string;
  opacityScale?: number;
}> = ({
  x,
  y,
  w,
  h,
  values,
  totalDim = 768,
  showDimHeaders = false,
  highlightSlot = null,
  onHoverSlot,
  borderColor = 'var(--av-border-strong)',
  opacityScale = 1,
}) => {
  const slots = getDisplaySlots(values.length, totalDim);
  const ellW = Math.min(18, Math.max(10, w * 0.16));
  const gap = 1.5;
  const cellW = Math.max(4, (w - ellW - gap * 4) / 4);

  const cellX = [
    x,
    x + (cellW + gap),
    x + 2 * (cellW + gap),
    x + 3 * (cellW + gap) + ellW,
  ];
  const ellCenterX = x + 3 * (cellW + gap) + ellW / 2 - gap / 2;

  return (
    <g>
      {slots.map((s, sIdx) => {
        const val = values[s.vecIdx] ?? 0;
        const { color, opacity } = activationFill(val);
        const isHi = highlightSlot === sIdx;
        const cx = cellX[sIdx];
        return (
          <g
            key={s.label}
            onMouseEnter={onHoverSlot ? () => onHoverSlot(sIdx) : undefined}
            style={{ cursor: onHoverSlot ? 'default' : undefined }}
          >
            {showDimHeaders && (
              <text
                x={cx + cellW / 2}
                y={y - 4}
                textAnchor="middle"
                className={isHi ? 'av-svg-label-strong' : 'av-svg-label'}
                style={{ fontSize: 8.5, fill: isHi ? 'var(--av-ink)' : 'var(--av-ink-subtle)' }}
              >
                {s.label}
              </text>
            )}
            <rect
              x={cx}
              y={y}
              width={cellW}
              height={h}
              fill={color}
              fillOpacity={opacity * opacityScale}
              stroke={isHi ? 'var(--av-ink)' : borderColor}
              strokeWidth={isHi ? 1.3 : 0.75}
            />
          </g>
        );
      })}
      <text
        x={ellCenterX}
        y={y + h / 2 + 3.5}
        textAnchor="middle"
        className="av-svg-label"
        style={{ fontSize: Math.min(11, Math.max(8, h * 0.62)), fill: 'var(--av-ink-subtle)' }}
        pointerEvents="none"
      >
        …
      </text>
    </g>
  );
};

/* ============================================================================
 * Stage 4: Q / K / V Projection & 12-Head Split
 * Top:    LN1(x) [1, 2, 3, …, 768] directly from LayerNorm 1 (NO sudden 12 heads!)
 * Middle: Step 1: Project 768 -> full Q (768), K (768), V (768) via W_Q, W_K, W_V
 *         Step 2: Split each 768-dim vector into 12 equal heads × 64 dims (clickable!)
 * Bottom: Selected Head's Q, K, V [1, 2, 3, …, 64] handed to Causal MHA
 * ============================================================================ */
export const QkvVisualizer: React.FC<{
  trace: ForwardTrace;
  headIdx: number;
  tokenIdx: number;
  onSelectHead: (idx: number) => void;
}> = ({ trace, headIdx, tokenIdx, onSelectHead }) => {
  const [hoverBranch, setHoverBranch] = useState<'q' | 'k' | 'v' | null>(null);
  const [hoverSlot, setHoverSlot] = useState<number | null>(null);

  const layer = trace.layers[0];
  const head = layer.heads[headIdx];
  const input = layer.ln1[tokenIdx];
  const q = head.q[tokenIdx];
  const k = head.k[tokenIdx];
  const v = head.v[tokenIdx];

  // Combine head0 + head11 slices to give realistic full-768 preview strips
  const fullQ = [...layer.heads[0].q[tokenIdx], ...layer.heads[11].q[tokenIdx]];
  const fullK = [...layer.heads[0].k[tokenIdx], ...layer.heads[11].k[tokenIdx]];
  const fullV = [...layer.heads[0].v[tokenIdx], ...layer.heads[11].v[tokenIdx]];

  const branches = [
    {
      id: 'q' as const,
      mat: 'W_Q',
      out: 'Q (768)',
      hint: 'what I look for',
      cx: 96,
      color: 'var(--av-accent-primary)',
      fullVals: fullQ,
    },
    {
      id: 'k' as const,
      mat: 'W_K',
      out: 'K (768)',
      hint: 'what I offer',
      cx: 260,
      color: 'var(--av-accent-tertiary)',
      fullVals: fullK,
    },
    {
      id: 'v' as const,
      mat: 'W_V',
      out: 'V (768)',
      hint: 'what I carry',
      cx: 424,
      color: 'var(--av-accent-secondary)',
      fullVals: fullV,
    },
  ];

  const svgW = 520;
  const svgH = 266;
  const inW = 196;
  const inX = (svgW - inW) / 2;

  const sliceStart = headIdx * 64 + 1;
  const sliceEnd = (headIdx + 1) * 64;

  // 12-head split bar inside SVG
  const splitBarX = 24;
  const splitBarW = svgW - 48;
  const sliceW = splitBarW / 12;
  const splitY = 216;

  return (
    <div className="stage-flow" onMouseLeave={() => { setHoverBranch(null); setHoverSlot(null); }}>
      {/* TOP: Input from LN1 — exact [1, 2, 3, …, 768] vector exiting LN1 */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Input · from LN₁</span>
          <span className="av-mono stage-dim-tag">1 token × 768 dims</span>
        </div>
        <EllipsisVectorRow label="LN₁(x)" values={input} totalDim={768} showHeaders />
      </div>

      {/* MIDDLE: Step 1 (768 -> 3 × 768) then Step 2 (Split 768 into 12 × 64 heads) */}
      <div className="stage-visual-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">1. Project into Q, K, V (768 each) → 2. Split into 12 heads (64 each)</span>
          <span className="av-mono stage-dim-tag">12 × 64 = 768</span>
        </div>

        <svg viewBox={`0 0 ${svgW} ${svgH}`} className="av-plot-svg stage-svg-frame">
          <defs>
            <marker id="qkv-arr-p" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-accent-primary)" />
            </marker>
            <marker id="qkv-arr-t" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-accent-tertiary)" />
            </marker>
            <marker id="qkv-arr-s" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-accent-secondary)" />
            </marker>
          </defs>

          {/* Top input strip: 1, 2, 3, ..., 768 */}
          <SvgEllipsisStrip
            x={inX}
            y={20}
            w={inW}
            h={17}
            values={input}
            totalDim={768}
            showDimHeaders
            borderColor="var(--av-ink)"
          />

          {/* Step 1: 3 downward projections into full 768-dim Q, K, V */}
          {branches.map((b, bIdx) => {
            const isDimmed = hoverBranch !== null && hoverBranch !== b.id;
            const isHi = hoverBranch === b.id;
            const markerId = b.id === 'q' ? 'qkv-arr-p' : b.id === 'k' ? 'qkv-arr-t' : 'qkv-arr-s';
            const matX = b.cx - 46;
            const matY = 62;
            const matW = 92;
            const matH = 38;
            const outW = 112;
            const outX = b.cx - outW / 2;

            return (
              <g
                key={b.id}
                opacity={isDimmed ? 0.35 : 1}
                style={{ cursor: 'default' }}
                onMouseEnter={() => setHoverBranch(b.id)}
              >
                {/* Fan-out curve from top 768 strip to matrix */}
                <path
                  d={`M ${svgW / 2 + (bIdx - 1) * 44} 37 C ${svgW / 2 + (bIdx - 1) * 44} 50, ${b.cx} 46, ${b.cx} ${matY - 3}`}
                  fill="none"
                  stroke={b.color}
                  strokeWidth={isHi ? 1.8 : 1.25}
                  markerEnd={`url(#${markerId})`}
                />

                {/* Weight Matrix Box */}
                <rect
                  x={matX}
                  y={matY}
                  width={matW}
                  height={matH}
                  fill="var(--av-surface)"
                  stroke={isHi ? b.color : 'var(--av-border-strong)'}
                  strokeWidth={isHi ? 1.5 : 1}
                />
                {[1, 2, 3].map((g) => (
                  <line
                    key={`v-${g}`}
                    x1={matX + (matW / 4) * g}
                    y1={matY}
                    x2={matX + (matW / 4) * g}
                    y2={matY + matH}
                    stroke="var(--av-border)"
                    strokeWidth={0.6}
                  />
                ))}
                <rect x={matX + 16} y={matY + 7} width={matW - 32} height={24} fill="var(--av-bg)" fillOpacity={0.92} />
                <text
                  x={b.cx}
                  y={matY + 18}
                  textAnchor="middle"
                  className="av-svg-label-strong"
                  style={{ fontSize: 10.5, fill: b.color }}
                >
                  {b.mat}
                </text>
                <text x={b.cx} y={matY + 28} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8 }}>
                  768×768
                </text>

                {/* Arrow matrix -> full 768-dim output strip */}
                <line
                  x1={b.cx}
                  y1={matY + matH}
                  x2={b.cx}
                  y2={122}
                  stroke={b.color}
                  strokeWidth={isHi ? 1.8 : 1.25}
                  markerEnd={`url(#${markerId})`}
                />

                {/* Full 768-dim output strip */}
                <SvgEllipsisStrip
                  x={outX}
                  y={126}
                  w={outW}
                  h={16}
                  values={b.fullVals}
                  totalDim={768}
                  borderColor={b.color}
                />
                <text
                  x={b.cx}
                  y={156}
                  textAnchor="middle"
                  className="av-svg-label-strong"
                  style={{ fontSize: 10, fill: b.color }}
                >
                  {b.out}
                </text>
                <text x={b.cx} y={168} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8.5 }}>
                  {b.hint}
                </text>

                {/* Subtle connector into Step 2 Split Bar */}
                <line
                  x1={b.cx}
                  y1={174}
                  x2={b.cx}
                  y2={194}
                  stroke="var(--av-border-strong)"
                  strokeDasharray="2 2"
                  strokeWidth={1}
                />
              </g>
            );
          })}

          {/* Step 2: Split 768 dims -> 12 clickable heads of 64 dims each */}
          <line x1={splitBarX} y1={194} x2={splitBarX + splitBarW} y2={194} stroke="var(--av-border)" strokeWidth={0.9} />
          <text
            x={svgW / 2}
            y={208}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 9.5, fill: 'var(--av-ink)' }}
          >
            2. Slice each 768-dim vector into 12 Heads (64 dims each) · click a head to inspect
          </text>

          {layer.heads.map((h, i) => {
            const sx = splitBarX + i * sliceW;
            const isSelected = i === headIdx;
            return (
              <g
                key={h.headIdx}
                style={{ cursor: 'pointer' }}
                onClick={() => onSelectHead(i)}
              >
                <rect
                  x={sx + 1}
                  y={splitY}
                  width={sliceW - 2}
                  height={24}
                  fill={isSelected ? 'var(--av-accent-primary)' : 'var(--av-surface)'}
                  stroke={isSelected ? 'var(--av-accent-primary)' : 'var(--av-border-strong)'}
                  strokeWidth={isSelected ? 1.3 : 0.8}
                />
                <text
                  x={sx + sliceW / 2}
                  y={splitY + 15.5}
                  textAnchor="middle"
                  className={isSelected ? 'av-svg-label-strong' : 'av-svg-label'}
                  style={{
                    fontSize: 9.5,
                    fill: isSelected ? '#FFFFFF' : 'var(--av-ink-muted)',
                  }}
                >
                  H{i + 1}
                </text>
              </g>
            );
          })}

          {/* Selected slice range note */}
          <text
            x={svgW / 2}
            y={256}
            textAnchor="middle"
            className="av-svg-label"
            style={{ fontSize: 9, fill: 'var(--av-accent-primary)' }}
          >
            Selected Head {headIdx + 1} ({head.role}): dims {sliceStart}–{sliceEnd} of 768 → 64 dims each
          </text>
        </svg>
      </div>

      {/* BOTTOM: Selected Head's 64-dim Q, K, V handed to Causal MHA */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Output · Head {headIdx + 1} slice → to Causal MHA</span>
          <span className="av-mono stage-dim-tag">dims {sliceStart}–{sliceEnd} (64 dims each)</span>
        </div>
        <div className="gpt-vec-stack" style={{ gap: 6 }}>
          <div onMouseEnter={() => setHoverBranch('q')}>
            <EllipsisVectorRow
              label="Query Q"
              values={q}
              totalDim={64}
              showHeaders
              highlightSlot={hoverSlot}
              onHoverSlot={setHoverSlot}
              accentLabel={hoverBranch === 'q'}
            />
          </div>
          <div onMouseEnter={() => setHoverBranch('k')}>
            <EllipsisVectorRow
              label="Key K"
              values={k}
              totalDim={64}
              highlightSlot={hoverSlot}
              onHoverSlot={setHoverSlot}
              accentLabel={hoverBranch === 'k'}
            />
          </div>
          <div onMouseEnter={() => setHoverBranch('v')}>
            <EllipsisVectorRow
              label="Value V"
              values={v}
              totalDim={64}
              highlightSlot={hoverSlot}
              onHoverSlot={setHoverSlot}
              accentLabel={hoverBranch === 'v'}
            />
          </div>
        </div>
      </div>
    </div>
  );
};

/* ============================================================================
 * Stage 5: Causal Multi-Head Attention (MHA)
 * Top:    Active token's Query q[t] + All tokens' Keys k[j] & Values v[j] (64 dims each)
 * Middle: Visual Q·K match -> Causal mask -> Softmax weights -> Weighted V sum
 *         + Compact interactive T×T causal attention matrix
 * Bottom: Blended Head Output vector [1, 2, 3, …, 64] handed to W_O
 * ============================================================================ */
export const MhaVisualizer: React.FC<{
  trace: ForwardTrace;
  headIdx: number;
  tokenIdx: number;
  onSelectToken: (idx: number) => void;
}> = ({ trace, headIdx, tokenIdx, onSelectToken }) => {
  const [hoverSrc, setHoverSrc] = useState<number | null>(null);
  const [hoverSlot, setHoverSlot] = useState<number | null>(null);
  const [hoverCell, setHoverCell] = useState<{ r: number; c: number } | null>(null);

  const layer = trace.layers[0];
  const head = layer.heads[headIdx];
  const tokens = trace.preset.tokens;
  const T = tokens.length;

  const qVec = head.q[tokenIdx];
  const weightsRow = head.weights[tokenIdx];
  const scoresRow = head.scores[tokenIdx];
  const contextVec = head.context[tokenIdx];
  const headSlots = getDisplaySlots(contextVec.length, 64);

  let defaultCol = 0;
  weightsRow.forEach((w, idx) => {
    if (idx <= tokenIdx && w > weightsRow[defaultCol]) defaultCol = idx;
  });
  const inspected = hoverCell ?? { r: tokenIdx, c: defaultCol };
  const inspectedMasked = inspected.c > inspected.r;

  const svgW = 540;
  const svgH = 304;
  const leftGutter = 72;
  const rightPad = 14;
  const gridW = svgW - leftGutter - rightPad;
  const gridCenterX = leftGutter + gridW / 2;
  const colSpan = gridW / T;
  const colCenter = (j: number) => leftGutter + colSpan * (j + 0.5);
  const stripW = Math.min(74, colSpan - 12);

  const qY = 28;
  const keyY = 110;
  const valY = 192;
  const sumY = 264;

  const activeSlot = hoverSlot ?? 0;
  const activeSlotInfo = headSlots[activeSlot];

  return (
    <div className="stage-flow" onMouseLeave={() => { setHoverSrc(null); setHoverSlot(null); }}>
      {/* TOP + MIDDLE: Intuitive Q -> K -> Weight -> V -> Sum diagram */}
      <div className="stage-visual-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">How "{tokens[tokenIdx].replace(/ /g, '␣')}" gathers context</span>
          <span className="av-mono stage-dim-tag">each Q, K, V is 64 dims</span>
        </div>

        <svg
          viewBox={`0 0 ${svgW} ${svgH}`}
          className="av-plot-svg stage-svg-frame"
          onMouseLeave={() => setHoverSrc(null)}
        >
          {/* Row 1: Active Query q[t] from QKV */}
          <text
            x={gridCenterX}
            y={14}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 10, fill: 'var(--av-accent-primary)' }}
          >
            Query q[{tokenIdx}] · "{tokens[tokenIdx].replace(/ /g, '␣')}" (64 dims)
          </text>
          <SvgEllipsisStrip
            x={gridCenterX - 64}
            y={qY}
            w={128}
            h={17}
            values={qVec}
            totalDim={64}
            showDimHeaders
            borderColor="var(--av-accent-primary)"
          />

          {/* Step labels in dedicated left gutter */}
          <text x={10} y={76} className="av-svg-label" style={{ fontSize: 8.5 }}>
            1. Match
          </text>
          <text x={10} y={121} className="av-svg-label" style={{ fontSize: 8.5 }}>
            Keys K
          </text>
          <text x={10} y={161.5} className="av-svg-label" style={{ fontSize: 8.5 }}>
            2. Weight
          </text>
          <text x={10} y={203} className="av-svg-label" style={{ fontSize: 8.5 }}>
            Values V
          </text>
          <text x={10} y={267} className="av-svg-label" style={{ fontSize: 8.5 }}>
            3. Blend
          </text>

          {/* Lines Q -> K and V -> Sum */}
          {tokens.map((tok, j) => {
            const cx = colCenter(j);
            const masked = j > tokenIdx;
            const w = weightsRow[j];
            const isHi = hoverSrc === j;
            const isDimmed = hoverSrc !== null && hoverSrc !== j;

            return (
              <g
                key={j}
                opacity={isDimmed ? 0.3 : 1}
                onMouseEnter={() => setHoverSrc(j)}
                style={{ cursor: 'pointer' }}
                onClick={() => onSelectToken(j)}
              >
                {/* Q -> K curve */}
                <path
                  d={`M ${gridCenterX} ${qY + 17} C ${gridCenterX} 72, ${cx} 72, ${cx} ${keyY - 14}`}
                  fill="none"
                  stroke={masked ? 'var(--av-border-strong)' : 'var(--av-accent-primary)'}
                  strokeWidth={masked ? 1 : Math.max(1.1, w * 5.2)}
                  strokeOpacity={masked ? 0.45 : Math.max(0.28, w * 1.15)}
                  strokeDasharray={masked ? '3 3' : undefined}
                />

                {/* Token label above Key */}
                <text
                  x={cx}
                  y={keyY - 4}
                  textAnchor="middle"
                  className={j === tokenIdx || isHi ? 'av-svg-label-strong' : 'av-svg-label'}
                  style={{
                    fontSize: 9.5,
                    fill: masked
                      ? 'var(--av-ink-subtle)'
                      : j === tokenIdx
                        ? 'var(--av-accent-primary)'
                        : 'var(--av-ink)',
                  }}
                >
                  {tok.replace(/ /g, '␣')}
                </text>

                {/* Key strip k[j] (1, 2, 3, ..., 64) */}
                <SvgEllipsisStrip
                  x={cx - stripW / 2}
                  y={keyY}
                  w={stripW}
                  h={15}
                  values={head.k[j]}
                  totalDim={64}
                  borderColor={masked ? 'var(--av-border)' : 'var(--av-accent-tertiary)'}
                  opacityScale={masked ? 0.25 : 0.9}
                />

                {/* Weight badge between Key and Value */}
                <line
                  x1={cx}
                  y1={keyY + 15}
                  x2={cx}
                  y2={valY - 2}
                  stroke={masked ? 'var(--av-border)' : 'var(--av-accent-primary)'}
                  strokeWidth={masked ? 0.8 : Math.max(1, w * 4)}
                  strokeOpacity={masked ? 0.4 : 0.75}
                  strokeDasharray={masked ? '2 2' : undefined}
                />
                <rect
                  x={cx - 25}
                  y={148}
                  width={50}
                  height={20}
                  fill={masked ? 'var(--av-surface)' : 'var(--av-bg)'}
                  stroke={
                    masked
                      ? 'var(--av-border)'
                      : isHi
                        ? 'var(--av-ink)'
                        : 'var(--av-accent-primary)'
                  }
                  strokeWidth={isHi ? 1.3 : 0.9}
                />
                <text
                  x={cx}
                  y={161.5}
                  textAnchor="middle"
                  className={masked ? 'av-svg-label' : 'av-svg-label-strong'}
                  style={{
                    fontSize: 9.5,
                    fill: masked ? 'var(--av-ink-subtle)' : 'var(--av-accent-primary)',
                  }}
                >
                  {masked ? 'masked' : `${(w * 100).toFixed(0)}%`}
                </text>

                {/* Value strip v[j] (1, 2, 3, ..., 64) */}
                <SvgEllipsisStrip
                  x={cx - stripW / 2}
                  y={valY}
                  w={stripW}
                  h={16}
                  values={head.v[j]}
                  totalDim={64}
                  highlightSlot={masked ? null : hoverSlot}
                  onHoverSlot={masked ? undefined : setHoverSlot}
                  borderColor={masked ? 'var(--av-border)' : 'var(--av-accent-secondary)'}
                  opacityScale={masked ? 0.2 : Math.max(0.35, 0.25 + w * 1.4)}
                />

                {/* Value -> Sum convergence curve */}
                {!masked && (
                  <path
                    d={`M ${cx} ${valY + 16} C ${cx} 236, ${gridCenterX} 232, ${gridCenterX} ${sumY - 15}`}
                    fill="none"
                    stroke="var(--av-accent-secondary)"
                    strokeWidth={Math.max(1, w * 5.2)}
                    strokeOpacity={Math.max(0.28, w * 1.2)}
                  />
                )}
              </g>
            );
          })}

          {/* Weighted Sum Merge Node */}
          <circle
            cx={gridCenterX}
            cy={sumY}
            r={14}
            fill="var(--av-bg)"
            stroke="var(--av-accent-primary)"
            strokeWidth={1.5}
          />
          <text
            x={gridCenterX}
            y={sumY + 4.5}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 13, fill: 'var(--av-accent-primary)' }}
          >
            Σ
          </text>
          <text x={gridCenterX + 22} y={sumY + 3.5} className="av-svg-label" style={{ fontSize: 9.5 }}>
            weighted blend of V (64 dims)
          </text>

          {/* Downward tick pointing to Output below */}
          <line
            x1={gridCenterX}
            y1={sumY + 14}
            x2={gridCenterX}
            y2={svgH - 4}
            stroke="var(--av-accent-primary)"
            strokeWidth={1.5}
          />
        </svg>

        {/* Live hover detail for Q·K match or per-dim weighted blend */}
        <div className="drawer-calc drawer-calc--fixed">
          {hoverSrc !== null ? (
            hoverSrc > tokenIdx ? (
              <span className="av-mono" style={{ fontSize: 11.5, color: 'var(--av-ink-muted)' }}>
                "{tokens[hoverSrc].replace(/ /g, '␣')}" is a future token → masked (−∞) so GPT-2 cannot peek ahead
              </span>
            ) : (
              <MathTex
                tex={`q_{${tokenIdx}} \\cdot k_{${hoverSrc}} / \\sqrt{64} = ${scoresRow[hoverSrc].toFixed(2)} \\;\\Rightarrow\\; \\text{weight } ${(weightsRow[hoverSrc] * 100).toFixed(1)}\\%`}
              />
            )
          ) : (
            <span className="av-mono" style={{ fontSize: 11.5, color: 'var(--av-ink-muted)' }}>
              dim {activeSlotInfo.label} ={' '}
              {tokens
                .slice(0, tokenIdx + 1)
                .map((_, j) => `${(weightsRow[j] * 100).toFixed(0)}%·(${head.v[j][activeSlotInfo.vecIdx].toFixed(2)})`)
                .join(' + ')}{' '}
              = {contextVec[activeSlotInfo.vecIdx].toFixed(2)}
            </span>
          )}
        </div>
      </div>

      {/* BOTTOM 1: Output vector handed to W_O — [1, 2, 3, …, 64] */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Output · Head {headIdx + 1} context → to W_O</span>
          <span className="av-mono stage-dim-tag">64 dims (1 of 12 heads)</span>
        </div>
        <EllipsisVectorRow
          label={`Head ${headIdx + 1}`}
          values={contextVec}
          totalDim={64}
          showHeaders
          highlightSlot={hoverSlot}
          onHoverSlot={setHoverSlot}
          accentLabel
        />
      </div>

      {/* BOTTOM 2: Compact full T×T causal matrix for exploring all queries */}
      <div className="stage-io-block" style={{ paddingTop: 6, borderTop: '1px solid var(--av-border)' }}>
        <div className="drawer-section-head">
          <span className="av-readout-label">All queries · causal attention map</span>
          <span className="av-mono stage-dim-tag">click any row to switch token</span>
        </div>
        <div
          onMouseLeave={() => setHoverCell(null)}
          style={{
            display: 'grid',
            gridTemplateColumns: `64px repeat(${tokens.length}, 1fr)`,
            gap: 3,
            alignItems: 'center',
          }}
        >
          <div />
          {tokens.map((t, c) => (
            <div key={c} className="av-mono" style={{ fontSize: 10, textAlign: 'center', color: 'var(--av-ink-subtle)' }}>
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
                  fontSize: 10.5,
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
                      height: 28,
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      fontSize: 10,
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
              tex={`\\frac{q_{${inspected.r}} \\cdot k_{${inspected.c}}}{\\sqrt{64}} = ${head.scores[inspected.r][inspected.c].toFixed(2)} \\;\\Rightarrow\\; \\alpha_{${inspected.r},${inspected.c}} = ${(head.weights[inspected.r][inspected.c] * 100).toFixed(1)}\\%`}
            />
          )}
        </div>
      </div>
    </div>
  );
};

/* ============================================================================
 * Stage 6: Output Projection (W_O)
 * Top:    All 12 Head Context vectors from MHA (each 64 dims)
 * Middle: Concat (12 × 64 -> 768) -> Linear Mix W_O (768 × 768)
 * Bottom: Δ_attn vector [1, 2, 3, …, 768] handed to Residual Add 1 (+)
 * ============================================================================ */
export const AttnProjVisualizer: React.FC<{
  trace: ForwardTrace;
  headIdx: number;
  tokenIdx: number;
  onSelectHead: (idx: number) => void;
}> = ({ trace, headIdx, tokenIdx, onSelectHead }) => {
  const [hoverHead, setHoverHead] = useState<number | null>(null);
  const [hoverSlot, setHoverSlot] = useState<number | null>(null);

  const layer = trace.layers[0];
  const heads = layer.heads;
  const attnOut = layer.attnOut[tokenIdx];

  const svgW = 520;
  const svgH = 238;
  const nH = heads.length; // 12
  const padX = 14;
  const gap = 4;
  const headW = (svgW - padX * 2 - gap * (nH - 1)) / nH;

  const concatW = 432;
  const concatX = (svgW - concatW) / 2;
  const sliceW = concatW / nH;

  const woW = 240;
  const woX = (svgW - woW) / 2;
  const woY = 128;
  const woH = 42;

  const outW = 220;
  const outX = (svgW - outW) / 2;
  const outY = 204;

  const activeHead = hoverHead ?? headIdx;

  return (
    <div className="stage-flow" onMouseLeave={() => { setHoverHead(null); setHoverSlot(null); }}>
      {/* TOP + MIDDLE: 12 Head inputs -> Concat (768) -> W_O -> Δ_attn (768) */}
      <div className="stage-visual-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Input · 12 head outputs from MHA</span>
          <span className="av-mono stage-dim-tag">12 × 64 dims → 768 dims</span>
        </div>

        <svg viewBox={`0 0 ${svgW} ${svgH}`} className="av-plot-svg stage-svg-frame">
          {heads.map((h, i) => {
            const x = padX + i * (headW + gap);
            const cx = x + headW / 2;
            const cX = concatX + i * sliceW;
            const cCx = cX + sliceW / 2;
            const isSelected = i === headIdx;
            const isHi = hoverHead === i;
            const isDimmed = hoverHead !== null && hoverHead !== i;

            return (
              <g
                key={h.headIdx}
                opacity={isDimmed ? 0.32 : 1}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHoverHead(i)}
                onClick={() => onSelectHead(i)}
              >
                <text
                  x={cx}
                  y={14}
                  textAnchor="middle"
                  className={isSelected || isHi ? 'av-svg-label-strong' : 'av-svg-label'}
                  style={{
                    fontSize: 8.5,
                    fill: isSelected ? 'var(--av-accent-primary)' : 'var(--av-ink-subtle)',
                  }}
                >
                  H{i + 1}
                </text>

                {/* Compact 64-dim head block */}
                <SvgEllipsisStrip
                  x={x}
                  y={19}
                  w={headW}
                  h={14}
                  values={h.context[tokenIdx]}
                  totalDim={64}
                  borderColor={isSelected || isHi ? 'var(--av-accent-primary)' : 'var(--av-border-strong)'}
                />

                {/* Line down into concatenated 768 strip */}
                <path
                  d={`M ${cx} 33 C ${cx} 50, ${cCx} 48, ${cCx} 64`}
                  fill="none"
                  stroke={isSelected || isHi ? 'var(--av-accent-primary)' : 'var(--av-border-strong)'}
                  strokeWidth={isSelected || isHi ? 1.4 : 0.85}
                />

                {/* Concatenated slice */}
                <SvgEllipsisStrip
                  x={cX}
                  y={66}
                  w={sliceW}
                  h={15}
                  values={h.context[tokenIdx]}
                  totalDim={64}
                  borderColor={isSelected || isHi ? 'var(--av-accent-primary)' : 'var(--av-border)'}
                />

                {/* Ray from concat slice into W_O matrix */}
                <path
                  d={`M ${cCx} 81 C ${cCx} 106, ${woX + (i + 0.5) * (woW / nH)} 104, ${woX + (i + 0.5) * (woW / nH)} ${woY}`}
                  fill="none"
                  stroke={isSelected || isHi ? 'var(--av-accent-primary)' : 'var(--av-border-strong)'}
                  strokeWidth={isSelected || isHi ? 1.4 : 0.8}
                  strokeOpacity={isSelected || isHi ? 0.9 : 0.55}
                />
              </g>
            );
          })}

          {/* Concat outer frame & pill label */}
          <rect
            x={concatX}
            y={66}
            width={concatW}
            height={15}
            fill="none"
            stroke="var(--av-ink)"
            strokeWidth={0.9}
            pointerEvents="none"
          />
          <rect
            x={svgW / 2 - 122}
            y={86}
            width={244}
            height={16}
            fill="var(--av-bg)"
            fillOpacity={0.95}
          />
          <text x={svgW / 2} y={97} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9 }}>
            1. Concat · 12 × 64 = 768 dims (1 … 768)
          </text>

          {/* W_O mixing matrix box */}
          <rect
            x={woX}
            y={woY}
            width={woW}
            height={woH}
            fill="var(--av-surface)"
            stroke="var(--av-accent-primary)"
            strokeWidth={1.2}
          />
          {[0, 1, 2, 3, 4, 5].map((k) => (
            <line
              key={k}
              x1={woX + 14 + k * 42}
              y1={woY}
              x2={woX + woW - 14 - k * 42}
              y2={woY + woH}
              stroke="var(--av-border)"
              strokeWidth={0.65}
            />
          ))}
          <rect x={woX + 54} y={woY + 7} width={woW - 108} height={28} fill="var(--av-bg)" fillOpacity={0.92} />
          <text
            x={svgW / 2}
            y={woY + 19}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 11, fill: 'var(--av-accent-primary)' }}
          >
            2. Mix via W_O (768×768)
          </text>
          <text x={svgW / 2} y={woY + 31} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8.5 }}>
            combines insights across all 12 heads
          </text>

          {/* Rays from W_O into output vector */}
          {[0, 1, 2, 3].map((slotIdx) => {
            const frac = slotIdx < 3 ? (slotIdx + 0.5) / 5 : 4.5 / 5;
            const ox = outX + frac * outW;
            const wx = woX + frac * woW;
            const isHi = hoverSlot === slotIdx;
            return (
              <line
                key={slotIdx}
                x1={wx}
                y1={woY + woH}
                x2={ox}
                y2={outY - 12}
                stroke={isHi ? 'var(--av-ink)' : 'var(--av-accent-primary)'}
                strokeWidth={isHi ? 1.6 : 0.95}
                strokeOpacity={hoverSlot !== null && !isHi ? 0.25 : 0.75}
              />
            );
          })}

          {/* Output strip inside diagram: 1, 2, 3, ..., 768 */}
          <SvgEllipsisStrip
            x={outX}
            y={outY}
            w={outW}
            h={18}
            values={attnOut}
            totalDim={768}
            showDimHeaders
            highlightSlot={hoverSlot}
            onHoverSlot={setHoverSlot}
            borderColor="var(--av-accent-primary)"
          />
        </svg>

        <div className="drawer-calc drawer-calc--fixed">
          <span className="av-mono" style={{ fontSize: 11.5, color: 'var(--av-ink-muted)' }}>
            <strong style={{ color: 'var(--av-accent-primary)' }}>Head {activeHead + 1}</strong> (dims {activeHead * 64 + 1}–{(activeHead + 1) * 64} of 768 · {heads[activeHead].role})
          </span>
        </div>
      </div>

      {/* BOTTOM: Output vector handed to Residual Addition 1 — [1, 2, 3, …, 768] */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Output · to Residual Add (+)</span>
          <span className="av-mono stage-dim-tag">768 dims</span>
        </div>
        <EllipsisVectorRow
          label="Δ_attn"
          values={attnOut}
          totalDim={768}
          showHeaders
          highlightSlot={hoverSlot}
          onHoverSlot={setHoverSlot}
          accentLabel
        />
      </div>
    </div>
  );
};
