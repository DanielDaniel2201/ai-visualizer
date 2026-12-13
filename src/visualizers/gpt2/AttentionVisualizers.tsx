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
        </div>
        <EllipsisVectorRow label="LN₁(x)" values={input} totalDim={768} showHeaders />
      </div>

      {/* MIDDLE: Step 1 (768 -> 3 × 768) then Step 2 (Split 768 into 12 × 64 heads) */}
      <div className="stage-visual-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">1. Project into Q, K, V (768 each) → 2. Split into 12 heads (64 each)</span>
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
            Selected Head {headIdx + 1}: dims {sliceStart}–{sliceEnd} of 768 → 64 dims each
          </text>
        </svg>
      </div>

      {/* BOTTOM: Selected Head's 64-dim Q, K, V handed to Causal MHA */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Output · Head {headIdx + 1} slice → to Causal MHA</span>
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
 * Directly mirrors the formula for Head h (receiving Q_h, K_h, V_h of shape T×64 from QKV):
 *   1. S_h = (Q_h × K_hᵀ) / √64            — Matrix multiply & scale
 *   2. A_h = softmax(S_h + M_causal)       — Add causal mask (−∞) & row softmax
 *   3. head_h = A_h × V_h                  — Multiply weights by Values V_h
 * Bottom: Active token's 64-dim Head h output vector handed to W_O
 * ============================================================================ */
export const MhaVisualizer: React.FC<{
  trace: ForwardTrace;
  headIdx: number;
  tokenIdx: number;
  onSelectToken: (idx: number) => void;
}> = ({ trace, headIdx, tokenIdx, onSelectToken }) => {
  const [hoverCell, setHoverCell] = useState<{ r: number; c: number } | null>(null);
  const [hoverSlot, setHoverSlot] = useState<number | null>(null);

  const layer = trace.layers[0];
  const head = layer.heads[headIdx];
  const tokens = trace.preset.tokens;
  const T = tokens.length;

  const weightsRow = head.weights[tokenIdx];
  const contextVec = head.context[tokenIdx];
  const headSlots = getDisplaySlots(contextVec.length, 64);

  // Default inspected cell in S_h / A_h: active token row × highest-weight allowed key
  let defaultCol = 0;
  weightsRow.forEach((w, idx) => {
    if (idx <= tokenIdx && w > weightsRow[defaultCol]) defaultCol = idx;
  });
  const inspected = hoverCell ?? { r: tokenIdx, c: defaultCol };
  const inspectedMasked = inspected.c > inspected.r;

  const activeSlot = hoverSlot ?? 0;
  const activeSlotInfo = headSlots[activeSlot];

  const shortTok = (t: string) => t.replace(/ /g, '␣');

  const svgW = 760;
  const rowH = 22;
  const matY = 44;
  const matH = T * rowH; // 110
  const midY = matY + matH / 2;

  // Step 1 layout: Q_h (T×64) × K_hᵀ (64×T) ÷ √64 = S_h (T×T)
  const qX = 58;
  const qCellW = 30;
  const qEllW = 24;
  const qColX = [qX, qX + qCellW, qX + qCellW * 2, qX + qCellW * 3 + qEllW];
  const qW = qCellW * 4 + qEllW; // 144

  const ktX = 250;
  const ktColW = 34;
  const ktW = ktColW * T; // 170
  const ktRowH = 22;
  const ktRowY = [matY, matY + ktRowH, matY + ktRowH * 2, matY + ktRowH * 4]; // gap at index 3 for ⋮

  const s1X = 492;
  const s1ColW = 50;
  const s1W = s1ColW * T; // 250

  // Step 2 layout: S_h (T×T) + M_causal (T×T) -> softmax -> A_h (T×T)
  const s2X = 56;
  const s2ColW = 42;
  const s2W = s2ColW * T; // 210

  const mX = 294;
  const mColW = 32;
  const mW = mColW * T; // 160

  const a2X = 526;
  const a2ColW = 42;
  const a2W = a2ColW * T; // 210

  // Step 3 layout: A_h (T×T) × V_h (T×64) = head_h (T×64)
  const a3X = 56;
  const a3ColW = 34;
  const a3W = a3ColW * T; // 170

  const vX = 304;
  const vCellW = 35;
  const vEllW = 26;
  const vColX = [vX, vX + vCellW, vX + vCellW * 2, vX + vCellW * 3 + vEllW];
  const vW = vCellW * 4 + vEllW; // 166

  const outX = 550;
  const outCellW = 40;
  const outEllW = 30;
  const outColX = [outX, outX + outCellW, outX + outCellW * 2, outX + outCellW * 3 + outEllW];
  const outW = outCellW * 4 + outEllW; // 190

  return (
    <div
      className="stage-flow"
      onMouseLeave={() => {
        setHoverCell(null);
        setHoverSlot(null);
      }}
    >
      {/* ==================== STEP 1: S_h = (Q_h × K_hᵀ) / √64 ==================== */}
      <div className="stage-visual-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">
            1. Dot-product scores &amp; scaling — Head {headIdx + 1} receives Q, K, V (each {T} × 64) from QKV
          </span>
        </div>

        <svg
          viewBox={`0 0 ${svgW} 170`}
          className="av-plot-svg stage-svg-frame"
          onMouseLeave={() => setHoverCell(null)}
        >
          {/* Q_h (T × 64) */}
          <text
            x={qX + qW / 2}
            y={18}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 10.5, fill: 'var(--av-accent-primary)' }}
          >
            Q ({T} × 64)
          </text>
          {headSlots.map((slot, sIdx) => (
            <text
              key={sIdx}
              x={qColX[sIdx] + qCellW / 2}
              y={35}
              textAnchor="middle"
              className="av-svg-label"
              style={{ fontSize: 8.5 }}
            >
              {slot.label}
            </text>
          ))}
          <text
            x={qX + qCellW * 3 + qEllW / 2}
            y={35}
            textAnchor="middle"
            className="av-svg-label"
            style={{ fontSize: 9 }}
          >
            …
          </text>

          {tokens.map((tok, r) => {
            const ry = matY + r * rowH;
            const isRowHi = inspected.r === r;
            return (
              <g key={r} style={{ cursor: 'pointer' }} onClick={() => onSelectToken(r)}>
                <text
                  x={qX - 6}
                  y={ry + 14.5}
                  textAnchor="end"
                  className={isRowHi ? 'av-svg-label-strong' : 'av-svg-label'}
                  style={{
                    fontSize: 9.5,
                    fill: isRowHi ? 'var(--av-accent-primary)' : 'var(--av-ink-muted)',
                  }}
                >
                  {shortTok(tok)}
                </text>
                {headSlots.map((slot, sIdx) => {
                  const val = head.q[r][slot.vecIdx];
                  const f = activationFill(val);
                  return (
                    <g key={sIdx}>
                      <rect
                        x={qColX[sIdx]}
                        y={ry}
                        width={qCellW}
                        height={rowH}
                        fill={f.color}
                        fillOpacity={isRowHi ? f.opacity : f.opacity * 0.45}
                        stroke="var(--av-border)"
                        strokeWidth={0.6}
                      />
                      <text
                        x={qColX[sIdx] + qCellW / 2}
                        y={ry + 14}
                        textAnchor="middle"
                        className="av-svg-label"
                        style={{
                          fontSize: 8,
                          fill: isRowHi ? 'var(--av-ink)' : 'var(--av-ink-muted)',
                        }}
                      >
                        {val.toFixed(1)}
                      </text>
                    </g>
                  );
                })}
                <rect
                  x={qX + qCellW * 3}
                  y={ry}
                  width={qEllW}
                  height={rowH}
                  fill="var(--av-surface)"
                  stroke="var(--av-border)"
                  strokeWidth={0.6}
                />
                <text
                  x={qX + qCellW * 3 + qEllW / 2}
                  y={ry + 14}
                  textAnchor="middle"
                  className="av-svg-label"
                  style={{ fontSize: 9 }}
                >
                  …
                </text>
              </g>
            );
          })}
          {/* Q_h outer border & active row outline */}
          <rect x={qX} y={matY} width={qW} height={matH} fill="none" stroke="var(--av-border-strong)" strokeWidth={1} />
          <rect
            x={qX}
            y={matY + inspected.r * rowH}
            width={qW}
            height={rowH}
            fill="none"
            stroke="var(--av-accent-primary)"
            strokeWidth={1.6}
            pointerEvents="none"
          />

          {/* × operator */}
          <text x={221} y={midY + 5} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 15 }}>
            ×
          </text>

          {/* K_hᵀ (64 × T) */}
          <text
            x={ktX + ktW / 2}
            y={18}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 10.5, fill: 'var(--av-accent-tertiary)' }}
          >
            Kᵀ (64 × {T})
          </text>
          {tokens.map((tok, c) => {
            const cx = ktX + c * ktColW;
            const isColHi = inspected.c === c;
            return (
              <text
                key={c}
                x={cx + ktColW / 2}
                y={35}
                textAnchor="middle"
                className={isColHi ? 'av-svg-label-strong' : 'av-svg-label'}
                style={{
                  fontSize: 9,
                  fill: isColHi ? 'var(--av-accent-tertiary)' : 'var(--av-ink-muted)',
                }}
              >
                {shortTok(tok)}
              </text>
            );
          })}
          {/* Dim ticks on left of Kᵀ */}
          {headSlots.map((slot, sIdx) => (
            <text
              key={sIdx}
              x={ktX - 5}
              y={ktRowY[sIdx] + 14}
              textAnchor="end"
              className="av-svg-label"
              style={{ fontSize: 8.5 }}
            >
              {slot.label}
            </text>
          ))}
          <text x={ktX - 5} y={matY + ktRowH * 3 + 14} textAnchor="end" className="av-svg-label" style={{ fontSize: 9 }}>
            ⋮
          </text>

          {tokens.map((_, c) => {
            const cx = ktX + c * ktColW;
            const isColHi = inspected.c === c;
            return (
              <g key={c}>
                {headSlots.map((slot, sIdx) => {
                  const val = head.k[c][slot.vecIdx];
                  const f = activationFill(val);
                  return (
                    <g key={sIdx}>
                      <rect
                        x={cx}
                        y={ktRowY[sIdx]}
                        width={ktColW}
                        height={ktRowH}
                        fill={f.color}
                        fillOpacity={isColHi ? f.opacity : f.opacity * 0.45}
                        stroke="var(--av-border)"
                        strokeWidth={0.6}
                      />
                      <text
                        x={cx + ktColW / 2}
                        y={ktRowY[sIdx] + 14}
                        textAnchor="middle"
                        className="av-svg-label"
                        style={{
                          fontSize: 8,
                          fill: isColHi ? 'var(--av-ink)' : 'var(--av-ink-muted)',
                        }}
                      >
                        {val.toFixed(1)}
                      </text>
                    </g>
                  );
                })}
                <rect
                  x={cx}
                  y={matY + ktRowH * 3}
                  width={ktColW}
                  height={ktRowH}
                  fill="var(--av-surface)"
                  stroke="var(--av-border)"
                  strokeWidth={0.6}
                />
                <text
                  x={cx + ktColW / 2}
                  y={matY + ktRowH * 3 + 14}
                  textAnchor="middle"
                  className="av-svg-label"
                  style={{ fontSize: 9 }}
                >
                  ⋮
                </text>
              </g>
            );
          })}
          <rect x={ktX} y={matY} width={ktW} height={matH} fill="none" stroke="var(--av-border-strong)" strokeWidth={1} />
          <rect
            x={ktX + inspected.c * ktColW}
            y={matY}
            width={ktColW}
            height={matH}
            fill="none"
            stroke="var(--av-accent-tertiary)"
            strokeWidth={1.6}
            pointerEvents="none"
          />

          {/* ÷ √64 = operator */}
          <text x={456} y={midY - 3} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10 }}>
            ÷ √64
          </text>
          <text x={456} y={midY + 13} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 14 }}>
            =
          </text>

          {/* S_h = (Q Kᵀ) / √64 (T × T) */}
          <text
            x={s1X + s1W / 2}
            y={18}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 10.5, fill: 'var(--av-ink)' }}
          >
            Scores S = QKᵀ / √64 ({T} × {T})
          </text>
          {tokens.map((tok, c) => (
            <text
              key={c}
              x={s1X + c * s1ColW + s1ColW / 2}
              y={35}
              textAnchor="middle"
              className="av-svg-label"
              style={{ fontSize: 9 }}
            >
              {shortTok(tok)}
            </text>
          ))}
          {tokens.map((_, r) =>
            tokens.map((__, c) => {
              const cx = s1X + c * s1ColW;
              const ry = matY + r * rowH;
              const sc = head.scores[r][c];
              const f = activationFill(sc * 0.5);
              const isHi = inspected.r === r && inspected.c === c;
              return (
                <g
                  key={`${r}-${c}`}
                  style={{ cursor: 'pointer' }}
                  onMouseEnter={() => setHoverCell({ r, c })}
                  onClick={() => onSelectToken(r)}
                >
                  <rect
                    x={cx}
                    y={ry}
                    width={s1ColW}
                    height={rowH}
                    fill={f.color}
                    fillOpacity={f.opacity}
                    stroke={isHi ? 'var(--av-ink)' : 'var(--av-border)'}
                    strokeWidth={isHi ? 1.6 : 0.6}
                  />
                  <text
                    x={cx + s1ColW / 2}
                    y={ry + 14.5}
                    textAnchor="middle"
                    className={isHi ? 'av-svg-label-strong' : 'av-svg-label'}
                    style={{ fontSize: 9.5, fill: 'var(--av-ink)' }}
                  >
                    {sc >= 0 ? `+${sc.toFixed(2)}` : sc.toFixed(2)}
                  </text>
                </g>
              );
            })
          )}
          <rect x={s1X} y={matY} width={s1W} height={matH} fill="none" stroke="var(--av-border-strong)" strokeWidth={1} pointerEvents="none" />
        </svg>

        <div className="drawer-calc drawer-calc--fixed">
          <MathTex
            tex={`S[${inspected.r},${inspected.c}] = \\frac{q_{\\text{"${shortTok(tokens[inspected.r])}"}} \\cdot k_{\\text{"${shortTok(tokens[inspected.c])}"}}}{\\sqrt{64}} = ${head.scores[inspected.r][inspected.c].toFixed(2)}`}
          />
        </div>
      </div>

      {/* ==================== STEP 2: A_h = softmax(S_h + M_causal) ==================== */}
      <div className="stage-visual-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">
            2. Add causal mask (−∞ on future tokens) &amp; apply row-wise softmax
          </span>
        </div>

        <svg
          viewBox={`0 0 ${svgW} 170`}
          className="av-plot-svg stage-svg-frame"
          onMouseLeave={() => setHoverCell(null)}
        >
          <defs>
            <marker id="mha-step-arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-ink-muted)" />
            </marker>
          </defs>

          {/* Left: Raw Scores S */}
          <text
            x={s2X + s2W / 2}
            y={18}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 10.5 }}
          >
            Scores S ({T} × {T})
          </text>
          {tokens.map((tok, c) => (
            <text key={c} x={s2X + c * s2ColW + s2ColW / 2} y={35} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8.5 }}>
              {shortTok(tok)}
            </text>
          ))}
          {tokens.map((tok, r) => (
            <g key={r}>
              <text
                x={s2X - 6}
                y={matY + r * rowH + 14.5}
                textAnchor="end"
                className={r === tokenIdx ? 'av-svg-label-strong' : 'av-svg-label'}
                style={{
                  fontSize: 9.5,
                  cursor: 'pointer',
                  fill: r === tokenIdx ? 'var(--av-accent-primary)' : 'var(--av-ink-muted)',
                }}
                onClick={() => onSelectToken(r)}
              >
                {shortTok(tok)}
              </text>
              {tokens.map((_, c) => {
                const sc = head.scores[r][c];
                const f = activationFill(sc * 0.45);
                const isHi = inspected.r === r && inspected.c === c;
                return (
                  <g
                    key={c}
                    style={{ cursor: 'pointer' }}
                    onMouseEnter={() => setHoverCell({ r, c })}
                    onClick={() => onSelectToken(r)}
                  >
                    <rect
                      x={s2X + c * s2ColW}
                      y={matY + r * rowH}
                      width={s2ColW}
                      height={rowH}
                      fill={f.color}
                      fillOpacity={f.opacity}
                      stroke={isHi ? 'var(--av-ink)' : 'var(--av-border)'}
                      strokeWidth={isHi ? 1.5 : 0.6}
                    />
                    <text
                      x={s2X + c * s2ColW + s2ColW / 2}
                      y={matY + r * rowH + 14.5}
                      textAnchor="middle"
                      className="av-svg-label"
                      style={{ fontSize: 8.5, fill: 'var(--av-ink)' }}
                    >
                      {sc >= 0 ? `+${sc.toFixed(2)}` : sc.toFixed(2)}
                    </text>
                  </g>
                );
              })}
            </g>
          ))}
          <rect x={s2X} y={matY} width={s2W} height={matH} fill="none" stroke="var(--av-border-strong)" strokeWidth={1} pointerEvents="none" />

          {/* + operator */}
          <text x={280} y={midY + 5} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 15 }}>
            +
          </text>

          {/* Middle: Causal Mask M_causal */}
          <text
            x={mX + mW / 2}
            y={18}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 10.5, fill: 'var(--av-accent-secondary)' }}
          >
            Causal Mask M ({T} × {T})
          </text>
          {tokens.map((tok, c) => (
            <text key={c} x={mX + c * mColW + mColW / 2} y={35} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8.5 }}>
              {shortTok(tok)}
            </text>
          ))}
          {tokens.map((_, r) =>
            tokens.map((__, c) => {
              const masked = c > r;
              const isHi = inspected.r === r && inspected.c === c;
              return (
                <g
                  key={`${r}-${c}`}
                  style={{ cursor: 'pointer' }}
                  onMouseEnter={() => setHoverCell({ r, c })}
                  onClick={() => onSelectToken(r)}
                >
                  <rect
                    x={mX + c * mColW}
                    y={matY + r * rowH}
                    width={mColW}
                    height={rowH}
                    fill={masked ? 'var(--av-accent-secondary-soft)' : 'var(--av-bg)'}
                    stroke={isHi ? 'var(--av-ink)' : 'var(--av-border)'}
                    strokeWidth={isHi ? 1.5 : 0.6}
                  />
                  <text
                    x={mX + c * mColW + mColW / 2}
                    y={matY + r * rowH + 14.5}
                    textAnchor="middle"
                    className={masked ? 'av-svg-label-strong' : 'av-svg-label'}
                    style={{
                      fontSize: 9.5,
                      fill: masked ? 'var(--av-accent-secondary)' : 'var(--av-ink-subtle)',
                    }}
                  >
                    {masked ? '−∞' : '0'}
                  </text>
                </g>
              );
            })
          )}
          <rect x={mX} y={matY} width={mW} height={matH} fill="none" stroke="var(--av-border-strong)" strokeWidth={1} pointerEvents="none" />

          {/* -> softmax -> arrow */}
          <text x={490} y={midY - 8} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 9.5 }}>
            softmax
          </text>
          <line
            x1={462}
            y1={midY + 2}
            x2={518}
            y2={midY + 2}
            stroke="var(--av-ink-muted)"
            strokeWidth={1.3}
            markerEnd="url(#mha-step-arr)"
          />
          <text x={490} y={midY + 15} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8.5 }}>
            each row
          </text>

          {/* Right: Attention Weights A */}
          <text
            x={a2X + a2W / 2}
            y={18}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 10.5, fill: 'var(--av-accent-primary)' }}
          >
            Attention Weights A ({T} × {T})
          </text>
          {tokens.map((tok, c) => (
            <text key={c} x={a2X + c * a2ColW + a2ColW / 2} y={35} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8.5 }}>
              {shortTok(tok)}
            </text>
          ))}
          {tokens.map((_, r) =>
            tokens.map((__, c) => {
              const masked = c > r;
              const w = head.weights[r][c];
              const isHi = inspected.r === r && inspected.c === c;
              return (
                <g
                  key={`${r}-${c}`}
                  style={{ cursor: 'pointer' }}
                  onMouseEnter={() => setHoverCell({ r, c })}
                  onClick={() => onSelectToken(r)}
                >
                  <rect
                    x={a2X + c * a2ColW}
                    y={matY + r * rowH}
                    width={a2ColW}
                    height={rowH}
                    fill={masked ? 'var(--av-surface)' : `rgba(15, 114, 138, ${(0.08 + w * 0.78).toFixed(2)})`}
                    stroke={isHi ? 'var(--av-ink)' : 'var(--av-border)'}
                    strokeWidth={isHi ? 1.6 : 0.6}
                  />
                  <text
                    x={a2X + c * a2ColW + a2ColW / 2}
                    y={matY + r * rowH + 14.5}
                    textAnchor="middle"
                    className={isHi ? 'av-svg-label-strong' : 'av-svg-label'}
                    style={{
                      fontSize: 9.5,
                      fill: masked ? 'var(--av-ink-subtle)' : w > 0.55 ? '#FFFFFF' : 'var(--av-ink)',
                    }}
                  >
                    {masked ? '0%' : `${(w * 100).toFixed(0)}%`}
                  </text>
                </g>
              );
            })
          )}
          <rect x={a2X} y={matY} width={a2W} height={matH} fill="none" stroke="var(--av-border-strong)" strokeWidth={1} pointerEvents="none" />
          {/* Active token row highlight on A */}
          <rect
            x={a2X}
            y={matY + tokenIdx * rowH}
            width={a2W}
            height={rowH}
            fill="none"
            stroke="var(--av-accent-primary)"
            strokeWidth={1.5}
            pointerEvents="none"
          />
        </svg>

        <div className="drawer-calc drawer-calc--fixed">
          {inspectedMasked ? (
            <MathTex
              tex={`S[${inspected.r},${inspected.c}] + (-\\infty) = -\\infty \\;\\Rightarrow\\; A[${inspected.r},${inspected.c}] = \\mathrm{softmax}(-\\infty) = 0\\%`}
            />
          ) : (
            <MathTex
              tex={`S[${inspected.r},${inspected.c}] + 0 = ${head.scores[inspected.r][inspected.c].toFixed(2)} \\;\\xrightarrow{\\text{row softmax}}\\; A[${inspected.r},${inspected.c}] = ${(head.weights[inspected.r][inspected.c] * 100).toFixed(1)}\\%`}
            />
          )}
        </div>
      </div>

      {/* ==================== STEP 3: head_h = A_h × V_h ==================== */}
      <div className="stage-visual-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">
            3. Multiply attention weights by Values V — weighted sum for "{shortTok(tokens[tokenIdx])}"
          </span>
        </div>

        <svg
          viewBox={`0 0 ${svgW} 170`}
          className="av-plot-svg stage-svg-frame"
          onMouseLeave={() => setHoverSlot(null)}
        >
          {/* Left: Attention Weights A (T × T) */}
          <text
            x={a3X + a3W / 2}
            y={18}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 10.5, fill: 'var(--av-accent-primary)' }}
          >
            A ({T} × {T})
          </text>
          {tokens.map((tok, c) => (
            <text key={c} x={a3X + c * a3ColW + a3ColW / 2} y={35} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8.5 }}>
              {shortTok(tok)}
            </text>
          ))}
          {tokens.map((tok, r) => {
            const isActiveRow = r === tokenIdx;
            return (
              <g key={r} style={{ cursor: 'pointer' }} onClick={() => onSelectToken(r)}>
                <text
                  x={a3X - 5}
                  y={matY + r * rowH + 14.5}
                  textAnchor="end"
                  className={isActiveRow ? 'av-svg-label-strong' : 'av-svg-label'}
                  style={{
                    fontSize: 9.5,
                    fill: isActiveRow ? 'var(--av-accent-primary)' : 'var(--av-ink-muted)',
                  }}
                >
                  {shortTok(tok)}
                </text>
                {tokens.map((_, c) => {
                  const masked = c > r;
                  const w = head.weights[r][c];
                  return (
                    <g key={c} opacity={isActiveRow ? 1 : 0.35}>
                      <rect
                        x={a3X + c * a3ColW}
                        y={matY + r * rowH}
                        width={a3ColW}
                        height={rowH}
                        fill={masked ? 'var(--av-surface)' : `rgba(15, 114, 138, ${(0.08 + w * 0.78).toFixed(2)})`}
                        stroke="var(--av-border)"
                        strokeWidth={0.6}
                      />
                      <text
                        x={a3X + c * a3ColW + a3ColW / 2}
                        y={matY + r * rowH + 14.5}
                        textAnchor="middle"
                        className="av-svg-label"
                        style={{
                          fontSize: 8.5,
                          fill: masked ? 'var(--av-ink-subtle)' : w > 0.55 ? '#FFFFFF' : 'var(--av-ink)',
                        }}
                      >
                        {masked ? '0%' : `${(w * 100).toFixed(0)}%`}
                      </text>
                    </g>
                  );
                })}
              </g>
            );
          })}
          <rect x={a3X} y={matY} width={a3W} height={matH} fill="none" stroke="var(--av-border-strong)" strokeWidth={1} pointerEvents="none" />
          <rect
            x={a3X}
            y={matY + tokenIdx * rowH}
            width={a3W}
            height={rowH}
            fill="none"
            stroke="var(--av-accent-primary)"
            strokeWidth={1.6}
            pointerEvents="none"
          />

          {/* × operator */}
          <text x={244} y={midY + 5} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 15 }}>
            ×
          </text>

          {/* Middle: Values V (T × 64) */}
          <text
            x={vX + vW / 2}
            y={18}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 10.5, fill: 'var(--av-accent-secondary)' }}
          >
            V ({T} × 64)
          </text>
          {headSlots.map((slot, sIdx) => (
            <text
              key={sIdx}
              x={vColX[sIdx] + vCellW / 2}
              y={35}
              textAnchor="middle"
              className={activeSlot === sIdx ? 'av-svg-label-strong' : 'av-svg-label'}
              style={{
                fontSize: 8.5,
                fill: activeSlot === sIdx ? 'var(--av-accent-secondary)' : 'var(--av-ink-subtle)',
              }}
            >
              {slot.label}
            </text>
          ))}
          <text x={vX + vCellW * 3 + vEllW / 2} y={35} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9 }}>
            …
          </text>

          {tokens.map((tok, j) => {
            const ry = matY + j * rowH;
            const masked = j > tokenIdx;
            return (
              <g key={j} opacity={masked ? 0.3 : 1}>
                <text
                  x={vX - 5}
                  y={ry + 14.5}
                  textAnchor="end"
                  className="av-svg-label"
                  style={{ fontSize: 9, fill: masked ? 'var(--av-ink-subtle)' : 'var(--av-ink-muted)' }}
                >
                  {shortTok(tok)}
                </text>
                {headSlots.map((slot, sIdx) => {
                  const val = head.v[j][slot.vecIdx];
                  const f = activationFill(val);
                  const isColHi = activeSlot === sIdx && !masked;
                  return (
                    <g
                      key={sIdx}
                      style={{ cursor: 'pointer' }}
                      onMouseEnter={() => setHoverSlot(sIdx)}
                    >
                      <rect
                        x={vColX[sIdx]}
                        y={ry}
                        width={vCellW}
                        height={rowH}
                        fill={f.color}
                        fillOpacity={isColHi ? f.opacity : f.opacity * 0.45}
                        stroke="var(--av-border)"
                        strokeWidth={0.6}
                      />
                      <text
                        x={vColX[sIdx] + vCellW / 2}
                        y={ry + 14.5}
                        textAnchor="middle"
                        className="av-svg-label"
                        style={{
                          fontSize: 8.5,
                          fill: isColHi ? 'var(--av-ink)' : 'var(--av-ink-muted)',
                        }}
                      >
                        {val.toFixed(2)}
                      </text>
                    </g>
                  );
                })}
                <rect
                  x={vX + vCellW * 3}
                  y={ry}
                  width={vEllW}
                  height={rowH}
                  fill="var(--av-surface)"
                  stroke="var(--av-border)"
                  strokeWidth={0.6}
                />
                <text
                  x={vX + vCellW * 3 + vEllW / 2}
                  y={ry + 14.5}
                  textAnchor="middle"
                  className="av-svg-label"
                  style={{ fontSize: 9 }}
                >
                  …
                </text>
              </g>
            );
          })}
          <rect x={vX} y={matY} width={vW} height={matH} fill="none" stroke="var(--av-border-strong)" strokeWidth={1} pointerEvents="none" />
          {/* Highlight active column in V */}
          <rect
            x={vColX[activeSlot]}
            y={matY}
            width={vCellW}
            height={(tokenIdx + 1) * rowH}
            fill="none"
            stroke="var(--av-accent-secondary)"
            strokeWidth={1.6}
            pointerEvents="none"
          />

          {/* = operator */}
          <text x={490} y={midY + 5} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 15 }}>
            =
          </text>

          {/* Right: Head Output (T × 64) */}
          <text
            x={outX + outW / 2}
            y={18}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 10.5, fill: 'var(--av-accent-primary)' }}
          >
            Head {headIdx + 1} Output ({T} × 64)
          </text>
          {headSlots.map((slot, sIdx) => (
            <text
              key={sIdx}
              x={outColX[sIdx] + outCellW / 2}
              y={35}
              textAnchor="middle"
              className={activeSlot === sIdx ? 'av-svg-label-strong' : 'av-svg-label'}
              style={{
                fontSize: 8.5,
                fill: activeSlot === sIdx ? 'var(--av-accent-primary)' : 'var(--av-ink-subtle)',
              }}
            >
              {slot.label}
            </text>
          ))}
          <text x={outX + outCellW * 3 + outEllW / 2} y={35} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9 }}>
            …
          </text>

          {tokens.map((tok, r) => {
            const ry = matY + r * rowH;
            const isActiveRow = r === tokenIdx;
            return (
              <g key={r} style={{ cursor: 'pointer' }} onClick={() => onSelectToken(r)}>
                <text
                  x={outX - 5}
                  y={ry + 14.5}
                  textAnchor="end"
                  className={isActiveRow ? 'av-svg-label-strong' : 'av-svg-label'}
                  style={{
                    fontSize: 9,
                    fill: isActiveRow ? 'var(--av-accent-primary)' : 'var(--av-ink-muted)',
                  }}
                >
                  {shortTok(tok)}
                </text>
                {headSlots.map((slot, sIdx) => {
                  const val = head.context[r][slot.vecIdx];
                  const f = activationFill(val);
                  const isCellHi = isActiveRow && activeSlot === sIdx;
                  return (
                    <g
                      key={sIdx}
                      opacity={isActiveRow ? 1 : 0.35}
                      onMouseEnter={() => setHoverSlot(sIdx)}
                    >
                      <rect
                        x={outColX[sIdx]}
                        y={ry}
                        width={outCellW}
                        height={rowH}
                        fill={f.color}
                        fillOpacity={f.opacity}
                        stroke={isCellHi ? 'var(--av-ink)' : 'var(--av-border)'}
                        strokeWidth={isCellHi ? 1.6 : 0.6}
                      />
                      <text
                        x={outColX[sIdx] + outCellW / 2}
                        y={ry + 14.5}
                        textAnchor="middle"
                        className={isCellHi ? 'av-svg-label-strong' : 'av-svg-label'}
                        style={{ fontSize: 8.5, fill: 'var(--av-ink)' }}
                      >
                        {val.toFixed(2)}
                      </text>
                    </g>
                  );
                })}
                <rect
                  x={outX + outCellW * 3}
                  y={ry}
                  width={outEllW}
                  height={rowH}
                  fill="var(--av-surface)"
                  opacity={isActiveRow ? 1 : 0.35}
                  stroke="var(--av-border)"
                  strokeWidth={0.6}
                />
                <text
                  x={outX + outCellW * 3 + outEllW / 2}
                  y={ry + 14.5}
                  textAnchor="middle"
                  className="av-svg-label"
                  opacity={isActiveRow ? 1 : 0.35}
                  style={{ fontSize: 9 }}
                >
                  …
                </text>
              </g>
            );
          })}
          <rect x={outX} y={matY} width={outW} height={matH} fill="none" stroke="var(--av-border-strong)" strokeWidth={1} pointerEvents="none" />
          <rect
            x={outX}
            y={matY + tokenIdx * rowH}
            width={outW}
            height={rowH}
            fill="none"
            stroke="var(--av-accent-primary)"
            strokeWidth={1.6}
            pointerEvents="none"
          />
        </svg>

        <div className="drawer-calc drawer-calc--fixed">
          <span className="av-mono" style={{ fontSize: 12, color: 'var(--av-ink-muted)' }}>
            <strong style={{ color: 'var(--av-accent-primary)' }}>
              Head {headIdx + 1}[{tokenIdx}, dim {activeSlotInfo.label}]
            </strong>{' '}
            ={' '}
            {tokens
              .slice(0, tokenIdx + 1)
              .map((_, j) => `${(weightsRow[j] * 100).toFixed(0)}%·(${head.v[j][activeSlotInfo.vecIdx].toFixed(2)})`)
              .join(' + ')}{' '}
            = <strong style={{ color: 'var(--av-ink)' }}>{contextVec[activeSlotInfo.vecIdx].toFixed(2)}</strong>
          </span>
        </div>
      </div>

      {/* BOTTOM: Active token's 64-dim vector handed to W_O — [1, 2, 3, …, 64] */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Output · Head {headIdx + 1} for "{shortTok(tokens[tokenIdx])}" → to W_O</span>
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
            <strong style={{ color: 'var(--av-accent-primary)' }}>Head {activeHead + 1}</strong> (dims {activeHead * 64 + 1}–{(activeHead + 1) * 64} of 768)
          </span>
        </div>
      </div>

      {/* BOTTOM: Output vector handed to Residual Addition 1 — [1, 2, 3, …, 768] */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Output · to Residual Add (+)</span>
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
