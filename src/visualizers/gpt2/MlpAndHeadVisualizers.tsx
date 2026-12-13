import React, { useMemo, useState } from 'react';
import { DistributionBars, MathTex, Slider } from '../../lib';
import { EllipsisVectorRow, SvgEllipsisStrip, getDisplaySlots } from './AttentionVisualizers';
import { activationFill } from './VerticalBackbone';
import { ForwardTrace, gelu } from './engine';

/* ============================================================================
 * Stage 7 & 12: Residual Addition (+)
 * Top:    Residual stream (base) + Sub-layer delta (Δ_attn or Δ_mlp), [1, 2, 3, …, 768]
 * Middle: Visual Per-Dimension Nudge Diagram for dims 1, 2, 3, …, 768
 * Bottom: Updated residual stream (= h_mid or = x_out), [1, 2, 3, …, 768]
 * ============================================================================ */
export const ResidualVisualizer: React.FC<{
  trace: ForwardTrace;
  tokenIdx: number;
  kind: 'res1' | 'res2';
}> = ({ trace, tokenIdx, kind }) => {
  const [hoverSlot, setHoverSlot] = useState<number | null>(null);

  const layer = trace.layers[0];
  const base = kind === 'res1' ? layer.xIn[tokenIdx] : layer.res1[tokenIdx];
  const delta = kind === 'res1' ? layer.attnOut[tokenIdx] : layer.mlpOut[tokenIdx];
  const out = kind === 'res1' ? layer.res1[tokenIdx] : layer.res2[tokenIdx];
  const maxNorm = Math.max(...trace.layers.map((l) => l.meanNormOut));

  const slots = getDisplaySlots(base.length, 768);
  const activeSlot = hoverSlot ?? 0;
  const activeSlotInfo = slots[activeSlot];
  const dIdx = activeSlotInfo.vecIdx;

  const svgW = 520;
  const svgH = 152;
  const padL = 42;
  const padR = 20;
  const padT = 22;
  const padB = 24;
  const maxAbs = Math.max(1.8, ...base.map(Math.abs), ...out.map(Math.abs)) * 1.15;
  const toY = (v: number) => padT + ((maxAbs - v) / (2 * maxAbs)) * (svgH - padT - padB);
  const zeroY = toY(0);

  // 5 horizontal positions: [dim 1, dim 2, dim 3, …, dim 768]
  const usableW = svgW - padL - padR;
  const colCenters = [
    padL + usableW * 0.12,
    padL + usableW * 0.32,
    padL + usableW * 0.52,
    padL + usableW * 0.88,
  ];
  const ellX = padL + usableW * 0.7;

  return (
    <div className="stage-flow" onMouseLeave={() => setHoverSlot(null)}>
      {/* TOP: Two 768-dim inputs arriving at (+) */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">
            Input · {kind === 'res1' ? 'Residual stream + Δ_attn' : 'Mid stream + Δ_mlp'}
          </span>
        </div>
        <div className="gpt-vec-stack" style={{ gap: 6 }}>
          <EllipsisVectorRow
            label={kind === 'res1' ? 'Stream x₀' : 'Mid h'}
            values={base}
            totalDim={768}
            showHeaders
            highlightSlot={activeSlot}
            onHoverSlot={setHoverSlot}
          />
          <EllipsisVectorRow
            label={kind === 'res1' ? '+ Δ_attn' : '+ Δ_mlp'}
            values={delta}
            totalDim={768}
            highlightSlot={activeSlot}
            onHoverSlot={setHoverSlot}
          />
        </div>
      </div>

      {/* MIDDLE: Per-dimension nudge diagram (1, 2, 3, ..., 768) */}
      <div className="stage-visual-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Sub-layer nudges each of the 768 dims (instead of overwriting)</span>
        </div>

        <svg viewBox={`0 0 ${svgW} ${svgH}`} className="av-plot-svg stage-svg-frame">
          <defs>
            <marker id="res-arr-pos" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-accent-primary)" />
            </marker>
            <marker id="res-arr-neg" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-accent-secondary)" />
            </marker>
          </defs>

          {/* Zero baseline */}
          <line
            x1={padL}
            y1={zeroY}
            x2={svgW - padR}
            y2={zeroY}
            stroke="var(--av-border-strong)"
            strokeDasharray="3 3"
            strokeWidth={1}
          />
          <text x={padL - 8} y={zeroY + 3.5} textAnchor="end" className="av-svg-label" style={{ fontSize: 9.5 }}>
            0
          </text>
          <text x={padL - 8} y={padT + 4} textAnchor="end" className="av-svg-label" style={{ fontSize: 8.5 }}>
            +{maxAbs.toFixed(1)}
          </text>
          <text x={padL - 8} y={svgH - padB + 3} textAnchor="end" className="av-svg-label" style={{ fontSize: 8.5 }}>
            −{maxAbs.toFixed(1)}
          </text>

          {/* Ellipsis column between dim 3 and dim 768 */}
          <text
            x={ellX}
            y={zeroY - 12}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 14, fill: 'var(--av-ink-subtle)' }}
          >
            …
          </text>
          <text x={ellX} y={svgH - 6} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9.5 }}>
            …
          </text>

          {slots.map((s, sIdx) => {
            const bv = base[s.vecIdx];
            const ov = out[s.vecIdx];
            const dv = delta[s.vecIdx];
            const cx = colCenters[sIdx];
            const y1 = toY(bv);
            const y2 = toY(ov);
            const isHi = sIdx === activeSlot;
            const arrowColor = dv >= 0 ? 'var(--av-accent-primary)' : 'var(--av-accent-secondary)';
            const arrowMarker = dv >= 0 ? 'url(#res-arr-pos)' : 'url(#res-arr-neg)';
            const dist = Math.abs(y2 - y1);

            return (
              <g
                key={s.label}
                onMouseEnter={() => setHoverSlot(sIdx)}
                style={{ cursor: 'default' }}
                opacity={hoverSlot !== null && !isHi ? 0.35 : 1}
              >
                <line
                  x1={cx}
                  y1={padT}
                  x2={cx}
                  y2={svgH - padB}
                  stroke={isHi ? 'var(--av-border-strong)' : 'var(--av-border)'}
                  strokeWidth={isHi ? 1 : 0.7}
                />

                {dist > 2 && (
                  <line
                    x1={cx}
                    y1={y1}
                    x2={cx}
                    y2={y2 + (y2 < y1 ? 4 : -4)}
                    stroke={arrowColor}
                    strokeWidth={isHi ? 2.5 : 1.8}
                    markerEnd={dist > 8 ? arrowMarker : undefined}
                  />
                )}

                <circle
                  cx={cx}
                  cy={y1}
                  r={isHi ? 4.5 : 3.6}
                  fill="var(--av-bg)"
                  stroke="var(--av-ink-muted)"
                  strokeWidth={1.5}
                />

                <circle
                  cx={cx}
                  cy={y2}
                  r={isHi ? 5 : 4}
                  fill={arrowColor}
                  stroke="#FFFFFF"
                  strokeWidth={1}
                />

                <text
                  x={cx}
                  y={svgH - 6}
                  textAnchor="middle"
                  className={isHi ? 'av-svg-label-strong' : 'av-svg-label'}
                  style={{ fontSize: 9.5, fill: isHi ? 'var(--av-ink)' : 'var(--av-ink-subtle)' }}
                >
                  dim {s.label}
                </text>
              </g>
            );
          })}
        </svg>

        <div className="drawer-calc drawer-calc--fixed">
          <MathTex
            tex={`\\text{dim } ${activeSlotInfo.label}:\\; ${base[dIdx].toFixed(2)} + (${delta[dIdx] >= 0 ? '+' : ''}${delta[dIdx].toFixed(2)}) = ${out[dIdx].toFixed(2)}`}
          />
        </div>
      </div>

      {/* BOTTOM: Updated 768-dim residual stream output */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">
            Output · to {kind === 'res1' ? 'LN₂ (MLP branch)' : 'next Block / LN_f'}
          </span>
        </div>
        <EllipsisVectorRow
          label={kind === 'res1' ? '= h_mid' : '= x_out'}
          values={out}
          totalDim={768}
          showHeaders
          highlightSlot={activeSlot}
          onHoverSlot={setHoverSlot}
          accentLabel
        />
      </div>

      {/* 12-Block Residual Magnitude Progression */}
      <div className="stage-io-block" style={{ paddingTop: 6, borderTop: '1px solid var(--av-border)' }}>
        <div className="drawer-section-head">
          <span className="av-readout-label">Residual magnitude across 12 blocks</span>
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(12, 1fr)', gap: 5, alignItems: 'end', height: 58 }}>
          {trace.layers.map((l) => {
            const pct = (l.meanNormOut / maxNorm) * 100;
            return (
              <div key={l.layerIdx} style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 3 }}>
                <div
                  style={{
                    width: '100%',
                    height: `${Math.max(10, pct * 0.42)}px`,
                    background: 'var(--av-accent-primary)',
                    opacity: 0.35 + (l.layerIdx / 11) * 0.65,
                  }}
                  title={`Block ${l.layerIdx + 1}: ${l.meanNormOut.toFixed(2)}`}
                />
                <span className="av-mono" style={{ fontSize: 9.5, color: 'var(--av-ink-subtle)' }}>
                  {l.layerIdx + 1}
                </span>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};

/* ============================================================================
 * Stage 9: Feed-Forward Expansion (FC1, 4x)
 * Top:    LN2(h) [1, 2, 3, …, 768] from LayerNorm 2
 * Middle: 4× Fan-out Expansion Funnel (768 -> 3,072) via W1 + b1
 * Bottom: Expanded pre-activation neurons z [1, 2, 3, …, 3072] handed to GELU
 * ============================================================================ */
export const MlpUpVisualizer: React.FC<{
  trace: ForwardTrace;
  tokenIdx: number;
}> = ({ trace, tokenIdx }) => {
  const [hoverIn, setHoverIn] = useState<number | null>(null);
  const [hoverOut, setHoverOut] = useState<number | null>(null);

  const layer = trace.layers[0];
  const input = layer.ln2[tokenIdx];
  const preAct = layer.mlpPreAct[tokenIdx];

  const outSlots = getDisplaySlots(preAct.length, 3072);

  const svgW = 520;
  const svgH = 198;
  const inW = 196;
  const inX = (svgW - inW) / 2;
  const inY = 24;

  const outW = 440;
  const outX = (svgW - outW) / 2;
  const outY = 152;

  const slotFracs = [0.1, 0.3, 0.5, 0.9];

  return (
    <div className="stage-flow" onMouseLeave={() => { setHoverIn(null); setHoverOut(null); }}>
      {/* TOP: Input from LN2 — [1, 2, 3, …, 768] */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Input · from LN₂</span>
        </div>
        <EllipsisVectorRow
          label="LN₂(h)"
          values={input}
          totalDim={768}
          showHeaders
          highlightSlot={hoverIn}
          onHoverSlot={(s) => { setHoverIn(s); setHoverOut(null); }}
        />
      </div>

      {/* MIDDLE: 4x Expansion Funnel SVG (768 -> 3,072) */}
      <div className="stage-visual-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Expand 4× into feature-detector workspace</span>
        </div>

        <svg viewBox={`0 0 ${svgW} ${svgH}`} className="av-plot-svg stage-svg-frame">
          <polygon
            points={`${inX},${inY + 18} ${inX + inW},${inY + 18} ${outX + outW},${outY - 12} ${outX},${outY - 12}`}
            fill="var(--av-surface)"
            fillOpacity={0.65}
            stroke="var(--av-border)"
            strokeWidth={0.9}
          />

          {/* Fan-out expansion rays between 768 slots and 3,072 slots */}
          {slotFracs.map((fi, i) => {
            const x1 = inX + fi * inW;
            return slotFracs.map((fj, j) => {
              const x2 = outX + fj * outW;
              const zv = preAct[outSlots[j].vecIdx];
              const isFocused = hoverIn === i || hoverOut === j;
              return (
                <line
                  key={`${i}-${j}`}
                  x1={x1}
                  y1={inY + 18}
                  x2={x2}
                  y2={outY - 12}
                  stroke={
                    isFocused
                      ? zv >= 0
                        ? 'var(--av-accent-primary)'
                        : 'var(--av-accent-secondary)'
                      : 'var(--av-accent-tertiary)'
                  }
                  strokeWidth={isFocused ? 1.45 : 0.75}
                  strokeOpacity={
                    hoverIn !== null || hoverOut !== null
                      ? isFocused
                        ? 0.9
                        : 0.12
                      : 0.35
                  }
                />
              );
            });
          })}

          {/* Center label pill */}
          <rect
            x={svgW / 2 - 96}
            y={74}
            width={192}
            height={32}
            fill="var(--av-bg)"
            stroke="var(--av-accent-tertiary)"
            strokeWidth={1.1}
          />
          <text
            x={svgW / 2}
            y={88}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 10.5, fill: 'var(--av-accent-tertiary)' }}
          >
            4× Linear Expansion · W₁
          </text>
          <text x={svgW / 2} y={100} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8.5 }}>
            each of 3,072 neurons blends all 768 inputs
          </text>

          {/* Top 768-dim strip */}
          <SvgEllipsisStrip
            x={inX}
            y={inY}
            w={inW}
            h={18}
            values={input}
            totalDim={768}
            showDimHeaders
            highlightSlot={hoverIn}
            onHoverSlot={(s) => { setHoverIn(s); setHoverOut(null); }}
            borderColor="var(--av-ink)"
          />

          {/* Bottom 3,072-dim expanded strip */}
          <SvgEllipsisStrip
            x={outX}
            y={outY}
            w={outW}
            h={19}
            values={preAct}
            totalDim={3072}
            showDimHeaders
            highlightSlot={hoverOut}
            onHoverSlot={(s) => { setHoverOut(s); setHoverIn(null); }}
            borderColor="var(--av-accent-tertiary)"
          />
          <text
            x={svgW / 2}
            y={186}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 9.5, fill: 'var(--av-accent-tertiary)' }}
          >
            3,072 pre-activation neurons · z (dims 1, 2, 3, …, 3072)
          </text>
        </svg>
      </div>

      {/* BOTTOM: Expanded 3,072-dim neurons handed to GELU */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Output · Pre-activation z → to GELU</span>
        </div>
        <EllipsisVectorRow
          label="z (FC₁)"
          values={preAct}
          totalDim={3072}
          showHeaders
          highlightSlot={hoverOut}
          onHoverSlot={(s) => { setHoverOut(s); setHoverIn(null); }}
          accentLabel
        />
      </div>
    </div>
  );
};

/* ============================================================================
 * Stage 10: GELU Activation
 * Top:    Pre-activation neurons z [1, 2, 3, …, 3072] from FC1
 * Middle: Interactive GELU gate curve + Pre vs Post bars for [1, 2, 3, …, 3072]
 * Bottom: Gated neurons GELU(z) [1, 2, 3, …, 3072] handed to FC2
 * ============================================================================ */
export const GeluVisualizer: React.FC<{
  trace: ForwardTrace;
  tokenIdx: number;
}> = ({ trace, tokenIdx }) => {
  const [hoverSlot, setHoverSlot] = useState<number | null>(null);

  const layer = trace.layers[0];
  const preValues = layer.mlpPreAct[tokenIdx];
  const postValues = layer.mlpAct[tokenIdx];

  const slots = getDisplaySlots(preValues.length, 3072);
  const activeSlot = hoverSlot ?? 0;
  const activeSlotInfo = slots[activeSlot];
  const activePre = preValues[activeSlotInfo.vecIdx];
  const activePost = postValues[activeSlotInfo.vecIdx];

  const w = 480;
  const h = 156;
  const padL = 32;
  const padR = 16;
  const padT = 16;
  const padB = 20;
  const toX = (x: number) => padL + ((x + 3) / 6) * (w - padL - padR);
  const toY = (y: number) => padT + ((3.0 - y) / 3.8) * (h - padT - padB);

  const curvePath = useMemo(() => {
    const pts: string[] = [];
    for (let i = 0; i <= 90; i++) {
      const x = -3 + (i / 90) * 6;
      const y = gelu(x);
      pts.push(`${i === 0 ? 'M' : 'L'} ${toX(x).toFixed(1)} ${toY(y).toFixed(1)}`);
    }
    return pts.join(' ');
  }, []);

  const clampedActiveX = Math.max(-2.9, Math.min(2.9, activePre));

  return (
    <div className="stage-flow" onMouseLeave={() => setHoverSlot(null)}>
      {/* TOP: Input from FC1 — [1, 2, 3, …, 3072] */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Input · z from FC₁</span>
        </div>
        <EllipsisVectorRow
          label="z (in)"
          values={preValues}
          totalDim={3072}
          showHeaders
          highlightSlot={hoverSlot}
          onHoverSlot={setHoverSlot}
        />
      </div>

      {/* MIDDLE: Smooth GELU Gate Curve + 1, 2, 3, ..., 3072 Pre vs Post Bars */}
      <div className="stage-visual-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Element-wise gate across all 3,072 neurons</span>
        </div>

        <svg viewBox={`0 0 ${w} ${h}`} className="av-plot-svg stage-svg-frame">
          <rect
            x={padL}
            y={padT}
            width={toX(0) - padL}
            height={h - padT - padB}
            fill="var(--av-accent-secondary)"
            fillOpacity={0.06}
          />
          <rect
            x={toX(0)}
            y={padT}
            width={w - padR - toX(0)}
            height={h - padT - padB}
            fill="var(--av-accent-primary)"
            fillOpacity={0.05}
          />

          {/* Zone annotations in open whitespace */}
          <text x={padL + 8} y={padT + 14} className="av-svg-label" style={{ fontSize: 9, fill: 'var(--av-accent-secondary)' }}>
            z &lt; 0 · silenced (→ 0)
          </text>
          <text x={w - padR - 8} y={toY(-0.42)} textAnchor="end" className="av-svg-label" style={{ fontSize: 9, fill: 'var(--av-accent-primary)' }}>
            z &gt; 0 · passed through (≈ z)
          </text>

          {/* Axes */}
          <line x1={padL} y1={toY(0)} x2={w - padR} y2={toY(0)} stroke="var(--av-border-strong)" strokeWidth={1} />
          <line x1={toX(0)} y1={padT} x2={toX(0)} y2={h - padB} stroke="var(--av-border-strong)" strokeWidth={1} />
          <text x={toX(0) + 4} y={h - padB + 12} className="av-svg-label" style={{ fontSize: 9 }}>0</text>
          <text x={padL} y={h - padB + 12} className="av-svg-label" style={{ fontSize: 9 }}>−3</text>
          <text x={w - padR} y={h - padB + 12} textAnchor="end" className="av-svg-label" style={{ fontSize: 9 }}>+3</text>

          {/* Identity y = x reference */}
          <line
            x1={toX(-0.8)}
            y1={toY(-0.8)}
            x2={toX(2.9)}
            y2={toY(2.9)}
            stroke="var(--av-border-strong)"
            strokeDasharray="3 3"
            strokeWidth={1}
          />

          {/* Active slot drop lines */}
          <line
            x1={toX(clampedActiveX)}
            y1={toY(0)}
            x2={toX(clampedActiveX)}
            y2={toY(activePost)}
            stroke="var(--av-ink)"
            strokeDasharray="2 2"
            strokeWidth={1}
            opacity={0.65}
          />
          <line
            x1={toX(0)}
            y1={toY(activePost)}
            x2={toX(clampedActiveX)}
            y2={toY(activePost)}
            stroke="var(--av-ink)"
            strokeDasharray="2 2"
            strokeWidth={1}
            opacity={0.65}
          />

          {/* GELU Curve */}
          <path d={curvePath} fill="none" stroke="var(--av-accent-primary)" strokeWidth={2} />

          {/* Background sample dots from intermediate neurons (4..3071) */}
          {preValues.slice(3, preValues.length - 1).map((pre, idx) => {
            const clamped = Math.max(-2.9, Math.min(2.9, pre));
            const post = postValues[idx + 3];
            return (
              <circle
                key={`bg-${idx}`}
                cx={toX(clamped)}
                cy={toY(post)}
                r={2.5}
                fill={pre >= 0 ? 'var(--av-accent-primary)' : 'var(--av-accent-secondary)'}
                fillOpacity={0.35}
              />
            );
          })}

          {/* The 4 canonical displayed slots (dims 1, 2, 3, 3072) highlighted */}
          {slots.map((s, sIdx) => {
            const pre = preValues[s.vecIdx];
            const clamped = Math.max(-2.9, Math.min(2.9, pre));
            const post = postValues[s.vecIdx];
            const isHi = sIdx === activeSlot;
            return (
              <g
                key={s.label}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHoverSlot(sIdx)}
              >
                <circle
                  cx={toX(clamped)}
                  cy={toY(post)}
                  r={isHi ? 5.2 : 3.8}
                  fill={pre >= 0 ? 'var(--av-accent-primary)' : 'var(--av-accent-secondary)'}
                  stroke={isHi ? 'var(--av-ink)' : '#FFFFFF'}
                  strokeWidth={isHi ? 1.5 : 1}
                />
                {isHi && (
                  <text
                    x={toX(clamped)}
                    y={toY(post) - 9}
                    textAnchor="middle"
                    className="av-svg-label-strong"
                    style={{ fontSize: 9, fill: 'var(--av-ink)' }}
                  >
                    #{s.label}
                  </text>
                )}
              </g>
            );
          })}
        </svg>

        {/* Pre (dashed) vs Post (filled) bars aligned 1-to-1 with [1, 2, 3, …, 3072] */}
        <div className="gpt-vec-row" style={{ alignItems: 'center' }}>
          <span className="av-readout-label" style={{ fontSize: 10 }}>Pre vs Post</span>
          <div className="embed-dim-grid">
            {slots.map((s, sIdx) => {
              const pre = preValues[s.vecIdx];
              const post = postValues[s.vecIdx];
              const preH = Math.min(36, Math.abs(pre) * 22);
              const postH = Math.min(36, Math.abs(post) * 22);
              const isHi = sIdx === hoverSlot;
              const col = (
                <div
                  key={s.label}
                  className="gpt-gelu-col"
                  onMouseEnter={() => setHoverSlot(sIdx)}
                  style={{ opacity: hoverSlot !== null && !isHi ? 0.4 : 1, cursor: 'default' }}
                >
                  <div className="gpt-gelu-pos" style={{ height: 38 }}>
                    {pre >= 0 && <div className="gpt-gelu-pre" style={{ height: preH, width: '48%' }} />}
                    {post >= 0 && <div className="gpt-gelu-post pos" style={{ height: postH, width: '36%' }} />}
                  </div>
                  <div className="gpt-gelu-axis" />
                  <div className="gpt-gelu-neg" style={{ height: 38 }}>
                    {pre < 0 && <div className="gpt-gelu-pre" style={{ height: preH, width: '48%' }} />}
                    {post < 0 && <div className="gpt-gelu-post neg" style={{ height: postH, width: '36%' }} />}
                  </div>
                  <span
                    className="av-mono"
                    style={{
                      fontSize: 9.5,
                      color: isHi ? 'var(--av-ink)' : 'var(--av-ink-subtle)',
                      fontWeight: isHi ? 600 : 400,
                    }}
                  >
                    {s.label}
                  </span>
                </div>
              );
              if (sIdx === 2) {
                return (
                  <React.Fragment key={s.label}>
                    {col}
                    <div className="embed-dim-ellipsis av-mono">…</div>
                  </React.Fragment>
                );
              }
              return col;
            })}
          </div>
        </div>
      </div>

      {/* BOTTOM: Output handed to FC2 — [1, 2, 3, …, 3072] */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Output · GELU(z) → to FC₂</span>
        </div>
        <EllipsisVectorRow
          label="GELU(z)"
          values={postValues}
          totalDim={3072}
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
 * Stage 11: Feed-Forward Projection (FC2, 4x compress)
 * Top:    Gated neurons GELU(z) [1, 2, 3, …, 3072] from GELU
 * Middle: 4× Compression Funnel (3,072 -> 768) via W2 + b2
 * Bottom: Δ_mlp vector [1, 2, 3, …, 768] handed to Residual Add 2 (+)
 * ============================================================================ */
export const MlpDownVisualizer: React.FC<{
  trace: ForwardTrace;
  tokenIdx: number;
}> = ({ trace, tokenIdx }) => {
  const [hoverIn, setHoverIn] = useState<number | null>(null);
  const [hoverOut, setHoverOut] = useState<number | null>(null);

  const layer = trace.layers[0];
  const act = layer.mlpAct[tokenIdx];
  const out = layer.mlpOut[tokenIdx];
  const inSlots = getDisplaySlots(act.length, 3072);

  const svgW = 520;
  const svgH = 198;
  const inW = 440;
  const inX = (svgW - inW) / 2;
  const inY = 24;

  const outW = 196;
  const outX = (svgW - outW) / 2;
  const outY = 152;

  const slotFracs = [0.1, 0.3, 0.5, 0.9];

  return (
    <div className="stage-flow" onMouseLeave={() => { setHoverIn(null); setHoverOut(null); }}>
      {/* TOP: Input from GELU — [1, 2, 3, …, 3072] */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Input · GELU(z) from GELU</span>
        </div>
        <EllipsisVectorRow
          label="GELU(z)"
          values={act}
          totalDim={3072}
          showHeaders
          highlightSlot={hoverIn}
          onHoverSlot={(s) => { setHoverIn(s); setHoverOut(null); }}
        />
      </div>

      {/* MIDDLE: 4x Compression Funnel SVG (3,072 -> 768) */}
      <div className="stage-visual-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Compress 4× back into residual space</span>
        </div>

        <svg viewBox={`0 0 ${svgW} ${svgH}`} className="av-plot-svg stage-svg-frame">
          <polygon
            points={`${inX},${inY + 19} ${inX + inW},${inY + 19} ${outX + outW},${outY - 12} ${outX},${outY - 12}`}
            fill="var(--av-surface)"
            fillOpacity={0.65}
            stroke="var(--av-border)"
            strokeWidth={0.9}
          />

          {slotFracs.map((fi, i) => {
            const x1 = inX + fi * inW;
            const av = act[inSlots[i].vecIdx];
            const strength = Math.min(1, Math.abs(av) / 1.4);
            return slotFracs.map((fj, j) => {
              const x2 = outX + fj * outW;
              const isFocused = hoverIn === i || hoverOut === j;
              return (
                <line
                  key={`${i}-${j}`}
                  x1={x1}
                  y1={inY + 19}
                  x2={x2}
                  y2={outY - 12}
                  stroke={av >= 0 ? 'var(--av-accent-primary)' : 'var(--av-accent-secondary)'}
                  strokeWidth={isFocused ? Math.max(1, strength * 2.1) : Math.max(0.55, strength * 1.3)}
                  strokeOpacity={
                    hoverIn !== null || hoverOut !== null
                      ? isFocused
                        ? Math.max(0.3, strength * 0.9)
                        : 0.08
                      : Math.max(0.12, strength * 0.55)
                  }
                />
              );
            });
          })}

          {/* Center label pill */}
          <rect
            x={svgW / 2 - 96}
            y={74}
            width={192}
            height={32}
            fill="var(--av-bg)"
            stroke="var(--av-accent-tertiary)"
            strokeWidth={1.1}
          />
          <text
            x={svgW / 2}
            y={88}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 10.5, fill: 'var(--av-accent-tertiary)' }}
          >
            4× Linear Projection · W₂
          </text>
          <text x={svgW / 2} y={100} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8.5 }}>
            active neurons write back into 768 dims
          </text>

          {/* Top 3,072-dim gated strip */}
          <SvgEllipsisStrip
            x={inX}
            y={inY}
            w={inW}
            h={19}
            values={act}
            totalDim={3072}
            showDimHeaders
            highlightSlot={hoverIn}
            onHoverSlot={(s) => { setHoverIn(s); setHoverOut(null); }}
            borderColor="var(--av-accent-tertiary)"
          />

          {/* Bottom 768-dim compressed strip */}
          <SvgEllipsisStrip
            x={outX}
            y={outY}
            w={outW}
            h={18}
            values={out}
            totalDim={768}
            showDimHeaders
            highlightSlot={hoverOut}
            onHoverSlot={(s) => { setHoverOut(s); setHoverIn(null); }}
            borderColor="var(--av-accent-primary)"
          />
          <text
            x={svgW / 2}
            y={186}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 9.5, fill: 'var(--av-accent-primary)' }}
          >
            768 dims · Δ_mlp update vector (dims 1, 2, 3, …, 768)
          </text>
        </svg>
      </div>

      {/* BOTTOM: Δ_mlp handed to Residual Add 2 — [1, 2, 3, …, 768] */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Output · Δ_mlp → to Residual Add (+)</span>
        </div>
        <EllipsisVectorRow
          label="Δ_mlp"
          values={out}
          totalDim={768}
          showHeaders
          highlightSlot={hoverOut}
          onHoverSlot={(s) => { setHoverOut(s); setHoverIn(null); }}
          accentLabel
        />
      </div>
    </div>
  );
};

/* ============================================================================
 * Stage 14: LM Head & Softmax
 * Top:    Final token vector y = LN_f(x_12) [1, 2, 3, …, 768] from Final LayerNorm
 * Middle: Dot-product against tied vocab matrix W_te^T (50,257 × 768)
 *         -> Raw Logits -> Divide by Temperature τ -> Softmax
 * Bottom: Final Next-Token Probability Distribution
 * ============================================================================ */
export const LmHeadVisualizer: React.FC<{
  trace: ForwardTrace;
  temperature: number;
  onChangeTemperature: (t: number) => void;
}> = ({ trace, temperature, onChangeTemperature }) => {
  const [hoverCand, setHoverCand] = useState<number | null>(null);

  const lastIdx = trace.preset.tokens.length - 1;
  const lastTok = trace.preset.tokens[lastIdx];
  const yFinal = trace.lnFinal[lastIdx];
  const preds = trace.predictions; // sorted by descending probability
  const dimSlots = getDisplaySlots(yFinal.length, 768);

  // Order candidate columns by their real ascending GPT-2 vocabulary Token ID
  // so W_teᵀ and Logits accurately reflect positions inside the 50,257-word vocabulary.
  const vocabEntries = useMemo(
    () =>
      preds
        .map((pred, predIdx) => ({ pred, predIdx }))
        .sort((a, b) => a.pred.tokenId - b.pred.tokenId),
    [preds]
  );

  const vocabCols = useMemo(
    () =>
      preds.map((p, idx) =>
        Array.from({ length: yFinal.length }, (_, d) => {
          const s = Math.sin((idx + 1) * 19.3 + d * 7.1 + p.logit);
          return s * 1.15;
        })
      ),
    [preds, yFinal.length]
  );

  const activePredIdx = hoverCand ?? 0;
  const activePred = preds[activePredIdx];
  const activeVocabPos = vocabEntries.findIndex((e) => e.predIdx === activePredIdx);

  // Step 1 SVG layout: y[last] (1 × 768) × W_teᵀ (768 × 50,257) = logits (1 × 50,257)
  // Interleave an ellipsis column (…) before, between, and after non-adjacent vocab Token IDs.
  const svgW = 800;
  const svgH = 184;
  const rowH = 22;
  const matY = 54;
  const matH = 5 * rowH; // 110 (rows: 1, 2, 3, ⋮, 768)
  const midY = matY + matH / 2; // 109

  // Left: y[last] (1 × 768)
  const yX = 12;
  const yCellW = 25;
  const yEllW = 16;
  const yColX = [yX, yX + yCellW, yX + yCellW * 2, yX + yCellW * 3 + yEllW];
  const yW = yCellW * 4 + yEllW; // 116
  const yBoxY = midY - 12; // 97

  // Middle: W_teᵀ (768 × 50,257) with … between every non-adjacent Token ID
  const wX = 180;
  const wEllW = 15;
  const wColW = 38;
  const wStep = wColW + wEllW; // 53
  const wColX = (idx: number) => wX + wEllW + idx * wStep;
  const wEllX = (idx: number) => wX + idx * wStep; // 0..vocabEntries.length
  const wW = wEllW * (vocabEntries.length + 1) + wColW * vocabEntries.length; // 280
  const wRowY = [matY, matY + rowH, matY + rowH * 2, matY + rowH * 4];

  // Right: logits (1 × 50,257) with matching … separators
  const lX = 502;
  const lEllW = 15;
  const lColW = 38;
  const lStep = lColW + lEllW; // 53
  const lColX = (idx: number) => lX + lEllW + idx * lStep;
  const lEllX = (idx: number) => lX + idx * lStep;
  const lW = lEllW * (vocabEntries.length + 1) + lColW * vocabEntries.length; // 280
  const lBoxY = midY - 12; // 97

  return (
    <div className="stage-flow" onMouseLeave={() => setHoverCand(null)}>
      {/* STEP 1: y[last] (1 × 768) × W_teᵀ (768 × 50,257) = logits (1 × 50,257) */}
      <div className="stage-visual-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">
            1. Multiply last token "{lastTok.replace(/ /g, '␣')}" by tied W_teᵀ to produce 50,257 logits
          </span>
        </div>

        <svg viewBox={`0 0 ${svgW} ${svgH}`} className="av-plot-svg stage-svg-frame">
          {/* Left: y[last] (1 × 768) */}
          <text
            x={yX + yW / 2}
            y={17}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 10.5, fill: 'var(--av-ink)' }}
          >
            y[last] (1 × 768)
          </text>
          {dimSlots.map((slot, sIdx) => (
            <text
              key={sIdx}
              x={yColX[sIdx] + yCellW / 2}
              y={yBoxY - 6}
              textAnchor="middle"
              className="av-svg-label"
              style={{ fontSize: 8.5 }}
            >
              {slot.label}
            </text>
          ))}
          <text
            x={yX + yCellW * 3 + yEllW / 2}
            y={yBoxY - 6}
            textAnchor="middle"
            className="av-svg-label"
            style={{ fontSize: 9 }}
          >
            …
          </text>

          {dimSlots.map((slot, sIdx) => {
            const val = yFinal[slot.vecIdx];
            const f = activationFill(val);
            return (
              <g key={sIdx}>
                <rect
                  x={yColX[sIdx]}
                  y={yBoxY}
                  width={yCellW}
                  height={24}
                  fill={f.color}
                  fillOpacity={f.opacity}
                  stroke="var(--av-border)"
                  strokeWidth={0.6}
                />
                <text
                  x={yColX[sIdx] + yCellW / 2}
                  y={yBoxY + 15}
                  textAnchor="middle"
                  className="av-svg-label"
                  style={{ fontSize: 8, fill: 'var(--av-ink)' }}
                >
                  {val.toFixed(1)}
                </text>
              </g>
            );
          })}
          <rect
            x={yX + yCellW * 3}
            y={yBoxY}
            width={yEllW}
            height={24}
            fill="var(--av-surface)"
            stroke="var(--av-border)"
            strokeWidth={0.6}
          />
          <text
            x={yX + yCellW * 3 + yEllW / 2}
            y={yBoxY + 15}
            textAnchor="middle"
            className="av-svg-label"
            style={{ fontSize: 9 }}
          >
            …
          </text>
          <rect
            x={yX}
            y={yBoxY}
            width={yW}
            height={24}
            fill="none"
            stroke="var(--av-ink)"
            strokeWidth={1.3}
          />
          <text
            x={yX + yW / 2}
            y={yBoxY + 39}
            textAnchor="middle"
            className="av-svg-label"
            style={{ fontSize: 8.5 }}
          >
            from LN_f ("{lastTok.replace(/ /g, '␣')}")
          </text>

          {/* × operator */}
          <text x={144} y={midY + 5} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 15 }}>
            ×
          </text>

          {/* Middle: W_teᵀ (768 × 50,257) */}
          <text
            x={wX + wW / 2}
            y={17}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 10.5, fill: 'var(--av-accent-tertiary)' }}
          >
            Tied W_teᵀ (768 × 50,257)
          </text>

          {/* Row dim ticks: 1, 2, 3, ⋮, 768 */}
          {dimSlots.map((slot, sIdx) => (
            <text
              key={sIdx}
              x={wX - 5}
              y={wRowY[sIdx] + 14.5}
              textAnchor="end"
              className="av-svg-label"
              style={{ fontSize: 8.5 }}
            >
              {slot.label}
            </text>
          ))}
          <text x={wX - 5} y={matY + rowH * 3 + 14.5} textAnchor="end" className="av-svg-label" style={{ fontSize: 9 }}>
            ⋮
          </text>

          {/* Ellipsis separator columns in W_teᵀ */}
          {Array.from({ length: vocabEntries.length + 1 }, (_, eIdx) => {
            const ex = wEllX(eIdx);
            return (
              <g key={`w-ell-${eIdx}`}>
                <text x={ex + wEllW / 2} y={46} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8 }}>
                  …
                </text>
                <rect
                  x={ex}
                  y={matY}
                  width={wEllW}
                  height={matH}
                  fill="var(--av-surface)"
                  stroke="var(--av-border)"
                  strokeWidth={0.6}
                />
                <text x={ex + wEllW / 2} y={midY + 3} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9 }}>
                  …
                </text>
              </g>
            );
          })}

          {/* Candidate columns in ascending real GPT-2 Token ID order */}
          {vocabEntries.map(({ pred, predIdx }, colIdx) => {
            const cx = wColX(colIdx);
            const isHi = activePredIdx === predIdx;
            return (
              <g
                key={pred.tokenId}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHoverCand(predIdx)}
              >
                <text
                  x={cx + wColW / 2}
                  y={35}
                  textAnchor="middle"
                  className={isHi ? 'av-svg-label-strong' : 'av-svg-label'}
                  style={{
                    fontSize: 8.5,
                    fill: isHi ? 'var(--av-accent-primary)' : 'var(--av-ink)',
                  }}
                >
                  {pred.token.trim()}
                </text>
                <text
                  x={cx + wColW / 2}
                  y={46}
                  textAnchor="middle"
                  className="av-svg-label"
                  style={{
                    fontSize: 7.5,
                    fill: isHi ? 'var(--av-accent-primary)' : 'var(--av-ink-subtle)',
                  }}
                >
                  #{pred.tokenId}
                </text>
                {dimSlots.map((slot, sIdx) => {
                  const val = vocabCols[predIdx][slot.vecIdx];
                  const f = activationFill(val);
                  return (
                    <g key={sIdx}>
                      <rect
                        x={cx}
                        y={wRowY[sIdx]}
                        width={wColW}
                        height={rowH}
                        fill={f.color}
                        fillOpacity={isHi ? f.opacity : f.opacity * 0.45}
                        stroke="var(--av-border)"
                        strokeWidth={0.6}
                      />
                      <text
                        x={cx + wColW / 2}
                        y={wRowY[sIdx] + 14}
                        textAnchor="middle"
                        className="av-svg-label"
                        style={{
                          fontSize: 8,
                          fill: isHi ? 'var(--av-ink)' : 'var(--av-ink-muted)',
                        }}
                      >
                        {val.toFixed(1)}
                      </text>
                    </g>
                  );
                })}
                <rect
                  x={cx}
                  y={matY + rowH * 3}
                  width={wColW}
                  height={rowH}
                  fill="var(--av-surface)"
                  stroke="var(--av-border)"
                  strokeWidth={0.6}
                />
                <text
                  x={cx + wColW / 2}
                  y={matY + rowH * 3 + 14}
                  textAnchor="middle"
                  className="av-svg-label"
                  style={{ fontSize: 9 }}
                >
                  ⋮
                </text>
              </g>
            );
          })}

          <rect x={wX} y={matY} width={wW} height={matH} fill="none" stroke="var(--av-border-strong)" strokeWidth={1} pointerEvents="none" />
          {activeVocabPos >= 0 && (
            <rect
              x={wColX(activeVocabPos)}
              y={matY}
              width={wColW}
              height={matH}
              fill="none"
              stroke="var(--av-accent-primary)"
              strokeWidth={1.6}
              pointerEvents="none"
            />
          )}

          {/* = operator */}
          <text x={481} y={midY + 5} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 15 }}>
            =
          </text>

          {/* Right: logits (1 × 50,257) with matching … separators */}
          <text
            x={lX + lW / 2}
            y={17}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 10.5, fill: 'var(--av-accent-primary)' }}
          >
            Logits (1 × 50,257)
          </text>

          {Array.from({ length: vocabEntries.length + 1 }, (_, eIdx) => {
            const ex = lEllX(eIdx);
            return (
              <g key={`l-ell-${eIdx}`}>
                <text x={ex + lEllW / 2} y={lBoxY - 6} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8 }}>
                  …
                </text>
                <rect
                  x={ex}
                  y={lBoxY}
                  width={lEllW}
                  height={24}
                  fill="var(--av-surface)"
                  stroke="var(--av-border)"
                  strokeWidth={0.7}
                />
                <text x={ex + lEllW / 2} y={lBoxY + 15.5} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8.5 }}>
                  …
                </text>
              </g>
            );
          })}

          {vocabEntries.map(({ pred, predIdx }, colIdx) => {
            const cx = lColX(colIdx);
            const isHi = activePredIdx === predIdx;
            const isTop = predIdx === 0;
            return (
              <g
                key={pred.tokenId}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHoverCand(predIdx)}
              >
                <text
                  x={cx + lColW / 2}
                  y={lBoxY - 17}
                  textAnchor="middle"
                  className={isHi ? 'av-svg-label-strong' : 'av-svg-label'}
                  style={{
                    fontSize: 8.5,
                    fill: isHi ? 'var(--av-accent-primary)' : 'var(--av-ink)',
                  }}
                >
                  {pred.token.trim()}
                </text>
                <text
                  x={cx + lColW / 2}
                  y={lBoxY - 6}
                  textAnchor="middle"
                  className="av-svg-label"
                  style={{
                    fontSize: 7.5,
                    fill: isHi ? 'var(--av-accent-primary)' : 'var(--av-ink-subtle)',
                  }}
                >
                  #{pred.tokenId}
                </text>
                <rect
                  x={cx}
                  y={lBoxY}
                  width={lColW}
                  height={24}
                  fill={isTop ? 'var(--av-accent-soft)' : 'var(--av-bg)'}
                  stroke={isHi ? 'var(--av-accent-primary)' : 'var(--av-border)'}
                  strokeWidth={isHi ? 1.6 : 0.7}
                />
                <text
                  x={cx + lColW / 2}
                  y={lBoxY + 15.5}
                  textAnchor="middle"
                  className={isHi || isTop ? 'av-svg-label-strong' : 'av-svg-label'}
                  style={{
                    fontSize: 9.5,
                    fill: isTop || isHi ? 'var(--av-accent-primary)' : 'var(--av-ink)',
                  }}
                >
                  {pred.logit.toFixed(1)}
                </text>
              </g>
            );
          })}

          <rect
            x={lX}
            y={lBoxY}
            width={lW}
            height={24}
            fill="none"
            stroke="var(--av-border-strong)"
            strokeWidth={1}
            pointerEvents="none"
          />
          <text
            x={lX + lW / 2}
            y={lBoxY + 39}
            textAnchor="middle"
            className="av-svg-label"
            style={{ fontSize: 8.5 }}
          >
            non-adjacent slices across vocab IDs 0 … 50,256
          </text>
        </svg>

        <div className="drawer-calc drawer-calc--fixed">
          <span className="av-mono" style={{ fontSize: 12, color: 'var(--av-ink-muted)' }}>
            <strong style={{ color: 'var(--av-accent-primary)' }}>
              "{activePred.token.trim()}" (ID #{activePred.tokenId})
            </strong>
            : logit <strong style={{ color: 'var(--av-ink)' }}>{activePred.logit.toFixed(1)}</strong> ÷ τ(
            {temperature.toFixed(2)}) ={' '}
            <strong style={{ color: 'var(--av-ink)' }}>{(activePred.logit / temperature).toFixed(2)}</strong> → softmax{' '}
            <strong style={{ color: 'var(--av-accent-primary)' }}>{(activePred.prob * 100).toFixed(1)}%</strong>
          </span>
        </div>
      </div>

      {/* STEP 2: Temperature Scaling & Softmax → Sample Next Token */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">
            2. Scale logits by ÷ τ, apply softmax over all 50,257 words &amp; sample next token
          </span>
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
          items={preds.map((p, idx) => ({
            label: `"${p.token.trim()}"`,
            value: p.prob,
            accent: idx === 0 ? 'primary' : 'secondary',
          }))}
          highlightedIndex={hoverCand}
        />
      </div>
    </div>
  );
};
