import React, { useMemo, useState } from 'react';
import { DistributionBars, MathTex, Slider } from '../../lib';
import { EllipsisVectorRow, SvgEllipsisStrip, getDisplaySlots } from './AttentionVisualizers';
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
          <span className="av-mono stage-dim-tag">768 dims · element-wise +</span>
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
          <span className="av-mono stage-dim-tag">○ before → ● after</span>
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
          <span className="av-mono stage-dim-tag">768 dims</span>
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
          <span className="av-mono stage-dim-tag">‖x_out‖ grows gradually</span>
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
          <span className="av-mono stage-dim-tag">768 dims</span>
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
          <span className="av-mono stage-dim-tag">768 → 3,072 (W₁ + b₁)</span>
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
          <span className="av-mono stage-dim-tag">
            {hoverOut !== null
              ? `dim ${outSlots[hoverOut].label}: z = ${preAct[outSlots[hoverOut].vecIdx] >= 0 ? '+' : ''}${preAct[outSlots[hoverOut].vecIdx].toFixed(2)}`
              : '3,072 neurons'}
          </span>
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
          <span className="av-mono stage-dim-tag">3,072 neurons</span>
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
          <span className="av-mono stage-dim-tag">
            dim {activeSlotInfo.label}: {activePre >= 0 ? '+' : ''}{activePre.toFixed(2)} → {activePost >= 0 ? '+' : ''}{activePost.toFixed(2)}
          </span>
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
          <span className="av-mono stage-dim-tag">3,072 gated neurons</span>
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
          <span className="av-mono stage-dim-tag">3,072 gated neurons</span>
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
          <span className="av-mono stage-dim-tag">3,072 → 768 (W₂ + b₂)</span>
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
          <span className="av-mono stage-dim-tag">768 dims</span>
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
  const preds = trace.predictions;

  const svgW = 540;
  const rowH = 22;
  const startY = 58;
  const svgH = startY + preds.length * (rowH + 3) + 28;

  const vocabStrips = useMemo(
    () =>
      preds.map((p, idx) =>
        Array.from({ length: 8 }, (_, d) => {
          const s = Math.sin((idx + 1) * 19.3 + d * 7.1 + p.logit);
          return s * 1.15;
        })
      ),
    [preds]
  );

  const activeIdx = hoverCand ?? 0;
  const activePred = preds[activeIdx];

  return (
    <div className="stage-flow" onMouseLeave={() => setHoverCand(null)}>
      {/* TOP: Input from LN_f — [1, 2, 3, …, 768] */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">
            Input · last token "{lastTok.replace(/ /g, '␣')}" from LN_f
          </span>
          <span className="av-mono stage-dim-tag">768 dims</span>
        </div>
        <EllipsisVectorRow label="y[last]" values={yFinal} totalDim={768} showHeaders />
      </div>

      {/* MIDDLE: Score against tied W_te^T (50,257 × 768) -> Logits -> ÷ τ & Softmax */}
      <div className="stage-visual-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Compare y (768d) against all 50,257 vocab words</span>
          <Slider
            label="τ"
            value={temperature}
            min={0.25}
            max={2.0}
            step={0.05}
            onChange={onChangeTemperature}
          />
        </div>

        <svg viewBox={`0 0 ${svgW} ${svgH}`} className="av-plot-svg stage-svg-frame">
          <defs>
            <marker id="lm-arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="4.5" markerHeight="4.5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-accent-primary)" />
            </marker>
          </defs>

          {/* Column Headers */}
          <text x={66} y={18} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 9.5 }}>
            1. Vector y (768)
          </text>
          <text x={224} y={18} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 9.5 }}>
            2. Tied W_teᵀ (50,257 × 768)
          </text>
          <text x={356} y={18} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 9.5 }}>
            3. Logit
          </text>
          <text x={464} y={18} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 9.5, fill: 'var(--av-accent-primary)' }}>
            4. Softmax(÷{temperature.toFixed(2)})
          </text>

          {/* Left: y[last] box using [1, 2, 3, ..., 768] */}
          <g transform={`translate(14, ${startY + 46})`}>
            <SvgEllipsisStrip
              x={0}
              y={0}
              w={104}
              h={19}
              values={yFinal}
              totalDim={768}
              showDimHeaders
              borderColor="var(--av-ink)"
            />
            <text x={52} y={33} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8.5 }}>
              "{lastTok.replace(/ /g, '␣')}" · dot product
            </text>
          </g>

          {/* Candidate rows in tied W_te^T */}
          <rect
            x={146}
            y={startY - 6}
            width={156}
            height={preds.length * (rowH + 3) + 22}
            fill="var(--av-surface)"
            fillOpacity={0.55}
            stroke="var(--av-border-strong)"
            strokeWidth={0.9}
          />
          <text x={255} y={startY - 10} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8 }}>
            1 · 2 · 3 · … · 768
          </text>

          {preds.map((p, i) => {
            const y = startY + i * (rowH + 3);
            const midY = y + rowH / 2;
            const isTop = i === 0;
            const isHi = hoverCand === i;
            const isDimmed = hoverCand !== null && hoverCand !== i;
            const barW = Math.max(3, p.prob * 78);

            return (
              <g
                key={p.token}
                opacity={isDimmed ? 0.35 : 1}
                style={{ cursor: 'default' }}
                onMouseEnter={() => setHoverCand(i)}
              >
                <path
                  d={`M 118 ${startY + 55} C 132 ${startY + 55}, 132 ${midY}, 145 ${midY}`}
                  fill="none"
                  stroke={isTop || isHi ? 'var(--av-accent-primary)' : 'var(--av-border-strong)'}
                  strokeWidth={isHi ? 1.5 : isTop ? 1.2 : 0.75}
                />

                {(isTop || isHi) && (
                  <rect
                    x={147}
                    y={y}
                    width={154}
                    height={rowH}
                    fill="var(--av-bg)"
                    stroke={isHi ? 'var(--av-ink)' : 'var(--av-accent-primary)'}
                    strokeWidth={isHi ? 1.1 : 0.9}
                  />
                )}

                <text
                  x={208}
                  y={y + 14.5}
                  textAnchor="end"
                  className={isTop || isHi ? 'av-svg-label-strong' : 'av-svg-label'}
                  style={{
                    fontSize: 10,
                    fill: isTop || isHi ? 'var(--av-accent-primary)' : 'var(--av-ink)',
                  }}
                >
                  "{p.token.trim()}"
                </text>

                <SvgEllipsisStrip
                  x={216}
                  y={y + 4}
                  w={78}
                  h={rowH - 8}
                  values={vocabStrips[i]}
                  totalDim={768}
                  borderColor="var(--av-border)"
                />

                <line
                  x1={302}
                  y1={midY}
                  x2={328}
                  y2={midY}
                  stroke={isTop || isHi ? 'var(--av-accent-primary)' : 'var(--av-border-strong)'}
                  strokeWidth={1}
                />

                <rect
                  x={330}
                  y={y + 2}
                  width={52}
                  height={rowH - 4}
                  fill="var(--av-bg)"
                  stroke={isHi ? 'var(--av-ink)' : 'var(--av-border)'}
                  strokeWidth={0.85}
                />
                <text
                  x={356}
                  y={y + 14}
                  textAnchor="middle"
                  className={isTop || isHi ? 'av-svg-label-strong' : 'av-svg-label'}
                  style={{ fontSize: 10, fill: 'var(--av-ink)' }}
                >
                  {p.logit.toFixed(1)}
                </text>

                <line
                  x1={382}
                  y1={midY}
                  x2={406}
                  y2={midY}
                  stroke={isTop || isHi ? 'var(--av-accent-primary)' : 'var(--av-border-strong)'}
                  strokeWidth={1}
                  markerEnd={isTop || isHi ? 'url(#lm-arr)' : undefined}
                />

                <rect x={410} y={y + 5} width={78} height={rowH - 10} fill="var(--av-surface)" />
                <rect
                  x={410}
                  y={y + 5}
                  width={barW}
                  height={rowH - 10}
                  fill={isTop ? 'var(--av-accent-primary)' : 'var(--av-accent-secondary)'}
                  fillOpacity={isTop ? 0.9 : 0.7}
                />
                <text
                  x={494}
                  y={y + 14.5}
                  className={isTop || isHi ? 'av-svg-label-strong' : 'av-svg-label'}
                  style={{
                    fontSize: 9.5,
                    fill: isTop ? 'var(--av-accent-primary)' : 'var(--av-ink)',
                  }}
                >
                  {(p.prob * 100).toFixed(1)}%
                </text>
              </g>
            );
          })}

          <text
            x={224}
            y={startY + preds.length * (rowH + 3) + 10}
            textAnchor="middle"
            className="av-svg-label"
            style={{ fontSize: 9.5 }}
          >
            ⋮  (50,251 other words in vocab)
          </text>
        </svg>

        <div className="drawer-calc drawer-calc--fixed">
          <span className="av-mono" style={{ fontSize: 11.5, color: 'var(--av-ink-muted)' }}>
            "{activePred.token.trim()}": logit <strong style={{ color: 'var(--av-ink)' }}>{activePred.logit.toFixed(1)}</strong> ÷ τ({temperature.toFixed(2)}) = <strong style={{ color: 'var(--av-ink)' }}>{(activePred.logit / temperature).toFixed(2)}</strong> → <strong style={{ color: 'var(--av-accent-primary)' }}>{(activePred.prob * 100).toFixed(1)}%</strong>
          </span>
        </div>
      </div>

      {/* BOTTOM: Final Next-Token Probability Output */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Output · Next token probabilities</span>
          <span className="av-mono stage-dim-tag">
            top prediction: "{preds[0].token.trim()}" ({(preds[0].prob * 100).toFixed(1)}%)
          </span>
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
