import React, { useState } from 'react';
import { MathTex } from '../../lib';
import { EllipsisVectorRow, SvgEllipsisStrip, getDisplaySlots } from '../gpt2/AttentionVisualizers';
import { activationFill } from '../gpt2/VerticalBackbone';
import {
  PatchTrace,
  VIT_IMAGE,
  VIT_SPECS,
  VitImageAssets,
  normalizeByte,
} from './engine';

const RGB_META = [
  { name: 'Red (R)', short: 'R', color: '#c43b55', soft: 'rgba(196, 59, 85, 0.14)' },
  { name: 'Green (G)', short: 'G', color: '#218358', soft: 'rgba(33, 131, 88, 0.14)' },
  { name: 'Blue (B)', short: 'B', color: '#2a75b8', soft: 'rgba(42, 117, 184, 0.14)' },
] as const;

export interface Flat588SampleSlot {
  slotIdx: number;
  vecIdx: number;
  dimLabel: string;
  chIdx: number;
  r: number;
  c: number;
}

/**
 * 9 canonical sample positions across the 588-dim flattened patch vector:
 *   - Beginning (Red plane): dims 1, 2, 3 -> R(0,0), R(0,1), R(0,2)
 *   - Middle (Green plane):  dims 295, 296, 297 -> G(7,0), G(7,1), G(7,2)
 *   - End (Blue plane):      dims 586, 587, 588 -> B(13,11), B(13,12), B(13,13)
 */
export const FLAT588_SAMPLE_SLOTS: Flat588SampleSlot[] = [
  { slotIdx: 0, vecIdx: 0, dimLabel: '1', chIdx: 0, r: 0, c: 0 },
  { slotIdx: 1, vecIdx: 1, dimLabel: '2', chIdx: 0, r: 0, c: 1 },
  { slotIdx: 2, vecIdx: 2, dimLabel: '3', chIdx: 0, r: 0, c: 2 },
  { slotIdx: 3, vecIdx: 294, dimLabel: '295', chIdx: 1, r: 7, c: 0 },
  { slotIdx: 4, vecIdx: 295, dimLabel: '296', chIdx: 1, r: 7, c: 1 },
  { slotIdx: 5, vecIdx: 296, dimLabel: '297', chIdx: 1, r: 7, c: 2 },
  { slotIdx: 6, vecIdx: 585, dimLabel: '586', chIdx: 2, r: 13, c: 11 },
  { slotIdx: 7, vecIdx: 586, dimLabel: '587', chIdx: 2, r: 13, c: 12 },
  { slotIdx: 8, vecIdx: 587, dimLabel: '588', chIdx: 2, r: 13, c: 13 },
];

export const Flat588VectorRow: React.FC<{
  label: string;
  values: number[];
  highlightSlot?: number | null;
  onHoverSlot?: (slot: number | null) => void;
  accentLabel?: boolean;
}> = ({ label, values, highlightSlot = null, onHoverSlot, accentLabel = false }) => {
  return (
    <div className="gpt-vec-stack" style={{ gap: 4 }}>
      <div className="gpt-vec-row">
        <span className="av-readout-label" />
        <div className="vit-multi-dim-grid">
          {FLAT588_SAMPLE_SLOTS.map((s, i) => (
            <React.Fragment key={s.dimLabel}>
              {i === 3 || i === 6 ? <span className="embed-dim-head av-mono">…</span> : null}
              <span
                className="embed-dim-head av-mono"
                style={{ color: RGB_META[s.chIdx].color }}
              >
                {s.dimLabel}
              </span>
            </React.Fragment>
          ))}
        </div>
      </div>

      <div className="gpt-vec-row">
        <span
          className="gpt-vec-label av-mono"
          style={accentLabel ? { color: 'var(--av-accent-primary)', fontWeight: 600 } : undefined}
        >
          {label}
        </span>
        <div className="vit-multi-dim-grid">
          {FLAT588_SAMPLE_SLOTS.map((s, i) => {
            const v = values[s.vecIdx] ?? 0;
            const { color, opacity } = activationFill(v);
            const isHi = highlightSlot === s.slotIdx;
            return (
              <React.Fragment key={s.dimLabel}>
                {i === 3 || i === 6 ? <div className="embed-dim-ellipsis av-mono">…</div> : null}
                <div
                  className={`gpt-cell av-mono ${isHi ? 'is-hi' : ''}`}
                  onMouseEnter={onHoverSlot ? () => onHoverSlot(s.slotIdx) : undefined}
                  style={{
                    backgroundColor: color,
                    backgroundImage: `linear-gradient(rgba(255,255,255,${(1 - opacity * 0.45).toFixed(2)}), rgba(255,255,255,${(1 - opacity * 0.45).toFixed(2)}))`,
                  }}
                >
                  {v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2)}
                </div>
              </React.Fragment>
            );
          })}
        </div>
      </div>
    </div>
  );
};

/* ============================================================================
 * Stage 1: RGB Image & Channel Decomposition (770 × 770 × 3)
 * ============================================================================ */
export const RgbImageVisualizer: React.FC<{
  assets: VitImageAssets;
  activePatch: PatchTrace;
  onSamplePixel: (y: number, x: number) => void;
}> = ({ assets, activePatch, onSamplePixel }) => {
  const [hoverChannel, setHoverChannel] = useState<number | null>(null);

  const sampleY = activePatch.pixelRow;
  const sampleX = activePatch.pixelCol;
  const rgb = activePatch.rgb;
  const hex = `#${rgb.map((v) => v.toString(16).padStart(2, '0')).join('').toUpperCase()}`;

  const svgW = 680;
  const svgH = 224;
  const srcSize = 158;
  const srcX = 20;
  const srcY = 34;

  const chSize = 118;
  const chY = 54;
  const chXs = [266, 404, 542];

  const handleImageClick = (e: React.MouseEvent<SVGRectElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const nx = Math.max(0, Math.min(0.999, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(0.999, (e.clientY - rect.top) / rect.height));
    onSamplePixel(Math.floor(ny * VIT_IMAGE.height), Math.floor(nx * VIT_IMAGE.width));
  };

  const relX = sampleX / VIT_IMAGE.width;
  const relY = sampleY / VIT_IMAGE.height;

  return (
    <div className="stage-flow" onMouseLeave={() => setHoverChannel(null)}>
      <div className="stage-visual-block">
        <svg viewBox={`0 0 ${svgW} ${svgH}`} className="av-plot-svg stage-svg-frame">
          <defs>
            <marker id="rgb-arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-border-strong)" />
            </marker>
          </defs>

          {/* Left: Full RGB Image */}
          <text x={srcX + srcSize / 2} y={22} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10.5 }}>
            RGB Image ({VIT_IMAGE.width} × {VIT_IMAGE.height} × 3)
          </text>
          <image
            href={assets.paddedUrl}
            x={srcX}
            y={srcY}
            width={srcSize}
            height={srcSize}
            preserveAspectRatio="xMidYMid slice"
          />
          <rect
            x={srcX}
            y={srcY}
            width={srcSize}
            height={srcSize}
            fill="transparent"
            stroke="var(--av-border-strong)"
            strokeWidth={1.1}
            style={{ cursor: 'crosshair' }}
            onClick={handleImageClick}
          />

          {/* Active pixel crosshair on source */}
          <g pointerEvents="none">
            <circle
              cx={srcX + relX * srcSize}
              cy={srcY + relY * srcSize}
              r={5}
              fill="none"
              stroke="#ffffff"
              strokeWidth={1.6}
            />
            <circle
              cx={srcX + relX * srcSize}
              cy={srcY + relY * srcSize}
              r={2.2}
              fill="var(--av-accent-primary)"
            />
          </g>
          <text x={srcX + srcSize / 2} y={srcY + srcSize + 17} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9.5 }}>
            Pixel ({sampleY}, {sampleX})
          </text>

          {/* Split arrow */}
          <line
            x1={srcX + srcSize + 8}
            y1={srcY + srcSize / 2}
            x2={chXs[0] - 10}
            y2={srcY + srcSize / 2}
            stroke="var(--av-border-strong)"
            strokeWidth={1.3}
            markerEnd="url(#rgb-arr)"
          />
          <text x={220} y={srcY + srcSize / 2 - 8} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9 }}>
            3 ch
          </text>

          {/* Right: 3 Separated Real R / G / B Channel Plates */}
          {RGB_META.map((ch, idx) => {
            const cx = chXs[idx];
            const isDim = hoverChannel !== null && hoverChannel !== idx;
            const isHi = hoverChannel === idx;
            return (
              <g
                key={ch.short}
                opacity={isDim ? 0.38 : 1}
                style={{ cursor: 'default' }}
                onMouseEnter={() => setHoverChannel(idx)}
              >
                <text
                  x={cx + chSize / 2}
                  y={chY - 12}
                  textAnchor="middle"
                  className="av-svg-label-strong"
                  style={{ fontSize: 10.5, fill: ch.color }}
                >
                  {ch.short} = {rgb[idx]}
                </text>
                <image
                  href={assets.channelUrls[idx]}
                  x={cx}
                  y={chY}
                  width={chSize}
                  height={chSize}
                  preserveAspectRatio="xMidYMid slice"
                />
                <rect
                  x={cx}
                  y={chY}
                  width={chSize}
                  height={chSize}
                  fill="none"
                  stroke={isHi ? ch.color : 'var(--av-border-strong)'}
                  strokeWidth={isHi ? 1.8 : 1}
                />
                <circle
                  cx={cx + relX * chSize}
                  cy={chY + relY * chSize}
                  r={3.5}
                  fill={ch.color}
                  stroke="#ffffff"
                  strokeWidth={1.2}
                />
                <text
                  x={cx + chSize / 2}
                  y={chY + chSize + 16}
                  textAnchor="middle"
                  className="av-svg-label"
                  style={{ fontSize: 9 }}
                >
                  770 × 770 uint8
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Bottom Output: Live RGB Tuple Cards */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Sampled pixel ({sampleY}, {sampleX})</span>
          <span className="av-mono" style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 11.5 }}>
            <span
              style={{
                width: 12,
                height: 12,
                display: 'inline-block',
                background: hex,
                border: '1px solid var(--av-border-strong)',
              }}
            />
            {hex}
          </span>
        </div>

        <div className="vit-rgb-grid">
          {RGB_META.map((ch, idx) => (
            <div
              key={ch.short}
              className="vit-rgb-card"
              style={{ borderColor: hoverChannel === idx ? ch.color : 'var(--av-border-strong)' }}
              onMouseEnter={() => setHoverChannel(idx)}
            >
              <div className="vit-rgb-card-head">
                <span className="av-mono" style={{ color: ch.color, fontWeight: 600 }}>
                  {ch.name}
                </span>
                <span className="av-mono" style={{ color: 'var(--av-ink-subtle)' }}>
                  0 – 255
                </span>
              </div>
              <div className="vit-rgb-val av-mono" style={{ color: ch.color }}>
                {rgb[idx]}
              </div>
              <div className="vit-rgb-bar">
                <div
                  className="vit-rgb-bar-fill"
                  style={{ width: `${(rgb[idx] / 255) * 100}%`, background: ch.color }}
                />
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};

/* ============================================================================
 * Stage 2: Normalization — [0, 255] -> [-1, +1]
 * ============================================================================ */
export const NormalizeVisualizer: React.FC<{
  assets: VitImageAssets;
  activePatch: PatchTrace;
  onSamplePixel: (y: number, x: number) => void;
}> = ({ assets, activePatch, onSamplePixel }) => {
  const [hoverCh, setHoverCh] = useState<number | null>(null);
  const focusCh = hoverCh ?? 0;

  const w = 680;
  const h = 188;
  const imgSize = 132;
  const imgX = 20;
  const imgY = 26;

  const axisLeft = 224;
  const axisRight = 648;
  const yTop = 72;
  const yBot = 142;
  const toXRaw = (v: number) => axisLeft + (v / 255) * (axisRight - axisLeft);
  const toXNorm = (v: number) => axisLeft + ((v + 1) / 2) * (axisRight - axisLeft);

  // Assign collision-free staggered tiers above the raw axis so close RGB values never overlap
  const sortedCh = [0, 1, 2]
    .map((idx) => ({ idx, x: toXRaw(activePatch.rgb[idx]) }))
    .sort((a, b) => a.x - b.x);
  const labelTierByCh: number[] = [0, 0, 0];
  const tierLastX: number[] = [-Infinity, -Infinity, -Infinity];
  for (const item of sortedCh) {
    let tier = 0;
    while (tier < 2 && item.x - tierLastX[tier] < 48) {
      tier++;
    }
    labelTierByCh[item.idx] = tier;
    tierLastX[tier] = item.x;
  }

  const rawVal = activePatch.rgb[focusCh];
  const normVal = normalizeByte(rawVal);

  const relX = activePatch.pixelCol / VIT_IMAGE.width;
  const relY = activePatch.pixelRow / VIT_IMAGE.height;

  const handleImageClick = (e: React.MouseEvent<SVGRectElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const nx = Math.max(0, Math.min(0.999, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(0.999, (e.clientY - rect.top) / rect.height));
    onSamplePixel(Math.floor(ny * VIT_IMAGE.height), Math.floor(nx * VIT_IMAGE.width));
  };

  return (
    <div className="stage-flow" onMouseLeave={() => setHoverCh(null)}>
      {/* Top Input */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">
            Raw pixel ({activePatch.pixelRow}, {activePatch.pixelCol}) in [0, 255]
          </span>
        </div>
        <div className="vit-rgb-grid">
          {RGB_META.map((ch, idx) => (
            <div
              key={ch.short}
              className="vit-rgb-card"
              style={{
                borderColor: hoverCh === idx ? ch.color : 'var(--av-border-strong)',
                background: hoverCh === idx ? ch.soft : 'var(--av-bg)',
              }}
              onMouseEnter={() => setHoverCh(idx)}
            >
              <div className="vit-rgb-card-head">
                <span className="av-mono" style={{ color: ch.color, fontWeight: 600 }}>
                  {ch.short} (raw)
                </span>
                <span className="av-mono" style={{ color: 'var(--av-ink-subtle)' }}>
                  uint8
                </span>
              </div>
              <div className="vit-rgb-val av-mono" style={{ color: ch.color }}>
                {activePatch.rgb[idx]}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Middle Transform: Direct Clickable Image Sampler + Dual Axis Shift Visual */}
      <div className="stage-visual-block">
        <svg viewBox={`0 0 ${w} ${h}`} className="av-plot-svg stage-svg-frame">
          {/* Left clickable photo sampler */}
          <image
            href={assets.paddedUrl}
            x={imgX}
            y={imgY}
            width={imgSize}
            height={imgSize}
            preserveAspectRatio="xMidYMid slice"
          />
          <rect
            x={imgX}
            y={imgY}
            width={imgSize}
            height={imgSize}
            fill="transparent"
            stroke="var(--av-border-strong)"
            strokeWidth={1.1}
            style={{ cursor: 'crosshair' }}
            onClick={handleImageClick}
          />
          <g pointerEvents="none">
            <circle
              cx={imgX + relX * imgSize}
              cy={imgY + relY * imgSize}
              r={4.5}
              fill="none"
              stroke="#ffffff"
              strokeWidth={1.5}
            />
            <circle
              cx={imgX + relX * imgSize}
              cy={imgY + relY * imgSize}
              r={2}
              fill="var(--av-accent-primary)"
            />
          </g>
          <text x={imgX + imgSize / 2} y={imgY + imgSize + 15} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9 }}>
            ({activePatch.pixelRow}, {activePatch.pixelCol})
          </text>

          {/* Center vertical reference line (127.5 -> 0.0) */}
          <line
            x1={toXRaw(127.5)}
            y1={yTop - 8}
            x2={toXNorm(0)}
            y2={yBot + 8}
            stroke="var(--av-border-strong)"
            strokeDasharray="3 3"
            strokeWidth={1}
          />

          {/* Top Axis: 0 .. 255 */}
          <line x1={axisLeft} y1={yTop} x2={axisRight} y2={yTop} stroke="var(--av-border-strong)" strokeWidth={1.2} />
          <text x={182} y={yTop + 3.5} className="av-svg-label-strong" style={{ fontSize: 10 }}>
            Raw
          </text>
          {[0, 127.5, 255].map((tick) => (
            <g key={tick}>
              <line x1={toXRaw(tick)} y1={yTop - 4} x2={toXRaw(tick)} y2={yTop + 5} stroke="var(--av-border-strong)" />
              <text x={toXRaw(tick)} y={yTop + 17} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8.8 }}>
                {tick}
              </text>
            </g>
          ))}

          {/* Bottom Axis: -1.0 .. +1.0 */}
          <line x1={axisLeft} y1={yBot} x2={axisRight} y2={yBot} stroke="var(--av-accent-primary)" strokeWidth={1.2} />
          <text x={182} y={yBot + 3.5} className="av-svg-label-strong" style={{ fontSize: 10, fill: 'var(--av-accent-primary)' }}>
            Norm
          </text>
          {[-1, 0, 1].map((tick) => (
            <g key={tick}>
              <line x1={toXNorm(tick)} y1={yBot - 5} x2={toXNorm(tick)} y2={yBot + 5} stroke="var(--av-accent-primary)" />
              <text
                x={toXNorm(tick)}
                y={yBot + 20}
                textAnchor="middle"
                className="av-svg-label"
                style={{ fontSize: 9, fill: 'var(--av-accent-primary)' }}
              >
                {tick > 0 ? '+1.0' : tick === 0 ? '0.0' : '−1.0'}
              </text>
            </g>
          ))}

          {/* Trajectories & Endpoints for R, G, B */}
          {RGB_META.map((ch, idx) => {
            const rv = activePatch.rgb[idx];
            const nv = activePatch.normRgb[idx];
            const x1 = toXRaw(rv);
            const x2 = toXNorm(nv);
            const tier = labelTierByCh[idx];
            const labelY = yTop - 16 - tier * 17;
            const clampedLabelX = Math.max(axisLeft + 14, Math.min(axisRight - 14, x1));
            const isHi = hoverCh === idx;
            const isDim = hoverCh !== null && !isHi;
            return (
              <g
                key={ch.short}
                opacity={isDim ? 0.25 : 1}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHoverCh(idx)}
              >
                <line
                  x1={x1}
                  y1={labelY + 3}
                  x2={x1}
                  y2={yTop - 5}
                  stroke={ch.color}
                  strokeWidth={0.9}
                  strokeOpacity={0.55}
                />
                <line
                  x1={x1}
                  y1={yTop}
                  x2={x2}
                  y2={yBot}
                  stroke={ch.color}
                  strokeWidth={isHi ? 2.4 : 1.6}
                  strokeDasharray={isHi ? undefined : '3 2'}
                />
                <circle cx={x1} cy={yTop} r={isHi ? 5.5 : 4.2} fill={ch.color} stroke="#ffffff" strokeWidth={1.2} />
                <circle cx={x2} cy={yBot} r={isHi ? 5.5 : 4.2} fill={ch.color} stroke="#ffffff" strokeWidth={1.2} />
                <text
                  x={clampedLabelX}
                  y={labelY}
                  textAnchor="middle"
                  className="av-svg-label-strong"
                  style={{ fontSize: 9.5, fill: ch.color }}
                >
                  {ch.short}={rv}
                </text>
              </g>
            );
          })}
        </svg>

        <div className="drawer-calc drawer-calc--fixed">
          <MathTex
            tex={`\\text{${RGB_META[focusCh].short}}:\\; \\frac{${rawVal}/255 - 0.5}{0.5} = ${(rawVal / 255).toFixed(3)} \\times 2 - 1 = ${normVal >= 0 ? '+' : ''}${normVal.toFixed(3)}`}
          />
        </div>
      </div>

      {/* Bottom Output */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Normalized pixel in [−1, +1]</span>
        </div>
        <div className="vit-rgb-grid">
          {RGB_META.map((ch, idx) => {
            const nv = activePatch.normRgb[idx];
            return (
              <div
                key={ch.short}
                className="vit-rgb-card"
                style={{
                  borderColor: hoverCh === idx ? ch.color : 'var(--av-border-strong)',
                  background: hoverCh === idx ? ch.soft : 'var(--av-bg)',
                }}
                onMouseEnter={() => setHoverCh(idx)}
              >
                <div className="vit-rgb-card-head">
                  <span className="av-mono" style={{ color: ch.color, fontWeight: 600 }}>
                    {ch.short}′
                  </span>
                  <span className="av-mono" style={{ color: 'var(--av-ink-subtle)' }}>
                    float32
                  </span>
                </div>
                <div className="vit-rgb-val av-mono" style={{ color: ch.color }}>
                  {nv >= 0 ? `+${nv.toFixed(3)}` : nv.toFixed(3)}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};

/* ============================================================================
 * Stage 3: Patchify — 770×770 -> 55×55 grid of 14×14 pixel patches
 * ============================================================================ */
export const PatchifyVisualizer: React.FC<{
  assets: VitImageAssets;
  activePatch: PatchTrace;
  onSamplePixel: (y: number, x: number) => void;
}> = ({ assets, activePatch, onSamplePixel }) => {
  const curRow = activePatch.spec.row;
  const curCol = activePatch.spec.col;
  const curToken = activePatch.tokenIdx;
  const curGrid = activePatch.patchRgbGrid;

  const svgW = 660;
  const svgH = 258;
  const imgX = 24;
  const imgY = 34;
  const imgSize = 192;

  const zoomX = 398;
  const zoomY = 34;
  const zoomSize = 196;
  const pxStep = zoomSize / VIT_SPECS.patch;

  const cellSize = imgSize / VIT_IMAGE.cols;
  const boxX = imgX + curCol * cellSize;
  const boxY = imgY + curRow * cellSize;

  const handleGridClick = (e: React.MouseEvent<SVGRectElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const nx = Math.max(0, Math.min(0.999, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(0.999, (e.clientY - rect.top) / rect.height));
    const row = Math.floor(ny * VIT_IMAGE.rows);
    const col = Math.floor(nx * VIT_IMAGE.cols);
    onSamplePixel(row * VIT_SPECS.patch + 7, col * VIT_SPECS.patch + 7);
  };

  return (
    <div className="stage-flow">
      <div className="stage-visual-block">
        <svg viewBox={`0 0 ${svgW} ${svgH}`} className="av-plot-svg stage-svg-frame">
          {/* Left: 55x55 Patched Image */}
          <text x={imgX + imgSize / 2} y={20} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10.5 }}>
            55 × 55 Patch Grid (3,025 patches)
          </text>
          <image
            href={assets.paddedUrl}
            x={imgX}
            y={imgY}
            width={imgSize}
            height={imgSize}
            preserveAspectRatio="xMidYMid slice"
          />
          {Array.from({ length: 10 }, (_, i) => {
            const off = ((i + 1) / 11) * imgSize;
            return (
              <g key={i} pointerEvents="none">
                <line x1={imgX + off} y1={imgY} x2={imgX + off} y2={imgY + imgSize} stroke="rgba(255,255,255,0.45)" strokeWidth={0.65} />
                <line x1={imgX} y1={imgY + off} x2={imgX + imgSize} y2={imgY + off} stroke="rgba(255,255,255,0.45)" strokeWidth={0.65} />
              </g>
            );
          })}
          <rect
            x={imgX}
            y={imgY}
            width={imgSize}
            height={imgSize}
            fill="transparent"
            stroke="var(--av-border-strong)"
            strokeWidth={1.1}
            style={{ cursor: 'crosshair' }}
            onClick={handleGridClick}
          />

          {/* Highlighted 14x14 cell on left image */}
          <rect
            x={boxX - 1}
            y={boxY - 1}
            width={Math.max(5, cellSize + 2)}
            height={Math.max(5, cellSize + 2)}
            fill="rgba(15, 114, 138, 0.28)"
            stroke="#ffffff"
            strokeWidth={1.5}
            pointerEvents="none"
          />

          {/* Magnification callout rays */}
          <line
            x1={boxX + Math.max(4, cellSize)}
            y1={boxY}
            x2={zoomX}
            y2={zoomY}
            stroke="var(--av-accent-primary)"
            strokeDasharray="3 3"
            strokeWidth={1.1}
          />
          <line
            x1={boxX + Math.max(4, cellSize)}
            y1={boxY + Math.max(4, cellSize)}
            x2={zoomX}
            y2={zoomY + zoomSize}
            stroke="var(--av-accent-primary)"
            strokeDasharray="3 3"
            strokeWidth={1.1}
          />
          <text x={306} y={124} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10, fill: 'var(--av-accent-primary)' }}>
            14 × 14 px
          </text>
          <text x={306} y={138} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9 }}>
            row {curRow}, col {curCol}
          </text>

          {/* Right: Crisp 14×14 Real Pixel Zoom */}
          <text x={zoomX + zoomSize / 2} y={20} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10.5, fill: 'var(--av-accent-primary)' }}>
            Patch #{curToken} (14 × 14)
          </text>
          {curGrid.map((rowArr, r) =>
            rowArr.map((rgb, c) => (
              <rect
                key={`${r}-${c}`}
                x={zoomX + c * pxStep}
                y={zoomY + r * pxStep}
                width={pxStep - 0.5}
                height={pxStep - 0.5}
                fill={`rgb(${rgb[0]},${rgb[1]},${rgb[2]})`}
              />
            ))
          )}
          <rect
            x={zoomX}
            y={zoomY}
            width={zoomSize}
            height={zoomSize}
            fill="none"
            stroke="var(--av-accent-primary)"
            strokeWidth={1.4}
          />

          {/* Dimension labels under both */}
          <text x={imgX + imgSize / 2} y={imgY + imgSize + 19} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9.5 }}>
            768 → 770 px (55 × 14)
          </text>
          <text x={zoomX + zoomSize / 2} y={zoomY + zoomSize + 19} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9.5 }}>
            x ∈ [{curCol * 14}..{curCol * 14 + 13}], y ∈ [{curRow * 14}..{curRow * 14 + 13}]
          </text>
        </svg>
      </div>

      {/* Output Summary Strip */}
      <div className="stage-io-block">
        <div className="vit-inline-kv av-mono">
          <span>
            Grid: <strong>{VIT_IMAGE.rows} × {VIT_IMAGE.cols}</strong>
          </span>
          <span>
            Patches: <strong>{VIT_IMAGE.tokens.toLocaleString()}</strong>
          </span>
          <span>
            Patch shape: <strong>14 × 14 × 3</strong>
          </span>
          <span>
            Selected: <strong>#{curToken} ({curRow}, {curCol})</strong>
          </span>
        </div>
      </div>
    </div>
  );
};

/* ============================================================================
 * Stage 4: Flatten I — Clickable Image -> 14×14 Patch -> R/G/B Plates -> 1 × 588
 * ============================================================================ */
export const FlattenPatchVisualizer: React.FC<{
  assets: VitImageAssets;
  activePatch: PatchTrace;
  onSamplePixel: (y: number, x: number) => void;
}> = ({ assets, activePatch, onSamplePixel }) => {
  const [hoverSlot, setHoverSlot] = useState<number | null>(null);
  const [hoverCh, setHoverCh] = useState<number | null>(null);

  const curRow = activePatch.spec.row;
  const curCol = activePatch.spec.col;
  const activeSlotObj = hoverSlot !== null ? FLAT588_SAMPLE_SLOTS[hoverSlot] : null;
  const activeCh = hoverCh !== null ? hoverCh : activeSlotObj ? activeSlotObj.chIdx : null;

  const svgW = 760;
  const svgH = 266;

  // 1. Far left: Clickable 55x55 image
  const imgX = 18;
  const imgY = 38;
  const imgSize = 124;
  const cellSize = imgSize / VIT_IMAGE.cols;
  const boxX = imgX + curCol * cellSize;
  const boxY = imgY + curRow * cellSize;

  // 2. Magnified 14x14 RGB patch
  const zoomX = 184;
  const zoomY = 46;
  const zoomSize = 108;
  const zoomStep = zoomSize / VIT_SPECS.patch;

  // 3. Three 14x14 R, G, B channel plates
  const plateSize = 98; // 14 * 7px
  const cellPx = plateSize / VIT_SPECS.patch;
  const plateXs = [350, 488, 626];
  const plateY = 50;

  // 4. Bottom 588-dim channel bar spanning under the 3 channel plates
  const stripX = 350;
  const stripY = 208;
  const stripW = 626 + plateSize - stripX; // 374

  const handleGridClick = (e: React.MouseEvent<SVGRectElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const nx = Math.max(0, Math.min(0.999, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(0.999, (e.clientY - rect.top) / rect.height));
    const row = Math.floor(ny * VIT_IMAGE.rows);
    const col = Math.floor(nx * VIT_IMAGE.cols);
    onSamplePixel(row * VIT_SPECS.patch + 7, col * VIT_SPECS.patch + 7);
  };

  return (
    <div className="stage-flow" onMouseLeave={() => { setHoverSlot(null); setHoverCh(null); }}>
      <div className="stage-visual-block">
        <svg viewBox={`0 0 ${svgW} ${svgH}`} className="av-plot-svg stage-svg-frame">
          <defs>
            <marker id="flt-arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-border-strong)" />
            </marker>
          </defs>

          {/* 1. Original Clickable Photo with Patch Box */}
          <text x={imgX + imgSize / 2} y={24} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10 }}>
            55 × 55 Image
          </text>
          <image
            href={assets.paddedUrl}
            x={imgX}
            y={imgY}
            width={imgSize}
            height={imgSize}
            preserveAspectRatio="xMidYMid slice"
          />
          {Array.from({ length: 10 }, (_, i) => {
            const off = ((i + 1) / 11) * imgSize;
            return (
              <g key={i} pointerEvents="none">
                <line x1={imgX + off} y1={imgY} x2={imgX + off} y2={imgY + imgSize} stroke="rgba(255,255,255,0.4)" strokeWidth={0.55} />
                <line x1={imgX} y1={imgY + off} x2={imgX + imgSize} y2={imgY + off} stroke="rgba(255,255,255,0.4)" strokeWidth={0.55} />
              </g>
            );
          })}
          <rect
            x={imgX}
            y={imgY}
            width={imgSize}
            height={imgSize}
            fill="transparent"
            stroke="var(--av-border-strong)"
            strokeWidth={1.1}
            style={{ cursor: 'crosshair' }}
            onClick={handleGridClick}
          />
          <rect
            x={boxX - 1}
            y={boxY - 1}
            width={Math.max(5, cellSize + 2)}
            height={Math.max(5, cellSize + 2)}
            fill="rgba(15, 114, 138, 0.32)"
            stroke="#ffffff"
            strokeWidth={1.5}
            pointerEvents="none"
          />
          <text x={imgX + imgSize / 2} y={imgY + imgSize + 17} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9 }}>
            ({curRow}, {curCol}) #{activePatch.tokenIdx}
          </text>

          {/* Callout rays -> Magnified 14x14 RGB Patch */}
          <line x1={boxX + Math.max(4, cellSize)} y1={boxY} x2={zoomX} y2={zoomY} stroke="var(--av-accent-primary)" strokeDasharray="3 2" strokeWidth={1} />
          <line x1={boxX + Math.max(4, cellSize)} y1={boxY + Math.max(4, cellSize)} x2={zoomX} y2={zoomY + zoomSize} stroke="var(--av-accent-primary)" strokeDasharray="3 2" strokeWidth={1} />

          {/* 2. Magnified 14x14 RGB Patch */}
          <text x={zoomX + zoomSize / 2} y={24} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10, fill: 'var(--av-accent-primary)' }}>
            14 × 14 × 3 Patch
          </text>
          {activePatch.patchRgbGrid.map((rowArr, r) =>
            rowArr.map((rgb, c) => (
              <rect
                key={`z-${r}-${c}`}
                x={zoomX + c * zoomStep}
                y={zoomY + r * zoomStep}
                width={zoomStep - 0.4}
                height={zoomStep - 0.4}
                fill={`rgb(${rgb[0]},${rgb[1]},${rgb[2]})`}
              />
            ))
          )}
          <rect x={zoomX} y={zoomY} width={zoomSize} height={zoomSize} fill="none" stroke="var(--av-accent-primary)" strokeWidth={1.3} />
          {activeSlotObj && (
            <rect
              x={zoomX + activeSlotObj.c * zoomStep - 1}
              y={zoomY + activeSlotObj.r * zoomStep - 1}
              width={zoomStep + 2}
              height={zoomStep + 2}
              fill="none"
              stroke="#ffffff"
              strokeWidth={1.8}
            />
          )}

          {/* Arrow: RGB Patch -> 3 Channel Plates */}
          <line
            x1={zoomX + zoomSize + 6}
            y1={zoomY + zoomSize / 2}
            x2={plateXs[0] - 8}
            y2={plateY + plateSize / 2}
            stroke="var(--av-border-strong)"
            strokeWidth={1.3}
            markerEnd="url(#flt-arr)"
          />
          <text x={(zoomX + zoomSize + plateXs[0]) / 2} y={zoomY + zoomSize / 2 - 8} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8.8 }}>
            split
          </text>

          {/* 3. Three Separated Real 14x14 Channel Plates */}
          {RGB_META.map((ch, chIdx) => {
            const px = plateXs[chIdx];
            const rangeStart = chIdx * 196 + 1;
            const rangeEnd = (chIdx + 1) * 196;
            const isDim = activeCh !== null && activeCh !== chIdx;
            const isHi = activeCh === chIdx;
            const hiPixel =
              activeSlotObj && activeSlotObj.chIdx === chIdx
                ? { r: activeSlotObj.r, c: activeSlotObj.c }
                : null;
            const targetSegX = stripX + (chIdx * stripW) / 3 + stripW / 6;

            return (
              <g
                key={ch.short}
                opacity={isDim ? 0.35 : 1}
                style={{ cursor: 'default' }}
                onMouseEnter={() => { setHoverCh(chIdx); setHoverSlot(null); }}
              >
                <text
                  x={px + plateSize / 2}
                  y={36}
                  textAnchor="middle"
                  className="av-svg-label-strong"
                  style={{ fontSize: 10, fill: ch.color }}
                >
                  {ch.short} ({rangeStart}–{rangeEnd})
                </text>

                {activePatch.patchRgbGrid.map((rowArr, r) =>
                  rowArr.map((rgb, c) => {
                    const val = rgb[chIdx];
                    const fill =
                      chIdx === 0
                        ? `rgb(${val}, 20, 24)`
                        : chIdx === 1
                          ? `rgb(18, ${val}, 26)`
                          : `rgb(20, 28, ${val})`;
                    return (
                      <rect
                        key={`${r}-${c}`}
                        x={px + c * cellPx}
                        y={plateY + r * cellPx}
                        width={cellPx - 0.4}
                        height={cellPx - 0.4}
                        fill={fill}
                      />
                    );
                  })
                )}

                <rect
                  x={px}
                  y={plateY}
                  width={plateSize}
                  height={plateSize}
                  fill="none"
                  stroke={isHi ? ch.color : 'var(--av-border-strong)'}
                  strokeWidth={isHi ? 1.8 : 1}
                />

                {hiPixel && (
                  <rect
                    x={px + hiPixel.c * cellPx - 1}
                    y={plateY + hiPixel.r * cellPx - 1}
                    width={cellPx + 2}
                    height={cellPx + 2}
                    fill="none"
                    stroke="#ffffff"
                    strokeWidth={2}
                  />
                )}

                {/* Connector down into its third of the 588-dim vector */}
                <path
                  d={`M ${px + plateSize / 2} ${plateY + plateSize + 2} C ${px + plateSize / 2} ${plateY + plateSize + 24}, ${targetSegX} ${stripY - 26}, ${targetSegX} ${stripY - 5}`}
                  fill="none"
                  stroke={isHi ? ch.color : 'var(--av-border-strong)'}
                  strokeWidth={isHi ? 1.8 : 1.15}
                  markerEnd="url(#flt-arr)"
                />
              </g>
            );
          })}

          {/* 4. Channel-colored segmented 588-dim bar */}
          {RGB_META.map((ch, idx) => (
            <g key={`seg-${ch.short}`}>
              <rect
                x={stripX + (idx * stripW) / 3 + 1}
                y={stripY}
                width={stripW / 3 - 2}
                height={20}
                fill={ch.soft}
                stroke={activeCh === idx ? ch.color : 'var(--av-border-strong)'}
                strokeWidth={activeCh === idx ? 1.5 : 0.9}
              />
              <text
                x={stripX + (idx * stripW) / 3 + stripW / 6}
                y={stripY + 13.5}
                textAnchor="middle"
                className="av-svg-label-strong"
                style={{ fontSize: 9.5, fill: ch.color }}
              >
                {ch.short} ({idx * 196 + 1}–{(idx + 1) * 196})
              </text>
            </g>
          ))}

          <text x={stripX + stripW / 2} y={248} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9.5 }}>
            3 × 14 × 14 = 588 floats (row-major per channel)
          </text>
        </svg>
      </div>

      {/* Bottom Output: Rich 9-sample vector (beginning R, middle G, end B) */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Flattened patch vector x (1 × 588)</span>
        </div>
        <Flat588VectorRow
          label="x (588)"
          values={activePatch.flat588}
          highlightSlot={hoverSlot}
          onHoverSlot={(s) => { setHoverSlot(s); setHoverCh(null); }}
          accentLabel
        />
      </div>
    </div>
  );
};

/* ============================================================================
 * Stage 5: Patch Embedding — (1 × 588) × W_e (588 × 1024) + b -> 1 × 1024
 * ============================================================================ */
export const PatchEmbedVisualizer: React.FC<{
  activePatch: PatchTrace;
}> = ({ activePatch }) => {
  const [hoverIn, setHoverIn] = useState<number | null>(null);
  const [hoverOut, setHoverOut] = useState<number | null>(null);

  const outSlots = getDisplaySlots(activePatch.patchEmb.length, VIT_SPECS.features);

  const svgW = 540;
  const svgH = 204;
  const inW = 248;
  const inX = (svgW - inW) / 2;
  const inY = 24;

  const outW = 420;
  const outX = (svgW - outW) / 2;
  const outY = 156;
  const slotFracs = [0.1, 0.3, 0.5, 0.9];

  // Map 9-slot hover onto the 4 representative funnel rays cleanly
  const funnelInIdx =
    hoverIn === null ? null : hoverIn <= 2 ? hoverIn : hoverIn <= 5 ? 2 : 3;

  return (
    <div className="stage-flow" onMouseLeave={() => { setHoverIn(null); setHoverOut(null); }}>
      {/* Top Input: Exact same 9-sample x (588) vector exiting Flatten I */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Input x (1 × 588)</span>
        </div>
        <Flat588VectorRow
          label="x (588)"
          values={activePatch.flat588}
          highlightSlot={hoverIn}
          onHoverSlot={(s) => { setHoverIn(s); setHoverOut(null); }}
        />
      </div>

      {/* Middle Transform: Linear Expansion Funnel 588 -> 1,024 */}
      <div className="stage-visual-block">
        <svg viewBox={`0 0 ${svgW} ${svgH}`} className="av-plot-svg stage-svg-frame">
          <polygon
            points={`${inX},${inY + 18} ${inX + inW},${inY + 18} ${outX + outW},${outY - 12} ${outX},${outY - 12}`}
            fill="var(--av-surface)"
            fillOpacity={0.65}
            stroke="var(--av-border)"
            strokeWidth={0.9}
          />

          {slotFracs.map((fi, i) => {
            const x1 = inX + fi * inW;
            return slotFracs.map((fj, j) => {
              const x2 = outX + fj * outW;
              const ov = activePatch.patchEmb[outSlots[j].vecIdx];
              const isFocused = funnelInIdx === i || hoverOut === j;
              return (
                <line
                  key={`${i}-${j}`}
                  x1={x1}
                  y1={inY + 18}
                  x2={x2}
                  y2={outY - 12}
                  stroke={
                    isFocused
                      ? ov >= 0
                        ? 'var(--av-accent-primary)'
                        : 'var(--av-accent-secondary)'
                      : 'var(--av-accent-primary)'
                  }
                  strokeWidth={isFocused ? 1.5 : 0.75}
                  strokeOpacity={
                    funnelInIdx !== null || hoverOut !== null ? (isFocused ? 0.9 : 0.12) : 0.32
                  }
                />
              );
            });
          })}

          <rect
            x={svgW / 2 - 110}
            y={74}
            width={220}
            height={34}
            fill="var(--av-bg)"
            stroke="var(--av-accent-primary)"
            strokeWidth={1.15}
          />
          <text
            x={svgW / 2}
            y={89}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 10.5, fill: 'var(--av-accent-primary)' }}
          >
            Linear Projection Wₑ (588 × 1,024) + bₑ
          </text>
          <text x={svgW / 2} y={102} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8.5 }}>
            shared across all 3,025 patches
          </text>

          <SvgEllipsisStrip
            x={inX}
            y={inY}
            w={inW}
            h={18}
            values={activePatch.flat588}
            totalDim={VIT_SPECS.patchValues}
            showDimHeaders
            highlightSlot={funnelInIdx}
            borderColor="var(--av-ink)"
          />

          <SvgEllipsisStrip
            x={outX}
            y={outY}
            w={outW}
            h={19}
            values={activePatch.patchEmb}
            totalDim={VIT_SPECS.features}
            showDimHeaders
            highlightSlot={hoverOut}
            onHoverSlot={(s) => { setHoverOut(s); setHoverIn(null); }}
            borderColor="var(--av-accent-primary)"
          />
          <text
            x={svgW / 2}
            y={191}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 9.5, fill: 'var(--av-accent-primary)' }}
          >
            Patch embedding h₀ (1 × 1,024)
          </text>
        </svg>
      </div>

      {/* Bottom Output */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Output h₀ (1 × 1,024)</span>
        </div>
        <EllipsisVectorRow
          label="h₀ (1024)"
          values={activePatch.patchEmb}
          totalDim={VIT_SPECS.features}
          showHeaders
          highlightSlot={hoverOut}
          onHoverSlot={(s) => { setHoverOut(s); setHoverIn(null); }}
          accentLabel
        />
      </div>
    </div>
  );
};
