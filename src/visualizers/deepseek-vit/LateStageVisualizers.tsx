import React, { useMemo, useState } from 'react';
import { MathTex } from '../../lib';
import { EllipsisVectorRow, SvgEllipsisStrip, getDisplaySlots } from '../gpt2/AttentionVisualizers';
import { gelu } from '../gpt2/engine';
import {
  LLM_TEXT_TOKENS,
  PatchTrace,
  VIT_IMAGE,
  VIT_SPECS,
  VitForwardTrace,
  imageGrid,
} from './engine';

/* ============================================================================
 * Stage 6: Flatten II — 55×55 Spatial Grid -> 3,025×1,024 Token Sequence
 * ============================================================================ */
export const FlattenGridVisualizer: React.FC<{
  trace: VitForwardTrace;
  activePatch: PatchTrace;
  patchIdx: number;
  onSelectPatch: (idx: number) => void;
}> = ({ trace, activePatch, patchIdx, onSelectPatch }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const focusIdx = hoverIdx ?? patchIdx;

  const svgW = 660;
  const svgH = 228;
  const gridX = 28;
  const gridY = 38;
  const gridSize = 154;

  const seqX = 336;
  const seqY = 38;
  const seqW = 296;
  const rowH = 28;

  return (
    <div className="stage-flow" onMouseLeave={() => setHoverIdx(null)}>
      {/* Top Input */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">
            Input grid cell ({activePatch.spec.row}, {activePatch.spec.col})
          </span>
        </div>
        <EllipsisVectorRow
          label={`h₀(${activePatch.spec.row},${activePatch.spec.col})`}
          values={activePatch.patchEmb}
          totalDim={VIT_SPECS.features}
          showHeaders
        />
      </div>

      {/* Middle Transform: 2D Grid -> Row-Major 1D Sequence */}
      <div className="stage-visual-block">
        <svg viewBox={`0 0 ${svgW} ${svgH}`} className="av-plot-svg stage-svg-frame">
          <defs>
            <marker id="fg-arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-accent-primary)" />
            </marker>
            <marker id="fg-arr-m" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-border-strong)" />
            </marker>
          </defs>

          {/* Left: Schematic 55×55 2D Grid */}
          <text x={gridX + gridSize / 2} y={22} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10.5 }}>
            2D Grid (55 × 55)
          </text>
          <rect
            x={gridX}
            y={gridY}
            width={gridSize}
            height={gridSize}
            fill="var(--av-surface)"
            stroke="var(--av-border-strong)"
            strokeWidth={1.1}
          />
          {Array.from({ length: 10 }, (_, i) => {
            const off = ((i + 1) / 11) * gridSize;
            return (
              <g key={i}>
                <line x1={gridX + off} y1={gridY} x2={gridX + off} y2={gridY + gridSize} stroke="var(--av-border)" strokeWidth={0.6} />
                <line x1={gridX} y1={gridY + off} x2={gridX + gridSize} y2={gridY + off} stroke="var(--av-border)" strokeWidth={0.6} />
              </g>
            );
          })}
          <path
            d={`M ${gridX + 10} ${gridY + 8} H ${gridX + gridSize - 12}`}
            stroke="var(--av-ink-subtle)"
            strokeWidth={1}
            strokeDasharray="3 2"
            markerEnd="url(#fg-arr-m)"
          />
          <text x={gridX + gridSize / 2} y={gridY + gridSize + 16} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9 }}>
            row 0 → 54, col 0 → 54
          </text>

          {/* Right: 1D Token Sequence Table (3,025 × 1,024) */}
          <text x={seqX + seqW / 2} y={22} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10.5, fill: 'var(--av-accent-primary)' }}>
            1D Token Sequence (3,025 × 1,024)
          </text>

          {trace.patches.map((p, i) => {
            const gx = gridX + ((p.spec.col + 0.5) / VIT_IMAGE.cols) * gridSize;
            const gy = gridY + ((p.spec.row + 0.5) / VIT_IMAGE.rows) * gridSize;
            const ry = seqY + i * (rowH + 4);
            const isHi = i === focusIdx;
            const isDim = hoverIdx !== null && !isHi;

            return (
              <g
                key={p.spec.id}
                opacity={isDim ? 0.35 : 1}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHoverIdx(i)}
                onClick={() => onSelectPatch(i)}
              >
                <rect
                  x={gx - 4.5}
                  y={gy - 4.5}
                  width={9}
                  height={9}
                  fill={isHi ? 'var(--av-accent-primary)' : p.spec.accent}
                  stroke="#ffffff"
                  strokeWidth={1.1}
                />

                <path
                  d={`M ${gx + 5} ${gy} C ${gridX + gridSize + 44} ${gy}, ${seqX - 58} ${ry + rowH / 2}, ${seqX - 4} ${ry + rowH / 2}`}
                  fill="none"
                  stroke={isHi ? 'var(--av-accent-primary)' : 'var(--av-border-strong)'}
                  strokeWidth={isHi ? 1.8 : 1}
                  markerEnd={isHi ? 'url(#fg-arr)' : 'url(#fg-arr-m)'}
                />

                <rect
                  x={seqX}
                  y={ry}
                  width={seqW}
                  height={rowH}
                  fill={isHi ? 'var(--av-accent-soft)' : 'var(--av-bg)'}
                  stroke={isHi ? 'var(--av-accent-primary)' : 'var(--av-border-strong)'}
                  strokeWidth={isHi ? 1.4 : 0.9}
                />
                <text
                  x={seqX + 8}
                  y={ry + 17.5}
                  className="av-svg-label-strong"
                  style={{ fontSize: 10, fill: isHi ? 'var(--av-accent-primary)' : 'var(--av-ink)' }}
                >
                  #{p.tokenIdx}
                </text>
                <text x={seqX + 54} y={ry + 17.5} className="av-svg-label" style={{ fontSize: 9.5 }}>
                  ({p.spec.row},{p.spec.col}) {p.spec.label}
                </text>
                <SvgEllipsisStrip
                  x={seqX + 162}
                  y={ry + 5}
                  w={124}
                  h={18}
                  values={p.patchEmb}
                  totalDim={VIT_SPECS.features}
                />
              </g>
            );
          })}

          <text x={seqX + seqW / 2} y={seqY + 5 * (rowH + 4) + 12} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9 }}>
            (row, col) coordinates pass into 2D-RoPE inside attention
          </text>
        </svg>

        <div className="drawer-calc drawer-calc--fixed">
          <MathTex
            tex={`t = \\text{row} \\times 55 + \\text{col} = ${activePatch.spec.row} \\times 55 + ${activePatch.spec.col} = ${activePatch.tokenIdx} \\in [0, 3024]`}
          />
        </div>
      </div>

      {/* Bottom Output */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Output token h₀[#{activePatch.tokenIdx}]</span>
        </div>
        <EllipsisVectorRow
          label={`h₀[#${activePatch.tokenIdx}]`}
          values={activePatch.patchEmb}
          totalDim={VIT_SPECS.features}
          showHeaders
          accentLabel
        />
      </div>
    </div>
  );
};

/* ============================================================================
 * Stage 7: 32-Layer ViT Encoder & 2D-RoPE Bidirectional Attention
 * ============================================================================ */
export const VitLayersVisualizer: React.FC<{
  trace: VitForwardTrace;
  activePatch: PatchTrace;
  patchIdx: number;
  onSelectPatch: (idx: number) => void;
}> = ({ trace, activePatch, patchIdx, onSelectPatch }) => {
  const [hoverCell, setHoverCell] = useState<{ r: number; c: number } | null>(null);
  const inspected = hoverCell ?? { r: patchIdx, c: patchIdx };
  const qPatch = trace.patches[inspected.r];
  const kPatch = trace.patches[inspected.c];
  const attnW = trace.attnWeights[inspected.r][inspected.c];

  const cx = 116;
  const cy = 114;
  const radius = 64;
  const rawMag = Math.max(0.01, Math.hypot(activePatch.qRaw[0], activePatch.qRaw[1]));
  const rawX = cx + (activePatch.qRaw[0] / rawMag) * radius;
  const rawY = cy - (activePatch.qRaw[1] / rawMag) * radius;
  const rotMag = Math.max(0.01, Math.hypot(activePatch.qRot[0], activePatch.qRot[1]));
  const rotX = cx + (activePatch.qRot[0] / rotMag) * radius;
  const rotY = cy - (activePatch.qRot[1] / rotMag) * radius;

  const hmX = 336;
  const hmY = 56;
  const cellW = 46;
  const cellH = 26;

  const maxNorm = Math.max(...trace.layerNorms);

  return (
    <div className="stage-flow" onMouseLeave={() => setHoverCell(null)}>
      {/* Top Input */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Input token h₀[#{activePatch.tokenIdx}]</span>
        </div>
        <EllipsisVectorRow
          label="h₀ (in)"
          values={activePatch.patchEmb}
          totalDim={VIT_SPECS.features}
          showHeaders
        />
      </div>

      {/* Middle Transform: 2D-RoPE Rotation Plane + Bidirectional Spatial Attention */}
      <div className="stage-visual-block">
        <svg viewBox="0 0 620 226" className="av-plot-svg stage-svg-frame">
          <defs>
            <marker id="rope-arr-m" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-ink-subtle)" />
            </marker>
            <marker id="rope-arr-p" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-accent-primary)" />
            </marker>
          </defs>

          {/* Left Panel: 2D-RoPE Rotation */}
          <text x={cx} y={20} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10.5 }}>
            2D-RoPE Plane (r={activePatch.spec.row}, c={activePatch.spec.col})
          </text>
          <circle cx={cx} cy={cy} r={radius} fill="var(--av-surface)" stroke="var(--av-border-strong)" strokeDasharray="3 3" />
          <line x1={cx - radius - 10} y1={cy} x2={cx + radius + 10} y2={cy} stroke="var(--av-border)" />
          <line x1={cx} y1={cy - radius - 10} x2={cx} y2={cy + radius + 10} stroke="var(--av-border)" />

          <line
            x1={cx}
            y1={cy}
            x2={rawX}
            y2={rawY}
            stroke="var(--av-ink-subtle)"
            strokeWidth={1.6}
            strokeDasharray="4 2"
            markerEnd="url(#rope-arr-m)"
          />
          <text x={rawX + (rawX >= cx ? 6 : -6)} y={rawY} textAnchor={rawX >= cx ? 'start' : 'end'} className="av-svg-label" style={{ fontSize: 9.5 }}>
            q
          </text>

          <line
            x1={cx}
            y1={cy}
            x2={rotX}
            y2={rotY}
            stroke="var(--av-accent-primary)"
            strokeWidth={2.2}
            markerEnd="url(#rope-arr-p)"
          />
          <text
            x={rotX + (rotX >= cx ? 6 : -6)}
            y={rotY + (rotY >= cy ? 11 : -4)}
            textAnchor={rotX >= cx ? 'start' : 'end'}
            className="av-svg-label-strong"
            style={{ fontSize: 10, fill: 'var(--av-accent-primary)' }}
          >
            R(r,c)q
          </text>
          <circle cx={cx} cy={cy} r={2.8} fill="var(--av-ink)" />

          <text x={cx} y={199} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9.2, fill: 'var(--av-accent-primary)' }}>
            θ_r = {activePatch.ropeAngleY.toFixed(2)} rad, θ_c = {activePatch.ropeAngleX.toFixed(2)} rad
          </text>
          <text x={cx} y={213} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8.8 }}>
            qᵢᵀ R(Δr, Δc) kⱼ depends only on 2D offset
          </text>

          <line x1={244} y1={18} x2={244} y2={210} stroke="var(--av-border)" />

          {/* Right Panel: Full Bidirectional 5x5 Spatial Attention */}
          <text x={hmX + (5 * cellW) / 2} y={20} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10.5, fill: 'var(--av-accent-primary)' }}>
            Bidirectional Spatial Attention
          </text>
          {trace.patches.map((p, c) => (
            <text
              key={`col-${p.spec.id}`}
              x={hmX + c * cellW + cellW / 2}
              y={46}
              textAnchor="middle"
              className={inspected.c === c ? 'av-svg-label-strong' : 'av-svg-label'}
              style={{ fontSize: 9.5, fill: inspected.c === c ? 'var(--av-accent-primary)' : 'var(--av-ink-muted)' }}
            >
              {p.spec.label}
            </text>
          ))}
          {trace.patches.map((rowPatch, r) => (
            <g key={`row-${rowPatch.spec.id}`}>
              <text
                x={hmX - 8}
                y={hmY + r * cellH + 16.5}
                textAnchor="end"
                className={inspected.r === r ? 'av-svg-label-strong' : 'av-svg-label'}
                style={{
                  fontSize: 9.5,
                  cursor: 'pointer',
                  fill: inspected.r === r ? 'var(--av-accent-primary)' : 'var(--av-ink-muted)',
                }}
                onClick={() => onSelectPatch(r)}
              >
                {rowPatch.spec.label}
              </text>
              {trace.attnWeights[r].map((w, c) => {
                const isCellHi = inspected.r === r && inspected.c === c;
                return (
                  <g
                    key={`${r}-${c}`}
                    style={{ cursor: 'pointer' }}
                    onMouseEnter={() => setHoverCell({ r, c })}
                    onClick={() => onSelectPatch(r)}
                  >
                    <rect
                      x={hmX + c * cellW}
                      y={hmY + r * cellH}
                      width={cellW - 2}
                      height={cellH - 2}
                      fill="var(--av-accent-primary)"
                      fillOpacity={Math.max(0.06, Math.min(0.88, w * 1.65))}
                      stroke={isCellHi ? 'var(--av-ink)' : 'var(--av-border)'}
                      strokeWidth={isCellHi ? 1.5 : 0.6}
                    />
                    <text
                      x={hmX + c * cellW + (cellW - 2) / 2}
                      y={hmY + r * cellH + 16}
                      textAnchor="middle"
                      className={isCellHi ? 'av-svg-label-strong' : 'av-svg-label'}
                      style={{ fontSize: 9.2, fill: w > 0.34 ? '#ffffff' : 'var(--av-ink)' }}
                    >
                      {(w * 100).toFixed(0)}%
                    </text>
                  </g>
                );
              })}
            </g>
          ))}

          <text x={hmX + (5 * cellW) / 2} y={208} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9 }}>
            Full 2D attention across all 3,025 patches (no causal mask)
          </text>
        </svg>

        <div className="drawer-calc drawer-calc--fixed">
          <MathTex
            tex={`\\text{${qPatch.spec.label}} \\to \\text{${kPatch.spec.label}}:\\; (\\Delta r, \\Delta c) = (${qPatch.spec.row - kPatch.spec.row},\\, ${qPatch.spec.col - kPatch.spec.col}),\\quad \\alpha = ${(attnW * 100).toFixed(1)}\\%`}
          />
        </div>
      </div>

      {/* 32-Layer Depth Progression */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Representation norm across 32 ViT layers</span>
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(32, 1fr)', gap: 2, alignItems: 'end', height: 50 }}>
          {trace.layerNorms.map((norm, i) => {
            const pct = (norm / maxNorm) * 100;
            return (
              <div key={i} style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 2 }}>
                <div
                  style={{
                    width: '100%',
                    height: `${Math.max(8, pct * 0.36)}px`,
                    background: 'var(--av-accent-primary)',
                    opacity: 0.28 + (i / 31) * 0.72,
                  }}
                  title={`Layer ${i + 1}: norm ${norm.toFixed(2)}`}
                />
                {i === 0 || i === 15 || i === 31 ? (
                  <span className="av-mono" style={{ fontSize: 8.5, color: 'var(--av-ink-subtle)' }}>
                    {i + 1}
                  </span>
                ) : (
                  <span style={{ height: 11 }} />
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Bottom Output */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Output V[#{activePatch.tokenIdx}] (Layer 32)</span>
        </div>
        <EllipsisVectorRow
          label="V (L32)"
          values={activePatch.vitOut}
          totalDim={VIT_SPECS.features}
          showHeaders
          accentLabel
        />
      </div>
    </div>
  );
};

/* ============================================================================
 * Stage 8: Pixel Unshuffle — 3,025 -> 55×55 -> Pad 57×57 -> 3×3 Merge (361 × 9,216)
 * ============================================================================ */
export const UnshuffleVisualizer: React.FC<{
  activePatch: PatchTrace;
  onSamplePixel: (y: number, x: number) => void;
}> = ({ activePatch, onSamplePixel }) => {
  const [hoverSpatial, setHoverSpatial] = useState<number | null>(null);
  const focusSpatial = hoverSpatial ?? activePatch.localSpatial;
  const focusCell = activePatch.neighborhood[focusSpatial];
  const paddedCount = activePatch.neighborhood.filter((n) => n.padded).length;

  // Tier 1 geometry: (3,025 × 1,024) -> Reshape (55 × 55 × 1,024) -> Pad (57 × 57 × 1,024)
  const t1W = 680;
  const t1H = 204;
  const seqX = 20;
  const seqY = 38;
  const seqW = 132;
  const seqH = 132;

  const g55X = 246;
  const g55Y = 38;
  const g55Size = 132;
  const super55 = (3 / 55) * g55Size;

  const g57X = 486;
  const g57Y = 38;
  const g57Size = 136;
  const real55In57 = (55 / 57) * g57Size;
  const super57 = (3 / 57) * g57Size;
  const super57X = g57X + activePatch.outCol * super57;
  const super57Y = g57Y + activePatch.outRow * super57;

  // Tier 2 geometry: 3×3 Neighborhood (9 × 1,024) -> Direct Concatenation (1 × 9,216)
  const t2W = 680;
  const t2H = 264;
  const nbX = 36;
  const nbY = 48;
  const nbCell = 52;

  const catX = 294;
  const catY = 36;
  const catW = 356;
  const catRowH = 21;

  const handlePadGridClick = (e: React.MouseEvent<SVGRectElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const nx = Math.max(0, Math.min(0.999, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(0.999, (e.clientY - rect.top) / rect.height));
    const outCol = Math.min(VIT_IMAGE.outputCols - 1, Math.floor(nx * VIT_IMAGE.outputCols));
    const outRow = Math.min(VIT_IMAGE.outputRows - 1, Math.floor(ny * VIT_IMAGE.outputRows));
    const row = Math.min(VIT_IMAGE.rows - 1, outRow * VIT_SPECS.downsample);
    const col = Math.min(VIT_IMAGE.cols - 1, outCol * VIT_SPECS.downsample);
    onSamplePixel(row * VIT_SPECS.patch + 7, col * VIT_SPECS.patch + 7);
  };

  return (
    <div className="stage-flow" onMouseLeave={() => setHoverSpatial(null)}>
      {/* TIER 1: 1D Sequence (3,025 × 1,024) -> Reshape 2D (55 × 55) -> Zero-Pad (57 × 57) */}
      <div className="stage-visual-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">1. Reshape sequence back to 55 × 55 grid, then zero-pad to 57 × 57</span>
        </div>

        <svg viewBox={`0 0 ${t1W} ${t1H}`} className="av-plot-svg stage-svg-frame">
          <defs>
            <pattern id="pad-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <line x1="0" y1="0" x2="0" y2="6" stroke="#9aa4b0" strokeWidth="1.2" />
            </pattern>
            <marker id="unshuf-arr-m" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-border-strong)" />
            </marker>
            <marker id="unshuf-arr-p" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-accent-primary)" />
            </marker>
          </defs>

          {/* Step 1A: 1D ViT Output Sequence V (3,025 × 1,024) */}
          <text x={seqX + seqW / 2} y={22} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10 }}>
            ViT Output V (3,025 × 1,024)
          </text>
          <rect x={seqX} y={seqY} width={seqW} height={seqH} fill="var(--av-bg)" stroke="var(--av-border-strong)" strokeWidth={1.1} />
          {/* Schematic token rows */}
          {Array.from({ length: 11 }, (_, i) => (
            <line
              key={i}
              x1={seqX + 1}
              y1={seqY + ((i + 1) / 12) * seqH}
              x2={seqX + seqW - 1}
              y2={seqY + ((i + 1) / 12) * seqH}
              stroke="var(--av-border)"
              strokeWidth={0.7}
            />
          ))}
          <text x={seqX + 6} y={seqY + 11} className="av-svg-label" style={{ fontSize: 8 }}>#0</text>
          <text x={seqX + seqW - 6} y={seqY + 11} textAnchor="end" className="av-svg-label" style={{ fontSize: 8 }}>1,024</text>
          <text x={seqX + 6} y={seqY + seqH - 4} className="av-svg-label" style={{ fontSize: 8 }}>#3024</text>
          <text x={seqX + seqW / 2} y={seqY + seqH + 17} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9 }}>
            3,025 tokens (1D sequence)
          </text>

          {/* Arrow: Unflatten 3,025 -> 55 × 55 */}
          <line
            x1={seqX + seqW + 8}
            y1={seqY + seqH / 2}
            x2={g55X - 10}
            y2={g55Y + g55Size / 2}
            stroke="var(--av-accent-primary)"
            strokeWidth={1.35}
            markerEnd="url(#unshuf-arr-p)"
          />
          <text x={(seqX + seqW + g55X) / 2} y={seqY + seqH / 2 - 9} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 9.2, fill: 'var(--av-accent-primary)' }}>
            Unflatten
          </text>
          <text x={(seqX + seqW + g55X) / 2} y={seqY + seqH / 2 + 14} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8.5 }}>
            3,025 → 55×55
          </text>

          {/* Step 1B: Reshaped 55 × 55 × 1,024 Grid */}
          <text x={g55X + g55Size / 2} y={22} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10 }}>
            2D Grid (55 × 55 × 1,024)
          </text>
          <rect x={g55X} y={g55Y} width={g55Size} height={g55Size} fill="rgba(15, 114, 138, 0.07)" stroke="var(--av-accent-primary)" strokeWidth={1.1} />
          {Array.from({ length: 10 }, (_, i) => {
            const off = ((i + 1) / 11) * g55Size;
            return (
              <g key={i} pointerEvents="none">
                <line x1={g55X + off} y1={g55Y} x2={g55X + off} y2={g55Y + g55Size} stroke="rgba(17,19,21,0.10)" strokeWidth={0.5} />
                <line x1={g55X} y1={g55Y + off} x2={g55X + g55Size} y2={g55Y + off} stroke="rgba(17,19,21,0.10)" strokeWidth={0.5} />
              </g>
            );
          })}
          {/* Corresponding region on 55x55 grid */}
          <rect
            x={g55X + Math.min(g55Size - super55, activePatch.outCol * super55)}
            y={g55Y + Math.min(g55Size - super55, activePatch.outRow * super55)}
            width={Math.min(super55, g55Size - activePatch.outCol * super55)}
            height={Math.min(super55, g55Size - activePatch.outRow * super55)}
            fill="rgba(15, 114, 138, 0.28)"
            stroke="var(--av-accent-primary)"
            strokeWidth={1.3}
          />
          <text x={g55X + g55Size / 2} y={g55Y + g55Size + 17} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9 }}>
            55 mod 3 = 1 (not divisible by 3)
          </text>

          {/* Arrow: Pad +2 cols & +2 rows */}
          <line
            x1={g55X + g55Size + 8}
            y1={g55Y + g55Size / 2}
            x2={g57X - 10}
            y2={g57Y + g57Size / 2}
            stroke="var(--av-border-strong)"
            strokeWidth={1.35}
            markerEnd="url(#unshuf-arr-m)"
          />
          <text x={(g55X + g55Size + g57X) / 2} y={g55Y + g55Size / 2 - 9} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 9.2, fill: 'var(--av-accent-secondary)' }}>
            Zero-pad
          </text>
          <text x={(g55X + g55Size + g57X) / 2} y={g55Y + g55Size / 2 + 14} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8.5 }}>
            +2 right, +2 bot
          </text>

          {/* Step 1C: Clickable 57 × 57 Zero-Padded Grid (19 × 19 super-cells) */}
          <text x={g57X + g57Size / 2} y={22} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10 }}>
            Padded (57 × 57 = 19 × 19 groups)
          </text>
          <rect x={g57X} y={g57Y} width={g57Size} height={g57Size} fill="url(#pad-hatch)" stroke="var(--av-border-strong)" strokeWidth={1.1} />
          <rect x={g57X} y={g57Y} width={real55In57} height={real55In57} fill="rgba(15, 114, 138, 0.08)" stroke="var(--av-accent-primary)" strokeWidth={0.9} />
          {Array.from({ length: 18 }, (_, i) => {
            const off = ((i + 1) / 19) * g57Size;
            return (
              <g key={i} pointerEvents="none">
                <line x1={g57X + off} y1={g57Y} x2={g57X + off} y2={g57Y + g57Size} stroke="rgba(17,19,21,0.12)" strokeWidth={0.5} />
                <line x1={g57X} y1={g57Y + off} x2={g57X + g57Size} y2={g57Y + off} stroke="rgba(17,19,21,0.12)" strokeWidth={0.5} />
              </g>
            );
          })}
          {/* Selected 3x3 super-cell */}
          <rect
            x={super57X}
            y={super57Y}
            width={super57}
            height={super57}
            fill="rgba(180, 93, 14, 0.28)"
            stroke="var(--av-accent-secondary)"
            strokeWidth={1.6}
            pointerEvents="none"
          />
          <rect
            x={g57X}
            y={g57Y}
            width={g57Size}
            height={g57Size}
            fill="transparent"
            style={{ cursor: 'crosshair' }}
            onClick={handlePadGridClick}
          />
          <text x={g57X + g57Size / 2} y={g57Y + g57Size + 17} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9, fill: 'var(--av-accent-secondary)' }}>
            Group #{activePatch.groupIdx} ({activePatch.outRow}, {activePatch.outCol}) selected
          </text>
        </svg>
      </div>

      {/* TIER 2: Concatenate 3×3 Neighborhood (9 × 1,024) -> Merged Vector (1 × 9,216) */}
      <div className="stage-visual-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">2. Concatenate all 9 neighbor vectors (s = 0 to 8, each 1,024-dim) into 9,216</span>
        </div>

        <svg viewBox={`0 0 ${t2W} ${t2H}`} className="av-plot-svg stage-svg-frame">
          <defs>
            <marker id="unshuf-arr-t" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-accent-tertiary)" />
            </marker>
          </defs>

          {/* Left: Magnified 3x3 Super-Cell showing all 9 neighbor 1,024-dim vectors */}
          <text x={nbX + (3 * nbCell) / 2} y={24} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10.5, fill: 'var(--av-accent-tertiary)' }}>
            Group #{activePatch.groupIdx} (9 × 1,024)
          </text>
          {activePatch.neighborhood.map((nb) => {
            const cx = nbX + nb.localCol * nbCell;
            const cy = nbY + nb.localRow * nbCell;
            const isHi = nb.spatial === focusSpatial;
            return (
              <g
                key={nb.spatial}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHoverSpatial(nb.spatial)}
              >
                <rect
                  x={cx + 1}
                  y={cy + 1}
                  width={nbCell - 2}
                  height={nbCell - 2}
                  fill={
                    nb.padded
                      ? 'url(#pad-hatch)'
                      : isHi
                        ? 'var(--av-accent-soft)'
                        : 'var(--av-bg)'
                  }
                  stroke={
                    isHi
                      ? 'var(--av-ink)'
                      : nb.padded
                        ? '#9aa4b0'
                        : 'var(--av-border-strong)'
                  }
                  strokeWidth={isHi ? 1.8 : 1}
                />
                <text
                  x={cx + nbCell / 2}
                  y={cy + 21}
                  textAnchor="middle"
                  className="av-svg-label-strong"
                  style={{
                    fontSize: 10,
                    fill: nb.padded ? 'var(--av-accent-secondary)' : isHi ? 'var(--av-accent-primary)' : 'var(--av-ink)',
                  }}
                >
                  s={nb.spatial}
                </text>
                <text
                  x={cx + nbCell / 2}
                  y={cy + 36}
                  textAnchor="middle"
                  className="av-svg-label"
                  style={{ fontSize: 8.5, fill: nb.padded ? 'var(--av-accent-secondary)' : 'var(--av-ink-muted)' }}
                >
                  {nb.padded ? '0.00 PAD' : `(${nb.row},${nb.col})`}
                </text>
              </g>
            );
          })}
          <text x={nbX + (3 * nbCell) / 2} y={nbY + 3 * nbCell + 20} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9 }}>
            {paddedCount > 0 ? `${9 - paddedCount} real + ${paddedCount} zero-padded` : '9 real 1,024-dim vectors'}
          </text>

          {/* Arrow -> Direct Slot Concatenation */}
          <line
            x1={nbX + 3 * nbCell + 12}
            y1={nbY + 1.5 * nbCell}
            x2={catX - 12}
            y2={nbY + 1.5 * nbCell}
            stroke="var(--av-accent-tertiary)"
            strokeWidth={1.4}
            markerEnd="url(#unshuf-arr-t)"
          />
          <text x={(nbX + 3 * nbCell + catX) / 2} y={nbY + 1.5 * nbCell - 9} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 9.2, fill: 'var(--av-accent-tertiary)' }}>
            Concat
          </text>
          <text x={(nbX + 3 * nbCell + catX) / 2} y={nbY + 1.5 * nbCell + 14} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8.5 }}>
            9 × 1,024
          </text>

          {/* Right: 9 Vectors Stacked End-to-End (s=0 .. s=8 -> dims 1..9,216) */}
          <text x={catX + catW / 2} y={24} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10.5, fill: 'var(--av-accent-tertiary)' }}>
            Merged Vector U[#{activePatch.groupIdx}] (1 × 9,216)
          </text>
          {activePatch.neighborhood.map((nb) => {
            const ry = catY + nb.spatial * (catRowH + 2);
            const isHi = nb.spatial === focusSpatial;
            const dimStart = nb.spatial * VIT_SPECS.features + 1;
            const dimEnd = (nb.spatial + 1) * VIT_SPECS.features;
            return (
              <g
                key={nb.spatial}
                transform={`translate(${catX} ${ry})`}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHoverSpatial(nb.spatial)}
              >
                <rect
                  width={catW}
                  height={catRowH}
                  fill={
                    nb.padded
                      ? '#f3f5f7'
                      : isHi
                        ? 'var(--av-accent-soft)'
                        : 'var(--av-bg)'
                  }
                  stroke={isHi ? 'var(--av-accent-primary)' : 'var(--av-border-strong)'}
                  strokeWidth={isHi ? 1.4 : 0.75}
                />
                <text
                  x={8}
                  y={14}
                  className="av-svg-label-strong"
                  style={{
                    fontSize: 9.2,
                    fill: nb.padded ? 'var(--av-accent-secondary)' : isHi ? 'var(--av-accent-primary)' : 'var(--av-ink)',
                  }}
                >
                  s={nb.spatial}
                </text>
                <text x={42} y={14} className="av-svg-label" style={{ fontSize: 8.5 }}>
                  dims {dimStart.toLocaleString()}–{dimEnd.toLocaleString()}
                </text>
                {nb.padded ? (
                  <text x={catW - 10} y={14} textAnchor="end" className="av-svg-label" style={{ fontSize: 8.5, fill: 'var(--av-accent-secondary)' }}>
                    0.00 (zero-padded)
                  </text>
                ) : (
                  <SvgEllipsisStrip
                    x={196}
                    y={3.5}
                    w={150}
                    h={14}
                    values={nb.vitVec}
                    totalDim={VIT_SPECS.features}
                  />
                )}
              </g>
            );
          })}

          <text x={catX + catW / 2} y={catY + 9 * (catRowH + 2) + 12} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9 }}>
            [ s=0 (1,024) | s=1 (1,024) | … | s=8 (1,024) ] = 9,216 dims
          </text>
        </svg>

        <div className="drawer-calc drawer-calc--fixed">
          <MathTex
            tex={
              focusCell.padded
                ? `s=${focusCell.spatial}\\;(${focusCell.row},${focusCell.col}) \\ge 55 \\;\\Rightarrow\\; \\text{zero-padded } 0.00 \\text{ at dims } ${(focusCell.spatial * 1024 + 1).toLocaleString()}\\text{–}${((focusCell.spatial + 1) * 1024).toLocaleString()}`
                : `s=${focusCell.spatial}\\;(${focusCell.row},${focusCell.col}) \\;\\text{token } \\#${focusCell.token} \\;\\mapsto\\; \\text{dims } ${(focusCell.spatial * 1024 + 1).toLocaleString()}\\text{–}${((focusCell.spatial + 1) * 1024).toLocaleString()} \\;(\\text{1,024 dims})`
            }
          />
        </div>
      </div>

      {/* Bottom Output: Merged 9,216-dim vector */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Output U[#{activePatch.groupIdx}] (1 × 9,216, one of 361 visual groups)</span>
        </div>
        <EllipsisVectorRow
          label="U (9216)"
          values={activePatch.unshuffleVec}
          totalDim={VIT_SPECS.mergedFeatures}
          showHeaders
          accentLabel
        />
      </div>
    </div>
  );
};

/* ============================================================================
 * Stage 9: 2-Layer MLP Projector — 9,216 -> 5,120 -> GELU -> 5,120
 * ============================================================================ */
export const ProjectorVisualizer: React.FC<{
  activePatch: PatchTrace;
}> = ({ activePatch }) => {
  const [hoverSlot, setHoverSlot] = useState<number | null>(null);

  const slots = getDisplaySlots(activePatch.projHiddenPre.length, VIT_SPECS.llmFeatures);
  const focusSlot = hoverSlot ?? 0;
  const focusVecIdx = slots[focusSlot].vecIdx;
  const activePre = activePatch.projHiddenPre[focusVecIdx];
  const activeAct = activePatch.projHiddenAct[focusVecIdx];

  const gx = 248;
  const gy = 36;
  const gw = 128;
  const gh = 114;
  const toGx = (x: number) => gx + ((x + 3) / 6) * gw;
  const toGy = (y: number) => gy + ((3.25 - y) / 3.85) * gh;

  const curvePath = useMemo(() => {
    const pts: string[] = [];
    for (let i = 0; i <= 60; i++) {
      const x = -3 + (i / 60) * 6;
      pts.push(`${i === 0 ? 'M' : 'L'} ${toGx(x).toFixed(1)} ${toGy(gelu(x)).toFixed(1)}`);
    }
    return pts.join(' ');
  }, []);

  return (
    <div className="stage-flow" onMouseLeave={() => setHoverSlot(null)}>
      {/* Top Input */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Input U[#{activePatch.groupIdx}] (1 × 9,216)</span>
        </div>
        <EllipsisVectorRow
          label="U (9216)"
          values={activePatch.unshuffleVec}
          totalDim={VIT_SPECS.mergedFeatures}
          showHeaders
        />
      </div>

      {/* Middle Transform: Linear 1 -> GELU -> Linear 2 */}
      <div className="stage-visual-block">
        <svg viewBox="0 0 640 198" className="av-plot-svg stage-svg-frame">
          <defs>
            <marker id="proj-arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-accent-tertiary)" />
            </marker>
            <clipPath id="proj-gelu-clip">
              <rect x={gx + 1} y={gy + 1} width={gw - 2} height={gh - 2} />
            </clipPath>
          </defs>

          {/* Left: Linear 1 Compression Funnel (9216 -> 5120) */}
          <polygon
            points="28,34 188,52 188,136 28,154"
            fill="rgba(62, 107, 150, 0.08)"
            stroke="var(--av-accent-tertiary)"
            strokeWidth={1.15}
          />
          <text x={108} y={84} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 11, fill: 'var(--av-accent-tertiary)' }}>
            Linear 1 (W₁)
          </text>
          <text x={108} y={100} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9.5 }}>
            9,216 → 5,120
          </text>
          <text x={108} y={115} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8.8 }}>
            47.19M params
          </text>
          <text x={28} y={172} className="av-svg-label" style={{ fontSize: 9 }}>
            in: 361 × 9,216
          </text>

          <line x1={188} y1={94} x2={gx - 8} y2={94} stroke="var(--av-accent-tertiary)" strokeWidth={1.35} markerEnd="url(#proj-arr)" />

          {/* Center: Live GELU Gate Box */}
          <rect x={gx} y={gy} width={gw} height={gh} fill="var(--av-bg)" stroke="var(--av-border-strong)" strokeWidth={1} />
          <g clipPath="url(#proj-gelu-clip)">
            <line x1={gx} y1={toGy(0)} x2={gx + gw} y2={toGy(0)} stroke="var(--av-border)" />
            <line x1={toGx(0)} y1={gy} x2={toGx(0)} y2={gy + gh} stroke="var(--av-border)" />
            <path d={curvePath} fill="none" stroke="var(--av-accent-primary)" strokeWidth={2} />
          </g>
          {slots.map((s, sIdx) => {
            const pre = Math.max(-2.8, Math.min(2.8, activePatch.projHiddenPre[s.vecIdx]));
            const post = activePatch.projHiddenAct[s.vecIdx];
            const isHi = sIdx === focusSlot;
            return (
              <circle
                key={s.label}
                cx={toGx(pre)}
                cy={toGy(post)}
                r={isHi ? 4.8 : 3.4}
                fill={pre >= 0 ? 'var(--av-accent-primary)' : 'var(--av-accent-secondary)'}
                stroke={isHi ? 'var(--av-ink)' : '#ffffff'}
                strokeWidth={isHi ? 1.4 : 1}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHoverSlot(sIdx)}
              />
            );
          })}
          <text x={gx + gw / 2} y={24} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10.5, fill: 'var(--av-accent-primary)' }}>
            GELU Activation
          </text>
          <text x={gx + gw / 2} y={170} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9 }}>
            dim {slots[focusSlot].label}: {activePre.toFixed(2)} → {activeAct.toFixed(2)}
          </text>

          <line x1={gx + gw} y1={94} x2={444} y2={94} stroke="var(--av-accent-tertiary)" strokeWidth={1.35} markerEnd="url(#proj-arr)" />

          {/* Right: Linear 2 Alignment Projection (5120 -> 5120) */}
          <rect
            x={448}
            y={52}
            width={162}
            height={84}
            fill="rgba(15, 114, 138, 0.08)"
            stroke="var(--av-accent-primary)"
            strokeWidth={1.2}
          />
          <text x={529} y={84} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 11, fill: 'var(--av-accent-primary)' }}>
            Linear 2 (W₂)
          </text>
          <text x={529} y={100} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9.5 }}>
            5,120 → 5,120
          </text>
          <text x={529} y={115} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8.8 }}>
            26.22M params
          </text>
          <text x={610} y={172} textAnchor="end" className="av-svg-label-strong" style={{ fontSize: 9.2, fill: 'var(--av-accent-primary)' }}>
            out: 361 × 5,120
          </text>
        </svg>
      </div>

      {/* Intermediate + Output Strips */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Hidden &amp; output (361 × 5,120)</span>
        </div>
        <div className="gpt-vec-stack" style={{ gap: 6 }}>
          <EllipsisVectorRow
            label="GELU(z)"
            values={activePatch.projHiddenAct}
            totalDim={VIT_SPECS.llmFeatures}
            showHeaders
            highlightSlot={hoverSlot}
            onHoverSlot={setHoverSlot}
          />
          <EllipsisVectorRow
            label="P (5120)"
            values={activePatch.projOut}
            totalDim={VIT_SPECS.llmFeatures}
            highlightSlot={hoverSlot}
            onHoverSlot={setHoverSlot}
            accentLabel
          />
        </div>
      </div>
    </div>
  );
};

/* ============================================================================
 * Stage 10: Enter the LLM — Row Separators, Boundary Markers & Dynamic Grid Budget
 * ============================================================================ */
const RES_PRESETS = [
  { label: '768 × 768', w: 768, h: 768 },
  { label: '224 × 224', w: 224, h: 224 },
  { label: '1600 × 900', w: 1600, h: 900 },
  { label: '4096 × 4096', w: 4096, h: 4096 },
] as const;

export const LlmInputVisualizer: React.FC<{
  activePatch: PatchTrace;
  onSamplePixel: (y: number, x: number) => void;
}> = ({ activePatch, onSamplePixel }) => {
  const [resIdx, setResIdx] = useState<number>(0);

  const plan = useMemo(() => {
    const p = RES_PRESETS[resIdx];
    return imageGrid(p.w, p.h);
  }, [resIdx]);

  const svgW = 660;
  const svgH = 248;
  const gridX = 24;
  const gridY = 36;
  const cell = 8.4;

  const seqX = 252;
  const seqW = 384;
  const rowStartPos = 1 + activePatch.outRow * 20;

  const handleVisualGridClick = (r: number, c: number) => {
    const row = Math.min(VIT_IMAGE.rows - 1, r * VIT_SPECS.downsample);
    const col = Math.min(VIT_IMAGE.cols - 1, c * VIT_SPECS.downsample);
    onSamplePixel(row * VIT_SPECS.patch + 7, col * VIT_SPECS.patch + 7);
  };

  return (
    <div className="stage-flow">
      {/* Primary Visual: 19x19 Grid -> 382 Image Span + Text Tokens */}
      <div className="stage-visual-block">
        <svg viewBox={`0 0 ${svgW} ${svgH}`} className="av-plot-svg stage-svg-frame">
          <defs>
            <marker id="llm-arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-accent-primary)" />
            </marker>
          </defs>

          {/* Left: Clickable 19x19 Visual Token Grid */}
          <text x={gridX + (19 * cell) / 2} y={22} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10 }}>
            19 × 19 Visual Tokens (361)
          </text>
          {Array.from({ length: 19 }, (_, r) =>
            Array.from({ length: 19 }, (_, c) => {
              const isActiveRow = r === activePatch.outRow;
              const isActiveCell = isActiveRow && c === activePatch.outCol;
              return (
                <rect
                  key={`${r}-${c}`}
                  x={gridX + c * cell}
                  y={gridY + r * cell}
                  width={cell - 1.2}
                  height={cell - 1.2}
                  fill={
                    isActiveCell
                      ? 'var(--av-accent-primary)'
                      : isActiveRow
                        ? 'rgba(15, 114, 138, 0.28)'
                        : 'rgba(15, 114, 138, 0.08)'
                  }
                  stroke={isActiveCell ? 'var(--av-ink)' : 'none'}
                  strokeWidth={0.9}
                  style={{ cursor: 'pointer' }}
                  onClick={() => handleVisualGridClick(r, c)}
                />
              );
            })
          )}
          <text x={gridX + (19 * cell) / 2} y={gridY + 19 * cell + 16} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9 }}>
            Row {activePatch.outRow}, Col {activePatch.outCol}
          </text>

          {/* Connector from active row -> unfolded sequence row */}
          <path
            d={`M ${gridX + 19 * cell + 4} ${gridY + (activePatch.outRow + 0.5) * cell} C ${gridX + 19 * cell + 34} ${gridY + (activePatch.outRow + 0.5) * cell}, ${seqX - 30} 102, ${seqX - 6} 102`}
            fill="none"
            stroke="var(--av-accent-primary)"
            strokeWidth={1.5}
            markerEnd="url(#llm-arr)"
          />

          {/* Right: Exact 382-Position Image Span + Text Sequence */}
          <text x={seqX + seqW / 2} y={22} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10.5, fill: 'var(--av-accent-primary)' }}>
            Unified LLM Sequence (382 image + 6 text = 388 × 5,120)
          </text>

          {/* Band 1: Start marker + preceding rows */}
          <g transform={`translate(${seqX} 36)`}>
            <rect width={84} height={24} fill="rgba(180,93,14,0.14)" stroke="var(--av-accent-secondary)" strokeWidth={1} />
            <text x={42} y={15.5} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 9, fill: 'var(--av-accent-secondary)' }}>
              0: &lt;|img_start|&gt;
            </text>
            <rect x={90} y={0} width={seqW - 90} height={24} fill="var(--av-surface)" stroke="var(--av-border)" />
            <text x={90 + (seqW - 90) / 2} y={15.5} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9 }}>
              {activePatch.outRow > 0
                ? `Rows 0–${activePatch.outRow - 1} (${activePatch.outRow} × 20 = ${activePatch.outRow * 20} positions)`
                : 'Row 0 begins immediately at position 1'}
            </text>
          </g>

          {/* Band 2: Active Row Expanded (19 visual cells + 1 \n separator) */}
          <g transform={`translate(${seqX} 76)`}>
            <text x={0} y={-5} className="av-svg-label-strong" style={{ fontSize: 9, fill: 'var(--av-accent-primary)' }}>
              Row {activePatch.outRow} (positions {rowStartPos}–{rowStartPos + 19})
            </text>
            {Array.from({ length: 19 }, (_, c) => {
              const w = 17.5;
              const isAct = c === activePatch.outCol;
              return (
                <g
                  key={c}
                  transform={`translate(${c * (w + 1)} 0)`}
                  style={{ cursor: 'pointer' }}
                  onClick={() => handleVisualGridClick(activePatch.outRow, c)}
                >
                  <rect
                    width={w}
                    height={36}
                    fill={isAct ? 'var(--av-accent-primary)' : 'rgba(15, 114, 138, 0.16)'}
                    stroke={isAct ? 'var(--av-ink)' : 'var(--av-border)'}
                    strokeWidth={isAct ? 1.4 : 0.7}
                  />
                  <text
                    x={w / 2}
                    y={21}
                    textAnchor="middle"
                    className="av-svg-label"
                    style={{ fontSize: 7.8, fill: isAct ? '#ffffff' : 'var(--av-ink)' }}
                  >
                    {c}
                  </text>
                </g>
              );
            })}
            <g transform={`translate(${19 * 18.5 + 2} 0)`}>
              <rect width={30} height={36} fill="rgba(180,93,14,0.16)" stroke="var(--av-accent-secondary)" strokeWidth={1} />
              <text x={15} y={21} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 9.5, fill: 'var(--av-accent-secondary)' }}>
                \n
              </text>
            </g>
            <text x={seqW} y={48} textAnchor="end" className="av-svg-label" style={{ fontSize: 8.8, fill: 'var(--av-accent-primary)' }}>
              Position #{activePatch.llmPos} = 1 + {activePatch.outRow} × 20 + {activePatch.outCol}
            </text>
          </g>

          {/* Band 3: Remaining rows + End marker */}
          <g transform={`translate(${seqX} 138)`}>
            <rect width={seqW - 90} height={24} fill="var(--av-surface)" stroke="var(--av-border)" />
            <text x={(seqW - 90) / 2} y={15.5} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9 }}>
              {activePatch.outRow < 18
                ? `Rows ${activePatch.outRow + 1}–18 (${18 - activePatch.outRow} × 20 = ${(18 - activePatch.outRow) * 20} positions)`
                : 'Last row (Row 18) finishes at position 380'}
            </text>
            <rect x={seqW - 84} y={0} width={84} height={24} fill="rgba(180,93,14,0.14)" stroke="var(--av-accent-secondary)" strokeWidth={1} />
            <text x={seqW - 42} y={15.5} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 9, fill: 'var(--av-accent-secondary)' }}>
              381: &lt;|img_end|&gt;
            </text>
          </g>

          {/* Band 4: Text Prompt Tokens */}
          <g transform={`translate(${seqX} 182)`}>
            <text x={0} y={-5} className="av-svg-label-strong" style={{ fontSize: 9, fill: 'var(--av-accent-tertiary)' }}>
              Text Prompt Embeddings (positions 382–387, d = 5,120)
            </text>
            {LLM_TEXT_TOKENS.map((tok, i) => {
              const bw = (seqW - 10) / LLM_TEXT_TOKENS.length;
              return (
                <g key={i} transform={`translate(${i * (bw + 2)} 0)`}>
                  <rect width={bw} height={28} fill="rgba(62,107,150,0.12)" stroke="var(--av-accent-tertiary)" strokeWidth={0.95} />
                  <text x={bw / 2} y={13} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 9.5, fill: 'var(--av-accent-tertiary)' }}>
                    {tok.trim()}
                  </text>
                  <text x={bw / 2} y={24} textAnchor="middle" className="av-svg-label" style={{ fontSize: 8 }}>
                    #{382 + i}
                  </text>
                </g>
              );
            })}
          </g>
        </svg>
      </div>

      {/* Dynamic Resolution Planner */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Dynamic resolution budget (cap 1,024 image tokens)</span>
          <div className="gpt-token-strip" role="group" aria-label="Resolution presets">
            {RES_PRESETS.map((preset, i) => (
              <button
                key={preset.label}
                type="button"
                className={`gpt-tok-pill av-mono ${i === resIdx ? 'is-active' : ''}`}
                onClick={() => setResIdx(i)}
              >
                {preset.w}×{preset.h}
              </button>
            ))}
          </div>
        </div>
        <div className="vit-inline-kv av-mono">
          <span>
            Resized: <strong>{plan.width} × {plan.height}</strong>
          </span>
          <span>
            Patches: <strong>{plan.cols} × {plan.rows} = {plan.tokens.toLocaleString()}</strong>
          </span>
          <span>
            Visual tokens: <strong>{plan.outputCols} × {plan.outputRows} = {plan.visualTokens}</strong>
          </span>
          <span>
            LLM span: <strong style={{ color: 'var(--av-accent-primary)' }}>{plan.imageTokens} positions</strong>
          </span>
        </div>
      </div>

      {/* Bottom Output Vector */}
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Output token at LLM position #{activePatch.llmPos}</span>
        </div>
        <EllipsisVectorRow
          label={`LLM[#${activePatch.llmPos}]`}
          values={activePatch.projOut}
          totalDim={VIT_SPECS.llmFeatures}
          showHeaders
          accentLabel
        />
      </div>
    </div>
  );
};
