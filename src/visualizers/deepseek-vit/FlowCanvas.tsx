import React, { useEffect, useId, useLayoutEffect, useRef } from 'react';
import { FoldHorizontal } from 'lucide-react';
import { getDisplaySlots } from '../gpt2/AttentionVisualizers';
import { MacroBlockNode } from '../gpt2/ArchitectureZoom';
import { activationFill } from '../gpt2/VerticalBackbone';
import '../gpt2/flow.css';
import { VIT_BLOCK_ORDER, VitBlockId, vitBlockMeta } from './ArchitectureZoom';
import {
  LLM_TEXT_TOKENS,
  VIT_IMAGE,
  VIT_SPECS,
  VitForwardTrace,
  VitStageId,
} from './engine';

interface VitFlowProps {
  imageUrl: string;
  trace: VitForwardTrace;
  patchIdx: number;
  onSelectPatch: (index: number) => void;
}

const teal = 'var(--av-accent-primary)';
const amber = 'var(--av-accent-secondary)';
const slate = 'var(--av-accent-tertiary)';
const muted = 'var(--av-ink-muted)';
const matrixWidth = 248;

const RGB_COLORS = ['#c43b55', '#218358', '#2a75b8'] as const;

const OpenStageContext = React.createContext<(stage: VitStageId) => void>(() => {});

function Wire({ d, stroke }: { d: string; stroke?: string }) {
  return (
    <path
      d={d}
      className="flow-wire"
      style={stroke ? { stroke } : undefined}
      markerEnd="var(--flow-tip)"
    />
  );
}

function Link({
  from,
  to,
  label,
  sublabel,
  y = 0,
}: {
  from: number;
  to: number;
  label?: string;
  sublabel?: string;
  y?: number;
}) {
  return (
    <g>
      <Wire d={`M${from} ${y} H${to - 5}`} />
      {label && (
        <text x={(from + to) / 2} y={y - 12} textAnchor="middle" fill={muted} fontSize="12">
          {label}
        </text>
      )}
      {sublabel && (
        <text x={(from + to) / 2} y={y + 20} textAnchor="middle" fill={muted} fontSize="11">
          {sublabel}
        </text>
      )}
    </g>
  );
}

function Sum({ x }: { x: number }) {
  return (
    <g transform={`translate(${x} 0)`}>
      <circle r="16" fill="white" stroke={teal} strokeWidth="1.5" />
      <path d="M-7 0H7 M0 -7V7" stroke={teal} strokeWidth="1.6" />
    </g>
  );
}

function Title({
  x,
  y = -172,
  stage,
  name,
  width = matrixWidth,
}: {
  x: number;
  y?: number;
  stage?: VitStageId;
  name: string;
  width?: number;
}) {
  const openStage = React.useContext(OpenStageContext);
  return (
    <g transform={`translate(${x} ${y})`}>
      {stage ? (
        <foreignObject x={-10} y={5} width={width + 24} height={38}>
          <button type="button" className="flow-title" onClick={() => openStage(stage)}>
            {name}
          </button>
        </foreignObject>
      ) : (
        <text y={30} className="flow-title">
          {name}
        </text>
      )}
    </g>
  );
}

function selectable(label: string, active: boolean, select: () => void) {
  return {
    role: 'button',
    className: 'flow-choice',
    tabIndex: 0,
    'aria-label': label,
    'aria-pressed': active,
    onClick: select,
    onKeyDown: (e: React.KeyboardEvent) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        select();
      }
    },
  };
}

interface PatchMatrixProps extends Pick<VitFlowProps, 'trace' | 'patchIdx' | 'onSelectPatch'> {
  x: number;
  y?: number;
  name: string;
  shapeLabel: string;
  values: number[][];
  dim: number;
  stage?: VitStageId;
  title?: string;
  showRowTag?: boolean;
}

function PatchMatrix({
  x,
  y = 0,
  name,
  shapeLabel,
  values,
  dim,
  stage,
  title,
  trace,
  patchIdx,
  onSelectPatch,
  showRowTag = false,
}: PatchMatrixProps) {
  const slots = getDisplaySlots(values[0].length, dim);
  const cellWidth = 55;
  const cellX = (i: number) => i * 57 + (i === 3 ? 22 : 0);
  const rowH = 26;
  const top = (-values.length * rowH) / 2;

  return (
    <g transform={`translate(${x} ${y})`}>
      {stage && title && <Title x={0} stage={stage} name={title} />}
      <text y={top - 27} fontWeight="600">
        {name}
      </text>
      <text x={matrixWidth} y={top - 27} textAnchor="end" fill={muted}>
        {shapeLabel}
      </text>
      {slots.map(({ label }, i) => (
        <text
          key={label}
          x={cellX(i) + cellWidth / 2}
          y={top - 7}
          textAnchor="middle"
          fill={muted}
          fontSize="11"
        >
          {label}
        </text>
      ))}
      {values.map((row, r) => {
        const patch = trace.patches[r];
        const active = r === patchIdx;
        return (
          <g
            key={patch.spec.id}
            transform={`translate(0 ${top + rowH * r})`}
            {...selectable(`${name}, ${patch.spec.label} patch`, active, () => onSelectPatch(r))}
          >
            {showRowTag && (
              <text
                x={-8}
                y={16}
                textAnchor="end"
                fontSize="11"
                fontWeight={active ? '600' : '400'}
                fill={active ? teal : muted}
              >
                {patch.spec.label}
              </text>
            )}
            <rect width={matrixWidth} height={rowH - 2} fill="white" />
            {slots.map(({ vecIdx }, i) => {
              const val = row[vecIdx];
              const isExactZero = Math.abs(val) < 1e-6;
              const { color, opacity } = activationFill(val);
              return (
                <g key={vecIdx} transform={`translate(${cellX(i)} 0)`}>
                  <rect
                    width={cellWidth}
                    height={rowH - 2}
                    fill={isExactZero ? '#f2f4f6' : color}
                    fillOpacity={isExactZero ? 1 : opacity * 0.76}
                  />
                  <text
                    textAnchor="middle"
                    x={cellWidth / 2}
                    y={16}
                    fill={isExactZero ? '#8b949e' : 'currentColor'}
                  >
                    {isExactZero ? '0.00' : (val >= 0 ? '+' : '') + val.toFixed(2)}
                  </text>
                </g>
              );
            })}
            <text x={181} y={15} textAnchor="middle" fill={muted}>
              …
            </text>
            <rect
              className="flow-outline"
              width={matrixWidth}
              height={rowH - 2}
              fill="none"
              stroke={active ? teal : 'transparent'}
              strokeWidth={1.5}
            />
          </g>
        );
      })}
    </g>
  );
}

/* ==================== Block 1: Patch & Embed ==================== */
function PatchEmbedFlow({ imageUrl, trace, patchIdx, onSelectPatch }: VitFlowProps) {
  const active = trace.patches[patchIdx];
  const imgX = 36;
  const imgSize = 152;
  const imgY = -imgSize / 2;

  const gridX = 626;
  const gridSize = 152;
  const gridY = -gridSize / 2;
  const gridSteps = 11; // schematic 11x11 lines over 55x55 grid (every 5 patches)

  const flatRows = trace.patches.map((p) => p.flat588);
  const embRows = trace.patches.map((p) => p.patchEmb);

  return (
    <g>
      {/* 1. RGB Image */}
      <Title x={imgX} stage="rgb" name="RGB image" width={160} />
      <text x={imgX} y={imgY - 12} fontWeight="600">
        Input RGB
      </text>
      <text x={imgX + imgSize} y={imgY - 12} textAnchor="end" fill={muted}>
        {VIT_IMAGE.width}×{VIT_IMAGE.height}×3
      </text>
      <image
        href={imageUrl}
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
        fill="none"
        stroke="var(--av-border-strong)"
        strokeWidth={1.15}
      />
      {/* Clickable landmark markers directly on the photograph */}
      {trace.patches.map((p, i) => {
        const cx = imgX + ((p.spec.col + 0.5) / VIT_IMAGE.cols) * imgSize;
        const cy = imgY + ((p.spec.row + 0.5) / VIT_IMAGE.rows) * imgSize;
        const isAct = i === patchIdx;
        return (
          <g
            key={p.spec.id}
            {...selectable(`Select ${p.spec.label} patch`, isAct, () => onSelectPatch(i))}
          >
            <circle
              cx={cx}
              cy={cy}
              r={isAct ? 6 : 4}
              fill={isAct ? teal : 'rgba(255,255,255,0.88)'}
              stroke={isAct ? '#ffffff' : 'var(--av-ink)'}
              strokeWidth={isAct ? 1.8 : 1.1}
            />
          </g>
        );
      })}
      {/* Active pixel RGB bar underneath */}
      <text x={imgX} y={imgY + imgSize + 20} fontSize="11.5" fill={muted}>
        {active.spec.label}: (
        <tspan fill={RGB_COLORS[0]} fontWeight="600">
          {active.rgb[0]}
        </tspan>
        ,{' '}
        <tspan fill={RGB_COLORS[1]} fontWeight="600">
          {active.rgb[1]}
        </tspan>
        ,{' '}
        <tspan fill={RGB_COLORS[2]} fontWeight="600">
          {active.rgb[2]}
        </tspan>
        )
      </text>

      {/* Wire -> Normalization */}
      <Link from={imgX + imgSize} to={278} label="Norm" sublabel="[-1, 1]" />

      {/* 2. Normalization */}
      <g transform="translate(278 0)">
        <Title x={0} stage="normalize" name="Normalization" width={250} />
        <text y={-92} fontWeight="600">
          Sampled pixels
        </text>
        <text x={252} y={-92} textAnchor="end" fill={muted}>
          (x/255−0.5)/0.5
        </text>
        <text x={56} y={-72} fill={muted} fontSize="11">
          RGB
        </text>
        <text x={115} y={-72} textAnchor="middle" fill={RGB_COLORS[0]} fontSize="11">
          R′
        </text>
        <text x={171} y={-72} textAnchor="middle" fill={RGB_COLORS[1]} fontSize="11">
          G′
        </text>
        <text x={227} y={-72} textAnchor="middle" fill={RGB_COLORS[2]} fontSize="11">
          B′
        </text>
        {trace.patches.map((p, i) => {
          const isAct = i === patchIdx;
          return (
            <g
              key={p.spec.id}
              transform={`translate(0 ${-65 + i * 26})`}
              {...selectable(`Normalized pixel ${p.spec.label}`, isAct, () => onSelectPatch(i))}
            >
              <rect width={252} height={24} fill="white" />
              <rect
                width={252}
                height={24}
                fill={p.spec.accent}
                fillOpacity={isAct ? 0.11 : 0.035}
                stroke={isAct ? teal : 'transparent'}
                strokeWidth={1.4}
                className="flow-outline"
              />
              <text x={6} y={16} fontWeight="600" fill={isAct ? teal : 'var(--av-ink)'} fontSize="12">
                {p.spec.label}
              </text>
              <rect
                x={58}
                y={5}
                width={14}
                height={14}
                fill={`rgb(${p.rgb[0]},${p.rgb[1]},${p.rgb[2]})`}
                stroke="rgba(17,19,21,0.28)"
                strokeWidth={0.8}
              />
              {p.normRgb.map((nv, ch) => (
                <text
                  key={ch}
                  x={115 + ch * 56}
                  y={16}
                  textAnchor="middle"
                  fontSize="11.5"
                  fill={RGB_COLORS[ch]}
                  fontWeight={isAct ? '600' : '400'}
                >
                  {(nv >= 0 ? '+' : '') + nv.toFixed(2)}
                </text>
              ))}
            </g>
          );
        })}
        <text x={0} y={81} fill={muted} fontSize="11">
          0~255 mapped symmetrically to −1~1
        </text>
      </g>

      {/* Wire -> Patchify */}
      <Link from={530} to={gridX} label="14×14 px" />

      {/* 3. Patchify (55 x 55 grid) */}
      <Title x={gridX} stage="patchify" name="Patchify" width={160} />
      <text x={gridX} y={gridY - 12} fontWeight="600">
        Patch grid
      </text>
      <text x={gridX + gridSize} y={gridY - 12} textAnchor="end" fill={muted}>
        55×55
      </text>
      <image
        href={imageUrl}
        x={gridX}
        y={gridY}
        width={gridSize}
        height={gridSize}
        preserveAspectRatio="xMidYMid slice"
        opacity={0.82}
      />
      {/* Crisp grid mesh */}
      {Array.from({ length: gridSteps - 1 }, (_, i) => {
        const off = ((i + 1) / gridSteps) * gridSize;
        return (
          <g key={i} pointerEvents="none">
            <line x1={gridX + off} y1={gridY} x2={gridX + off} y2={gridY + gridSize} stroke="rgba(255,255,255,0.68)" strokeWidth={0.7} />
            <line x1={gridX} y1={gridY + off} x2={gridX + gridSize} y2={gridY + off} stroke="rgba(255,255,255,0.68)" strokeWidth={0.7} />
          </g>
        );
      })}
      <rect
        x={gridX}
        y={gridY}
        width={gridSize}
        height={gridSize}
        fill="none"
        stroke="var(--av-border-strong)"
        strokeWidth={1.15}
      />
      {/* Highlight active patch cell */}
      {(() => {
        const cellSz = Math.max(7, gridSize / VIT_IMAGE.cols);
        const px = gridX + (active.spec.col / VIT_IMAGE.cols) * gridSize;
        const py = gridY + (active.spec.row / VIT_IMAGE.rows) * gridSize;
        return (
          <rect
            x={Math.min(gridX + gridSize - cellSz, px)}
            y={Math.min(gridY + gridSize - cellSz, py)}
            width={cellSz}
            height={cellSz}
            fill="rgba(15, 114, 138, 0.3)"
            stroke="#ffffff"
            strokeWidth={1.6}
          />
        );
      })()}
      <text x={gridX} y={gridY + gridSize + 20} fontSize="11.5" fill={muted}>
        ({active.spec.row}, {active.spec.col}) #{active.tokenIdx} / {VIT_IMAGE.tokens}
      </text>

      {/* Wire -> Flatten I */}
      <Link from={gridX + gridSize} to={876} label="Flatten I" sublabel="3×14²" />

      {/* 4. Flatten Patch -> 55 x 55 x 588 */}
      <PatchMatrix
        x={876}
        stage="flatten_patch"
        title="Flatten patch"
        name="Patch vectors x"
        shapeLabel="55 × 55 × 588"
        values={flatRows}
        dim={VIT_SPECS.patchValues}
        trace={trace}
        patchIdx={patchIdx}
        onSelectPatch={onSelectPatch}
      />

      {/* Wire -> Patch Embedding */}
      <Link from={1124} to={1224} label="× Wₑ + b" sublabel="588→1024" />

      {/* 5. Patch Embedding -> 55 x 55 x 1024 */}
      <PatchMatrix
        x={1224}
        stage="patch_embed"
        title="Patch embedding"
        name="Patch embeddings h₀"
        shapeLabel="55 × 55 × 1,024"
        values={embRows}
        dim={VIT_SPECS.features}
        trace={trace}
        patchIdx={patchIdx}
        onSelectPatch={onSelectPatch}
      />
    </g>
  );
}

/* ==================== Block 2: ViT Encoder (×32 + 2D-RoPE) ==================== */
function VitEncoderFlow({ trace, patchIdx, onSelectPatch }: VitFlowProps) {
  const embRows = trace.patches.map((p) => p.patchEmb);
  const vitRows = trace.patches.map((p) => p.vitOut);
  const active = trace.patches[patchIdx];
  const cell = 18;

  return (
    <g>
      {/* Wire: h0 -> Flatten II */}
      <Link from={1472} to={1568} label="Flatten II" sublabel="55×55→3,025" />

      {/* 6. Flatten II (Grid -> 1D Token Sequence carrying 2D coords) */}
      <g transform="translate(1568 0)">
        <Title x={0} stage="flatten_grid" name="Flatten grid" width={250} />
        <text y={-92} fontWeight="600">
          Token sequence
        </text>
        <text x={248} y={-92} textAnchor="end" fill={muted}>
          3,025 × 1,024
        </text>
        <text x={8} y={-72} fill={muted} fontSize="11">
          2D (r, c)
        </text>
        <text x={78} y={-72} fill={muted} fontSize="11">
          Index t
        </text>
        <text x={144} y={-72} fill={muted} fontSize="11">
          Patch
        </text>
        <text x={244} y={-72} textAnchor="end" fill={muted} fontSize="11">
          d=1,024
        </text>
        {trace.patches.map((p, i) => {
          const isAct = i === patchIdx;
          return (
            <g
              key={p.spec.id}
              transform={`translate(0 ${-65 + i * 26})`}
              {...selectable(`Token #${p.tokenIdx} (${p.spec.label})`, isAct, () => onSelectPatch(i))}
            >
              <rect width={248} height={24} fill="white" />
              <rect
                width={248}
                height={24}
                fill={p.spec.accent}
                fillOpacity={isAct ? 0.12 : 0.04}
                stroke={isAct ? teal : 'transparent'}
                strokeWidth={1.4}
                className="flow-outline"
              />
              <text x={8} y={16} fontSize="11.5" fill={muted}>
                ({p.spec.row},{p.spec.col})
              </text>
              <text x={78} y={16} fontSize="11.5" fontWeight="600" fill={isAct ? teal : 'var(--av-ink)'}>
                #{p.tokenIdx}
              </text>
              <text x={144} y={16} fontSize="11.5" fill={p.spec.accent} fontWeight="600">
                {p.spec.label}
              </text>
              {/* Compact 4-bar signature */}
              {[0, 1, 2, 7].map((d, bi) => {
                const { color, opacity } = activationFill(embRows[i][d]);
                return (
                  <rect
                    key={d}
                    x={198 + bi * 11}
                    y={5}
                    width={9}
                    height={14}
                    fill={color}
                    fillOpacity={opacity * 0.8}
                  />
                );
              })}
            </g>
          );
        })}
        <text x={0} y={81} fill={muted} fontSize="11">
          2D-RoPE in attention (no additive pos embed)
        </text>
      </g>

      {/* 7. ViT Encoder Residual Branch (×32 layers) */}
      <g className="residual-branch">
        {/* Straight bold residual stream along y=0 */}
        <path className="flow-wire residual-stream" d="M1816 0 H2322" markerEnd="var(--flow-tip-ink)" />
        <text x={2084} y={24} textAnchor="middle" fill={muted}>
          Residual stream (×{VIT_SPECS.vitLayers} layers)
        </text>
        <circle cx={1862} cy={0} r={3.5} fill="currentColor" />

        {/* Overhead ×32 repeat loop arc (just like GPT-2's Transformer block ×12!) */}
        <circle cx={2378} cy={0} r={3} fill="#697681" />
        <path className="flow-wire" d="M2378 0 V-312 H2222" />
        <text x={2106} y={-307} textAnchor="middle" fill={muted} fontSize={14} fontWeight={600}>
          ViT Transformer block × {VIT_SPECS.vitLayers}
        </text>
        <Wire d="M1990 -312 H1842 V-4" />

        {/* Branch up to 2D-RoPE Attention + MLP at y=-168 */}
        <Wire d="M1862 0 V-168 H1918" />

        {/* 2D-RoPE Bidirectional Self-Attention card */}
        <g transform="translate(1922 -248)">
          <rect
            width={176}
            height={160}
            fill="white"
            stroke="var(--av-accent-primary)"
            strokeWidth={1.2}
          />
          <text x={12} y={22} fontWeight="600" fontSize="12" fill={teal}>
            2D-RoPE Attention
          </text>
          <text x={12} y={38} fontSize="10.5" fill={muted}>
            Q/K rotated by (r, c)
          </text>
          {/* 5x5 Bidirectional Attention Heatmap */}
          <g transform="translate(42 50)">
            {trace.attnWeights.map((row, r) =>
              row.map((w, c) => (
                <rect
                  key={`${r}-${c}`}
                  x={c * cell}
                  y={r * cell}
                  width={cell - 2}
                  height={cell - 2}
                  fill={r === patchIdx ? teal : 'var(--av-ink)'}
                  fillOpacity={Math.max(0.08, Math.min(0.95, w * 2.1))}
                  style={{ cursor: 'pointer' }}
                  onClick={() => onSelectPatch(r)}
                />
              ))
            )}
            <rect
              x={-1}
              y={patchIdx * cell - 1}
              width={5 * cell}
              height={cell}
              fill="none"
              stroke={teal}
              strokeWidth={1.3}
              pointerEvents="none"
            />
          </g>
          <text x={88} y={151} textAnchor="middle" fontSize="10" fill={muted}>
            Full bidirectional (no mask)
          </text>
        </g>

        {/* Wire -> MLP sub-block */}
        <Wire d="M2098 -168 H2150" />

        {/* ViT FFN / MLP box */}
        <g transform="translate(2154 -216)">
          <rect
            width={126}
            height={96}
            fill="rgba(62, 107, 150, 0.06)"
            stroke={slate}
            strokeWidth={1.2}
          />
          <text x={63} y={34} textAnchor="middle" fontWeight="600" fontSize="12.5" fill={slate}>
            LN + MLP
          </text>
          <text x={63} y={54} textAnchor="middle" fontSize="11" fill={muted}>
            1,024 → 4,096
          </text>
          <text x={63} y={71} textAnchor="middle" fontSize="11" fill={muted}>
            → 1,024
          </text>
        </g>

        {/* Return wire down to Residual Sum (+) */}
        <Wire d="M2280 -168 H2342 V-20" />
        <Sum x={2342} />
        <Link from={2358} to={2416} />
      </g>

      {/* Output of ViT x32: Visual Representations V (3,025 x 1,024) */}
      <PatchMatrix
        x={2416}
        stage="vit_layers"
        title="ViT layers (×32)"
        name={`Visual repr. V (L${VIT_SPECS.vitLayers})`}
        shapeLabel="3,025 × 1,024"
        values={vitRows}
        dim={VIT_SPECS.features}
        trace={trace}
        patchIdx={patchIdx}
        onSelectPatch={onSelectPatch}
      />

      {/* Subtle 2D-RoPE angle note below active output */}
      <text x={2416} y={92} fontSize="11" fill={teal}>
        {active.spec.label}: θ_r = {active.ropeAngleY.toFixed(2)} rad, θ_c = {active.ropeAngleX.toFixed(2)} rad
      </text>
    </g>
  );
}

/* ==================== Block 3: Merge & Project (Unshuffle + Projector) ==================== */
function SpatialProjFlow({ trace, patchIdx, onSelectPatch }: VitFlowProps) {
  const active = trace.patches[patchIdx];
  const unshuffleRows = trace.patches.map((p) => p.unshuffleVec);
  const hiddenRows = trace.patches.map((p) => p.projHiddenAct);
  const projRows = trace.patches.map((p) => p.projOut);

  return (
    <g>
      {/* Wire: V -> Pixel Unshuffle */}
      <Link from={2664} to={2786} label="Pad 57×57" sublabel="3×3 fold" />

      {/* 8. Pixel Unshuffle (361 x 9,216) */}
      <PatchMatrix
        x={2786}
        stage="unshuffle"
        title="Pixel unshuffle"
        name="Merged U (3×3)"
        shapeLabel="361 × 9,216"
        values={unshuffleRows}
        dim={VIT_SPECS.mergedFeatures}
        trace={trace}
        patchIdx={patchIdx}
        onSelectPatch={onSelectPatch}
      />

      {/* Compact 3x3 neighborhood preview pill below Unshuffle matrix */}
      <g transform="translate(2786 96)">
        <text y={11} fontSize="11" fill={muted}>
          Group ({active.outRow},{active.outCol}):
        </text>
        <g transform="translate(92 -2)">
          {active.neighborhood.map((nb) => (
            <rect
              key={nb.spatial}
              x={nb.localCol * 10}
              y={nb.localRow * 10}
              width={8.5}
              height={8.5}
              fill={
                nb.padded
                  ? '#e6eaee'
                  : nb.isFocus
                    ? teal
                    : `rgb(${nb.meanRgb[0]},${nb.meanRgb[1]},${nb.meanRgb[2]})`
              }
              stroke={nb.padded ? '#b4bcc4' : nb.isFocus ? 'var(--av-ink)' : 'rgba(17,19,21,0.22)'}
              strokeWidth={nb.isFocus ? 1.1 : 0.6}
            />
          ))}
        </g>
        <text x={130} y={11} fontSize="11" fill={active.neighborhood.some((n) => n.padded) ? amber : muted}>
          {active.neighborhood.filter((n) => n.padded).length > 0
            ? `${active.neighborhood.filter((n) => n.padded).length} zero-padded`
            : '9 real patches'}
        </text>
      </g>

      {/* Wire: Unshuffle -> MLP Hidden (Linear 1 + GELU) */}
      <Link from={3034} to={3134} label="× W₁ + GELU" sublabel="9216→5120" />

      {/* 9a. Projector Hidden (Linear 1 + GELU) */}
      <PatchMatrix
        x={3134}
        stage="projector"
        title="Projector MLP"
        name="GELU(U W₁ + b₁)"
        shapeLabel="361 × 5,120"
        values={hiddenRows}
        dim={VIT_SPECS.llmFeatures}
        trace={trace}
        patchIdx={patchIdx}
        onSelectPatch={onSelectPatch}
      />

      {/* Wire: Hidden -> Linear 2 -> Projected Visual Tokens */}
      <Link from={3382} to={3482} label="× W₂ + b₂" sublabel="5120→5120" />

      {/* 9b. Final Projected Visual Tokens P (361 x 5,120) */}
      <PatchMatrix
        x={3482}
        name="Visual tokens P"
        shapeLabel="361 × 5,120"
        values={projRows}
        dim={VIT_SPECS.llmFeatures}
        trace={trace}
        patchIdx={patchIdx}
        onSelectPatch={onSelectPatch}
      />
    </g>
  );
}

/* ==================== Block 4: LLM Input (382 Image + Text Tokens) ==================== */
function LlmHandoverFlow({ trace, patchIdx, onSelectPatch }: VitFlowProps) {
  const active = trace.patches[patchIdx];
  const baseX = 3856;

  // Compact visual ribbon of the 19 rows + markers + text
  const tapeW = 330;
  const rowPreview = [
    { label: 'Pos 0', badge: '<|img_start|>', kind: 'marker' as const, detail: 'Boundary start' },
    {
      label: `Row ${active.outRow}`,
      badge: `19 visual + \\n`,
      kind: 'visual' as const,
      detail: `${active.spec.label} @ pos ${active.llmPos}`,
    },
    { label: 'Rows 0..18', badge: '361 vis + 19 \\n', kind: 'summary' as const, detail: '19 × (19 + 1) = 380' },
    { label: 'Pos 381', badge: '<|img_end|>', kind: 'marker' as const, detail: 'Boundary end' },
    { label: 'Pos 382–387', badge: LLM_TEXT_TOKENS.join(''), kind: 'text' as const, detail: '6 text tokens' },
  ];

  return (
    <g>
      {/* Wire: P -> Sequence Assembly */}
      <Link from={3730} to={baseX} label="+ markers" sublabel="19 rows + text" />

      {/* 10. Enter LLM Sequence */}
      <g transform={`translate(${baseX} 0)`}>
        <Title x={0} stage="llm_input" name="Enter LLM" width={260} />
        <text y={-92} fontWeight="600">
          Multimodal sequence
        </text>
        <text x={tapeW} y={-92} textAnchor="end" fill={muted}>
          388 × 5,120
        </text>

        {rowPreview.map((item, i) => {
          const y = -68 + i * 28;
          const fill =
            item.kind === 'marker'
              ? 'rgba(180, 93, 14, 0.11)'
              : item.kind === 'visual'
                ? 'rgba(15, 114, 138, 0.13)'
                : item.kind === 'text'
                  ? 'rgba(62, 107, 150, 0.12)'
                  : '#f5f7f9';
          const stroke =
            item.kind === 'marker'
              ? amber
              : item.kind === 'visual'
                ? teal
                : item.kind === 'text'
                  ? slate
                  : 'rgba(17,19,21,0.16)';
          return (
            <g key={item.label} transform={`translate(0 ${y})`}>
              <rect width={tapeW} height={24} fill={fill} stroke={stroke} strokeWidth={item.kind === 'visual' ? 1.3 : 0.85} />
              <text x={8} y={16} fontSize="11" fill={muted}>
                {item.label}
              </text>
              <text
                x={92}
                y={16}
                fontSize="11.5"
                fontWeight="600"
                fill={
                  item.kind === 'marker'
                    ? amber
                    : item.kind === 'visual'
                      ? teal
                      : item.kind === 'text'
                        ? slate
                        : 'var(--av-ink)'
                }
              >
                {item.badge}
              </text>
              <text x={tapeW - 8} y={16} textAnchor="end" fontSize="10.5" fill={muted}>
                {item.detail}
              </text>
            </g>
          );
        })}

        {/* Quick tracked landmark pills below */}
        <g transform="translate(0 82)">
          {trace.patches.map((p, i) => {
            const isAct = i === patchIdx;
            return (
              <g
                key={p.spec.id}
                transform={`translate(${i * 66} 0)`}
                {...selectable(`Inspect ${p.spec.label} at LLM pos ${p.llmPos}`, isAct, () => onSelectPatch(i))}
              >
                <rect
                  width={62}
                  height={22}
                  fill={isAct ? teal : '#f4f6f8'}
                  stroke={isAct ? teal : 'rgba(17,19,21,0.15)'}
                  strokeWidth={0.9}
                />
                <text
                  x={31}
                  y={14.5}
                  textAnchor="middle"
                  fontSize="10.5"
                  fontWeight={isAct ? '600' : '400'}
                  fill={isAct ? '#ffffff' : 'var(--av-ink-muted)'}
                >
                  #{p.llmPos}
                </text>
              </g>
            );
          })}
        </g>
      </g>

      {/* Wire -> LLM Receiver */}
      <Link from={baseX + tapeW} to={4260} />

      {/* DeepSeek LLM Backbone Node */}
      <g transform="translate(4260 -68)">
        <rect
          width={142}
          height={136}
          fill="rgba(15, 114, 138, 0.08)"
          stroke={teal}
          strokeWidth={1.5}
        />
        <text x={71} y={48} textAnchor="middle" fontSize="16" fontWeight="600" fill="var(--av-ink)">
          DeepSeek
        </text>
        <text x={71} y={70} textAnchor="middle" fontSize="16" fontWeight="600" fill={teal}>
          LLM
        </text>
        <text x={71} y={96} textAnchor="middle" fontSize="11.5" fill={muted}>
          382 img + 6 text
        </text>
        <text x={71} y={114} textAnchor="middle" fontSize="11" fill={muted}>
          d = 5,120
        </text>
      </g>
    </g>
  );
}

/* ==================== Unified Full Flow & Block Cropping ==================== */

function FullFlow(props: VitFlowProps) {
  return (
    <>
      <PatchEmbedFlow {...props} />
      <VitEncoderFlow {...props} />
      <SpatialProjFlow {...props} />
      <LlmHandoverFlow {...props} />
    </>
  );
}

const blockBounds: Record<VitBlockId, [number, number]> = {
  patch_embed: [0, 1496],
  vit_encoder: [1206, 2684],
  spatial_proj: [2398, 3750],
  llm_handover: [3464, 4424],
};

const flowLayout: Record<VitBlockId | 'full', { height: number; spine: number }> = {
  patch_embed: { height: 500, spine: 280 },
  vit_encoder: { height: 610, spine: 448 },
  spatial_proj: { height: 500, spine: 280 },
  llm_handover: { height: 500, spine: 280 },
  full: { height: 680, spine: 470 },
};

function BlockFlow({ block, ...props }: VitFlowProps & { block: VitBlockId }) {
  const { trace, patchIdx, onSelectPatch } = props;
  switch (block) {
    case 'patch_embed':
      return <PatchEmbedFlow {...props} />;
    case 'vit_encoder':
      return (
        <>
          <PatchMatrix
            x={1224}
            name="Patch embeddings h₀"
            shapeLabel="55 × 55 × 1,024"
            values={trace.patches.map((p) => p.patchEmb)}
            dim={VIT_SPECS.features}
            trace={trace}
            patchIdx={patchIdx}
            onSelectPatch={onSelectPatch}
          />
          <VitEncoderFlow {...props} />
        </>
      );
    case 'spatial_proj':
      return (
        <>
          <PatchMatrix
            x={2416}
            name={`Visual repr. V (L${VIT_SPECS.vitLayers})`}
            shapeLabel="3,025 × 1,024"
            values={trace.patches.map((p) => p.vitOut)}
            dim={VIT_SPECS.features}
            trace={trace}
            patchIdx={patchIdx}
            onSelectPatch={onSelectPatch}
          />
          <SpatialProjFlow {...props} />
        </>
      );
    case 'llm_handover':
      return (
        <>
          <PatchMatrix
            x={3482}
            name="Visual tokens P"
            shapeLabel="361 × 5,120"
            values={trace.patches.map((p) => p.projOut)}
            dim={VIT_SPECS.llmFeatures}
            trace={trace}
            patchIdx={patchIdx}
            onSelectPatch={onSelectPatch}
          />
          <LlmHandoverFlow {...props} />
        </>
      );
  }
}

function Diagram({ block, ...props }: VitFlowProps & { block?: VitBlockId }) {
  const id = useId().replace(/:/g, '');
  const [left, right] = block ? blockBounds[block] : [0, 4436];
  const { height, spine } = flowLayout[block ?? 'full'];
  const inset = block ? 20 : 0;

  return (
    <svg
      viewBox={`${left - inset} 0 ${right - left + 2 * inset} ${height}`}
      className="flow-diagram"
      aria-label={block ? vitBlockMeta(block).label : 'DeepSeek ViT forward pass'}
      style={
        {
          '--flow-tip': `url(#vit-tip-${id})`,
          '--flow-tip-ink': `url(#vit-tip-ink-${id})`,
        } as React.CSSProperties
      }
    >
      <defs>
        <marker id={`vit-tip-${id}`} viewBox="0 0 8 8" refX={7} refY={4} markerWidth={6} markerHeight={6} orient="auto">
          <path d="M0 0L8 4L0 8Z" fill="#697681" />
        </marker>
        <marker id={`vit-tip-ink-${id}`} viewBox="0 0 8 8" refX={7} refY={4} markerWidth={6} markerHeight={6} orient="auto">
          <path d="M0 0L8 4L0 8Z" fill="var(--av-ink)" />
        </marker>
      </defs>
      <g transform={`translate(0 ${spine})`}>
        {block ? <BlockFlow block={block} {...props} /> : <FullFlow {...props} />}
      </g>
    </svg>
  );
}

/* ==================== Inline Architecture (Expanded Lens + Compact Neighbors) ==================== */

interface VitFlowCanvasProps extends VitFlowProps {
  block?: VitBlockId;
  hidden: boolean;
  onOpenStage: (stage: VitStageId) => void;
}

interface VitInlineProps extends VitFlowCanvasProps {
  expandedBlock: VitBlockId;
  onExpand: (block: VitBlockId) => void;
  onCollapse: () => void;
}

function CompactBlock({
  block,
  expandedBlock,
  onExpand,
  imageUrl,
}: Pick<VitInlineProps, 'expandedBlock' | 'onExpand' | 'imageUrl'> & { block: VitBlockId }) {
  const meta = vitBlockMeta(block);
  const isVitBranch = block === 'vit_encoder';
  const isEnd = block === 'patch_embed' || block === 'llm_handover';
  const index = VIT_BLOCK_ORDER.indexOf(meta);
  const before = VIT_BLOCK_ORDER[index + 1]?.id === expandedBlock;
  const after = VIT_BLOCK_ORDER[index - 1]?.id === expandedBlock;

  const width = isVitBranch ? 208 : isEnd ? 282 : 196;
  const start = after ? -44 : 0;
  const end = before ? width + 44 : width;
  const baseWidth = isEnd ? 'var(--end-width)' : 'var(--branch-width)';

  return (
    <svg
      className={isEnd ? 'compact-end' : 'compact-branch'}
      style={{ width: `calc(${baseWidth} * ${end - start} / ${width})` }}
      viewBox={`${start} -150 ${end - start} 300`}
    >
      {isVitBranch ? (
        <>
          <path d={`M${start} 0 H12`} className="flow-wire" />
          <path d={`M12 0 H172 M196 0 H${end}`} className="flow-wire residual-stream" />
          <circle cx="12" cy="0" r="3" fill="currentColor" />
          <path d="M12 0 V-94 H184 V-14" fill="none" stroke={teal} strokeWidth="1.5" />
          <path d="M180 -21 L184 -13 L188 -21" fill={teal} />
          <rect x="172" y="-12" width="24" height="24" fill="white" stroke="currentColor" />
          <path d="M178 0 H190 M184 -6 V6" stroke="currentColor" />
        </>
      ) : block === 'patch_embed' ? (
        <>
          <image
            href={imageUrl}
            x={16}
            y={-30}
            width={60}
            height={60}
            preserveAspectRatio="xMidYMid slice"
          />
          <rect x={16} y={-30} width={60} height={60} fill="none" stroke="var(--av-border-strong)" />
          <text x={46} y={46} textAnchor="middle" fontSize="11" fill={muted}>
            770×770
          </text>
          <path d={`M76 0 H${end}`} className="flow-wire" />
          <path d="M112 -4 L120 0 L112 4" fill={muted} />
        </>
      ) : block === 'spatial_proj' ? (
        <>
          <path d={`M${start} 0 H${end}`} className="flow-wire" />
          <path d="M14 -4 L22 0 L14 4" fill={muted} />
        </>
      ) : (
        <>
          <path d={`M${start} 0 H198`} className="flow-wire" />
          <path d="M16 -4 L24 0 L16 4" fill={muted} />
          <path d="M190 -4 L198 0 L190 4" fill={muted} />
          <text x="240" y="-4" textAnchor="middle" fill={teal} fontSize="15" fontWeight="600">
            382 + 6
          </text>
          <text x="240" y="14" textAnchor="middle" fill={muted} fontSize="11.5">
            LLM tokens
          </text>
        </>
      )}
      {before && (
        <path
          d={`M${end - 9} -5 L${end} 0 L${end - 9} 5Z`}
          fill={isVitBranch ? 'var(--av-ink)' : muted}
        />
      )}
      <MacroBlockNode
        x={isVitBranch ? 27 : block === 'patch_embed' ? 122 : block === 'spatial_proj' ? 24 : 25}
        y={isVitBranch ? -126 : -32}
        w={146}
        h={64}
        label={meta.label}
        accent={meta.accent}
        onClick={() => onExpand(block)}
      />
    </svg>
  );
}

export function VitInlineArchitecture({
  expandedBlock,
  onExpand,
  onCollapse,
  ...props
}: VitInlineProps) {
  const rootRef = useRef<HTMLDivElement>(null);
  const { spine, height } = flowLayout[expandedBlock];

  useLayoutEffect(() => {
    const root = rootRef.current;
    if (props.hidden || !root) return;
    const canvas = root.querySelector<HTMLElement>('.expanded-block .flow-canvas');
    const svg = canvas?.querySelector<SVGSVGElement>('.flow-diagram');
    if (!canvas || !svg) return;

    const alignStream = () => {
      const iaRect = root.getBoundingClientRect();
      const svgRect = svg.getBoundingClientRect();
      if (!iaRect.height || !svgRect.height) return;
      const styles = getComputedStyle(root);
      const padTop = parseFloat(styles.paddingTop) || 0;
      const padBottom = parseFloat(styles.paddingBottom) || 0;
      const centerY = iaRect.top + padTop + (iaRect.height - padTop - padBottom) / 2;
      const streamY = svgRect.top + svgRect.height * (spine / height);
      root.style.setProperty('--stream-shift', `${streamY - centerY}px`);
    };

    const observer = new ResizeObserver(alignStream);
    observer.observe(root);
    observer.observe(canvas);
    observer.observe(svg);
    alignStream();
    return () => observer.disconnect();
  }, [expandedBlock, props.hidden, spine, height]);

  const renderBlock = (block: VitBlockId) =>
    block === expandedBlock ? (
      <div className="expanded-block" key={block}>
        <button
          className="canvas-crumb fold-block"
          type="button"
          onClick={onCollapse}
          aria-label={`Collapse ${vitBlockMeta(block).label}`}
        >
          <FoldHorizontal size={16} strokeWidth={1.75} /> {vitBlockMeta(block).label}
        </button>
        <VitFlowCanvas {...props} block={block} />
      </div>
    ) : (
      <React.Fragment key={block}>
        <CompactBlock
          block={block}
          expandedBlock={expandedBlock}
          onExpand={onExpand}
          imageUrl={props.imageUrl}
        />
        <button type="button" className="compact-label" onClick={() => onExpand(block)}>
          {vitBlockMeta(block).label}
        </button>
      </React.Fragment>
    );

  return (
    <div
      ref={rootRef}
      className="inline-architecture"
      style={{ '--stream-shift-fallback': `${(spine / height - 0.5) * 100}%` } as React.CSSProperties}
      hidden={props.hidden}
      onClick={(e) => {
        if (
          e.target instanceof Element &&
          !e.target.closest('.expanded-block, button, [role="button"]')
        ) {
          onCollapse();
        }
      }}
    >
      {VIT_BLOCK_ORDER.map(({ id }) => renderBlock(id))}
    </div>
  );
}

export function VitFlowCanvas({ hidden, onOpenStage, block, ...props }: VitFlowCanvasProps) {
  const viewport = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; moved: boolean } | null>(null);

  useLayoutEffect(() => {
    const el = viewport.current;
    if (!block || hidden || !el) return;
    const updateEdges = () => {
      el.classList.toggle('can-pan-left', el.scrollLeft > 1);
      el.classList.toggle('can-pan-right', el.scrollLeft + el.clientWidth < el.scrollWidth - 1);
    };
    const observer = new ResizeObserver(updateEdges);
    observer.observe(el);
    const svg = el.querySelector('.flow-diagram');
    if (svg) observer.observe(svg);
    el.addEventListener('scroll', updateEdges);
    updateEdges();
    return () => {
      observer.disconnect();
      el.removeEventListener('scroll', updateEdges);
    };
  }, [hidden, block]);

  useEffect(() => {
    if (!hidden) viewport.current?.focus({ preventScroll: true });
  }, [hidden]);

  return (
    <div
      ref={viewport}
      className="flow-canvas"
      tabIndex={0}
      aria-label="DeepSeek ViT data flow. Drag, scroll or use arrow keys."
      hidden={hidden}
      onPointerDown={(e) => {
        if (e.button !== 0 || !e.isPrimary || e.pointerType === 'touch') return;
        drag.current = { x: e.clientX, moved: false };
      }}
      onPointerMove={(e) => {
        const d = drag.current;
        if (!d || !(e.buttons & 1) || !e.isPrimary) return;
        const dx = d.x - e.clientX;
        if (!d.moved && Math.abs(dx) < 4) return;
        if (!d.moved) e.currentTarget.setPointerCapture(e.pointerId);
        d.moved = true;
        e.currentTarget.scrollLeft += dx;
        d.x = e.clientX;
      }}
      onPointerCancel={() => {
        drag.current = null;
      }}
      onPointerUp={() => {
        drag.current = null;
      }}
      onWheel={(e) => {
        const el = e.currentTarget;
        if (!e.ctrlKey && !e.shiftKey && !e.deltaX) {
          el.scrollLeft += e.deltaY * (e.deltaMode === 1 ? 16 : 1);
        }
      }}
      onKeyDown={(e) => {
        if (e.key === 'Home' || e.key === 'End') {
          e.preventDefault();
          e.currentTarget.scrollLeft = e.key === 'Home' ? 0 : e.currentTarget.scrollWidth;
        }
      }}
    >
      <OpenStageContext.Provider value={onOpenStage}>
        <Diagram {...props} block={block} />
      </OpenStageContext.Provider>
    </div>
  );
}
