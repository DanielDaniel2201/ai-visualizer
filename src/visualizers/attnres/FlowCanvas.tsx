import React, { useEffect, useId, useRef } from 'react';
import { ArrowUpRight, X } from 'lucide-react';
import { getDisplaySlots } from '../gpt2/AttentionVisualizers';
import { activationFill } from '../gpt2/VerticalBackbone';
import '../gpt2/flow.css';
import {
  AttnResBlockId,
  ATTNRES_STAGE_SHORT_LABEL,
  TokenPicker,
  Vector,
  blocks,
  share,
} from './ArchitectureZoom';
import {
  ATTNRES_SPECS,
  AttnResStageId,
  AttnResTrace,
  SourceEntry,
  bufferRange,
} from './engine';

interface AttnResFlowProps {
  trace: AttnResTrace;
  tokenIdx: number;
  layerIdx: number;
  onSelectToken: (index: number) => void;
}

const teal = 'var(--av-accent-primary)';
const amber = 'var(--av-accent-secondary)';
const steel = 'var(--av-accent-tertiary)';
const muted = 'var(--av-ink-muted)';
const matrixWidth = 248;

const OpenStageContext = React.createContext<(stage: AttnResStageId) => void>(() => {});

function Wire({ d, stroke, dashed }: { d: string; stroke?: string; dashed?: boolean }) {
  return (
    <path
      d={d}
      className="flow-wire"
      style={stroke ? { stroke } : undefined}
      strokeDasharray={dashed ? '5 3' : undefined}
      markerEnd="var(--flow-tip)"
    />
  );
}

function Link({ from, to, label, y = 0 }: { from: number; to: number; label?: string; y?: number }) {
  return (
    <g>
      <Wire d={`M${from} ${y} H${to - 5}`} />
      {label && (
        <text x={(from + to) / 2} y={y - 12} textAnchor="middle" fill={muted}>
          {label}
        </text>
      )}
    </g>
  );
}

function Sum({ x, color = steel }: { x: number; color?: string }) {
  return (
    <g transform={`translate(${x} 0)`}>
      <circle r="16" fill="white" stroke={color} strokeWidth="1.5" />
      <path d="M-7 0H7 M0 -7V7" stroke={color} strokeWidth="1.6" />
    </g>
  );
}

function Title({
  x,
  y = -172,
  stage,
  name,
  width = 256,
}: {
  x: number;
  y?: number;
  stage?: AttnResStageId;
  name: string;
  width?: number;
}) {
  const openStage = React.useContext(OpenStageContext);
  return (
    <g transform={`translate(${x} ${y})`}>
      {stage ? (
        <foreignObject x={-10} y={5} width={width + 10} height={40}>
          <button type="button" className="flow-title" onClick={() => openStage(stage)}>
            {name} <ArrowUpRight size={16} />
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

function TokenMatrix({
  x,
  y = 0,
  name,
  values,
  dim = ATTNRES_SPECS.dModel,
  stage,
  title,
  tokenIdx,
  onSelectToken,
}: {
  x: number;
  y?: number;
  name: string;
  values: number[][];
  dim?: number;
  stage?: AttnResStageId;
  title?: string;
  tokenIdx: number;
  onSelectToken: (index: number) => void;
}) {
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
        {values.length} × {dim}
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
      {values.map((row, r) => (
        <g
          key={r}
          transform={`translate(0 ${top + rowH * r})`}
          {...selectable(`${name}, position ${r}`, r === tokenIdx, () => onSelectToken(r))}
        >
          <rect width={matrixWidth} height={rowH - 2} fill="white" />
          {slots.map(({ vecIdx }, i) => {
            const val = row[vecIdx];
            const { color, opacity } = activationFill(val);
            return (
              <g key={vecIdx} transform={`translate(${cellX(i)} 0)`}>
                <rect width={cellWidth} height={rowH - 2} fill={color} fillOpacity={opacity * 0.76} />
                <text textAnchor="middle" x={cellWidth / 2} y={16} fill="currentColor">
                  {(val >= 0 ? '+' : '') + val.toFixed(2)}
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
            stroke={r === tokenIdx ? teal : 'transparent'}
            strokeWidth={1.5}
          />
        </g>
      ))}
    </g>
  );
}

function SourceStack({
  x,
  y = 0,
  name,
  subtitle,
  sources,
  tokenIdx,
  useNormed,
  stage,
  title,
}: {
  x: number;
  y?: number;
  name: string;
  subtitle: string;
  sources: SourceEntry[];
  tokenIdx: number;
  useNormed?: boolean;
  stage?: AttnResStageId;
  title?: string;
}) {
  const slots = getDisplaySlots(ATTNRES_SPECS.dViz, ATTNRES_SPECS.dModel);
  const labelW = 54;
  const cellW = 46;
  const cellX = (i: number) => labelW + i * 48 + (i === 3 ? 18 : 0);
  const totalW = labelW + 4 * 48 + 18;
  const rowH = 28;
  const top = (-sources.length * rowH) / 2;

  return (
    <g transform={`translate(${x} ${y})`}>
      {stage && title && <Title x={0} stage={stage} name={title} width={totalW} />}
      <text y={top - 27} fontWeight="600">
        {name}
      </text>
      <text x={totalW} y={top - 27} textAnchor="end" fill={muted}>
        {subtitle}
      </text>
      {slots.map(({ label }, i) => (
        <text
          key={label}
          x={cellX(i) + cellW / 2}
          y={top - 7}
          textAnchor="middle"
          fill={muted}
          fontSize="11"
        >
          {label}
        </text>
      ))}
      {sources.map((src, idx) => {
        const vec = useNormed ? src.normedKeys[tokenIdx] : src.values[tokenIdx];
        const isPartial = src.kind === 'partial';
        return (
          <g key={src.id} transform={`translate(0 ${top + idx * rowH})`}>
            <rect
              width={labelW - 4}
              height={rowH - 4}
              fill={isPartial ? 'rgba(180,93,14,0.12)' : '#f4f6f8'}
              stroke={isPartial ? amber : 'rgba(17,19,21,0.14)'}
              strokeWidth={0.9}
            />
            <text
              x={(labelW - 4) / 2}
              y={16}
              textAnchor="middle"
              fontWeight="600"
              fontSize="11.5"
              fill={isPartial ? amber : 'var(--av-ink)'}
            >
              {src.shortLabel}
            </text>
            {slots.map(({ vecIdx }, i) => {
              const val = vec[vecIdx];
              const { color, opacity } = activationFill(val);
              return (
                <g key={vecIdx} transform={`translate(${cellX(i)} 0)`}>
                  <rect width={cellW} height={rowH - 4} fill="white" />
                  <rect width={cellW} height={rowH - 4} fill={color} fillOpacity={opacity * 0.72} />
                  <text textAnchor="middle" x={cellW / 2} y={16} fontSize="11.5">
                    {(val >= 0 ? '+' : '') + val.toFixed(2)}
                  </text>
                </g>
              );
            })}
            <text x={labelW + 150} y={15} textAnchor="middle" fill={muted}>
              …
            </text>
          </g>
        );
      })}
    </g>
  );
}

/* ==================== 1. Embedding & Block History ==================== */
function EmbeddingFlow({ trace, tokenIdx, layerIdx, onSelectToken }: AttnResFlowProps) {
  const layer = trace.modes.block.layers[layerIdx];
  const { tokens, tokenIds } = trace.prompt;
  const colors = ['#0b6276', '#a6530a', '#355f90', '#365e4b', '#634473'];

  return (
    <g>
      <Title x={48} name="String" width={200} />
      <text x={48} y={7} fontSize={21} fontWeight="500" xmlSpace="preserve">
        “
        {tokens.map((piece, i) => (
          <tspan key={i} fill={i === tokenIdx ? teal : 'currentColor'} fontWeight={i === tokenIdx ? 700 : 500}>
            {piece}
          </tspan>
        ))}
        ”
      </text>
      <Link from={282} to={354} label="BPE" />
      <text x={354} y={-95} fill={muted}>
        Pos
      </text>
      <text x={404} y={-95} fill={muted}>
        Token
      </text>
      <text x={516} y={-95} textAnchor="end" fill={muted}>
        ID
      </text>
      {tokens.map((tok, i) => (
        <g
          key={i}
          transform={`translate(354 ${(i - 2) * 34 - 15})`}
          {...selectable(`Trace ${tok}`, i === tokenIdx, () => onSelectToken(i))}
        >
          <rect width="168" height="30" fill="white" />
          <rect
            width="168"
            height="30"
            fill={colors[i]}
            fillOpacity={i === tokenIdx ? 0.15 : 0.065}
            stroke={i === tokenIdx ? colors[i] : 'transparent'}
            className="flow-outline"
          />
          <text x={8} y={20} fill={muted}>
            {i}
          </text>
          <text x={50} y={20} fontWeight="600" fill={colors[i]}>
            {tok.replace(/ /g, '␣')}
          </text>
          <text x={160} y={20} textAnchor="end">
            {tokenIds[i]}
          </text>
        </g>
      ))}
      <Link from={522} to={604} label="Embed" />
      <SourceStack
        x={604}
        stage="block_cache"
        title="Block cache"
        name="Sources V"
        subtitle={`${layer.sources.length} × ${ATTNRES_SPECS.dModel}`}
        sources={layer.sources}
        tokenIdx={tokenIdx}
      />
    </g>
  );
}

/* ==================== 2. AttnRes (3 crisp steps: Key RMSNorm -> Depth Attention -> Weighted Sum) ==================== */
function AttnResFlow({ trace, tokenIdx, layerIdx, onSelectToken }: AttnResFlowProps) {
  const layer = trace.modes.block.layers[layerIdx];
  const activeLogits = layer.rawLogits[tokenIdx];
  const activeWeights = layer.weights[tokenIdx];
  const rowH = 28;
  const top = (-layer.sources.length * rowH) / 2;

  return (
    <g>
      {/* Bypass wire: Values V -> Weighted Sum (×) */}
      <path d="M868 0 H902 V128 H1596 V20" className="flow-wire" markerEnd="var(--flow-tip)" />
      <text x={1250} y={146} textAnchor="middle" fill={muted}>
        Original vectors V = [{layer.sources.map((s) => s.shortLabel).join(', ')}]
      </text>

      {/* Step 1: Key RMSNorm */}
      <Link from={868} to={958} label="RMSNorm" />
      <SourceStack
        x={958}
        stage="key_rmsnorm"
        title="Key RMSNorm"
        name="Normalized keys K"
        subtitle="RMS = 1.00"
        sources={layer.sources}
        tokenIdx={tokenIdx}
        useNormed
      />

      {/* Step 2: Depth Attention (w_l^T k_i -> Softmax alpha) */}
      <Link from={1222} to={1314} label="wₗ · K" />
      <g transform="translate(1314 0)">
        <Title x={0} stage="depth_softmax" name="Depth attention" width={244} />
        <text y={top - 12} fontWeight="600">
          Scores → Softmax weights
        </text>
        {layer.sources.map((src, idx) => {
          const w = activeWeights[idx];
          const z = activeLogits[idx];
          const isPartial = src.kind === 'partial';
          return (
            <g key={src.id} transform={`translate(0 ${top + idx * rowH})`}>
              <rect width={240} height={rowH - 4} fill="white" stroke="rgba(17,19,21,0.10)" />
              <text x={8} y={16} fontWeight="600" fill={isPartial ? amber : 'var(--av-ink)'}>
                {src.shortLabel}
              </text>
              <text x={44} y={16} fill={muted} fontSize="11">
                {(z >= 0 ? '+' : '') + z.toFixed(1)}
              </text>
              <rect x={82} y={5} width={100} height={14} fill="#edf0f3" />
              <rect x={82} y={5} width={Math.max(2, 100 * w)} height={14} fill={isPartial ? amber : teal} />
              <text x={232} y={16} textAnchor="end" fontWeight="600">
                {share(w)}
              </text>
            </g>
          );
        })}
      </g>

      {/* Multiply α · V */}
      <Wire d="M1554 0 H1576" />
      <circle cx={1596} cy={0} r={16} fill="white" stroke={teal} strokeWidth="1.5" />
      <text x={1596} y={6} fontSize={20} textAnchor="middle" fill={teal}>
        ×
      </text>
      <Link from={1612} to={1666} />

      {/* Step 3: Weighted Sum -> h */}
      <TokenMatrix
        x={1666}
        stage="depth_aggregate"
        title="Weighted sum"
        name={`h_${layerIdx + 1} · Input`}
        values={layer.hIn}
        tokenIdx={tokenIdx}
        onSelectToken={onSelectToken}
      />
    </g>
  );
}

/* ==================== 3. Transformer Block (Attn + MLP with intra-block +) ==================== */
function TransformerBlockFlow({ trace, tokenIdx, layerIdx, onSelectToken }: AttnResFlowProps) {
  const layer = trace.modes.block.layers[layerIdx];
  const row = { tokenIdx, onSelectToken };

  return (
    <g>
      <Wire d="M1914 0 H1970 V-168 H2038" />
      <circle cx={2050} cy={0} r={3} fill={amber} />
      <Wire d="M2050 0 H2386" stroke={amber} />
      <text x={2218} y={-12} textAnchor="middle" fill={amber}>
        {layer.partialBefore ? `Buffer · sum of ${bufferRange(layer)}` : 'Empty buffer · 0'}
      </text>
      <TokenMatrix
        x={2042}
        y={-168}
        name={`${layer.label} output f(h)`}
        values={layer.fOut}
        {...row}
      />
      <Wire d="M2290 -168 H2406 V-20" />
      <Sum x={2406} color={steel} />
      <Link
        from={2422}
        to={2500}
        label={layer.commitsBlock ? "Commit" : "Store"}
      />
      <TokenMatrix
        x={2500}
        stage="intra_sum"
        title="Intra-block sum"
        name={layer.commitsBlock ? `b_${layer.blockIdx} → Cache` : `${bufferRange(layer, true)} → Buffer`}
        values={layer.partialAfter}
        {...row}
      />
    </g>
  );
}

/* ==================== 4. Output Head (Depth Dynamics + Next Token Prediction) ==================== */
function OutputHeadFlow({ trace, tokenIdx, onSelectToken }: AttnResFlowProps) {
  const blk = trace.modes.block;
  const std = trace.modes.standard;
  const best = trace.prompt.predictions[0];
  const maxN = Math.max(...std.normCurve, ...blk.normCurve) * 1.1;
  const chartW = 224;
  const chartH = 96;
  const toPts = (vals: number[]) =>
    vals
      .map((v, i) => `${((i / (vals.length - 1)) * chartW).toFixed(1)},${(chartH - (v / maxN) * chartH).toFixed(1)}`)
      .join(' ');

  return (
    <g>
      <TokenMatrix
        x={2848}
        name="Final hidden states"
        values={blk.finalHidden}
        tokenIdx={tokenIdx}
        onSelectToken={onSelectToken}
      />
      <Link from={3096} to={3176} label="Norms" />
      <g transform="translate(3176 0)">
        <Title x={0} stage="depth_dynamics" name="Depth dynamics" width={236} />
        <g transform="translate(0 -62)">
          <text y={-12} fontWeight="600">
            ‖h‖ across depth
          </text>
          <rect width={chartW} height={chartH} fill="#f8fafb" stroke="rgba(17,19,21,0.14)" />
          <polyline fill="none" stroke={amber} strokeWidth="2" strokeDasharray="5 3" points={toPts(std.normCurve)} />
          <polyline fill="none" stroke={teal} strokeWidth="2.4" points={toPts(blk.normCurve)} />
          <text x={0} y={chartH + 21} fontSize="11" fontWeight="600" fill={amber}>
            Standard {std.normCurve[ATTNRES_SPECS.nSublayers - 1].toFixed(1)}
          </text>
          <text x={chartW} y={chartH + 21} textAnchor="end" fontSize="10.5" fontWeight="600" fill={teal}>
            AttnRes {blk.normCurve[ATTNRES_SPECS.nSublayers - 1].toFixed(1)}
          </text>
        </g>
      </g>
      <Link from={3400} to={3478} label="LM head" />
      <g transform="translate(3478 0)">
        <Title x={0} name="Example prediction" width={230} />
        {trace.prompt.predictions.slice(0, 4).map(({ token, prob }, i) => (
          <g key={token} transform={`translate(0 ${(i - 1.5) * 30})`}>
            <text y={5} fontWeight={i ? 400 : 600}>
              {token}
            </text>
            <rect x={68} y={-8} width={92} height={16} fill="#eef1f3" />
            <rect x={68} y={-8} width={Math.max(2, prob * 92)} height={16} fill={teal} />
            <text x={212} y={5} textAnchor="end">
              {(prob * 100).toFixed(1)}%
            </text>
          </g>
        ))}
        <text y={86} fontSize="16" xmlSpace="preserve">
          “{trace.prompt.label}
          <tspan fill={teal} fontWeight={700}>
            {best.token}
          </tspan>
          ”
        </text>
      </g>
    </g>
  );
}

/* ==================== 5. Bonus: Two-Phase Engine ==================== */
function TwoPhaseFlow({ trace, tokenIdx, layerIdx, onSelectToken }: AttnResFlowProps) {
  const tp = trace.modes.block.layers[layerIdx].twoPhase;
  const errStr = tp.maxAbsError < 1e-12 ? '0.0000' : tp.maxAbsError.toExponential(1);

  return (
    <g>
      <g transform="translate(3788 0)">
        <Title x={0} stage="two_phase" name="Two-Phase Engine" width={270} />
        <rect x={0} y={-84} width={250} height={168} fill="rgba(15,114,138,0.06)" stroke={teal} strokeWidth={1.25} />
        <text x={14} y={-58} fontWeight="700" fontSize="12" fill={teal}>
          PHASE 1 · PARALLEL INTER-BLOCK
        </text>
        <text x={14} y={-34} fill={muted} fontSize="12">
          Batch {ATTNRES_SPECS.blockSize} queries × [{tp.interSources.map((s) => s.shortLabel).join(', ')}]
        </text>
        <text x={14} y={-8} fontWeight="600">
          m₁ = {tp.m1[tokenIdx].toFixed(2)} · ℓ₁ = {tp.l1[tokenIdx].toFixed(2)}
        </text>
        <text x={14} y={24} fill={muted} fontSize="11.5">
          Reads cached blocks from HBM once
        </text>
        <text x={14} y={56} fontWeight="600" fill={teal} fontSize="11.5">
          Train {ATTNRES_SPECS.trainOverhead} · Infer {ATTNRES_SPECS.inferOverhead}
        </text>
      </g>

      <Link from={4038} to={4124} label="Merge" />

      <g transform="translate(4124 0)">
        <rect x={0} y={-84} width={236} height={168} fill="rgba(180,93,14,0.07)" stroke={amber} strokeWidth={1.25} strokeDasharray="5 3" />
        <text x={14} y={-58} fontWeight="700" fontSize="12" fill={amber}>
          PHASE 2 · ONLINE SOFTMAX
        </text>
        <text x={14} y={-32} fill={muted} fontSize="12">
          {tp.intraSource ? `Fuse ${tp.intraSource.shortLabel} (s = ${tp.sIntra[tokenIdx].toFixed(2)})` : 'Boundary slot i=0'}
        </text>
        <text x={14} y={-4} fontWeight="600">
          Inter: {(tp.alphaInterScale[tokenIdx] * 100).toFixed(1)}%
        </text>
        <text x={14} y={20} fontWeight="600" fill={amber}>
          Intra: {(tp.alphaIntraWeight[tokenIdx] * 100).toFixed(1)}%
        </text>
        <text x={14} y={56} fontWeight="600" fill={teal} fontSize="12">
          Exact match error: {errStr}
        </text>
      </g>

      <Link from={4360} to={4438} label="Exact h" />
      <TokenMatrix
        x={4438}
        name="Merged block input h"
        values={tp.mergedOutput}
        tokenIdx={tokenIdx}
        onSelectToken={onSelectToken}
      />
    </g>
  );
}

/* ==================== Layout Bounds ==================== */

const blockBounds: Record<AttnResBlockId, [number, number]> = {
  embed: [24, 892],
  attnres: [584, 1936],
  block: [1646, 2770],
  output: [2828, 3720],
  twophase: [3766, 4708],
};

const flowLayout: Record<AttnResBlockId | 'full', { height: number; spine: number }> = {
  embed: { height: 270, spine: 180 },
  attnres: { height: 350, spine: 185 },
  block: { height: 388, spine: 300 },
  output: { height: 300, spine: 182 },
  twophase: { height: 300, spine: 182 },
  full: { height: 620, spine: 390 },
};

function BlockFlow({ block, ...props }: AttnResFlowProps & { block: AttnResBlockId }) {
  const layer = props.trace.modes.block.layers[props.layerIdx];
  switch (block) {
    case 'embed':
      return <EmbeddingFlow {...props} />;
    case 'attnres':
      return (
        <>
          <SourceStack
            x={604}
            stage="block_cache"
            title="Block cache"
            name="Sources V"
            subtitle={`${layer.sources.length} × ${ATTNRES_SPECS.dModel}`}
            sources={layer.sources}
            tokenIdx={props.tokenIdx}
          />
          <AttnResFlow {...props} />
        </>
      );
    case 'block':
      return (
        <>
          <TokenMatrix
            x={1666}
            name="Sublayer input"
            values={layer.hIn}
            tokenIdx={props.tokenIdx}
            onSelectToken={props.onSelectToken}
          />
          <TransformerBlockFlow {...props} />
        </>
      );
    case 'output':
      return <OutputHeadFlow {...props} />;
    case 'twophase':
      return <TwoPhaseFlow {...props} />;
  }
}

function FullFlow(props: AttnResFlowProps) {
  return (
    <>
      <EmbeddingFlow {...props} />
      <AttnResFlow {...props} />
      <TransformerBlockFlow {...props} />
      <Link from={2748} to={2848} label={`×${ATTNRES_SPECS.nSublayers} steps`} />
      <OutputHeadFlow {...props} />
      <Wire d="M3702 0 H3782" stroke={amber} dashed />
      <TwoPhaseFlow {...props} />
    </>
  );
}

function Diagram({ block, ...props }: AttnResFlowProps & { block?: AttnResBlockId }) {
  const id = useId().replace(/:/g, '');
  const [left, right] = block ? blockBounds[block] : [20, 4712];
  const { height, spine } = flowLayout[block ?? 'full'];
  const inset = block ? 20 : 0;

  return (
    <svg
      viewBox={`${left - inset} 0 ${right - left + 2 * inset} ${height}`}
      className="flow-diagram"
      aria-label={block ? blocks[block].label : 'Attention Residuals forward pass'}
      style={
        {
          '--flow-tip': `url(#ar-tip-${id})`,
        } as React.CSSProperties
      }
    >
      <defs>
        <marker id={`ar-tip-${id}`} viewBox="0 0 8 8" refX={7} refY={4} markerWidth={6} markerHeight={6} orient="auto">
          <path d="M0 0L8 4L0 8Z" fill="#697681" />
        </marker>
      </defs>
      <g transform={`translate(0 ${spine})`}>
        {block ? <BlockFlow block={block} {...props} /> : <FullFlow {...props} />}
      </g>
    </svg>
  );
}

interface AttnResFlowCanvasProps extends AttnResFlowProps {
  block?: AttnResBlockId;
  hidden: boolean;
  onOpenStage: (stage: AttnResStageId) => void;
}

const descriptions: Record<AttnResBlockId, string> = {
  embed: 'The embedding and completed blocks stay in the cache. The buffer contributes only when it holds a partial sum.',
  attnres: 'Normalize the keys to score each source. Apply the resulting weights to the original vectors.',
  block: 'Each AttnRes block accumulates three Attention + MLP pairs. Only the sixth output completes the sum for the cache.',
  output: 'Compare hidden state norms across layers. The next-token probabilities illustrate the full prompt.',
  twophase: 'Compute the contribution from cached blocks together, then merge in the buffer as it becomes available.',
};

// A narrow lens reads from top to bottom. Each step opens the same illustration
// as its counterpart in the full diagram.
function CompactFlow({ block, trace, tokenIdx, layerIdx, onOpenStage }: AttnResFlowCanvasProps & { block: AttnResBlockId }) {
  const layer = trace.modes.block.layers[layerIdx];
  const { twoPhase, sources } = layer;
  const step = (id: AttnResStageId, content: React.ReactNode) => (
    <button type="button" onClick={() => onOpenStage(id)}>
      <strong>{ATTNRES_STAGE_SHORT_LABEL[id]} <ArrowUpRight size={16} /></strong>
      {content}
    </button>
  );
  const row = (name: string, values: number[], label?: string) => (
    <span className="ar-mini-row" key={name}>
      <span>{name}</span><Vector values={values} />{label && <span>{label}</span>}
    </span>
  );
  const selected = (name: string, matrix: number[][]) => row(name, matrix[tokenIdx], matrix[tokenIdx][0].toFixed(2));
  switch (block) {
    case 'embed':
      return step('block_cache', <>
        Token {tokenIdx} · “{trace.prompt.tokens[tokenIdx].trim()}” · ID {trace.prompt.tokenIds[tokenIdx]}
        {twoPhase.interSources.map(src => selected(src.blockIdx ? `Block ${src.blockIdx}` : 'Embedding', src.values))}
        {layer.partialBefore && selected('Buffer', layer.partialBefore)}
      </>);
    case 'attnres':
      return <>
        {step('key_rmsnorm', <>
          Normalize each source for scoring.
          {sources.map(src => selected(src.shortLabel, src.normedKeys))}
        </>)}
        {step('depth_softmax', <>
          Convert scores to weights with softmax.
          {sources.map((src, i) => (
            <span key={src.id} className="ar-mini-row">
              <span>{src.shortLabel} · {layer.rawLogits[tokenIdx][i].toFixed(2)}</span>
              <span className="ar-bar"><span style={{ width: `${layer.weights[tokenIdx][i] * 100}%` }} /></span>
              {share(layer.weights[tokenIdx][i])}
            </span>
          ))}
        </>)}
        {step('depth_aggregate', <>
          Mix the original vectors using these weights.
          {selected(`L${layerIdx + 1} input`, layer.hIn)}
        </>)}
      </>;
    case 'block':
      return step('intra_sum', <>
        {selected('Input', layer.hIn)}
        {selected(layer.sublayerKind + ' output', layer.fOut)}
        {layer.partialBefore ? selected(`+ ${bufferRange(layer)}`, layer.partialBefore) : 'The buffer starts empty.'}
        {selected(layer.commitsBlock ? `Cache b${layer.blockIdx}` : 'Buffer', layer.partialAfter)}
      </>);
    case 'output':
      return step('depth_dynamics', <>
        {selected('Final state', trace.modes.block.finalHidden)}
        Example prediction · “{trace.prompt.label}…”
        {trace.prompt.predictions.map(pred => (
          <span key={pred.token} className="ar-mini-row">
            <span>{pred.token}</span><span className="ar-bar"><span style={{ width: share(pred.prob) }} /></span>
            {share(pred.prob)}
          </span>
        ))}
      </>);
    case 'twophase':
      return step('two_phase', <>
        Phase 1 · Read {twoPhase.interSources.length} cached vectors.
        {row('Cache', twoPhase.oInter[tokenIdx], share(twoPhase.alphaInterScale[tokenIdx]))}
        Phase 2 · Merge the buffer when available.
        {twoPhase.intraSource && row('Buffer', twoPhase.intraSource.values[tokenIdx], share(twoPhase.alphaIntraWeight[tokenIdx]))}
        {selected('Merged input', twoPhase.mergedOutput)}
      </>);
  }
}

export function AttnResLens({ block, onExpand, onCollapse, ...props }: AttnResFlowCanvasProps & {
  block: AttnResBlockId;
  onExpand: (block: AttnResBlockId) => void;
  onCollapse: () => void;
}) {
  const layer = props.trace.modes.block.layers[props.layerIdx];
  return (
    <div className="ar-backdrop" hidden={props.hidden}
      onClick={e => { if (e.target === e.currentTarget) onCollapse(); }}>
      <section className="ar-lens" aria-label={`Magnified ${blocks[block].label}`}>
        <header>
          <select aria-label="Select module" value={block} onChange={e => onExpand(e.target.value as AttnResBlockId)}>
            {Object.entries(blocks).map(([id, meta]) => <option key={id} value={id}>{meta.label}</option>)}
          </select>
          <nav aria-label="Inspect module">
            {(Object.keys(blocks) as AttnResBlockId[]).map(id => (
              <button key={id} type="button" aria-pressed={block === id} onClick={() => onExpand(id)}>
                {blocks[id].label}
              </button>
            ))}
          </nav>
          <button className="ar-close" type="button" aria-label="Close magnifier" title="Close (Esc)" onClick={onCollapse}>
            <X size={19} />
          </button>
        </header>
        <div className="ar-context">
          <span>{block === 'output' ? 'Final output' : `AttnRes Block ${layer.blockIdx} · Transformer ${Math.floor(layer.layerIdx / 2) + 1} · ${layer.label}`}</span>
          <TokenPicker {...props} />
        </div>
        <div className="ar-compact" key={block}>
          <CompactFlow {...props} block={block} />
        </div>
        <AttnResFlowCanvas key={`diagram-${block}`} {...props} block={block} />
        <footer>
          <span>{descriptions[block]}</span>
          <div>
            {blocks[block].stages.map(stage => (
              <button key={stage} type="button" className="ar-link" onClick={() => props.onOpenStage(stage)}>
                {ATTNRES_STAGE_SHORT_LABEL[stage]} <ArrowUpRight size={14} />
              </button>
            ))}
          </div>
        </footer>
      </section>
    </div>
  );
}

export function AttnResFlowCanvas({
  hidden,
  onOpenStage,
  block,
  ...props
}: AttnResFlowCanvasProps) {
  const viewport = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; moved: boolean } | null>(null);

  useEffect(() => {
    if (!hidden && !block) viewport.current?.focus({ preventScroll: true });
  }, [hidden, block]);

  return (
    <div
      ref={viewport}
      className="flow-canvas ar-canvas"
      tabIndex={0}
      aria-label="Attention Residuals data flow. Drag, scroll or use arrow keys."
      hidden={hidden}
      onPointerDown={(e) => {
        if (e.currentTarget.scrollWidth <= e.currentTarget.clientWidth || e.button !== 0 || !e.isPrimary || e.pointerType === 'touch') return;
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
        if (!e.ctrlKey && !e.shiftKey && !e.deltaX && el.scrollHeight <= el.clientHeight) {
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
