import React, { useState } from 'react';
import { BlockTimeline, share, Vector } from './ArchitectureZoom';
import { MathTex, Segmented } from '../../lib';
import { EllipsisVectorRow, getDisplaySlots } from '../gpt2/AttentionVisualizers';
import {
  ATTNRES_SPECS,
  bufferRange,
  AttnResMode,
  AttnResTrace,
  l2Norm,
  rmsNormVec,
} from './engine';

const teal = 'var(--av-accent-primary)';
const amber = 'var(--av-accent-secondary)';
const steel = 'var(--av-accent-tertiary)';

/* ============================================================================
 * Stage 1: Block Representation Cache (O(Nd) vs O(Ld))
 * Visual: Group Transformer pairs into AttnRes blocks
 * Output: Active source stack V_l = [b_0, ..., b_{n-1}, b_n^i]
 * ============================================================================ */
export const BlockCacheVisualizer: React.FC<{
  trace: AttnResTrace;
  tokenIdx: number;
  layerIdx: number;
  onSelectLayer: (idx: number) => void;
}> = ({ trace, tokenIdx, layerIdx, onSelectLayer }) => {
  const [hoverSlot, setHoverSlot] = useState<number | null>(null);
  const layer = trace.modes.block.layers[layerIdx];
  const fullLayer = trace.modes.full.layers[layerIdx];
  const activeTok = trace.prompt.tokens[tokenIdx].replace(/ /g, '␣');

  return (
    <div className="stage-flow" onMouseLeave={() => setHoverSlot(null)}>
      <div className="stage-visual-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">
            {ATTNRES_SPECS.nBlocks} AttnRes blocks × {ATTNRES_SPECS.transformersPerBlock} Transformers × 2 sublayers
          </span>
          <span className="av-readout-label">
            Sources · {layer.twoPhase.interSources.length} cached{layer.partialBefore && ' + buffer'} vs. {fullLayer.sources.length} (Full)
          </span>
        </div>

        <BlockTimeline trace={trace} layerIdx={layerIdx} onSelectLayer={onSelectLayer} />
        <div className="ar-cache-readout">
          <span>Cache · {layer.twoPhase.interSources.map(s => s.shortLabel).join(', ')}</span>
          <span>Buffer · {bufferRange(layer)}</span>
        </div>
      </div>

      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">
            Output · Active Source Stack V for {layer.label} (“{activeTok}”)
          </span>
        </div>
        <div className="gpt-vec-stack" style={{ gap: 6 }}>
          {layer.sources.map((src, i) => (
            <EllipsisVectorRow
              key={src.id}
              label={src.shortLabel}
              values={src.values[tokenIdx]}
              totalDim={ATTNRES_SPECS.dModel}
              showHeaders={i === 0}
              highlightSlot={hoverSlot}
              onHoverSlot={setHoverSlot}
              accentLabel={src.kind === 'partial'}
            />
          ))}
        </div>
      </div>
    </div>
  );
};

/* ============================================================================
 * Stage 2: Key RMSNorm (Scale Equalization + ON/OFF Ablation Illustration)
 * Input:  Raw cached sources v_i
 * Visual: SVG showing raw RMS scale bars normalized to RMS = 1.0 + Softmax impact
 * Output: Normalized keys k_i = RMSNorm(v_i)
 * ============================================================================ */
export const KeyRmsNormVisualizer: React.FC<{
  trace: AttnResTrace;
  tokenIdx: number;
  layerIdx: number;
}> = ({ trace, tokenIdx, layerIdx }) => {
  const [rmsEnabled, setRmsEnabled] = useState(true);
  const [hoverSlot, setHoverSlot] = useState<number | null>(null);
  const layer = trace.modes.block.layers[layerIdx];
  const weights = rmsEnabled ? layer.weights[tokenIdx] : layer.unnormWeights[tokenIdx];
  const rawRmsList = layer.sources.map((s) => rmsNormVec(s.values[tokenIdx]).rms);
  const maxRms = Math.max(1.5, ...rawRmsList) * 1.15;

  const svgW = 580;
  const svgH = Math.max(128, 34 + layer.sources.length * 28);
  const leftBarMax = 140;
  const rightBarMax = 145;

  return (
    <div className="stage-flow" onMouseLeave={() => setHoverSlot(null)}>
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Input · Unnormalized Cache Vectors vᵢ</span>
          <button
            type="button"
            className={`attnres-toggle-pill ${rmsEnabled ? 'is-on' : 'is-off'}`}
            onClick={() => setRmsEnabled((v) => !v)}
          >
            Key RMSNorm: {rmsEnabled ? 'ON (Default)' : 'OFF (Ablated)'}
          </button>
        </div>
        <div className="gpt-vec-stack" style={{ gap: 6 }}>
          {layer.sources.map((src, i) => (
            <EllipsisVectorRow
              key={src.id}
              label={`v(${src.shortLabel})`}
              values={src.values[tokenIdx]}
              totalDim={ATTNRES_SPECS.dModel}
              showHeaders={i === 0}
              highlightSlot={hoverSlot}
              onHoverSlot={setHoverSlot}
            />
          ))}
        </div>
      </div>

      <div className="stage-visual-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">
            {rmsEnabled
              ? 'RMSNorm equalizes key magnitudes to RMS = 1.00 so large-norm blocks cannot hijack softmax'
              : 'Ablated (RMSNorm OFF): high-norm blocks inflate dot products and collapse routing'}
          </span>
        </div>

        <svg viewBox={`0 0 ${svgW} ${svgH}`} className="av-plot-svg stage-svg-frame">
          <text x={58} y={18} className="av-svg-label" style={{ fontSize: 9.5 }}>
            Key RMS Scale
          </text>
          <text x={358} y={18} className="av-svg-label" style={{ fontSize: 9.5 }}>
            Resulting Softmax Weight α
          </text>

          {/* Reference unit RMS=1 line */}
          <line
            x1={58 + (1 / maxRms) * leftBarMax}
            y1={24}
            x2={58 + (1 / maxRms) * leftBarMax}
            y2={svgH - 10}
            stroke={teal}
            strokeDasharray="3 3"
            strokeWidth={1}
          />
          <text
            x={58 + (1 / maxRms) * leftBarMax}
            y={svgH - 2}
            textAnchor="middle"
            style={{ fontSize: 8.5, fill: teal }}
          >
            RMS 1.0
          </text>

          {layer.sources.map((src, i) => {
            const y = 30 + i * 28;
            const rawRms = rawRmsList[i];
            const effRms = rmsEnabled ? 1.0 : rawRms;
            const rawW = (rawRms / maxRms) * leftBarMax;
            const effW = (effRms / maxRms) * leftBarMax;
            const alpha = weights[i];
            const barColor = rmsEnabled ? (src.kind === 'partial' ? amber : teal) : amber;

            return (
              <g key={src.id}>
                <text x={48} y={y + 13} textAnchor="end" className="av-svg-label-strong" style={{ fontSize: 11 }}>
                  {src.shortLabel}
                </text>
                {/* Ghost raw RMS bar */}
                <rect
                  x={58}
                  y={y + 2}
                  width={rawW}
                  height={14}
                  fill="none"
                  stroke="var(--av-border-strong)"
                  strokeDasharray="2 2"
                />
                {/* Effective RMS bar */}
                <rect x={58} y={y + 3} width={effW} height={12} fill={barColor} fillOpacity={0.78} />
                <text x={208} y={y + 13} className="av-svg-label" style={{ fontSize: 10 }}>
                  {rawRms.toFixed(2)} → {effRms.toFixed(2)}
                </text>

                {/* Arrow */}
                <line x1={296} y1={y + 9} x2={346} y2={y + 9} stroke="var(--av-border-strong)" strokeWidth={1.1} />
                <polygon points={`344,${y + 6} 350,${y + 9} 344,${y + 12}`} fill="var(--av-border-strong)" />

                {/* Softmax weight bar */}
                <rect x={358} y={y + 2} width={rightBarMax} height={14} fill="var(--av-surface)" stroke="var(--av-border)" />
                <rect x={358} y={y + 2} width={Math.max(2, rightBarMax * alpha)} height={14} fill={barColor} />
                <text x={512} y={y + 13} className="av-svg-label-strong" style={{ fontSize: 10.5, fill: barColor }}>
                  {(alpha * 100).toFixed(1)}%
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">
            Output · {rmsEnabled ? 'Normalized Keys kᵢ = RMSNorm(vᵢ)' : 'Unnormalized Keys (RMSNorm OFF)'}
          </span>
        </div>
        <div className="gpt-vec-stack" style={{ gap: 6 }}>
          {layer.sources.map((src, i) => (
            <EllipsisVectorRow
              key={src.id}
              label={rmsEnabled ? `k(${src.shortLabel})` : `v(${src.shortLabel})`}
              values={rmsEnabled ? src.normedKeys[tokenIdx] : src.values[tokenIdx]}
              totalDim={ATTNRES_SPECS.dModel}
              showHeaders={i === 0}
              highlightSlot={hoverSlot}
              onHoverSlot={setHoverSlot}
              accentLabel
            />
          ))}
        </div>
      </div>
    </div>
  );
};

/* ============================================================================
 * Stage 3: Depth Attention (Pseudo-Query w_l + Softmax Matrix)
 * Input:  Learned layer pseudo-query w_l (0-initialized)
 * Visual: Depth Attention Matrix α_{i->l} (Block vs Full vs Standard)
 * Output: Softmax weights summing to 1.00
 * ============================================================================ */
export const DepthSoftmaxVisualizer: React.FC<{
  trace: AttnResTrace;
  tokenIdx: number;
  layerIdx: number;
  onSelectLayer: (idx: number) => void;
}> = ({ trace, tokenIdx, layerIdx, onSelectLayer }) => {
  const [matrixMode, setMatrixMode] = useState<AttnResMode>('block');
  const [hoverSlot, setHoverSlot] = useState<number | null>(null);
  const modeTrace = trace.modes[matrixMode];
  const mat = modeTrace.depthMatrixByToken[tokenIdx];
  const inspected = modeTrace.layers[layerIdx];
  const colHeaders = matrixMode === 'block'
    ? [...modeTrace.committedBlocks.slice(0, -1).map(src => src.shortLabel), 'Buffer']
    : modeTrace.layers[ATTNRES_SPECS.nSublayers - 1].sources.map(src => src.shortLabel);
  const activeTok = trace.prompt.tokens[tokenIdx].replace(/ /g, '␣');

  return (
    <div className="stage-flow" onMouseLeave={() => setHoverSlot(null)}>
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">
            Input · Learned Layer Pseudo-Query w_{layerIdx + 1} ∈ ℝ^{ATTNRES_SPECS.dModel} (0-initialized)
          </span>
        </div>
        <EllipsisVectorRow
          label={`w_${layerIdx + 1}`}
          values={inspected.pseudoQuery}
          totalDim={ATTNRES_SPECS.dModel}
          showHeaders
          highlightSlot={hoverSlot}
          onHoverSlot={setHoverSlot}
          accentLabel
        />
      </div>

      <div className="stage-visual-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">
            Depth Attention Matrix α_{'{i→l}'} · Token “{activeTok}” (click any row)
          </span>
          <Segmented
            options={[
              { value: 'block' as AttnResMode, label: 'Block AttnRes' },
              { value: 'full' as AttnResMode, label: 'Full AttnRes' },
              { value: 'standard' as AttnResMode, label: 'Standard (+1)' },
            ]}
            value={matrixMode}
            onChange={setMatrixMode}
          />
        </div>

        <div className="stage-svg-frame ar-matrix-scroll" key={matrixMode}>
          <div
            className="attnres-matrix-table"
            style={{ gridTemplateColumns: `42px repeat(${colHeaders.length}, minmax(${matrixMode === 'block' ? 0 : 37}px, 1fr))` }}
          >
            <div className="attnres-matrix-head">Layer ↓</div>
            {colHeaders.map((h) => (
              <div key={h} className="attnres-matrix-head">
                {h}
              </div>
            ))}
            {mat.map((row, r) => (
              <React.Fragment key={r}>
                <button
                  type="button"
                  className="attnres-matrix-head"
                  style={{
                    border: 'none',
                    background: r === layerIdx ? '#e5f1f4' : 'white',
                    color: r === layerIdx ? teal : 'var(--av-ink)',
                    cursor: 'pointer',
                  }}
                  onClick={() => onSelectLayer(r)}
                >
                  L{r + 1}
                </button>
                {row.map((val, c) => {
                  const layer = modeTrace.layers[r];
                  const masked = matrixMode === 'block'
                    ? (c === colHeaders.length - 1 ? !layer.partialBefore : c >= layer.blockIdx)
                    : c > r;
                  const intensity = masked ? 0 : Math.min(1, val * 1.65);
                  return (
                    <div
                      key={c}
                      className={`attnres-matrix-cell ${r === layerIdx ? 'is-selected' : ''}`}
                      style={{
                        background: masked
                          ? '#f4f5f7'
                          : matrixMode === 'standard'
                            ? `rgba(91, 98, 107, ${(0.08 + intensity * 0.55).toFixed(2)})`
                            : `rgba(15, 114, 138, ${(0.06 + intensity * 0.78).toFixed(2)})`,
                        color: masked ? '#b4bbc2' : intensity > 0.52 ? '#ffffff' : 'var(--av-ink)',
                        fontWeight: !masked && val > 0.25 ? 600 : 400,
                      }}
                      onClick={() => onSelectLayer(r)}
                    >
                      {masked ? '–' : matrixMode === 'block' ? share(val) : `${(val * 100).toFixed(0)}%`}
                    </div>
                  );
                })}
              </React.Fragment>
            ))}
          </div>
        </div>
      </div>

      <div className="drawer-calc">
        <MathTex
          tex={
            matrixMode === 'standard'
              ? `\\text{Standard } L_{${layerIdx + 1}}:\\; \\alpha_{i\\to ${layerIdx + 1}} \\equiv 1 \\;\\;(\\text{uniform share } ${(100 / (layerIdx + 1)).toFixed(1)}\\% \\text{ each})`
              : `L_{${layerIdx + 1}}\\; (${matrixMode === 'block' ? 'Block' : 'Full'}):\\; \\sum_i \\alpha_{i\\to ${layerIdx + 1}} = ${inspected.weights[tokenIdx].reduce((a, b) => a + b, 0).toFixed(2)}, \\quad \\alpha_{b_0 \\to ${layerIdx + 1}} = ${(inspected.weights[tokenIdx][0] * 100).toFixed(1)}\\%`
          }
        />
      </div>
    </div>
  );
};

/* ============================================================================
 * Stage 5: Convex Depth Aggregation (mirrors GPT-2's ResidualVisualizer!)
 * Input:  Weighted source terms α_i · v_i
 * Visual: Per-dimension convex hull (AttnRes stays inside [min, max] vs Standard drift)
 * Output: h_l = Σ α_i · v_i
 * ============================================================================ */
export const DepthAggregateVisualizer: React.FC<{
  trace: AttnResTrace;
  tokenIdx: number;
  layerIdx: number;
}> = ({ trace, tokenIdx, layerIdx }) => {
  const [hoverSlot, setHoverSlot] = useState<number | null>(null);
  const layer = trace.modes.block.layers[layerIdx];
  const stdLayer = trace.modes.standard.layers[layerIdx];
  const weights = layer.weights[tokenIdx];
  const out = layer.hIn[tokenIdx];
  const stdOut = stdLayer.hIn[tokenIdx];

  const slots = getDisplaySlots(out.length, ATTNRES_SPECS.dModel);
  const activeSlot = hoverSlot ?? 0;

  const svgW = 520;
  const svgH = 156;
  const padL = 44;
  const padR = 20;
  const padT = 22;
  const padB = 24;
  const allVals = [
    ...layer.sources.flatMap((s) => s.values[tokenIdx]),
    ...out,
    ...stdOut,
  ];
  const maxAbs = Math.max(2.0, ...allVals.map(Math.abs)) * 1.12;
  const toY = (v: number) => padT + ((maxAbs - v) / (2 * maxAbs)) * (svgH - padT - padB);
  const zeroY = toY(0);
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
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Input · Weighted Depth Sources αᵢ · vᵢ</span>
        </div>
        <div className="gpt-vec-stack" style={{ gap: 6 }}>
          {layer.sources.map((src, i) => (
            <EllipsisVectorRow
              key={src.id}
              label={`${share(weights[i])}·${src.shortLabel}`}
              values={src.values[tokenIdx].map((v) => v * weights[i])}
              totalDim={ATTNRES_SPECS.dModel}
              showHeaders={i === 0}
              highlightSlot={activeSlot}
              onHoverSlot={setHoverSlot}
            />
          ))}
        </div>
      </div>

      <div className="stage-visual-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">
            Convex combination h_{layerIdx + 1} (teal) stays bounded inside source range vs. Standard sum drift (amber)
          </span>
        </div>

        <svg viewBox={`0 0 ${svgW} ${svgH}`} className="av-plot-svg stage-svg-frame">
          <line x1={padL} y1={zeroY} x2={svgW - padR} y2={zeroY} stroke="var(--av-border-strong)" strokeDasharray="3 3" />
          <text x={padL - 8} y={zeroY + 3.5} textAnchor="end" className="av-svg-label" style={{ fontSize: 9.5 }}>
            0
          </text>
          <text x={padL - 8} y={padT + 4} textAnchor="end" className="av-svg-label" style={{ fontSize: 8.5 }}>
            +{maxAbs.toFixed(1)}
          </text>
          <text x={padL - 8} y={svgH - padB + 3} textAnchor="end" className="av-svg-label" style={{ fontSize: 8.5 }}>
            −{maxAbs.toFixed(1)}
          </text>
          <text x={ellX} y={zeroY - 12} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 14, fill: 'var(--av-ink-subtle)' }}>
            …
          </text>

          {slots.map((s, sIdx) => {
            const cx = colCenters[sIdx];
            const srcVals = layer.sources.map((src) => src.values[tokenIdx][s.vecIdx]);
            const minV = Math.min(...srcVals);
            const maxV = Math.max(...srcVals);
            const hv = out[s.vecIdx];
            const sv = stdOut[s.vecIdx];
            const isHi = sIdx === activeSlot;

            return (
              <g key={s.label} onMouseEnter={() => setHoverSlot(sIdx)} opacity={hoverSlot !== null && !isHi ? 0.35 : 1}>
                {/* Convex hull range bar */}
                <rect
                  x={cx - 8}
                  y={toY(maxV)}
                  width={16}
                  height={Math.max(3, toY(minV) - toY(maxV))}
                  fill="rgba(15, 114, 138, 0.14)"
                  stroke={teal}
                  strokeWidth={0.8}
                />
                {/* Individual source dots */}
                {srcVals.map((v, idx) => (
                  <circle key={idx} cx={cx} cy={toY(v)} r={2.3} fill="var(--av-ink-muted)" />
                ))}
                {/* Standard unbounded sum marker (amber diamond) */}
                <rect
                  x={cx - 4}
                  y={toY(sv) - 4}
                  width={8}
                  height={8}
                  transform={`rotate(45 ${cx} ${toY(sv)})`}
                  fill="var(--av-bg)"
                  stroke={amber}
                  strokeWidth={1.6}
                />
                {/* AttnRes bounded convex result (teal dot) */}
                <circle cx={cx} cy={toY(hv)} r={isHi ? 5 : 4} fill={teal} stroke="#fff" strokeWidth={1.2} />
                <text x={cx} y={svgH - 6} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9.5 }}>
                  d{s.label}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Output · Aggregated Sublayer Input h_{layerIdx + 1}</span>
        </div>
        <EllipsisVectorRow
          label={`h_${layerIdx + 1}`}
          values={out}
          totalDim={ATTNRES_SPECS.dModel}
          showHeaders
          highlightSlot={activeSlot}
          onHoverSlot={setHoverSlot}
          accentLabel
        />
        <div className="gpt-vec-stat is-primary">
          <MathTex
            tex={`\\|h_{${layerIdx + 1}}\\|_2 = ${l2Norm(out).toFixed(2)} \\quad (\\text{vs. Standard PreNorm } \\|h^{\\text{std}}_{${layerIdx + 1}}\\|_2 = ${l2Norm(stdOut).toFixed(2)})`}
          />
        </div>
      </div>
    </div>
  );
};

/* ============================================================================
 * Stage 6 & 7: Sublayer f_l & Intra-Block Sum / Commit
 * ============================================================================ */
export const IntraBlockVisualizer: React.FC<{
  trace: AttnResTrace;
  tokenIdx: number;
  layerIdx: number;
  onSelectLayer: (idx: number) => void;
}> = ({ trace, tokenIdx, layerIdx, onSelectLayer }) => {
  const [hoverSlot, setHoverSlot] = useState<number | null>(null);
  const { layers } = trace.modes.block;
  const layer = layers[layerIdx];
  const group = layers.filter(l => l.blockIdx === layer.blockIdx);
  return (
    <div className="stage-flow" onMouseLeave={() => setHoverSlot(null)}>
      <div className="stage-io-block">
        <span className="av-readout-label">Add {layer.label} output to {layer.partialBefore ? `the sum of ${bufferRange(layer)}` : 'an empty buffer'}</span>
        <div className="gpt-vec-stack" style={{ gap: 6 }}>
          {[layer.fOut, layer.partialBefore].map((values, i) => values && (
            <EllipsisVectorRow key={i} label={i ? '+ Buffer' : `L${layerIdx + 1}`}
              values={values[tokenIdx]} totalDim={ATTNRES_SPECS.dModel}
              showHeaders={!i} highlightSlot={hoverSlot} onHoverSlot={setHoverSlot} />
          ))}
        </div>
      </div>
      <div className="stage-visual-block">
        <span className="av-readout-label">AttnRes Block {layer.blockIdx} · {ATTNRES_SPECS.transformersPerBlock} Transformers</span>
        <div className="ar-accumulation">
          <div><span>Sublayer</span><span>Output</span><span>Running sum</span><span>Write to</span></div>
          {group.map(l => (
            <button type="button" key={l.layerIdx} aria-pressed={l.layerIdx === layerIdx}
              onClick={() => onSelectLayer(l.layerIdx)}>
              <span>{l.label}</span>
              <Vector values={l.fOut[tokenIdx]} />
              <Vector values={l.partialAfter[tokenIdx]} />
              <span>{l.commitsBlock ? `Cache b${l.blockIdx}` : 'Buffer'}</span>
            </button>
          ))}
        </div>
      </div>
      <div className="stage-io-block">
        <span className="av-readout-label">
          Sum of {bufferRange(layer, true)} · {layer.commitsBlock ? `Save b${layer.blockIdx} and clear the buffer` : `Keep in buffer for L${layerIdx + 2}`}
        </span>
        <EllipsisVectorRow label={layer.commitsBlock ? `b${layer.blockIdx}` : 'Buffer'}
          values={layer.partialAfter[tokenIdx]} totalDim={ATTNRES_SPECS.dModel}
          showHeaders highlightSlot={hoverSlot} onHoverSlot={setHoverSlot} accentLabel />
      </div>
    </div>
  );
};

/* ============================================================================
 * Stage 8: Depth Dynamics (PreNorm Dilution & Gradient Balance Oscilloscope)
 * ============================================================================ */
export const DepthDynamicsVisualizer: React.FC<{
  trace: AttnResTrace;
  layerIdx: number;
  onSelectLayer: (idx: number) => void;
}> = ({ trace, layerIdx, onSelectLayer }) => {
  const std = trace.modes.standard;
  const full = trace.modes.full;
  const blk = trace.modes.block;

  const renderOscilloscope = (
    title: string,
    series: { label: string; color: string; dashed?: boolean; vals: number[] }[],
  ) => {
    const W = 370;
    const H = 172;
    const padL = 36;
    const padR = 14;
    const padT = 16;
    const padB = 26;
    const innerW = W - padL - padR;
    const innerH = H - padT - padB;
    const maxV = Math.max(...series.flatMap((s) => s.vals)) * 1.12;
    const xPos = (i: number) => padL + (i / (ATTNRES_SPECS.nSublayers - 1)) * innerW;
    const yPos = (v: number) => padT + innerH - (v / Math.max(0.01, maxV)) * innerH;

    return (
      <div className="stage-visual-block">
        <span className="av-readout-label">{title}</span>
        <svg viewBox={`0 0 ${W} ${H}`} className="av-plot-svg stage-svg-frame">
          {[0, 0.5, 1].map((frac) => {
            const y = padT + innerH * (1 - frac);
            return (
              <g key={frac}>
                <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="var(--av-border)" />
                <text x={padL - 6} y={y + 3.5} textAnchor="end" className="av-svg-label" style={{ fontSize: 9 }}>
                  {(maxV * frac).toFixed(1)}
                </text>
              </g>
            );
          })}
          <line x1={xPos(layerIdx)} y1={padT} x2={xPos(layerIdx)} y2={H - padB} stroke={teal} strokeOpacity={0.22} strokeWidth={8} />
          {series.map((s) => (
            <g key={s.label}>
              <polyline
                fill="none"
                stroke={s.color}
                strokeWidth={s.dashed ? 1.9 : 2.2}
                strokeDasharray={s.dashed ? '5 3' : undefined}
                points={s.vals.map((v, i) => `${xPos(i).toFixed(1)},${yPos(v).toFixed(1)}`).join(' ')}
              />
              {s.vals.map((v, i) => (
                <circle
                  key={i}
                  cx={xPos(i)}
                  cy={yPos(v)}
                  r={i === layerIdx ? 4 : 2.3}
                  fill={s.color}
                  style={{ cursor: 'pointer' }}
                  onClick={() => onSelectLayer(i)}
                />
              ))}
            </g>
          ))}
          {Array.from({ length: ATTNRES_SPECS.nSublayers }, (_, i) => (
            <text
              key={i}
              x={xPos(i)}
              y={H - 8}
              textAnchor="middle"
              style={{ fontSize: 8.5, fontWeight: i === layerIdx ? 700 : 400, fill: i === layerIdx ? teal : 'var(--av-ink-muted)', cursor: 'pointer' }}
              onClick={() => onSelectLayer(i)}
            >
              L{i + 1}
            </text>
          ))}
        </svg>
      </div>
    );
  };

  return (
    <div className="stage-flow">
      <div className="attnres-legend">
        <span className="attnres-legend-item">
          <span className="attnres-legend-swatch" style={{ background: teal }} />
          Block AttnRes
        </span>
        <span className="attnres-legend-item">
          <span className="attnres-legend-swatch" style={{ background: steel }} />
          Full AttnRes
        </span>
        <span className="attnres-legend-item">
          <span className="attnres-legend-swatch" style={{ background: amber, borderTop: `2px dashed ${amber}`, height: 0 }} />
          Standard PreNorm Residual
        </span>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: '14px' }}>
        {renderOscilloscope('Hidden-State Norm ‖hₗ‖₂ across depth', [
          { label: 'Standard', color: amber, dashed: true, vals: std.normCurve },
          { label: 'Full', color: steel, vals: full.normCurve },
          { label: 'Block', color: teal, vals: blk.normCurve },
        ])}
        {renderOscilloscope('Backward Gradient Balance ‖∂L/∂hₗ‖', [
          { label: 'Standard', color: amber, dashed: true, vals: std.gradCurve },
          { label: 'Full', color: steel, vals: full.gradCurve },
          { label: 'Block', color: teal, vals: blk.gradCurve },
        ])}
      </div>

      <div className="drawer-calc">
        <MathTex
          tex={`L_{${layerIdx + 1}}:\\; \\|h^{\\text{Block}}\\|_2 = ${blk.normCurve[layerIdx].toFixed(2)} \\;\\;\\text{vs.}\\;\\; \\|h^{\\text{Std}}\\|_2 = ${std.normCurve[layerIdx].toFixed(2)} \\qquad (${ATTNRES_SPECS.computeEquiv}\\text{ equivalent compute scaling})`}
        />
      </div>
    </div>
  );
};

/* ============================================================================
 * Stage 9 (BONUS): Two-Phase Computation & Online Softmax Merge
 * Input:  Phase 1 inter-block partial o_inter + Phase 2 intra-block partial b_n'
 * Visual: Two-Phase accelerator swimlane SVG (Phase 1 Parallel -> Phase 2 Online Merge)
 * Output: Merged h_l with live numerical equivalence verification (error = 0.0000)
 * ============================================================================ */
export const TwoPhaseBonusVisualizer: React.FC<{
  trace: AttnResTrace;
  tokenIdx: number;
  layerIdx: number;
  onSelectLayer: (idx: number) => void;
}> = ({ trace, tokenIdx, layerIdx, onSelectLayer }) => {
  const [phaseView, setPhaseView] = useState<'both' | 'phase1' | 'phase2'>('both');
  const [hoverSlot, setHoverSlot] = useState<number | null>(null);
  const layer = trace.modes.block.layers[layerIdx];
  const tp = layer.twoPhase;
  const errStr = tp.maxAbsError < 1e-12 ? '0.0000' : tp.maxAbsError.toExponential(1);

  return (
    <div className="stage-flow" onMouseLeave={() => setHoverSlot(null)}>
      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Input · Phase 1 Partial Output o_inter &amp; Phase 2 Intra-Block Partial</span>
          <span className="attnres-verify-badge">Max |Two-Phase − Direct| = {errStr}</span>
        </div>
        <div className="gpt-vec-stack" style={{ gap: 6 }}>
          <EllipsisVectorRow
            label="o_inter"
            values={tp.oInter[tokenIdx]}
            totalDim={ATTNRES_SPECS.dModel}
            showHeaders
            highlightSlot={hoverSlot}
            onHoverSlot={setHoverSlot}
          />
          {tp.intraSource && (
            <EllipsisVectorRow
              label={tp.intraSource.shortLabel}
              values={tp.intraSource.values[tokenIdx]}
              totalDim={ATTNRES_SPECS.dModel}
              highlightSlot={hoverSlot}
              onHoverSlot={setHoverSlot}
            />
          )}
        </div>
      </div>

      <div className="stage-visual-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">
            Two-Phase Accelerator Schedule · Block {tp.blockIdx} ({ATTNRES_SPECS.trainOverhead} train · {ATTNRES_SPECS.inferOverhead} infer)
          </span>
          <Segmented
            options={[
              { value: 'both' as const, label: 'Both Phases' },
              { value: 'phase1' as const, label: 'Phase 1' },
              { value: 'phase2' as const, label: 'Phase 2' },
            ]}
            value={phaseView}
            onChange={setPhaseView}
          />
        </div>

        <svg viewBox="0 0 740 164" className="av-plot-svg stage-svg-frame">
          <g opacity={phaseView === 'phase2' ? 0.28 : 1}>
            <rect x={12} y={12} width={336} height={140} fill="rgba(15,114,138,0.05)" stroke={teal} strokeWidth={1.2} />
            <text x={24} y={32} style={{ fontSize: 11, fontWeight: 700, fill: teal }}>
              PHASE 1 · PARALLEL INTER-BLOCK GEMM
            </text>
            <text x={24} y={48} className="av-svg-label" style={{ fontSize: 10 }}>
              Batch all {ATTNRES_SPECS.blockSize} queries against cached [{tp.interSources.map((s) => s.shortLabel).join(', ')}] once
            </text>
            <rect x={24} y={62} width={144} height={44} fill="#fff" stroke="var(--av-border-strong)" />
            <text x={96} y={81} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10.5 }}>
              Read Cache V_hist (1×)
            </text>
            <text x={96} y={96} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9.5 }}>
              One read for {ATTNRES_SPECS.blockSize} queries
            </text>
            <line x1={168} y1={84} x2={196} y2={84} stroke={teal} strokeWidth={1.4} />
            <polygon points="194,80 201,84 194,88" fill={teal} />
            <rect x={202} y={62} width={134} height={44} fill="#fff" stroke={teal} />
            <text x={269} y={81} textAnchor="middle" style={{ fontSize: 10.5, fontWeight: 600, fill: teal }}>
              (o_inter, m₁, ℓ₁)
            </text>
            <text x={269} y={96} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9.5 }}>
              m₁={tp.m1[tokenIdx].toFixed(2)}, ℓ₁={tp.l1[tokenIdx].toFixed(2)}
            </text>
            <text x={24} y={134} className="av-svg-label" style={{ fontSize: 9.5 }}>
              Decoupled wₗ allows pre-attending historical blocks before Block {tp.blockIdx} runs.
            </text>
          </g>

          <line x1={348} y1={84} x2={380} y2={84} stroke="var(--av-ink)" strokeWidth={1.6} />
          <polygon points="378,80 386,84 378,88" fill="var(--av-ink)" />

          <g opacity={phaseView === 'phase1' ? 0.28 : 1}>
            <rect x={390} y={12} width={338} height={140} fill="rgba(180,93,14,0.05)" stroke={amber} strokeWidth={1.2} strokeDasharray="4 3" />
            <text x={402} y={32} style={{ fontSize: 11, fontWeight: 700, fill: amber }}>
              PHASE 2 · ONLINE SOFTMAX MERGE
            </text>
            <text x={402} y={48} className="av-svg-label" style={{ fontSize: 10 }}>
              {tp.intraSource
                ? `Sequentially fuse incoming ${tp.intraSource.shortLabel} (s_intra = ${tp.sIntra[tokenIdx].toFixed(2)})`
                : 'Boundary slot i=0: Phase 1 output is already exact hₗ'}
            </text>
            <rect x={402} y={62} width={134} height={44} fill="#fff" stroke={amber} />
            <text x={469} y={81} textAnchor="middle" style={{ fontSize: 10.5, fontWeight: 600, fill: amber }}>
              w_inter: {(tp.alphaInterScale[tokenIdx] * 100).toFixed(1)}%
            </text>
            <text x={469} y={96} textAnchor="middle" style={{ fontSize: 10.5, fontWeight: 600, fill: amber }}>
              w_intra: {(tp.alphaIntraWeight[tokenIdx] * 100).toFixed(1)}%
            </text>
            <line x1={536} y1={84} x2={564} y2={84} stroke={amber} strokeWidth={1.4} />
            <polygon points="562,80 569,84 562,88" fill={amber} />
            <rect x={570} y={62} width={146} height={44} fill="#fff" stroke="var(--av-ink)" />
            <text x={643} y={81} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: 10.5 }}>
              Exact h_{layerIdx + 1}
            </text>
            <text x={643} y={96} textAnchor="middle" style={{ fontSize: 9.5, fill: teal, fontWeight: 600 }}>
              |Δ| = {errStr}
            </text>
            <text x={402} y={134} className="av-svg-label" style={{ fontSize: 9.5 }}>
              Cache-based PP transmits only completed block summaries bₙ across stages.
            </text>
          </g>
        </svg>

        {!tp.intraSource && (
          <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
            <button
              type="button"
              className="attnres-toggle-pill is-on"
              onClick={() => onSelectLayer(Math.min(ATTNRES_SPECS.nSublayers - 1, layerIdx + 1))}
            >
              Switch to L{Math.min(ATTNRES_SPECS.nSublayers, layerIdx + 2)} to see active Phase 2 merge →
            </button>
          </div>
        )}
      </div>

      <div className="stage-io-block">
        <div className="drawer-section-head">
          <span className="av-readout-label">Output · Online-Merged Hidden State h_{layerIdx + 1}</span>
        </div>
        <EllipsisVectorRow
          label={`h_${layerIdx + 1}`}
          values={tp.mergedOutput[tokenIdx]}
          totalDim={ATTNRES_SPECS.dModel}
          showHeaders
          highlightSlot={hoverSlot}
          onHoverSlot={setHoverSlot}
          accentLabel
        />
      </div>
    </div>
  );
};
