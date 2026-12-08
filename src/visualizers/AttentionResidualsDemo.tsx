import React, { useMemo, useState } from 'react';
import {
  Axes,
  Curve,
  DistributionBars,
  MatrixHeatmap,
  MetricStrip,
  Plot2D,
  Readout,
  ReadoutGroup,
  SWISS_INSTRUMENT_TOKENS,
  Segmented,
  Slider,
  VizFrame,
} from '../lib';

type ArchMode = 'standard' | 'full' | 'block';
type ActId = 'architecture' | 'dilution' | 'matrix';

const TOTAL_LAYERS = 12; // v0 (Embed) + L1..L12
const SVG_W = 840;
const SVG_H = 290;

/**
 * Deterministic, realistic depth-attention logit model inspired by Kimi's AttnRes findings:
 * - Zero-init (wNorm = 0) yields exact uniform weights 1/m
 * - As wNorm -> 1, layers develop strong anchor to Embed (v0), local recency, and selective mid-depth skip.
 */
function computeDepthWeights(
  targetLayer: number,
  sourceCount: number,
  wNorm: number,
  isBlockMode: boolean
): number[] {
  if (sourceCount <= 0) return [];
  const logits: number[] = [];
  for (let i = 0; i < sourceCount; i++) {
    const isEmbed = i === 0;
    const dist = sourceCount - 1 - i; // 0 = most recent source
    const recency = Math.exp(-dist * (isBlockMode ? 0.65 : 0.42)) * 2.1;
    const embedAnchor = isEmbed ? 1.55 + 0.04 * targetLayer : 0;
    const midSkip =
      !isEmbed && dist >= 2
        ? 0.55 * Math.sin(targetLayer * 0.9 + i * 1.35) + 0.35
        : 0;
    const raw = (recency + embedAnchor + midSkip) * wNorm;
    logits.push(raw);
  }
  const max = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

export const AttentionResidualsDemo: React.FC = () => {
  const [act, setAct] = useState<ActId>('architecture');
  const [mode, setMode] = useState<ArchMode>('block');
  const [targetLayer, setTargetLayer] = useState<number>(10); // 1..12
  const [numBlocks, setNumBlocks] = useState<number>(4); // 2..6
  const [wNorm, setWNorm] = useState<number>(0.85); // 0 = zero-init, 1 = trained

  // Act 2 state
  const [simDepth, setSimDepth] = useState<number>(48);
  const [curveView, setCurveView] = useState<'norm' | 'share'>('norm');

  // Act 3 hover state
  const [hoveredSource, setHoveredSource] = useState<number | null>(null);

  const strokes = SWISS_INSTRUMENT_TOKENS.strokes;
  const layersPerBlock = Math.ceil(TOTAL_LAYERS / numBlocks);

  // Compute block assignments for L1..L12 (0-indexed block id)
  const blockOfLayer = (layerIdx: number) => Math.floor((layerIdx - 1) / layersPerBlock);
  const activeBlock = blockOfLayer(targetLayer);

  // Source weights for the active targetLayer
  const routingInfo = useMemo(() => {
    if (mode === 'standard') {
      const weights = Array.from({ length: targetLayer }, () => 1 / targetLayer);
      return {
        labels: Array.from({ length: targetLayer }, (_, i) => (i === 0 ? 'v₀' : `v${i}`)),
        weights,
        activeSourceCount: targetLayer,
        intraBlockSources: [] as number[],
      };
    }

    if (mode === 'full') {
      const weights = computeDepthWeights(targetLayer, targetLayer, wNorm, false);
      return {
        labels: Array.from({ length: targetLayer }, (_, i) => (i === 0 ? 'v₀' : `v${i}`)),
        weights,
        activeSourceCount: targetLayer,
        intraBlockSources: [] as number[],
      };
    }

    // Block AttnRes: attends over v0 + completed previous block summaries (B1..B_{activeBlock})
    // plus local intra-block additive partial sum
    const prevBlockCount = activeBlock; // blocks 0 .. activeBlock-1 are complete
    const sourceCount = 1 + prevBlockCount; // v0 + completed blocks
    const blockStartLayer = activeBlock * layersPerBlock + 1;
    const intraBlockSources: number[] = [];
    for (let l = blockStartLayer; l < targetLayer; l++) {
      intraBlockSources.push(l);
    }

    const totalSources = intraBlockSources.length > 0 ? sourceCount + 1 : sourceCount;
    const weights = computeDepthWeights(targetLayer, totalSources, wNorm, true);
    const labels: string[] = ['v₀'];
    for (let b = 0; b < prevBlockCount; b++) {
      labels.push(`B${b + 1}`);
    }
    if (intraBlockSources.length > 0) {
      labels.push(`B${activeBlock + 1}*`);
    }

    return {
      labels,
      weights,
      activeSourceCount: totalSources,
      intraBlockSources,
    };
  }, [mode, targetLayer, wNorm, activeBlock, layersPerBlock]);

  // Act 2 curves: PreNorm vs AttnRes norm & early-layer share across depth
  const dilutionData = useMemo(() => {
    const preNormCurve: [number, number][] = [];
    const attnResCurve: [number, number][] = [];
    const preShareCurve: [number, number][] = [];
    const attnShareCurve: [number, number][] = [];

    for (let l = 1; l <= simDepth; l++) {
      // Standard PreNorm: hidden norm grows ~ sqrt(1 + 0.65*l) + 0.08*l (super-sqrt drift in deep LLMs)
      const pnNorm = Math.sqrt(1 + 0.72 * l) + 0.055 * l;
      // AttnRes: bounded convex combination over RMS-stabilized keys
      const arNorm = 1.25 + 0.22 * Math.log1p(l) * (1 - 0.35 * wNorm) + 0.06 * Math.sin(l * 0.45);
      preNormCurve.push([l, pnNorm]);
      attnResCurve.push([l, arNorm]);

      // Relative contribution share of Embed v0
      const pnShare = 1 / (1 + 0.85 * l);
      const arShare = Math.min(0.65, 0.16 + 0.22 * wNorm + 0.12 / Math.sqrt(l));
      preShareCurve.push([l, pnShare]);
      attnShareCurve.push([l, arShare]);
    }
    return { preNormCurve, attnResCurve, preShareCurve, attnShareCurve };
  }, [simDepth, wNorm]);

  // Act 3 matrix (8 target layers x 8 source positions for crisp readability)
  const matrixData = useMemo(() => {
    const size = 8;
    const rowLabels = Array.from({ length: size }, (_, i) => `L${i + 1}`);
    const colLabels = Array.from({ length: size }, (_, i) => (i === 0 ? 'v₀' : `v${i}`));
    const values: number[][] = [];
    for (let r = 0; r < size; r++) {
      const layer = r + 1;
      const w =
        mode === 'standard'
          ? Array.from({ length: layer }, () => 1 / layer)
          : computeDepthWeights(layer, layer, wNorm, false);
      const row = Array.from({ length: size }, (_, c) => (c < layer ? w[c] : 0));
      values.push(row);
    }
    return { rowLabels, colLabels, values };
  }, [mode, wNorm]);

  const nodeX = (idx: number) => 52 + idx * ((SVG_W - 104) / TOTAL_LAYERS);
  const baselineY = 212;

  const memoryRatio =
    mode === 'standard'
      ? 'O(d)'
      : mode === 'full'
        ? `O(L·d) = ${TOTAL_LAYERS}d`
        : `O(N·d) = ${numBlocks}d`;

  const overheadText =
    mode === 'standard'
      ? 'Baseline (0%)'
      : mode === 'full'
        ? 'High PP Comm.'
        : '< 4% Train · < 2% Infer';

  const activeMatrixRow = Math.min(7, targetLayer - 1);

  return (
    <VizFrame
      title="Attention Residuals"
      formula={mode === 'standard' ? 'h_l = Σ v_i' : 'h_l = Σ softmax(w_lᵀ·RMSNorm(v_i)) · v_i'}
      headerRight={
        <Segmented
          options={[
            { value: 'architecture', label: 'Routing' },
            { value: 'dilution', label: 'Norm & Dilution' },
            { value: 'matrix', label: 'Depth Matrix' },
          ]}
          value={act}
          onChange={setAct}
        />
      }
      toolbarLeft={
        act === 'architecture' ? (
          <>
            <Segmented
              options={[
                { value: 'standard', label: 'PreNorm' },
                { value: 'full', label: 'Full AttnRes' },
                { value: 'block', label: 'Block AttnRes' },
              ]}
              value={mode}
              onChange={setMode}
            />
            {mode === 'block' && (
              <Slider
                label="N"
                value={numBlocks}
                min={2}
                max={6}
                step={1}
                onChange={setNumBlocks}
              />
            )}
            {mode !== 'standard' && (
              <Slider
                label="‖w_l‖"
                value={wNorm}
                min={0}
                max={1}
                step={0.05}
                format={(v) => (v === 0 ? '0.00 (Zero-Init)' : v.toFixed(2))}
                onChange={setWNorm}
              />
            )}
          </>
        ) : act === 'dilution' ? (
          <>
            <Segmented
              options={[
                { value: 'norm', label: '‖h_l‖' },
                { value: 'share', label: 'Share(v₀)' },
              ]}
              value={curveView}
              onChange={setCurveView}
            />
            <Slider
              label="L"
              value={simDepth}
              min={8}
              max={64}
              step={2}
              onChange={setSimDepth}
            />
          </>
        ) : (
          <>
            <Segmented
              options={[
                { value: 'standard', label: 'Uniform' },
                { value: 'full', label: 'AttnRes' },
              ]}
              value={mode === 'standard' ? 'standard' : 'full'}
              onChange={(v) => setMode(v)}
            />
            {mode !== 'standard' && (
              <Slider
                label="‖w_l‖"
                value={wNorm}
                min={0}
                max={1}
                step={0.05}
                onChange={setWNorm}
              />
            )}
          </>
        )
      }
      toolbarRight={
        <ReadoutGroup>
          <Readout label="Target" value={`L${targetLayer}`} accent="primary" />
          <Readout label="Mem" value={memoryRatio} />
        </ReadoutGroup>
      }
    >
      {/* ACT 01: Depth Routing Diagram */}
      {act === 'architecture' && (
        <div>
          <svg viewBox={`0 0 ${SVG_W} ${SVG_H}`} className="av-plot-svg">
            {/* Block enclosures when in Block AttnRes mode */}
            {mode === 'block' &&
              Array.from({ length: numBlocks }, (_, bIdx) => {
                const startL = bIdx * layersPerBlock + 1;
                const endL = Math.min(TOTAL_LAYERS, (bIdx + 1) * layersPerBlock);
                if (startL > TOTAL_LAYERS) return null;
                const x1 = nodeX(startL) - 22;
                const x2 = nodeX(endL) + 22;
                const isCurrent = bIdx === activeBlock;
                return (
                  <g key={`blk-${bIdx}`}>
                    <rect
                      x={x1}
                      y={baselineY - 26}
                      width={x2 - x1}
                      height={74}
                      fill={isCurrent ? 'var(--av-surface)' : 'transparent'}
                      stroke={isCurrent ? 'var(--av-accent-primary)' : 'var(--av-border-strong)'}
                      strokeWidth={isCurrent ? 1.2 : 0.9}
                      strokeDasharray={isCurrent ? undefined : '3 3'}
                    />
                    <text
                      x={(x1 + x2) / 2}
                      y={baselineY + 62}
                      textAnchor="middle"
                      className="av-svg-label"
                      style={{
                        fill: isCurrent ? 'var(--av-accent-primary)' : 'var(--av-ink-subtle)',
                      }}
                    >
                      Block {bIdx + 1}
                    </text>
                  </g>
                );
              })}

            {/* Depth spine */}
            <line
              x1={nodeX(0)}
              y1={baselineY}
              x2={nodeX(TOTAL_LAYERS)}
              y2={baselineY}
              stroke="var(--av-border)"
              strokeWidth={1}
            />

            {/* Routing Arcs */}
            {mode !== 'block' &&
              routingInfo.weights.map((w, srcIdx) => {
                const x1 = nodeX(srcIdx);
                const x2 = nodeX(targetLayer);
                const midX = (x1 + x2) / 2;
                const span = targetLayer - srcIdx;
                const peakY = baselineY - 28 - span * 13.5;
                const isStandard = mode === 'standard';
                return (
                  <path
                    key={`arc-${srcIdx}`}
                    d={`M ${x1} ${baselineY - 9} Q ${midX} ${peakY} ${x2} ${baselineY - 9}`}
                    fill="none"
                    stroke={isStandard ? 'var(--av-accent-secondary)' : 'var(--av-accent-primary)'}
                    strokeWidth={
                      isStandard
                        ? 1.35
                        : Math.max(strokes.fine, w * strokes.bold * 3.8)
                    }
                    strokeDasharray={isStandard ? '4 3' : undefined}
                    opacity={isStandard ? 0.55 : Math.max(0.14, Math.min(0.95, w * 2.4))}
                  />
                );
              })}

            {/* Block AttnRes: Inter-block attention arcs + Intra-block additive path */}
            {mode === 'block' && (
              <g>
                {/* v0 -> target */}
                {(() => {
                  const w0 = routingInfo.weights[0] ?? 0;
                  const x1 = nodeX(0);
                  const x2 = nodeX(targetLayer);
                  const peakY = baselineY - 36 - targetLayer * 13;
                  return (
                    <path
                      d={`M ${x1} ${baselineY - 9} Q ${(x1 + x2) / 2} ${peakY} ${x2} ${baselineY - 9}`}
                      fill="none"
                      stroke="var(--av-accent-primary)"
                      strokeWidth={Math.max(strokes.fine, w0 * strokes.bold * 3.8)}
                      opacity={Math.max(0.18, Math.min(0.95, w0 * 2.2))}
                    />
                  );
                })()}

                {/* Previous completed block summaries -> target */}
                {Array.from({ length: activeBlock }, (_, bIdx) => {
                  const summaryLayer = Math.min(TOTAL_LAYERS, (bIdx + 1) * layersPerBlock);
                  const w = routingInfo.weights[bIdx + 1] ?? 0;
                  const x1 = nodeX(summaryLayer);
                  const x2 = nodeX(targetLayer);
                  const span = targetLayer - summaryLayer;
                  const peakY = baselineY - 34 - span * 13;
                  return (
                    <g key={`barc-${bIdx}`}>
                      <path
                        d={`M ${x1} ${baselineY - 9} Q ${(x1 + x2) / 2} ${peakY} ${x2} ${baselineY - 9}`}
                        fill="none"
                        stroke="var(--av-accent-primary)"
                        strokeWidth={Math.max(strokes.fine, w * strokes.bold * 3.8)}
                        opacity={Math.max(0.18, Math.min(0.95, w * 2.2))}
                      />
                      <circle
                        cx={x1}
                        cy={baselineY - 14}
                        r={3}
                        fill="var(--av-accent-primary)"
                      />
                    </g>
                  );
                })}

                {/* Intra-block local additive chain */}
                {routingInfo.intraBlockSources.map((srcL) => {
                  const x1 = nodeX(srcL);
                  const x2 = nodeX(srcL + 1);
                  return (
                    <line
                      key={`intra-${srcL}`}
                      x1={x1 + 8}
                      y1={baselineY}
                      x2={x2 - 8}
                      y2={baselineY}
                      stroke="var(--av-accent-secondary)"
                      strokeWidth={strokes.bold}
                    />
                  );
                })}
              </g>
            )}

            {/* Nodes: v0 (Embed) + L1..L12 */}
            {Array.from({ length: TOTAL_LAYERS + 1 }, (_, idx) => {
              const cx = nodeX(idx);
              const isEmbed = idx === 0;
              const isTarget = idx === targetLayer;
              const isFuture = idx > targetLayer;
              return (
                <g
                  key={`node-${idx}`}
                  transform={`translate(${cx}, ${baselineY})`}
                  style={{ cursor: isEmbed ? 'default' : 'pointer' }}
                  onClick={() => {
                    if (!isEmbed) setTargetLayer(idx);
                  }}
                >
                  <rect
                    x={isTarget ? -9 : -7}
                    y={isTarget ? -9 : -7}
                    width={isTarget ? 18 : 14}
                    height={isTarget ? 18 : 14}
                    fill={
                      isTarget
                        ? 'var(--av-accent-primary)'
                        : isEmbed
                          ? 'var(--av-ink)'
                          : 'var(--av-canvas-bg)'
                    }
                    stroke={
                      isTarget
                        ? 'var(--av-accent-primary)'
                        : isFuture
                          ? 'var(--av-border-strong)'
                          : 'var(--av-ink)'
                    }
                    strokeWidth={isTarget ? 1.8 : 1.2}
                    opacity={isFuture ? 0.45 : 1}
                  />
                  <text
                    y={26}
                    textAnchor="middle"
                    className={isTarget ? 'av-svg-label-strong' : 'av-svg-label'}
                    style={{
                      fill: isTarget
                        ? 'var(--av-accent-primary)'
                        : isFuture
                          ? 'var(--av-ink-subtle)'
                          : 'var(--av-ink)',
                    }}
                  >
                    {isEmbed ? 'v₀' : `L${idx}`}
                  </text>
                </g>
              );
            })}

            {/* Top-left crisp legend annotation */}
            <text x={24} y={26} className="av-svg-label-strong">
              {mode === 'standard'
                ? 'STANDARD PRENORM · 固定权重累加 (h_l = Σ v_i)'
                : mode === 'full'
                  ? 'FULL ATTNRES · 全深度 Softmax 选择性聚合'
                  : `BLOCK ATTNRES · 块内局部累加（琥珀）+ 块间 Softmax 注意力（示波青）`}
            </text>
          </svg>

          <MetricStrip
            items={[
              {
                label: 'Active Sources (L' + targetLayer + ')',
                value: routingInfo.activeSourceCount,
                note:
                  mode === 'block'
                    ? `v₀ + ${activeBlock} 个历史块摘要${routingInfo.intraBlockSources.length > 0 ? ' + 块内残差' : ''}`
                    : `全部前序 ${targetLayer} 个子层`,
                accent: 'primary',
              },
              {
                label: 'Memory Complexity',
                value: memoryRatio,
                note:
                  mode === 'block'
                    ? `相比 Full 节省 ${Math.round((1 - numBlocks / TOTAL_LAYERS) * 100)}% 深度缓存`
                    : mode === 'full'
                      ? '随网络深度 L 线性增长'
                      : '仅保留单份累加状态',
                accent: mode === 'full' ? 'secondary' : 'none',
              },
              {
                label: 'Top Attended Source',
                value: (() => {
                  let best = 0;
                  routingInfo.weights.forEach((w, i) => {
                    if (w > routingInfo.weights[best]) best = i;
                  });
                  return `${routingInfo.labels[best]} (${(routingInfo.weights[best] * 100).toFixed(0)}%)`;
                })(),
                note:
                  mode === 'standard'
                    ? '所有历史层被迫均等稀释'
                    : wNorm === 0
                      ? '零初始化 → 精确均匀分布'
                      : '输入相关的动态深度路由',
                accent: 'tertiary',
              },
              {
                label: 'System Overhead',
                value: overheadText,
                note: 'Kimi Linear 48B 实测指标',
              },
            ]}
          />
        </div>
      )}

      {/* ACT 02: PreNorm Dilution & Norm Growth */}
      {act === 'dilution' && (
        <div>
          <Plot2D
            width={800}
            height={380}
            domainX={[0, simDepth + 2]}
            domainY={curveView === 'norm' ? [0, 12.5] : [0, 0.72]}
          >
            <Axes
              labelX="Layer Depth l"
              labelY={curveView === 'norm' ? '‖h_l‖' : 'Share(v₀)'}
              tickStep={curveView === 'norm' ? 8 : 8}
              showTicks={false}
            />
            <Curve
              points={
                curveView === 'norm'
                  ? dilutionData.preNormCurve
                  : dilutionData.preShareCurve
              }
              color="secondary"
              strokeWidth={strokes.main}
              dashed
              highlightEnd
            />
            <Curve
              points={
                curveView === 'norm'
                  ? dilutionData.attnResCurve
                  : dilutionData.attnShareCurve
              }
              color="primary"
              strokeWidth={strokes.bold}
              highlightEnd
            />
          </Plot2D>

          <MetricStrip
            items={[
              {
                label: `PreNorm @ L${simDepth}`,
                value:
                  curveView === 'norm'
                    ? `‖h‖ = ${dilutionData.preNormCurve[simDepth - 1][1].toFixed(2)}`
                    : `${(dilutionData.preShareCurve[simDepth - 1][1] * 100).toFixed(1)}%`,
                note: curveView === 'norm' ? '随深度持续膨胀 O(L)' : '浅层表征被严重稀释',
                accent: 'secondary',
              },
              {
                label: `AttnRes @ L${simDepth}`,
                value:
                  curveView === 'norm'
                    ? `‖h‖ = ${dilutionData.attnResCurve[simDepth - 1][1].toFixed(2)}`
                    : `${(dilutionData.attnShareCurve[simDepth - 1][1] * 100).toFixed(1)}%`,
                note: curveView === 'norm' ? '有界、平稳的隐状态量级' : '深层仍可按需直连浅层',
                accent: 'primary',
              },
              {
                label: 'Gradient Flow',
                value: 'Uniform',
                note: '深度方向梯度分布更均衡',
                accent: 'tertiary',
              },
            ]}
          />
        </div>
      )}

      {/* ACT 03: Depth Attention Matrix */}
      {act === 'matrix' && (
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'minmax(0, 1fr) minmax(0, 1fr)',
          }}
        >
          <div style={{ padding: '20px 24px', borderRight: '1px solid var(--av-border)' }}>
            <MatrixHeatmap
              title="Causal Depth Attention Matrix α_{i → l}"
              rowLabels={matrixData.rowLabels}
              colLabels={matrixData.colLabels}
              values={matrixData.values}
              activeRow={activeMatrixRow}
              onSelectCell={(r) => setTargetLayer(r + 1)}
              onHoverCell={(_, c) => setHoveredSource(c)}
            />
          </div>
          <div style={{ padding: '20px 24px' }}>
            <DistributionBars
              title={`Layer L${activeMatrixRow + 1} Incoming Depth Weights`}
              items={matrixData.colLabels
                .slice(0, activeMatrixRow + 1)
                .map((label, idx) => ({
                  label,
                  value: matrixData.values[activeMatrixRow][idx],
                  accent: idx === 0 ? 'secondary' : 'primary',
                }))}
              highlightedIndex={hoveredSource}
              onHoverIndex={setHoveredSource}
            />
          </div>
        </div>
      )}
    </VizFrame>
  );
};
