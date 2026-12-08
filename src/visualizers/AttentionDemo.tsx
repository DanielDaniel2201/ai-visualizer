import React, { useMemo, useState } from 'react';
import {
  DistributionBars,
  MatrixHeatmap,
  Readout,
  ReadoutGroup,
  SWISS_INSTRUMENT_TOKENS,
  Scrubber,
  Slider,
  VizFrame,
} from '../lib';

const TOKENS = ['The', 'matrix', 'maps', 'space', 'into', 'meaning'];

const RAW_LOGITS: number[][] = [
  [1.1, 1.9, 0.2, 0.3, 0.1, 0.4],
  [0.6, 1.7, 1.4, 0.9, 0.2, 1.2],
  [0.2, 1.8, 1.0, 1.9, 0.7, 1.5],
  [0.1, 1.3, 1.5, 1.8, 0.6, 1.4],
  [0.2, 0.4, 1.1, 1.4, 0.8, 2.0],
  [0.3, 1.6, 1.3, 1.9, 0.8, 1.7],
];

function softmax(row: number[], temperature: number): number[] {
  const scaled = row.map((v) => v / temperature);
  const max = Math.max(...scaled);
  const exps = scaled.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

const WIDTH = 800;
const ARC_HEIGHT = 215;

export const AttentionDemo: React.FC = () => {
  const [queryIdx, setQueryIdx] = useState(2);
  const [temperature, setTemperature] = useState(0.75);
  const [hoveredKey, setHoveredKey] = useState<number | null>(null);

  const matrix = useMemo(() => RAW_LOGITS.map((r) => softmax(r, temperature)), [temperature]);
  const weights = matrix[queryIdx];
  const entropy = useMemo(
    () => -weights.reduce((acc, p) => acc + (p > 1e-6 ? p * Math.log2(p) : 0), 0),
    [weights]
  );

  const tokenX = (idx: number) => 86 + idx * ((WIDTH - 172) / (TOKENS.length - 1));
  const baselineY = 166;
  const strokes = SWISS_INSTRUMENT_TOKENS.strokes;

  return (
    <VizFrame
      toolbarLeft={
        <>
          <Slider
            label="τ"
            value={temperature}
            min={0.25}
            max={2.2}
            step={0.05}
            onChange={setTemperature}
          />
          <span className="av-mono" style={{ fontSize: 12, color: 'var(--av-ink-muted)' }}>
            τ = <Scrubber value={temperature} min={0.25} max={2.2} step={0.05} onChange={setTemperature} />
          </span>
        </>
      }
      toolbarRight={
        <ReadoutGroup>
          <Readout label="Query" value={`"${TOKENS[queryIdx]}"`} accent="primary" />
          <Readout label="H" value={`${entropy.toFixed(2)} bits`} />
        </ReadoutGroup>
      }
    >
      <svg viewBox={`0 0 ${WIDTH} ${ARC_HEIGHT}`} className="av-plot-svg">
        <line
          x1={52}
          y1={baselineY}
          x2={WIDTH - 52}
          y2={baselineY}
          stroke="var(--av-border-strong)"
          strokeWidth={strokes.fine}
        />

        {TOKENS.map((_, kIdx) => {
          const w = weights[kIdx];
          const x1 = tokenX(queryIdx);
          const x2 = tokenX(kIdx);
          const midX = (x1 + x2) / 2;
          const dist = Math.abs(kIdx - queryIdx);
          const isHighlighted = hoveredKey === null || hoveredKey === kIdx;

          if (kIdx === queryIdx) {
            return (
              <path
                key={`arc-${kIdx}`}
                d={`M ${x1 - 10} ${baselineY - 12} C ${x1 - 24} ${baselineY - 68}, ${x1 + 24} ${baselineY - 68}, ${x1 + 10} ${baselineY - 12}`}
                fill="none"
                stroke="var(--av-accent-secondary)"
                strokeWidth={Math.max(strokes.fine, w * strokes.bold * 3.0)}
                opacity={isHighlighted ? Math.max(0.2, w * 1.5) : 0.1}
              />
            );
          }

          const arcPeak = baselineY - 38 - dist * 24;
          return (
            <path
              key={`arc-${kIdx}`}
              d={`M ${x1} ${baselineY - 10} Q ${midX} ${arcPeak} ${x2} ${baselineY - 10}`}
              fill="none"
              stroke="var(--av-accent-primary)"
              strokeWidth={Math.max(strokes.fine, w * strokes.bold * 3.3)}
              strokeLinecap="round"
              opacity={isHighlighted ? Math.max(0.14, Math.min(0.95, w * 1.85)) : 0.08}
            />
          );
        })}

        {TOKENS.map((tok, idx) => {
          const cx = tokenX(idx);
          const isQuery = idx === queryIdx;
          const w = weights[idx];
          return (
            <g
              key={tok}
              transform={`translate(${cx}, ${baselineY})`}
              style={{ cursor: 'pointer' }}
              onClick={() => setQueryIdx(idx)}
              onMouseEnter={() => setHoveredKey(idx)}
              onMouseLeave={() => setHoveredKey(null)}
            >
              <circle
                r={isQuery ? 6.5 : 4.5}
                fill={isQuery ? 'var(--av-accent-primary)' : 'var(--av-canvas-bg)'}
                stroke={isQuery ? 'var(--av-accent-primary)' : 'var(--av-ink)'}
                strokeWidth={strokes.main}
              />
              <text
                y={24}
                textAnchor="middle"
                style={{
                  fontSize: '12.5px',
                  fontWeight: isQuery ? 600 : 400,
                  fill: isQuery ? 'var(--av-accent-primary)' : 'var(--av-ink)',
                }}
              >
                {tok}
              </text>
              <text y={40} textAnchor="middle" className="av-svg-label">
                {(w * 100).toFixed(0)}%
              </text>
            </g>
          );
        })}
      </svg>

      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'minmax(0, 1.15fr) minmax(0, 0.85fr)',
          borderTop: '1px solid var(--av-border)',
        }}
      >
        <div style={{ padding: '18px 22px', borderRight: '1px solid var(--av-border)' }}>
          <DistributionBars
            title={`α(q = "${TOKENS[queryIdx]}", k) Distribution`}
            items={TOKENS.map((tok, idx) => ({
              label: tok,
              value: weights[idx],
              accent: idx === queryIdx ? 'secondary' : 'primary',
            }))}
            highlightedIndex={hoveredKey}
            onHoverIndex={setHoveredKey}
          />
        </div>
        <div style={{ padding: '18px 22px' }}>
          <MatrixHeatmap
            title="Attention Matrix A = softmax(QKᵀ / τ)"
            rowLabels={TOKENS}
            colLabels={TOKENS.map((t) => t.slice(0, 3))}
            values={matrix}
            activeRow={queryIdx}
            onSelectCell={(r) => setQueryIdx(r)}
            onHoverCell={(_, c) => setHoveredKey(c)}
          />
        </div>
      </div>
    </VizFrame>
  );
};
