import React, { useMemo, useState } from 'react';
import { activationFill } from './VerticalBackbone';
import { ForwardTrace } from './engine';

const CHUNK_TINTS = [
  { bg: 'rgba(15, 114, 138, 0.16)', border: 'rgba(15, 114, 138, 0.45)', fg: '#0B5567' },
  { bg: 'rgba(180, 93, 14, 0.16)', border: 'rgba(180, 93, 14, 0.45)', fg: '#8A4609' },
  { bg: 'rgba(62, 107, 150, 0.16)', border: 'rgba(62, 107, 150, 0.45)', fg: '#2C5073' },
  { bg: 'rgba(74, 107, 93, 0.17)', border: 'rgba(74, 107, 93, 0.45)', fg: '#365246' },
  { bg: 'rgba(109, 76, 125, 0.16)', border: 'rgba(109, 76, 125, 0.45)', fg: '#533860' },
];

// Display slots representing 1, 2, 3, ..., 768
const DISPLAY_DIMS = [
  { slotIdx: 0, vecIdx: 0, label: '1' },
  { slotIdx: 1, vecIdx: 1, label: '2' },
  { slotIdx: 2, vecIdx: 2, label: '3' },
  { slotIdx: 3, vecIdx: 7, label: '768' },
] as const;

function deterministicRow(seed: number, len = 8): number[] {
  let a = (seed * 2654435761) >>> 0;
  const out: number[] = [];
  for (let i = 0; i < len; i++) {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    const u = ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    out.push((u - 0.5) * 1.9);
  }
  return out;
}

interface LookupRowItem {
  kind: 'row' | 'ellipsis';
  rowLabel?: string;
  values?: number[];
  active?: boolean;
}

interface LookupDiagramProps {
  title: string;
  dims: string;
  indexBadge: string;
  accent: 'primary' | 'tertiary';
  rows: LookupRowItem[];
  extractedValues: number[];
  hoverSlot: number;
  onHoverSlot: (slot: number) => void;
}

const LookupDiagram: React.FC<LookupDiagramProps> = ({
  title,
  dims,
  indexBadge,
  accent,
  rows,
  extractedValues,
  hoverSlot,
  onHoverSlot,
}) => {
  const accentVar = accent === 'primary' ? 'var(--av-accent-primary)' : 'var(--av-accent-tertiary)';
  const rowH = 20;
  const ellH = 14;

  let curY = 28;
  const layout = rows.map((r) => {
    const h = r.kind === 'ellipsis' ? ellH : rowH;
    const y = curY;
    curY += h + 2;
    return { ...r, y, h };
  });
  const tableBottom = curY + 4;
  const activeItem = layout.find((r) => r.active);
  const activeMidY = activeItem ? activeItem.y + activeItem.h / 2 : 66;

  const svgW = 560;
  const svgH = Math.max(134, tableBottom + 10);
  const tableX = 104;
  const tableW = 166;
  const outX = 306;

  // Matrix column x-offsets inside table: 1, 2, 3, ..., 768
  const matCellX = [tableX + 46, tableX + 70, tableX + 94, tableX + 138];
  const matCellW = 21;

  // Extracted horizontal 1D row vector x-offsets: 1, 2, 3, ..., 768
  const vecCellW = 50;
  const vecCellX = [0, 52, 104, 186];

  return (
    <div className="embed-lookup-block">
      <div className="drawer-section-head">
        <span className="av-readout-label">{title}</span>
        <span className="av-mono" style={{ fontSize: 11, color: 'var(--av-ink-subtle)' }}>
          {dims}
        </span>
      </div>

      <svg viewBox={`0 0 ${svgW} ${svgH}`} className="av-plot-svg">
        <defs>
          <marker
            id={`emb-arr-${accent}`}
            viewBox="0 0 8 8"
            refX="7"
            refY="4"
            markerWidth="5.5"
            markerHeight="5.5"
            orient="auto"
          >
            <path d="M 0 1 L 7 4 L 0 7 z" fill={accentVar} />
          </marker>
        </defs>

        {/* Left Index Badge */}
        <g transform={`translate(6, ${activeMidY - 13})`}>
          <rect
            x={0}
            y={0}
            width={68}
            height={26}
            fill="var(--av-bg)"
            stroke={accentVar}
            strokeWidth={1.3}
          />
          <text
            x={34}
            y={16.5}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fill: accentVar, fontSize: 11 }}
          >
            {indexBadge}
          </text>
        </g>

        {/* Arrow: Index -> Active Row */}
        <line
          x1={74}
          y1={activeMidY}
          x2={tableX - 4}
          y2={activeMidY}
          stroke={accentVar}
          strokeWidth={1.5}
          markerEnd={`url(#emb-arr-${accent})`}
        />

        {/* Matrix Container */}
        <rect
          x={tableX}
          y={20}
          width={tableW}
          height={tableBottom - 20}
          fill="var(--av-surface)"
          fillOpacity={0.55}
          stroke="var(--av-border-strong)"
          strokeWidth={1}
        />

        {/* Matrix column headers: 1 2 3 ... 768 */}
        {DISPLAY_DIMS.map((d, idx) => (
          <text
            key={d.label}
            x={matCellX[idx] + matCellW / 2}
            y={14}
            textAnchor="middle"
            className="av-svg-label"
            style={{ fontSize: 9 }}
          >
            {d.label}
          </text>
        ))}
        <text x={tableX + 127} y={14} textAnchor="middle" className="av-svg-label" style={{ fontSize: 9 }}>
          …
        </text>

        {/* Matrix Rows */}
        {layout.map((item, idx) => {
          if (item.kind === 'ellipsis') {
            return (
              <text
                key={`e-${idx}`}
                x={tableX + tableW / 2 + 12}
                y={item.y + 10}
                textAnchor="middle"
                className="av-svg-label"
                style={{ fontSize: 11 }}
              >
                ⋮
              </text>
            );
          }

          const vals = item.values ?? [];

          return (
            <g key={`r-${idx}`} opacity={item.active ? 1 : 0.42}>
              {item.active && (
                <rect
                  x={tableX + 1}
                  y={item.y - 1}
                  width={tableW - 2}
                  height={item.h + 2}
                  fill="var(--av-bg)"
                  stroke={accentVar}
                  strokeWidth={1.3}
                />
              )}
              <text
                x={tableX + 40}
                y={item.y + 13.5}
                textAnchor="end"
                className={item.active ? 'av-svg-label-strong' : 'av-svg-label'}
                style={{
                  fontSize: 9.5,
                  fill: item.active ? accentVar : 'var(--av-ink-subtle)',
                }}
              >
                {item.rowLabel}
              </text>

              {DISPLAY_DIMS.map((d, sIdx) => {
                const v = vals[d.vecIdx] ?? 0;
                const { color, opacity } = activationFill(v);
                return (
                  <rect
                    key={d.label}
                    x={matCellX[sIdx]}
                    y={item.y + 3}
                    width={matCellW}
                    height={item.h - 6}
                    fill={color}
                    fillOpacity={item.active ? opacity : opacity * 0.55}
                    stroke={item.active && sIdx === hoverSlot ? 'var(--av-ink)' : 'none'}
                    strokeWidth={0.9}
                  />
                );
              })}

              <text
                x={tableX + 127}
                y={item.y + 13}
                textAnchor="middle"
                className="av-svg-label"
                style={{ fontSize: 10 }}
              >
                …
              </text>
            </g>
          );
        })}

        {/* Arrow: Active Row -> Extracted 1D Row Vector */}
        <line
          x1={tableX + tableW}
          y1={activeMidY}
          x2={outX - 4}
          y2={activeMidY}
          stroke={accentVar}
          strokeWidth={1.5}
          markerEnd={`url(#emb-arr-${accent})`}
        />

        {/* Extracted Horizontal 1D Row Vector: [ 1 | 2 | 3 | ... | 768 ] */}
        <g transform={`translate(${outX}, ${activeMidY - 14})`}>
          {DISPLAY_DIMS.map((d, sIdx) => {
            const v = extractedValues[d.vecIdx];
            const { color, opacity } = activationFill(v);
            const isHi = sIdx === hoverSlot;
            const x = vecCellX[sIdx];
            return (
              <g
                key={d.label}
                transform={`translate(${x}, 0)`}
                style={{ cursor: 'default' }}
                onMouseEnter={() => onHoverSlot(sIdx)}
              >
                <text
                  x={vecCellW / 2}
                  y={-5}
                  textAnchor="middle"
                  className={isHi ? 'av-svg-label-strong' : 'av-svg-label'}
                  style={{ fontSize: 9.5, fill: isHi ? accentVar : 'var(--av-ink-subtle)' }}
                >
                  {d.label}
                </text>
                <rect
                  x={0}
                  y={0}
                  width={vecCellW}
                  height={28}
                  fill={color}
                  fillOpacity={opacity * 0.32}
                  stroke={isHi ? 'var(--av-ink)' : 'var(--av-border-strong)'}
                  strokeWidth={isHi ? 1.3 : 0.85}
                />
                <text
                  x={vecCellW / 2}
                  y={17.5}
                  textAnchor="middle"
                  className={isHi ? 'av-svg-label-strong' : 'av-svg-label'}
                  style={{ fontSize: 10, fill: 'var(--av-ink)' }}
                >
                  {v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2)}
                </text>
              </g>
            );
          })}

          {/* Ellipsis between dim 3 and dim 768 */}
          <text
            x={170}
            y={17.5}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: 13, fill: 'var(--av-ink-subtle)' }}
          >
            …
          </text>
        </g>
      </svg>
    </div>
  );
};

interface EmbedVisualizerProps {
  trace: ForwardTrace;
  tokenIdx: number;
  onSelectToken: (idx: number) => void;
}

export const EmbedVisualizer: React.FC<EmbedVisualizerProps> = ({
  trace,
  tokenIdx,
  onSelectToken,
}) => {
  const [hoverSlot, setHoverSlot] = useState<number>(0);

  const tokens = trace.preset.tokens;
  const tokenIds = trace.preset.tokenIds;
  const activeId = tokenIds[tokenIdx];

  const tokRows = useMemo<LookupRowItem[]>(
    () => [
      { kind: 'row', rowLabel: '0', values: deterministicRow(1) },
      { kind: 'ellipsis' },
      { kind: 'row', rowLabel: `${activeId - 1}`, values: deterministicRow(activeId - 1) },
      { kind: 'row', rowLabel: `${activeId}`, values: trace.tokEmb[tokenIdx], active: true },
      { kind: 'row', rowLabel: `${activeId + 1}`, values: deterministicRow(activeId + 1) },
      { kind: 'ellipsis' },
      { kind: 'row', rowLabel: '50256', values: deterministicRow(50256) },
    ],
    [activeId, trace.tokEmb, tokenIdx]
  );

  const posRows = useMemo<LookupRowItem[]>(
    () => [
      ...trace.posEmb.map((vals, p) => ({
        kind: 'row' as const,
        rowLabel: `${p}`,
        values: vals,
        active: p === tokenIdx,
      })),
      { kind: 'ellipsis' as const },
      { kind: 'row' as const, rowLabel: '1023', values: deterministicRow(91023) },
    ],
    [trace.posEmb, tokenIdx]
  );

  const tokVec = trace.tokEmb[tokenIdx];
  const posVec = trace.posEmb[tokenIdx];
  const sumVec = trace.x0[tokenIdx];

  const renderSumRow = (label: string, vec: number[]) => (
    <div className="gpt-vec-row">
      <span className="gpt-vec-label av-mono">{label}</span>
      <div className="embed-dim-grid">
        {DISPLAY_DIMS.map((d, sIdx) => {
          const v = vec[d.vecIdx];
          const { color, opacity } = activationFill(v);
          const cell = (
            <div
              key={d.label}
              className={`gpt-cell av-mono ${sIdx === hoverSlot ? 'is-hi' : ''}`}
              onMouseEnter={() => setHoverSlot(sIdx)}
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
              <React.Fragment key={d.label}>
                {cell}
                <div className="embed-dim-ellipsis av-mono">…</div>
              </React.Fragment>
            );
          }
          return cell;
        })}
      </div>
    </div>
  );

  return (
    <div className="embed-flow">
      {/* Clickable tokens matching BPE style with Token ID underneath */}
      <div className="bpe-chunks-strip embed-token-strip">
        {tokens.map((tok, i) => {
          const tint = CHUNK_TINTS[i % CHUNK_TINTS.length];
          const isSelected = i === tokenIdx;
          return (
            <button
              key={i}
              type="button"
              className={`embed-token-item ${isSelected ? 'is-selected' : ''}`}
              onClick={() => onSelectToken(i)}
            >
              <span
                className={`bpe-chunk av-mono ${isSelected ? 'is-selected' : ''}`}
                style={{
                  background: tint.bg,
                  color: tint.fg,
                  boxShadow: isSelected ? `inset 0 -2.5px 0 ${tint.fg}` : undefined,
                }}
              >
                {tok.replace(/ /g, '␣')}
              </span>
              <span
                className="embed-token-id av-mono"
                style={{
                  color: isSelected ? tint.fg : 'var(--av-ink-subtle)',
                  fontWeight: isSelected ? 600 : 400,
                }}
              >
                ID {tokenIds[i]}
              </span>
            </button>
          );
        })}
      </div>

      {/* 1. Token Embedding Lookup Table W_te (50,257 x 768) */}
      <LookupDiagram
        title="Token embedding table W_te"
        dims="50,257 × 768"
        indexBadge={`ID ${activeId}`}
        accent="primary"
        rows={tokRows}
        extractedValues={tokVec}
        hoverSlot={hoverSlot}
        onHoverSlot={setHoverSlot}
      />

      {/* 2. Learned Positional Embedding Lookup Table W_pe (1,024 x 768) */}
      <LookupDiagram
        title="Learned positional table W_pe"
        dims="1,024 × 768"
        indexBadge={`pos ${tokenIdx}`}
        accent="tertiary"
        rows={posRows}
        extractedValues={posVec}
        hoverSlot={hoverSlot}
        onHoverSlot={setHoverSlot}
      />

      {/* 3. Element-wise Addition into x_0 (1, 2, 3, ..., 768) */}
      <div className="embed-sum-block">
        <div className="gpt-vec-row">
          <span className="av-readout-label">Element-wise sum</span>
          <div className="embed-dim-grid">
            <span className="embed-dim-head av-mono">1</span>
            <span className="embed-dim-head av-mono">2</span>
            <span className="embed-dim-head av-mono">3</span>
            <span className="embed-dim-head av-mono">…</span>
            <span className="embed-dim-head av-mono">768</span>
          </div>
        </div>

        {renderSumRow(`W_te[${activeId}]`, tokVec)}
        {renderSumRow(`+ W_pe[${tokenIdx}]`, posVec)}
        <div className="gpt-vec-divider" />
        {renderSumRow(`= x₀[${tokenIdx}]`, sumVec)}
      </div>
    </div>
  );
};
