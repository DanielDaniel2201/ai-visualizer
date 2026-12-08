import React from 'react';

export interface MatrixHeatmapProps {
  rowLabels: string[];
  colLabels: string[];
  values: number[][];
  activeRow?: number | null;
  onSelectCell?: (row: number, col: number) => void;
  onHoverCell?: (row: number | null, col: number | null) => void;
  title?: string;
}

export const MatrixHeatmap: React.FC<MatrixHeatmapProps> = ({
  rowLabels,
  colLabels,
  values,
  activeRow = null,
  onSelectCell,
  onHoverCell,
  title,
}) => {
  return (
    <div>
      {title && (
        <div className="av-readout-label" style={{ marginBottom: 12 }}>
          {title}
        </div>
      )}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: `52px repeat(${colLabels.length}, 1fr)`,
          gap: 3,
          alignItems: 'center',
        }}
      >
        <div />
        {colLabels.map((label, i) => (
          <div
            key={`c-${i}`}
            className="av-mono"
            style={{ fontSize: 9.5, color: 'var(--av-ink-subtle)', textAlign: 'center' }}
          >
            {label}
          </div>
        ))}

        {rowLabels.map((rLabel, rIdx) => (
          <React.Fragment key={`r-${rIdx}`}>
            <div
              className="av-mono"
              style={{
                fontSize: 10.5,
                color: rIdx === activeRow ? 'var(--av-accent-primary)' : 'var(--av-ink-muted)',
                fontWeight: rIdx === activeRow ? 600 : 400,
              }}
            >
              {rLabel}
            </div>
            {values[rIdx].map((val, cIdx) => (
              <button
                key={`${rIdx}-${cIdx}`}
                type="button"
                onClick={() => onSelectCell?.(rIdx, cIdx)}
                onMouseEnter={() => onHoverCell?.(rIdx, cIdx)}
                onMouseLeave={() => onHoverCell?.(null, null)}
                title={`${rLabel} → ${colLabels[cIdx]}: ${(val * 100).toFixed(1)}%`}
                style={{
                  aspectRatio: '1 / 1',
                  border:
                    rIdx === activeRow
                      ? '1px solid var(--av-border-strong)'
                      : '1px solid transparent',
                  borderRadius: 0,
                  background: 'var(--av-accent-primary)',
                  opacity: Math.max(0.07, Math.min(0.95, val * 2.1)),
                  cursor: onSelectCell ? 'pointer' : 'default',
                  padding: 0,
                }}
              />
            ))}
          </React.Fragment>
        ))}
      </div>
    </div>
  );
};
