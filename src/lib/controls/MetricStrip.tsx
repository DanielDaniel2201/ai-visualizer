import React from 'react';

export interface MetricItem {
  label: string;
  value: string | number;
  note?: string;
  accent?: 'none' | 'primary' | 'secondary' | 'tertiary';
}

export interface MetricStripProps {
  items: MetricItem[];
}

export const MetricStrip: React.FC<MetricStripProps> = ({ items }) => {
  return (
    <div
      className="av-metric-strip"
      style={{ gridTemplateColumns: `repeat(${items.length}, minmax(0, 1fr))` }}
    >
      {items.map((item, idx) => {
        const color =
          item.accent === 'primary'
            ? 'var(--av-accent-primary)'
            : item.accent === 'secondary'
              ? 'var(--av-accent-secondary)'
              : item.accent === 'tertiary'
                ? 'var(--av-accent-tertiary)'
                : 'var(--av-ink)';

        return (
          <div key={`${item.label}-${idx}`} className="av-metric-cell">
            <span className="av-readout-label">{item.label}</span>
            <span className="av-metric-value av-mono" style={{ color }}>
              {item.value}
            </span>
            {item.note && <span className="av-metric-note">{item.note}</span>}
          </div>
        );
      })}
    </div>
  );
};
