import React from 'react';

export interface DistributionItem {
  label: string;
  value: number; // 0..1
  accent?: 'primary' | 'secondary';
}

export interface DistributionBarsProps {
  title?: string;
  items: DistributionItem[];
  highlightedIndex?: number | null;
  onHoverIndex?: (index: number | null) => void;
}

export const DistributionBars: React.FC<DistributionBarsProps> = ({
  title,
  items,
  highlightedIndex = null,
  onHoverIndex,
}) => {
  return (
    <div>
      {title && (
        <div className="av-readout-label" style={{ marginBottom: 12 }}>
          {title}
        </div>
      )}
      <div style={{ display: 'flex', flexDirection: 'column', gap: 9 }}>
        {items.map((item, idx) => {
          const isHighlighted = highlightedIndex === idx;
          return (
            <div
              key={`${item.label}-${idx}`}
              onMouseEnter={() => onHoverIndex?.(idx)}
              onMouseLeave={() => onHoverIndex?.(null)}
              style={{
                display: 'grid',
                gridTemplateColumns: '68px 1fr 46px',
                alignItems: 'center',
                gap: 10,
              }}
            >
              <span
                className="av-mono"
                style={{
                  fontSize: 12,
                  color: isHighlighted ? 'var(--av-ink)' : 'var(--av-ink-muted)',
                  fontWeight: isHighlighted ? 500 : 400,
                }}
              >
                {item.label}
              </span>
              <div style={{ height: 8, background: 'var(--av-surface)', overflow: 'hidden' }}>
                <div
                  style={{
                    width: `${(item.value * 100).toFixed(1)}%`,
                    height: '100%',
                    background:
                      item.accent === 'secondary'
                        ? 'var(--av-accent-secondary)'
                        : 'var(--av-accent-primary)',
                    opacity: isHighlighted ? 1 : 0.82,
                    transition: 'width 180ms ease',
                  }}
                />
              </div>
              <span
                className="av-mono"
                style={{ fontSize: 11.5, textAlign: 'right', color: 'var(--av-ink-muted)' }}
              >
                {(item.value * 100).toFixed(1)}%
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
};
