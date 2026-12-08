import React from 'react';
import { SWISS_INSTRUMENT_TOKENS } from '../theme/tokens';
import { usePlot } from './Plot2D';

export type SignalColor = 'primary' | 'secondary' | 'tertiary' | 'ink';

export function resolveSignalColor(color: SignalColor): string {
  switch (color) {
    case 'primary':
      return 'var(--av-accent-primary)';
    case 'secondary':
      return 'var(--av-accent-secondary)';
    case 'tertiary':
      return 'var(--av-accent-tertiary)';
    case 'ink':
      return 'var(--av-ink)';
  }
}

export interface VectorProps {
  from?: [number, number];
  to: [number, number];
  color?: SignalColor;
  strokeWidth?: number;
  dashed?: boolean;
  arrow?: boolean;
  label?: string;
}

export const Vector: React.FC<VectorProps> = ({
  from = [0, 0],
  to,
  color = 'primary',
  strokeWidth = SWISS_INSTRUMENT_TOKENS.strokes.bold,
  dashed = false,
  arrow = true,
  label,
}) => {
  const { toSvg } = usePlot();
  const p1 = toSvg(from[0], from[1]);
  const p2 = toSvg(to[0], to[1]);
  const stroke = resolveSignalColor(color);

  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  const len = Math.hypot(dx, dy);
  const angle = Math.atan2(dy, dx);

  const headLen = 9;
  const headAngle = Math.PI / 7;
  const ax1 = p2.x - headLen * Math.cos(angle - headAngle);
  const ay1 = p2.y - headLen * Math.sin(angle - headAngle);
  const ax2 = p2.x - headLen * Math.cos(angle + headAngle);
  const ay2 = p2.y - headLen * Math.sin(angle + headAngle);

  return (
    <g pointerEvents="none">
      <line
        x1={p1.x}
        y1={p1.y}
        x2={p2.x}
        y2={p2.y}
        stroke={stroke}
        strokeWidth={strokeWidth}
        strokeDasharray={dashed ? '4 3' : undefined}
        strokeLinecap="round"
      />
      {arrow && len > 8 && (
        <path
          d={`M ${ax1.toFixed(1)} ${ay1.toFixed(1)} L ${p2.x.toFixed(1)} ${p2.y.toFixed(1)} L ${ax2.toFixed(1)} ${ay2.toFixed(1)}`}
          fill="none"
          stroke={stroke}
          strokeWidth={strokeWidth * 0.85}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      )}
      {label && (
        <text x={p2.x + 10} y={p2.y - 8} className="av-svg-label-strong" style={{ fill: stroke }}>
          {label}
        </text>
      )}
    </g>
  );
};
