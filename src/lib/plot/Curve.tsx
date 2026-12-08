import React, { useMemo } from 'react';
import { SWISS_INSTRUMENT_TOKENS } from '../theme/tokens';
import { usePlot } from './Plot2D';
import { SignalColor, resolveSignalColor } from './Vector';

export interface CurveProps {
  points: [number, number][];
  color?: SignalColor;
  strokeWidth?: number;
  dashed?: boolean;
  closed?: boolean;
  opacity?: number;
  showNodes?: boolean;
  nodeEvery?: number;
  highlightEnd?: boolean;
}

export const Curve: React.FC<CurveProps> = ({
  points,
  color = 'primary',
  strokeWidth = SWISS_INSTRUMENT_TOKENS.strokes.main,
  dashed = false,
  closed = false,
  opacity = 1,
  showNodes = false,
  nodeEvery = 1,
  highlightEnd = false,
}) => {
  const { toSvg } = usePlot();
  const stroke = resolveSignalColor(color);

  const svgPoints = useMemo(() => points.map(([x, y]) => toSvg(x, y)), [points, toSvg]);

  const d = useMemo(() => {
    if (svgPoints.length === 0) return '';
    const path = svgPoints
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
      .join(' ');
    return closed ? `${path} Z` : path;
  }, [svgPoints, closed]);

  const last = svgPoints[svgPoints.length - 1];

  return (
    <g pointerEvents="none" opacity={opacity}>
      <path
        d={d}
        fill="none"
        stroke={stroke}
        strokeWidth={strokeWidth}
        strokeDasharray={dashed ? '4 3' : undefined}
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      {showNodes &&
        svgPoints.map((p, i) =>
          i > 0 && i < svgPoints.length - 1 && i % nodeEvery === 0 ? (
            <circle
              key={i}
              cx={p.x}
              cy={p.y}
              r={2.2}
              fill="var(--av-canvas-bg)"
              stroke={stroke}
              strokeWidth={SWISS_INSTRUMENT_TOKENS.strokes.fine}
            />
          ) : null
        )}
      {highlightEnd && last && <circle cx={last.x} cy={last.y} r={4.2} fill={stroke} />}
    </g>
  );
};
