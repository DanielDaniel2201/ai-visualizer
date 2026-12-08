import React from 'react';
import { SWISS_INSTRUMENT_TOKENS } from '../theme/tokens';
import { usePlot } from './Plot2D';

export interface AxesProps {
  labelX?: string;
  labelY?: string;
  dashed?: boolean;
  showTicks?: boolean;
  tickStep?: number;
}

export const Axes: React.FC<AxesProps> = ({
  labelX,
  labelY,
  dashed = false,
  showTicks = true,
  tickStep = 1,
}) => {
  const { width, height, domainX, domainY, toSvgX, toSvgY } = usePlot();
  const originX = toSvgX(0);
  const originY = toSvgY(0);

  const xTicks: number[] = [];
  if (showTicks) {
    for (let x = Math.ceil(domainX[0] / tickStep) * tickStep; x <= domainX[1]; x += tickStep) {
      if (Math.abs(x) > 1e-6) xTicks.push(Number(x.toFixed(4)));
    }
  }

  const yTicks: number[] = [];
  if (showTicks) {
    for (let y = Math.ceil(domainY[0] / tickStep) * tickStep; y <= domainY[1]; y += tickStep) {
      if (Math.abs(y) > 1e-6) yTicks.push(Number(y.toFixed(4)));
    }
  }

  return (
    <g pointerEvents="none">
      <line
        x1={0}
        y1={originY}
        x2={width}
        y2={originY}
        stroke="var(--av-border-strong)"
        strokeWidth={SWISS_INSTRUMENT_TOKENS.strokes.fine}
        strokeDasharray={dashed ? '3 4' : undefined}
      />
      <line
        x1={originX}
        y1={0}
        x2={originX}
        y2={height}
        stroke="var(--av-border-strong)"
        strokeWidth={SWISS_INSTRUMENT_TOKENS.strokes.fine}
        strokeDasharray={dashed ? '3 4' : undefined}
      />

      {xTicks.map((x) => {
        const sx = toSvgX(x);
        return (
          <g key={`xt-${x}`} transform={`translate(${sx}, ${originY})`}>
            <line y1={-3} y2={3} stroke="var(--av-border-strong)" strokeWidth={1} />
            <text y={15} textAnchor="middle" className="av-svg-label">
              {x}
            </text>
          </g>
        );
      })}

      {yTicks.map((y) => {
        const sy = toSvgY(y);
        return (
          <g key={`yt-${y}`} transform={`translate(${originX}, ${sy})`}>
            <line x1={-3} x2={3} stroke="var(--av-border-strong)" strokeWidth={1} />
            <text x={-8} y={3.5} textAnchor="end" className="av-svg-label">
              {y}
            </text>
          </g>
        );
      })}

      {labelX && (
        <text x={width - 14} y={originY - 8} textAnchor="end" className="av-svg-label-strong">
          {labelX}
        </text>
      )}
      {labelY && (
        <text x={originX + 10} y={18} className="av-svg-label-strong">
          {labelY}
        </text>
      )}
    </g>
  );
};
