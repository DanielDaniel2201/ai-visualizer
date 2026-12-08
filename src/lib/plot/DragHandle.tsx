import React, { useState } from 'react';
import { SWISS_INSTRUMENT_TOKENS } from '../theme/tokens';
import { usePlot } from './Plot2D';
import { SignalColor, resolveSignalColor } from './Vector';

export interface DragHandleProps {
  x: number;
  y: number;
  color?: SignalColor;
  label?: string;
  onDrag: (nextX: number, nextY: number) => void;
}

export const DragHandle: React.FC<DragHandleProps> = ({
  x,
  y,
  color = 'primary',
  label,
  onDrag,
}) => {
  const { toSvg, fromClient } = usePlot();
  const [dragging, setDragging] = useState(false);
  const pos = toSvg(x, y);
  const stroke = resolveSignalColor(color);

  return (
    <g
      transform={`translate(${pos.x}, ${pos.y})`}
      style={{ cursor: dragging ? 'grabbing' : 'grab' }}
      onPointerDown={(e) => {
        e.stopPropagation();
        setDragging(true);
        e.currentTarget.setPointerCapture(e.pointerId);
      }}
      onPointerMove={(e) => {
        if (!dragging) return;
        e.stopPropagation();
        const next = fromClient(e.clientX, e.clientY);
        onDrag(next.x, next.y);
      }}
      onPointerUp={(e) => {
        if (!dragging) return;
        e.stopPropagation();
        setDragging(false);
      }}
    >
      <circle r={14} fill={stroke} fillOpacity={dragging ? 0.16 : 0.09} />
      <circle
        r={5.2}
        fill="var(--av-canvas-bg)"
        stroke={stroke}
        strokeWidth={SWISS_INSTRUMENT_TOKENS.strokes.main}
      />
      <circle r={1.8} fill={stroke} />
      {label && (
        <text x={12} y={-10} className="av-svg-label-strong" style={{ fill: stroke }}>
          {label}
        </text>
      )}
    </g>
  );
};
