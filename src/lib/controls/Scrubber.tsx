import React, { useRef } from 'react';

export interface ScrubberProps {
  value: number;
  min: number;
  max: number;
  step?: number;
  sensitivity?: number;
  format?: (value: number) => string;
  onChange: (value: number) => void;
}

/**
 * Bret Victor-inspired inline draggable number scrubber.
 * Drag horizontally to smoothly adjust a mathematical parameter inside prose or formulas.
 */
export const Scrubber: React.FC<ScrubberProps> = ({
  value,
  min,
  max,
  step = 0.05,
  sensitivity = 0.015,
  format,
  onChange,
}) => {
  const startRef = useRef<{ x: number; initial: number } | null>(null);

  const clampAndSnap = (raw: number) => {
    const clamped = Math.max(min, Math.min(max, raw));
    const snapped = Math.round(clamped / step) * step;
    return Number(snapped.toFixed(6));
  };

  return (
    <span
      className="av-scrubber"
      title="左右拖拽调整数值"
      onPointerDown={(e) => {
        startRef.current = { x: e.clientX, initial: value };
        e.currentTarget.setPointerCapture(e.pointerId);
      }}
      onPointerMove={(e) => {
        if (!startRef.current) return;
        const dx = e.clientX - startRef.current.x;
        const delta = dx * sensitivity * (max - min) * 0.1;
        onChange(clampAndSnap(startRef.current.initial + delta));
      }}
      onPointerUp={() => {
        startRef.current = null;
      }}
    >
      {format ? format(value) : value.toFixed(step >= 1 ? 0 : 2)}
    </span>
  );
};
