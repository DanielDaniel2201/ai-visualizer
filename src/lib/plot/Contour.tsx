import React, { useMemo } from 'react';
import { SWISS_INSTRUMENT_TOKENS } from '../theme/tokens';
import { usePlot } from './Plot2D';

export interface ContourProps {
  fn: (x: number, y: number) => number;
  levels: number[];
  cols?: number;
  rows?: number;
}

export const Contour: React.FC<ContourProps> = ({ fn, levels, cols = 64, rows = 38 }) => {
  const { domainX, domainY, toSvgX, toSvgY } = usePlot();

  const segments = useMemo(() => {
    const [xMin, xMax] = domainX;
    const [yMin, yMax] = domainY;
    const grid: number[][] = [];
    for (let r = 0; r <= rows; r++) {
      const row: number[] = [];
      const y = yMin + (r / rows) * (yMax - yMin);
      for (let c = 0; c <= cols; c++) {
        const x = xMin + (c / cols) * (xMax - xMin);
        row.push(fn(x, y));
      }
      grid.push(row);
    }

    return levels.map((level) => {
      const parts: string[] = [];
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const v0 = grid[r][c];
          const v1 = grid[r][c + 1];
          const v2 = grid[r + 1][c + 1];
          const v3 = grid[r + 1][c];

          const x0 = xMin + (c / cols) * (xMax - xMin);
          const x1 = xMin + ((c + 1) / cols) * (xMax - xMin);
          const y0 = yMin + (r / rows) * (yMax - yMin);
          const y1 = yMin + ((r + 1) / rows) * (yMax - yMin);

          const pts: [number, number][] = [];
          const interp = (a: number, b: number, va: number, vb: number) =>
            a + ((level - va) / (vb - va + 1e-9)) * (b - a);

          if ((v0 < level) !== (v1 < level)) pts.push([interp(x0, x1, v0, v1), y0]);
          if ((v1 < level) !== (v2 < level)) pts.push([x1, interp(y0, y1, v1, v2)]);
          if ((v2 < level) !== (v3 < level)) pts.push([interp(x1, x0, v2, v3), y1]);
          if ((v3 < level) !== (v0 < level)) pts.push([x0, interp(y1, y0, v3, v0)]);

          if (pts.length >= 2) {
            parts.push(
              `M ${toSvgX(pts[0][0]).toFixed(1)} ${toSvgY(pts[0][1]).toFixed(1)} L ${toSvgX(pts[1][0]).toFixed(1)} ${toSvgY(pts[1][1]).toFixed(1)}`
            );
            if (pts.length === 4) {
              parts.push(
                `M ${toSvgX(pts[2][0]).toFixed(1)} ${toSvgY(pts[2][1]).toFixed(1)} L ${toSvgX(pts[3][0]).toFixed(1)} ${toSvgY(pts[3][1]).toFixed(1)}`
              );
            }
          }
        }
      }
      return { level, d: parts.join(' ') };
    });
  }, [fn, levels, cols, rows, domainX, domainY, toSvgX, toSvgY]);

  return (
    <g pointerEvents="none">
      {segments.map((seg, idx) => (
        <path
          key={seg.level}
          d={seg.d}
          fill="none"
          stroke="var(--av-ink)"
          strokeOpacity={0.1 + (segments.length - idx) * 0.017}
          strokeWidth={idx === 0 ? SWISS_INSTRUMENT_TOKENS.strokes.main * 0.78 : SWISS_INSTRUMENT_TOKENS.strokes.fine}
        />
      ))}
    </g>
  );
};
