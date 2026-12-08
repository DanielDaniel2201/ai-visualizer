import React, { createContext, useContext, useMemo, useRef } from 'react';

export interface PlotContextValue {
  width: number;
  height: number;
  domainX: [number, number];
  domainY: [number, number];
  toSvgX: (x: number) => number;
  toSvgY: (y: number) => number;
  toSvg: (x: number, y: number) => { x: number; y: number };
  fromClient: (clientX: number, clientY: number) => { x: number; y: number };
  svgRef: React.RefObject<SVGSVGElement | null>;
}

const PlotContext = createContext<PlotContextValue | null>(null);

export function usePlot(): PlotContextValue {
  const ctx = useContext(PlotContext);
  if (!ctx) {
    throw new Error('Plot primitives must be rendered inside <Plot2D>');
  }
  return ctx;
}

export interface Plot2DProps {
  width?: number;
  height?: number;
  domainX: [number, number];
  domainY: [number, number];
  cursor?: string;
  onBackgroundPointerDown?: (pt: { x: number; y: number }, e: React.PointerEvent<SVGSVGElement>) => void;
  onBackgroundPointerMove?: (pt: { x: number; y: number }, e: React.PointerEvent<SVGSVGElement>) => void;
  onBackgroundPointerUp?: (e: React.PointerEvent<SVGSVGElement>) => void;
  children: React.ReactNode;
}

export const Plot2D: React.FC<Plot2DProps> = ({
  width = 800,
  height = 450,
  domainX,
  domainY,
  cursor,
  onBackgroundPointerDown,
  onBackgroundPointerMove,
  onBackgroundPointerUp,
  children,
}) => {
  const svgRef = useRef<SVGSVGElement | null>(null);

  const ctx = useMemo<PlotContextValue>(() => {
    const [xMin, xMax] = domainX;
    const [yMin, yMax] = domainY;
    const toSvgX = (x: number) => ((x - xMin) / (xMax - xMin)) * width;
    const toSvgY = (y: number) => height - ((y - yMin) / (yMax - yMin)) * height;
    const toSvg = (x: number, y: number) => ({ x: toSvgX(x), y: toSvgY(y) });
    const fromClient = (clientX: number, clientY: number) => {
      const svg = svgRef.current;
      if (!svg) return { x: 0, y: 0 };
      const rect = svg.getBoundingClientRect();
      const sx = ((clientX - rect.left) / rect.width) * width;
      const sy = ((clientY - rect.top) / rect.height) * height;
      const x = xMin + (sx / width) * (xMax - xMin);
      const y = yMax - (sy / height) * (yMax - yMin);
      return {
        x: Math.max(xMin, Math.min(xMax, x)),
        y: Math.max(yMin, Math.min(yMax, y)),
      };
    };
    return { width, height, domainX, domainY, toSvgX, toSvgY, toSvg, fromClient, svgRef };
  }, [width, height, domainX, domainY]);

  return (
    <PlotContext.Provider value={ctx}>
      <svg
        ref={svgRef}
        viewBox={`0 0 ${width} ${height}`}
        className="av-plot-svg"
        style={cursor ? { cursor } : undefined}
        onPointerDown={
          onBackgroundPointerDown
            ? (e) => onBackgroundPointerDown(ctx.fromClient(e.clientX, e.clientY), e)
            : undefined
        }
        onPointerMove={
          onBackgroundPointerMove
            ? (e) => onBackgroundPointerMove(ctx.fromClient(e.clientX, e.clientY), e)
            : undefined
        }
        onPointerUp={onBackgroundPointerUp}
      >
        {children}
      </svg>
    </PlotContext.Provider>
  );
};
