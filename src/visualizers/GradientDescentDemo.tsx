import React, { useMemo, useState } from 'react';
import {
  Axes,
  Contour,
  Curve,
  DragHandle,
  Plot2D,
  Readout,
  ReadoutGroup,
  SWISS_INSTRUMENT_TOKENS,
  Slider,
  VizFrame,
  usePlot,
} from '../lib';

const DOMAIN_X: [number, number] = [-3.4, 3.4];
const DOMAIN_Y: [number, number] = [-2.0, 2.0];
const CONTOUR_LEVELS = [0.08, 0.25, 0.55, 1.0, 1.65, 2.5, 3.6, 5.0];

function lossFn(x: number, y: number): number {
  return 0.22 * x * x + 1.15 * y * y + 0.38 * Math.sin(1.35 * x) * Math.cos(1.1 * y) + 0.14 * x * y;
}

function gradFn(x: number, y: number): [number, number] {
  const dx = 0.44 * x + 0.38 * 1.35 * Math.cos(1.35 * x) * Math.cos(1.1 * y) + 0.14 * y;
  const dy = 2.3 * y - 0.38 * 1.1 * Math.sin(1.35 * x) * Math.sin(1.1 * y) + 0.14 * x;
  return [dx, dy];
}

function simulate(start: [number, number], lr: number, beta: number, steps: number) {
  const sgd: [number, number][] = [start];
  const mom: [number, number][] = [start];

  let [sx, sy] = start;
  let [mx, my] = start;
  let vx = 0;
  let vy = 0;

  for (let i = 0; i < steps; i++) {
    const [gsx, gsy] = gradFn(sx, sy);
    sx = Math.max(DOMAIN_X[0], Math.min(DOMAIN_X[1], sx - lr * gsx));
    sy = Math.max(DOMAIN_Y[0], Math.min(DOMAIN_Y[1], sy - lr * gsy));
    sgd.push([sx, sy]);

    const [gmx, gmy] = gradFn(mx, my);
    vx = beta * vx + (1 - beta) * gmx;
    vy = beta * vy + (1 - beta) * gmy;
    mx = Math.max(DOMAIN_X[0], Math.min(DOMAIN_X[1], mx - lr * 1.45 * vx));
    my = Math.max(DOMAIN_Y[0], Math.min(DOMAIN_Y[1], my - lr * 1.45 * vy));
    mom.push([mx, my]);
  }
  return { sgd, mom };
}

const MinimumMarker: React.FC = () => {
  const { toSvg } = usePlot();
  const p = toSvg(0, 0);
  return (
    <g transform={`translate(${p.x}, ${p.y})`} pointerEvents="none">
      <circle r={4} fill="none" stroke="var(--av-accent-tertiary)" strokeWidth={1.5} />
      <circle r={1.5} fill="var(--av-accent-tertiary)" />
      <text x={8} y={-7} className="av-svg-label">
        min L*
      </text>
    </g>
  );
};

export const GradientDescentDemo: React.FC = () => {
  const [start, setStart] = useState<[number, number]>([-2.45, 1.32]);
  const [lr, setLr] = useState(0.28);
  const [beta, setBeta] = useState(0.78);
  const [steps, setSteps] = useState(28);
  const [draggingBg, setDraggingBg] = useState(false);

  const { sgd, mom } = useMemo(() => simulate(start, lr, beta, steps), [start, lr, beta, steps]);
  const endMom = mom[mom.length - 1];
  const endSgd = sgd[sgd.length - 1];

  return (
    <VizFrame
      toolbarLeft={
        <>
          <Slider label="η" value={lr} min={0.06} max={0.65} step={0.01} onChange={setLr} />
          <Slider label="β" value={beta} min={0.1} max={0.95} step={0.01} onChange={setBeta} />
          <Slider label="steps" value={steps} min={6} max={48} step={1} onChange={setSteps} />
        </>
      }
      toolbarRight={
        <ReadoutGroup>
          <Readout label="L(Mom)" value={lossFn(endMom[0], endMom[1]).toFixed(4)} accent="primary" />
          <Readout label="L(SGD)" value={lossFn(endSgd[0], endSgd[1]).toFixed(4)} accent="secondary" />
        </ReadoutGroup>
      }
    >
      <Plot2D
        width={800}
        height={440}
        domainX={DOMAIN_X}
        domainY={DOMAIN_Y}
        cursor={draggingBg ? 'grabbing' : 'crosshair'}
        onBackgroundPointerDown={(pt, e) => {
          setDraggingBg(true);
          e.currentTarget.setPointerCapture(e.pointerId);
          setStart([pt.x, pt.y]);
        }}
        onBackgroundPointerMove={(pt) => {
          if (draggingBg) setStart([pt.x, pt.y]);
        }}
        onBackgroundPointerUp={() => setDraggingBg(false)}
      >
        <Axes labelX="θ₁" labelY="θ₂" dashed showTicks={false} />
        <Contour fn={lossFn} levels={CONTOUR_LEVELS} />
        <MinimumMarker />
        <Curve
          points={sgd}
          color="secondary"
          strokeWidth={SWISS_INSTRUMENT_TOKENS.strokes.main}
          dashed
          opacity={0.85}
          showNodes
          nodeEvery={2}
          highlightEnd
        />
        <Curve
          points={mom}
          color="primary"
          strokeWidth={SWISS_INSTRUMENT_TOKENS.strokes.bold}
          showNodes
          highlightEnd
        />
        <DragHandle
          x={start[0]}
          y={start[1]}
          color="ink"
          label={`θ₀ (${start[0].toFixed(2)}, ${start[1].toFixed(2)})`}
          onDrag={(nx, ny) => setStart([nx, ny])}
        />
      </Plot2D>
    </VizFrame>
  );
};
