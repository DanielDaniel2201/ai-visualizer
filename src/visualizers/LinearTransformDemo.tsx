import React, { useMemo, useState } from 'react';
import {
  Axes,
  Button,
  Curve,
  DragHandle,
  Plot2D,
  Readout,
  ReadoutGroup,
  SWISS_INSTRUMENT_TOKENS,
  Vector,
  VizFrame,
  usePlot,
} from '../lib';

const DOMAIN_X: [number, number] = [-4.6, 4.6];
const DOMAIN_Y: [number, number] = [-2.6, 2.6];

interface DeterminantAreaProps {
  iHat: [number, number];
  jHat: [number, number];
}

const DeterminantArea: React.FC<DeterminantAreaProps> = ({ iHat, jHat }) => {
  const { toSvg } = usePlot();
  const p0 = toSvg(0, 0);
  const pI = toSvg(iHat[0], iHat[1]);
  const pJ = toSvg(jHat[0], jHat[1]);
  const pIJ = toSvg(iHat[0] + jHat[0], iHat[1] + jHat[1]);
  return (
    <polygon
      points={`${p0.x},${p0.y} ${pI.x},${pI.y} ${pIJ.x},${pIJ.y} ${pJ.x},${pJ.y}`}
      fill="var(--av-accent-primary)"
      fillOpacity={0.09}
      stroke="var(--av-accent-primary)"
      strokeOpacity={0.35}
      strokeWidth={SWISS_INSTRUMENT_TOKENS.strokes.fine}
      pointerEvents="none"
    />
  );
};

export const LinearTransformDemo: React.FC = () => {
  const [iHat, setIHat] = useState<[number, number]>([1.35, 0.45]);
  const [jHat, setJHat] = useState<[number, number]>([-0.45, 1.15]);

  const transform = (x: number, y: number): [number, number] => [
    iHat[0] * x + jHat[0] * y,
    iHat[1] * x + jHat[1] * y,
  ];

  const det = iHat[0] * jHat[1] - iHat[1] * jHat[0];
  const trace = iHat[0] + jHat[1];

  const unitCircle = useMemo(() => {
    const pts: [number, number][] = [];
    for (let k = 0; k <= 72; k++) {
      const t = (k / 72) * Math.PI * 2;
      pts.push([Math.cos(t), Math.sin(t)]);
    }
    return pts;
  }, []);

  const ellipse = useMemo(
    () => unitCircle.map(([x, y]) => transform(x, y)),
    [unitCircle, iHat, jHat]
  );

  const warpedGrid = useMemo(() => {
    const segs: { pts: [number, number][]; major: boolean }[] = [];
    for (let k = -4; k <= 4; k++) {
      segs.push({ pts: [transform(k, -4), transform(k, 4)], major: k === 0 });
      segs.push({ pts: [transform(-4, k), transform(4, k)], major: k === 0 });
    }
    return segs;
  }, [iHat, jHat]);

  const applyPreset = (ix: number, iy: number, jx: number, jy: number) => {
    setIHat([ix, iy]);
    setJHat([jx, jy]);
  };

  return (
    <VizFrame
      toolbarLeft={
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
          <Button onClick={() => applyPreset(1, 0, 0, 1)}>I</Button>
          <Button onClick={() => applyPreset(1.0, 0.0, 0.7, 1.0)}>Shear</Button>
          <Button onClick={() => applyPreset(0.71, 0.71, -0.71, 0.71)}>Rot 45°</Button>
          <Button onClick={() => applyPreset(1.6, 0.0, 0.0, 0.625)}>Squeeze</Button>
          <Button onClick={() => applyPreset(1.35, 0.45, -0.45, 1.15)}>Reset</Button>
        </div>
      }
      toolbarRight={
        <ReadoutGroup>
          <Readout label="det(A)" value={det.toFixed(2)} accent={det < 0 ? 'secondary' : 'primary'} />
          <Readout label="tr(A)" value={trace.toFixed(2)} />
          <Readout
            label="A"
            value={`[[${iHat[0].toFixed(2)}, ${jHat[0].toFixed(2)}], [${iHat[1].toFixed(2)}, ${jHat[1].toFixed(2)}]]`}
          />
        </ReadoutGroup>
      }
    >
      <Plot2D width={800} height={440} domainX={DOMAIN_X} domainY={DOMAIN_Y}>
        <Axes showTicks tickStep={1} />

        {/* Reference unit circle */}
        <Curve
          points={unitCircle}
          color="ink"
          strokeWidth={SWISS_INSTRUMENT_TOKENS.strokes.fine}
          dashed
          closed
          opacity={0.28}
        />

        {/* Transformed coordinate grid */}
        {warpedGrid.map((seg, idx) => (
          <Curve
            key={idx}
            points={seg.pts}
            color="tertiary"
            strokeWidth={seg.major ? 1.4 : 0.85}
            opacity={seg.major ? 0.36 : 0.14}
          />
        ))}

        {/* Determinant parallelogram */}
        <DeterminantArea iHat={iHat} jHat={jHat} />

        {/* Transformed unit circle -> ellipse */}
        <Curve
          points={ellipse}
          color="tertiary"
          strokeWidth={SWISS_INSTRUMENT_TOKENS.strokes.main}
          closed
          opacity={0.85}
        />

        {/* Basis vectors + handles */}
        <Vector to={iHat} color="primary" />
        <Vector to={jHat} color="secondary" />

        <DragHandle
          x={iHat[0]}
          y={iHat[1]}
          color="primary"
          label={`î (${iHat[0].toFixed(2)}, ${iHat[1].toFixed(2)})`}
          onDrag={(nx, ny) => setIHat([nx, ny])}
        />
        <DragHandle
          x={jHat[0]}
          y={jHat[1]}
          color="secondary"
          label={`ĵ (${jHat[0].toFixed(2)}, ${jHat[1].toFixed(2)})`}
          onDrag={(nx, ny) => setJHat([nx, ny])}
        />
      </Plot2D>
    </VizFrame>
  );
};
