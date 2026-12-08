import React from 'react';
import { ForwardTrace, LayerTrace, STAGE_ORDER, StageId } from './engine';

interface VerticalBackboneProps {
  trace: ForwardTrace;
  headIdx: number;
  tokenIdx: number;
  activeStage: StageId | null;
  onSelectStage: (stage: StageId) => void;
}

export function activationFill(val: number): { color: string; opacity: number } {
  const clamped = Math.max(-2.2, Math.min(2.2, val));
  const intensity = Math.min(0.92, 0.1 + (Math.abs(clamped) / 2.2) * 0.82);
  return {
    color: clamped >= 0 ? 'var(--av-accent-primary)' : 'var(--av-accent-secondary)',
    opacity: intensity,
  };
}

const MiniStrip: React.FC<{
  x: number;
  y: number;
  w: number;
  h: number;
  values: number[];
}> = ({ x, y, w, h, values }) => {
  const cw = w / values.length;
  return (
    <g pointerEvents="none">
      {values.map((v, i) => {
        const { color, opacity } = activationFill(v);
        return (
          <rect
            key={i}
            x={x + i * cw + 0.5}
            y={y}
            width={Math.max(1, cw - 1)}
            height={h}
            fill={color}
            fillOpacity={opacity}
          />
        );
      })}
      <rect x={x} y={y} width={w} height={h} fill="none" stroke="var(--av-border)" strokeWidth={0.75} />
    </g>
  );
};

interface NodeBoxProps {
  id: StageId;
  x: number;
  y: number;
  w: number;
  h: number;
  label: string;
  sub?: string;
  active: boolean;
  passed: boolean;
  accent?: 'primary' | 'secondary' | 'tertiary' | 'ink';
  onClick: (id: StageId) => void;
  children?: React.ReactNode;
}

const NodeBox: React.FC<NodeBoxProps> = ({
  id,
  x,
  y,
  w,
  h,
  label,
  sub,
  active,
  passed,
  accent = 'primary',
  onClick,
  children,
}) => {
  const accentColor =
    accent === 'primary'
      ? 'var(--av-accent-primary)'
      : accent === 'secondary'
        ? 'var(--av-accent-secondary)'
        : accent === 'tertiary'
          ? 'var(--av-accent-tertiary)'
          : 'var(--av-ink)';

  return (
    <g className="vb-node" style={{ cursor: 'pointer' }} onClick={() => onClick(id)}>
      <rect
        x={x}
        y={y}
        width={w}
        height={h}
        fill={active ? 'var(--av-accent-soft)' : 'var(--av-bg)'}
        stroke={active ? accentColor : passed ? 'var(--av-ink)' : 'var(--av-border-strong)'}
        strokeWidth={active ? 1.8 : passed ? 1.15 : 1}
      />
      <rect
        x={x}
        y={y}
        width={3}
        height={h}
        fill={active || passed ? accentColor : 'var(--av-border)'}
      />
      <text
        x={x + 11}
        y={y + 18}
        className="av-svg-label-strong"
        style={{ fontSize: '11.5px', fill: active ? accentColor : 'var(--av-ink)' }}
      >
        {label}
      </text>
      {sub && (
        <text x={x + 11} y={y + 31} className="av-svg-label" style={{ fontSize: '9.5px' }}>
          {sub}
        </text>
      )}
      {children}
    </g>
  );
};

export const VerticalBackbone: React.FC<VerticalBackboneProps> = ({
  trace,
  headIdx,
  tokenIdx,
  activeStage,
  onSelectStage,
}) => {
  const layer: LayerTrace = trace.layers[0];
  const head = layer.heads[headIdx];
  const activePos = activeStage ? STAGE_ORDER.indexOf(activeStage) : -1;
  const isPassed = (id: StageId) => activePos >= 0 && STAGE_ORDER.indexOf(id) <= activePos;

  const wireStroke = (id: StageId, role: 'primary' | 'tertiary' | 'ink' = 'primary') => {
    if (!isPassed(id)) return 'var(--av-border-strong)';
    if (role === 'primary') return 'var(--av-accent-primary)';
    if (role === 'tertiary') return 'var(--av-accent-tertiary)';
    return 'var(--av-ink)';
  };

  const spineX = 96;
  const branchX = 166;
  const T = trace.preset.tokens.length;
  const hmCell = Math.min(9, Math.floor(40 / T));

  return (
    <svg viewBox="0 0 448 714" className="vb-svg">
      <defs>
        <marker id="vb-arr-muted" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">
          <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-border-strong)" />
        </marker>
        <marker id="vb-arr-teal" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">
          <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-accent-primary)" />
        </marker>
        <marker id="vb-arr-ink" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">
          <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-ink)" />
        </marker>
      </defs>

      {/* ==================== STRING ORIGIN ==================== */}
      <text
        x={44}
        y={20}
        className="av-svg-label-strong"
        style={{ fontSize: '13px', fill: 'var(--av-ink)', cursor: 'pointer' }}
        onClick={() => onSelectStage('tokenize')}
      >
        "{trace.preset.label}"
      </text>
      <line
        x1={spineX}
        y1={27}
        x2={spineX}
        y2={50}
        stroke={activeStage ? 'var(--av-ink)' : 'var(--av-border-strong)'}
        strokeWidth={1.6}
        markerEnd={activeStage ? 'url(#vb-arr-ink)' : 'url(#vb-arr-muted)'}
      />

      <g transform="translate(0, 38)">

      {/* ==================== TRANSFORMER BLOCK ENCLOSURE ==================== */}
      <rect
        x={44}
        y={144}
        width={344}
        height={392}
        fill="var(--av-surface)"
        fillOpacity={0.48}
        stroke="var(--av-border-strong)"
        strokeWidth={1}
        strokeDasharray="4 3"
      />
      {/* Repeat count annotation outside the repeated block */}
      <text
        x={400}
        y={345}
        className="av-svg-label-strong"
        style={{ fontSize: '14px', fill: 'var(--av-ink-muted)' }}
      >
        ×12
      </text>

      {/* ==================== MAIN VERTICAL RESIDUAL SPINE ==================== */}
      {/* BPE -> Embed */}
      <line
        x1={spineX}
        y1={56}
        x2={spineX}
        y2={78}
        stroke={wireStroke('tokenize', 'ink')}
        strokeWidth={1.6}
        markerEnd={isPassed('tokenize') ? 'url(#vb-arr-ink)' : 'url(#vb-arr-muted)'}
      />

      {/* Embed -> Res1 (+) */}
      <line
        x1={spineX}
        y1={124}
        x2={spineX}
        y2={318}
        stroke={wireStroke('embed', 'ink')}
        strokeWidth={isPassed('embed') ? 2.2 : 1.6}
        markerEnd={isPassed('embed') ? 'url(#vb-arr-ink)' : 'url(#vb-arr-muted)'}
      />

      {/* Res1 (+) -> Res2 (+) */}
      <line
        x1={spineX}
        y1={350}
        x2={spineX}
        y2={502}
        stroke={wireStroke('res1', 'ink')}
        strokeWidth={isPassed('res1') ? 2.2 : 1.6}
        markerEnd={isPassed('res1') ? 'url(#vb-arr-ink)' : 'url(#vb-arr-muted)'}
      />

      {/* Res2 (+) -> LN_f */}
      <line
        x1={spineX}
        y1={534}
        x2={spineX}
        y2={556}
        stroke={wireStroke('res2', 'ink')}
        strokeWidth={isPassed('res2') ? 2.2 : 1.6}
        markerEnd={isPassed('res2') ? 'url(#vb-arr-ink)' : 'url(#vb-arr-muted)'}
      />

      {/* LN_f -> LM Head */}
      <line
        x1={spineX}
        y1={598}
        x2={spineX}
        y2={618}
        stroke={wireStroke('ln_f', 'primary')}
        strokeWidth={1.6}
        markerEnd={isPassed('ln_f') ? 'url(#vb-arr-teal)' : 'url(#vb-arr-muted)'}
      />

      {/* Spine label (vertical) */}
      <text
        x={64}
        y={254}
        textAnchor="middle"
        transform="rotate(-90 64 254)"
        className="av-svg-label"
        style={{ fontSize: '9.5px' }}
      >
        Residual stream
      </text>

      {/* ==================== ATTENTION BRANCH WIRES ==================== */}
      <circle cx={spineX} cy={176} r={3.2} fill={wireStroke('ln1', 'ink')} />
      {/* Tap right to LN1 */}
      <path
        d={`M ${spineX} 176 L ${branchX - 2} 176`}
        fill="none"
        stroke={wireStroke('ln1', 'primary')}
        strokeWidth={1.5}
        markerEnd={isPassed('ln1') ? 'url(#vb-arr-teal)' : 'url(#vb-arr-muted)'}
      />
      {/* LN1 -> QKV */}
      <line
        x1={232}
        y1={176}
        x2={252}
        y2={176}
        stroke={wireStroke('qkv', 'primary')}
        strokeWidth={1.5}
        markerEnd={isPassed('qkv') ? 'url(#vb-arr-teal)' : 'url(#vb-arr-muted)'}
      />
      {/* QKV down -> MHA */}
      <line
        x1={312}
        y1={198}
        x2={312}
        y2={216}
        stroke={wireStroke('attention', 'primary')}
        strokeWidth={1.5}
        markerEnd={isPassed('attention') ? 'url(#vb-arr-teal)' : 'url(#vb-arr-muted)'}
      />
      {/* MHA left -> W_O */}
      <line
        x1={254}
        y1={256}
        x2={234}
        y2={256}
        stroke={wireStroke('attn_proj', 'primary')}
        strokeWidth={1.5}
        markerEnd={isPassed('attn_proj') ? 'url(#vb-arr-teal)' : 'url(#vb-arr-muted)'}
      />
      {/* W_O down & left -> Res1 (+) */}
      <path
        d={`M 199 280 L 199 334 L ${spineX + 18} 334`}
        fill="none"
        stroke={wireStroke('attn_proj', 'primary')}
        strokeWidth={1.5}
        markerEnd={isPassed('res1') ? 'url(#vb-arr-teal)' : 'url(#vb-arr-muted)'}
      />

      {/* ==================== MLP BRANCH WIRES ==================== */}
      <circle cx={spineX} cy={386} r={3.2} fill={wireStroke('ln2', 'ink')} />
      {/* Tap right to LN2 */}
      <path
        d={`M ${spineX} 386 L ${branchX - 2} 386`}
        fill="none"
        stroke={wireStroke('ln2', 'tertiary')}
        strokeWidth={1.5}
        markerEnd={isPassed('ln2') ? 'url(#vb-arr-teal)' : 'url(#vb-arr-muted)'}
      />
      {/* LN2 -> FC1 */}
      <line
        x1={232}
        y1={386}
        x2={252}
        y2={386}
        stroke={wireStroke('mlp_up', 'tertiary')}
        strokeWidth={1.5}
        markerEnd={isPassed('mlp_up') ? 'url(#vb-arr-teal)' : 'url(#vb-arr-muted)'}
      />
      {/* FC1 down -> GELU */}
      <line
        x1={312}
        y1={408}
        x2={312}
        y2={426}
        stroke={wireStroke('gelu', 'tertiary')}
        strokeWidth={1.5}
        markerEnd={isPassed('gelu') ? 'url(#vb-arr-teal)' : 'url(#vb-arr-muted)'}
      />
      {/* GELU left -> FC2 */}
      <line
        x1={254}
        y1={454}
        x2={234}
        y2={454}
        stroke={wireStroke('mlp_down', 'tertiary')}
        strokeWidth={1.5}
        markerEnd={isPassed('mlp_down') ? 'url(#vb-arr-teal)' : 'url(#vb-arr-muted)'}
      />
      {/* FC2 down & left -> Res2 (+) */}
      <path
        d={`M 199 478 L 199 518 L ${spineX + 18} 518`}
        fill="none"
        stroke={wireStroke('mlp_down', 'tertiary')}
        strokeWidth={1.5}
        markerEnd={isPassed('res2') ? 'url(#vb-arr-teal)' : 'url(#vb-arr-muted)'}
      />

      {/* ==================== NODES ==================== */}

      {/* 1. Tokenize */}
      <NodeBox
        id="tokenize"
        x={44}
        y={14}
        w={344}
        h={42}
        label="BPE"
        active={activeStage === 'tokenize'}
        passed={isPassed('tokenize')}
        accent="ink"
        onClick={onSelectStage}
      >
        <g transform="translate(106, 23)" pointerEvents="none">
          {trace.preset.tokens.map((tok, i) => {
            const pillW = 51;
            const xOff = i * (pillW + 4);
            const isActiveTok = i === tokenIdx;
            const displayTok = tok.startsWith(' ') ? `␣${tok.slice(1)}` : tok;
            return (
              <g key={i} transform={`translate(${xOff}, 0)`}>
                <rect
                  x={0}
                  y={-2}
                  width={pillW}
                  height={22}
                  fill={isActiveTok ? 'var(--av-accent-primary)' : 'var(--av-surface)'}
                  stroke={isActiveTok ? 'var(--av-accent-primary)' : 'var(--av-border)'}
                  strokeWidth={0.8}
                />
                <text
                  x={pillW / 2}
                  y={12}
                  textAnchor="middle"
                  className="av-svg-label"
                  style={{
                    fontSize: '9.5px',
                    fill: isActiveTok ? '#FFFFFF' : 'var(--av-ink)',
                  }}
                >
                  {displayTok}
                </text>
              </g>
            );
          })}
        </g>
      </NodeBox>

      {/* 2. Embed */}
      <NodeBox
        id="embed"
        x={44}
        y={80}
        w={344}
        h={44}
        label="Embed"
        sub="Token + Pos"
        active={activeStage === 'embed'}
        passed={isPassed('embed')}
        accent="primary"
        onClick={onSelectStage}
      >
        <MiniStrip x={162} y={93} w={208} h={18} values={trace.x0[tokenIdx]} />
      </NodeBox>

      {/* 3. LN1 */}
      <NodeBox
        id="ln1"
        x={branchX}
        y={156}
        w={66}
        h={42}
        label="LN₁"
        active={activeStage === 'ln1'}
        passed={isPassed('ln1')}
        accent="primary"
        onClick={onSelectStage}
      >
        <MiniStrip x={branchX + 10} y={182} w={46} h={9} values={layer.ln1[tokenIdx]} />
      </NodeBox>

      {/* 4. QKV */}
      <NodeBox
        id="qkv"
        x={254}
        y={156}
        w={118}
        h={42}
        label="QKV"
        active={activeStage === 'qkv'}
        passed={isPassed('qkv')}
        accent="primary"
        onClick={onSelectStage}
      >
        <MiniStrip x={306} y={163} w={56} h={6} values={head.q[tokenIdx]} />
        <MiniStrip x={306} y={173} w={56} h={6} values={head.k[tokenIdx]} />
        <MiniStrip x={306} y={183} w={56} h={6} values={head.v[tokenIdx]} />
      </NodeBox>

      {/* 5. Causal MHA */}
      <NodeBox
        id="attention"
        x={254}
        y={218}
        w={118}
        h={74}
        label="MHA"
        sub={`Head ${headIdx + 1}`}
        active={activeStage === 'attention'}
        passed={isPassed('attention')}
        accent="primary"
        onClick={onSelectStage}
      >
        <g transform="translate(320, 234)" pointerEvents="none">
          {head.weights.map((row, r) =>
            row.map((w, c) => (
              <rect
                key={`${r}-${c}`}
                x={c * hmCell}
                y={r * hmCell}
                width={hmCell - 1}
                height={hmCell - 1}
                fill={
                  c > r
                    ? 'var(--av-surface)'
                    : r === tokenIdx
                      ? 'var(--av-accent-primary)'
                      : 'var(--av-ink)'
                }
                fillOpacity={c > r ? 1 : Math.max(0.12, Math.min(0.95, w * 1.6))}
              />
            ))
          )}
        </g>
      </NodeBox>

      {/* 6. W_O */}
      <NodeBox
        id="attn_proj"
        x={branchX}
        y={236}
        w={66}
        h={44}
        label="W_O"
        active={activeStage === 'attn_proj'}
        passed={isPassed('attn_proj')}
        accent="primary"
        onClick={onSelectStage}
      >
        <MiniStrip x={branchX + 10} y={264} w={46} h={9} values={layer.attnOut[tokenIdx]} />
      </NodeBox>

      {/* 7. Residual Add 1 (+) */}
      <g
        transform={`translate(${spineX}, 334)`}
        style={{ cursor: 'pointer' }}
        onClick={() => onSelectStage('res1')}
      >
        <rect
          x={-15}
          y={-15}
          width={30}
          height={30}
          fill={activeStage === 'res1' ? 'var(--av-accent-primary)' : 'var(--av-bg)'}
          stroke={activeStage === 'res1' ? 'var(--av-accent-primary)' : 'var(--av-ink)'}
          strokeWidth={activeStage === 'res1' ? 1.8 : 1.4}
        />
        <text
          y={5}
          textAnchor="middle"
          className="av-svg-label-strong"
          style={{ fontSize: '15px', fill: activeStage === 'res1' ? '#FFFFFF' : 'var(--av-ink)' }}
        >
          +
        </text>
      </g>

      {/* 8. LN2 */}
      <NodeBox
        id="ln2"
        x={branchX}
        y={366}
        w={66}
        h={42}
        label="LN₂"
        active={activeStage === 'ln2'}
        passed={isPassed('ln2')}
        accent="tertiary"
        onClick={onSelectStage}
      >
        <MiniStrip x={branchX + 10} y={392} w={46} h={9} values={layer.ln2[tokenIdx]} />
      </NodeBox>

      {/* 9. FC1 */}
      <NodeBox
        id="mlp_up"
        x={254}
        y={366}
        w={118}
        h={42}
        label="FC₁"
        sub="4×"
        active={activeStage === 'mlp_up'}
        passed={isPassed('mlp_up')}
        accent="tertiary"
        onClick={onSelectStage}
      >
        <MiniStrip x={306} y={380} w={56} h={14} values={layer.mlpPreAct[tokenIdx].slice(0, 8)} />
      </NodeBox>

      {/* 10. GELU */}
      <NodeBox
        id="gelu"
        x={254}
        y={428}
        w={118}
        h={52}
        label="GELU"
        active={activeStage === 'gelu'}
        passed={isPassed('gelu')}
        accent="secondary"
        onClick={onSelectStage}
      >
        <g transform="translate(308, 464)" pointerEvents="none">
          {layer.mlpAct[tokenIdx].slice(0, 8).map((val, i) => {
            const h = Math.min(20, Math.abs(val) * 14);
            return (
              <rect
                key={i}
                x={i * 6.5}
                y={val >= 0 ? -h : 0}
                width={4.5}
                height={Math.max(1.5, h)}
                fill={val >= 0 ? 'var(--av-accent-primary)' : 'var(--av-accent-secondary)'}
                fillOpacity={0.85}
              />
            );
          })}
          <line x1={0} y1={0} x2={52} y2={0} stroke="var(--av-border-strong)" strokeWidth={0.75} />
        </g>
      </NodeBox>

      {/* 11. FC2 */}
      <NodeBox
        id="mlp_down"
        x={branchX}
        y={434}
        w={66}
        h={44}
        label="FC₂"
        active={activeStage === 'mlp_down'}
        passed={isPassed('mlp_down')}
        accent="tertiary"
        onClick={onSelectStage}
      >
        <MiniStrip x={branchX + 10} y={462} w={46} h={9} values={layer.mlpOut[tokenIdx]} />
      </NodeBox>

      {/* 12. Residual Add 2 (+) */}
      <g
        transform={`translate(${spineX}, 518)`}
        style={{ cursor: 'pointer' }}
        onClick={() => onSelectStage('res2')}
      >
        <rect
          x={-15}
          y={-15}
          width={30}
          height={30}
          fill={activeStage === 'res2' ? 'var(--av-accent-primary)' : 'var(--av-bg)'}
          stroke={activeStage === 'res2' ? 'var(--av-accent-primary)' : 'var(--av-ink)'}
          strokeWidth={activeStage === 'res2' ? 1.8 : 1.4}
        />
        <text
          y={5}
          textAnchor="middle"
          className="av-svg-label-strong"
          style={{ fontSize: '15px', fill: activeStage === 'res2' ? '#FFFFFF' : 'var(--av-ink)' }}
        >
          +
        </text>
      </g>

      {/* 13. Final LayerNorm */}
      <NodeBox
        id="ln_f"
        x={44}
        y={558}
        w={344}
        h={40}
        label="LN_f"
        active={activeStage === 'ln_f'}
        passed={isPassed('ln_f')}
        accent="ink"
        onClick={onSelectStage}
      >
        <MiniStrip x={162} y={569} w={208} h={16} values={trace.lnFinal[tokenIdx]} />
      </NodeBox>

      {/* 14. LM Head */}
      <NodeBox
        id="lm_head"
        x={44}
        y={620}
        w={344}
        h={44}
        label="LM Head"
        active={activeStage === 'lm_head'}
        passed={isPassed('lm_head')}
        accent="primary"
        onClick={onSelectStage}
      >
        <g transform="translate(162, 632)" pointerEvents="none">
          <text y={8} className="av-svg-label-strong" style={{ fill: 'var(--av-accent-primary)' }}>
            "{trace.predictions[0].token.trim()}"
          </text>
          <text x={208} y={8} textAnchor="end" className="av-svg-label">
            {(trace.predictions[0].prob * 100).toFixed(1)}%
          </text>
          <rect x={0} y={14} width={208} height={5} fill="var(--av-surface)" />
          <rect
            x={0}
            y={14}
            width={Math.max(4, trace.predictions[0].prob * 208)}
            height={5}
            fill="var(--av-accent-primary)"
          />
        </g>
      </NodeBox>

      {/* Hidden unused T reference guard */}
      <g display="none">{T}</g>
      </g>
    </svg>
  );
};
