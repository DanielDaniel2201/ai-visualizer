import React from 'react';
import { ArrowLeft, ArrowRight } from 'lucide-react';
import { ForwardTrace, GPT2_SPECS, STAGE_ORDER, StageId } from './engine';

export type BlockId = 'embed' | 'attention' | 'mlp' | 'output';

export interface BlockMeta {
  id: BlockId;
  label: string;
  stages: StageId[];
  accent: 'ink' | 'primary' | 'tertiary';
}

export const BLOCK_ORDER: BlockMeta[] = [
  { id: 'embed', label: 'Embedding', stages: ['tokenize', 'embed'], accent: 'ink' },
  {
    id: 'attention',
    label: 'Self-Attention',
    stages: ['ln1', 'qkv', 'attention', 'attn_proj', 'res1'],
    accent: 'primary',
  },
  {
    id: 'mlp',
    label: 'Feed-Forward',
    stages: ['ln2', 'mlp_up', 'gelu', 'mlp_down', 'res2'],
    accent: 'tertiary',
  },
  { id: 'output', label: 'Output Head', stages: ['ln_f', 'lm_head'], accent: 'ink' },
];

export const STAGE_SHORT_LABEL: Record<StageId, string> = {
  tokenize: 'BPE',
  embed: 'Embed',
  ln1: 'LN₁',
  qkv: 'Q · K · V',
  attention: 'MHA',
  attn_proj: 'W_O',
  res1: '+',
  ln2: 'LN₂',
  mlp_up: 'FC₁',
  gelu: 'GELU',
  mlp_down: 'FC₂',
  res2: '+',
  ln_f: 'LN_f',
  lm_head: 'LM Head',
};

export function blockForStage(stage: StageId): BlockId {
  const found = BLOCK_ORDER.find((b) => b.stages.includes(stage));
  return found ? found.id : 'embed';
}

export function blockMeta(id: BlockId): BlockMeta {
  return BLOCK_ORDER.find((b) => b.id === id) ?? BLOCK_ORDER[0];
}

function accentColorVar(accent: 'ink' | 'primary' | 'secondary' | 'tertiary'): string {
  if (accent === 'primary') return 'var(--av-accent-primary)';
  if (accent === 'secondary') return 'var(--av-accent-secondary)';
  if (accent === 'tertiary') return 'var(--av-accent-tertiary)';
  return 'var(--av-ink)';
}

/* ==================== Shared SVG Arrow Markers ==================== */
const SvgMarkers: React.FC<{ prefix: string }> = ({ prefix }) => (
  <defs>
    <marker id={`${prefix}-muted`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">
      <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-border-strong)" />
    </marker>
    <marker id={`${prefix}-ink`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">
      <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-ink)" />
    </marker>
    <marker id={`${prefix}-primary`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">
      <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-accent-primary)" />
    </marker>
    <marker id={`${prefix}-tertiary`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">
      <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--av-accent-tertiary)" />
    </marker>
  </defs>
);

/* ==================== Level 1: Horizontal 4-Block Macro Architecture ==================== */
interface MacroArchitectureProps {
  trace: ForwardTrace;
  onZoomBlock: (block: BlockId) => void;
}

const MacroBlockNode: React.FC<{
  x: number;
  y: number;
  w: number;
  h: number;
  label: string;
  accent: 'ink' | 'primary' | 'tertiary';
  onClick: () => void;
}> = ({ x, y, w, h, label, accent, onClick }) => {
  const stripe = accentColorVar(accent);
  return (
    <g
      className="arch-macro-node"
      role="button"
      tabIndex={0}
      aria-label={`Zoom into ${label}`}
      onClick={onClick}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          onClick();
        }
      }}
    >
      <rect
        className="arch-node-bg"
        x={x}
        y={y}
        width={w}
        height={h}
        fill="var(--av-bg)"
        stroke="var(--av-border-strong)"
        strokeWidth={1.15}
      />
      <rect x={x} y={y} width={w} height={3.5} fill={stripe} />
      <text
        x={x + w / 2}
        y={y + h / 2 + 6}
        textAnchor="middle"
        className="arch-macro-label"
      >
        {label}
      </text>
    </g>
  );
};

export const MacroArchitecture: React.FC<MacroArchitectureProps> = ({ trace, onZoomBlock }) => {
  const best = trace.predictions[0];
  const spineY = 186;
  const branchY = 92;

  return (
    <svg viewBox="0 0 1060 276" className="arch-svg arch-svg--macro" aria-label="GPT-2 Horizontal Architecture">
      <SvgMarkers prefix="macro" />

      {/* Left Input Text */}
      <text
        x={82}
        y={spineY - 8}
        textAnchor="middle"
        className="av-svg-label-strong"
        style={{ fontSize: '12px', fill: 'var(--av-ink)' }}
      >
        "Attention is
      </text>
      <text
        x={82}
        y={spineY + 10}
        textAnchor="middle"
        className="av-svg-label-strong"
        style={{ fontSize: '12px', fill: 'var(--av-ink)' }}
      >
        all you"
      </text>
      <line
        x1={134}
        y1={spineY}
        x2={166}
        y2={spineY}
        stroke="var(--av-border-strong)"
        strokeWidth={1.5}
        markerEnd="url(#macro-muted)"
      />

      {/* Block 1: Embedding */}
      <MacroBlockNode
        x={168}
        y={spineY - 34}
        w={136}
        h={68}
        label="Embedding"
        accent="ink"
        onClick={() => onZoomBlock('embed')}
      />

      {/* Wire: Embedding -> Transformer Block */}
      <line
        x1={304}
        y1={spineY}
        x2={342}
        y2={spineY}
        stroke="var(--av-border-strong)"
        strokeWidth={1.5}
      />

      {/* Transformer Block ×12 enclosure */}
      <rect
        x={342}
        y={32}
        width={438}
        height={206}
        fill="var(--av-surface)"
        fillOpacity={0.5}
        stroke="var(--av-border-strong)"
        strokeWidth={1}
        strokeDasharray="4 3"
      />
      <text
        x={768}
        y={258}
        textAnchor="end"
        className="av-svg-label-strong"
        style={{ fontSize: '13px', fill: 'var(--av-ink-muted)' }}
      >
        ×{GPT2_SPECS.nLayers}
      </text>

      {/* Horizontal Residual Stream spine inside Transformer Block */}
      <line
        x1={342}
        y1={spineY}
        x2={531}
        y2={spineY}
        stroke="var(--av-ink)"
        strokeWidth={1.7}
        markerEnd="url(#macro-ink)"
      />
      <line
        x1={557}
        y1={spineY}
        x2={735}
        y2={spineY}
        stroke="var(--av-ink)"
        strokeWidth={1.7}
        markerEnd="url(#macro-ink)"
      />
      <line
        x1={761}
        y1={spineY}
        x2={810}
        y2={spineY}
        stroke="var(--av-border-strong)"
        strokeWidth={1.5}
        markerEnd="url(#macro-muted)"
      />

      <text
        x={560}
        y={spineY + 24}
        textAnchor="middle"
        className="av-svg-label"
        style={{ fontSize: '10px' }}
      >
        Residual stream
      </text>

      {/* Self-Attention branch wires (up from spine -> block -> down to +) */}
      <circle cx={366} cy={spineY} r={3.2} fill="var(--av-ink)" />
      <path
        d={`M 366 ${spineY} L 366 ${branchY} L 382 ${branchY}`}
        fill="none"
        stroke="var(--av-accent-primary)"
        strokeWidth={1.45}
        markerEnd="url(#macro-primary)"
      />
      <path
        d={`M 526 ${branchY} L 544 ${branchY} L 544 ${spineY - 14}`}
        fill="none"
        stroke="var(--av-accent-primary)"
        strokeWidth={1.45}
        markerEnd="url(#macro-primary)"
      />

      {/* Block 2: Self-Attention */}
      <MacroBlockNode
        x={384}
        y={branchY - 32}
        w={142}
        h={64}
        label="Self-Attention"
        accent="primary"
        onClick={() => onZoomBlock('attention')}
      />

      {/* Residual Add 1 (+) */}
      <g
        transform={`translate(544, ${spineY})`}
        className="arch-junction"
        onClick={() => onZoomBlock('attention')}
      >
        <rect x={-12} y={-12} width={24} height={24} fill="var(--av-bg)" stroke="var(--av-ink)" strokeWidth={1.3} />
        <text y={4.5} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: '13.5px' }}>
          +
        </text>
      </g>

      {/* Feed-Forward branch wires */}
      <circle cx={576} cy={spineY} r={3.2} fill="var(--av-ink)" />
      <path
        d={`M 576 ${spineY} L 576 ${branchY} L 592 ${branchY}`}
        fill="none"
        stroke="var(--av-accent-tertiary)"
        strokeWidth={1.45}
        markerEnd="url(#macro-tertiary)"
      />
      <path
        d={`M 730 ${branchY} L 748 ${branchY} L 748 ${spineY - 14}`}
        fill="none"
        stroke="var(--av-accent-tertiary)"
        strokeWidth={1.45}
        markerEnd="url(#macro-tertiary)"
      />

      {/* Block 3: Feed-Forward */}
      <MacroBlockNode
        x={594}
        y={branchY - 32}
        w={136}
        h={64}
        label="Feed-Forward"
        accent="tertiary"
        onClick={() => onZoomBlock('mlp')}
      />

      {/* Residual Add 2 (+) */}
      <g
        transform={`translate(748, ${spineY})`}
        className="arch-junction"
        onClick={() => onZoomBlock('mlp')}
      >
        <rect x={-12} y={-12} width={24} height={24} fill="var(--av-bg)" stroke="var(--av-ink)" strokeWidth={1.3} />
        <text y={4.5} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: '13.5px' }}>
          +
        </text>
      </g>

      {/* Block 4: Output Head */}
      <MacroBlockNode
        x={812}
        y={spineY - 34}
        w={136}
        h={68}
        label="Output Head"
        accent="primary"
        onClick={() => onZoomBlock('output')}
      />

      {/* Output arrow + prediction */}
      <line
        x1={948}
        y1={spineY}
        x2={980}
        y2={spineY}
        stroke="var(--av-accent-primary)"
        strokeWidth={1.5}
        markerEnd="url(#macro-primary)"
      />
      <text
        x={1018}
        y={spineY - 3}
        textAnchor="middle"
        className="av-svg-label-strong"
        style={{ fontSize: '13px', fill: 'var(--av-accent-primary)' }}
      >
        "{best.token.trim()}"
      </text>
      <text
        x={1018}
        y={spineY + 14}
        textAnchor="middle"
        className="av-svg-label"
        style={{ fontSize: '10.5px', fill: 'var(--av-ink-muted)' }}
      >
        {(best.prob * 100).toFixed(1)}%
      </text>
    </svg>
  );
};

/* ==================== Level 2: Horizontal Zoomed Sub-Architecture ==================== */
interface SubArchitectureProps {
  block: BlockId;
  trace: ForwardTrace;
  activeStage: StageId | null;
  onSelectStage: (stage: StageId) => void;
  onSwitchBlock: (block: BlockId) => void;
}

const SubNode: React.FC<{
  id: StageId;
  x: number;
  y: number;
  w: number;
  h: number;
  label: string;
  active: boolean;
  passed: boolean;
  accent: 'ink' | 'primary' | 'secondary' | 'tertiary';
  onClick: (id: StageId) => void;
}> = ({ id, x, y, w, h, label, active, passed, accent, onClick }) => {
  const accentCol = accentColorVar(accent);
  return (
    <g
      className={`arch-sub-node ${active ? 'is-active' : ''}`}
      role="button"
      tabIndex={0}
      aria-current={active ? 'step' : undefined}
      onClick={() => onClick(id)}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          onClick(id);
        }
      }}
    >
      <rect
        className="arch-node-bg"
        x={x}
        y={y}
        width={w}
        height={h}
        fill={active ? 'var(--av-accent-soft)' : 'var(--av-bg)'}
        stroke={active ? accentCol : passed ? 'var(--av-ink)' : 'var(--av-border-strong)'}
        strokeWidth={active ? 1.85 : passed ? 1.15 : 1.05}
      />
      <rect
        x={x}
        y={y}
        width={w}
        height={3}
        fill={active || passed ? accentCol : 'var(--av-border)'}
      />
      <text
        x={x + w / 2}
        y={y + h / 2 + 5}
        textAnchor="middle"
        className="arch-sub-label"
        style={{ fill: active ? accentCol : 'var(--av-ink)' }}
      >
        {label}
      </text>
    </g>
  );
};

const PortalLink: React.FC<{
  x: number;
  cy: number;
  label: string;
  direction: 'left' | 'right';
  onClick: () => void;
}> = ({ x, cy, label, direction, onClick }) => {
  const w = 126;
  const h = 30;
  const iconSize = 14;
  const gap = 6;
  const estTextW = label.length * 6.7;
  const contentW = iconSize + gap + estTextW;
  const startX = direction === 'left' ? x + w - contentW - 6 : x + 6;

  return (
    <g
      className={`arch-portal arch-portal--${direction}`}
      role="button"
      tabIndex={0}
      aria-label={`Switch to ${label}`}
      onClick={onClick}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          onClick();
        }
      }}
    >
      {/* Borderless transparent hit target (soft tint on hover only) */}
      <rect
        className="arch-portal-hit"
        x={startX - 8}
        y={cy - h / 2}
        width={contentW + 16}
        height={h}
        rx={4}
        fill="transparent"
      />
      {direction === 'left' ? (
        <>
          <ArrowLeft
            className="arch-portal-icon"
            x={startX}
            y={cy - iconSize / 2}
            width={iconSize}
            height={iconSize}
            strokeWidth={1.75}
          />
          <text
            x={startX + iconSize + gap}
            y={cy + 3.8}
            textAnchor="start"
            className="arch-portal-label av-svg-label"
          >
            {label}
          </text>
        </>
      ) : (
        <>
          <text
            x={startX}
            y={cy + 3.8}
            textAnchor="start"
            className="arch-portal-label av-svg-label"
          >
            {label}
          </text>
          <ArrowRight
            className="arch-portal-icon"
            x={startX + estTextW + gap}
            y={cy - iconSize / 2}
            width={iconSize}
            height={iconSize}
            strokeWidth={1.75}
          />
        </>
      )}
    </g>
  );
};

export const SubArchitecture: React.FC<SubArchitectureProps> = ({
  block,
  trace,
  activeStage,
  onSelectStage,
  onSwitchBlock,
}) => {
  const activePos = activeStage ? STAGE_ORDER.indexOf(activeStage) : -1;
  const isPassed = (id: StageId) => activePos >= 0 && STAGE_ORDER.indexOf(id) <= activePos;

  const wireCol = (id: StageId, role: 'ink' | 'primary' | 'tertiary' = 'primary') => {
    if (!isPassed(id)) return 'var(--av-border-strong)';
    return accentColorVar(role);
  };
  const wireMark = (id: StageId, role: 'ink' | 'primary' | 'tertiary' = 'primary') =>
    isPassed(id) ? `url(#sub-${role})` : 'url(#sub-muted)';

  /* ---------- 1. Embedding Sub-Architecture (Horizontal) ---------- */
  if (block === 'embed') {
    const cy = 96;
    return (
      <svg key="embed" viewBox="0 0 780 192" className="arch-svg arch-svg--sub arch-zoom-enter" aria-label="Embedding Sub-Architecture">
        <SvgMarkers prefix="sub" />

        <text
          x={82}
          y={cy - 7}
          textAnchor="middle"
          className="av-svg-label-strong"
          style={{ fontSize: '12px', fill: 'var(--av-ink)' }}
        >
          "Attention is
        </text>
        <text
          x={82}
          y={cy + 11}
          textAnchor="middle"
          className="av-svg-label-strong"
          style={{ fontSize: '12px', fill: 'var(--av-ink)' }}
        >
          all you"
        </text>
        <line
          x1={134}
          y1={cy}
          x2={182}
          y2={cy}
          stroke={wireCol('tokenize', 'ink')}
          strokeWidth={1.5}
          markerEnd={wireMark('tokenize', 'ink')}
        />

        <SubNode
          id="tokenize"
          x={184}
          y={cy - 30}
          w={150}
          h={60}
          label="BPE"
          active={activeStage === 'tokenize'}
          passed={isPassed('tokenize')}
          accent="ink"
          onClick={onSelectStage}
        />

        <line
          x1={334}
          y1={cy}
          x2={394}
          y2={cy}
          stroke={wireCol('embed', 'primary')}
          strokeWidth={1.5}
          markerEnd={wireMark('embed', 'primary')}
        />

        <SubNode
          id="embed"
          x={396}
          y={cy - 30}
          w={150}
          h={60}
          label="Embed"
          active={activeStage === 'embed'}
          passed={isPassed('embed')}
          accent="primary"
          onClick={onSelectStage}
        />

        <line
          x1={546}
          y1={cy}
          x2={616}
          y2={cy}
          stroke={wireCol('embed', 'ink')}
          strokeWidth={1.5}
          markerEnd={wireMark('embed', 'ink')}
        />

        <PortalLink
          x={622}
          cy={cy}
          label="Self-Attention"
          direction="right"
          onClick={() => onSwitchBlock('attention')}
        />
      </svg>
    );
  }

  /* ---------- 2. Self-Attention Sub-Architecture (Horizontal) ---------- */
  if (block === 'attention') {
    const spineY = 178;
    const branchY = 78;

    return (
      <svg key="attention" viewBox="0 0 980 236" className="arch-svg arch-svg--sub arch-zoom-enter" aria-label="Self-Attention Sub-Architecture">
        <SvgMarkers prefix="sub" />

        <PortalLink
          x={8}
          cy={spineY}
          label="Embedding"
          direction="left"
          onClick={() => onSwitchBlock('embed')}
        />

        {/* Subtle dashed sublayer frame */}
        <rect
          x={168}
          y={26}
          width={644}
          height={188}
          fill="var(--av-surface)"
          fillOpacity={0.42}
          stroke="var(--av-border-strong)"
          strokeWidth={1}
          strokeDasharray="4 3"
        />

        {/* Horizontal Residual Spine */}
        <line
          x1={142}
          y1={spineY}
          x2={746}
          y2={spineY}
          stroke={wireCol('res1', 'ink')}
          strokeWidth={isPassed('res1') ? 2.1 : 1.6}
          markerEnd={wireMark('res1', 'ink')}
        />
        <line
          x1={782}
          y1={spineY}
          x2={836}
          y2={spineY}
          stroke={wireCol('res1', 'ink')}
          strokeWidth={1.6}
          markerEnd={wireMark('res1', 'ink')}
        />
        <text
          x={468}
          y={spineY + 21}
          textAnchor="middle"
          className="av-svg-label"
          style={{ fontSize: '10px' }}
        >
          Residual
        </text>

        {/* Tap up from spine -> LN1 */}
        <circle cx={196} cy={spineY} r={3.2} fill={wireCol('ln1', 'ink')} />
        <path
          d={`M 196 ${spineY} L 196 ${branchY} L 222 ${branchY}`}
          fill="none"
          stroke={wireCol('ln1', 'primary')}
          strokeWidth={1.5}
          markerEnd={wireMark('ln1', 'primary')}
        />

        {/* LN1 -> QKV -> MHA -> W_O */}
        <line
          x1={314}
          y1={branchY}
          x2={346}
          y2={branchY}
          stroke={wireCol('qkv', 'primary')}
          strokeWidth={1.5}
          markerEnd={wireMark('qkv', 'primary')}
        />
        <line
          x1={460}
          y1={branchY}
          x2={492}
          y2={branchY}
          stroke={wireCol('attention', 'primary')}
          strokeWidth={1.5}
          markerEnd={wireMark('attention', 'primary')}
        />
        <line
          x1={598}
          y1={branchY}
          x2={630}
          y2={branchY}
          stroke={wireCol('attn_proj', 'primary')}
          strokeWidth={1.5}
          markerEnd={wireMark('attn_proj', 'primary')}
        />

        {/* W_O -> Res1 (+) */}
        <path
          d={`M 722 ${branchY} L 764 ${branchY} L 764 ${spineY - 18}`}
          fill="none"
          stroke={wireCol('res1', 'primary')}
          strokeWidth={1.5}
          markerEnd={wireMark('res1', 'primary')}
        />

        {/* Simple named nodes */}
        <SubNode
          id="ln1"
          x={224}
          y={branchY - 26}
          w={90}
          h={52}
          label="LN₁"
          active={activeStage === 'ln1'}
          passed={isPassed('ln1')}
          accent="primary"
          onClick={onSelectStage}
        />
        <SubNode
          id="qkv"
          x={348}
          y={branchY - 26}
          w={112}
          h={52}
          label="Q · K · V"
          active={activeStage === 'qkv'}
          passed={isPassed('qkv')}
          accent="primary"
          onClick={onSelectStage}
        />
        <SubNode
          id="attention"
          x={494}
          y={branchY - 26}
          w={104}
          h={52}
          label="MHA"
          active={activeStage === 'attention'}
          passed={isPassed('attention')}
          accent="primary"
          onClick={onSelectStage}
        />
        <SubNode
          id="attn_proj"
          x={632}
          y={branchY - 26}
          w={90}
          h={52}
          label="W_O"
          active={activeStage === 'attn_proj'}
          passed={isPassed('attn_proj')}
          accent="primary"
          onClick={onSelectStage}
        />

        {/* Residual Add (+) */}
        <g
          transform={`translate(764, ${spineY})`}
          className="arch-sub-node"
          role="button"
          tabIndex={0}
          aria-label="Residual Add"
          aria-current={activeStage === 'res1' ? 'step' : undefined}
          onClick={() => onSelectStage('res1')}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              onSelectStage('res1');
            }
          }}
        >
          <rect
            className="arch-node-bg"
            x={-16}
            y={-16}
            width={32}
            height={32}
            fill={activeStage === 'res1' ? 'var(--av-accent-primary)' : 'var(--av-bg)'}
            stroke={activeStage === 'res1' ? 'var(--av-accent-primary)' : 'var(--av-ink)'}
            strokeWidth={activeStage === 'res1' ? 1.85 : 1.4}
          />
          <text
            y={5.5}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: '16px', fill: activeStage === 'res1' ? '#FFFFFF' : 'var(--av-ink)' }}
          >
            +
          </text>
        </g>

        <PortalLink
          x={844}
          cy={spineY}
          label="Feed-Forward"
          direction="right"
          onClick={() => onSwitchBlock('mlp')}
        />
      </svg>
    );
  }

  /* ---------- 3. Feed-Forward Sub-Architecture (Horizontal) ---------- */
  if (block === 'mlp') {
    const spineY = 178;
    const branchY = 78;

    return (
      <svg key="mlp" viewBox="0 0 980 236" className="arch-svg arch-svg--sub arch-zoom-enter" aria-label="Feed-Forward Sub-Architecture">
        <SvgMarkers prefix="sub" />

        <PortalLink
          x={8}
          cy={spineY}
          label="Self-Attention"
          direction="left"
          onClick={() => onSwitchBlock('attention')}
        />

        {/* Subtle dashed sublayer frame */}
        <rect
          x={168}
          y={26}
          width={644}
          height={188}
          fill="var(--av-surface)"
          fillOpacity={0.42}
          stroke="var(--av-border-strong)"
          strokeWidth={1}
          strokeDasharray="4 3"
        />

        {/* Horizontal Residual Spine */}
        <line
          x1={142}
          y1={spineY}
          x2={746}
          y2={spineY}
          stroke={wireCol('res2', 'ink')}
          strokeWidth={isPassed('res2') ? 2.1 : 1.6}
          markerEnd={wireMark('res2', 'ink')}
        />
        <line
          x1={782}
          y1={spineY}
          x2={836}
          y2={spineY}
          stroke={wireCol('res2', 'ink')}
          strokeWidth={1.6}
          markerEnd={wireMark('res2', 'ink')}
        />
        <text
          x={468}
          y={spineY + 21}
          textAnchor="middle"
          className="av-svg-label"
          style={{ fontSize: '10px' }}
        >
          Residual
        </text>

        {/* Tap up from spine -> LN2 */}
        <circle cx={196} cy={spineY} r={3.2} fill={wireCol('ln2', 'ink')} />
        <path
          d={`M 196 ${spineY} L 196 ${branchY} L 222 ${branchY}`}
          fill="none"
          stroke={wireCol('ln2', 'tertiary')}
          strokeWidth={1.5}
          markerEnd={wireMark('ln2', 'tertiary')}
        />

        {/* LN2 -> FC1 -> GELU -> FC2 */}
        <line
          x1={314}
          y1={branchY}
          x2={346}
          y2={branchY}
          stroke={wireCol('mlp_up', 'tertiary')}
          strokeWidth={1.5}
          markerEnd={wireMark('mlp_up', 'tertiary')}
        />
        <line
          x1={460}
          y1={branchY}
          x2={492}
          y2={branchY}
          stroke={wireCol('gelu', 'tertiary')}
          strokeWidth={1.5}
          markerEnd={wireMark('gelu', 'tertiary')}
        />
        <line
          x1={598}
          y1={branchY}
          x2={630}
          y2={branchY}
          stroke={wireCol('mlp_down', 'tertiary')}
          strokeWidth={1.5}
          markerEnd={wireMark('mlp_down', 'tertiary')}
        />

        {/* FC2 -> Res2 (+) */}
        <path
          d={`M 722 ${branchY} L 764 ${branchY} L 764 ${spineY - 18}`}
          fill="none"
          stroke={wireCol('res2', 'tertiary')}
          strokeWidth={1.5}
          markerEnd={wireMark('res2', 'tertiary')}
        />

        {/* Simple named nodes */}
        <SubNode
          id="ln2"
          x={224}
          y={branchY - 26}
          w={90}
          h={52}
          label="LN₂"
          active={activeStage === 'ln2'}
          passed={isPassed('ln2')}
          accent="tertiary"
          onClick={onSelectStage}
        />
        <SubNode
          id="mlp_up"
          x={348}
          y={branchY - 26}
          w={112}
          h={52}
          label="FC₁"
          active={activeStage === 'mlp_up'}
          passed={isPassed('mlp_up')}
          accent="tertiary"
          onClick={onSelectStage}
        />
        <SubNode
          id="gelu"
          x={494}
          y={branchY - 26}
          w={104}
          h={52}
          label="GELU"
          active={activeStage === 'gelu'}
          passed={isPassed('gelu')}
          accent="secondary"
          onClick={onSelectStage}
        />
        <SubNode
          id="mlp_down"
          x={632}
          y={branchY - 26}
          w={90}
          h={52}
          label="FC₂"
          active={activeStage === 'mlp_down'}
          passed={isPassed('mlp_down')}
          accent="tertiary"
          onClick={onSelectStage}
        />

        {/* Residual Add (+) */}
        <g
          transform={`translate(764, ${spineY})`}
          className="arch-sub-node"
          role="button"
          tabIndex={0}
          aria-label="Residual Add"
          aria-current={activeStage === 'res2' ? 'step' : undefined}
          onClick={() => onSelectStage('res2')}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              onSelectStage('res2');
            }
          }}
        >
          <rect
            className="arch-node-bg"
            x={-16}
            y={-16}
            width={32}
            height={32}
            fill={activeStage === 'res2' ? 'var(--av-accent-primary)' : 'var(--av-bg)'}
            stroke={activeStage === 'res2' ? 'var(--av-accent-primary)' : 'var(--av-ink)'}
            strokeWidth={activeStage === 'res2' ? 1.85 : 1.4}
          />
          <text
            y={5.5}
            textAnchor="middle"
            className="av-svg-label-strong"
            style={{ fontSize: '16px', fill: activeStage === 'res2' ? '#FFFFFF' : 'var(--av-ink)' }}
          >
            +
          </text>
        </g>

        <PortalLink
          x={844}
          cy={spineY}
          label="Output Head"
          direction="right"
          onClick={() => onSwitchBlock('output')}
        />
      </svg>
    );
  }

  /* ---------- 4. Output Head Sub-Architecture (Horizontal) ---------- */
  const cy = 96;
  const best = trace.predictions[0];
  return (
    <svg key="output" viewBox="0 0 780 192" className="arch-svg arch-svg--sub arch-zoom-enter" aria-label="Output Head Sub-Architecture">
      <SvgMarkers prefix="sub" />

      <PortalLink
        x={14}
        cy={cy}
        label="Feed-Forward"
        direction="left"
        onClick={() => onSwitchBlock('mlp')}
      />

      <line
        x1={148}
        y1={cy}
        x2={214}
        y2={cy}
        stroke={wireCol('ln_f', 'ink')}
        strokeWidth={1.5}
        markerEnd={wireMark('ln_f', 'ink')}
      />

      <SubNode
        id="ln_f"
        x={216}
        y={cy - 30}
        w={150}
        h={60}
        label="LN_f"
        active={activeStage === 'ln_f'}
        passed={isPassed('ln_f')}
        accent="ink"
        onClick={onSelectStage}
      />

      <line
        x1={366}
        y1={cy}
        x2={426}
        y2={cy}
        stroke={wireCol('lm_head', 'primary')}
        strokeWidth={1.5}
        markerEnd={wireMark('lm_head', 'primary')}
      />

      <SubNode
        id="lm_head"
        x={428}
        y={cy - 30}
        w={150}
        h={60}
        label="LM Head"
        active={activeStage === 'lm_head'}
        passed={isPassed('lm_head')}
        accent="primary"
        onClick={onSelectStage}
      />

      <line
        x1={578}
        y1={cy}
        x2={644}
        y2={cy}
        stroke={wireCol('lm_head', 'primary')}
        strokeWidth={1.5}
        markerEnd={wireMark('lm_head', 'primary')}
      />

      <text
        x={702}
        y={cy - 3}
        textAnchor="middle"
        className="av-svg-label-strong"
        style={{ fontSize: '13px', fill: 'var(--av-accent-primary)' }}
      >
        "{best.token.trim()}"
      </text>
      <text
        x={702}
        y={cy + 14}
        textAnchor="middle"
        className="av-svg-label"
        style={{ fontSize: '10.5px', fill: 'var(--av-ink-muted)' }}
      >
        {(best.prob * 100).toFixed(1)}%
      </text>
    </svg>
  );
};
