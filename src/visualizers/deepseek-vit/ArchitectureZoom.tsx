import React from 'react';
import { MacroBlockNode } from '../gpt2/ArchitectureZoom';
import { PatchTrace, VIT_IMAGE, VIT_SPECS, VitStageId } from './engine';

export type VitBlockId = 'patch_embed' | 'vit_encoder' | 'spatial_proj' | 'llm_handover';

export interface VitBlockMeta {
  id: VitBlockId;
  label: string;
  stages: VitStageId[];
  accent: 'ink' | 'primary' | 'tertiary';
}

export const VIT_BLOCK_ORDER: VitBlockMeta[] = [
  {
    id: 'patch_embed',
    label: 'Patch & Embed',
    stages: ['rgb', 'normalize', 'patchify', 'flatten_patch', 'patch_embed'],
    accent: 'ink',
  },
  {
    id: 'vit_encoder',
    label: 'ViT Encoder',
    stages: ['flatten_grid', 'vit_layers'],
    accent: 'primary',
  },
  {
    id: 'spatial_proj',
    label: 'Merge & Project',
    stages: ['unshuffle', 'projector'],
    accent: 'tertiary',
  },
  {
    id: 'llm_handover',
    label: 'LLM Input',
    stages: ['llm_input'],
    accent: 'primary',
  },
];

export const VIT_STAGE_SHORT_LABEL: Record<VitStageId, string> = {
  rgb: 'RGB',
  normalize: 'Normalize',
  patchify: 'Patchify',
  flatten_patch: 'Flatten I',
  patch_embed: 'Patch Embed',
  flatten_grid: 'Flatten II',
  vit_layers: 'ViT ×32',
  unshuffle: 'Unshuffle',
  projector: 'Projector',
  llm_input: 'Enter LLM',
};

export function vitBlockMeta(id: VitBlockId): VitBlockMeta {
  return VIT_BLOCK_ORDER.find((b) => b.id === id) ?? VIT_BLOCK_ORDER[0];
}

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

interface VitMacroArchitectureProps {
  imageUrl: string;
  activePatch: PatchTrace;
  onZoomBlock: (block: VitBlockId) => void;
}

export const VitMacroArchitecture: React.FC<VitMacroArchitectureProps> = ({
  imageUrl,
  activePatch,
  onZoomBlock,
}) => {
  const spineY = 186;
  const branchY = 92;

  // Input thumbnail geometry
  const imgSize = 68;
  const imgX = 36;
  const imgY = spineY - imgSize / 2;
  const activeDotX = imgX + ((activePatch.spec.col + 0.5) / VIT_IMAGE.cols) * imgSize;
  const activeDotY = imgY + ((activePatch.spec.row + 0.5) / VIT_IMAGE.rows) * imgSize;

  return (
    <svg
      viewBox="0 0 1060 276"
      className="arch-svg arch-svg--macro"
      aria-label="DeepSeek ViT Horizontal Architecture"
    >
      <SvgMarkers prefix="vit-macro" />

      {/* Left Input Image Thumbnail */}
      <g
        className="arch-macro-node"
        role="button"
        tabIndex={0}
        aria-label="Zoom into Patch & Embed"
        onClick={() => onZoomBlock('patch_embed')}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            onZoomBlock('patch_embed');
          }
        }}
      >
        <image
          href={imageUrl}
          x={imgX}
          y={imgY}
          width={imgSize}
          height={imgSize}
          preserveAspectRatio="xMidYMid slice"
        />
        <rect
          x={imgX}
          y={imgY}
          width={imgSize}
          height={imgSize}
          fill="none"
          stroke="var(--av-border-strong)"
          strokeWidth={1.15}
        />
        <circle
          cx={activeDotX}
          cy={activeDotY}
          r={3.2}
          fill="var(--av-accent-primary)"
          stroke="#ffffff"
          strokeWidth={1.2}
        />
        <text
          x={imgX + imgSize / 2}
          y={imgY + imgSize + 16}
          textAnchor="middle"
          className="av-svg-label-strong"
          style={{ fontSize: '10.5px', fill: 'var(--av-ink)' }}
        >
          {VIT_IMAGE.width}×{VIT_IMAGE.height}
        </text>
        <text
          x={imgX + imgSize / 2}
          y={imgY + imgSize + 29}
          textAnchor="middle"
          className="av-svg-label"
          style={{ fontSize: '9.5px' }}
        >
          RGB image
        </text>
      </g>

      {/* Wire: Image -> Patch & Embed */}
      <line
        x1={104}
        y1={spineY}
        x2={140}
        y2={spineY}
        stroke="var(--av-border-strong)"
        strokeWidth={1.5}
        markerEnd="url(#vit-macro-muted)"
      />

      {/* Block 1: Patch & Embed */}
      <MacroBlockNode
        x={142}
        y={spineY - 34}
        w={146}
        h={68}
        label="Patch & Embed"
        accent="ink"
        onClick={() => onZoomBlock('patch_embed')}
      />

      {/* Wire: Patch & Embed -> ViT Encoder enclosure */}
      <line
        x1={288}
        y1={spineY}
        x2={330}
        y2={spineY}
        stroke="var(--av-border-strong)"
        strokeWidth={1.5}
      />

      {/* ViT Encoder ×32 dashed enclosure */}
      <rect
        x={330}
        y={32}
        width={254}
        height={206}
        fill="var(--av-surface)"
        fillOpacity={0.5}
        stroke="var(--av-border-strong)"
        strokeWidth={1}
        strokeDasharray="4 3"
      />
      <text
        x={574}
        y={258}
        textAnchor="end"
        className="av-svg-label-strong"
        style={{ fontSize: '13px', fill: 'var(--av-ink-muted)' }}
      >
        ×{VIT_SPECS.vitLayers}
      </text>

      {/* Horizontal Residual Stream spine inside ViT Encoder */}
      <line
        x1={330}
        y1={spineY}
        x2={535}
        y2={spineY}
        stroke="var(--av-ink)"
        strokeWidth={1.7}
        markerEnd="url(#vit-macro-ink)"
      />
      <line
        x1={561}
        y1={spineY}
        x2={618}
        y2={spineY}
        stroke="var(--av-border-strong)"
        strokeWidth={1.5}
        markerEnd="url(#vit-macro-muted)"
      />
      <text
        x={448}
        y={spineY + 24}
        textAnchor="middle"
        className="av-svg-label"
        style={{ fontSize: '10px' }}
      >
        Residual stream
      </text>
      <text
        x={449}
        y={branchY + 48}
        textAnchor="middle"
        className="av-svg-label"
        style={{ fontSize: '9.5px', fill: 'var(--av-accent-primary)' }}
      >
        2D-RoPE
      </text>

      {/* ViT Encoder branch wires */}
      <circle cx={356} cy={spineY} r={3.2} fill="var(--av-ink)" />
      <path
        d={`M 356 ${spineY} L 356 ${branchY} L 374 ${branchY}`}
        fill="none"
        stroke="var(--av-accent-primary)"
        strokeWidth={1.45}
        markerEnd="url(#vit-macro-primary)"
      />
      <path
        d={`M 522 ${branchY} L 548 ${branchY} L 548 ${spineY - 14}`}
        fill="none"
        stroke="var(--av-accent-primary)"
        strokeWidth={1.45}
        markerEnd="url(#vit-macro-primary)"
      />

      {/* Block 2: ViT Encoder */}
      <MacroBlockNode
        x={376}
        y={branchY - 32}
        w={146}
        h={64}
        label="ViT Encoder"
        accent="primary"
        onClick={() => onZoomBlock('vit_encoder')}
      />

      {/* Residual Add (+) */}
      <g
        transform={`translate(548, ${spineY})`}
        className="arch-junction"
        onClick={() => onZoomBlock('vit_encoder')}
      >
        <rect x={-12} y={-12} width={24} height={24} fill="var(--av-bg)" stroke="var(--av-ink)" strokeWidth={1.3} />
        <text y={4.5} textAnchor="middle" className="av-svg-label-strong" style={{ fontSize: '13.5px' }}>
          +
        </text>
      </g>

      {/* Block 3: Merge & Project (Pixel Unshuffle + 2-Layer MLP Projector) */}
      <MacroBlockNode
        x={620}
        y={spineY - 34}
        w={152}
        h={68}
        label="Merge & Project"
        accent="tertiary"
        onClick={() => onZoomBlock('spatial_proj')}
      />

      {/* Wire: Merge & Project -> LLM Input */}
      <line
        x1={772}
        y1={spineY}
        x2={808}
        y2={spineY}
        stroke="var(--av-accent-tertiary)"
        strokeWidth={1.5}
        markerEnd="url(#vit-macro-tertiary)"
      />

      {/* Block 4: LLM Input */}
      <MacroBlockNode
        x={810}
        y={spineY - 34}
        w={134}
        h={68}
        label="LLM Input"
        accent="primary"
        onClick={() => onZoomBlock('llm_handover')}
      />

      {/* Output arrow + token span readout */}
      <line
        x1={944}
        y1={spineY}
        x2={976}
        y2={spineY}
        stroke="var(--av-accent-primary)"
        strokeWidth={1.5}
        markerEnd="url(#vit-macro-primary)"
      />
      <text
        x={1016}
        y={spineY - 4}
        textAnchor="middle"
        className="av-svg-label-strong"
        style={{ fontSize: '13px', fill: 'var(--av-accent-primary)' }}
      >
        {VIT_IMAGE.imageTokens} + 6
      </text>
      <text
        x={1016}
        y={spineY + 13}
        textAnchor="middle"
        className="av-svg-label"
        style={{ fontSize: '10.5px', fill: 'var(--av-ink-muted)' }}
      >
        LLM tokens
      </text>
    </svg>
  );
};
