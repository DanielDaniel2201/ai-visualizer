import { ArrowRight, ChevronLeft, ChevronRight, Pause, Play, ZoomIn } from 'lucide-react';
import { activationFill } from '../gpt2/VerticalBackbone';
import { ATTNRES_SPECS, AttnResStageId, AttnResTrace, bufferRange, SublayerTrace } from './engine';

export const blocks = {
  embed: { label: 'Block Cache', stages: ['block_cache'] },
  attnres: { label: 'AttnRes', stages: ['key_rmsnorm', 'depth_softmax', 'depth_aggregate'] },
  block: { label: 'Sublayer & Buffer', stages: ['intra_sum'] },
  output: { label: 'Output Head', stages: ['depth_dynamics'] },
  twophase: { label: 'Two-Phase Engine', stages: ['two_phase'] },
} satisfies Record<string, { label: string; stages: AttnResStageId[] }>;

export type AttnResBlockId = keyof typeof blocks;

export const ATTNRES_STAGE_SHORT_LABEL: Record<AttnResStageId, string> = {
  block_cache: 'Block Cache',
  key_rmsnorm: 'Key RMSNorm',
  depth_softmax: 'Depth Attention',
  depth_aggregate: 'Weighted Sum',
  intra_sum: 'Intra-Block Sum',
  depth_dynamics: 'Depth Dynamics',
  two_phase: 'Two-Phase Engine',
};

export interface TokenProps {
  trace: AttnResTrace;
  tokenIdx: number;
  onSelectToken: (idx: number) => void;
}

export function TokenPicker({ trace, tokenIdx, onSelectToken }: TokenProps) {
  return (
    <div className="gpt-token-strip" role="group" aria-label="Select token">
      {trace.prompt.tokens.map((tok, i) => (
        <button type="button" key={i} aria-pressed={i === tokenIdx}
          className={`gpt-tok-pill ${i === tokenIdx ? 'is-active' : ''}`}
          onClick={() => onSelectToken(i)}>
          {tok.replace(/ /g, '␣')}
        </button>
      ))}
    </div>
  );
}

export function Vector({ values }: { values: number[] }) {
  return (
    <span className="ar-vector" aria-hidden="true">
      {values.map((v, i) => {
        const { color, opacity } = activationFill(v);
        return <span key={i} style={{ backgroundColor: color, opacity }} title={v.toFixed(3)} />;
      })}
    </span>
  );
}

export function share(weight: number) {
  if (weight === 0) return '0%';
  return weight < 0.0005 ? '<0.1%' : `${(weight * 100).toFixed(1)}%`;
}

export function BlockTimeline({ trace, layerIdx, onSelectLayer }: {
  trace: AttnResTrace;
  layerIdx: number;
  onSelectLayer: (index: number) => void;
}) {
  const { layers } = trace.modes.block;
  const { nBlocks, blockSize, transformersPerBlock } = ATTNRES_SPECS;
  return (
    <div className="ar-timeline">
      {Array.from({ length: nBlocks }, (_, i) => {
        const active = i === layers[layerIdx].blockIdx - 1;
        const name = `AttnRes Block ${i + 1}`;
        return (
          <div className={`ar-group${active ? ' is-current' : ''}`} key={i} role="group" aria-label={name}>
            <div className="ar-group-name">
              <strong>{name}</strong>
              <span>{i < layers[layerIdx].blockIdx - 1 ? `Cached b${i + 1}` : `L${i * blockSize + 1}–L${(i + 1) * blockSize}`}</span>
            </div>
            <div className="ar-transformers">
              {Array.from({ length: transformersPerBlock }, (_, j) => {
                const first = i * blockSize + j * 2;
                const label = `Transformer ${first / 2 + 1}`;
                return (
                  <div className="ar-pair" key={j} role="group" aria-label={label}>
                    <span>{label}</span>
                    {layers.slice(first, first + 2).map(l => (
                      <button type="button" key={l.layerIdx} aria-label={`Step to Layer ${l.layerIdx + 1}`}
                        aria-pressed={l.layerIdx === layerIdx} onClick={() => onSelectLayer(l.layerIdx)}>
                        L{l.layerIdx + 1} <span>{l.sublayerKind}</span>
                      </button>
                    ))}
                  </div>
                );
              })}
            </div>
          </div>
        );
      })}
    </div>
  );
}

function Sources({ layer, tokenIdx, zoom }: {
  layer: SublayerTrace;
  tokenIdx: number;
  zoom: (id: AttnResBlockId) => void;
}) {
  const cached = layer.twoPhase.interSources;
  const weights = layer.weights[tokenIdx];
  const row = (i: number) => {
    const source = layer.sources[i];
    return (
      <span className="ar-source" key={source.id}>
        <span>{source.kind === 'embed' ? 'Embedding' : source.kind === 'partial'
          ? bufferRange(layer) : `Block ${source.blockIdx}`}</span>
        <Vector values={source.values[tokenIdx]} />
        <strong>{share(weights[i])}</strong>
      </span>
    );
  };
  return (
    <div className="ar-sources">
      <button type="button" className="ar-node ar-cache" aria-label="Magnify Block Cache" onClick={() => zoom('embed')}>
        <span className="ar-name">Block Cache <ZoomIn /></span>
        {cached.map((_, i) => row(i))}
      </button>
      <button type="button" className="ar-node ar-buffer" aria-label="Magnify Intra-Block Buffer" onClick={() => zoom('block')}>
        <span className="ar-name">Buffer <ZoomIn /></span>
        {layer.partialBefore ? row(cached.length) : <span className="ar-empty">Empty at block start</span>}
      </button>
    </div>
  );
}

// Source rows and paths share a 32px pitch. Center the whole stack around the mixing node.
function ReadPaths({ layer, tokenIdx }: { layer: SublayerTrace; tokenIdx: number }) {
  const count = layer.twoPhase.interSources.length;
  const height = 2 * 48 + (count + 1) * 32 + 12;
  return (
    <svg className="ar-paths" aria-hidden="true" height={height} viewBox={`0 0 100 ${height}`} preserveAspectRatio="none">
      {layer.sources.map((src, i) => {
        const partial = src.kind === 'partial';
        const start = partial ? height - 25 : 55 + i * 32;
        const end = height / 2 + (i - (layer.sources.length - 1) / 2) * 15;
        const color = partial ? 'var(--av-accent-secondary)' : 'var(--av-accent-primary)';
        return (
          <g key={src.id} fill={color}>
            <path d={`M0 ${start} C44 ${start} 54 ${end} 94 ${end}`} fill="none" stroke={color}
              strokeWidth={1 + layer.weights[tokenIdx][i] * 3} vectorEffect="non-scaling-stroke" />
            <path d={`M91 ${end - 4} l9 4 -9 4Z`} />
          </g>
        );
      })}
    </svg>
  );
}

interface MacroProps extends TokenProps {
  hidden: boolean;
  layerIdx: number;
  isPlaying: boolean;
  onSelectLayer: (idx: number) => void;
  onTogglePlay: () => void;
  onZoomBlock: (id: AttnResBlockId) => void;
}

export function AttnResMacroArchitecture(props: MacroProps) {
  const { trace, tokenIdx, layerIdx, isPlaying, onSelectLayer, onTogglePlay, onZoomBlock: zoom } = props;
  const { layers } = trace.modes.block;
  const layer = layers[layerIdx];
  const { blockIdx, commitsBlock, sublayerKind } = layer;
  const next = layerIdx + 1;
  const { blockSize } = ATTNRES_SPECS;
  const cacheSize = blockIdx + Number(commitsBlock);
  const before = layer.partialBefore;
  return (
    <div className="ar-overview" hidden={props.hidden}>
      <div className="ar-board">
        <div className="ar-heading">
          <div className="ar-prompt"><span>Trace token</span><TokenPicker {...props} /></div>
          <button type="button" className="ar-link" aria-label="Magnify Output Head" onClick={() => zoom('output')}>
            Output Head <ArrowRight size={15} /> <strong>“{trace.prompt.predictions[0].token.trim()}”</strong> <ZoomIn size={15} />
          </button>
        </div>
        <div className="ar-diagram">
          <Sources layer={layer} tokenIdx={tokenIdx} zoom={zoom} />
          <ReadPaths layer={layer} tokenIdx={tokenIdx} />
          <span className="ar-read-arrow" aria-hidden="true">↓</span>
          <button type="button" className="ar-node ar-operation ar-mix" aria-label="Magnify AttnRes router" onClick={() => zoom('attnres')}>
            <span className="ar-name">AttnRes <ZoomIn /></span>
            <span>Weighted sum</span>
            <Vector values={layer.hIn[tokenIdx]} />
          </button>
          <span className="ar-arrow"><span>Input</span></span>
          <button type="button" className="ar-node ar-operation" aria-label={`Magnify Layer ${next}`} onClick={() => zoom('block')}>
            <span className="ar-name">L{next} · {sublayerKind} <ZoomIn /></span>
            <span>Sublayer output</span>
            <Vector values={layer.fOut[tokenIdx]} />
          </button>
          <span className="ar-arrow"><span>{before ? '+ Buffer' : 'Store'}</span></span>
          <button type="button" className="ar-node ar-result" aria-label="Magnify buffer update" onClick={() => zoom('block')}>
            <span className="ar-name">After L{next} <ZoomIn /></span>
            <span>Block Cache</span>
            <span className="ar-slots">
              {trace.modes.block.committedBlocks.map((src, i) => (
                <span key={src.id} className={i >= cacheSize ? 'empty' : commitsBlock && i === blockIdx ? 'added' : ''}>
                  {i < cacheSize ? src.shortLabel : '–'}
                </span>
              ))}
            </span>
            <span>Buffer{!commitsBlock && ` · ${bufferRange(layer, true)}`}</span>
            {commitsBlock ? <span className="ar-empty">Empty</span> : <Vector values={layer.partialAfter[tokenIdx]} />}
          </button>
        </div>
        <div className="ar-caption" aria-live={isPlaying ? 'off' : 'polite'}>
          <div className="ar-playback">
            <button type="button" aria-label="Previous layer" onClick={() => onSelectLayer((layerIdx + layers.length - 1) % layers.length)}><ChevronLeft /></button>
            <button type="button" aria-label={isPlaying ? 'Pause' : 'Play'} onClick={onTogglePlay}>
              {isPlaying ? <Pause fill="currentColor" /> : <Play fill="currentColor" />}
            </button>
            <button type="button" aria-label="Next layer" onClick={() => onSelectLayer(next % layers.length)}><ChevronRight /></button>
          </div>
          <strong>Block {blockIdx} · {layer.sublayerInBlock + 1}/{blockSize}</strong>
          <span>{commitsBlock
            ? `Save the sum of ${bufferRange(layer, true)} as b${blockIdx} in the cache and clear the buffer.`
            : before
              ? `Add L${next} to the buffer. L${next + 1} will read the sum of ${bufferRange(layer, true)} alongside the cache.`
              : `Read only the cache. L${next} starts a new buffer for this block.`}</span>
        </div>
        <BlockTimeline {...props} />
        <div className="ar-foot">
          <span><ZoomIn size={15} /> Select a module to inspect it</span>
          <button className="ar-link" type="button" onClick={() => zoom('twophase')}>Two-Phase Engine · Bonus <ArrowRight size={14} /></button>
        </div>
      </div>
    </div>
  );
}
