import React, { useEffect, useId, useLayoutEffect, useRef } from 'react';
import { getDisplaySlots, SvgEllipsisStrip } from './AttentionVisualizers';
import { ForwardTrace, StageId } from './engine';
import { activationFill } from './VerticalBackbone';
import { FoldHorizontal } from 'lucide-react';
import { BLOCK_ORDER, BlockId, MacroBlockNode, blockMeta } from './ArchitectureZoom';
import './flow.css';

interface FlowProps {
  trace: ForwardTrace;
  tokenIdx: number;
  headIdx: number;
  onSelectToken: (index: number) => void;
  onSelectHead: (index: number) => void;
}

const teal = 'var(--av-accent-primary)';
const muted = 'var(--av-ink-muted)';
const matrixWidth = 248;

function Wire({ d }: { d: string }) {
  return <path d={d} className="flow-wire" markerEnd="var(--flow-tip)" />;
}

function Link({ from, to, label }: { from: number; to: number; label?: string }) {
  return (
    <g>
      <Wire d={`M${from} 0 H${to - 5}`} />
      {label && <text x={(from + to) / 2} y={-12} textAnchor="middle" fill={muted}>{label}</text>}
    </g>
  );
}

function Sum({ x }: { x: number }) {
  return (
    <g transform={`translate(${x} 0)`}>
      <circle r="16" fill="white" stroke={teal} strokeWidth="1.5" />
      <path d="M-7 0H7 M0 -7V7" stroke={teal} strokeWidth="1.6" />
    </g>
  );
}

interface ResidualBranchProps {
  inputEnd: number;
  branchEnd: number;
  height: number;
  label: string;
  children: React.ReactNode;
}

// The identity path stays on y=0. Only the pre-norm computation goes above it.
function ResidualBranch({ inputEnd, branchEnd, height, label, children }: ResidualBranchProps) {
  const fork = inputEnd + 56;
  const sum = branchEnd + 72;
  return (
    <g className="residual-branch">
      <path className="flow-wire residual-stream" d={`M${inputEnd} 0 H${sum - 20}`} markerEnd="var(--flow-tip-ink)" />
      <text x={(fork + sum) / 2} y={24} textAnchor="middle" fill={muted}>Residual · {label}</text>
      <circle cx={fork} cy={0} r={3.5} fill="currentColor" />
      <Wire d={`M${fork} 0 V${-height} h51`} />
      <g transform={`translate(0 ${-height})`}>{children}</g>
      <Wire d={`M${branchEnd} ${-height} H${sum} V-20`} />
      <Sum x={sum} />
      <Link from={sum + 16} to={sum + 70} />
    </g>
  );
}

const OpenStageContext = React.createContext<(stage: StageId) => void>(() => {});

interface TitleProps {
  x: number;
  y?: number;
  stage?: StageId;
  name: string;
}

function Title({ x, y = -162, stage, name }: TitleProps) {
  const openStage = React.useContext(OpenStageContext);
  return (
    <g transform={`translate(${x} ${y})`}>
      {stage ? (
        <foreignObject x={-10} y={5} width={matrixWidth + 10} height={36}>
          <button type="button" className="flow-title" onClick={() => openStage(stage)}>
            {name}
          </button>
        </foreignObject>
      ) : (
        <text y={30} className="flow-title">{name}</text>
      )}
    </g>
  );
}

function selectable(label: string, active: boolean, select: () => void) {
  return {
    role: 'button',
    className: 'flow-choice',
    tabIndex: 0,
    'aria-label': label,
    'aria-pressed': active,
    onClick: select,
    onKeyDown: (e: React.KeyboardEvent) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        select();
      }
    },
  };
}

interface MatrixProps extends Pick<FlowProps, 'tokenIdx' | 'onSelectToken'> {
  x: number;
  y?: number;
  name: string;
  values: number[][];
  dim?: number;
  stage?: StageId;
  title?: string;
  weights?: boolean;
}

// Each tensor is drawn once, between the operation that produces it and its consumer.
function Matrix({ x, y = 0, name, values, dim = 768, stage, title, tokenIdx, onSelectToken, weights }: MatrixProps) {
  const slots = weights
    ? values.map((_, i) => ({ vecIdx: i, label: String(i) }))
    : getDisplaySlots(values[0].length, dim);
  const cellWidth = weights ? 48 : 55;
  const cellX = (i: number) => weights ? i * 50 : i * 57 + (i === 3 ? 22 : 0);
  const rowH = 26;
  const top = -values.length * rowH / 2;
  return (
    <g transform={`translate(${x} ${y})`}>
      {stage && title && <Title x={0} stage={stage} name={title} />}
      <text y={top - 27} fontWeight="600">{name}</text>
      <text x={matrixWidth} y={top - 27} textAnchor="end" fill={muted}>{values.length} × {dim}</text>
      {slots.map(({ label }, i) => (
        <text key={label} x={cellX(i) + cellWidth / 2} y={top - 7} textAnchor="middle" fill={muted} fontSize="11">{label}</text>
      ))}
      {values.map((row, r) => (
        <g key={r} transform={`translate(0 ${top + rowH * r})`}
          {...selectable(`${name}, position ${r}`, r === tokenIdx, () => onSelectToken(r))}>
          <rect width={matrixWidth} height={rowH - 2} fill="white" />
          {slots.map(({ vecIdx }, i) => {
            const val = row[vecIdx];
            const { color, opacity } = activationFill(val);
            const masked = weights && i > r;
            return (
              <g key={vecIdx} transform={`translate(${cellX(i)} 0)`}>
                <rect width={cellWidth} height={rowH - 2} fill={masked ? '#f4f5f6' : color}
                  fillOpacity={masked ? 1 : weights ? 0.08 + val * 0.68 : opacity * 0.76} />
                <text textAnchor="middle" x={cellWidth / 2} y={16}
                  fill={masked ? '#adb3ba' : 'currentColor'}>
                  {masked ? '–' : weights ? (100 * val).toFixed(0) + '%' : (val >= 0 ? '+' : '') + val.toFixed(2)}
                </text>
              </g>
            );
          })}
          {!weights && <text x={181} y={15} textAnchor="middle" fill={muted}>…</text>}
          <rect className="flow-outline" width={matrixWidth} height={rowH - 2} fill="none"
            stroke={r === tokenIdx ? teal : 'transparent'} strokeWidth={1.5} />
        </g>
      ))}
    </g>
  );
}

function Input({ trace, tokenIdx, onSelectToken }: FlowProps) {
  const { tokens, tokenIds } = trace.preset;
  const colors = ['#0b6276', '#a6530a', '#355f90', '#365e4b', '#634473'];
  return (
    <g>
      <Title x={48} name="String" />
      <text x={48} y={7} fontSize={21} fontWeight="500" xmlSpace="preserve">
        “
        {tokens.map((piece, i) => (
          <tspan key={i} fill={i === tokenIdx ? teal : 'currentColor'} fontWeight={i === tokenIdx ? 700 : 500}>{piece}</tspan>
        ))}
        ”
      </text>
      <Link from={282} to={354} label="BPE" />
      <Title x={354} stage="tokenize" name="Tokenization" />
      <text x={354} y={-95} fill={muted}>Position</text>
      <text x={417} y={-95} fill={muted}>Token</text>
      <text x={532} y={-95} textAnchor="end" fill={muted}>ID</text>
      {tokens.map((token, i) => (
        <g key={i} transform={`translate(354 ${(i - 2) * 34 - 15})`}
          {...selectable(`Trace ${token}`, i === tokenIdx, () => onSelectToken(i))}>
          <rect width="178" height="30" fill="white" />
          <rect width="178" height="30" fill={colors[i]} fillOpacity={i === tokenIdx ? 0.15 : 0.065}
            stroke={i === tokenIdx ? colors[i] : 'transparent'} className="flow-outline" />
          <text x={8} y={20} fill={muted}>{i}</text>
          <text x={63} y={20} fontWeight="600" fill={colors[i]}>{token.replace(/ /g, '␣')}</text>
          <text x={170} y={20} textAnchor="end">{tokenIds[i]}</text>
        </g>
      ))}
    </g>
  );
}

function Attention({ trace, tokenIdx, headIdx, onSelectHead, onSelectToken }: FlowProps) {
  const { heads, attnOut } = trace.layers[0];
  const head = heads[headIdx];
  const row = { tokenIdx, onSelectToken };
  return (
    <g>
      <Title x={1750} y={-322} stage="qkv" name="Q · K · V projection" />
      {(['q', 'k', 'v'] as const).map((key, i) => {
        const y = (i - 1) * 175;
        return (
          <g key={key}>
            <Wire d={`M1624 0 H1650 V${y} H1745`} />
            <text x={1698} y={y - 11} textAnchor="middle" fill={muted}>× W{['Q', 'K', 'V'][i]}</text>
            <Matrix x={1750} y={y} dim={64} name={key.toUpperCase() + ' · Head ' + (headIdx + 1)}
              values={head[key]} {...row} />
          </g>
        );
      })}
      <Title x={2120} y={-248} stage="attention" name="Causal attention" />
      <Wire d="M1998 -175 H2045 V-94 H2115" />
      <Wire d="M1998 0 H2045 V-94 H2115" />
      <text x={2062} y={-107} fill={muted}>QKᵀ</text>
      <Matrix x={2120} y={-94} name="Masked softmax" values={head.weights} dim={head.weights.length} weights {...row} />
      <Wire d="M2368 -94 H2428 V-20" />
      <Wire d="M1998 175 H2428 V20" />
      <circle cx={2428} cy={0} r={16} fill="white" stroke={teal} />
      <text x={2428} y={6} fontSize={20} textAnchor="middle" fill={teal}>×</text>
      <Link from={2444} to={2490} />
      <Matrix x={2490} name={'Context · Head ' + (headIdx + 1)} dim={64} values={head.context} {...row} />
      <Link from={2738} to={2840} label="Concat" />
      <text x={2840} y={-199} fontWeight={600}>12 heads · position {tokenIdx}</text>
      {heads.map((h, i) => (
        <g key={i} transform={`translate(2840 ${(i - 5.5) * 30 - 12})`}
          {...selectable(`Head ${i + 1}`, i === headIdx, () => onSelectHead(i))}>
          <rect className="flow-outline" width={160} height={24} fill="white" stroke={i === headIdx ? teal : 'transparent'} />
          <text x={6} y={16} fill={i === headIdx ? teal : muted}>{i + 1}</text>
          <SvgEllipsisStrip x={30} y={4} w={125} h={16} values={h.context[tokenIdx]} totalDim={64} />
        </g>
      ))}
      <Link from={3000} to={3130} label="× Wₒ" />
      <Matrix stage="attn_proj" title="Output projection" x={3130} name="Attention output" values={attnOut} {...row} />
    </g>
  );
}

function Prediction({ trace }: { trace: ForwardTrace }) {
  const best = trace.predictions[0];
  return (
    <g>
      <Wire d="M6598 51 H6660 V0 H6724" />
      <text x={6660} y={-14} textAnchor="middle" fill={muted}>Last row × Wₜₑᵀ</text>
      <path d="M6735 -83 H6730 V83 H6735" stroke={muted} fill="none" />
      <Title x={6740} stage="lm_head" name="LM head" />
      <text x={6740} y={-96} fill={muted}>Candidate</text>
      <text x={6850} y={-96} textAnchor="end" fill={muted}>Logit</text>
      <text x={7020} y={-96} textAnchor="end" fill={muted}>Softmax</text>
      {trace.predictions.map(({ token, logit, prob }, i) => (
        <g key={token} transform={`translate(6740 ${(i - 2) * 34})`}>
          <text y={5} fontWeight={i ? 400 : 600}>{token}</text>
          <text x={110} y={5} textAnchor="end">{logit.toFixed(1)}</text>
          <rect x={122} y={-9} width={100} height={18} fill="#eef1f3"/>
          <rect x={122} y={-9} width={prob * 100} height={18} fill={teal}/>
          <text x={280} y={5} textAnchor="end">{(prob * 100).toFixed(2)}%</text>
        </g>
      ))}
      <text x={6740} y={110} fill={muted}>Illustrative logits · five candidates</text>
      <Wire d="M7028 -68 H7070 V0 H7115" />
      <text x={7070} y={-83} textAnchor="middle" fill={muted}>Top 1</text>
      <Title x={7120} name="Next token" />
      <text x={7120} y={7} fontSize={20} xmlSpace="preserve">
        {trace.preset.label}<tspan fill={teal} fontWeight={700}>{best.token}</tspan>
      </text>
      <text x={7120} y={40} fill={muted}>Token ID {best.tokenId}</text>
    </g>
  );
}

function EmbeddingFlow(props: FlowProps) {
  const { trace, tokenIdx, onSelectToken } = props;
  const row = { tokenIdx, onSelectToken };
  return (
    <>
      <Input {...props} />
      <Title x={624} y={-272} stage="embed" name="Embedding" />
      <Wire d="M532 0 H568 V-120 H619" />
      <Wire d="M532 0 H568 V120 H619" />
      <Matrix x={624} y={-120} name="Token lookup" values={trace.tokEmb} {...row} />
      <Matrix x={624} y={120} name="Position lookup" values={trace.posEmb} {...row} />
      <Wire d="M872 -120 H944 V-20" />
      <Wire d="M872 120 H944 V20" />
      <Sum x={944} />
      <Link from={960} to={1016} />
      <Matrix x={1016} name="x₀ · Embeddings" values={trace.x0} {...row} />
    </>
  );
}

function AttentionFlow(props: FlowProps) {
  const { trace, tokenIdx, onSelectToken } = props;
  const row = { tokenIdx, onSelectToken };
  const layer = trace.layers[0];
  return (
    <>
      <ResidualBranch inputEnd={1264} branchEnd={3378} height={290} label="x₀">
        <Matrix stage="ln1" title="LayerNorm" x={1376} name="LN₁(x₀)" values={layer.ln1} {...row} />
        <Attention {...props} />
      </ResidualBranch>
      <Matrix stage="res1" title="Residual add" x={3520} name="h" values={layer.res1} {...row} />
    </>
  );
}

function FeedForwardFlow({ trace, tokenIdx, onSelectToken }: FlowProps) {
  const row = { tokenIdx, onSelectToken };
  const layer = trace.layers[0];
  return (
    <>
      <ResidualBranch inputEnd={3768} branchEnd={5208} height={220} label="h">
        <Matrix stage="ln2" title="LayerNorm" x={3880} name="LN₂(h)" values={layer.ln2} {...row} />
        <Link from={4128} to={4240} label="× W₁" />
        <Matrix stage="mlp_up" title="MLP expansion" x={4240} name="FC₁" values={layer.mlpPreAct} dim={3072} {...row} />
        <Link from={4488} to={4600} label="GELU" />
        <Matrix stage="gelu" title="Activation" x={4600} name="GELU(FC₁)" values={layer.mlpAct} dim={3072} {...row} />
        <Link from={4848} to={4960} label="× W₂" />
        <Matrix stage="mlp_down" title="MLP projection" x={4960} name="FC₂" values={layer.mlpOut} {...row} />
      </ResidualBranch>
      <Matrix stage="res2" title="Residual add" x={5350} name="x₁ · Block 1 output" values={layer.res2} {...row} />
    </>
  );
}

function OutputFlow({ trace, tokenIdx, onSelectToken }: FlowProps) {
  const row = { tokenIdx, onSelectToken };
  return (
    <>
      <Matrix x={5990} name="x₁₂" values={trace.layers[11].res2} {...row} />
      <Link from={6238} to={6350} label="LN_f" />
      <Matrix stage="ln_f" title="Final LayerNorm" x={6350} name="Final hidden states" values={trace.lnFinal} {...row} />
      <Prediction trace={trace} />
    </>
  );
}

function FullFlow(props: FlowProps) {
  const { trace } = props;
  return (
    <>
      <EmbeddingFlow {...props} />
      <circle cx={5650} cy={0} r={3} fill="#697681" />
      <path className="flow-wire" d="M5650 0 V-646 H5480" />
      <text x={5380} y={-641} textAnchor="middle" fill={muted} fontSize={16} fontWeight={600}>
        Transformer block × {trace.layers.length}
      </text>
      <Wire d="M5280 -646 H1290 V-4" />
      <AttentionFlow {...props} />
      <FeedForwardFlow {...props} />
      <Link from={5598} to={5710} />
      <g transform="translate(-280 0)">
        <OutputFlow {...props} />
      </g>
    </>
  );
}

// Crop the same drawing to a block's input and output, including shared tensors.
const blockBounds: Record<BlockId, [number, number]> = {
  embed: [0, 1264],
  attention: [1016, 3768],
  mlp: [3520, 5598],
  output: [5990, 7450],
};

// Leave room above the stream for each computation, especially the stacked Q/K/V matrices.
const flowLayout = {
  embed: { height: 766, spine: 383 },
  attention: { height: 810, spine: 675 },
  mlp: { height: 765, spine: 510 },
  output: { height: 766, spine: 383 },
  full: { height: 952, spine: 727 },
};

function BlockFlow({ block, ...props }: FlowProps & { block: BlockId }) {
  const { trace, tokenIdx, onSelectToken } = props;
  switch (block) {
    case 'embed': return <EmbeddingFlow {...props} />;
    case 'attention': return (
      <>
        <Matrix x={1016} name="x₀ · Embeddings" values={trace.x0}
          tokenIdx={tokenIdx} onSelectToken={onSelectToken} />
        <AttentionFlow {...props} />
      </>
    );
    case 'mlp': return (
      <>
        <Matrix x={3520} name="h · After attention" values={trace.layers[0].res1}
          tokenIdx={tokenIdx} onSelectToken={onSelectToken} />
        <FeedForwardFlow {...props} />
      </>
    );
    case 'output': return <OutputFlow {...props} />;
  }
}

function Diagram({ block, ...props }: FlowProps & { block?: BlockId }) {
  const id = useId().replace(/:/g, '');
  const [left, right] = block ? blockBounds[block] : [0, 7170];
  const { height, spine } = flowLayout[block ?? 'full'];
  const inset = block ? 20 : 0;
  return (
    <svg
      viewBox={`${left - inset} 0 ${right - left + 2 * inset} ${height}`}
      className="flow-diagram"
      aria-label={block ? blockMeta(block).label : 'GPT-2 forward pass'}
      style={{
        '--flow-tip': `url(#tip-${id})`,
        '--flow-tip-ink': `url(#tip-ink-${id})`,
      } as React.CSSProperties}
    >
      <defs>
        <marker id={`tip-${id}`} viewBox="0 0 8 8" refX={7} refY={4} markerWidth={6} markerHeight={6} orient="auto">
          <path d="M0 0L8 4L0 8Z" fill="#697681" />
        </marker>
        <marker id={`tip-ink-${id}`} viewBox="0 0 8 8" refX={7} refY={4} markerWidth={6} markerHeight={6} orient="auto">
          <path d="M0 0L8 4L0 8Z" fill="var(--av-ink)" />
        </marker>
      </defs>
      <g transform={`translate(0 ${spine})`}>
        {block ? <BlockFlow block={block} {...props} /> : <FullFlow {...props} />}
      </g>
    </svg>
  );
}

interface FlowCanvasProps extends FlowProps {
  block?: BlockId;
  hidden: boolean;
  onOpenStage: (stage: StageId) => void;
}

interface InlineProps extends FlowCanvasProps {
  expandedBlock: BlockId;
  onExpand: (block: BlockId) => void;
  onCollapse: () => void;
}

function CompactBlock({ block, expandedBlock, onExpand, trace }: Pick<InlineProps, 'expandedBlock' | 'onExpand' | 'trace'> & { block: BlockId }) {
  const meta = blockMeta(block);
  const branch = block === 'attention' || block === 'mlp';
  const color = block === 'attention' ? teal : 'var(--av-accent-tertiary)';
  const best = trace.predictions[0];
  // Keep the connecting span in the same SVG path as the stationary node.
  // Only the tensors between these two spans can scroll.
  const index = BLOCK_ORDER.indexOf(meta);
  const before = BLOCK_ORDER[index + 1]?.id === expandedBlock;
  const after = BLOCK_ORDER[index - 1]?.id === expandedBlock;
  const width = branch ? 208 : 282;
  const start = after ? -44 : 0;
  const end = before ? width + 44 : width;
  const baseWidth = branch ? 'var(--branch-width)' : 'var(--end-width)';
  return (
    <svg className={branch ? 'compact-branch' : 'compact-end'}
      style={{ width: `calc(${baseWidth} * ${end - start} / ${width})` }}
      viewBox={`${start} -150 ${end - start} 300`}>
      {branch ? (
        <>
          {block === 'attention' ? (
            <>
              <path d={`M${start} 0 H12`} className="flow-wire" />
              <path d={`M12 0 H172 M196 0 H${end}`} className="flow-wire residual-stream" />
            </>
          ) : (
            <>
              <path d={`M${start} 0 H172`} className="flow-wire residual-stream" />
              <path d={`M196 0 H${end}`} className="flow-wire" />
            </>
          )}
          <circle cx="12" cy="0" r="3" fill="currentColor" />
          <path d="M12 0 V-94 H184 V-14" fill="none" stroke={color} strokeWidth="1.5" />
          <path d="M180 -21 L184 -13 L188 -21" fill={color} />
          <rect x="172" y="-12" width="24" height="24" fill="white" stroke="currentColor" />
          <path d="M178 0 H190 M184 -6 V6" stroke="currentColor" />
        </>
      ) : block === 'embed' ? (
        <>
          <text x="55" y="-5" textAnchor="middle" fontSize="13" fontWeight="500">
            <tspan>“Attention is</tspan><tspan x="55" dy="18">all you”</tspan>
          </text>
          <path d={`M101 0 H${end}`} className="flow-wire" />
          <path d="M116 -4 L124 0 L116 4" fill={muted} />
        </>
      ) : (
        <>
          <path d={`M${start} 0 H198`} className="flow-wire" />
          <path d="M16 -4 L24 0 L16 4" fill={muted} />
          <path d="M190 -4 L198 0 L190 4" fill={muted} />
          <text x="240" y="-4" textAnchor="middle" fill={teal} fontSize="15" fontWeight="600">“{best.token.trim()}”</text>
          <text x="240" y="14" textAnchor="middle" fill={muted} fontSize="12">{(best.prob * 100).toFixed(1)}%</text>
        </>
      )}
      {before && (
        <path
          d={`M${end - 9} -5 L${end} 0 L${end - 9} 5Z`}
          fill={block === 'attention' ? 'var(--av-ink)' : muted}
        />
      )}
      <MacroBlockNode
        x={branch ? 27 : block === 'embed' ? 126 : 25} y={branch ? -126 : -32}
        w={142} h={64} label={meta.label} accent={meta.accent} onClick={() => onExpand(block)}
      />
    </svg>
  );
}

export function InlineArchitecture({ expandedBlock, onExpand, onCollapse, ...props }: InlineProps) {
  const rootRef = useRef<HTMLDivElement>(null);
  const { spine, height } = flowLayout[expandedBlock];

  useLayoutEffect(() => {
    const root = rootRef.current;
    if (props.hidden || !root) return;
    const canvas = root.querySelector<HTMLElement>('.expanded-block .flow-canvas');
    const svg = canvas?.querySelector<SVGSVGElement>('.flow-diagram');
    if (!canvas || !svg) return;

    const alignStream = () => {
      const iaRect = root.getBoundingClientRect();
      const svgRect = svg.getBoundingClientRect();
      if (!iaRect.height || !svgRect.height) return;
      const styles = getComputedStyle(root);
      const padTop = parseFloat(styles.paddingTop) || 0;
      const padBottom = parseFloat(styles.paddingBottom) || 0;
      const centerY = iaRect.top + padTop + (iaRect.height - padTop - padBottom) / 2;
      const streamY = svgRect.top + svgRect.height * (spine / height);
      root.style.setProperty('--stream-shift', `${streamY - centerY}px`);
    };

    const observer = new ResizeObserver(alignStream);
    observer.observe(root);
    observer.observe(canvas);
    observer.observe(svg);
    alignStream();
    return () => observer.disconnect();
  }, [expandedBlock, props.hidden, spine, height]);

  const renderBlock = (block: BlockId) => block === expandedBlock ? (
    <div className="expanded-block" key={block}>
      <button className="canvas-crumb fold-block" type="button" onClick={onCollapse}
        aria-label={`Collapse ${blockMeta(block).label}`}>
        <FoldHorizontal size={16} strokeWidth={1.75} /> {blockMeta(block).label}
      </button>
      <FlowCanvas {...props} block={block} />
    </div>
  ) : (
    <React.Fragment key={block}>
      <CompactBlock block={block} expandedBlock={expandedBlock} onExpand={onExpand} trace={props.trace} />
      <button type="button" className="compact-label" onClick={() => onExpand(block)}>
        {blockMeta(block).label}
      </button>
    </React.Fragment>
  );
  return (
    <div
      ref={rootRef}
      className="inline-architecture"
      style={{ '--stream-shift-fallback': `${(spine / height - 0.5) * 100}%` } as React.CSSProperties}
      hidden={props.hidden}
      onClick={e => {
        if (e.target instanceof Element && !e.target.closest('.expanded-block, button, [role="button"]')) {
          onCollapse();
        }
      }}
    >
      {BLOCK_ORDER.map(({ id }) => renderBlock(id))}
    </div>
  );
}

export function FlowCanvas({ hidden, onOpenStage, block, ...props }: FlowCanvasProps) {
  const viewport = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; moved: boolean } | null>(null);
  useLayoutEffect(() => {
    const el = viewport.current;
    if (!block || hidden || !el) return;
    const updateEdges = () => {
      el.classList.toggle('can-pan-left', el.scrollLeft > 1);
      el.classList.toggle('can-pan-right', el.scrollLeft + el.clientWidth < el.scrollWidth - 1);
    };
    const observer = new ResizeObserver(updateEdges);
    observer.observe(el);
    observer.observe(el.querySelector('.flow-diagram')!);
    el.addEventListener('scroll', updateEdges);
    updateEdges();
    return () => {
      observer.disconnect();
      el.removeEventListener('scroll', updateEdges);
    };
  }, [hidden, block]);
  useEffect(() => {
    if (!hidden) viewport.current?.focus({ preventScroll: true });
  }, [hidden]);
  return (
    <div
      ref={viewport}
      className="flow-canvas" tabIndex={0} aria-label="Data flow. Drag, scroll or use arrow keys."
      hidden={hidden}
      onPointerDown={e => {
        if (e.button !== 0 || !e.isPrimary || e.pointerType === 'touch') return;
        drag.current = { x: e.clientX, moved: false };
      }}
      onPointerMove={e => {
        const d = drag.current;
        if (!d || !(e.buttons & 1) || !e.isPrimary) return;
        const dx = d.x - e.clientX;
        if (!d.moved && Math.abs(dx) < 4) return;
        if (!d.moved) e.currentTarget.setPointerCapture(e.pointerId);
        d.moved = true;
        e.currentTarget.scrollLeft += dx;
        d.x = e.clientX;
      }}
      onPointerCancel={() => { drag.current = null; }}
      onPointerUp={() => { drag.current = null; }}
      onWheel={e => {
        const el = e.currentTarget;
        if (!e.ctrlKey && !e.shiftKey && !e.deltaX) {
          el.scrollLeft += e.deltaY * (e.deltaMode === 1 ? 16 : 1);
        }
      }}
      onKeyDown={e => {
        if (e.key === 'Home' || e.key === 'End') {
          e.preventDefault();
          e.currentTarget.scrollLeft = e.key === 'Home' ? 0 : e.currentTarget.scrollWidth;
        }
      }}
    >
      <OpenStageContext.Provider value={onOpenStage}>
        <Diagram {...props} block={block} />
      </OpenStageContext.Provider>
    </div>
  );
}
