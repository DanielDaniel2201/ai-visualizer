import React from 'react';
import { ForwardTrace, GPT2_SPECS, StageId } from './engine';

interface Group {
  title: string;
  hint: string;
  entry: StageId;
  steps: [StageId, string][];
}

const groups: Group[] = [
  {
    title: 'Input embedding', hint: 'Split the prompt into tokens and encode their positions.',
    entry: 'tokenize', steps: [['tokenize', 'Tokenization'], ['embed', 'Embedding']],
  },
  {
    title: 'Self-attention', hint: 'Mix information from the current and earlier tokens.',
    entry: 'attention', steps: [['ln1', 'Layer norm'], ['qkv', 'Query, key & value'],
      ['attention', 'Multi-head attention'], ['attn_proj', 'Output projection'], ['res1', 'Residual add']],
  },
  {
    title: 'Feed-forward', hint: 'Transform each token independently with an MLP.',
    entry: 'gelu', steps: [['ln2', 'Layer norm'], ['mlp_up', 'Expand'], ['gelu', 'GELU'],
      ['mlp_down', 'Project back'], ['res2', 'Residual add']],
  },
  {
    title: 'Next token', hint: 'Turn the final scores into probabilities.',
    entry: 'lm_head', steps: [['ln_f', 'Final layer norm'], ['lm_head', 'LM head']],
  },
];

function SymbolDiagram({ stage }: { stage: StageId }) {
  const points = [0, 1, 2, 3, 4];
  return (
    <svg width="80" height="48" viewBox="0 0 80 48" aria-hidden="true" fill="currentColor">
      {stage === 'tokenize' && points.map(i => (
        <rect key={i} x={6+i*14} y="10" width="11" height="28" rx="3" opacity={0.2+i*0.18} />
      ))}
      {stage === 'attention' && points.map(i => (
        <g key={i}>
          <path d={`M${8+i*16},36 Q${40+i*8},${-21+i*13} 72,36`} fill="none" stroke="currentColor" strokeWidth="1.6" />
          <circle cx={8+i*16} cy="36" r="4" />
        </g>
      ))}
      {stage === 'gelu' && points.map(i => (
        <g key={i}>
          <path d={`M10 24 L40 ${4+i*10} L70 24`} fill="none" stroke="currentColor" opacity=".5" />
          <circle cx="40" cy={4+i*10} r="3.5" />
          {i === 0 && <><circle cx="10" cy="24" r="4" /><circle cx="70" cy="24" r="4" /></>}
        </g>
      ))}
      {stage === 'lm_head' && [62, 37, 19].map((w,i) => (
        <rect key={i} x="8" y={8+i*13} width={w} height="7" rx="3" opacity={1-i*0.32} />
      ))}
    </svg>
  );
}

interface Props {
  trace: ForwardTrace;
  active: StageId | null;
  select: (id: StageId) => void;
}

export function Overview({ trace, active, select }: Props) {
  const best = trace.predictions[0];
  return (
    <nav className="model-flow" aria-label="GPT-2 stages">
      {!active && <header>
        <small className="av-mono">GPT-2 SMALL · FORWARD PASS</small>
        <h1>{trace.preset.label} <span>{best.token.trim()}</span></h1>
      </header>}
      {groups.map(({ title, hint, entry, steps }, i) => {
        const current = steps.some(([id]) => id === active);
        return (
          <React.Fragment key={entry}>
            {i === 1 && <small className="flow-repeat av-mono">Transformer block × {GPT2_SPECS.nLayers}</small>}
            <div className={current ? 'flow-group current' : 'flow-group'}>
              <button className="flow-row" onClick={() => select(entry)}>
                {!active && <SymbolDiagram stage={entry} />}
                <span>
                  <strong>{title}</strong>
                  {!active && <span className="flow-hint">{hint}</span>}
                </span>
                {!active && entry === 'lm_head' && <b>{best.token} · {(best.prob * 100).toFixed(1)}%</b>}
                <span aria-hidden="true">{current ? '↓' : '→'}</span>
              </button>
              {current && steps.map(([id, label]) => (
                <button key={id} className="flow-step" aria-current={active === id ? 'step' : undefined}
                  onClick={() => select(id)}>{label}</button>
              ))}
            </div>
          </React.Fragment>
        );
      })}
    </nav>
  );
}
