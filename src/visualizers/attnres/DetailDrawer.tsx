import React from 'react';
import { TokenPicker } from './ArchitectureZoom';
import { X } from 'lucide-react';
import { MathTex } from '../../lib';
import {
  BlockCacheVisualizer,
  DepthAggregateVisualizer,
  DepthDynamicsVisualizer,
  DepthSoftmaxVisualizer,
  IntraBlockVisualizer,
  KeyRmsNormVisualizer,
  TwoPhaseBonusVisualizer,
} from './DetailVisualizers';
import {
  ATTNRES_SPECS,
  ATTNRES_STAGE_ORDER,
  AttnResStageId,
  AttnResTrace,
} from './engine';

interface AttnResDetailDrawerProps {
  viewSwitch: React.ReactNode;
  hidden: boolean;
  trace: AttnResTrace;
  tokenIdx: number;
  layerIdx: number;
  activeStage: AttnResStageId;
  onClose: () => void;
  onSelectToken: (idx: number) => void;
  onSelectLayer: (idx: number) => void;
}

const ATTNRES_STAGE_SPEC: Record<
  AttnResStageId,
  {
    name: string;
    bonus?: boolean;
    formulaTex: string;
    formulaNote: string;
    shapeTex: string;
    shapeNote: string;
    params: string;
    paramsCalc: string;
  }
> = {
  block_cache: {
    name: 'Block Representation Cache',
    formulaTex:
      '\\mathbf{V}_l = \\mathrm{stack}\\!\\left(\\mathbf{b}_0, \\mathbf{b}_1, \\dots, \\mathbf{b}_{n-1},\\, \\mathbf{b}_n^{i}\\right), \\qquad \\mathbf{b}_n = \\sum_{j \\in \\mathcal{B}_n} f_j(\\mathbf{h}_j)',
    formulaNote:
      'Instead of storing every sublayer output (O(Ld)), Block AttnRes groups S sublayers into N blocks. Completed blocks compress their residual deltas into one summary vector bₙ, reducing depth cache memory to O(Nd) while keeping the current block’s partial sum bₙⁱ fresh.',
    shapeTex:
      '\\underbrace{\\mathbf{b}_0, \\dots, \\mathbf{b}_{n-1}}_{n \\text{ completed blocks } (T \\times d)} \\;\\cup\\; \\underbrace{\\mathbf{b}_n^{i}}_{\\text{intra-block partial } (T \\times d)} \\longrightarrow \\underbrace{\\mathbf{V}_l}_{(m \\times T \\times d)}, \\quad m \\le N + 1',
    shapeNote:
      'This example groups 18 sublayers into 3 AttnRes blocks. Each block contains 3 Transformers, each with an attention sublayer and an MLP.',
    params: '0 extra parameters',
    paramsCalc: 'Activation cache only; reduces stored depth representations from O(L·T·d) to O(N·T·d).',
  },
  key_rmsnorm: {
    name: 'Key RMSNorm',
    formulaTex:
      '\\mathbf{k}_i = \\mathrm{RMSNorm}(\\mathbf{v}_i) = \\frac{\\mathbf{v}_i}{\\sqrt{\\frac{1}{d}\\sum_{j=1}^{d} v_{i,j}^2 + \\varepsilon}} \\odot \\boldsymbol{\\gamma}_l',
    formulaNote:
      'Normalizing every depth candidate vᵢ before scoring ensures deeper blocks with larger natural output magnitudes cannot hijack the softmax weights purely by norm.',
    shapeTex:
      '\\underbrace{\\mathbf{V}_l}_{(m \\times T \\times d)} \\xrightarrow{\\;\\mathrm{RMSNorm}\\text{ along } d\\;} \\underbrace{\\mathbf{K}_l}_{(m \\times T \\times d)}',
    shapeNote:
      'Normalizes each candidate vector independently per token across feature axis d (d = 4,096), preserving shape (m × T × d).',
    params: 'd = 4,096 / sublayer',
    paramsCalc: 'One RMSNorm scale vector γ ∈ ℝ^d per AttnRes router.',
  },
  depth_softmax: {
    name: 'Depth Attention (Pseudo-Query wₗ + Softmax)',
    formulaTex:
      '\\alpha_{i \\to l}(t) = \\frac{\\exp\\!\\left(\\mathbf{w}_l^{\\top} \\mathbf{k}_i(t)\\right)}{\\sum_{j=0}^{m-1} \\exp\\!\\left(\\mathbf{w}_l^{\\top} \\mathbf{k}_j(t)\\right)}, \\qquad \\mathbf{w}_l \\in \\mathbb{R}^d \\;(\\text{0-init})',
    formulaNote:
      'Each sublayer learns a single zero-initialized pseudo-query vector wₗ that scores all prior normalized keys kᵢ(t) and normalizes them with Softmax over depth. This replaces rigid unit-weight residual additions (α ≡ 1) with content-dependent selective routing.',
    shapeTex:
      '\\underbrace{\\mathbf{w}_l^{\\top}}_{(1 \\times d)} \\times \\underbrace{\\mathbf{K}_l(t)^{\\top}}_{(d \\times m)} = \\underbrace{\\mathbf{z}_l(t)}_{(1 \\times m)} \\xrightarrow{\\;\\mathrm{softmax}\\;} \\underbrace{\\boldsymbol{\\alpha}_l(t)}_{(1 \\times m)}',
    shapeNote:
      'Because wₗ is zero-initialized, training begins smoothly with exact uniform weights α = 1/m, and decoupling wₗ from hₗ enables parallel Phase 1 inter-block batching.',
    params: 'd = 4,096 / sublayer',
    paramsCalc: 'A single learned vector wₗ ∈ ℝ^d per sublayer (~0.002% of total model parameters).',
  },
  depth_aggregate: {
    name: 'Convex Weighted Sum',
    formulaTex:
      '\\mathbf{h}_l(t) = \\sum_{i=0}^{m-1} \\alpha_{i \\to l}(t)\\, \\mathbf{v}_i(t), \\qquad \\sum_i \\alpha_{i \\to l} = 1',
    formulaNote:
      'Combines preceding block summaries and the current intra-block partial sum using convex weights (α ≥ 0, Σα = 1). Unlike standard additive PreNorm streams (hₗ = Σ vᵢ), activation norms stay strictly bounded across depth.',
    shapeTex:
      '\\underbrace{\\boldsymbol{\\alpha}_l}_{(T \\times m)} \\cdot \\underbrace{\\mathbf{V}_l}_{(m \\times T \\times d)} \\xrightarrow{\\;\\text{sum over } m\\;} \\underbrace{\\mathbf{h}_l}_{(T \\times d)}',
    shapeNote:
      'Contracts m depth candidates into one (T × d) input tensor hₗ that feeds directly into the Transformer sublayer.',
    params: '0',
    paramsCalc: 'Parameter-free weighted sum; negligible O(m·T·d) FLOPs.',
  },
  intra_sum: {
    name: 'Intra-Block Accumulation & Commit',
    formulaTex:
      '\\mathbf{b}_n^{i+1} = \\mathbf{b}_n^{i} + f_{n,i}(\\mathbf{h}_{n,i}), \\qquad \\mathbf{b}_n \\leftarrow \\mathbf{b}_n^{S} \\;\\;(\\text{at block boundary})',
    formulaNote:
      'Each attention or MLP sublayer reads the cache and any partial sum, then adds its output to the buffer. After the third pair, the six outputs form one cached vector per token.',
    shapeTex:
      '\\underbrace{\\mathbf{b}_n^{i}}_{(T \\times d)} + \\underbrace{f_{n,i}(\\mathbf{h}_{n,i})}_{(T \\times d)} = \\underbrace{\\mathbf{b}_n^{i+1}}_{(T \\times d)} \\xrightarrow{\\;i = S-1\\;} \\text{commit } \\mathbf{b}_n',
    shapeNote:
      'Preserves O(1) intra-block residual efficiency while giving later blocks clean O(N) inter-block attention access.',
    params: 'Host Transformer sublayers',
    paramsCalc: 'Internal Attention / MLP layers are unchanged; only cross-block residual routing is upgraded.',
  },
  depth_dynamics: {
    name: 'Depth Dynamics & PreNorm Dilution',
    formulaTex:
      '\\text{Standard: } \\|\\mathbf{h}_l\\|_2 = \\mathcal{O}(\\sqrt{l}\\text{ to } l) \\quad\\text{vs.}\\quad \\text{AttnRes: } \\|\\mathbf{h}_l\\|_2 \\le \\max_i \\|\\mathbf{v}_i\\|_2',
    formulaNote:
      'Fixed unit-weight PreNorm additions inflate hidden norms with depth, diluting deeper sublayer contributions and skewing backward gradients. Convex depth attention stabilizes norms and balances gradient flow across depth, matching a 1.25× compute baseline.',
    shapeTex:
      '\\text{Loss}(\\text{Block AttnRes},\\, C) \\approx \\text{Loss}(\\text{Baseline},\\, 1.25\\,C)',
    shapeNote:
      'Validated on scaling laws and Kimi Linear 48B/3B pre-training (1.4T tokens) with consistent gains on MATH, HumanEval, GPQA-Diamond, and MMLU.',
    params: '1.25× compute equivalent',
    paramsCalc: 'Achieved with < 4% training overhead and < 2% inference latency increase.',
  },
  two_phase: {
    name: 'Two-Phase Computation & Online Softmax Merge',
    bonus: true,
    formulaTex:
      '\\begin{aligned} \\text{Phase 1 (Parallel):}\\quad & (\\mathbf{o}_1, m_1, \\ell_1) = \\mathrm{AttnRes}\\!\\left(\\mathbf{W}_n,\\, [\\mathbf{b}_0, \\dots, \\mathbf{b}_{n-1}]\\right) \\\\ \\text{Phase 2 (Merge):}\\quad & m = \\max(m_1, s_{\\mathrm{intra}}), \\quad \\ell = e^{m_1 - m}\\ell_1 + e^{s_{\\mathrm{intra}} - m}, \\quad \\mathbf{h}_{n,i} = \\frac{e^{m_1 - m}\\ell_1\\,\\mathbf{o}_1 + e^{s_{\\mathrm{intra}} - m}\\,\\mathbf{b}_n^{i}}{\\ell} \\end{aligned}',
    formulaNote:
      'Because pseudo-queries Wₙ do not depend on intra-block activations, Phase 1 computes inter-block attention for all S sublayers in one parallel batched pass over cached blocks [b₀…bₙ₋₁]. Phase 2 then runs sublayers sequentially and merges the single intra-block partial sum bₙⁱ via exact FlashAttention-style Online Softmax.',
    shapeTex:
      '\\underbrace{\\mathbf{W}_n}_{(S \\times d)} \\times \\underbrace{\\mathbf{K}_{<n}^{\\top}}_{(d \\times n)} \\xrightarrow{\\;\\text{Phase 1 (1× HBM read)}\\;} (\\mathbf{o}_1, m_1, \\ell_1) \\xrightarrow{\\;\\text{Phase 2 (+ }\\mathbf{b}_n^i\\text{)}\\;} \\underbrace{\\mathbf{h}_{n,i}}_{(T \\times d)}',
    shapeNote:
      'Cuts HBM reads of cached historical blocks by S× and pairs with cache-based Pipeline Parallelism communication (passing only completed block summaries bₙ across PP stages).',
    params: 'Overhead: < 4% train · < 2% infer',
    paramsCalc: 'Mathematically identical to direct Block AttnRes softmax (max |Δ| < 10⁻¹⁵ in FP64).',
  },
};

export const AttnResDetailDrawer: React.FC<AttnResDetailDrawerProps> = ({
  viewSwitch,
  hidden,
  trace,
  tokenIdx,
  layerIdx,
  activeStage,
  onClose,
  onSelectToken,
  onSelectLayer,
}) => {
  const spec = ATTNRES_STAGE_SPEC[activeStage];
  const stepNum = ATTNRES_STAGE_ORDER.indexOf(activeStage) + 1;

  return (
    <aside className="detail-drawer" aria-label={`${spec.name} details`} hidden={hidden}>
      <div className="drawer-navigation">{viewSwitch}</div>
      <header className="drawer-header">
        <div className="drawer-header-inner">
          <div className="drawer-title-group">
            <span className="drawer-step">
              {spec.bonus
                ? 'BONUS'
                : `${String(stepNum).padStart(2, '0')} / ${String(ATTNRES_STAGE_ORDER.length).padStart(2, '0')}`}
            </span>
            <h2 className="drawer-title">{spec.name}</h2>
          </div>

          <div className="drawer-header-right">
            <div className="attnres-layer-strip" role="group" aria-label="Select sublayer">
              {Array.from({ length: ATTNRES_SPECS.nSublayers }, (_, i) => (
                <button
                  key={i}
                  type="button"
                  aria-pressed={i === layerIdx}
                  className={`attnres-layer-pill ${(i + 1) % ATTNRES_SPECS.blockSize === 0 ? 'is-block-end' : ''} ${i === layerIdx ? 'is-active' : ''}`}
                  onClick={() => onSelectLayer(i)}
                >
                  L{i + 1}
                </button>
              ))}
            </div>

            {activeStage !== 'depth_dynamics' && (
              <TokenPicker trace={trace} tokenIdx={tokenIdx} onSelectToken={onSelectToken} />
            )}

            <button type="button" className="drawer-close" onClick={onClose} aria-label="Close detail view">
              <X size={16} strokeWidth={1.75} />
            </button>
          </div>
        </div>
      </header>

      <div className="drawer-body">
        {activeStage === 'block_cache' && (
          <BlockCacheVisualizer
            trace={trace}
            tokenIdx={tokenIdx}
            layerIdx={layerIdx}
            onSelectLayer={onSelectLayer}
          />
        )}

        {activeStage === 'key_rmsnorm' && (
          <KeyRmsNormVisualizer trace={trace} tokenIdx={tokenIdx} layerIdx={layerIdx} />
        )}

        {activeStage === 'depth_softmax' && (
          <DepthSoftmaxVisualizer
            trace={trace}
            tokenIdx={tokenIdx}
            layerIdx={layerIdx}
            onSelectLayer={onSelectLayer}
          />
        )}

        {activeStage === 'depth_aggregate' && (
          <DepthAggregateVisualizer trace={trace} tokenIdx={tokenIdx} layerIdx={layerIdx} />
        )}

        {activeStage === 'intra_sum' && (
          <IntraBlockVisualizer trace={trace} tokenIdx={tokenIdx} layerIdx={layerIdx} onSelectLayer={onSelectLayer} />
        )}

        {activeStage === 'depth_dynamics' && (
          <DepthDynamicsVisualizer trace={trace} layerIdx={layerIdx} onSelectLayer={onSelectLayer} />
        )}

        {activeStage === 'two_phase' && (
          <TwoPhaseBonusVisualizer
            trace={trace}
            tokenIdx={tokenIdx}
            layerIdx={layerIdx}
            onSelectLayer={onSelectLayer}
          />
        )}

        <section className="drawer-notes" aria-label="Mathematical notes">
          <div className="drawer-note-item">
            <span className="av-readout-label">Formula</span>
            <div className="drawer-note-formula">
              <MathTex tex={spec.formulaTex} display />
            </div>
            <p className="drawer-note-desc">{spec.formulaNote}</p>
          </div>

          <div className="drawer-note-item">
            <span className="av-readout-label">Dimensions</span>
            <div className="drawer-shape">
              <MathTex tex={spec.shapeTex} display />
            </div>
            <p className="drawer-note-desc">{spec.shapeNote}</p>
          </div>

          <div className="drawer-note-item">
            <span className="av-readout-label">
              {spec.bonus ? 'Systems Overhead' : 'Parameters count'}
            </span>
            <div className="drawer-note-val">{spec.params}</div>
            <p className="drawer-note-desc drawer-note-calc">{spec.paramsCalc}</p>
          </div>
        </section>
      </div>
    </aside>
  );
};
