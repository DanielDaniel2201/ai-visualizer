import React from 'react';
import { ChevronLeft, ChevronRight, X } from 'lucide-react';
import { MathTex } from '../../lib';
import { VIT_STAGE_SHORT_LABEL } from './ArchitectureZoom';
import {
  FlattenPatchVisualizer,
  NormalizeVisualizer,
  PatchEmbedVisualizer,
  PatchifyVisualizer,
  RgbImageVisualizer,
} from './EarlyStageVisualizers';
import {
  FlattenGridVisualizer,
  LlmInputVisualizer,
  ProjectorVisualizer,
  UnshuffleVisualizer,
  VitLayersVisualizer,
} from './LateStageVisualizers';
import {
  PatchTrace,
  VIT_STAGE_ORDER,
  VitForwardTrace,
  VitImageAssets,
  VitStageId,
} from './engine';

interface VitDetailDrawerProps {
  viewSwitch: React.ReactNode;
  hidden: boolean;
  assets: VitImageAssets;
  trace: VitForwardTrace;
  activePatch: PatchTrace;
  patchIdx: number;
  activeStage: VitStageId;
  onClose: () => void;
  onSelectPatch: (idx: number) => void;
  onSamplePixel: (y: number, x: number) => void;
  onSelectStage: (stage: VitStageId) => void;
}

/** Stages where users sample directly on the image or 2D spatial grid (no preset pills in header). */
const DIRECT_SAMPLE_STAGES = new Set<VitStageId>([
  'rgb',
  'normalize',
  'patchify',
  'flatten_patch',
  'unshuffle',
  'llm_input',
]);

const VIT_STAGE_SPEC: Record<
  VitStageId,
  {
    name: string;
    formulaTex: string;
    formulaNote: string;
    shapeTex: string;
    shapeNote: string;
    params: string;
    paramsCalc: string;
  }
> = {
  rgb: {
    name: 'RGB Image & Channels',
    formulaTex: 'I \\in \\{0, 1, \\dots, 255\\}^{H \\times W \\times 3}',
    formulaNote:
      'The source 768×768 photograph is padded with neutral gray (127, 127, 127) to 770×770 so both dimensions divide evenly by the 14 px patch size, giving three uint8 color planes (R, G, B).',
    shapeTex:
      '\\underbrace{I_{\\mathrm{src}}}_{(768 \\times 768 \\times 3)} \\xrightarrow{\\;\\text{pad to multiple of } 14\\;} \\underbrace{I}_{(770 \\times 770 \\times 3)}',
    shapeNote:
      'Every pixel holds an integer (R, G, B) triplet in [0, 255]. DeepSeek-V4.1-Flash dynamically plans (H, W) under a 1,024 image-token budget.',
    params: '0',
    paramsCalc: 'Deterministic image preprocessing (image_processor.py) — no learnable weights.',
  },
  normalize: {
    name: 'Pixel Normalization',
    formulaTex: "x' = \\frac{\\frac{x}{255} - 0.5}{0.5} = \\frac{x}{127.5} - 1 \\in [-1,\\, 1]",
    formulaNote:
      'Maps every uint8 color component linearly from [0, 255] into the zero-centered floating-point range [−1, +1] so gradients and linear projections start well-conditioned without changing spatial layout.',
    shapeTex:
      '\\underbrace{I_{\\mathrm{uint8}}}_{(770 \\times 770 \\times 3)} \\xrightarrow{\\;\\text{element-wise rescale}\\;} \\underbrace{I_{\\mathrm{norm}}}_{(770 \\times 770 \\times 3)}',
    shapeNote:
      'Applied independently to every R, G, and B scalar; image height, width, and channel ordering remain identical.',
    params: '0',
    paramsCalc: 'Fixed affine normalization with mean = 0.5 and std = 0.5 per channel.',
  },
  patchify: {
    name: 'Patchify (14 × 14)',
    formulaTex: 'N_r = \\frac{H}{P} = \\frac{770}{14} = 55, \\qquad N_c = \\frac{W}{P} = \\frac{770}{14} = 55',
    formulaNote:
      'Divides the normalized image into non-overlapping 14×14 pixel tiles, forming a 55×55 spatial grid of 3,025 patches that preserve 2D spatial order.',
    shapeTex:
      '\\underbrace{I_{\\mathrm{norm}}}_{(770 \\times 770 \\times 3)} \\xrightarrow{\\;\\text{tile } 14 \\times 14\\;} \\underbrace{\\text{Patches}}_{(55 \\times 55 \\times 14 \\times 14 \\times 3)}',
    shapeNote:
      'Each of the 3,025 patches is a local 14×14×3 visual crop covering x ∈ [14c, 14c+13] and y ∈ [14r, 14r+13].',
    params: '0',
    paramsCalc: 'Pure spatial partitioning (implemented jointly with Patch Embed via Conv2d kernel=14, stride=14).',
  },
  flatten_patch: {
    name: 'Flatten I (Patch → Vector)',
    formulaTex: 'x_{r,c} = \\mathrm{vec}\\!\\left(\\text{Patch}_{r,c}\\right) \\in \\mathbb{R}^{3 \\times 14 \\times 14} = \\mathbb{R}^{588}',
    formulaNote:
      'Separates each 14×14 patch into R, G, and B planes and scans them channel-by-channel, row-by-row into one 1×588 floating-point vector.',
    shapeTex:
      '\\underbrace{\\text{Patch}_{r,c}}_{(3 \\times 14 \\times 14)} \\xrightarrow{\\;\\text{channel-major flatten}\\;} \\underbrace{x_{r,c}}_{(1 \\times 588)}',
    shapeNote:
      'Indices 1–196 store Red pixels, 197–392 store Green pixels, and 393–588 store Blue pixels. Every pixel scalar enters exactly one patch vector.',
    params: '0',
    paramsCalc: 'Parameter-free reshape; no information is dropped.',
  },
  patch_embed: {
    name: 'Patch Embedding',
    formulaTex: 'h_0(r, c) = x_{r,c}\\, W_e + b_e, \\qquad W_e \\in \\mathbb{R}^{588 \\times 1024},\\; b_e \\in \\mathbb{R}^{1024}',
    formulaNote:
      'Projects every 588-dim flattened patch vector into a 1,024-dim visual embedding using a single shared linear map (mathematically identical to a 14×14 stride-14 2D convolution).',
    shapeTex:
      '\\underbrace{x_{r,c}}_{(1 \\times 588)} \\times \\underbrace{W_e}_{(588 \\times 1024)} + \\underbrace{b_e}_{(1024)} = \\underbrace{h_0(r,c)}_{(1 \\times 1024)}',
    shapeNote:
      'Applied identically to all 55×55 = 3,025 patches, turning raw pixel intensities into a 1,024-dim learned feature grid.',
    params: '603,136 (0.60M)',
    paramsCalc: 'W_e (588 × 1,024 = 602,112) + b_e (1,024) = 603,136 parameters.',
  },
  flatten_grid: {
    name: 'Flatten II (Grid → Sequence)',
    formulaTex: 'H_0[t] = h_0(r, c), \\qquad t = r \\cdot 55 + c \\in \\{0, \\dots, 3024\\}',
    formulaNote:
      'Unrolls the 55×55 patch embedding grid in row-major order into a (3,025 × 1,024) token sequence while retaining each patch’s 2D coordinates (r, c) for 2D-RoPE instead of adding a fixed positional vector.',
    shapeTex:
      '\\underbrace{h_0}_{(55 \\times 55 \\times 1024)} \\xrightarrow{\\;\\text{row-major flatten}\\;} \\underbrace{H_0}_{(3025 \\times 1024)}',
    shapeNote:
      'Unlike GPT-2’s additive W_pe lookup, DeepSeek ViT keeps H_0 pure and injects relative 2D geometry inside attention via rotary embeddings.',
    params: '0',
    paramsCalc: 'Parameter-free reshape preserving all 3,025 × 1,024 activations.',
  },
  vit_layers: {
    name: 'ViT Encoder (32 Layers + 2D-RoPE)',
    formulaTex:
      '\\tilde{q}_i = R(r_i, c_i)\\, q_i, \\quad \\tilde{k}_j = R(r_j, c_j)\\, k_j, \\quad \\mathrm{Attn} = \\mathrm{softmax}\\!\\left(\\frac{\\tilde{Q}\\tilde{K}^{\\top}}{\\sqrt{d_k}}\\right) V',
    formulaNote:
      '32 bidirectional Pre-LN Transformer layers refine all 3,025 patch tokens simultaneously. Inside every attention layer, 2D-RoPE rotates Q and K using each patch’s 2D grid coordinates (r, c) so scores reflect exact relative 2D offsets (Δr, Δc).',
    shapeTex:
      '\\underbrace{H_0}_{(3025 \\times 1024)} \\xrightarrow{\\;32 \\times \\text{ViT Block (2D-RoPE Attn + MLP)}\\;} \\underbrace{V}_{(3025 \\times 1024)}',
    shapeNote:
      'Input and output share the exact (3,025 × 1,024) shape; full bidirectional attention lets every visual patch attend across the entire image.',
    params: '~403M across 32 layers',
    paramsCalc: '32 Transformer blocks at d = 1,024 (QKV + W_O + 4× MLP + LayerNorms; 2D-RoPE frequencies are analytic).',
  },
  unshuffle: {
    name: 'Pad 57×57 & 3×3 Pixel Unshuffle',
    formulaTex: 'U[g] = \\big[\\, V_{\\mathrm{pad}}(s=0) \\;\\Vert\\; V_{\\mathrm{pad}}(s=1) \\;\\Vert\\; \\dots \\;\\Vert\\; V_{\\mathrm{pad}}(s=8) \\,\\big] \\in \\mathbb{R}^{9216}',
    formulaNote:
      'Unflattens the 3,025 tokens back to a 55×55 grid, zero-pads 2 columns on the right and 2 rows on the bottom to reach 57×57 (divisible by 3), and concatenates each 3×3 neighborhood of nine 1,024-dim vectors into one 9,216-dim vector.',
    shapeTex:
      '\\underbrace{V}_{(55 \\times 55 \\times 1024)} \\xrightarrow{\\;\\text{pad } (+2, +2)\\;} \\underbrace{V_{\\mathrm{pad}}}_{(57 \\times 57 \\times 1024)} \\xrightarrow{\\;3 \\times 3 \\text{ concat}\\;} \\underbrace{U}_{(19 \\times 19 \\times 9216) = (361 \\times 9216)}',
    shapeNote:
      'Compresses spatial token count by 9× (3,025 → 361) without discarding features: every original 1,024-dim vector survives once, plus (57² − 55²) × 1,024 = 229,376 border padding zeros.',
    params: '0',
    paramsCalc: 'Parameter-free zero-padding and 3×3 neighborhood concatenation.',
  },
  projector: {
    name: '2-Layer MLP Projector',
    formulaTex: 'P = \\mathrm{GELU}(U W_1 + b_1)\\, W_2 + b_2',
    formulaNote:
      'Maps every 9,216-dim spatially merged visual vector through a two-layer GELU MLP (9,216 → 5,120 → 5,120), aligning the vision encoder’s feature geometry directly into the DeepSeek LLM’s 5,120-dim embedding space.',
    shapeTex:
      '\\underbrace{U}_{(361 \\times 9216)} \\xrightarrow{\\;W_1\\,(9216 \\times 5120) + \\mathrm{GELU}\\;} \\underbrace{Z}_{(361 \\times 5120)} \\xrightarrow{\\;W_2\\,(5120 \\times 5120)\\;} \\underbrace{P}_{(361 \\times 5120)}',
    shapeNote:
      'Retains all 361 visual tokens while compressing width from 9,216 down to the exact LLM hidden size d_llm = 5,120.',
    params: '73,410,560 (73.41M)',
    paramsCalc: 'W_1 (9,216 × 5,120 + 5,120 = 47,191,040) + W_2 (5,120 × 5,120 + 5,120 = 26,219,520) = 73,410,560.',
  },
  llm_input: {
    name: 'Multimodal Sequence & LLM Entry',
    formulaTex: 'N_{\\mathrm{img}} = H_{\\mathrm{out}} \\cdot (W_{\\mathrm{out}} + 1) + 2 = 19 \\cdot (19 + 1) + 2 = 382',
    formulaNote:
      'Arranges the 361 projected visual tokens into 19 rows, appends a learned row-separator token (\\n) after each row to preserve 2D line structure, wraps the span with <|img_start|> and <|img_end|>, and concatenates text embeddings for the LLM.',
    shapeTex:
      '\\underbrace{\\langle\\text{boi}\\rangle}_{1} \\;\\Vert\\; \\underbrace{19 \\times (19\\text{ vis} + 1\\,\\backslash\\text{n})}_{380} \\;\\Vert\\; \\underbrace{\\langle\\text{eoi}\\rangle}_{1} \\;\\Vert\\; \\underbrace{E_{\\mathrm{text}}}_{(T_{\\mathrm{txt}})} \\;\\longrightarrow\\; \\underbrace{X_{\\mathrm{LLM}}}_{((382 + T_{\\mathrm{txt}}) \\times 5120)}',
    shapeNote:
      'The image occupies 382 sequence positions (under the 1,024-token dynamic cap), followed seamlessly by text embeddings in the exact same 5,120-dim space.',
    params: '15,360 (3 special tokens)',
    paramsCalc: '3 learned 5,120-dim boundary/newline embedding vectors (image_start, row_newline, image_end).',
  },
};

export const VitDetailDrawer: React.FC<VitDetailDrawerProps> = ({
  viewSwitch,
  hidden,
  assets,
  trace,
  activePatch,
  patchIdx,
  activeStage,
  onClose,
  onSelectPatch,
  onSamplePixel,
  onSelectStage,
}) => {
  const spec = VIT_STAGE_SPEC[activeStage];
  const stageIdx = VIT_STAGE_ORDER.indexOf(activeStage);
  const prevStage = stageIdx > 0 ? VIT_STAGE_ORDER[stageIdx - 1] : null;
  const nextStage = stageIdx < VIT_STAGE_ORDER.length - 1 ? VIT_STAGE_ORDER[stageIdx + 1] : null;
  const hidePresetBar = DIRECT_SAMPLE_STAGES.has(activeStage);

  return (
    <aside className="detail-drawer" aria-label={`${spec.name} details`} hidden={hidden}>
      <div className="drawer-navigation">{viewSwitch}</div>

      <div className="drawer-header">
        <div className="drawer-header-inner">
          <div className="drawer-title-group">
            <h2 className="drawer-title">{spec.name}</h2>
          </div>

          <div className="drawer-header-right">
            {!hidePresetBar && (
              <div className="gpt-token-strip" role="group" aria-label="Tracked image patches">
                {trace.patches.map((p, i) => {
                  const isActive =
                    activePatch.spec.row === p.spec.row && activePatch.spec.col === p.spec.col;
                  return (
                    <button
                      key={p.spec.id}
                      type="button"
                      className={`gpt-tok-pill av-mono ${isActive ? 'is-active' : ''}`}
                      onClick={() => onSelectPatch(i)}
                    >
                      {p.spec.label}
                    </button>
                  );
                })}
              </div>
            )}
            <button type="button" className="drawer-close" onClick={onClose} aria-label="Close">
              <X size={16} strokeWidth={1.75} />
            </button>
          </div>
        </div>
      </div>

      {/* PRIMARY STAGE: Interactive Visual Illustrations */}
      <div className="drawer-body">
        {activeStage === 'rgb' && (
          <RgbImageVisualizer
            assets={assets}
            activePatch={activePatch}
            onSamplePixel={onSamplePixel}
          />
        )}
        {activeStage === 'normalize' && (
          <NormalizeVisualizer
            assets={assets}
            activePatch={activePatch}
            onSamplePixel={onSamplePixel}
          />
        )}
        {activeStage === 'patchify' && (
          <PatchifyVisualizer
            assets={assets}
            activePatch={activePatch}
            onSamplePixel={onSamplePixel}
          />
        )}
        {activeStage === 'flatten_patch' && (
          <FlattenPatchVisualizer
            assets={assets}
            activePatch={activePatch}
            onSamplePixel={onSamplePixel}
          />
        )}
        {activeStage === 'patch_embed' && (
          <PatchEmbedVisualizer activePatch={activePatch} />
        )}
        {activeStage === 'flatten_grid' && (
          <FlattenGridVisualizer
            trace={trace}
            activePatch={activePatch}
            patchIdx={patchIdx}
            onSelectPatch={onSelectPatch}
          />
        )}
        {activeStage === 'vit_layers' && (
          <VitLayersVisualizer
            trace={trace}
            activePatch={activePatch}
            patchIdx={patchIdx}
            onSelectPatch={onSelectPatch}
          />
        )}
        {activeStage === 'unshuffle' && (
          <UnshuffleVisualizer
            activePatch={activePatch}
            onSamplePixel={onSamplePixel}
          />
        )}
        {activeStage === 'projector' && (
          <ProjectorVisualizer activePatch={activePatch} />
        )}
        {activeStage === 'llm_input' && (
          <LlmInputVisualizer
            activePatch={activePatch}
            onSamplePixel={onSamplePixel}
          />
        )}

        {/* Clean Previous / Next Stage Stepper */}
        <nav className="vit-stage-nav" aria-label="Step through ViT stages">
          <button
            type="button"
            className="vit-stage-nav-btn av-mono"
            disabled={!prevStage}
            onClick={() => prevStage && onSelectStage(prevStage)}
          >
            <ChevronLeft size={14} strokeWidth={1.75} />
            <span>{prevStage ? VIT_STAGE_SHORT_LABEL[prevStage] : 'Start'}</span>
          </button>
          <button
            type="button"
            className="vit-stage-nav-btn av-mono"
            disabled={!nextStage}
            onClick={() => nextStage && onSelectStage(nextStage)}
          >
            <span>{nextStage ? VIT_STAGE_SHORT_LABEL[nextStage] : 'Complete'}</span>
            <ChevronRight size={14} strokeWidth={1.75} />
          </button>
        </nav>

        {/* Scrollable Mathematical & Architectural Reference */}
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
            <span className="av-readout-label">Parameters count</span>
            <div className="drawer-note-val">{spec.params}</div>
            <p className="drawer-note-desc drawer-note-calc">{spec.paramsCalc}</p>
          </div>
        </section>
      </div>
    </aside>
  );
};
