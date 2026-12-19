import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Info, Network, Workflow } from 'lucide-react';
import vitMountainUrl from '../assets/vit-mountain.jpg';
import { BreadcrumbItem } from '../components/PageHud';
import {
  VIT_BLOCK_ORDER,
  VIT_STAGE_SHORT_LABEL,
  VitBlockId,
  VitMacroArchitecture,
  vitBlockMeta,
} from './deepseek-vit/ArchitectureZoom';
import { VitDetailDrawer } from './deepseek-vit/DetailDrawer';
import { VitFlowCanvas, VitInlineArchitecture } from './deepseek-vit/FlowCanvas';
import {
  LANDMARK_PATCHES,
  VIT_SPECS,
  VitImageAssets,
  VitStageId,
  loadVitImageAssets,
  runVitForward,
  tracePixelLocation,
} from './deepseek-vit/engine';
import './deepseek-vit/vit.css';

interface DeepSeekVitDemoProps {
  onBreadcrumbsChange?: (items: BreadcrumbItem[]) => void;
}

function blockForVitStage(stage: VitStageId): VitBlockId {
  const found = VIT_BLOCK_ORDER.find((b) => b.stages.includes(stage));
  return found ? found.id : 'patch_embed';
}

const INITIAL_ASSETS: VitImageAssets = {
  paddedUrl: vitMountainUrl,
  channelUrls: [vitMountainUrl, vitMountainUrl, vitMountainUrl],
  pixels: new Uint8ClampedArray(0),
  ready: false,
};

const DEFAULT_LANDMARK = LANDMARK_PATCHES[1]; // Peak (row 23, col 32)

export const DeepSeekVitDemo: React.FC<DeepSeekVitDemoProps> = ({ onBreadcrumbsChange }) => {
  const [assets, setAssets] = useState<VitImageAssets>(INITIAL_ASSETS);
  const [patchIdx, setPatchIdx] = useState<number>(1);
  const [sampledPixel, setSampledPixel] = useState<{ y: number; x: number }>({
    y: DEFAULT_LANDMARK.row * VIT_SPECS.patch + Math.floor(VIT_SPECS.patch / 2),
    x: DEFAULT_LANDMARK.col * VIT_SPECS.patch + Math.floor(VIT_SPECS.patch / 2),
  });
  const [activeBlock, setActiveBlock] = useState<VitBlockId | null>(null);
  const [activeStage, setActiveStage] = useState<VitStageId | null>(null);
  const [flow, setFlow] = useState<'canvas' | VitStageId | null>(null);
  const [infoOpen, setInfoOpen] = useState<boolean>(false);
  const infoRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let cancelled = false;
    loadVitImageAssets(vitMountainUrl)
      .then((loaded) => {
        if (!cancelled) setAssets(loaded);
      })
      .catch(() => {
        // Retain fallback URL and procedural pixels if canvas extraction fails
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const showFlow = flow !== null;
  const flowStage = flow === 'canvas' ? null : flow;
  const detailStage = flowStage ?? activeStage;
  const isOverview = !detailStage && !showFlow && !activeBlock;
  const returnToFlow = useCallback(() => setFlow('canvas'), []);

  const trace = useMemo(
    () => runVitForward(assets.ready ? assets.pixels : null, assets.ready),
    [assets]
  );

  const activePatch = useMemo(
    () =>
      tracePixelLocation(
        assets.ready ? assets.pixels : null,
        trace.contextMean,
        sampledPixel.y,
        sampledPixel.x
      ),
    [assets, trace.contextMean, sampledPixel.y, sampledPixel.x]
  );

  const handleSelectLandmark = useCallback((idx: number) => {
    setPatchIdx(idx);
    const lm = LANDMARK_PATCHES[idx];
    if (lm) {
      setSampledPixel({
        y: lm.row * VIT_SPECS.patch + Math.floor(VIT_SPECS.patch / 2),
        x: lm.col * VIT_SPECS.patch + Math.floor(VIT_SPECS.patch / 2),
      });
    }
  }, []);

  const handleSamplePixel = useCallback((y: number, x: number) => {
    setSampledPixel({ y, x });
    const row = Math.floor(y / VIT_SPECS.patch);
    const col = Math.floor(x / VIT_SPECS.patch);
    const matched = LANDMARK_PATCHES.findIndex((l) => l.row === row && l.col === col);
    if (matched >= 0) setPatchIdx(matched);
  }, []);

  const zoomToBlock = useCallback((block: VitBlockId) => {
    setInfoOpen(false);
    setActiveBlock(block);
    setActiveStage(null);
  }, []);

  const zoomToOverview = useCallback(() => {
    setFlow(null);
    setActiveStage(null);
    setActiveBlock(null);
  }, []);

  const handleSelectDrawerStage = useCallback(
    (stage: VitStageId) => {
      if (showFlow) {
        setFlow(stage);
      } else {
        setActiveBlock(blockForVitStage(stage));
        setActiveStage(stage);
      }
    },
    [showFlow]
  );

  useEffect(() => {
    if (!infoOpen) return;
    const onPointerDown = (e: PointerEvent) => {
      if (infoRef.current && !infoRef.current.contains(e.target as Node)) {
        setInfoOpen(false);
      }
    };
    window.addEventListener('pointerdown', onPointerDown);
    return () => window.removeEventListener('pointerdown', onPointerDown);
  }, [infoOpen]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.key === 'Escape') {
        if (infoOpen) {
          setInfoOpen(false);
        } else if (showFlow) {
          setFlow(flowStage ? 'canvas' : null);
        } else if (activeStage) {
          setActiveStage(null);
        } else if (activeBlock) {
          setActiveBlock(null);
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [infoOpen, showFlow, flowStage, activeStage, activeBlock]);

  const currentBlockInfo = activeBlock ? vitBlockMeta(activeBlock) : null;

  useEffect(() => {
    if (!onBreadcrumbsChange) return;
    const items: BreadcrumbItem[] = [
      {
        label: 'DeepSeek ViT',
        onClick: showFlow || currentBlockInfo ? zoomToOverview : undefined,
      },
    ];
    if (showFlow) {
      items.push({ label: 'Panorama', onClick: flowStage ? returnToFlow : undefined });
    } else if (currentBlockInfo) {
      items.push({
        label: currentBlockInfo.label,
        onClick: activeStage ? () => setActiveStage(null) : undefined,
      });
    }
    const crumbStage = showFlow ? flowStage : activeStage;
    if (crumbStage) {
      items.push({
        label: VIT_STAGE_SHORT_LABEL[crumbStage],
        accent: true,
      });
    }
    onBreadcrumbsChange(items);
  }, [
    onBreadcrumbsChange,
    currentBlockInfo,
    activeStage,
    showFlow,
    flowStage,
    returnToFlow,
    zoomToOverview,
  ]);

  const viewSwitch = (
    <button
      type="button"
      className="canvas-crumb gpt-view-switch"
      onClick={() => {
        setInfoOpen(false);
        setFlow(showFlow ? null : 'canvas');
      }}
      aria-label={showFlow ? 'Back to previous view' : 'Panorama'}
    >
      {showFlow ? <Network size={16} strokeWidth={1.75} /> : <Workflow size={16} strokeWidth={1.75} />}
      <span>{showFlow ? (activeStage ? 'Module' : 'Architecture') : 'Panorama'}</span>
    </button>
  );

  return (
    <section className="gpt-canvas-root">
      {(flow === 'canvas' || !detailStage) && viewSwitch}

      {activeBlock && (
        <VitInlineArchitecture
          expandedBlock={activeBlock}
          onExpand={zoomToBlock}
          onCollapse={zoomToOverview}
          hidden={showFlow || !!activeStage}
          onOpenStage={setActiveStage}
          imageUrl={assets.paddedUrl}
          trace={trace}
          patchIdx={patchIdx}
          onSelectPatch={handleSelectLandmark}
        />
      )}

      {showFlow && (
        <VitFlowCanvas
          hidden={!!flowStage}
          onOpenStage={setFlow}
          imageUrl={assets.paddedUrl}
          trace={trace}
          patchIdx={patchIdx}
          onSelectPatch={handleSelectLandmark}
        />
      )}

      {detailStage ? (
        <VitDetailDrawer
          key={detailStage}
          hidden={flow === 'canvas'}
          viewSwitch={showFlow ? null : viewSwitch}
          assets={assets}
          trace={trace}
          activePatch={activePatch}
          patchIdx={patchIdx}
          activeStage={detailStage}
          onClose={flowStage ? returnToFlow : () => setActiveStage(null)}
          onSelectPatch={handleSelectLandmark}
          onSamplePixel={handleSamplePixel}
          onSelectStage={handleSelectDrawerStage}
        />
      ) : (
        isOverview && (
          <div className="gpt-arch-stage">
            <VitMacroArchitecture
              imageUrl={assets.paddedUrl}
              activePatch={activePatch}
              onZoomBlock={zoomToBlock}
            />

            <div className="vit-info-wrap" ref={infoRef}>
              {infoOpen && (
                <div className="vit-info-popover" role="dialog" aria-label="References">
                  <h3 className="vit-info-title">References</h3>
                  <ul className="vit-ref-list">
                    <li>
                      <a
                        href="https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json"
                        target="_blank"
                        rel="noreferrer"
                      >
                        DeepSeek-V4.1-Flash config.json
                      </a>
                    </li>
                    <li>
                      <a
                        href="https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/image_processor.py"
                        target="_blank"
                        rel="noreferrer"
                      >
                        DeepSeek-V4.1-Flash image_processor.py
                      </a>
                    </li>
                    <li>
                      <a
                        href="https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/vision.py"
                        target="_blank"
                        rel="noreferrer"
                      >
                        DeepSeek-V4.1-Flash vision.py
                      </a>
                    </li>
                  </ul>
                  <p className="vit-info-credit">
                    Sample photograph by Kalen Emsley (Unsplash, 768×768 padded to 770×770).
                  </p>
                </div>
              )}
              <button
                type="button"
                className={`vit-info-btn ${infoOpen ? 'is-open' : ''}`}
                aria-label="References"
                aria-expanded={infoOpen}
                title="References"
                onClick={() => setInfoOpen((open) => !open)}
              >
                <Info size={15} strokeWidth={1.8} />
              </button>
            </div>
          </div>
        )
      )}
    </section>
  );
};
