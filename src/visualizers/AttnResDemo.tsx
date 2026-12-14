import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { Network, Workflow } from 'lucide-react';
import { BreadcrumbItem } from '../components/PageHud';
import {
  ATTNRES_STAGE_SHORT_LABEL,
  AttnResBlockId,
  AttnResMacroArchitecture,
  blocks,
} from './attnres/ArchitectureZoom';
import { AttnResDetailDrawer } from './attnres/DetailDrawer';
import { AttnResFlowCanvas, AttnResLens } from './attnres/FlowCanvas';
import {
  ATTNRES_SPECS,
  AttnResStageId,
  runAttnResForward,
} from './attnres/engine';
import './attnres/attnres.css';

interface AttnResDemoProps {
  onBreadcrumbsChange?: (items: BreadcrumbItem[]) => void;
}

export const AttnResDemo: React.FC<AttnResDemoProps> = ({ onBreadcrumbsChange }) => {
  const [tokenIdx, setTokenIdx] = useState<number>(4); // " you" (last token, matching GPT-2)
  // Start inside the second block, with a non-empty cache and a running sum.
  const [layerIdx, setLayerIdx] = useState(ATTNRES_SPECS.blockSize + 3);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [activeBlock, setActiveBlock] = useState<AttnResBlockId | null>(null);
  const [activeStage, setActiveStage] = useState<AttnResStageId | null>(null);
  const [flow, setFlow] = useState<'canvas' | AttnResStageId | null>(null);

  const showFlow = flow !== null;
  const flowStage = flow === 'canvas' ? null : flow;
  const detailStage = flowStage ?? activeStage;
  const isMacroOverview = !showFlow && !activeBlock && !detailStage;
  const returnToFlow = useCallback(() => setFlow('canvas'), []);
  const trace = useMemo(() => runAttnResForward(), []);

  const previousFocus = useRef<HTMLElement | null>(null);
  const root = useRef<HTMLElement>(null);
  useLayoutEffect(() => {
    if (isMacroOverview) {
      previousFocus.current?.focus({ preventScroll: true });
      previousFocus.current = null;
    } else if (flow !== 'canvas') {
      const target = detailStage ? '.drawer-close' : '.ar-close';
      root.current?.querySelector<HTMLElement>(target)?.focus({ preventScroll: true });
    }
  }, [isMacroOverview, detailStage, flow]);

  const zoomToBlock = useCallback((block: AttnResBlockId) => {
    setIsPlaying(false);
    if (document.activeElement instanceof HTMLElement && document.activeElement.closest('.ar-overview')) {
      previousFocus.current = document.activeElement;
    }
    setActiveBlock(block);
    setActiveStage(null);
  }, []);

  const zoomToOverview = useCallback(() => {
    setFlow(null);
    setActiveStage(null);
    setActiveBlock(null);
  }, []);

  const handleSelectLayer = useCallback((idx: number) => {
    setIsPlaying(false);
    setLayerIdx(idx);
  }, []);

  const handleTogglePlay = useCallback(() => {
    setIsPlaying((p) => !p);
  }, []);

  // Gentle auto-step interval while playing on the Level 1 overview
  useEffect(() => {
    if (!isPlaying || !isMacroOverview) return;
    const timer = window.setInterval(() => {
      setLayerIdx((prev) => (prev + 1) % ATTNRES_SPECS.nSublayers);
    }, 2800);
    return () => window.clearInterval(timer);
  }, [isPlaying, isMacroOverview]);

  // Keyboard navigation: Escape steps back up; ArrowLeft/Right & Space control walkthrough on Level 1
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.target instanceof HTMLInputElement) return;
      if (e.key === 'Escape') {
        setIsPlaying(false);
        if (showFlow) {
          setFlow(flowStage ? 'canvas' : null);
        } else if (activeStage) {
          setActiveStage(null);
        } else if (activeBlock) {
          setActiveBlock(null);
        }
        return;
      }
      if (isMacroOverview && !(e.target instanceof HTMLSelectElement)) {
        if (e.key === 'ArrowRight') {
          e.preventDefault();
          setIsPlaying(false);
          setLayerIdx((prev) => (prev + 1) % ATTNRES_SPECS.nSublayers);
        } else if (e.key === 'ArrowLeft') {
          e.preventDefault();
          setIsPlaying(false);
          setLayerIdx((prev) => (prev - 1 + ATTNRES_SPECS.nSublayers) % ATTNRES_SPECS.nSublayers);
        } else if (e.key === ' ') {
          if (e.target instanceof HTMLButtonElement) return;
          e.preventDefault();
          setIsPlaying((p) => !p);
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [showFlow, flowStage, activeStage, activeBlock, isMacroOverview]);

  const currentBlockInfo = activeBlock ? blocks[activeBlock] : null;

  useEffect(() => {
    if (!onBreadcrumbsChange) return;
    const items: BreadcrumbItem[] = [
      {
        label: 'Attention Residuals',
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
        label: ATTNRES_STAGE_SHORT_LABEL[crumbStage],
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
        setIsPlaying(false);
        setFlow(showFlow ? null : 'canvas');
      }}
      aria-label={showFlow ? 'Back to previous view' : 'Panorama'}
    >
      {showFlow ? <Network size={16} strokeWidth={1.75} /> : <Workflow size={16} strokeWidth={1.75} />}
      <span>{showFlow ? (activeStage ? 'Illustration' : activeBlock ? 'Module' : 'Architecture') : 'Panorama'}</span>
    </button>
  );

  return (
    <section ref={root} className="gpt-canvas-root ar-root">
      {(flow === 'canvas' || !detailStage) && viewSwitch}

      {activeBlock && (
        <AttnResLens
          block={activeBlock}
          onExpand={zoomToBlock}
          onCollapse={zoomToOverview}
          hidden={showFlow || !!activeStage}
          onOpenStage={setActiveStage}
          trace={trace}
          tokenIdx={tokenIdx}
          layerIdx={layerIdx}
          onSelectToken={setTokenIdx}
        />
      )}

      {showFlow && (
        <AttnResFlowCanvas
          hidden={!!flowStage}
          onOpenStage={setFlow}
          trace={trace}
          tokenIdx={tokenIdx}
          layerIdx={layerIdx}
          onSelectToken={setTokenIdx}
        />
      )}

      {detailStage && (
        <AttnResDetailDrawer
          key={detailStage}
          hidden={flow === 'canvas'}
          viewSwitch={showFlow ? null : viewSwitch}
          trace={trace}
          tokenIdx={tokenIdx}
          layerIdx={layerIdx}
          activeStage={detailStage}
          onClose={flowStage ? returnToFlow : () => setActiveStage(null)}
          onSelectToken={setTokenIdx}
          onSelectLayer={setLayerIdx}
        />
      )}

      <AttnResMacroArchitecture
        hidden={!isMacroOverview}
        trace={trace}
        tokenIdx={tokenIdx}
        layerIdx={layerIdx}
        isPlaying={isPlaying}
        onSelectToken={setTokenIdx}
        onSelectLayer={handleSelectLayer}
        onTogglePlay={handleTogglePlay}
        onZoomBlock={zoomToBlock}
      />
    </section>
  );
};
