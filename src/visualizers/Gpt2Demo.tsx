import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { Network, Workflow } from 'lucide-react';
import { BreadcrumbItem } from '../components/PageHud';
import {
  BlockId,
  MacroArchitecture,
  STAGE_SHORT_LABEL,
  blockMeta,
} from './gpt2/ArchitectureZoom';
import { DetailDrawer } from './gpt2/DetailDrawer';
import { FlowCanvas, InlineArchitecture } from './gpt2/FlowCanvas';
import { FIXED_PROMPT, StageId, runGpt2Forward } from './gpt2/engine';

interface Gpt2DemoProps {
  onBreadcrumbsChange?: (items: BreadcrumbItem[]) => void;
}

export const Gpt2Demo: React.FC<Gpt2DemoProps> = ({ onBreadcrumbsChange }) => {
  const [headIdx, setHeadIdx] = useState<number>(0);
  const [tokenIdx, setTokenIdx] = useState<number>(FIXED_PROMPT.tokens.length - 1);
  const [temperature, setTemperature] = useState<number>(0.85);
  const [activeBlock, setActiveBlock] = useState<BlockId | null>(null);
  const [activeStage, setActiveStage] = useState<StageId | null>(null);
  const [flow, setFlow] = useState<'canvas' | StageId | null>(null);
  const showFlow = flow !== null;
  const flowStage = flow === 'canvas' ? null : flow;
  const detailStage = flowStage ?? activeStage;
  const returnToFlow = useCallback(() => setFlow('canvas'), []);
  const trace = useMemo(() => runGpt2Forward(FIXED_PROMPT, temperature), [temperature]);

  const zoomToBlock = useCallback((block: BlockId) => {
    setActiveBlock(block);
    setActiveStage(null);
  }, []);

  const zoomToOverview = useCallback(() => {
    setFlow(null);
    setActiveStage(null);
    setActiveBlock(null);
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.key === 'Escape') {
        if (showFlow) {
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
  }, [showFlow, flowStage, activeStage, activeBlock]);

  const currentBlockInfo = activeBlock ? blockMeta(activeBlock) : null;

  useEffect(() => {
    if (!onBreadcrumbsChange) return;
    const items: BreadcrumbItem[] = [
      {
        label: 'GPT-2',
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
        label: STAGE_SHORT_LABEL[crumbStage],
        accent: true,
      });
    }
    onBreadcrumbsChange(items);
  }, [onBreadcrumbsChange, currentBlockInfo, activeStage, showFlow, flowStage, returnToFlow, zoomToOverview]);

  const viewSwitch = (
    <button
      type="button"
      className="canvas-crumb gpt-view-switch"
      onClick={() => setFlow(showFlow ? null : 'canvas')}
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
        <InlineArchitecture
          expandedBlock={activeBlock}
          onExpand={zoomToBlock}
          onCollapse={zoomToOverview}
          hidden={showFlow || !!activeStage}
          onOpenStage={setActiveStage}
          trace={trace}
          tokenIdx={tokenIdx}
          headIdx={headIdx}
          onSelectToken={setTokenIdx}
          onSelectHead={setHeadIdx}
        />
      )}
      {showFlow && (
        <FlowCanvas
          hidden={!!flowStage}
          onOpenStage={setFlow}
          trace={trace}
          tokenIdx={tokenIdx}
          headIdx={headIdx}
          onSelectToken={setTokenIdx}
          onSelectHead={setHeadIdx}
        />
      )}
      {detailStage ? (
        <DetailDrawer
          key={detailStage}
          hidden={flow === 'canvas'}
          viewSwitch={showFlow ? null : viewSwitch}
          trace={trace}
          headIdx={headIdx}
          tokenIdx={tokenIdx}
          temperature={temperature}
          activeStage={detailStage}
          onClose={flowStage ? returnToFlow : () => setActiveStage(null)}
          onSelectToken={setTokenIdx}
          onSelectHead={setHeadIdx}
          onChangeTemperature={setTemperature}
        />
      ) : !showFlow && !activeBlock && (
        <div className="gpt-arch-stage">
          <MacroArchitecture trace={trace} onZoomBlock={zoomToBlock} />
        </div>
      )}
    </section>
  );
};
