import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { BreadcrumbItem } from '../components/PageHud';
import {
  BlockId,
  MacroArchitecture,
  STAGE_SHORT_LABEL,
  SubArchitecture,
  blockMeta,
} from './gpt2/ArchitectureZoom';
import { DetailDrawer } from './gpt2/DetailDrawer';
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
  const trace = useMemo(() => runGpt2Forward(FIXED_PROMPT, temperature), [temperature]);

  const zoomToBlock = useCallback((block: BlockId) => {
    setActiveBlock(block);
    setActiveStage(null);
  }, []);

  const zoomToOverview = useCallback(() => {
    setActiveStage(null);
    setActiveBlock(null);
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.key === 'Escape') {
        if (activeStage) {
          setActiveStage(null);
        } else if (activeBlock) {
          setActiveBlock(null);
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [activeStage, activeBlock]);

  const currentBlockInfo = activeBlock ? blockMeta(activeBlock) : null;

  useEffect(() => {
    if (!onBreadcrumbsChange) return;
    const items: BreadcrumbItem[] = [
      {
        label: 'GPT-2',
        onClick: currentBlockInfo ? zoomToOverview : undefined,
      },
    ];
    if (currentBlockInfo) {
      items.push({
        label: currentBlockInfo.label,
        onClick: activeStage ? () => setActiveStage(null) : undefined,
      });
    }
    if (activeStage) {
      items.push({
        label: STAGE_SHORT_LABEL[activeStage],
        accent: true,
      });
    }
    onBreadcrumbsChange(items);
  }, [onBreadcrumbsChange, currentBlockInfo, activeStage, zoomToOverview]);

  return (
    <section className="gpt-canvas-root">
      {activeStage ? (
        <DetailDrawer
          trace={trace}
          headIdx={headIdx}
          tokenIdx={tokenIdx}
          temperature={temperature}
          activeStage={activeStage}
          onClose={() => setActiveStage(null)}
          onSelectToken={setTokenIdx}
          onSelectHead={setHeadIdx}
          onChangeTemperature={setTemperature}
        />
      ) : (
        <div className="gpt-arch-stage">
          {activeBlock ? (
            <SubArchitecture
              block={activeBlock}
              trace={trace}
              activeStage={activeStage}
              onSelectStage={setActiveStage}
              onSwitchBlock={zoomToBlock}
            />
          ) : (
            <MacroArchitecture trace={trace} onZoomBlock={zoomToBlock} />
          )}
        </div>
      )}
    </section>
  );
};
