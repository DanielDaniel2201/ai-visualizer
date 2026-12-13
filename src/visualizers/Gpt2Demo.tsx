import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { BreadcrumbItem } from '../components/PageHud';
import {
  BlockId,
  MacroArchitecture,
  STAGE_SHORT_LABEL,
  SubArchitecture,
  blockForStage,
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
  const [renderedStage, setRenderedStage] = useState<StageId | null>(null);
  const [topPct, setTopPct] = useState<number>(28);
  const [isDragging, setIsDragging] = useState<boolean>(false);

  const splitRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (activeStage) {
      setRenderedStage(activeStage);
      return;
    }
    const timer = window.setTimeout(() => {
      setRenderedStage(null);
    }, 300);
    return () => window.clearTimeout(timer);
  }, [activeStage]);

  const trace = useMemo(() => runGpt2Forward(FIXED_PROMPT, temperature), [temperature]);

  const selectStage = useCallback((stage: StageId) => {
    setActiveStage(stage);
    setActiveBlock(blockForStage(stage));
  }, []);

  const zoomToBlock = useCallback((block: BlockId) => {
    setActiveBlock(block);
    setActiveStage(null);
  }, []);

  const switchBlock = useCallback((block: BlockId) => {
    setActiveBlock(block);
    setActiveStage((prev) => (prev ? blockMeta(block).stages[0] : null));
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

  const handleSplitterPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(true);
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handleSplitterPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDragging || !splitRef.current) return;
    const rect = splitRef.current.getBoundingClientRect();
    const pct = ((e.clientY - rect.top) / rect.height) * 100;
    setTopPct(Math.max(18, Math.min(50, pct)));
  };

  const handleSplitterPointerUp = () => {
    if (isDragging) setIsDragging(false);
  };

  const isOpen = activeStage !== null;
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
      {/* Edge-to-edge canvas; splits top (horizontal arch) / bottom (meaning) only when inspecting a node */}
      <div
        ref={splitRef}
        className={`gpt-canvas-split ${isOpen ? 'is-open' : ''} ${isDragging ? 'is-dragging' : ''}`}
      >
        <div
          className="gpt-arch-stage"
          style={{
            flexBasis: isOpen ? `${topPct}%` : '100%',
            height: isOpen ? `${topPct}%` : '100%',
          }}
        >
          {activeBlock ? (
            <SubArchitecture
              block={activeBlock}
              trace={trace}
              activeStage={activeStage}
              onSelectStage={selectStage}
              onSwitchBlock={switchBlock}
            />
          ) : (
            <MacroArchitecture trace={trace} onZoomBlock={zoomToBlock} />
          )}
        </div>

        <div
          className={`gpt-h-splitter ${isOpen ? 'is-visible' : ''}`}
          role="separator"
          aria-orientation="horizontal"
          aria-label="Resize panels"
          aria-hidden={!isOpen}
          onPointerDown={isOpen ? handleSplitterPointerDown : undefined}
          onPointerMove={isOpen ? handleSplitterPointerMove : undefined}
          onPointerUp={isOpen ? handleSplitterPointerUp : undefined}
          onDoubleClick={isOpen ? () => setTopPct(28) : undefined}
        />

        <div
          className="gpt-detail-stage"
          aria-hidden={!isOpen}
          style={{
            flexBasis: isOpen ? `${100 - topPct}%` : '0%',
            height: isOpen ? `${100 - topPct}%` : '0%',
          }}
        >
          {renderedStage && (
            <DetailDrawer
              key={renderedStage}
              trace={trace}
              headIdx={headIdx}
              tokenIdx={tokenIdx}
              temperature={temperature}
              activeStage={renderedStage}
              onClose={() => setActiveStage(null)}
              onSelectToken={setTokenIdx}
              onSelectHead={setHeadIdx}
              onChangeTemperature={setTemperature}
            />
          )}
        </div>
      </div>
    </section>
  );
};
