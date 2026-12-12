import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Home } from 'lucide-react';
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
  onHome?: () => void;
}

export const Gpt2Demo: React.FC<Gpt2DemoProps> = ({ onHome }) => {
  const [headIdx, setHeadIdx] = useState<number>(0);
  const [tokenIdx, setTokenIdx] = useState<number>(FIXED_PROMPT.tokens.length - 1);
  const [temperature, setTemperature] = useState<number>(0.85);
  const [activeBlock, setActiveBlock] = useState<BlockId | null>(null);
  const [activeStage, setActiveStage] = useState<StageId | null>(null);
  const [topPct, setTopPct] = useState<number>(28);
  const [isDragging, setIsDragging] = useState<boolean>(false);

  const splitRef = useRef<HTMLDivElement | null>(null);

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

  return (
    <section className="gpt-canvas-root">
      {/* Floating borderless top-left HUD directly over the canvas */}
      <div className="canvas-hud">
        {onHome && (
          <button
            type="button"
            className="canvas-home-btn"
            onClick={onHome}
            aria-label="Home"
            title="Home"
          >
            <Home size={16} strokeWidth={1.75} />
          </button>
        )}

        {currentBlockInfo && (
          <nav className="canvas-crumbs av-mono" aria-label="Architecture breadcrumb">
            <button
              type="button"
              className="canvas-crumb"
              onClick={zoomToOverview}
            >
              GPT-2
            </button>
            <span className="canvas-crumb-sep">/</span>
            <button
              type="button"
              className={`canvas-crumb ${!activeStage ? 'is-current' : ''}`}
              onClick={() => setActiveStage(null)}
            >
              {currentBlockInfo.label}
            </button>
            {activeStage && (
              <>
                <span className="canvas-crumb-sep">/</span>
                <span className="canvas-crumb is-stage">{STAGE_SHORT_LABEL[activeStage]}</span>
              </>
            )}
          </nav>
        )}
      </div>

      {/* Edge-to-edge canvas; splits top (horizontal arch) / bottom (meaning) only when inspecting a node */}
      <div
        ref={splitRef}
        className={`gpt-canvas-split ${isOpen ? 'is-open' : ''} ${isDragging ? 'is-dragging' : ''}`}
      >
        <div
          className="gpt-arch-stage"
          style={isOpen ? { flexBasis: `${topPct}%`, height: `${topPct}%` } : undefined}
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

        {isOpen && (
          <div
            className="gpt-h-splitter"
            role="separator"
            aria-orientation="horizontal"
            aria-label="Resize panels"
            onPointerDown={handleSplitterPointerDown}
            onPointerMove={handleSplitterPointerMove}
            onPointerUp={handleSplitterPointerUp}
            onDoubleClick={() => setTopPct(28)}
          />
        )}

        <div
          className="gpt-detail-stage"
          aria-hidden={!isOpen}
          style={isOpen ? { flexBasis: `${100 - topPct}%`, height: `${100 - topPct}%` } : undefined}
        >
          {activeStage && (
            <DetailDrawer
              key={activeStage}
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
          )}
        </div>
      </div>
    </section>
  );
};
