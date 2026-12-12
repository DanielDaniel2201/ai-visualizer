import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Overview } from './gpt2/Overview';
import { DetailDrawer } from './gpt2/DetailDrawer';
import { VerticalBackbone } from './gpt2/VerticalBackbone';
import { FIXED_PROMPT, STAGE_ORDER, StageId, runGpt2Forward } from './gpt2/engine';

export const Gpt2Demo: React.FC = () => {
  const [headIdx, setHeadIdx] = useState<number>(0);
  const [tokenIdx, setTokenIdx] = useState<number>(FIXED_PROMPT.tokens.length - 1);
  const [temperature, setTemperature] = useState<number>(0.85);
  const [activeStage, setActiveStage] = useState<StageId | null>(null);
  const [diagram, setDiagram] = useState(false);
  const [leftPct, setLeftPct] = useState<number>(30);
  const [isDragging, setIsDragging] = useState<boolean>(false);

  const splitRef = useRef<HTMLDivElement | null>(null);

  const trace = useMemo(() => runGpt2Forward(FIXED_PROMPT, temperature), [temperature]);

  const stagePos = activeStage ? STAGE_ORDER.indexOf(activeStage) : -1;

  const stepPrev = useCallback(() => {
    setActiveStage((prev) => {
      if (!prev) return STAGE_ORDER[0];
      const idx = STAGE_ORDER.indexOf(prev);
      return idx <= 0 ? STAGE_ORDER[0] : STAGE_ORDER[idx - 1];
    });
  }, []);

  const stepNext = useCallback(() => {
    setActiveStage((prev) => {
      if (!prev) return STAGE_ORDER[0];
      const idx = STAGE_ORDER.indexOf(prev);
      return idx >= STAGE_ORDER.length - 1 ? STAGE_ORDER[STAGE_ORDER.length - 1] : STAGE_ORDER[idx + 1];
    });
  }, []);

  const handleReset = useCallback(() => {
    setActiveStage(null);
    setHeadIdx(0);
    setTokenIdx(FIXED_PROMPT.tokens.length - 1);
    setTemperature(0.85);
    setDiagram(false);
    setLeftPct(30);
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.key === 'ArrowRight') {
        e.preventDefault();
        stepNext();
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        stepPrev();
      } else if (e.key === 'Escape') {
        setActiveStage(null);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [stepNext, stepPrev]);

  const handleSplitterPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(true);
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handleSplitterPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDragging || !splitRef.current) return;
    const rect = splitRef.current.getBoundingClientRect();
    const pct = ((e.clientX - rect.left) / rect.width) * 100;
    setLeftPct(Math.max(26, Math.min(55, pct)));
  };

  const handleSplitterPointerUp = () => {
    if (isDragging) setIsDragging(false);
  };

  const isOpen = activeStage !== null;

  return (
    <section className="gpt-workspace">
      <div className="gpt-toolbar">
        <div className="flow-tabs">
          <button aria-pressed={!diagram} onClick={() => { setActiveStage(null); setDiagram(false); }}>Overview</button>
          <button aria-pressed={diagram} onClick={() => { setActiveStage(null); setDiagram(true); }}>Full diagram</button>
        </div>
        {isOpen && (
          <div className="gpt-token-strip" role="group" aria-label="Tokens">
            {FIXED_PROMPT.tokens.map((tok, i) => (
              <button
                key={i}
                type="button"
                className={`gpt-tok-pill av-mono ${i === tokenIdx ? 'is-active' : ''}`}
                onClick={() => setTokenIdx(i)}
              >
                {tok.replace(/ /g, '␣')}
              </button>
            ))}
          </div>
        )}
        <div className="flow-controls">
          <button onClick={handleReset}>Reset</button>
          <button onClick={stepPrev} disabled={stagePos <= 0} aria-label="Previous step">←</button>
          <span className="av-mono">{stagePos + 1} / {STAGE_ORDER.length}</span>
          <button onClick={stepNext} disabled={stagePos === STAGE_ORDER.length - 1} aria-label="Next step">→</button>
        </div>
      </div>

      <div
        ref={splitRef}
        className={`gpt-split ${isOpen ? 'is-open' : ''} ${isDragging ? 'is-dragging' : ''}`}
      >
        <div
          className="gpt-backbone-pane"
          style={isOpen ? { flexBasis: `${leftPct}%`, width: `${leftPct}%` } : undefined}
        >
          {diagram ? <VerticalBackbone
            trace={trace}
            headIdx={headIdx}
            tokenIdx={tokenIdx}
            activeStage={activeStage}
            onSelectStage={setActiveStage}
          /> : <Overview trace={trace} active={activeStage} select={setActiveStage} />}
        </div>

        {isOpen && (
          <div
            className="gpt-splitter"
            role="separator"
            aria-orientation="vertical"
            aria-label="Resize panels"
            onPointerDown={handleSplitterPointerDown}
            onPointerMove={handleSplitterPointerMove}
            onPointerUp={handleSplitterPointerUp}
            onDoubleClick={() => setLeftPct(30)}
          />
        )}

        <div
          className="gpt-drawer-pane"
          aria-hidden={!isOpen}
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
