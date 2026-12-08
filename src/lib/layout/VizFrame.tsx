import React from 'react';

export interface VizFrameProps {
  /** Compact stage title (optional) */
  title?: string;
  /** Short formula or technical tag shown inline with the title */
  formula?: string;
  headerRight?: React.ReactNode;
  toolbarLeft?: React.ReactNode;
  toolbarRight?: React.ReactNode;
  footerLeft?: React.ReactNode;
  footerRight?: React.ReactNode;
  children: React.ReactNode;
}

/**
 * Pure, visuals-first Swiss Instrument stage frame.
 * Zero prose walls — only compact controls, crisp formulas, and telemetry.
 */
export const VizFrame: React.FC<VizFrameProps> = ({
  title,
  formula,
  headerRight,
  toolbarLeft,
  toolbarRight,
  footerLeft,
  footerRight,
  children,
}) => {
  const showHeader = title || formula || headerRight;
  const showToolbar = toolbarLeft || toolbarRight;
  const showFooter = footerLeft || footerRight;

  return (
    <section className="av-frame">
      {showHeader && (
        <header className="av-frame-header av-frame-header--compact">
          <div className="av-frame-titlebar">
            {title && <h2 className="av-frame-title">{title}</h2>}
            {formula && <span className="av-frame-formula av-mono">{formula}</span>}
          </div>
          {headerRight}
        </header>
      )}

      {showToolbar && (
        <div className="av-frame-toolbar">
          <div className="av-toolbar-group">{toolbarLeft}</div>
          <div className="av-toolbar-group">{toolbarRight}</div>
        </div>
      )}

      <div className="av-frame-stage">{children}</div>

      {showFooter && (
        <footer className="av-frame-footer">
          <div>{footerLeft}</div>
          <div>{footerRight}</div>
        </footer>
      )}
    </section>
  );
};
