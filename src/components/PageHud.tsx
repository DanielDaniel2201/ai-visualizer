import React from 'react';
import { Home } from 'lucide-react';

export interface BreadcrumbItem {
  label: string;
  onClick?: () => void;
  accent?: boolean;
}

interface PageHudProps {
  onHome: () => void;
  breadcrumbs: BreadcrumbItem[];
}

export const PageHud: React.FC<PageHudProps> = ({ onHome, breadcrumbs }) => {
  return (
    <div className="canvas-hud">
      <button
        type="button"
        className="canvas-home-btn"
        onClick={onHome}
        aria-label="Home"
        title="Home"
      >
        <Home size={16} strokeWidth={1.75} />
      </button>

      {breadcrumbs.length > 0 && (
        <nav className="canvas-crumbs av-mono" aria-label="Breadcrumb">
          {breadcrumbs.map((item, idx) => {
            const isLast = idx === breadcrumbs.length - 1;
            return (
              <React.Fragment key={`${item.label}-${idx}`}>
                <span className="canvas-crumb-sep">/</span>
                {item.onClick ? (
                  <button
                    type="button"
                    className={`canvas-crumb ${isLast ? 'is-current' : ''}`}
                    onClick={item.onClick}
                  >
                    {item.label}
                  </button>
                ) : (
                  <span
                    className={`canvas-crumb ${
                      item.accent ? 'is-stage' : isLast ? 'is-current' : ''
                    }`}
                  >
                    {item.label}
                  </span>
                )}
              </React.Fragment>
            );
          })}
        </nav>
      )}
    </div>
  );
};
