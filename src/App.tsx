import React, { useCallback, useEffect, useState } from 'react';
import { BreadcrumbItem, PageHud } from './components/PageHud';
import { Button } from './lib';
import { useRoute, withBase } from './router';
import { AttnResDemo } from './visualizers/AttnResDemo';
import { Gpt2Demo } from './visualizers/Gpt2Demo';

const Gpt2Backdrop: React.FC = () => (
  <svg
    viewBox="0 0 640 360"
    className="gallery-card-svg"
    aria-hidden="true"
    preserveAspectRatio="xMidYMid slice"
  >
    {/* Dashed Transformer ×12 frame */}
    <rect
      x="186"
      y="56"
      width="268"
      height="216"
      fill="rgba(15, 114, 138, 0.06)"
      stroke="rgba(17, 19, 21, 0.34)"
      strokeWidth="1.5"
      strokeDasharray="6 4"
    />

    {/* Horizontal residual stream spine */}
    <line x1="20" y1="224" x2="620" y2="224" stroke="rgba(17, 19, 21, 0.48)" strokeWidth="2.2" />

    {/* Embedding block */}
    <rect
      x="56"
      y="188"
      width="98"
      height="72"
      fill="#ffffff"
      stroke="rgba(17, 19, 21, 0.5)"
      strokeWidth="1.8"
    />

    {/* Self-Attention branch */}
    <path
      d="M 206 224 L 206 120 L 222 120"
      fill="none"
      stroke="rgba(15, 114, 138, 0.8)"
      strokeWidth="2"
    />
    <path
      d="M 308 120 L 320 120 L 320 210"
      fill="none"
      stroke="rgba(15, 114, 138, 0.8)"
      strokeWidth="2"
    />
    <rect
      x="222"
      y="86"
      width="86"
      height="68"
      fill="rgba(15, 114, 138, 0.12)"
      stroke="rgba(15, 114, 138, 0.72)"
      strokeWidth="1.8"
    />
    <rect
      x="308"
      y="212"
      width="24"
      height="24"
      fill="#ffffff"
      stroke="rgba(17, 19, 21, 0.55)"
      strokeWidth="1.8"
    />

    {/* Feed-Forward branch */}
    <path
      d="M 342 224 L 342 120 L 354 120"
      fill="none"
      stroke="rgba(62, 107, 150, 0.8)"
      strokeWidth="2"
    />
    <path
      d="M 432 120 L 442 120 L 442 210"
      fill="none"
      stroke="rgba(62, 107, 150, 0.8)"
      strokeWidth="2"
    />
    <rect
      x="354"
      y="86"
      width="78"
      height="68"
      fill="rgba(62, 107, 150, 0.12)"
      stroke="rgba(62, 107, 150, 0.72)"
      strokeWidth="1.8"
    />
    <rect
      x="430"
      y="212"
      width="24"
      height="24"
      fill="#ffffff"
      stroke="rgba(17, 19, 21, 0.55)"
      strokeWidth="1.8"
    />

    {/* Output Head block */}
    <rect
      x="486"
      y="188"
      width="98"
      height="72"
      fill="#ffffff"
      stroke="rgba(15, 114, 138, 0.65)"
      strokeWidth="1.8"
    />
  </svg>
);

export interface GalleryItem {
  slug: string;
  title: string;
  backdrop: React.ReactNode;
  fullViewport?: boolean;
  render: (props: { onBreadcrumbsChange: (items: BreadcrumbItem[]) => void }) => React.ReactNode;
}

const AttnResBackdrop: React.FC = () => (
  <svg
    viewBox="0 0 640 360"
    className="gallery-card-svg"
    aria-hidden="true"
    preserveAspectRatio="xMidYMid slice"
  >
    {/* Depth attention routing arcs across blocks */}
    <path
      d="M 86 218 C 160 64, 420 64, 514 218"
      fill="none"
      stroke="rgba(15, 114, 138, 0.72)"
      strokeWidth="2.8"
    />
    <path
      d="M 224 218 C 282 104, 444 104, 514 218"
      fill="none"
      stroke="rgba(15, 114, 138, 0.56)"
      strokeWidth="2.2"
    />
    <path
      d="M 366 218 C 406 138, 474 138, 514 218"
      fill="none"
      stroke="rgba(15, 114, 138, 0.88)"
      strokeWidth="3.2"
    />
    <path
      d="M 462 218 C 476 172, 498 172, 514 218"
      fill="none"
      stroke="rgba(180, 93, 14, 0.78)"
      strokeWidth="2.2"
      strokeDasharray="6 4"
    />

    {/* Horizontal spine */}
    <line x1="20" y1="246" x2="620" y2="246" stroke="rgba(17, 19, 21, 0.38)" strokeWidth="1.8" />

    {/* b_0 embedding */}
    <rect
      x="54"
      y="218"
      width="64"
      height="56"
      fill="#ffffff"
      stroke="rgba(17, 19, 21, 0.55)"
      strokeWidth="1.8"
    />

    {/* Block 1, Block 2, Block 3 dashed enclosures */}
    {[148, 290, 432].map((bx, idx) => (
      <g key={bx}>
        <rect
          x={bx}
          y="206"
          width="118"
          height="80"
          fill={idx === 2 ? 'rgba(15, 114, 138, 0.08)' : 'rgba(15, 114, 138, 0.04)'}
          stroke={idx === 2 ? 'rgba(15, 114, 138, 0.65)' : 'rgba(17, 19, 21, 0.34)'}
          strokeWidth="1.5"
          strokeDasharray="5 3.5"
        />
        {[0, 1, 2].map(pair => (
          <g key={pair} transform={`translate(${bx + 7 + pair * 36} 224)`}>
            <rect width="32" height="44" fill="#fff" stroke="rgba(17, 19, 21, 0.45)" strokeWidth="1.4" />
            <rect x="16" width="16" height="44" fill="rgba(15, 114, 138, 0.14)" />
            <path d="M16 0V44" stroke="rgba(15, 114, 138, 0.6)" />
          </g>
        ))}
      </g>
    ))}

    {/* AttnRes gate node above active sublayer */}
    <circle
      cx="514"
      cy="218"
      r="6"
      fill="rgba(15, 114, 138, 0.9)"
      stroke="#ffffff"
      strokeWidth="1.8"
    />
  </svg>
);

const GALLERY_ITEMS: GalleryItem[] = [
  {
    slug: 'gpt2',
    title: 'GPT-2',
    backdrop: <Gpt2Backdrop />,
    fullViewport: true,
    render: ({ onBreadcrumbsChange }) => (
      <Gpt2Demo onBreadcrumbsChange={onBreadcrumbsChange} />
    ),
  },
  {
    slug: 'attnres',
    title: 'Attention Residuals',
    backdrop: <AttnResBackdrop />,
    fullViewport: true,
    render: ({ onBreadcrumbsChange }) => (
      <AttnResDemo onBreadcrumbsChange={onBreadcrumbsChange} />
    ),
  },
];

export const App: React.FC = () => {
  const { path, navigate } = useRoute();
  const [customBreadcrumbs, setCustomBreadcrumbs] = useState<BreadcrumbItem[] | null>(null);

  const activeSlug = path === '/' ? null : path.slice(1);
  const currentPage = activeSlug ? GALLERY_ITEMS.find((p) => p.slug === activeSlug) : null;
  const isLockedStage = Boolean(currentPage?.fullViewport);

  useEffect(() => {
    setCustomBreadcrumbs(null);
  }, [activeSlug]);

  const handleBreadcrumbsChange = useCallback((items: BreadcrumbItem[]) => {
    setCustomBreadcrumbs(items);
  }, []);

  const resolvedBreadcrumbs: BreadcrumbItem[] =
    customBreadcrumbs ??
    (currentPage
      ? [{ label: currentPage.title }]
      : activeSlug
        ? [{ label: activeSlug }]
        : []);

  return (
    <div className={`studio-shell ${isLockedStage ? 'is-locked-viewport' : ''}`}>
      {activeSlug && (
        <PageHud onHome={() => navigate('/')} breadcrumbs={resolvedBreadcrumbs} />
      )}

      <main
        className={`studio-main ${activeSlug ? 'is-stage' : ''} ${
          isLockedStage ? 'is-locked-stage' : ''
        }`}
      >
        {!activeSlug && (
          <div className="gallery-page">
            <div className="gallery-grid">
              {GALLERY_ITEMS.map((item) => (
                <a
                  key={item.slug}
                  href={withBase(`/${item.slug}`)}
                  className="gallery-card"
                  onClick={(e) => {
                    e.preventDefault();
                    navigate(`/${item.slug}`);
                  }}
                >
                  <div className="gallery-card-bg">{item.backdrop}</div>
                  <div className="gallery-card-frost" />
                  <span className="gallery-card-title">{item.title}</span>
                </a>
              ))}
            </div>
          </div>
        )}

        {activeSlug && currentPage && (
          <div className={isLockedStage ? 'locked-stage-content' : 'page-stage-content'}>
            {currentPage.render({ onBreadcrumbsChange: handleBreadcrumbsChange })}
          </div>
        )}

        {activeSlug && !currentPage && (
          <div className="not-found">
            <span className="av-frame-eyebrow">404</span>
            <h2 className="gallery-title">/{activeSlug}</h2>
            <Button variant="primary" onClick={() => navigate('/')}>
              ← Home
            </Button>
          </div>
        )}
      </main>
    </div>
  );
};
