import React from 'react';
import { Button, MathTex } from './lib';
import { useRoute, withBase } from './router';
import { AttentionDemo } from './visualizers/AttentionDemo';
import { AttentionResidualsDemo } from './visualizers/AttentionResidualsDemo';
import { Gpt2Demo } from './visualizers/Gpt2Demo';
import { GradientDescentDemo } from './visualizers/GradientDescentDemo';
import { LinearTransformDemo } from './visualizers/LinearTransformDemo';

interface PageEntry {
  slug: string;
  index: string;
  title: string;
  tex: string;
  featured?: boolean;
  fullViewport?: boolean;
  render: (navigate: (to: string) => void) => React.ReactNode;
}

const PAGES: PageEntry[] = [
  {
    slug: 'gpt2',
    index: '1',
    title: 'GPT-2 Transformer Architecture',
    tex: 'x_{l+1} = x_l + \\mathrm{MHA}(\\mathrm{LN}_1(x_l)) + \\mathrm{MLP}(\\mathrm{LN}_2(h_l))',
    featured: true,
    fullViewport: true,
    render: (navigate) => <Gpt2Demo onHome={() => navigate('/')} />,
  },
  {
    slug: 'attention-residuals',
    index: '2',
    title: 'Attention Residuals (AttnRes)',
    tex: 'h_l = \\sum_{i=0}^{l-1} \\alpha_{i \\to l} \\, v_i',
    render: () => <AttentionResidualsDemo />,
  },
  {
    slug: 'gradient-descent',
    index: '3',
    title: 'Loss Landscape and Momentum',
    tex: 'v_t = \\beta v_{t-1} + (1 - \\beta)\\nabla L(\\theta)',
    render: () => <GradientDescentDemo />,
  },
  {
    slug: 'self-attention',
    index: '4',
    title: 'Scaled Dot-Product Attention',
    tex: '\\mathrm{softmax}\\!\\left(\\frac{QK^{\\top}}{\\tau}\\right) V',
    render: () => <AttentionDemo />,
  },
  {
    slug: 'linear-transform',
    index: '5',
    title: '2D Linear Transformation',
    tex: 'y = A x, \\quad \\det(A)',
    render: () => <LinearTransformDemo />,
  },
];

export const App: React.FC = () => {
  const { path, navigate } = useRoute();

  const activeSlug = path === '/' ? null : path.slice(1);
  const currentPage = activeSlug ? PAGES.find((p) => p.slug === activeSlug) : null;
  const isLockedStage = Boolean(currentPage?.fullViewport);

  return (
    <div className={`studio-shell ${isLockedStage ? 'is-locked-viewport' : ''}`}>
      <main
        className={`studio-main ${activeSlug ? 'is-stage' : ''} ${
          isLockedStage ? 'is-locked-stage' : ''
        }`}
      >
        {activeSlug && !isLockedStage && (
          <div className="micro-bar">
            <button
              type="button"
              className="micro-back av-mono"
              onClick={() => navigate('/')}
            >
              ← Index
            </button>
            <span className="micro-divider">/</span>
            <span className="micro-slug av-mono">{activeSlug}</span>
          </div>
        )}

        {!activeSlug && (
          <div className="index-page">
            <div className="index-hero">
              <span className="av-frame-eyebrow">AI Visualizer / Swiss Instrument</span>
              <h1 className="index-title">Index</h1>
            </div>

            <div className="index-list">
              {PAGES.map((page) => (
                <a
                  key={page.slug}
                  href={withBase(`/${page.slug}`)}
                  className={`index-row ${page.featured ? 'is-featured' : ''}`}
                  onClick={(e) => {
                    e.preventDefault();
                    navigate(`/${page.slug}`);
                  }}
                >
                  <span className="index-num av-mono">{page.index}</span>
                  <div className="index-row-main">
                    <span className="index-row-title">{page.title}</span>
                    <span className="index-row-formula">
                      <MathTex tex={page.tex} />
                    </span>
                  </div>
                  <span className="index-slug av-mono">/{page.slug}</span>
                  <span className="index-arrow av-mono">→</span>
                </a>
              ))}
            </div>
          </div>
        )}

        {activeSlug && currentPage && (
          <div className={isLockedStage ? 'locked-stage-content' : ''}>
            {currentPage.render(navigate)}
          </div>
        )}

        {activeSlug && !currentPage && (
          <div className="not-found">
            <span className="av-frame-eyebrow">404</span>
            <h2 className="index-title">/{activeSlug}</h2>
            <Button variant="primary" onClick={() => navigate('/')}>
              ← Index
            </Button>
          </div>
        )}
      </main>
    </div>
  );
};
