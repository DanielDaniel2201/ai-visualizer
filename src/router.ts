import { useCallback, useEffect, useState } from 'react';

const BASE = import.meta.env.BASE_URL.replace(/\/+$/, '');

export function withBase(path: string): string {
  const normalized = path === '/' ? '/' : `/${path.replace(/^\/+|\/+$/g, '')}`;
  if (!BASE) return normalized;
  return normalized === '/' ? `${BASE}/` : `${BASE}${normalized}`;
}

export function getPathname(): string {
  let raw = window.location.pathname;
  if (BASE && (raw === BASE || raw.startsWith(`${BASE}/`))) {
    raw = raw.slice(BASE.length);
  }
  raw = raw.replace(/\/+$/, '');
  return raw === '' ? '/' : raw;
}

export function useRoute() {
  const [path, setPath] = useState<string>(() => getPathname());

  useEffect(() => {
    const onPopState = () => setPath(getPathname());
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const navigate = useCallback((nextPath: string) => {
    const normalized = nextPath === '/' ? '/' : `/${nextPath.replace(/^\/+|\/+$/g, '')}`;
    if (normalized === getPathname()) return;
    window.history.pushState({}, '', withBase(normalized));
    setPath(normalized);
    window.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior });
  }, []);

  return { path, navigate };
}
