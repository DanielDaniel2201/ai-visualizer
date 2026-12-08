import { useCallback, useEffect, useState } from 'react';

export function getPathname(): string {
  const raw = window.location.pathname.replace(/\/+$/, '');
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
    window.history.pushState({}, '', normalized);
    setPath(normalized);
    window.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior });
  }, []);

  return { path, navigate };
}
