import { useCallback, useState } from 'react';
import { DEFAULT_SETTINGS } from '../config';
import type { Settings } from '../types';

const KEY = 'sb_settings';

/** User settings, remembered in this browser only (never sent anywhere). */
export function useSettings(): [Settings, (patch: Partial<Settings>) => void] {
  const [settings, setSettings] = useState<Settings>(() => {
    try {
      const raw = localStorage.getItem(KEY);
      return { ...DEFAULT_SETTINGS, ...(raw ? (JSON.parse(raw) as Partial<Settings>) : {}) };
    } catch {
      return DEFAULT_SETTINGS;
    }
  });
  const update = useCallback((patch: Partial<Settings>) => {
    setSettings((prev) => {
      const next = { ...prev, ...patch };
      try { localStorage.setItem(KEY, JSON.stringify(next)); } catch { /* private mode: ignore */ }
      return next;
    });
  }, []);
  return [settings, update];
}
