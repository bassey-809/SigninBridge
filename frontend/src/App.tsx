import { useCallback, useEffect, useState } from 'react';
import { SettingsDialog } from './components/SettingsDialog';
import { useSettings } from './hooks/useSettings';
import { api, loadLibrary } from './lib/api';
import { DEFAULT_PACKS } from './lib/defaultPacks';
import AdminPage from './pages/AdminPage';
import CollectPage from './pages/CollectPage';
import TranslatorPage from './pages/TranslatorPage';
import type { PhrasePack } from './types';

type Route = 'translate' | 'collect' | 'admin';
const routeFromHash = (): Route => (location.hash.startsWith('#/collect') ? 'collect' : location.hash.startsWith('#/admin') ? 'admin' : 'translate');

/** App shell: header, navigation, shared data (phrase packs, sign library, backend status). */
export default function App() {
  const [route, setRoute] = useState<Route>(routeFromHash);
  const [settings, updateSettings] = useSettings();
  const [showSettings, setShowSettings] = useState(false);
  const [packs, setPacks] = useState<PhrasePack[]>(DEFAULT_PACKS);
  const [library, setLibrary] = useState<Record<string, number[][]>>({});
  const [backendOnline, setBackendOnline] = useState(false);

  useEffect(() => {
    const onHash = () => setRoute(routeFromHash());
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  /** (Re)load phrase packs and the sign library. The app keeps working offline with the built-in packs. */
  const refresh = useCallback(async () => {
    try {
      await api.health();
      setBackendOnline(true);
      const [p, lib] = await Promise.all([api.getPacks().catch(() => null), loadLibrary()]);
      if (p && p.length > 0) setPacks(p);
      setLibrary(lib);
    } catch {
      setBackendOnline(false);
    }
  }, []);
  useEffect(() => { void refresh(); }, [refresh]);

  const nav: [Route, string, string][] = [['translate', '#/', 'Translator'], ['collect', '#/collect', 'Collect data'], ['admin', '#/admin', 'Admin']];

  return (
    <div className="mx-auto flex min-h-screen max-w-7xl flex-col gap-6 p-4">
      <a href="#main" className="sr-only focus:not-sr-only focus:rounded focus:bg-yellow-300 focus:p-3 focus:text-slate-950">Skip to main content</a>
      <header className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="text-4xl font-black tracking-tight"><span className="text-yellow-300">Sign</span>Bridge AI</h1>
        <nav aria-label="Main" className="flex flex-wrap gap-2">
          {nav.map(([id, href, name]) => (
            <a key={id} href={href} aria-current={route === id ? 'page' : undefined} className={`${route === id ? 'btn-primary' : 'btn-secondary'}`}>{name}</a>
          ))}
          <button className="btn-secondary" onClick={() => setShowSettings(true)}>⚙ Settings</button>
        </nav>
        <p role="status" className="chip" title={backendOnline ? 'Phrase packs and sign library come from the server' : 'Using the built-in phrase packs. Start the backend for editing and saving data.'}>
          <span aria-hidden="true">{backendOnline ? '●' : '○'}</span> Server {backendOnline ? 'connected' : 'offline (built-in phrases)'}
        </p>
      </header>

      <main id="main" className="flex-1">
        {route === 'translate' && <TranslatorPage settings={settings} packs={packs} library={library} />}
        {route === 'collect' && <CollectPage backendOnline={backendOnline} refresh={refresh} />}
        {route === 'admin' && <AdminPage backendOnline={backendOnline} packs={packs} refresh={refresh} />}
      </main>

      <footer className="border-t border-slate-700 pt-3 text-base text-slate-300">
        Prototype for a university project. Video is processed in your browser and never uploaded. Not a replacement for a qualified interpreter in medical, legal or financial situations.
      </footer>
      <SettingsDialog open={showSettings} settings={settings} onChange={updateSettings} onClose={() => setShowSettings(false)} />
    </div>
  );
}
