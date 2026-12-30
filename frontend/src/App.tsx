import { useCallback, useEffect, useState } from 'react';
import { SettingsDialog } from './components/SettingsDialog';
import { useSettings } from './hooks/useSettings';
import { api, loadBuiltInLibrary, loadLibrary } from './lib/api';
import { DEFAULT_PACKS } from './lib/defaultPacks';
import AdminPage from './pages/AdminPage';
import CollectPage from './pages/CollectPage';
import TranslatorPage from './pages/TranslatorPage';
import type { PhrasePack } from './types';

type Route = 'translate' | 'collect' | 'admin';
const routeFromHash = (): Route => (location.hash.startsWith('#/collect') ? 'collect' : location.hash.startsWith('#/admin') ? 'admin' : 'translate');

/** Server facts shown in the status bar and the settings. */
export interface ServerStatus { online: boolean; aiProvider: string | null }

const NAV: [Route, string, string][] = [['translate', '#/', 'Translator'], ['collect', '#/collect', 'Data collection'], ['admin', '#/admin', 'Administration']];

function LogoMark() {
  return (
    <svg viewBox="0 0 32 32" width="32" height="32" aria-hidden="true" focusable="false">
      <rect width="32" height="32" rx="6" fill="#0b5394" />
      <path d="M6 21c3.2-6.4 6.6-9.6 10-9.6s6.8 3.2 10 9.6" fill="none" stroke="#fff" strokeWidth="2.6" strokeLinecap="round" />
      <path d="M10.5 21v-3.6M16 21v-6.2M21.5 21v-3.6" stroke="#fff" strokeWidth="2.2" strokeLinecap="round" />
    </svg>
  );
}

/** App shell: header, navigation, status bar, shared data (phrase packs, sign library, server status). */
export default function App() {
  const [route, setRoute] = useState<Route>(routeFromHash);
  const [settings, updateSettings] = useSettings();
  const [showSettings, setShowSettings] = useState(false);
  const [packs, setPacks] = useState<PhrasePack[]>(DEFAULT_PACKS);
  const [library, setLibrary] = useState<Record<string, number[][]>>({});
  const [server, setServer] = useState<ServerStatus>({ online: false, aiProvider: null });

  useEffect(() => {
    const onHash = () => { setRoute(routeFromHash()); window.scrollTo(0, 0); };
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  /** (Re)load phrase packs and the sign library. The app keeps working offline with the built-in packs. */
  const refresh = useCallback(async () => {
    const builtIn = loadBuiltInLibrary();
    try {
      const health = await api.health();
      setServer({ online: true, aiProvider: health.aiSentences ? health.aiProvider ?? 'AI' : null });
      const [p, lib] = await Promise.all([api.getPacks().catch(() => null), loadLibrary()]);
      if (p && p.length > 0) setPacks(p);
      setLibrary({ ...(await builtIn), ...lib });   // signs recorded on the server win
    } catch {
      setServer({ online: false, aiProvider: null });
      setLibrary(await builtIn);
    }
  }, []);
  useEffect(() => { void refresh(); }, [refresh]);

  return (
    <div className="flex min-h-screen flex-col">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:bg-focus focus:px-4 focus:py-2 focus:text-ink">Skip to main content</a>

      <header className="bg-brand-deep text-white">
        <div className="mx-auto flex max-w-page flex-wrap items-center justify-between gap-x-8 gap-y-2 px-4 sm:px-6">
          <a href="#/" className="flex items-center gap-3 py-3 text-white no-underline hover:text-white">
            <LogoMark />
            <span className="leading-tight">
              <span className="block text-lg font-semibold">SignBridge AI</span>
              <span className="block text-xs text-slate-300">ASL interpreter assistant</span>
            </span>
          </a>
          <nav aria-label="Main" className="flex flex-wrap items-stretch self-stretch">
            {NAV.map(([id, href, name]) => (
              <a key={id} href={href} aria-current={route === id ? 'page' : undefined}
                 className={`flex items-center border-b-4 px-3 pt-1 text-[0.95rem] font-semibold no-underline ${route === id ? 'border-white text-white' : 'border-transparent text-slate-300 hover:border-slate-500 hover:text-white'}`}>
                {name}
              </a>
            ))}
            <button type="button" onClick={() => setShowSettings(true)}
                    className="ml-2 flex items-center border-b-4 border-transparent px-3 pt-1 text-[0.95rem] font-semibold text-slate-300 hover:border-slate-500 hover:text-white">
              Settings
            </button>
          </nav>
        </div>
      </header>

      <div className="border-b border-line bg-white">
        <div className="mx-auto flex max-w-page flex-wrap items-center justify-between gap-x-6 gap-y-1 px-4 py-2 text-sm sm:px-6">
          <p className="flex items-center gap-3">
            <span className="tag-brand">Prototype</span>
            <span className="text-muted">University capstone project. It supports, and does not replace, a qualified interpreter.</span>
          </p>
          <p role="status" className="flex items-center gap-4 text-muted">
            <span className="flex items-center gap-2" title={server.online ? 'Phrase packs and the sign library come from the server' : 'Built-in phrase packs; editing and saving need the server'}>
              <span className={`dot ${server.online ? 'bg-ok' : 'bg-line-strong'}`} aria-hidden="true" />
              {server.online ? 'Server connected' : 'Offline mode'}
            </span>
            <span className="flex items-center gap-2">
              <span className={`dot ${server.aiProvider ? 'bg-ok' : 'bg-line-strong'}`} aria-hidden="true" />
              {server.aiProvider ? `AI wording: ${server.aiProvider}` : 'AI wording unavailable'}
            </span>
          </p>
        </div>
      </div>

      <main id="main" className="mx-auto w-full max-w-page flex-1 px-4 py-8 sm:px-6">
        {route === 'translate' && <TranslatorPage settings={settings} packs={packs} library={library} />}
        {route === 'collect' && <CollectPage backendOnline={server.online} refresh={refresh} />}
        {route === 'admin' && <AdminPage backendOnline={server.online} packs={packs} refresh={refresh} />}
      </main>

      <footer className="mt-8 border-t border-line bg-white">
        <div className="mx-auto grid max-w-page gap-6 px-4 py-8 text-sm text-muted sm:grid-cols-3 sm:px-6">
          <div>
            <h2 className="mb-2 text-sm font-semibold text-ink">About</h2>
            <p>SignBridge AI translates American Sign Language to English text and speech, and English back to signs, for hospital and bank front desks.</p>
          </div>
          <div>
            <h2 className="mb-2 text-sm font-semibold text-ink">Privacy</h2>
            <p>Camera video is processed in your browser and never uploaded. The conversation is kept in memory only and is erased when you close the page.</p>
          </div>
          <div>
            <h2 className="mb-2 text-sm font-semibold text-ink">Limitations</h2>
            <p>Recognition covers a 23-sign vocabulary and can be wrong. Do not rely on it as the only means of communication in medical, legal or financial situations.</p>
          </div>
        </div>
      </footer>

      <SettingsDialog open={showSettings} settings={settings} server={server} onChange={updateSettings} onClose={() => setShowSettings(false)} />
    </div>
  );
}
