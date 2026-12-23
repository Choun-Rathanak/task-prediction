import { useState } from 'react';
import { Moon, Sun, Trash2 } from 'lucide-react';
import { useAppContext } from '../context/AppContext';

export default function Settings() {
  const { settings, history, updateSettings, clearHistory } = useAppContext();
  const [confirmClear, setConfirmClear] = useState(false);

  return (
    <div className="space-y-6 max-w-3xl">
      <header className="pb-4 border-b border-zinc-200 dark:border-zinc-800 space-y-1">
        <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-zinc-950 dark:text-zinc-50">
          Settings
        </h1>
        <p className="text-sm text-zinc-600 dark:text-zinc-400">
          Switch theme and manage local browser history.
        </p>
      </header>

      <section className="bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg p-6 space-y-4">
        <div>
          <h2 className="text-base font-semibold text-zinc-950 dark:text-zinc-50">Appearance</h2>
          <p className="text-xs text-zinc-600 dark:text-zinc-400 mt-0.5">
            Switch between light and dark mode. Your choice is saved in this browser.
          </p>
        </div>

        <div className="inline-flex p-1 rounded-md bg-zinc-100 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800">
          {([
            { value: 'light', label: 'Light', icon: Sun },
            { value: 'dark', label: 'Dark', icon: Moon },
          ] as const).map(({ value, label, icon: Icon }) => {
            const active = settings.theme === value;
            return (
              <button
                key={value}
                type="button"
                aria-pressed={active}
                onClick={() => updateSettings({ theme: value })}
                className={`inline-flex items-center gap-2 px-4 py-2 rounded text-sm font-medium transition-colors cursor-pointer ${
                  active
                    ? 'bg-zinc-950 dark:bg-zinc-100 text-white dark:text-zinc-950'
                    : 'text-zinc-700 dark:text-zinc-300 hover:text-zinc-950 dark:hover:text-white'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span>{label}</span>
              </button>
            );
          })}
        </div>
      </section>

      <section className="bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg p-6 space-y-4">
        <div>
          <h2 className="text-base font-semibold text-zinc-950 dark:text-zinc-50">
            Local Prediction History
          </h2>
          <p className="text-xs text-zinc-600 dark:text-zinc-400 mt-0.5">
            Currently storing{' '}
            <span className="font-mono tabular-nums font-semibold text-zinc-900 dark:text-zinc-100">
              {history.length}
            </span>{' '}
            prediction records in browser localStorage.
          </p>
        </div>

        {!confirmClear ? (
          <button
            type="button"
            disabled={history.length === 0}
            onClick={() => setConfirmClear(true)}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-md bg-white dark:bg-zinc-900 border border-red-300 dark:border-red-500/40 text-red-800 dark:text-red-300 text-sm font-medium hover:bg-red-50 dark:hover:bg-red-950/40 disabled:opacity-45 disabled:cursor-not-allowed cursor-pointer"
          >
            <Trash2 className="w-4 h-4" aria-hidden="true" />
            <span>Clear Local History</span>
          </button>
        ) : (
          <div className="inline-flex flex-wrap items-center gap-2.5 bg-red-50 dark:bg-red-950/40 border border-red-300 dark:border-red-500/40 px-3.5 py-2.5 rounded-md">
            <span className="text-sm font-medium text-red-900 dark:text-red-200">
              Permanently remove all saved predictions?
            </span>
            <button
              type="button"
              onClick={() => {
                clearHistory();
                setConfirmClear(false);
              }}
              className="px-3 py-1.5 rounded bg-red-700 dark:bg-red-600 text-white text-xs font-semibold hover:bg-red-800 dark:hover:bg-red-500 cursor-pointer"
            >
              Confirm Clear
            </button>
            <button
              type="button"
              onClick={() => setConfirmClear(false)}
              className="px-3 py-1.5 rounded border border-zinc-300 dark:border-zinc-700 bg-white dark:bg-zinc-900 text-zinc-800 dark:text-zinc-200 text-xs font-medium hover:bg-zinc-100 dark:hover:bg-zinc-800 cursor-pointer"
            >
              Cancel
            </button>
          </div>
        )}
      </section>
    </div>
  );
}
