import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { Download, Plus, Search, Trash2 } from 'lucide-react';
import { useAppContext } from '../context/AppContext';
import {
  buildHistoryCsv,
  DIFFICULTY_META,
  DIFFICULTY_ORDER,
  filterAndSortHistory,
} from '../utils/predictor';
import HistoryTable from '../components/HistoryTable';

export default function History() {
  const { history, settings, deleteHistoryItem, clearHistory } = useAppContext();
  const [search, setSearch] = useState('');
  const [difficulty, setDifficulty] = useState('all');
  const [sort, setSort] = useState<'newest' | 'oldest'>('newest');
  const [confirmClearAll, setConfirmClearAll] = useState(false);

  const filtered = useMemo(
    () => filterAndSortHistory(history, { search, difficulty, sort }),
    [history, search, difficulty, sort]
  );

  function handleExportCsv() {
    if (filtered.length === 0) {
      return;
    }
    const csv = buildHistoryCsv(filtered);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `cp-prediction-history-${new Date().toISOString().slice(0, 10)}.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }

  const isCompact = settings.density === 'compact';

  return (
    <div className={isCompact ? 'space-y-4' : 'space-y-6'}>
      <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 pb-4 border-b border-zinc-200 dark:border-zinc-800">
        <div className="space-y-1">
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-zinc-950 dark:text-zinc-50">
            Prediction History
          </h1>
          <p className="text-sm text-zinc-600 dark:text-zinc-400">
            Stored locally in your browser. Showing{' '}
            <span className="font-mono tabular-nums font-medium text-zinc-900 dark:text-zinc-100">
              {filtered.length}
            </span>{' '}
            of{' '}
            <span className="font-mono tabular-nums font-medium text-zinc-900 dark:text-zinc-100">
              {history.length}
            </span>{' '}
            records.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleExportCsv}
            disabled={filtered.length === 0}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-white dark:bg-zinc-900 border border-zinc-900 dark:border-zinc-700 text-zinc-900 dark:text-zinc-100 text-xs sm:text-sm font-medium hover:bg-zinc-100 dark:hover:bg-zinc-800 disabled:opacity-45 disabled:cursor-not-allowed whitespace-nowrap cursor-pointer"
          >
            <Download className="w-4 h-4 shrink-0" aria-hidden="true" />
            <span>Export CSV</span>
          </button>

          {history.length > 0 && !confirmClearAll && (
            <button
              type="button"
              onClick={() => setConfirmClearAll(true)}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-white dark:bg-zinc-900 border border-red-300 dark:border-red-500/40 text-red-800 dark:text-red-300 text-xs sm:text-sm font-medium hover:bg-red-50 dark:hover:bg-red-950/40 whitespace-nowrap cursor-pointer"
            >
              <Trash2 className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>Clear All</span>
            </button>
          )}

          {confirmClearAll && (
            <div className="inline-flex items-center gap-2 bg-red-50 dark:bg-red-950/40 border border-red-300 dark:border-red-500/40 px-2.5 py-1.5 rounded-md">
              <span className="text-xs font-medium text-red-900 dark:text-red-200">Delete all?</span>
              <button
                type="button"
                onClick={() => {
                  clearHistory();
                  setConfirmClearAll(false);
                }}
                className="px-2.5 py-1 rounded bg-red-700 dark:bg-red-600 text-white text-xs font-semibold hover:bg-red-800 dark:hover:bg-red-500 cursor-pointer"
              >
                Confirm
              </button>
              <button
                type="button"
                onClick={() => setConfirmClearAll(false)}
                className="px-2 py-1 rounded border border-zinc-300 dark:border-zinc-700 bg-white dark:bg-zinc-900 text-zinc-800 dark:text-zinc-200 text-xs hover:bg-zinc-100 dark:hover:bg-zinc-800 cursor-pointer"
              >
                Cancel
              </button>
            </div>
          )}
        </div>
      </header>

      <div className="bg-zinc-100 dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg p-3.5 grid grid-cols-1 md:grid-cols-12 gap-3">
        <div className="md:col-span-6 relative">
          <Search
            className="w-4 h-4 text-zinc-500 dark:text-zinc-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
            aria-hidden="true"
          />
          <label htmlFor="history-search" className="sr-only">
            Search prediction history
          </label>
          <input
            id="history-search"
            type="search"
            placeholder="Search by title, description, or class..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="w-full rounded-md bg-white dark:bg-zinc-950 border border-zinc-300 dark:border-zinc-700 pl-9 pr-3 py-2 text-sm text-zinc-950 dark:text-zinc-100 placeholder:text-zinc-400 dark:placeholder:text-zinc-500 focus:outline-none focus:border-zinc-950 dark:focus:border-zinc-300"
          />
        </div>

        <div className="md:col-span-3">
          <label htmlFor="history-difficulty" className="sr-only">
            Filter by difficulty
          </label>
          <select
            id="history-difficulty"
            value={difficulty}
            onChange={(e) => setDifficulty(e.target.value)}
            className="w-full rounded-md bg-white dark:bg-zinc-950 border border-zinc-300 dark:border-zinc-700 px-3 py-2 text-sm text-zinc-950 dark:text-zinc-100 focus:outline-none focus:border-zinc-950 dark:focus:border-zinc-300"
          >
            <option value="all">All difficulties</option>
            {DIFFICULTY_ORDER.map((key) => (
              <option key={key} value={key}>
                {DIFFICULTY_META[key].label} ({DIFFICULTY_META[key].score})
              </option>
            ))}
          </select>
        </div>

        <div className="md:col-span-3">
          <label htmlFor="history-sort" className="sr-only">
            Sort prediction history
          </label>
          <select
            id="history-sort"
            value={sort}
            onChange={(e) => setSort(e.target.value as 'newest' | 'oldest')}
            className="w-full rounded-md bg-white dark:bg-zinc-950 border border-zinc-300 dark:border-zinc-700 px-3 py-2 text-sm text-zinc-950 dark:text-zinc-100 focus:outline-none focus:border-zinc-950 dark:focus:border-zinc-300"
          >
            <option value="newest">Sort: Newest first</option>
            <option value="oldest">Sort: Oldest first</option>
          </select>
        </div>
      </div>

      {history.length === 0 ? (
        <div className="bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg py-14 px-6 text-center space-y-3">
          <p className="text-base font-semibold text-zinc-950 dark:text-zinc-50">No predictions saved yet</p>
          <p className="text-sm text-zinc-600 dark:text-zinc-400 max-w-md mx-auto">
            Each time you predict a problem using the real FastAPI endpoint, it is stored
            here so you can search, inspect details, or export your history as CSV.
          </p>
          <div className="pt-1">
            <Link
              to="/predict"
              className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-md bg-zinc-950 dark:bg-zinc-100 text-white dark:text-zinc-950 text-sm font-semibold hover:bg-zinc-800 dark:hover:bg-white"
            >
              <Plus className="w-4 h-4" aria-hidden="true" />
              <span>Run New Prediction</span>
            </Link>
          </div>
        </div>
      ) : filtered.length === 0 ? (
        <div className="bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg py-12 px-6 text-center space-y-2">
          <p className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
            No matching predictions found
          </p>
          <p className="text-xs text-zinc-600 dark:text-zinc-400">
            Try clearing your search query or selecting a different difficulty filter.
          </p>
          <button
            type="button"
            onClick={() => {
              setSearch('');
              setDifficulty('all');
            }}
            className="mt-2 px-3 py-1.5 rounded border border-zinc-900 dark:border-zinc-700 text-xs font-medium text-zinc-900 dark:text-zinc-100 hover:bg-zinc-100 dark:hover:bg-zinc-800 cursor-pointer"
          >
            Reset filters
          </button>
        </div>
      ) : (
        <HistoryTable
          items={filtered}
          compact={isCompact}
          onDelete={deleteHistoryItem}
        />
      )}
    </div>
  );
}
