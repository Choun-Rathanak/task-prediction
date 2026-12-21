import { useEffect, useMemo, useState } from 'react';
import { Search } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { useAppContext } from '../context/AppContext';
import { fetchDatasetProblems, fetchDatasetSummary } from '../services/api';
import {
  FALLBACK_DATASET_SUMMARY,
  type DatasetSummaryPayload,
  type SampleProblem,
} from '../utils/fallbackData';
import { DIFFICULTY_META, DIFFICULTY_ORDER } from '../utils/predictor';
import MetricCard from '../components/MetricCard';
import DifficultyBadge from '../components/DifficultyBadge';

const SAMPLE_PAGE_LIMIT = 60;

function formatSplitPercent(count: number, total: number): string {
  if (!total || total <= 0) {
    return '0% split';
  }
  const pct = (count / total) * 100;
  const rounded = Math.abs(pct - Math.round(pct)) < 0.05 ? Math.round(pct) : Number(pct.toFixed(1));
  return `${rounded}% split`;
}

export default function DatasetExplorer() {
  const { settings } = useAppContext();
  const [summary, setSummary] = useState<DatasetSummaryPayload>(FALLBACK_DATASET_SUMMARY);
  const [isLoadingSummary, setIsLoadingSummary] = useState(true);
  const [search, setSearch] = useState('');
  const [difficultyFilter, setDifficultyFilter] = useState('all');
  const [remoteSamples, setRemoteSamples] = useState<SampleProblem[] | null>(null);
  const [remoteTotalMatches, setRemoteTotalMatches] = useState<number | null>(null);
  const [isSearchingSamples, setIsSearchingSamples] = useState(false);

  useEffect(() => {
    let active = true;
    setIsLoadingSummary(true);
    fetchDatasetSummary(settings.apiUrl)
      .then((data) => {
        if (active) {
          setSummary(data);
          setRemoteSamples(null);
          setRemoteTotalMatches(data.totalMatchingSamples ?? data.sampleProblems.length);
        }
      })
      .finally(() => {
        if (active) {
          setIsLoadingSummary(false);
        }
      });
    return () => {
      active = false;
    };
  }, [settings.apiUrl]);

  useEffect(() => {
    if (summary.source !== 'api') {
      setRemoteSamples(null);
      setRemoteTotalMatches(null);
      setIsSearchingSamples(false);
      return;
    }

    const trimmedQuery = search.trim();
    if (!trimmedQuery && difficultyFilter === 'all') {
      setRemoteSamples(null);
      setRemoteTotalMatches(summary.totalMatchingSamples ?? summary.sampleProblems.length);
      setIsSearchingSamples(false);
      return;
    }

    const controller = new AbortController();
    setIsSearchingSamples(true);
    const timer = window.setTimeout(() => {
      fetchDatasetProblems({
        search: trimmedQuery,
        difficulty: difficultyFilter,
        limit: SAMPLE_PAGE_LIMIT,
        apiUrl: settings.apiUrl,
        signal: controller.signal,
      })
        .then((res) => {
          if (!controller.signal.aborted) {
            if (res) {
              setRemoteSamples(res.items);
              setRemoteTotalMatches(res.totalMatches);
            } else {
              setRemoteSamples(null);
              setRemoteTotalMatches(null);
            }
          }
        })
        .catch((err) => {
          if (err instanceof DOMException && err.name === 'AbortError') {
            return;
          }
        })
        .finally(() => {
          if (!controller.signal.aborted) {
            setIsSearchingSamples(false);
          }
        });
    }, 180);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [summary.source, summary.totalMatchingSamples, summary.sampleProblems.length, search, difficultyFilter, settings.apiUrl]);

  const localFilteredSamples = useMemo(() => {
    const query = search.trim().toLowerCase();
    return summary.sampleProblems.filter((problem) => {
      if (difficultyFilter !== 'all' && problem.difficulty !== difficultyFilter) {
        return false;
      }
      if (!query) {
        return true;
      }
      return (
        problem.title.toLowerCase().includes(query) ||
        problem.description.toLowerCase().includes(query) ||
        problem.difficulty.toLowerCase().includes(query)
      );
    });
  }, [summary.sampleProblems, search, difficultyFilter]);

  const displayedSamples =
    summary.source === 'api' && remoteSamples !== null ? remoteSamples : localFilteredSamples;

  const totalMatchingCount =
    summary.source === 'api' && remoteTotalMatches !== null
      ? remoteTotalMatches
      : localFilteredSamples.length;

  const chartData = summary.classDistribution.map((item) => {
    const exactLabel = DIFFICULTY_META[item.difficulty]?.label ?? item.label;
    return {
      difficulty: item.difficulty,
      name: exactLabel,
      fullName: exactLabel,
      count: item.count,
      color: DIFFICULTY_META[item.difficulty]?.hex ?? '#18181b',
    };
  });

  const isCompact = settings.density === 'compact';
  const isDark = settings.theme === 'dark';

  const sampleHeadingLabel = isLoadingSummary
    ? 'Sample Problems'
    : totalMatchingCount > displayedSamples.length
    ? `Sample Problems (Showing ${displayedSamples.length.toLocaleString()} of ${totalMatchingCount.toLocaleString()})`
    : `Sample Problems (${displayedSamples.length.toLocaleString()})`;

  return (
    <div className={isCompact ? 'space-y-5' : 'space-y-7'}>
      <header className="pb-4 border-b border-zinc-200 dark:border-zinc-800 space-y-2">
        <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-zinc-950 dark:text-zinc-50">
          Dataset Explorer
        </h1>
        <p className="text-sm text-zinc-600 dark:text-zinc-400 max-w-2xl">
          Dataset splits, class distribution, and searchable sample problems.
        </p>
        {isLoadingSummary ? (
          <p className="text-xs text-zinc-500 dark:text-zinc-400">Loading dataset summary…</p>
        ) : summary.source === 'api' ? (
          <p className="text-xs text-zinc-500 dark:text-zinc-400">
            Live project dataset · {summary.datasetName ?? 'TACO Combined (3-Class Balanced)'}
          </p>
        ) : (
          <p className="text-xs text-zinc-500 dark:text-zinc-400">
            Reference dataset summary (backend unreachable)
          </p>
        )}
      </header>

      <div className="grid grid-cols-2 lg:grid-cols-5 gap-4">
        <MetricCard
          label="Before preprocessing"
          value={isLoadingSummary ? '…' : summary.totalBeforePreprocessing.toLocaleString()}
          detail={isLoadingSummary ? undefined : summary.beforePreprocessingDetail}
          compact={isCompact}
        />
        <MetricCard
          label="After preprocessing"
          value={isLoadingSummary ? '…' : summary.totalAfterPreprocessing.toLocaleString()}
          detail={isLoadingSummary ? undefined : summary.afterPreprocessingDetail}
          compact={isCompact}
        />
        <MetricCard
          label="Training count"
          value={isLoadingSummary ? '…' : summary.trainCount.toLocaleString()}
          detail={
            isLoadingSummary
              ? undefined
              : formatSplitPercent(summary.trainCount, summary.totalAfterPreprocessing)
          }
          compact={isCompact}
        />
        <MetricCard
          label="Validation count"
          value={isLoadingSummary ? '…' : summary.validationCount.toLocaleString()}
          detail={
            isLoadingSummary
              ? undefined
              : formatSplitPercent(summary.validationCount, summary.totalAfterPreprocessing)
          }
          compact={isCompact}
        />
        <MetricCard
          label="Testing count"
          value={isLoadingSummary ? '…' : summary.testCount.toLocaleString()}
          detail={
            isLoadingSummary
              ? undefined
              : formatSplitPercent(summary.testCount, summary.totalAfterPreprocessing)
          }
          compact={isCompact}
        />
      </div>

      <section
        aria-label="Class distribution"
        className="bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg p-5 sm:p-6 space-y-4"
      >
        <h2 className="text-base font-semibold text-zinc-950 dark:text-zinc-50">Class Distribution</h2>
        <div className="h-64 w-full min-w-0">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
              <CartesianGrid
                strokeDasharray="3 3"
                stroke={isDark ? '#27272a' : '#e4e4e7'}
                vertical={false}
              />
              <XAxis
                dataKey="name"
                interval={0}
                tick={{ fill: isDark ? '#d4d4d8' : '#3f3f46', fontSize: 10 }}
                axisLine={{ stroke: isDark ? '#3f3f46' : '#d4d4d8' }}
                tickLine={false}
              />
              <YAxis
                tick={{ fill: isDark ? '#a1a1aa' : '#52525b', fontSize: 11 }}
                axisLine={false}
                tickLine={false}
              />
              <Tooltip
                cursor={{ fill: isDark ? '#18181b' : '#f4f4f5' }}
                formatter={(value) => [Number(value).toLocaleString(), 'Problems']}
                labelFormatter={(_label, payload) =>
                  payload?.[0]?.payload?.fullName ?? String(_label)
                }
                contentStyle={{
                  backgroundColor: isDark ? '#18181b' : '#ffffff',
                  border: `1px solid ${isDark ? '#3f3f46' : '#18181b'}`,
                  borderRadius: '6px',
                  fontSize: '12px',
                  color: isDark ? '#fafafa' : '#09090b',
                }}
              />
              <Bar dataKey="count" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                {chartData.map((entry) => (
                  <Cell key={entry.name} fill={entry.color} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="grid grid-cols-3 gap-2 pt-3 border-t border-zinc-200 dark:border-zinc-800 text-xs">
          {chartData.map((entry) => (
            <div key={entry.difficulty} className="space-y-0.5">
              <div className="flex items-center gap-1.5 text-zinc-600 dark:text-zinc-400">
                <span
                  className="w-2 h-2 rounded-[2px] shrink-0"
                  style={{ backgroundColor: entry.color }}
                  aria-hidden="true"
                />
                <span className="truncate">{entry.name}</span>
              </div>
              <p className="font-mono tabular-nums font-semibold text-zinc-950 dark:text-zinc-100 pl-3.5">
                {isLoadingSummary ? '…' : entry.count.toLocaleString()}
              </p>
            </div>
          ))}
        </div>
      </section>

      <section aria-label="Sample problems" className="space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <h2 className="text-base font-semibold text-zinc-950 dark:text-zinc-50">
              {sampleHeadingLabel}
            </h2>
            {isSearchingSamples && (
              <span className="text-xs text-zinc-500 dark:text-zinc-400">Searching…</span>
            )}
          </div>

          <div className="flex flex-col sm:flex-row gap-2.5 w-full sm:w-auto">
            <div className="relative flex-1 sm:w-64">
              <Search
                className="w-4 h-4 text-zinc-500 dark:text-zinc-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
                aria-hidden="true"
              />
              <label htmlFor="dataset-search" className="sr-only">
                Search sample problems
              </label>
              <input
                id="dataset-search"
                type="search"
                placeholder="Search title or preview..."
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                className="w-full rounded-md bg-white dark:bg-zinc-950 border border-zinc-300 dark:border-zinc-700 pl-9 pr-3 py-2 text-sm text-zinc-950 dark:text-zinc-100 placeholder:text-zinc-400 dark:placeholder:text-zinc-500 focus:outline-none focus:border-zinc-950 dark:focus:border-zinc-300"
              />
            </div>

            <label htmlFor="dataset-difficulty" className="sr-only">
              Filter samples by difficulty
            </label>
            <select
              id="dataset-difficulty"
              value={difficultyFilter}
              onChange={(e) => setDifficultyFilter(e.target.value)}
              className="rounded-md bg-white dark:bg-zinc-950 border border-zinc-300 dark:border-zinc-700 px-3 py-2 text-sm text-zinc-950 dark:text-zinc-100 focus:outline-none focus:border-zinc-950 dark:focus:border-zinc-300"
            >
              <option value="all">All difficulties</option>
              {DIFFICULTY_ORDER.map((key) => (
                <option key={key} value={key}>
                  {DIFFICULTY_META[key].label} ({DIFFICULTY_META[key].score})
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="bg-zinc-100 dark:bg-zinc-900 border-b border-zinc-200 dark:border-zinc-800 text-xs font-semibold text-zinc-700 dark:text-zinc-300">
                  <th className="px-4 py-3">Title</th>
                  <th className="px-4 py-3">Description Preview</th>
                  <th className="px-4 py-3">Class</th>
                  <th className="px-4 py-3 text-right">Score</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-200 dark:divide-zinc-800">
                {isLoadingSummary ? (
                  <tr>
                    <td colSpan={4} className="px-4 py-10 text-center text-sm text-zinc-500 dark:text-zinc-400">
                      Loading dataset problems…
                    </td>
                  </tr>
                ) : displayedSamples.length === 0 ? (
                  <tr>
                    <td colSpan={4} className="px-4 py-10 text-center text-sm text-zinc-500 dark:text-zinc-400">
                      No sample problems match the current search or difficulty filter.
                    </td>
                  </tr>
                ) : (
                  displayedSamples.map((problem) => (
                    <tr key={problem.id} className="hover:bg-zinc-50 dark:hover:bg-zinc-900/60">
                      <td className="px-4 py-3.5 font-semibold text-zinc-950 dark:text-zinc-100 max-w-[260px]">
                        <div className="leading-snug">{problem.title}</div>
                        {problem.split && (
                          <span className="mt-0.5 inline-block text-[11px] font-mono font-normal uppercase tracking-wide text-zinc-500 dark:text-zinc-400">
                            {problem.split}
                          </span>
                        )}
                      </td>
                      <td className="px-4 py-3.5 text-zinc-600 dark:text-zinc-400 max-w-md">
                        <p className="line-clamp-2 leading-relaxed">{problem.description}</p>
                      </td>
                      <td className="px-4 py-3.5 whitespace-nowrap">
                        <DifficultyBadge difficulty={problem.difficulty} showRawKey />
                      </td>
                      <td className="px-4 py-3.5 text-right font-mono tabular-nums font-semibold text-zinc-950 dark:text-zinc-100">
                        {problem.score}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
}
