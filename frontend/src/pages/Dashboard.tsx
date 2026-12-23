import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  Database,
  History as HistoryIcon,
  Layers,
  Plus,
} from 'lucide-react';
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
import { fetchDatasetSummary } from '../services/api';
import { FALLBACK_DATASET_SUMMARY, type DatasetSummaryPayload } from '../utils/fallbackData';
import {
  DIFFICULTY_META,
  formatConfidence,
  formatDateTime,
  getDifficultyMeta,
} from '../utils/predictor';
import MetricCard from '../components/MetricCard';
import DifficultyBadge from '../components/DifficultyBadge';

export default function Dashboard() {
  const { history, settings } = useAppContext();
  const [summary, setSummary] = useState<DatasetSummaryPayload>(FALLBACK_DATASET_SUMMARY);
  const [isLoadingSummary, setIsLoadingSummary] = useState(true);
  const isCompact = settings.density === 'compact';
  const isDark = settings.theme === 'dark';

  useEffect(() => {
    let active = true;
    setIsLoadingSummary(true);
    fetchDatasetSummary(settings.apiUrl)
      .then((data) => {
        if (active) {
          setSummary(data);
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

  const latest = history[0] ?? null;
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

  return (
    <div className={isCompact ? 'space-y-5' : 'space-y-7'}>
      <header className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-5 border-b border-zinc-200 dark:border-zinc-800">
        <div className="space-y-1.5 max-w-2xl">
          <h1
            className="text-2xl sm:text-3xl font-semibold tracking-tight text-zinc-950 dark:text-zinc-50"
            style={{ textWrap: 'balance' }}
          >
            Competitive Programming Difficulty Predictor
          </h1>
          <p className="text-sm sm:text-base text-zinc-600 dark:text-zinc-400 leading-relaxed">
            Estimate programming problem difficulty across three levels and review past predictions.
          </p>
        </div>

        <Link
          to="/predict"
          className="inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-md bg-zinc-950 dark:bg-zinc-100 text-white dark:text-zinc-950 text-sm font-semibold hover:bg-zinc-800 dark:hover:bg-white transition-colors whitespace-nowrap shrink-0 focus:outline-none focus-visible:ring-2 focus-visible:ring-zinc-950 dark:focus-visible:ring-zinc-300 focus-visible:ring-offset-2 dark:focus-visible:ring-offset-[#09090b]"
        >
          <Plus className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span>New Prediction</span>
        </Link>
      </header>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          label="Total dataset size"
          value={isLoadingSummary ? '…' : summary.totalAfterPreprocessing.toLocaleString()}
          icon={<Database className="w-4 h-4" aria-hidden="true" />}
          compact={isCompact}
        />
        <MetricCard
          label="Difficulty classes"
          value={summary.classDistribution.length}
          icon={<Layers className="w-4 h-4" aria-hidden="true" />}
          compact={isCompact}
        />
        <MetricCard
          label="Saved predictions"
          value={history.length}
          icon={<HistoryIcon className="w-4 h-4" aria-hidden="true" />}
          compact={isCompact}
        />
        <MetricCard
          label="Latest prediction"
          value={latest ? getDifficultyMeta(latest.predicted_class).label : '—'}
          detail={latest ? `Score ${latest.score}` : undefined}
          compact={isCompact}
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
        <section
          aria-label="Difficulty distribution chart"
          className="lg:col-span-7 bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg p-5 sm:p-6 flex flex-col gap-4"
        >
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-zinc-950 dark:text-zinc-50">
                Difficulty Distribution
              </h2>
              {summary.source === 'fallback' && (
                <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-0.5">Reference dataset counts</p>
              )}
            </div>
            <Link
              to="/dataset"
              className="text-xs font-medium text-zinc-700 dark:text-zinc-300 hover:text-zinc-950 dark:hover:text-white underline underline-offset-4 whitespace-nowrap"
            >
              Explore dataset
            </Link>
          </div>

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
                  {entry.count.toLocaleString()}
                </p>
              </div>
            ))}
          </div>
        </section>

        <section
          aria-label="Latest prediction summary"
          className="lg:col-span-5 bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg p-5 sm:p-6 flex flex-col justify-between gap-5"
        >
          <div className="space-y-4">
            <div className="flex items-center justify-between gap-2 pb-3 border-b border-zinc-200 dark:border-zinc-800">
              <h2 className="text-base font-semibold text-zinc-950 dark:text-zinc-50">
                Latest Prediction
              </h2>
              <Link
                to="/history"
                className="text-xs font-medium text-zinc-700 dark:text-zinc-300 hover:text-zinc-950 dark:hover:text-white underline underline-offset-4 whitespace-nowrap"
              >
                View history
              </Link>
            </div>

            {latest ? (
              <div className="space-y-4">
                <div>
                  <p className="text-xs text-zinc-500 dark:text-zinc-400">
                    {formatDateTime(latest.createdAt)}
                  </p>
                  <h3 className="mt-1 text-lg font-semibold text-zinc-950 dark:text-zinc-50 leading-snug">
                    {latest.title}
                  </h3>
                  <p className="mt-1.5 text-sm text-zinc-600 dark:text-zinc-400 line-clamp-3 leading-relaxed">
                    {latest.description}
                  </p>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-zinc-200 dark:border-zinc-800">
                  <DifficultyBadge difficulty={latest.predicted_class} />
                  <div className="flex items-center gap-4 text-xs font-mono tabular-nums text-zinc-700 dark:text-zinc-300">
                    <span>
                      Score: <strong className="text-zinc-950 dark:text-zinc-50">{latest.score}</strong>
                    </span>
                    {formatConfidence(latest.confidence) && (
                      <span>
                        Conf:{' '}
                        <strong className="text-zinc-950 dark:text-zinc-50">
                          {formatConfidence(latest.confidence)}
                        </strong>
                      </span>
                    )}
                  </div>
                </div>
              </div>
            ) : (
              <div className="py-8 space-y-2">
                <p className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
                  No predictions recorded yet
                </p>
                <p className="text-xs text-zinc-600 dark:text-zinc-400 leading-relaxed">
                  Run your first live prediction against the FastAPI backend to see a
                  summary here and build your local history.
                </p>
              </div>
            )}
          </div>

          <div className="pt-4 border-t border-zinc-200 dark:border-zinc-800 flex items-center justify-between gap-3">
            <Link
              to={latest ? `/history/${latest.id}` : '/predict'}
              className="inline-flex items-center gap-1.5 text-sm font-semibold text-zinc-950 dark:text-zinc-100 hover:underline underline-offset-4"
            >
              <span>{latest ? 'Open prediction details' : 'Start a new prediction'}</span>
              <ArrowRight className="w-4 h-4" aria-hidden="true" />
            </Link>
          </div>
        </section>
      </div>
    </div>
  );
}
