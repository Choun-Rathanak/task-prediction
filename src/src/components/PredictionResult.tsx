import { Link } from 'react-router-dom';
import { ArrowUpRight, BarChart3, Loader2 } from 'lucide-react';
import {
  DIFFICULTY_CLASSES,
  DIFFICULTY_META,
  formatConfidence,
  getDifficultyMeta,
  type PredictionResponse,
} from '../utils/predictor';
import DifficultyBadge from './DifficultyBadge';

interface PredictionResultProps {
  result: PredictionResponse | null;
  modelName?: string;
  historyId?: string;
  isLoading: boolean;
  compact?: boolean;
}

const DARK_SCALE_MAP: Record<string, string> = {
  easy: 'dark:bg-emerald-950/60 dark:border-emerald-500/40 dark:text-emerald-300',
  medium: 'dark:bg-blue-950/60 dark:border-blue-500/40 dark:text-blue-300',
  hard: 'dark:bg-red-950/60 dark:border-red-500/40 dark:text-red-300',
};

export default function PredictionResult({
  result,
  modelName,
  historyId,
  isLoading,
  compact = false,
}: PredictionResultProps) {
  const confidenceText = result ? formatConfidence(result.confidence) : null;
  const activeMeta = result ? getDifficultyMeta(result.predicted_class) : null;

  return (
    <section
      aria-label="Prediction result"
      aria-live="polite"
      className={`bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg ${
        compact ? 'p-5' : 'p-6 sm:p-7'
      } flex flex-col justify-between gap-6`}
    >
      <div className="space-y-5">
        <div className="flex items-center justify-between gap-2 pb-3 border-b border-zinc-200 dark:border-zinc-800">
          <h2 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">Prediction result</h2>
          {historyId && !isLoading && (
            <Link
              to={`/history/${historyId}`}
              className="inline-flex items-center gap-1 text-xs font-medium text-zinc-700 dark:text-zinc-300 hover:text-zinc-950 dark:hover:text-white underline underline-offset-4 whitespace-nowrap"
            >
              <span>View details</span>
              <ArrowUpRight className="w-3.5 h-3.5" aria-hidden="true" />
            </Link>
          )}
        </div>

        {isLoading ? (
          <div
            className="py-10 flex flex-col items-center justify-center text-center gap-3"
            data-testid="loading-state"
          >
            <Loader2 className="w-6 h-6 text-zinc-900 dark:text-zinc-100 animate-spin" aria-hidden="true" />
            <p className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">Analyzing problem...</p>
          </div>
        ) : result && activeMeta ? (
          <div className="space-y-5" data-testid="prediction-result">
            <div className="flex items-start justify-between gap-4">
              <div className="space-y-2 min-w-0">
                <p className="text-xs font-medium text-zinc-500 dark:text-zinc-400">Predicted class</p>
                <DifficultyBadge difficulty={result.predicted_class} showRawKey />
              </div>

              <div className="text-right shrink-0">
                <p className="text-xs font-medium text-zinc-500 dark:text-zinc-400">Numeric score</p>
                <p className="mt-1 text-4xl font-semibold font-mono tabular-nums text-zinc-950 dark:text-zinc-50">
                  {result.score}
                </p>
              </div>
            </div>

            {confidenceText !== null && result.confidence !== undefined && (
              <div className="space-y-1.5" data-testid="confidence-section">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-zinc-600 dark:text-zinc-400">Confidence</span>
                  <span className="font-mono font-semibold tabular-nums text-zinc-950 dark:text-zinc-100">
                    {confidenceText}
                  </span>
                </div>
                <div className="h-2 w-full rounded-sm bg-zinc-200 dark:bg-zinc-800 overflow-hidden">
                  <div
                    className="h-full bg-zinc-950 dark:bg-zinc-100 transition-all"
                    style={{ width: `${Math.max(0, Math.min(100, result.confidence * 100))}%` }}
                  />
                </div>
              </div>
            )}

            {modelName && (
              <div
                className="flex items-center justify-between gap-3 pt-3 border-t border-zinc-200 dark:border-zinc-800 text-xs"
                data-testid="result-model-name"
              >
                <span className="font-medium text-zinc-500 dark:text-zinc-400">Model</span>
                <span className="font-semibold text-zinc-950 dark:text-zinc-100">{modelName}</span>
              </div>
            )}

            <p className="text-xs text-zinc-600 dark:text-zinc-400 leading-relaxed">
              {modelName
                ? `Predicted by the three-class ${modelName} classification model.`
                : 'Predicted by the three-class classification model.'}
            </p>
          </div>
        ) : (
          <div className="py-5 space-y-2" data-testid="empty-state">
            <BarChart3 className="w-5 h-5 text-zinc-400 dark:text-zinc-500" aria-hidden="true" />
            <p className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">Ready to predict</p>
            <p className="text-xs text-zinc-600 dark:text-zinc-400 leading-relaxed">
              Submit a problem to classify it into one of the three difficulty levels (0–2).
            </p>
          </div>
        )}
      </div>

      <div className="pt-4 border-t border-zinc-200 dark:border-zinc-800">
        <h3 className="text-xs font-semibold text-zinc-700 dark:text-zinc-300 mb-2.5">Difficulty scale</h3>
        <ul className="space-y-1.5 text-xs">
          {DIFFICULTY_CLASSES.map((cls) => {
            const meta = DIFFICULTY_META[cls.key];
            const isActive = activeMeta?.key === cls.key;
            const darkActive =
              DARK_SCALE_MAP[cls.key] ?? 'dark:bg-zinc-800 dark:border-zinc-700 dark:text-zinc-100';
            return (
              <li
                key={cls.key}
                className={`flex items-center justify-start gap-2 px-2 py-1 rounded ${
                  isActive
                    ? `${meta.bgTintClass} ${meta.textClass} font-semibold border ${meta.borderClass} ${darkActive}`
                    : 'text-zinc-600 dark:text-zinc-400 border border-transparent'
                }`}
              >
                <span className="flex items-center gap-2 w-20 shrink-0">
                  <span
                    className="w-2 h-2 rounded-[2px] shrink-0"
                    style={{ backgroundColor: cls.color }}
                    aria-hidden="true"
                  />
                  <span className="truncate">{cls.label}</span>
                </span>
                <span className="font-mono tabular-nums shrink-0">= {cls.score}</span>
              </li>
            );
          })}
        </ul>
      </div>
    </section>
  );
}
