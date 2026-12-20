import { useEffect, useState } from 'react';
import { useAppContext } from '../context/AppContext';
import { fetchMetrics } from '../services/api';
import { FALLBACK_METRICS, type MetricsPayload } from '../utils/fallbackData';
import { DIFFICULTY_META } from '../utils/predictor';

function pct(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

export default function ModelPerformance() {
  const { settings } = useAppContext();
  const [metrics, setMetrics] = useState<MetricsPayload>(FALLBACK_METRICS);
  const isDark = settings.theme === 'dark';

  useEffect(() => {
    let active = true;
    fetchMetrics(settings.apiUrl).then((data) => {
      if (active) {
        setMetrics(data);
      }
    });
    return () => {
      active = false;
    };
  }, [settings.apiUrl]);

  const maxCell = Math.max(1, ...metrics.confusionMatrix.flatMap((row) => row));
  const isCompact = settings.density === 'compact';

  return (
    <div className={isCompact ? 'space-y-5' : 'space-y-7'}>
      <header className="pb-4 border-b border-zinc-200 dark:border-zinc-800 space-y-1.5">
        <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-zinc-950 dark:text-zinc-50">
          Model Performance
        </h1>
        <p className="text-xs text-zinc-500 dark:text-zinc-400">
          {metrics.source === 'api'
            ? 'Existing three-class experiment results from backend'
            : 'Existing three-class experiment results (reference data, not calculated in browser)'}
        </p>
      </header>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <section
          aria-label="Confusion matrix"
          className="xl:col-span-7 bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg overflow-hidden"
        >
          <div className="px-5 py-4 border-b border-zinc-200 dark:border-zinc-800">
            <h2 className="text-base font-semibold text-zinc-950 dark:text-zinc-50">
              3×3 Confusion Matrix (Test Set)
            </h2>
            <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-0.5">
              Rows represent true labels; columns represent predicted labels across all three classes.
            </p>
          </div>
          <div className="overflow-x-auto p-4">
            <table className="w-full border-collapse text-xs">
              <thead>
                <tr>
                  <th className="p-2 text-left text-zinc-500 dark:text-zinc-400 font-medium">
                    True \ Pred
                  </th>
                  {metrics.confusionMatrixLabels.map((label) => (
                    <th
                      key={label}
                      className="p-2 text-center font-semibold text-zinc-800 dark:text-zinc-200 whitespace-nowrap"
                    >
                      {DIFFICULTY_META[label]?.label ?? label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {metrics.confusionMatrix.map((row, rowIndex) => {
                  const rowLabel = metrics.confusionMatrixLabels[rowIndex];
                  return (
                    <tr key={rowLabel}>
                      <th className="p-2 text-left font-semibold text-zinc-800 dark:text-zinc-200 whitespace-nowrap">
                        {DIFFICULTY_META[rowLabel]?.label ?? rowLabel}
                      </th>
                      {row.map((cell, colIndex) => {
                        const intensity = cell / maxCell;
                        const bg = isDark
                          ? `rgba(244, 244, 245, ${0.06 + intensity * 0.82})`
                          : `rgba(17, 17, 17, ${0.04 + intensity * 0.88})`;
                        const highContrast = isDark ? intensity > 0.5 : intensity > 0.45;
                        const textColor = isDark
                          ? highContrast
                            ? 'text-zinc-950 font-semibold'
                            : 'text-zinc-100'
                          : highContrast
                          ? 'text-white font-semibold'
                          : 'text-zinc-900';

                        return (
                          <td
                            key={`${rowIndex}-${colIndex}`}
                            className={`p-2.5 text-center font-mono tabular-nums border border-white dark:border-[#111113] ${textColor}`}
                            style={{ backgroundColor: bg }}
                          >
                            {cell}
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        <section
          aria-label="Logistic Regression vs SVM comparison"
          className="xl:col-span-5 bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg overflow-hidden"
        >
          <div className="px-5 py-4 border-b border-zinc-200 dark:border-zinc-800">
            <h2 className="text-base font-semibold text-zinc-950 dark:text-zinc-50">
              Logistic Regression vs. SVM
            </h2>
            <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-0.5">
              Test-set comparison over identical TF-IDF features.
            </p>
          </div>
          <div className="divide-y divide-zinc-200 dark:divide-zinc-800">
            {metrics.comparison.map((model) => (
              <div key={model.model} className="p-5 space-y-3">
                <div className="flex items-baseline justify-between gap-2">
                  <h3 className="text-sm font-semibold text-zinc-950 dark:text-zinc-50">
                    {model.model}
                  </h3>
                  <span className="text-xs font-mono tabular-nums font-semibold text-zinc-900 dark:text-zinc-100">
                    Macro-F1: {pct(model.macroF1)}
                  </span>
                </div>
                <p className="text-xs text-zinc-600 dark:text-zinc-400 leading-relaxed">
                  {model.notes}
                </p>
                <div className="grid grid-cols-4 gap-2 pt-2 text-xs">
                  <div>
                    <p className="text-zinc-500 dark:text-zinc-400">Acc</p>
                    <p className="font-mono tabular-nums font-medium text-zinc-900 dark:text-zinc-100">
                      {pct(model.accuracy)}
                    </p>
                  </div>
                  <div>
                    <p className="text-zinc-500 dark:text-zinc-400">Prec</p>
                    <p className="font-mono tabular-nums font-medium text-zinc-900 dark:text-zinc-100">
                      {pct(model.precision)}
                    </p>
                  </div>
                  <div>
                    <p className="text-zinc-500 dark:text-zinc-400">Rec</p>
                    <p className="font-mono tabular-nums font-medium text-zinc-900 dark:text-zinc-100">
                      {pct(model.recall)}
                    </p>
                  </div>
                  <div>
                    <p className="text-zinc-500 dark:text-zinc-400">F1</p>
                    <p className="font-mono tabular-nums font-medium text-zinc-900 dark:text-zinc-100">
                      {pct(model.f1)}
                    </p>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
