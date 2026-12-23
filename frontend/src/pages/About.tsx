import { ArrowRight } from 'lucide-react';
import { DIFFICULTY_META, DIFFICULTY_ORDER } from '../utils/predictor';
import DifficultyBadge from '../components/DifficultyBadge';

const WORKFLOW_STEPS = [
  {
    step: '01',
    title: 'Data Collection',
    text: 'Gather competitive programming problem statements, titles, constraints, and difficulty tags from contest archives.',
  },
  {
    step: '02',
    title: 'EDA',
    text: 'Analyze text length, vocabulary frequency, missing fields, duplicates, and class imbalance across difficulty levels.',
  },
  {
    step: '03',
    title: 'Preprocessing',
    text: 'Remove empty or malformed entries, normalize whitespace and math notation, and combine title and statement fields.',
  },
  {
    step: '04',
    title: 'TF-IDF',
    text: 'Convert raw problem text into numerical sparse vectors weighted by term importance and inverse document frequency.',
  },
  {
    step: '05',
    title: 'Model Training',
    text: 'Train linear classification baselines including Logistic Regression and Support Vector Machine (SVM) on the training split.',
  },
  {
    step: '06',
    title: 'Evaluation',
    text: 'Tune hyperparameters on the validation split and measure final Accuracy, Precision, Recall, F1, and Macro-F1 on the test split.',
  },
  {
    step: '07',
    title: 'Prediction',
    text: 'Serve the trained pipeline through FastAPI at POST /predict so new problems can be classified in real time.',
  },
];

export default function About() {
  return (
    <div className="space-y-8">
      <header className="pb-4 border-b border-zinc-200 dark:border-zinc-800 space-y-1.5">
        <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-zinc-950 dark:text-zinc-50">
          About the Project
        </h1>
        <p className="text-sm sm:text-base text-zinc-600 dark:text-zinc-400 max-w-3xl leading-relaxed">
          An end-to-end machine learning workflow for estimating the difficulty of
          competitive programming problems directly from their text statement.
        </p>
      </header>

      <section aria-label="Project workflow" className="space-y-4">
        <h2 className="text-lg font-semibold text-zinc-950 dark:text-zinc-50">Pipeline Workflow</h2>
        <div className="bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg p-5 sm:p-6">
          <div className="flex flex-wrap items-center gap-2 text-xs font-semibold text-zinc-900 dark:text-zinc-100 pb-5 mb-5 border-b border-zinc-200 dark:border-zinc-800">
            {[
              'Data collection',
              'EDA',
              'Preprocessing',
              'TF-IDF',
              'Model training',
              'Evaluation',
              'Prediction',
            ].map((label, idx, arr) => (
              <span key={label} className="inline-flex items-center gap-2">
                <span className="px-2.5 py-1 rounded bg-zinc-100 dark:bg-zinc-900 border border-zinc-300 dark:border-zinc-700">
                  {label}
                </span>
                {idx < arr.length - 1 && (
                  <ArrowRight className="w-3.5 h-3.5 text-zinc-400 dark:text-zinc-500" aria-hidden="true" />
                )}
              </span>
            ))}
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-5">
            {WORKFLOW_STEPS.map((item) => (
              <div key={item.step} className="space-y-1">
                <p className="text-xs font-mono text-zinc-500 dark:text-zinc-400">{item.step}</p>
                <h3 className="text-sm font-semibold text-zinc-950 dark:text-zinc-100">{item.title}</h3>
                <p className="text-xs text-zinc-600 dark:text-zinc-400 leading-relaxed">{item.text}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="grid grid-cols-1 md:grid-cols-2 gap-5">
        <article className="bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg p-6 space-y-2.5">
          <h2 className="text-base font-semibold text-zinc-950 dark:text-zinc-50">What is TF-IDF?</h2>
          <p className="text-sm text-zinc-700 dark:text-zinc-300 leading-relaxed">
            TF-IDF stands for <strong className="text-zinc-950 dark:text-zinc-100">Term Frequency–Inverse Document Frequency</strong>.
            It converts problem text into numbers by giving higher weight to words that
            appear often in a single problem statement (like <em>segment tree</em> or{' '}
            <em>modulo</em>) while lowering the weight of common words that appear in
            nearly every problem (like <em>given</em> or <em>print</em>).
          </p>
        </article>

        <article className="bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg p-6 space-y-2.5">
          <h2 className="text-base font-semibold text-zinc-950 dark:text-zinc-50">
            SVM and Logistic Regression
          </h2>
          <p className="text-sm text-zinc-700 dark:text-zinc-300 leading-relaxed">
            <strong className="text-zinc-950 dark:text-zinc-100">Support Vector Machine (SVM)</strong> finds separating boundaries
            that maximize the margin between difficulty classes in high-dimensional
            TF-IDF space—making it especially effective for sparse text data.{' '}
            <strong className="text-zinc-950 dark:text-zinc-100">Logistic Regression</strong> serves as a strong probabilistic linear
            baseline for comparing Accuracy and Macro-F1.
          </p>
        </article>
      </section>

      <section className="bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg p-6 space-y-3">
        <h2 className="text-base font-semibold text-zinc-950 dark:text-zinc-50">
          Training, Validation, and Testing Splits
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5 text-sm">
          <div className="space-y-1">
            <h3 className="font-semibold text-zinc-900 dark:text-zinc-100">Training (80%)</h3>
            <p className="text-xs text-zinc-600 dark:text-zinc-400 leading-relaxed">
              Used to fit the TF-IDF vocabulary and learn model weights for each
              difficulty class.
            </p>
          </div>
          <div className="space-y-1">
            <h3 className="font-semibold text-zinc-900 dark:text-zinc-100">Validation (10%)</h3>
            <p className="text-xs text-zinc-600 dark:text-zinc-400 leading-relaxed">
              Used to tune regularization strength, n-gram ranges, and select the best
              model family without touching the final test set.
            </p>
          </div>
          <div className="space-y-1">
            <h3 className="font-semibold text-zinc-900 dark:text-zinc-100">Testing (10%)</h3>
            <p className="text-xs text-zinc-600 dark:text-zinc-400 leading-relaxed">
              Held out completely until final evaluation to measure unbiased performance
              on unseen competitive programming problems.
            </p>
          </div>
        </div>
      </section>

      <section className="bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg p-6 space-y-4">
        <h2 className="text-base font-semibold text-zinc-950 dark:text-zinc-50">
          The Three Difficulty Labels
        </h2>
        <div className="divide-y divide-zinc-200 dark:divide-zinc-800">
          {DIFFICULTY_ORDER.map((key) => {
            const meta = DIFFICULTY_META[key];
            return (
              <div
                key={key}
                className="py-3 first:pt-0 last:pb-0 flex flex-col sm:flex-row sm:items-center justify-between gap-2"
              >
                <div className="flex items-center gap-3 min-w-[210px]">
                  <DifficultyBadge difficulty={key} />
                  <span className="text-xs font-mono text-zinc-500 dark:text-zinc-400">
                    {key} = {meta.score}
                  </span>
                </div>
                <p className="text-xs sm:text-sm text-zinc-600 dark:text-zinc-400 sm:text-right leading-relaxed">
                  {meta.summary}
                </p>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
