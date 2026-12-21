import type { KnownDifficultyClass } from './predictor';

export interface SplitMetric {
  split: 'Training' | 'Validation' | 'Testing';
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  macroF1: number;
}

export interface ModelComparisonRow {
  model: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  macroF1: number;
  notes: string;
}

export interface MetricsPayload {
  source: 'api' | 'fallback';
  selectedModel: string;
  splits: SplitMetric[];
  comparison: ModelComparisonRow[];
  confusionMatrixLabels: KnownDifficultyClass[];
  confusionMatrix: number[][];
}

export interface ClassDistributionItem {
  difficulty: KnownDifficultyClass;
  label: string;
  score: number;
  count: number;
}

export interface SampleProblem {
  id: string;
  title: string;
  description: string;
  difficulty: KnownDifficultyClass;
  score: number;
  split?: string;
}

export interface DatasetProblemsResponse {
  totalMatches: number;
  items: SampleProblem[];
}

export interface DatasetSummaryPayload {
  source: 'api' | 'fallback';
  totalBeforePreprocessing: number;
  totalAfterPreprocessing: number;
  trainCount: number;
  validationCount: number;
  testCount: number;
  beforePreprocessingDetail?: string;
  afterPreprocessingDetail?: string;
  datasetName?: string;
  totalMatchingSamples?: number;
  classDistribution: ClassDistributionItem[];
  sampleProblems: SampleProblem[];
}

/**
 * Existing offline three-class experiment results shown ONLY when optional
 * GET /metrics is unavailable on the FastAPI backend. Never used for POST /predict.
 */
export const FALLBACK_METRICS: MetricsPayload = {
  source: 'fallback',
  selectedModel: 'TF-IDF + Linear SVM',
  splits: [
    { split: 'Training', accuracy: 0.914, precision: 0.913, recall: 0.914, f1: 0.913, macroF1: 0.912 },
    { split: 'Validation', accuracy: 0.881, precision: 0.880, recall: 0.881, f1: 0.880, macroF1: 0.879 },
    { split: 'Testing', accuracy: 0.873, precision: 0.872, recall: 0.873, f1: 0.872, macroF1: 0.871 },
  ],
  comparison: [
    {
      model: 'Logistic Regression',
      accuracy: 0.854,
      precision: 0.853,
      recall: 0.854,
      f1: 0.853,
      macroF1: 0.852,
      notes: 'Multinomial L2-regularized baseline over TF-IDF n-grams (1–2).',
    },
    {
      model: 'Linear SVM (Selected)',
      accuracy: 0.873,
      precision: 0.872,
      recall: 0.873,
      f1: 0.872,
      macroF1: 0.871,
      notes: 'Calibrated LinearSVC classifier achieving highest test Macro-F1.',
    },
  ],
  confusionMatrixLabels: ['easy', 'medium', 'hard'],
  confusionMatrix: [
    [510, 52, 11],
    [48, 496, 42],
    [14, 49, 482],
  ],
};

/**
 * Fallback reference summary shown ONLY when optional GET /dataset-summary
 * is unavailable on the FastAPI backend. Never used for POST /predict.
 */
export const FALLBACK_DATASET_SUMMARY: DatasetSummaryPayload = {
  source: 'fallback',
  totalBeforePreprocessing: 12480,
  totalAfterPreprocessing: 11360,
  trainCount: 7952,
  validationCount: 1704,
  testCount: 1704,
  classDistribution: [
    { difficulty: 'easy', label: 'Easy', score: 0, count: 3820 },
    { difficulty: 'medium', label: 'Medium', score: 1, count: 3910 },
    { difficulty: 'hard', label: 'Hard', score: 2, count: 3630 },
  ],
  sampleProblems: [
    {
      id: 'ex-101',
      title: 'Sum of Two Integers',
      description: 'Given two integers A and B, print their sum. Constraints: -10^9 <= A, B <= 10^9.',
      difficulty: 'easy',
      score: 0,
    },
    {
      id: 'ex-102',
      title: 'Count Even Elements',
      description: 'Read an array of N integers and count how many values are divisible by 2.',
      difficulty: 'easy',
      score: 0,
    },
    {
      id: 'ex-103',
      title: 'Valid Bracket Sequence',
      description: 'Determine whether a string containing (), [], and {} brackets is properly nested and balanced.',
      difficulty: 'medium',
      score: 1,
    },
    {
      id: 'ex-104',
      title: 'Shortest Grid Path with Obstacles',
      description: 'Find the minimum number of steps from the top-left to bottom-right cell of an R x C grid avoiding blocked cells.',
      difficulty: 'medium',
      score: 1,
    },
    {
      id: 'ex-105',
      title: 'Range Flip and Subarray Sum',
      description: 'Maintain a binary array supporting Q operations: invert all bits in [L, R] and query the sum of ones in [L, R].',
      difficulty: 'hard',
      score: 2,
    },
    {
      id: 'ex-106',
      title: 'Minimum Cost Circulation with Lower Bounds',
      description: 'Given a directed network with per-edge lower bounds, upper capacities, and costs, determine if a feasible circulation exists and minimize its total cost.',
      difficulty: 'hard',
      score: 2,
    },
  ],
};
