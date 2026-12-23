import type { KnownDifficultyClass } from './predictor';

export interface EnsembleMetric {
  model: string;
  description: string;
  members: string[];
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  macroF1: number;
  confusionMatrix: number[][];
}

export interface MetricsPayload {
  source: 'api' | 'fallback';
  testRows: number;
  confusionMatrixLabels: KnownDifficultyClass[];
  models: EnsembleMetric[];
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
 * Snapshot of results/final_ensembles_test_results.json (real held-out test results of the
 * two served ensembles), used ONLY when GET /metrics is unavailable.
 */
export const FALLBACK_METRICS: MetricsPayload = {
  source: 'fallback',
  testRows: 2494,
  confusionMatrixLabels: ['easy', 'medium', 'hard'],
  models: [
    {
      model: 'Logistic Regression Ensemble',
      description: 'Hybrid ordinal Logistic Regression + LightGBM (weighted blend, locked cutoffs).',
      members: ['Logistic Regression', 'LightGBM'],
      accuracy: 0.6635926222935045,
      precision: 0.6553858171235367,
      recall: 0.6745432595573441,
      f1: 0.6615503437411537,
      macroF1: 0.6615503437411537,
      confusionMatrix: [
        [364, 113, 23],
        [182, 524, 294],
        [35, 192, 767],
      ],
    },
    {
      model: 'Linear SVM Ensemble',
      description: 'Calibrated Linear SVM + TensorFlow ordinal MLP (simplex-weighted blend, locked cutoffs).',
      members: ['Linear SVM', 'TensorFlow Ordinal MLP'],
      accuracy: 0.6676022453889334,
      precision: 0.6654771011605083,
      recall: 0.67981220657277,
      f1: 0.6715556583099449,
      macroF1: 0.6715556583099449,
      confusionMatrix: [
        [370, 115, 15],
        [165, 560, 275],
        [20, 239, 735],
      ],
    },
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
