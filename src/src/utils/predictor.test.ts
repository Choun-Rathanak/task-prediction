import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildHistoryCsv,
  countWords,
  DEFAULT_API_URL,
  extractErrorMessage,
  filterAndSortHistory,
  formatConfidence,
  getDifficultyMeta,
  getModelLabel,
  MODEL_UNAVAILABLE_MESSAGE,
  parsePredictionResponse,
  PREDICTION_MODELS,
  resolveApiBaseUrl,
  validateProblemInput,
  type PredictionHistoryItem,
} from './predictor';

test('resolveApiBaseUrl uses default when empty and strips trailing slashes', () => {
  assert.equal(resolveApiBaseUrl(), DEFAULT_API_URL);
  assert.equal(resolveApiBaseUrl('   '), DEFAULT_API_URL);
  assert.equal(resolveApiBaseUrl('http://localhost:8000///'), 'http://localhost:8000');
});

test('validateProblemInput checks required fields and trims optional sample_io', () => {
  assert.equal(validateProblemInput('', '').valid, false);
  assert.equal(validateProblemInput('Two Sum', '   ').valid, false);
  assert.equal(validateProblemInput('', 'Find indices.').valid, false);

  const withoutSample = validateProblemInput('  Two Sum  ', '  Find indices.  ', '  ');
  assert.equal(withoutSample.valid, true);
  assert.deepEqual(withoutSample.cleaned, {
    title: 'Two Sum',
    description: 'Find indices.',
  });

  const withSample = validateProblemInput('Two Sum', 'Find indices.', '  Input: 2 7  ');
  assert.equal(withSample.valid, true);
  assert.deepEqual(withSample.cleaned, {
    title: 'Two Sum',
    description: 'Find indices.',
    sample_io: 'Input: 2 7',
  });
});

test('countWords handles empty strings and multiple whitespace', () => {
  assert.equal(countWords(''), 0);
  assert.equal(countWords('   \n\t '), 0);
  assert.equal(countWords('Shortest path on weighted graph'), 5);
});

test('getDifficultyMeta maps all three 0-2 classes accurately with exact names', () => {
  assert.equal(getDifficultyMeta('easy').label, 'Easy');
  assert.equal(getDifficultyMeta('easy').score, 0);
  assert.equal(getDifficultyMeta('easy').hex, '#22c55e');
  assert.equal(getDifficultyMeta('medium').label, 'Medium');
  assert.equal(getDifficultyMeta('medium').score, 1);
  assert.equal(getDifficultyMeta('medium').hex, '#3b82f6');
  assert.equal(getDifficultyMeta('hard').label, 'Hard');
  assert.equal(getDifficultyMeta('hard').score, 2);
  assert.equal(getDifficultyMeta('hard').hex, '#ef4444');
  assert.equal(getDifficultyMeta('UNKNOWN_TAG').score, -1);
});

test('parsePredictionResponse supports hard=2 and optional confidence and rejects invalid data', () => {
  assert.deepEqual(
    parsePredictionResponse({ predicted_class: 'hard', score: 2 }),
    { predicted_class: 'hard', score: 2 }
  );
  assert.deepEqual(
    parsePredictionResponse({ predicted_class: 'hard', score: 2, confidence: 0.82 }),
    { predicted_class: 'hard', score: 2, confidence: 0.82 }
  );
  assert.deepEqual(
    parsePredictionResponse({ predicted_class: 'medium', score: 1 }),
    { predicted_class: 'medium', score: 1 }
  );
  assert.equal(formatConfidence(0.82), '82.0%');
  assert.equal(formatConfidence(undefined), null);
  assert.throws(() => parsePredictionResponse({ predicted_class: '', score: 1 }));
  assert.throws(() => parsePredictionResponse({ predicted_class: 'hard', score: '2' }));
});

test('filterAndSortHistory filters by search and difficulty and sorts by date', () => {
  const sample: PredictionHistoryItem[] = [
    {
      id: '1',
      title: 'Binary Tree Sum',
      description: 'Sum nodes in a tree',
      predicted_class: 'easy',
      score: 0,
      createdAt: '2026-01-01T10:00:00.000Z',
      modelName: 'TF-IDF + Linear SVM',
    },
    {
      id: '2',
      title: 'Max Flow Network',
      description: 'Compute circulation',
      predicted_class: 'hard',
      score: 2,
      confidence: 0.91,
      createdAt: '2026-01-03T10:00:00.000Z',
      modelName: 'TF-IDF + Linear SVM',
    },
  ];

  const newest = filterAndSortHistory(sample, { search: '', difficulty: 'all', sort: 'newest' });
  assert.equal(newest[0].id, '2');

  const oldest = filterAndSortHistory(sample, { search: '', difficulty: 'all', sort: 'oldest' });
  assert.equal(oldest[0].id, '1');

  const onlyHard = filterAndSortHistory(sample, { search: '', difficulty: 'hard', sort: 'newest' });
  assert.equal(onlyHard.length, 1);

  const bySearch = filterAndSortHistory(sample, { search: 'binary', difficulty: 'all', sort: 'newest' });
  assert.equal(bySearch[0].id, '1');
});

test('buildHistoryCsv escapes commas and quotes properly', () => {
  const csv = buildHistoryCsv([
    {
      id: '1',
      title: 'Array, "Sorted"',
      description: 'Line 1\nLine 2',
      predicted_class: 'medium',
      score: 1,
      confidence: 0.75,
      createdAt: '2026-01-01T00:00:00.000Z',
      modelName: 'TF-IDF + Linear SVM',
    },
  ]);
  assert.match(csv, /"Array, ""Sorted"""/);
  assert.match(csv, /"Line 1\nLine 2"/);
  assert.match(csv, /75\.0%/);
});

test('extractErrorMessage handles FastAPI error payloads', () => {
  assert.equal(
    extractErrorMessage(422, { detail: 'Description required' }),
    'Request failed (422): Description required'
  );
  assert.match(extractErrorMessage(500, null), /HTTP 500/);
});

test('PREDICTION_MODELS and getModelLabel expose the two supported models', () => {
  assert.deepEqual(PREDICTION_MODELS, [
    { value: 'logistic_regression', label: 'Logistic Regression' },
    { value: 'linear_svm', label: 'Linear SVM' },
  ]);
  assert.equal(getModelLabel('logistic_regression'), 'Logistic Regression');
  assert.equal(getModelLabel('linear_svm'), 'Linear SVM');
});

test('extractErrorMessage maps unavailable model errors to exact user-facing message', () => {
  assert.equal(
    extractErrorMessage(503, { detail: 'Model linear_svm is unavailable' }),
    MODEL_UNAVAILABLE_MESSAGE
  );
  assert.equal(
    extractErrorMessage(404, { detail: 'Requested model not found' }),
    MODEL_UNAVAILABLE_MESSAGE
  );
  assert.equal(
    extractErrorMessage(400, { detail: 'Unknown model: logistic_regression' }),
    MODEL_UNAVAILABLE_MESSAGE
  );
  assert.equal(
    extractErrorMessage(404, { detail: 'Endpoint not found' }),
    'Request failed (404): Endpoint not found'
  );
});
