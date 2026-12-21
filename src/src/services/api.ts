import {
  extractErrorMessage,
  parsePredictionResponse,
  resolveApiBaseUrl,
  type PredictionHistoryItem,
  type PredictionRequest,
  type PredictionResponse,
} from '../utils/predictor';
import {
  FALLBACK_DATASET_SUMMARY,
  FALLBACK_METRICS,
  type DatasetProblemsResponse,
  type DatasetSummaryPayload,
  type MetricsPayload,
} from '../utils/fallbackData';
import { loadSettings } from '../utils/storage';

export function getActiveApiBaseUrl(overrideUrl?: string): string {
  if (overrideUrl !== undefined) {
    return resolveApiBaseUrl(overrideUrl);
  }
  return resolveApiBaseUrl(loadSettings().apiUrl);
}

export class ApiError extends Error {
  readonly status?: number;
  readonly isNetworkError: boolean;

  constructor(message: string, options?: { status?: number; isNetworkError?: boolean }) {
    super(message);
    this.name = 'ApiError';
    this.status = options?.status;
    this.isNetworkError = Boolean(options?.isNetworkError);
  }
}

export async function predictDifficulty(
  payload: PredictionRequest,
  options?: { apiUrl?: string; signal?: AbortSignal }
): Promise<PredictionResponse> {
  const baseUrl = getActiveApiBaseUrl(options?.apiUrl);
  const endpoint = `${baseUrl}/predict`;
  let response: Response;

  const requestBody: Record<string, string> = {
    title: payload.title,
    description: payload.description,
  };
  if (payload.model) {
    requestBody.model = payload.model;
  }
  if (payload.sample_io && payload.sample_io.trim()) {
    requestBody.sample_io = payload.sample_io.trim();
  }

  try {
    response = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      body: JSON.stringify(requestBody),
      signal: options?.signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err;
    }
    throw new ApiError(
      `Unable to reach the prediction backend at ${baseUrl}. Please make sure the FastAPI server is running and allows CORS requests from this origin.`,
      { isNetworkError: true }
    );
  }

  const contentType = response.headers.get('content-type') ?? '';
  let parsedBody: unknown = null;

  try {
    if (contentType.includes('application/json')) {
      parsedBody = await response.json();
    } else {
      const text = await response.text();
      parsedBody = text || null;
    }
  } catch {
    parsedBody = null;
  }

  if (!response.ok) {
    throw new ApiError(extractErrorMessage(response.status, parsedBody), {
      status: response.status,
    });
  }

  return parsePredictionResponse(parsedBody);
}

export interface HealthStatus {
  connected: boolean;
  apiUrl: string;
  message: string;
  statusCode?: number;
}

export async function checkHealth(overrideUrl?: string): Promise<HealthStatus> {
  const apiUrl = getActiveApiBaseUrl(overrideUrl);
  try {
    const response = await fetch(`${apiUrl}/health`, {
      method: 'GET',
      headers: { Accept: 'application/json' },
    });
    if (!response.ok) {
      return {
        connected: false,
        apiUrl,
        statusCode: response.status,
        message: `Backend responded with HTTP ${response.status} on /health.`,
      };
    }
    return {
      connected: true,
      apiUrl,
      statusCode: response.status,
      message: 'Backend health check passed.',
    };
  } catch {
    return {
      connected: false,
      apiUrl,
      message: `Cannot reach ${apiUrl}/health. Confirm FastAPI is running and CORS is enabled.`,
    };
  }
}

export async function fetchMetrics(overrideUrl?: string): Promise<MetricsPayload> {
  const apiUrl = getActiveApiBaseUrl(overrideUrl);
  try {
    const response = await fetch(`${apiUrl}/metrics`, {
      method: 'GET',
      headers: { Accept: 'application/json' },
    });
    if (!response.ok) {
      return FALLBACK_METRICS;
    }
    const data = (await response.json()) as Partial<MetricsPayload>;
    if (!Array.isArray(data.splits) || !Array.isArray(data.comparison) || !Array.isArray(data.confusionMatrix)) {
      return FALLBACK_METRICS;
    }
    return {
      source: 'api',
      selectedModel: data.selectedModel ?? FALLBACK_METRICS.selectedModel,
      splits: data.splits,
      comparison: data.comparison,
      confusionMatrixLabels: data.confusionMatrixLabels ?? FALLBACK_METRICS.confusionMatrixLabels,
      confusionMatrix: data.confusionMatrix,
    };
  } catch {
    return FALLBACK_METRICS;
  }
}

export async function fetchDatasetSummary(overrideUrl?: string): Promise<DatasetSummaryPayload> {
  const apiUrl = getActiveApiBaseUrl(overrideUrl);
  try {
    const response = await fetch(`${apiUrl}/dataset-summary`, {
      method: 'GET',
      headers: { Accept: 'application/json' },
    });
    if (!response.ok) {
      return FALLBACK_DATASET_SUMMARY;
    }
    const data = (await response.json()) as Partial<DatasetSummaryPayload>;
    if (
      typeof data.totalAfterPreprocessing !== 'number' ||
      !Array.isArray(data.classDistribution)
    ) {
      return FALLBACK_DATASET_SUMMARY;
    }
    return {
      source: 'api',
      totalBeforePreprocessing:
        data.totalBeforePreprocessing ?? data.totalAfterPreprocessing,
      totalAfterPreprocessing: data.totalAfterPreprocessing,
      trainCount: data.trainCount ?? 0,
      validationCount: data.validationCount ?? 0,
      testCount: data.testCount ?? 0,
      ...(typeof data.beforePreprocessingDetail === 'string'
        ? { beforePreprocessingDetail: data.beforePreprocessingDetail }
        : {}),
      ...(typeof data.afterPreprocessingDetail === 'string'
        ? { afterPreprocessingDetail: data.afterPreprocessingDetail }
        : {}),
      ...(typeof data.datasetName === 'string'
        ? { datasetName: data.datasetName }
        : {}),
      ...(typeof data.totalMatchingSamples === 'number'
        ? { totalMatchingSamples: data.totalMatchingSamples }
        : {}),
      classDistribution: data.classDistribution,
      sampleProblems: Array.isArray(data.sampleProblems)
        ? data.sampleProblems
        : FALLBACK_DATASET_SUMMARY.sampleProblems,
    };
  } catch {
    return FALLBACK_DATASET_SUMMARY;
  }
}

export async function fetchDatasetProblems(options?: {
  search?: string;
  difficulty?: string;
  limit?: number;
  apiUrl?: string;
  signal?: AbortSignal;
}): Promise<DatasetProblemsResponse | null> {
  const apiUrl = getActiveApiBaseUrl(options?.apiUrl);
  const params = new URLSearchParams();
  if (options?.search && options.search.trim()) {
    params.set('search', options.search.trim());
  }
  if (options?.difficulty && options.difficulty !== 'all') {
    params.set('difficulty', options.difficulty);
  }
  if (typeof options?.limit === 'number' && Number.isFinite(options.limit)) {
    params.set('limit', String(options.limit));
  }
  const queryString = params.toString();
  const endpoint = `${apiUrl}/dataset-problems${queryString ? `?${queryString}` : ''}`;

  try {
    const response = await fetch(endpoint, {
      method: 'GET',
      headers: { Accept: 'application/json' },
      signal: options?.signal,
    });
    if (!response.ok) {
      return null;
    }
    const data = (await response.json()) as Partial<DatasetProblemsResponse>;
    if (!Array.isArray(data.items) || typeof data.totalMatches !== 'number') {
      return null;
    }
    return {
      totalMatches: data.totalMatches,
      items: data.items,
    };
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err;
    }
    return null;
  }
}

export async function fetchRemoteHistory(
  overrideUrl?: string
): Promise<PredictionHistoryItem[] | null> {
  const apiUrl = getActiveApiBaseUrl(overrideUrl);
  try {
    const response = await fetch(`${apiUrl}/history`, {
      method: 'GET',
      headers: { Accept: 'application/json' },
    });
    if (!response.ok) {
      return null;
    }
    const data = await response.json();
    if (!Array.isArray(data)) {
      return null;
    }
    return data as PredictionHistoryItem[];
  } catch {
    return null;
  }
}
