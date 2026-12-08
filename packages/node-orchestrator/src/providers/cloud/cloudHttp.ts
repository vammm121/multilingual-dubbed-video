/**
 * Shared HTTP plumbing for the cloud providers.
 *
 * Deliberately SDK-free: every cloud call is a plain `fetch`, so enabling a
 * cloud provider adds ZERO bundle weight and nothing is loaded until the user
 * actually selects a cloud provider for a phase (the lazy-loading rule for
 * optional dependencies).
 *
 * Error mapping:
 *   - missing key            -> CLOUD_CREDENTIALS_MISSING
 *   - 401/403/4xx/5xx        -> CLOUD_REQUEST_FAILED (with a trimmed body)
 *   - network failure        -> CLOUD_REQUEST_FAILED
 *   - timeout / caller abort -> WORKER_TIMEOUT / CANCELLED
 *
 * API keys must never appear in error messages or logs.
 */
import { AppErrorException, type CloudServiceId } from '@videodubber/shared';
import type { CredentialsStore, EffectiveCredential } from '../../credentials/credentialsStore.js';

/** Human names for error messages. */
export const SERVICE_LABELS: Record<CloudServiceId, string> = {
  openai: 'OpenAI',
  anthropic: 'Anthropic (Claude)',
  gemini: 'Google Gemini',
  assemblyai: 'AssemblyAI',
  custom: 'Custom endpoint',
};

/** Resolve credentials or throw the structured "key missing" error. */
export async function requireCredential(
  store: CredentialsStore,
  service: CloudServiceId,
): Promise<EffectiveCredential & { apiKey: string }> {
  const cred = await store.get(service);
  if (!cred.apiKey) {
    throw new AppErrorException(
      'CLOUD_CREDENTIALS_MISSING',
      `${SERVICE_LABELS[service]} API key is not configured.`,
      {
        remediation: `Add your ${SERVICE_LABELS[service]} API key in Settings → Cloud API keys, or switch this phase to a local provider.`,
        docsRef: 'docs/PROVIDERS.md#cloud-api-keys',
      },
    );
  }
  return cred as EffectiveCredential & { apiKey: string };
}

/** Resolve a custom OpenAI-compatible endpoint (Base URL + model required; API key optional). */
export async function requireCustomEndpointCredential(
  store: CredentialsStore,
): Promise<EffectiveCredential & { baseUrl: string; model: string }> {
  const cred = await store.get('custom');
  if (!cred.baseUrl || !cred.model) {
    throw new AppErrorException(
      'CLOUD_CREDENTIALS_MISSING',
      !cred.baseUrl
        ? 'Custom endpoint Base URL is not configured.'
        : 'Custom endpoint model is not configured.',
      {
        remediation:
          'Set the Base URL and add/select a model under Settings → Cloud services & keys → Custom endpoint, or switch translation to another provider.',
      },
    );
  }
  return cred as EffectiveCredential & { baseUrl: string; model: string };
}

/** Options for {@link cloudFetch}. */
export interface CloudFetchOptions {
  service: CloudServiceId;
  /** Request timeout in ms. */
  timeoutMs: number;
  /** Caller cancellation (pipeline cancel). */
  signal?: AbortSignal;
}

/** HTTP statuses worth retrying on transient upstream/proxy hiccups. */
const RETRYABLE_STATUSES = new Set([429, 502, 503, 504]);
const MAX_TRANSIENT_RETRIES = 2;

async function sleepAbortable(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return;
  await new Promise<void>((resolve) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = (): void => {
      clearTimeout(timer);
      resolve();
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

/**
 * `fetch` with timeout + caller-abort + transient retry (429/502/503/504) +
 * structured error mapping. Returns the raw Response on 2xx; throws
 * AppErrorException otherwise.
 */
export async function cloudFetch(
  url: string,
  init: RequestInit,
  opts: CloudFetchOptions,
): Promise<Response> {
  const label = SERVICE_LABELS[opts.service];

  for (let attempt = 0; ; attempt++) {
    const timeout = AbortSignal.timeout(opts.timeoutMs);
    const signal = opts.signal ? AbortSignal.any([opts.signal, timeout]) : timeout;

    let response: Response;
    try {
      response = await fetch(url, { ...init, signal });
    } catch (err) {
      if (opts.signal?.aborted) {
        throw new AppErrorException('CANCELLED', 'The cloud request was cancelled.');
      }
      if (timeout.aborted) {
        throw new AppErrorException('WORKER_TIMEOUT', `${label} did not respond within ${Math.round(opts.timeoutMs / 1000)}s.`, {
          remediation: 'Retry the step; if it keeps timing out, check your network or switch the phase to a local provider.',
        });
      }
      throw new AppErrorException('CLOUD_REQUEST_FAILED', `Could not reach ${label}.`, {
        cause: String(err),
        remediation: 'Check your internet connection (cloud providers need network access), then retry.',
      });
    }

    if (response.ok) return response;

    if (RETRYABLE_STATUSES.has(response.status) && attempt < MAX_TRANSIENT_RETRIES && !opts.signal?.aborted) {
      await response.body?.cancel().catch(() => undefined);
      await sleepAbortable(1500 * (attempt + 1), opts.signal);
      if (opts.signal?.aborted) {
        throw new AppErrorException('CANCELLED', 'The cloud request was cancelled.');
      }
      continue;
    }

    const body = await response.text().catch(() => '');
    const auth = response.status === 401 || response.status === 403;
    throw new AppErrorException(
      'CLOUD_REQUEST_FAILED',
      auth
        ? `${label} rejected the API key (HTTP ${response.status}).`
        : `${label} request failed (HTTP ${response.status}).`,
      {
        // Trim provider bodies: enough to diagnose, never huge, never a key.
        cause: body.slice(0, 500),
        remediation: auth
          ? `Verify the ${label} API key in Settings → Cloud API keys.`
          : `Retry the step; if it persists, check your ${label} plan/quota.`,
        docsRef: 'docs/PROVIDERS.md#cloud-troubleshooting',
      },
    );
  }
}

/**
 * Reassemble an OpenAI-compatible Server-Sent Events (`text/event-stream`) chat
 * completion response into the standard `{ choices: [{ message: { content } }] }`
 * shape. Streaming keeps proxies alive while reasoning/thinking models think
 * (avoiding 30s non-streaming response-header timeouts) and discards
 * `reasoning_content` deltas so only the final `content` reaches JSON parsing.
 */
export function parseOpenAiSseCompletion(sseText: string): { choices: { message: { content: string } }[] } {
  let content = '';
  for (const rawLine of sseText.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line.startsWith('data:')) continue;
    const payload = line.slice(5).trim();
    if (!payload || payload === '[DONE]') continue;
    try {
      const chunk = JSON.parse(payload) as {
        choices?: { delta?: { content?: string | null }; message?: { content?: string | null } }[];
      };
      const piece = chunk.choices?.[0]?.delta?.content ?? chunk.choices?.[0]?.message?.content;
      if (typeof piece === 'string') content += piece;
    } catch {
      /* ignore keepalive/partial lines */
    }
  }
  return { choices: [{ message: { content } }] };
}

/** POST JSON, parse JSON (or reassemble SSE when the server streams). The base of every chat-style call. */
export async function cloudPostJson<T>(
  url: string,
  headers: Record<string, string>,
  body: unknown,
  opts: CloudFetchOptions,
): Promise<T> {
  const response = await cloudFetch(
    url,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...headers },
      body: JSON.stringify(body),
    },
    opts,
  );
  const contentType = (response.headers.get('content-type') ?? '').toLowerCase();
  const text = await response.text();
  if (contentType.includes('text/event-stream') || text.trimStart().startsWith('data:')) {
    return parseOpenAiSseCompletion(text) as T;
  }
  try {
    return JSON.parse(text) as T;
  } catch {
    throw new AppErrorException('CLOUD_REQUEST_FAILED', `${SERVICE_LABELS[opts.service]} returned a non-JSON response.`, {
      cause: text.slice(0, 300),
    });
  }
}

/**
 * Extract a JSON object from an LLM reply that may be wrapped in markdown
 * code fences or surrounded by prose. Returns undefined when nothing parses.
 */
export function extractJsonObject(text: string): unknown {
  const trimmed = text.trim();
  const unfenced = trimmed.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '');
  for (const candidate of [trimmed, unfenced]) {
    try {
      return JSON.parse(candidate);
    } catch {
      /* keep trying */
    }
  }
  // Last resort: the first {...} block in the text.
  const start = unfenced.indexOf('{');
  const end = unfenced.lastIndexOf('}');
  if (start >= 0 && end > start) {
    try {
      return JSON.parse(unfenced.slice(start, end + 1));
    } catch {
      /* fall through */
    }
  }
  return undefined;
}
