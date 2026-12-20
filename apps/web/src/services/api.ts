const base = '/api/v1';

export type Evidence = {
  id: string;
  source: string;
  section: string;
  text: string;
  kind: 'knowledge' | 'report' | 'screening';
  page?: number;
  rank?: number;
  score?: number;
};

export type Message = {
  id: number;
  role: 'user' | 'assistant';
  run_id: string;
  content: string;
  sources: Evidence[];
};

export type SessionSummary = { id: string; title: string; updated_at: string };
export type Report = {
  id: string;
  pages: number;
  findings: { page: number; section: string; text: string }[];
};
export type DentalFinding = {
  class_name: 'caries' | 'calculus' | 'hypodontia' | 'mouth_ulcer' | 'tooth_discoloration' | 'gingivitis' | 'plaque';
  confidence: number;
  box: [number, number, number, number];
};
export type Screening = {
  findings: DentalFinding[];
  model_version: string;
  checkpoint_sha256: string;
  provenance: string;
};
export const getScreeningStatus = (signal?: AbortSignal) => json<{ available: boolean }>('/screening/status', { signal });
export const screenPhoto = (file: File) => json<Screening>('/screening', {
  method: 'POST', body: file, headers: { 'Content-Type': file.type },
});
export type Session = SessionSummary & {
  report: Report | null;
  messages: Message[];
  latest_run_id: string | null;
};

export type RunEvent = {
  run_id: string;
  timestamp: string;
  type: string;
  payload: {
    text?: string;
    name?: string;
    code?: string;
    message?: string;
    message_record?: Message;
    [field: string]: unknown;
  };
};

export type Run = {
  id: string;
  status: 'running' | 'completed' | 'failed' | 'cancelled';
  events: RunEvent[];
  metrics: {
    duration_ms: number;
    prompt_tokens: number | null;
    completion_tokens: number | null;
    usage_complete: boolean;
    estimated_cost_usd: number | null;
    pricing_source: string | null;
  } | null;
  error: { message: string } | null;
};

async function request(path: string, options?: RequestInit): Promise<Response> {
  const response = await fetch(base + path, options);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(body?.error?.message || `Request failed (${response.status}).`);
  }
  return response;
}

async function json<T>(path: string, options?: RequestInit): Promise<T> {
  return (await request(path, options)).json();
}

export const listSessions = (signal?: AbortSignal) => json<SessionSummary[]>('/sessions', { signal });
export const createSession = () => json<SessionSummary>('/sessions', { method: 'POST' });
export const getSession = (id: string, signal?: AbortSignal) => json<Session>(`/sessions/${id}`, { signal });
export const deleteSession = (id: string) => request(`/sessions/${id}`, { method: 'DELETE' });
export const getRun = (id: string, signal?: AbortSignal) => json<Run>(`/runs/${id}`, { signal });
export const cancelRun = (id: string) => request(`/runs/${id}/cancel`, { method: 'POST' });
export const removeReport = (id: string) => request(`/sessions/${id}/report`, { method: 'DELETE' });
export const uploadReport = (id: string, file: File) => json<Report>(`/sessions/${id}/report`, {
  method: 'POST', body: file, headers: { 'Content-Type': 'application/pdf' },
});

export async function sendMessage(
  id: string, message: string, signal: AbortSignal, onEvent: (event: RunEvent) => void,
) {
  const response = await request(`/sessions/${id}/messages`, {
    method: 'POST', signal, headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message }),
  });
  if (!response.body || !response.headers.get('Content-Type')?.includes('text/event-stream')) {
    throw new Error('The response stream is unavailable.');
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) throw new Error('The connection ended before the response finished.');
      buffer += value;
      let boundary = buffer.indexOf('\n\n');
      while (boundary !== -1) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        const data = frame.split('\n').find((line) => line.startsWith('data: '));
        if (data) {
          const event = JSON.parse(data.slice(6)) as RunEvent;
          onEvent(event);
          if (['response.completed', 'run.failed', 'run.cancelled'].includes(event.type)) return;
        }
        boundary = buffer.indexOf('\n\n');
      }
    }
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}
