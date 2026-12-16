import { queryOptions, useQuery } from '@tanstack/react-query';
import type { QueryClient } from '@tanstack/react-query';
import * as api from '../../services/api';
import type { Session } from '../../services/api';

export const sessionsKey = ['sessions'] as const;
export const sessionKey = (id: string | undefined) => ['session', id] as const;
export const sessionQuery = (id?: string) => queryOptions({
  queryKey: sessionKey(id),
  queryFn: ({ signal }) => api.getSession(id!, signal),
  enabled: Boolean(id),
});

export function useSession(id?: string) {
  return useQuery(sessionQuery(id));
}

export function useSessions() {
  return useQuery({ queryKey: sessionsKey, queryFn: ({ signal }) => api.listSessions(signal) });
}

export async function createConversation(query: QueryClient) {
  const summary = await api.createSession();
  const session: Session = { ...summary, messages: [], report: null, latest_run_id: null };
  query.setQueryData(sessionKey(session.id), session);
  void query.invalidateQueries({ queryKey: sessionsKey });
  return session;
}

export function refreshSession(query: QueryClient, id: string) {
  return Promise.all([
    query.invalidateQueries({ queryKey: sessionsKey }),
    query.fetchQuery({ ...sessionQuery(id), staleTime: 0 }),
  ]);
}

export function errorText(error: unknown) {
  return error instanceof Error ? error.message : 'Request failed. Try again.';
}
