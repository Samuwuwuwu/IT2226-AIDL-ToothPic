import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { useLocation, useNavigate, useOutletContext } from 'react-router';
import * as api from '../../services/api';
import type { Session } from '../../services/api';
import { createConversation, errorText, refreshSession, sessionKey } from '../../services/sessionQueries';

type ResponseState = {
  sessionId?: string;
  draft: string;
  status: string;
  stopping: boolean;
};
type Notice = { text: string; error?: boolean };

const toolStatus: Record<string, string> = {
  search_oral_health_knowledge: 'Checking sources...',
  get_report_findings: 'Reading report...',
};

export function useWorkspace() {
  const query = useQueryClient();
  const location = useLocation();
  const navigate = useNavigate();
  const path = useRef(location.pathname);
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [notices, setNotices] = useState<Record<string, Notice>>({});
  const [response, setResponse] = useState<ResponseState | null>(null);
  const active = useRef<{ controller: AbortController; runId?: string } | null>(null);
  const threadPositions = useRef(new Map<string, number>());

  useLayoutEffect(() => { path.current = location.pathname; }, [location.pathname]);
  useEffect(() => () => active.current?.controller.abort(), []);

  function setDraft(id: string, text: string) {
    setDrafts((previous) => ({ ...previous, [id]: text }));
  }

  function updateResponse(changes: Partial<ResponseState>) {
    setResponse((previous) => previous && { ...previous, ...changes });
  }

  async function send(session: Session | undefined, input: string) {
    const text = input.trim();
    if (!text || active.current) return;
    const stream = { controller: new AbortController(), runId: undefined as string | undefined };
    active.current = stream;
    let currentId = session?.id;
    setResponse({ sessionId: currentId, draft: '', status: 'Preparing response...', stopping: false });
    setNotices((previous) => {
      const next = { ...previous };
      delete next[currentId ?? 'new'];
      return next;
    });

    function showNotice(notice: Notice) {
      setNotices((previous) => ({ ...previous, [currentId ?? 'new']: notice }));
    }

    try {
      if (!currentId) {
        currentId = (await createConversation(query)).id;
        updateResponse({ sessionId: currentId });
        setDraft(currentId, text);
        setDraft('new', '');
        if (path.current.replace(/\/$/, '') === '/care') {
          void navigate('/care/' + currentId, { replace: true, state: location.state });
        }
      }
      const id = currentId;
      await query.cancelQueries({ queryKey: sessionKey(id), exact: true });
      await api.sendMessage(id, text, stream.controller.signal, (event) => {
        switch (event.type) {
          case 'run.started': {
            stream.runId = event.run_id;
            setDraft(id, '');
            query.setQueryData<Session>(sessionKey(id), (previous) => previous && ({
              ...previous,
              latest_run_id: event.run_id,
              messages: [...previous.messages, { id: -1, role: 'user', run_id: event.run_id, content: text, sources: [] }],
            }));
            break;
          }
          case 'response.delta':
            setResponse((previous) => previous && { ...previous, draft: previous.draft + (event.payload.text ?? '') });
            break;
          case 'response.reset':
            updateResponse({ draft: '' });
            break;
          case 'tool.started':
            updateResponse({ status: toolStatus[event.payload.name ?? ''] ?? 'Checking information...' });
            break;
          case 'tool.completed':
          case 'tool.failed':
            updateResponse({ status: 'Preparing response...' });
            break;
          case 'response.completed': {
            const message = event.payload.message_record;
            if (message) {
              query.setQueryData<Session>(sessionKey(id), (previous) => previous && ({
                ...previous,
                messages: previous.messages.some((item) => item.id === message.id)
                  ? previous.messages : [...previous.messages, message],
              }));
            }
            updateResponse({ draft: '', status: '' });
            break;
          }
          case 'run.failed':
            showNotice({ text: event.payload.message ?? 'Response failed. Try again.', error: true });
            updateResponse({ draft: '', status: '' });
            break;
          case 'run.cancelled':
            showNotice({ text: 'Response stopped.' });
            updateResponse({ draft: '', status: '' });
            break;
        }
      });
    } catch (error) {
      showNotice(stream.controller.signal.aborted
        ? { text: 'Response stopped.' }
        : { text: errorText(error), error: true });
    } finally {
      try {
        if (currentId && stream.runId) await refreshSession(query, currentId);
      } catch {
        showNotice({ text: 'Could not refresh the conversation. Reopen it to retry.', error: true });
      } finally {
        active.current = null;
        setResponse(null);
      }
    }
  }

  async function stop() {
    const stream = active.current;
    if (!stream) return;
    updateResponse({ stopping: true });
    if (!stream.runId) {
      stream.controller.abort();
      return;
    }
    try {
      await api.cancelRun(stream.runId);
    } catch (error) {
      setNotices((previous) => ({ ...previous, [response?.sessionId ?? 'new']: { text: errorText(error), error: true } }));
      updateResponse({ stopping: false });
    }
  }

  return { drafts, setDraft, notices, response, send, stop, threadPositions };
}

export function useCareWorkspace() {
  return useOutletContext<ReturnType<typeof useWorkspace>>();
}
