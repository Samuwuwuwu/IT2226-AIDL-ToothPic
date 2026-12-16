import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import * as api from './services/api';
import type { Run, RunEvent, Session, SessionSummary } from './services/api';

function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : 'The request failed.';
}

export function useWorkspace() {
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [session, setSession] = useState<Session | null>(null);
  const [input, setInput] = useState('');
  const [pending, setPending] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [busy, setBusy] = useState(true);
  const [notice, setNotice] = useState<{ text: string; error: boolean } | null>(null);
  const [draft, setDraft] = useState('');
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [run, setRun] = useState<Run | null>(null);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const stream = useRef<{ controller: AbortController; runId: string | null } | null>(null);
  const inspectorRequest = useRef<AbortController | null>(null);
  const locked = pending || busy;

  useEffect(() => {
    const controller = new AbortController();
    api.listSessions(controller.signal).then(async (items) => {
      setSessions(items);
      if (items[0]) setSession(await api.getSession(items[0].id, controller.signal));
    }).catch((error) => {
      if (!controller.signal.aborted) setNotice({ text: errorMessage(error), error: true });
    }).finally(() => {
      if (!controller.signal.aborted) setBusy(false);
    });
    return () => {
      controller.abort();
      inspectorRequest.current?.abort();
      stream.current?.controller.abort();
    };
  }, []);

  function clearInspector() {
    inspectorRequest.current?.abort();
    setRun(null);
    setEvents([]);
    setInspectorOpen(false);
  }

  async function runAction(action: () => Promise<void>) {
    setBusy(true);
    setNotice(null);
    try { await action(); }
    catch (error) { setNotice({ text: errorMessage(error), error: true }); }
    finally { setBusy(false); }
  }

  async function newSession() {
    const item = await api.createSession();
    const created: Session = { ...item, messages: [], report: null, latest_run_id: null };
    setSession(created);
    setSessions((previous) => [item, ...previous]);
    return created;
  }

  async function openSession(id: string) {
    const next = await api.getSession(id);
    clearInspector();
    setSession(next);
    setInput('');
  }

  async function deleteCurrent() {
    if (!session || !window.confirm('Delete this conversation?')) return;
    const id = session.id;
    await runAction(async () => {
      await api.deleteSession(id);
      const remaining = sessions.filter((item) => item.id !== id);
      clearInspector();
      setSession(null);
      setSessions(remaining);
      setInput('');
      if (remaining[0]) await openSession(remaining[0].id);
    });
  }

  async function inspect(id: string) {
    inspectorRequest.current?.abort();
    const controller = new AbortController();
    inspectorRequest.current = controller;
    try {
      const next = await api.getRun(id, controller.signal);
      if (!controller.signal.aborted) {
        setRun(next);
        setInspectorOpen(true);
      }
    } catch (error) {
      if (!controller.signal.aborted) setNotice({ text: errorMessage(error), error: true });
    }
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    const text = input.trim();
    if (!text || locked || stream.current) return;
    setPending(true);
    setDraft('');
    setNotice(null);
    clearInspector();
    const active = { controller: new AbortController(), runId: null as string | null };
    stream.current = active;
    let current = session;
    try {
      current = current ?? await newSession();
      await api.sendMessage(current.id, text, active.controller.signal, (event) => {
        if (event.type === 'response.delta') {
          setDraft((previous) => previous + (event.payload.text || ''));
          return;
        }
        if (event.type === 'response.reset') {
          setDraft('');
          return;
        }
        if (event.type === 'run.started') {
          active.runId = event.run_id;
          setInput('');
          setSession((previous) => previous && { ...previous, latest_run_id: event.run_id,
            messages: [...previous.messages, { id: -1, role: 'user', run_id: event.run_id,
              content: text, sources: [] }],
          });
        }
        if (event.type === 'response.completed' && event.payload.message_record) {
          const message = event.payload.message_record;
          setSession((previous) => previous && { ...previous, messages: [...previous.messages, message] });
        } else if (event.type === 'run.failed') {
          setNotice({ text: event.payload.message || 'The response failed.', error: true });
        } else if (event.type === 'run.cancelled') {
          setNotice({ text: 'Response stopped.', error: false });
        }
        setEvents((previous) => [...previous, event]);
      });
    } catch (error) {
      setNotice(active.controller.signal.aborted
        ? { text: 'Response stopped.', error: false }
        : { text: errorMessage(error), error: true });
    } finally {
      setDraft('');
      try {
        if (current && active.runId) {
          const [saved, items, trace] = await Promise.all([
            api.getSession(current.id), api.listSessions(), api.getRun(active.runId),
          ]);
          setSession(saved);
          setSessions(items);
          setRun(trace);
        }
      } catch (error) {
        setNotice({ text: errorMessage(error), error: true });
      } finally {
        stream.current = null;
        setStopping(false);
        setPending(false);
      }
    }
  }

  async function stop() {
    const active = stream.current;
    if (!active) return;
    setStopping(true);
    if (!active.runId) {
      active.controller.abort();
      return;
    }
    try { await api.cancelRun(active.runId); }
    catch (error) {
      setNotice({ text: errorMessage(error), error: true });
      setStopping(false);
    }
  }

  function create() {
    return runAction(async () => {
      await newSession();
      clearInspector();
      setInput('');
    });
  }

  function attach(file: File) {
    return runAction(async () => {
      const current = session ?? await newSession();
      setSession({ ...current, report: await api.uploadReport(current.id, file) });
    });
  }

  function detach() {
    return runAction(async () => {
      if (!session) return;
      await api.removeReport(session.id);
      setSession({ ...session, report: null });
    });
  }

  return {
    sessions, session, input, setInput, pending, stopping, locked, notice, draft, events,
    run, inspectorOpen, setInspectorOpen, create, open: (id: string) => runAction(() => openSession(id)),
    deleteCurrent, attach, detach, inspect, submit, stop,
  };
}
