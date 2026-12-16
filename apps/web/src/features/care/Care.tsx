import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { ActionIcon, Button, Drawer, Menu, Modal, Textarea } from '@mantine/core';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { IconArchive, IconArrowUp, IconChevronRight, IconDots, IconFileDescription, IconListDetails, IconPaperclip, IconPlus, IconSquare, IconTrash } from '@tabler/icons-react';
import { Link, useLocation, useNavigate, useParams } from 'react-router';
import ReactMarkdown from 'react-markdown';
import { fromApp, ScreenHeader } from '../../app/AppShell';
import { keyboardPunctuation } from '../../styles/copy';
import type { Evidence } from '../../services/api';
import * as api from '../../services/api';
import { errorText, sessionKey, sessionsKey, useSession } from './queries';
import { useCareWorkspace } from './useWorkspace';
import styles from './Care.module.css';

function Answer({ text }: { text: string }) {
  return <div className={styles.answer}>
    <ReactMarkdown skipHtml disallowedElements={['img', 'a']} unwrapDisallowed>{keyboardPunctuation(text)}</ReactMarkdown>
  </div>;
}

export default function Care() {
  const { sessionId } = useParams();
  const key = sessionId ?? 'new';
  const query = useQueryClient();
  const navigate = useNavigate();
  const location = useLocation();
  const sessionQuery = useSession(sessionId);
  const session = sessionQuery.data;
  const report = session?.report;
  const { drafts, setDraft, notices, response, send, stop, threadPositions } = useCareWorkspace();
  const screen = useRef<HTMLElement>(null);
  const thread = useRef<HTMLDivElement>(null);
  const shouldFollow = useRef(true);
  const input = drafts[key] ?? '';
  const notice = notices[key];
  const streaming = response !== null && response.sessionId === sessionId;
  const draft = streaming ? response.draft.replace(/\[\[[^\]]*(?:\]\]|$)/g, '') : '';
  const liveStatus = streaming ? response.status : '';
  const missingSession = Boolean(sessionId && !session);
  const sessionReady = !missingSession;
  const [sources, setSources] = useState<Evidence[] | null>(null);
  const [confirmation, setConfirmation] = useState<'conversation' | 'report' | null>(null);

  const remove = useMutation({
    mutationFn: api.deleteSession,
    onSuccess: async (_, id) => {
      await navigate('/records', { replace: true });
      query.removeQueries({ queryKey: sessionKey(id), exact: true });
      void query.invalidateQueries({ queryKey: sessionsKey });
    },
  });
  const detach = useMutation({
    mutationFn: async (id: string) => {
      await api.removeReport(id);
      query.setQueryData<api.Session>(sessionKey(id), (previous) => previous && { ...previous, report: null });
      void query.invalidateQueries({ queryKey: sessionsKey });
    },
    onSuccess: () => setConfirmation(null),
  });
  const confirmationPending = remove.isPending || detach.isPending;
  const locked = Boolean(response) || remove.isPending || detach.isPending || missingSession;

  useEffect(() => {
    const viewport = window.visualViewport;
    const container = screen.current;
    if (!viewport || !container) return;
    function resize() {
      if (viewport?.scale === 1) container?.style.setProperty('--care-viewport', viewport.height + 'px');
    }
    resize();
    viewport.addEventListener('resize', resize);
    return () => viewport.removeEventListener('resize', resize);
  }, []);

  useLayoutEffect(() => {
    const viewport = thread.current;
    if (!viewport || !sessionReady) return;
    const saved = threadPositions.current.get(key);
    viewport.scrollTop = saved ?? viewport.scrollHeight;
    shouldFollow.current = viewport.scrollHeight - viewport.clientHeight - viewport.scrollTop < 80;
  }, [key, sessionReady, threadPositions]);

  useLayoutEffect(() => {
    const viewport = thread.current;
    if (viewport && shouldFollow.current) viewport.scrollTop = viewport.scrollHeight;
  }, [draft, liveStatus, session?.messages]);

  return <section ref={screen} className={'page reading-page ' + styles.care}>
    <ScreenHeader title="Ask ToothPic" back={location.state?.fromApp ? '/' : undefined}
      left={<ActionIcon component={Link} to="/records?kind=conversations" aria-label="Conversation history" className="icon-button press">
        <IconArchive size={22} stroke={1.7} />
      </ActionIcon>}
      right={session && <Menu position="bottom-end" width={194} shadow="md">
        <Menu.Target>
          <ActionIcon aria-label="Conversation options" className="icon-button press"><IconDots size={23} /></ActionIcon>
        </Menu.Target>
        <Menu.Dropdown>
          <Menu.Item component={Link} to="/care" leftSection={<IconPlus size={18} />}>New conversation</Menu.Item>
          {report && <Menu.Item onClick={() => { detach.reset(); setConfirmation('report'); }} disabled={locked}
            leftSection={<IconPaperclip size={18} />}>Remove report</Menu.Item>}
          {import.meta.env.DEV && session.latest_run_id && <Menu.Item component={Link} state={fromApp}
            to={'/dev/runs/' + session.id + '/' + session.latest_run_id} leftSection={<IconListDetails size={18} />}>
            Run inspector
          </Menu.Item>}
          <Menu.Item color="red" disabled={locked} onClick={() => { remove.reset(); setConfirmation('conversation'); }}
            leftSection={<IconTrash size={18} />}>Delete conversation</Menu.Item>
        </Menu.Dropdown>
      </Menu>}>
    </ScreenHeader>

    {report && <Link className={styles.report + ' press'} state={fromApp}
      to={'/reports/' + session.id + '/' + report.id}>
      <IconFileDescription size={21} stroke={1.7} aria-hidden /> <span>Attached report</span>
      <IconChevronRight size={17} aria-hidden />
    </Link>}

    <div className={styles.thread} ref={thread} role="region" aria-label="Conversation messages" tabIndex={0} onScroll={(event) => {
      const viewport = event.currentTarget;
      threadPositions.current.set(key, viewport.scrollTop);
      shouldFollow.current = viewport.scrollHeight - viewport.clientHeight - viewport.scrollTop < 80;
    }}>
      {sessionId && sessionQuery.isPending && <p role="status" className="empty status">Loading conversation...</p>}
      {sessionId && sessionQuery.isError && !session && <div className="empty">
        <p role="alert" className="status error">{errorText(sessionQuery.error)}</p>
        <Button variant="light" onClick={() => void sessionQuery.refetch()}>Retry</Button>
      </div>}
      <ol className={styles.messages}>
        {session?.messages.map((message) => <li key={message.run_id + message.role}
          className={message.role === 'user' ? styles.user : styles.assistant}>
          <article aria-label={message.role === 'user' ? 'You' : 'ToothPic'}>
            {message.role === 'user' ? <p>{message.content}</p> : <>
              <Answer text={message.content} />
              {message.sources.length > 0 && <Button variant="subtle" color="lake.8" size="sm" className={styles.sources}
                leftSection={<IconListDetails size={17} stroke={1.7} />} onClick={() => setSources(message.sources)}>
                Sources ({message.sources.length})
              </Button>}
            </>}
          </article>
        </li>)}
        {streaming && (draft || liveStatus) && <li className={styles.assistant} aria-label="ToothPic">
          {draft ? <Answer text={draft} /> : <p className="status" role="status">{liveStatus}</p>}
        </li>}
      </ol>
    </div>

    {notice && <p className={'status ' + styles.notice + (notice.error ? ' error' : '')}
      role={notice.error ? 'alert' : 'status'}>
      {notice.text}
    </p>}
    <form className={styles.composer} onSubmit={(event) => {
      event.preventDefault();
      if (!locked) void send(session, input);
    }}>
      <ActionIcon component={Link} to={sessionId ? '/reports/upload?session=' + sessionId : '/reports/upload'} state={fromApp}
        aria-label={report ? 'Replace PDF' : 'Attach PDF'} className="icon-button press">
        <IconPaperclip size={23} stroke={1.65} />
      </ActionIcon>
      <Textarea aria-label="Message" placeholder="Ask a dental question" autosize minRows={1} maxRows={4}
        maxLength={3000} value={input} variant="unstyled" disabled={missingSession}
        readOnly={streaming} onChange={(event) => setDraft(key, event.target.value)} className={styles.input} />
      {streaming
        ? <ActionIcon key="stop" type="button" variant="light" aria-label="Stop response" loading={response.stopping}
          onClick={() => void stop()}><IconSquare size={19} stroke={1.9} /></ActionIcon>
        : <ActionIcon key="send" type="submit" variant="filled" aria-label="Send message" disabled={locked || !input.trim()}>
          <IconArrowUp size={22} stroke={1.9} />
        </ActionIcon>}
    </form>

    <Drawer opened={Boolean(sources)} onClose={() => setSources(null)} position="bottom" size="min(68dvh, 540px)"
      title="Sources" radius="xl" className="sheet" closeButtonProps={{ 'aria-label': 'Close sources' }}>
      <ul className={styles.evidence}>
        {sources?.map((item) => <li key={item.id}>
          <details>
            <summary>{keyboardPunctuation(item.section)}{item.page ? ', page ' + item.page : ''}</summary>
            <span>{keyboardPunctuation(item.source)}</span>
            <p>{keyboardPunctuation(item.text)}</p>
          </details>
        </li>)}
      </ul>
    </Drawer>
    <Modal opened={Boolean(confirmation)} onClose={() => !confirmationPending && setConfirmation(null)}
      title={confirmation === 'report' ? 'Remove report?' : 'Delete conversation?'}
      closeButtonProps={{ 'aria-label': 'Close confirmation' }}>
      <p className="status">{confirmation === 'report' ? 'Earlier messages keep their sources.' : 'This also deletes its messages and attached report.'}</p>
      {(remove.isError || detach.isError) && <p role="alert" className="status error">{errorText(remove.error ?? detach.error)}</p>}
      <div className={styles.confirmActions}>
        <Button variant="default" onClick={() => setConfirmation(null)} disabled={confirmationPending}>Cancel</Button>
        <Button color="red.8" loading={confirmationPending}
          onClick={() => session && (confirmation === 'report' ? detach : remove).mutate(session.id)}>
          {confirmation === 'report' ? 'Remove' : 'Delete'}
        </Button>
      </div>
    </Modal>
  </section>;
}
