import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { ActionIcon, Button, Drawer, Menu, Textarea } from '@mantine/core';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { IconArchive, IconArrowUp, IconChevronRight, IconDots, IconFileDescription, IconListDetails, IconPaperclip, IconPlus, IconSquare, IconTrash } from '@tabler/icons-react';
import { Link, useLocation, useNavigate, useParams } from 'react-router';
import ReactMarkdown from 'react-markdown';
import type { Components } from 'react-markdown';
import { fromApp, ScreenHeader } from '../../app/AppShell';
import { ConfirmDialog } from '../../app/ConfirmDialog';
import { Disclosure } from '../../app/Disclosure';
import { keyboardPunctuation } from '../../styles/copy';
import type { Evidence } from '../../services/api';
import * as api from '../../services/api';
import { errorText, sessionKey, sessionsKey, useSession } from './queries';
import { useCareWorkspace } from './useWorkspace';
import styles from './Care.module.css';

const answerHeadings: Components = { h1: 'h2', h2: 'h2', h3: 'h2', h4: 'h3', h5: 'h4', h6: 'h5' };

function Answer({ text }: { text: string }) {
  return <div className={styles.answer}>
    <ReactMarkdown components={answerHeadings} skipHtml disallowedElements={['img', 'a']} unwrapDisallowed>{keyboardPunctuation(text)}</ReactMarkdown>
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
  const options = useRef<HTMLButtonElement>(null);
  const shouldFollow = useRef(true);
  const input = drafts[key] ?? '';
  const notice = notices[key];
  const streaming = response !== null && response.sessionId === sessionId;
  const draft = streaming ? response.draft.replace(/\[\[[^\]]*(?:\]\]|$)/g, '') : '';
  const liveStatus = streaming ? response.status : '';
  const missingSession = Boolean(sessionId && !session);
  const sessionReady = !missingSession;
  const [sources, setSources] = useState({ items: [] as Evidence[], opened: false });
  const [confirmation, setConfirmation] = useState<{ kind: 'conversation' | 'report'; opened: boolean }>({
    kind: 'conversation', opened: false,
  });
  useLayoutEffect(() => {
    setSources((previous) => previous.opened ? { ...previous, opened: false } : previous);
    setConfirmation((previous) => previous.opened ? { ...previous, opened: false } : previous);
  }, [key]);

  const confirmReport = confirmation.kind === 'report';
  const closeConfirmation = () => setConfirmation((previous) => ({ ...previous, opened: false }));

  function openConfirmation(kind: 'conversation' | 'report') {
    (kind === 'report' ? detach : remove).reset();
    options.current?.focus();
    setConfirmation({ kind, opened: true });
  }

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
    onSuccess: closeConfirmation,
  });
  const confirmationPending = remove.isPending || detach.isPending;
  const locked = Boolean(response) || remove.isPending || detach.isPending || missingSession;

  useEffect(() => {
    const viewport = window.visualViewport;
    const container = screen.current;
    if (!viewport || !container) return;
    function resize() {
      if (!viewport || !container || viewport.scale !== 1) return;
      container.style.setProperty('--care-viewport', viewport.height + 'px');
      const keyboardOpen = document.documentElement.clientHeight - viewport.height > 120;
      container.toggleAttribute('data-keyboard-open', keyboardOpen);
    }
    resize();
    viewport.addEventListener('resize', resize);
    window.addEventListener('resize', resize);
    return () => {
      viewport.removeEventListener('resize', resize);
      window.removeEventListener('resize', resize);
    };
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

  useEffect(() => {
    const viewport = thread.current;
    if (!viewport) return;
    const observer = new ResizeObserver(() => {
      if (shouldFollow.current) viewport.scrollTop = viewport.scrollHeight;
    });
    observer.observe(viewport);
    return () => observer.disconnect();
  }, []);

  return <section ref={screen} className={'page reading-page ' + styles.care}>
    <ScreenHeader title="Ask ToothPic" back={location.state?.fromApp ? '/' : undefined}
      left={<ActionIcon component={Link} variant="subtle" to="/records?kind=conversations" aria-label="Conversation history">
        <IconArchive size={22} stroke={1.7} />
      </ActionIcon>}
      right={session && <Menu position="bottom-end" width="14rem">
        <Menu.Target>
          <ActionIcon ref={options} variant="subtle" aria-label="Conversation options"><IconDots size={22} stroke={1.7} /></ActionIcon>
        </Menu.Target>
        <Menu.Dropdown>
          <Menu.Item component={Link} to="/care" leftSection={<IconPlus size={18} stroke={1.65} />}>New conversation</Menu.Item>
          {report && <Menu.Item onClick={() => openConfirmation('report')} disabled={locked}
            leftSection={<IconPaperclip size={18} stroke={1.65} />}>Remove report</Menu.Item>}
          {import.meta.env.DEV && session.latest_run_id && <Menu.Item component={Link} state={fromApp}
            to={'/dev/runs/' + session.id + '/' + session.latest_run_id} leftSection={<IconListDetails size={18} stroke={1.65} />}>
            Run inspector
          </Menu.Item>}
          <Menu.Divider />
          <Menu.Item mod="danger" disabled={locked} onClick={() => openConfirmation('conversation')}
            leftSection={<IconTrash size={18} stroke={1.65} />}>Delete conversation</Menu.Item>
        </Menu.Dropdown>
      </Menu>}>
    </ScreenHeader>

    {report && <Link className={'item-row press ' + styles.report} state={fromApp}
      to={'/reports/' + session.id + '/' + report.id}>
      <IconFileDescription size={21} stroke={1.7} aria-hidden /> <span>Attached report</span>
      <IconChevronRight size={17} aria-hidden />
    </Link>}

    <div className={styles.thread} ref={thread} role="region" aria-label="Conversation messages" tabIndex={0} onScroll={(event) => {
      const viewport = event.currentTarget;
      viewport.toggleAttribute('data-scrolled', viewport.scrollTop > 0);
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
              {message.sources.length > 0 && <Button variant="subtle" size="sm" className={styles.sources}
                leftSection={<IconListDetails size={17} stroke={1.7} />} onClick={() => setSources({ items: message.sources, opened: true })}>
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
      <ActionIcon component={Link} variant="subtle" to={sessionId ? '/reports/upload?session=' + sessionId : '/reports/upload'} state={fromApp}
        aria-label={report ? 'Replace PDF' : 'Attach PDF'}>
        <IconPaperclip size={22} stroke={1.65} />
      </ActionIcon>
      <Textarea aria-label="Message" placeholder="Ask a question" autosize minRows={1} maxRows={4}
        maxLength={3000} value={input} disabled={missingSession}
        readOnly={streaming} onChange={(event) => setDraft(key, event.target.value)} classNames={{ input: styles.messageInput }} />
      {streaming
        ? <ActionIcon key="stop" type="button" variant="light" aria-label="Stop response" aria-busy={response.stopping} loading={response.stopping}
          onClick={() => void stop()}><IconSquare size={19} stroke={1.9} /></ActionIcon>
        : <ActionIcon key="send" type="submit" variant="filled" aria-label="Send message" disabled={locked || !input.trim()}>
          <IconArrowUp size={22} stroke={1.9} />
        </ActionIcon>}
    </form>

    <Drawer opened={sources.opened} onClose={() => setSources((previous) => ({ ...previous, opened: false }))}
      position="bottom" size="min(47dvh, 24rem)" title="Sources" closeButtonProps={{ 'aria-label': 'Close sources' }}>
      <ul className="item-list">
        {sources.items.map((item) => <li key={item.id}>
          <Disclosure label={keyboardPunctuation(item.section) + (item.page ? ', page ' + item.page : '')}>
            <p className="status">{keyboardPunctuation(item.source)}</p>
            <p className={styles.excerpt}>{keyboardPunctuation(item.text)}</p>
          </Disclosure>
        </li>)}
      </ul>
    </Drawer>
    <ConfirmDialog opened={confirmation.opened} onClose={closeConfirmation}
      title={confirmReport ? 'Remove report?' : 'Delete conversation?'}
      description={confirmReport ? 'Earlier messages keep their sources.' : 'This also deletes its messages and attached report.'}
      action={confirmReport ? 'Remove' : 'Delete'} pending={confirmationPending}
      error={remove.isError || detach.isError ? errorText(remove.error ?? detach.error) : undefined}
      onConfirm={() => { if (session) (confirmReport ? detach : remove).mutate(session.id); }} />
  </section>;
}
