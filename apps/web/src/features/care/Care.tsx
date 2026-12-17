import { useLayoutEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion, useIsPresent, useReducedMotion } from 'motion/react';
import { ActionIcon, Button, Drawer, Menu, Textarea, VisuallyHidden } from '@mantine/core';
import { useClipboard } from '@mantine/hooks';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { IconArchive, IconArrowDown, IconArrowUp, IconCheck, IconCopy, IconDots, IconFileDescription, IconListDetails, IconPaperclip, IconPlus, IconSquare, IconTrash } from '@tabler/icons-react';
import { Link, useNavigate, useParams } from 'react-router';
import ReactMarkdown from 'react-markdown';
import type { Components } from 'react-markdown';
import { fromApp, ScreenHeader } from '../../app/AppShell';
import { ConfirmDialog } from '../../components/ConfirmDialog';
import { EmptyState } from '../../components/EmptyState';
import { Disclosure, RowLink, RowList } from '../../components/Rows';
import { keyboardPunctuation } from '../../styles/copy';
import type { Evidence, Message } from '../../services/api';
import * as api from '../../services/api';
import { errorText, sessionKey, sessionsKey, useSession } from '../../services/sessionQueries';
import { useCareWorkspace } from './useWorkspace';
import { useThreadNavigation } from './useThreadNavigation';
import { TurnRail } from './TurnRail';
import styles from './Care.module.css';

const answerHeadings: Components = { h1: 'h2', h2: 'h2', h3: 'h2', h4: 'h3', h5: 'h4', h6: 'h5' };

const emptyMessages: Message[] = [];
const starterQuestions = ['What should I expect at a dental check-up?', 'How do I clean between my teeth?'];

function Answer({ text }: { text: string }) {
  return <div className={styles.answer}>
    <ReactMarkdown components={answerHeadings} skipHtml disallowedElements={['img', 'a']} unwrapDisallowed>{keyboardPunctuation(text)}</ReactMarkdown>
  </div>;
}

function CopyAnswer({ text }: { text: string }) {
  const clipboard = useClipboard({ timeout: 1800 });
  return <>
    <ActionIcon variant="subtle" size="var(--compact-control-size)" aria-label="Copy response" title="Copy response"
      onClick={() => clipboard.copy(keyboardPunctuation(text))}>
      {clipboard.copied ? <IconCheck size="1rem" aria-hidden /> : <IconCopy size="1rem" aria-hidden />}
    </ActionIcon>
    <VisuallyHidden role="status">{clipboard.copied ? 'Response copied.' : clipboard.error ? 'Could not copy response.' : ''}</VisuallyHidden>
  </>;
}

export default function Care() {
  const present = useIsPresent();
  const reducedMotion = useReducedMotion();
  const { sessionId } = useParams();
  const key = sessionId ?? 'new';
  const query = useQueryClient();
  const navigate = useNavigate();
  const sessionQuery = useSession(sessionId);
  const session = sessionQuery.data;
  const report = session?.report;
  const { drafts, setDraft, notices, response, send, stop, threadPositions } = useCareWorkspace();
  const composerInput = useRef<HTMLTextAreaElement>(null);
  const screen = useRef<HTMLElement>(null);
  const composerBar = useRef<HTMLDivElement>(null);
  const options = useRef<HTMLButtonElement>(null);
  const input = drafts[key] ?? '';
  const notice = notices[key];
  const streaming = response !== null && response.sessionId === sessionId;
  const draft = streaming ? response.draft.replace(/\[\[[^\]]*(?:\]\]|$)/g, '') : '';
  const liveStatus = streaming ? response.status : '';
  const missingSession = Boolean(sessionId && !session);
  const messages = session?.messages ?? emptyMessages;
  const turns = useMemo(() => messages.filter((message) => message.role === 'user'), [messages]);
  const { thread, transcript, rail, trackScroll, scrollToTurn, scrollToLatest } = useThreadNavigation(
    key, !missingSession, messages, draft, liveStatus, threadPositions,
  );
  const [sources, setSources] = useState({ items: [] as Evidence[], opened: false });
  const [confirmation, setConfirmation] = useState<{ kind: 'conversation' | 'report'; opened: boolean }>({
    kind: 'conversation', opened: false,
  });
  useLayoutEffect(() => {
    setSources((previous) => previous.opened ? { ...previous, opened: false } : previous);
    setConfirmation((previous) => previous.opened ? { ...previous, opened: false } : previous);
  }, [key]);
  useLayoutEffect(() => {
    const element = screen.current;
    const bar = composerBar.current;
    if (!element || !bar) return;
    const reserveSpace = () => element.style.setProperty('--composer-clearance', bar.offsetHeight + 'px');
    reserveSpace();
    const observer = new ResizeObserver(reserveSpace);
    observer.observe(bar);
    return () => observer.disconnect();
  }, []);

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

  function submit() {
    if (locked || !input.trim()) return;
    scrollToLatest();
    if (window.matchMedia('(pointer: fine)').matches) composerInput.current?.focus({ preventScroll: true });
    void send(session, input);
  }

  const empty = !missingSession && !sessionQuery.isError && !streaming && messages.length === 0;

  return <section ref={screen} className={styles.care}>
    <div className={styles.top}>
      <div className={styles.column}>
        <ScreenHeader title="Ask ToothPic" back="/records?kind=conversations" right={
          <Menu position="bottom-end" width="14rem">
            <Menu.Target>
              <ActionIcon ref={options} variant="subtle" aria-label="Conversation options"><IconDots size={22} stroke={1.7} /></ActionIcon>
            </Menu.Target>
            <Menu.Dropdown>
              <Menu.Item component={Link} to="/records?kind=conversations"
                leftSection={<IconArchive size={18} stroke={1.65} />}>Conversation history</Menu.Item>
              {session && <Menu.Item component={Link} to="/care" state={fromApp}
                leftSection={<IconPlus size={18} stroke={1.65} />}>New conversation</Menu.Item>}
              {report && <Menu.Item onClick={() => openConfirmation('report')} disabled={locked}
                leftSection={<IconPaperclip size={18} stroke={1.65} />}>Remove report</Menu.Item>}
              {import.meta.env.DEV && session?.latest_run_id && <Menu.Item component={Link} state={fromApp}
                to={'/dev/runs/' + session.id + '/' + session.latest_run_id}
                leftSection={<IconListDetails size={18} stroke={1.65} />}>Run inspector</Menu.Item>}
              {session && <>
                <Menu.Divider />
                <Menu.Item mod="danger" disabled={locked} onClick={() => openConfirmation('conversation')}
                  leftSection={<IconTrash size={18} stroke={1.65} />}>Delete conversation</Menu.Item>
              </>}
            </Menu.Dropdown>
          </Menu>
        } />
        {report && <RowLink className={styles.report} icon={IconFileDescription} state={fromApp}
          to={'/reports/' + session.id + '/' + report.id}>Attached report</RowLink>}
      </div>
    </div>

    <div className={styles.threadArea}>
      <div className={styles.thread} ref={thread} role="region" aria-label="Conversation messages" tabIndex={0}
        onScroll={trackScroll}>
        <div className={styles.column + ' ' + styles.threadColumn}>
          {sessionId && sessionQuery.isPending && <EmptyState announcement="status" message="Loading conversation..." />}
          {sessionId && sessionQuery.isError && !session && <EmptyState announcement="alert" message={errorText(sessionQuery.error)}
            action={<Button variant="light" onClick={() => void sessionQuery.refetch()}>Retry</Button>} />}
          {empty && <EmptyState className={styles.emptyThread} kind="chats" title="How can we help?"
            action={!report && !input && <div className={styles.starters}>
              {starterQuestions.map((question) => <Button key={question} variant="light" onClick={() => {
                setDraft(key, question);
                composerInput.current?.focus({ preventScroll: true });
              }}>{question}</Button>)}
            </div>} />}
          <ol ref={transcript} className={styles.messages}>
            {messages.map((message) => <li key={message.run_id + message.role}
              id={message.role === 'user' ? 'care-turn-' + message.run_id : undefined}
              data-turn={message.role === 'user' ? message.run_id : undefined}
              className={message.role === 'user' ? styles.user : styles.assistant}>
              <article aria-label={message.role === 'user' ? 'You' : 'ToothPic'}>
                {message.role === 'user' ? <p>{message.content}</p> : <>
                  <Answer text={message.content} />
                  <div className={styles.replyActions}>
                    <CopyAnswer text={message.content} />
                    {message.sources.length > 0 && <Button variant="subtle" size="compact-sm"
                      leftSection={<IconListDetails size={17} stroke={1.7} />} onClick={() => setSources({ items: message.sources, opened: true })}>
                      Sources ({message.sources.length})
                    </Button>}
                  </div>
                </>}
              </article>
            </li>)}
            {streaming && (draft || liveStatus) && <li className={styles.assistant} aria-label="ToothPic">
              {draft ? <Answer text={draft} /> : <p className={styles.thinking + " status"} role="status">{liveStatus}</p>}
            </li>}
          </ol>
        </div>
      </div>
      <TurnRail turns={turns} current={rail.current} onJump={scrollToTurn} />
      <AnimatePresence initial={false}>
        {rail.behind && <motion.div className={styles.jump} initial={{ opacity: 0, y: reducedMotion ? 0 : 4 }}
          animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: reducedMotion ? 0 : 4 }} transition={{ duration: .14 }}>
          <ActionIcon variant="default" aria-label="Jump to latest" title="Jump to latest"
            onClick={() => scrollToLatest(true)}><IconArrowDown size={19} aria-hidden /></ActionIcon>
        </motion.div>}
      </AnimatePresence>
    </div>

    <div ref={composerBar} className={styles.bottom + ' ' + styles.column}>
      {notice && <p className={'status ' + styles.notice + (notice.error ? ' error' : '')}
        role={notice.error ? 'alert' : 'status'}>{notice.text}</p>}
      <form className={styles.composer} onSubmit={(event) => { event.preventDefault(); submit(); }}>
        <ActionIcon component={Link} variant="subtle"
          to={sessionId ? '/reports/upload?session=' + sessionId : '/reports/upload'} state={fromApp}
          aria-label={report ? 'Replace PDF' : 'Attach PDF'}>
          <IconPaperclip size="var(--mantine-font-size-lg)" stroke={1.65} />
        </ActionIcon>
        <Textarea ref={composerInput} aria-label="Message" placeholder="Ask a question" autosize minRows={1} maxRows={5}
          maxLength={3000} value={input} disabled={missingSession}
          readOnly={streaming} onChange={(event) => setDraft(key, event.target.value)} classNames={{ input: styles.messageInput }}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && !event.shiftKey && !event.altKey && !event.ctrlKey && !event.metaKey &&
              !event.nativeEvent.isComposing && window.matchMedia('(pointer: fine)').matches) {
              event.preventDefault();
              if (!event.repeat) submit();
            }
          }} />
        {streaming
          ? <ActionIcon key="stop" type="button" variant="light"
            aria-label="Stop response" aria-busy={response.stopping} loading={response.stopping}
            onClick={() => void stop()}><IconSquare size={19} stroke={1.9} /></ActionIcon>
          : <ActionIcon key="send" type="submit" variant="filled"
            aria-label="Send message" disabled={locked || !input.trim()}>
            <IconArrowUp size="var(--mantine-font-size-lg)" stroke={1.9} />
          </ActionIcon>}
      </form>
    </div>

    <Drawer opened={sources.opened && present} onClose={() => setSources((previous) => ({ ...previous, opened: false }))}
      position="bottom" size="min(47dvh, 24rem)" title="Sources" closeButtonProps={{ 'aria-label': 'Close sources' }}>
      <RowList>
        {sources.items.map((item) => <li key={item.id}>
          <Disclosure label={keyboardPunctuation(item.section) + (item.page ? ', page ' + item.page : '')}>
            <p className="status">{keyboardPunctuation(item.source)}</p>
            <p className={styles.excerpt}>{keyboardPunctuation(item.text)}</p>
          </Disclosure>
        </li>)}
      </RowList>
    </Drawer>
    <ConfirmDialog opened={confirmation.opened} onClose={closeConfirmation}
      title={confirmReport ? 'Remove report?' : 'Delete conversation?'}
      description={confirmReport ? 'Earlier messages keep their sources.' : 'This also deletes its messages and attached report.'}
      action={confirmReport ? 'Remove' : 'Delete'} pending={confirmationPending}
      error={remove.isError || detach.isError ? errorText(remove.error ?? detach.error) : undefined}
      onConfirm={() => { if (session) (confirmReport ? detach : remove).mutate(session.id); }} />
  </section>;
}
