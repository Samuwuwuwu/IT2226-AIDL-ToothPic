import { ActionIcon, Button, CloseButton, SegmentedControl, TextInput } from '@mantine/core';
import { useQueries } from '@tanstack/react-query';
import { IconChevronRight, IconFileDescription, IconMessageCircle, IconPlus, IconSearch, IconSortAscending, IconSortDescending } from '@tabler/icons-react';
import { useRef } from 'react';
import { Link, useSearchParams } from 'react-router';
import { fromApp, ScreenHeader } from '../../app/AppShell';
import { EmptyStateIcon } from '../../app/EmptyStateIcon';
import { errorText, sessionQuery, useSessions } from '../care/queries';
import { keyboardPunctuation } from '../../styles/copy';
import styles from './Records.module.css';
import themeStyles from '../../app/Theme.module.css';

export function Records() {
  const sessions = useSessions();
  const [params, setParams] = useSearchParams();
  const kind = params.get('kind');
  const reports = kind === 'reports';
  const all = !reports && kind !== 'conversations';
  const oldest = params.get('sort') === 'oldest';
  const search = params.get('q') ?? '';
  const searchInput = useRef<HTMLInputElement>(null);
  const sorted = [...(sessions.data ?? [])].sort((first, second) => {
    const order = (second.updated_at ?? '').localeCompare(first.updated_at ?? '');
    return oldest ? -order : order;
  });
  const details = useQueries({ queries: reports || all ? sorted.map(({ id }) => sessionQuery(id)) : [] });
  const reportRecords = details.flatMap(({ data }) => data?.report ? [{ session: data, report: data.report }] : []);
  const loading = sessions.isPending || details.some((item) => item.isPending);
  const reportErrors = details.filter((item) => item.isError);
  const needle = search.trim().toLocaleLowerCase();
  const emptySessions = new Set(details.flatMap(({ data }) => data && !data.messages.length ? [data.id] : []));
  const conversations = sorted.filter(({ id, title }) => title.toLocaleLowerCase().includes(needle) &&
    (!all || !emptySessions.has(id)));
  const filteredReports = reportRecords.filter(({ session, report }) =>
    [session.title, 'Dental report', ...report.findings.map(({ text }) => text)].some((text) => text.toLocaleLowerCase().includes(needle)));
  const count = (reports || all ? filteredReports.length : 0) + (!reports ? conversations.length : 0);
  const label = all ? 'record' : reports ? 'report' : 'conversation';

  function update(name: string, value: string) {
    setParams((current) => {
      const next = new URLSearchParams(current);
      if (value) next.set(name, value);
      else next.delete(name);
      return next;
    }, { replace: true, preventScrollReset: true });
  }

  return <section className={'page ' + styles.records}>
    <ScreenHeader title="Records" right={<ActionIcon component={Link} variant="subtle"
      to={reports || all ? '/reports/upload' : '/care'} state={fromApp}
      aria-label={reports || all ? 'Upload report' : 'New conversation'}>
      <IconPlus size={23} stroke={1.75} />
    </ActionIcon>} />
    <SegmentedControl aria-label="Record category" value={all ? 'all' : reports ? 'reports' : 'conversations'}
      onChange={(value) => update('kind', value === 'all' ? '' : value)}
      data={[{ label: 'All', value: 'all' }, { label: 'Reports', value: 'reports' }, { label: 'Chats', value: 'conversations' }]} />
    <div className={styles.toolbar}>
      <TextInput ref={searchInput} type="search" aria-label="Search records" classNames={{ input: styles.search }}
        leftSection={<IconSearch size={18} stroke={1.65} aria-hidden />}
        rightSectionWidth="var(--touch-size)"
        rightSection={search && <CloseButton aria-label="Clear search" onClick={() => {
          update('q', '');
          searchInput.current?.focus();
        }} />}
        onKeyDown={(event) => {
          if (event.key === 'Escape' && search) {
            event.preventDefault();
            update('q', '');
          }
        }}
        placeholder={all ? 'Search records' : reports ? 'Search reports' : 'Search conversations'} value={search}
        onChange={(event) => update('q', event.currentTarget.value)} />
      <ActionIcon variant="subtle" aria-label={oldest ? 'Sort newest first' : 'Sort oldest first'}
        title={oldest ? 'Oldest first' : 'Newest first'} onClick={() => update('sort', oldest ? '' : 'oldest')}>
        {oldest ? <IconSortAscending size={21} stroke={1.7} /> : <IconSortDescending size={21} stroke={1.7} />}
      </ActionIcon>
    </div>
    <p className={'status ' + styles.count} role="status">
      {loading ? 'Loading records...' : count > 0 ? count + ' ' + label + (count === 1 ? '' : 's') : ''}
    </p>
    {sessions.isError && <div className="empty">
      <p role="alert" className="status error">{errorText(sessions.error)}</p>
      <Button variant="light" onClick={() => void sessions.refetch()}>Retry</Button>
    </div>}
    {reportErrors.length > 0 && <div className={styles.loadError}>
      <p className="status error" role="alert">Some reports could not load.</p>
      <Button variant="light" size="sm" onClick={() => reportErrors.forEach((item) => void item.refetch())}>Retry</Button>
    </div>}
    {!loading && !sessions.isError && reportErrors.length === 0 && count === 0 &&
      <div className="empty"><EmptyStateIcon kind={needle ? 'search' : reports ? 'reports' : all ? 'records' : 'chats'} />
        <h2>{needle ? 'No matching records' : 'No ' + label + 's'}</h2>
        {!needle && (all || reports) && <Button component={Link} to="/reports/upload" state={fromApp}>Upload report</Button>}
      </div>}
    {!loading && (reports || all) && filteredReports.length > 0 && <section aria-label="Reports">
      {all && <h2 className={styles.groupHeading}>Reports</h2>}
      <ul className={all ? "item-list" : styles.grid}>
        {filteredReports.map(({ session, report }) => {
          const finding = report.findings.find(({ section }) => section === 'Findings');
          return <li key={report.id}>
            <Link className={all ? 'item-row' : styles.report + ' ' + themeStyles.raised} to={'/reports/' + session.id + '/' + report.id} state={fromApp}>
              {all ? <IconFileDescription size={21} stroke={1.65} aria-hidden /> :
                <span className={styles.reportPreview}>
                  <IconFileDescription className="feature-icon report-icon" size={38} stroke={1.45} aria-hidden />
                </span>}
              <span className={styles.reportLabel}>
                Dental report
                {finding && <span>{keyboardPunctuation(finding.text)}</span>}
              </span>
              {all && <IconChevronRight size={17} stroke={1.7} aria-hidden />}
            </Link>
          </li>;
        })}
      </ul>
    </section>}
    {!loading && !reports && conversations.length > 0 && <section aria-label="Conversations">
      {all && <h2 className={styles.groupHeading}>Chats</h2>}
      <ul className="item-list">
        {conversations.map(({ id, title }) => <li key={id}>
          <Link className="item-row" to={'/care/' + id} state={fromApp}>
            <IconMessageCircle size={21} stroke={1.65} aria-hidden /><span>{keyboardPunctuation(title)}</span>
            <IconChevronRight size={17} stroke={1.7} aria-hidden />
          </Link>
        </li>)}
      </ul>
    </section>}
  </section>;
}
