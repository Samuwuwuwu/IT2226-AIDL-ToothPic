import { ActionIcon, Button, SegmentedControl, TextInput } from '@mantine/core';
import { useQueries } from '@tanstack/react-query';
import { IconArchive, IconChevronRight, IconFileDescription, IconMessageCircle, IconPlus, IconSearch, IconSortAscending, IconSortDescending } from '@tabler/icons-react';
import { motion, useReducedMotion } from 'motion/react';
import { useState } from 'react';
import { Link, useSearchParams } from 'react-router';
import { fromApp, ScreenHeader } from '../../app/AppShell';
import { errorText, sessionQuery, useSessions } from '../care/queries';
import { keyboardPunctuation } from '../../styles/copy';
import { objectTransition } from '../../styles/motion';
import styles from './Records.module.css';

export function Records() {
  const sessions = useSessions();
  const [params, setParams] = useSearchParams();
  const reports = params.get('kind') === 'reports';
  const oldest = params.get('sort') === 'oldest';
  const search = params.get('q') ?? '';
  const [showSearch, setShowSearch] = useState(Boolean(search));
  const reduce = useReducedMotion();
  const sorted = [...(sessions.data ?? [])].sort((first, second) => {
    const order = (second.updated_at ?? '').localeCompare(first.updated_at ?? '');
    return oldest ? -order : order;
  });
  const details = useQueries({ queries: reports ? sorted.map(({ id }) => sessionQuery(id)) : [] });
  const reportRecords = details.flatMap(({ data }) => data?.report ? [{ session: data, report: data.report }] : []);
  const reportLoading = details.some((item) => item.isPending);
  const reportErrors = details.filter((item) => item.isError);
  const needle = search.trim().toLocaleLowerCase();
  const conversations = sorted.filter(({ title }) => title.toLocaleLowerCase().includes(needle));
  const filteredReports = reportRecords.filter(({ session, report }) =>
    [session.title, 'Dental report', ...report.findings.map(({ text }) => text)].some((text) => text.toLocaleLowerCase().includes(needle)));
  const count = reports ? filteredReports.length : conversations.length;
  const label = reports ? 'report' : 'conversation';

  function update(name: string, value: string) {
    setParams((current) => {
      const next = new URLSearchParams(current);
      if (value) next.set(name, value);
      else next.delete(name);
      return next;
    }, { replace: true, preventScrollReset: true });
  }

  return <section className={'page ' + styles.records}>
    <ScreenHeader title="Records" right={<ActionIcon component={Link} className="icon-button press"
      to={reports ? '/reports/upload' : '/care'} state={fromApp}
      aria-label={reports ? 'Upload report' : 'New conversation'}>
      <IconPlus size={23} stroke={1.75} />
    </ActionIcon>} />
    <div className={styles.toolbar}>
      <SegmentedControl aria-label="Record category" value={reports ? 'reports' : 'conversations'}
        onChange={(value) => update('kind', value === 'reports' ? value : '')}
        data={[{ label: 'Conversations', value: 'conversations' }, { label: 'Reports', value: 'reports' }]} />
      <ActionIcon className="icon-button press" aria-label="Search records" aria-expanded={showSearch}
        onClick={() => { if (showSearch) update('q', ''); setShowSearch(!showSearch); }}>
        <IconSearch size={21} stroke={1.7} />
      </ActionIcon>
      <ActionIcon className="icon-button press" aria-label={oldest ? 'Sort newest first' : 'Sort oldest first'}
        title={oldest ? 'Oldest first' : 'Newest first'} onClick={() => update('sort', oldest ? '' : 'oldest')}>
        {oldest ? <IconSortAscending size={21} stroke={1.7} /> : <IconSortDescending size={21} stroke={1.7} />}
      </ActionIcon>
    </div>
    {showSearch && <TextInput className={styles.search} autoFocus type="search" aria-label="Search records"
      placeholder={reports ? 'Search reports' : 'Search conversations'} value={search}
      onChange={(event) => update('q', event.currentTarget.value)} />}

    {(sessions.isPending || reportLoading) && <p className={'status ' + styles.count} role="status">Loading records...</p>}
    {sessions.isError && <div className="empty">
      <p role="alert" className="status error">{errorText(sessions.error)}</p>
      <Button variant="light" onClick={() => void sessions.refetch()}>Retry</Button>
    </div>}
    {reportErrors.length > 0 && <div className={styles.loadError}>
      <p className="status error" role="alert">Some reports could not load.</p>
      <Button variant="light" size="compact-md" onClick={() => reportErrors.forEach((item) => void item.refetch())}>Retry</Button>
    </div>}
    {!sessions.isPending && !sessions.isError && !reportLoading && reportErrors.length === 0 &&
      (count > 0 ? <p className={'status ' + styles.count} aria-live="polite">{count} {label}{count === 1 ? '' : 's'}</p>
      : <div className="empty"><IconArchive size={43} stroke={1.35} aria-hidden />
        <h2>{needle ? 'No matching records' : 'No ' + label + 's'}</h2>
      </div>)}

    {reports ? <ul className={styles.grid}>
      {filteredReports.map(({ session, report }) => <motion.li key={report.id} layout={reduce ? false : 'position'} transition={objectTransition}>
        <Link className={styles.report + ' press'} to={'/reports/' + session.id + '/' + report.id} state={fromApp}>
          <motion.span className={styles.reportPreview} layoutId={reduce ? undefined : 'report-' + report.id} transition={objectTransition}>
            <IconFileDescription size={44} stroke={1.35} aria-hidden />
          </motion.span>
          <span>{keyboardPunctuation(report.findings.find(({ section }) => section === 'Findings')?.text ?? 'Dental report')}</span>
        </Link>
      </motion.li>)}
    </ul> : <ul className={styles.list}>
      {conversations.map(({ id, title }) => <motion.li key={id} layout={reduce ? false : 'position'} transition={objectTransition}>
        <Link to={'/care/' + id} state={fromApp}>
          <IconMessageCircle size={21} stroke={1.65} aria-hidden /><span>{title}</span>
          <IconChevronRight size={17} stroke={1.7} aria-hidden />
        </Link>
      </motion.li>)}
    </ul>}
  </section>;
}
