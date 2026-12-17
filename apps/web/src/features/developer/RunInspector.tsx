import { Button, Select } from '@mantine/core';
import { useQuery } from '@tanstack/react-query';
import { useLocation, useNavigate, useParams } from 'react-router';
import { ScreenHeader } from '../../app/AppShell';
import { EmptyState } from '../../components/EmptyState';
import { Disclosure, RowList } from '../../components/Rows';
import * as api from '../../services/api';
import { errorText, useSession } from '../../services/sessionQueries';
import styles from './RunInspector.module.css';

export default function RunInspector() {
  const { runId, sessionId } = useParams();
  const location = useLocation();
  const navigate = useNavigate();
  const session = useSession(sessionId);
  const trace = useQuery({
    queryKey: ['run', runId],
    queryFn: ({ signal }) => api.getRun(runId!, signal),
    refetchInterval: ({ state }) => state.data?.status === 'running' ? 1000 : false,
  });
  const run = trace.data;
  const metrics = run?.metrics;
  const carePath = '/care/' + sessionId;
  const runs = session.data?.messages.filter(({ role }) => role === 'user').reverse() ?? [];

  return <section className={'page reading-page ' + styles.inspector}>
    <ScreenHeader title="Run inspector" back={carePath} />
    {runs.length > 0 && <Select label="Run" value={runId}
      data={runs.map((message) => ({ label: message.content, value: message.run_id }))}
      onChange={(value) => {
        if (value) void navigate('/dev/runs/' + sessionId + '/' + value, { replace: true, state: location.state, preventScrollReset: true });
      }} />}
    {trace.isPending && <EmptyState announcement="status" message="Loading run..." />}
    {trace.isError && <EmptyState announcement="alert" message={errorText(trace.error)}
      action={<Button variant="light" onClick={() => void trace.refetch()}>Retry</Button>} />}
    {run && <>
      <dl className={styles.metrics}>
        <dt>Status</dt><dd>{run.status}</dd>
        {metrics && <>
          <dt>Duration</dt><dd>{metrics.duration_ms.toLocaleString()} ms</dd>
          {metrics.prompt_tokens !== null && <>
            <dt>Tokens{metrics.usage_complete ? '' : ' (partial)'}</dt>
            <dd>{metrics.prompt_tokens} input / {metrics.completion_tokens} output</dd>
          </>}
          {metrics.estimated_cost_usd !== null && <>
            <dt>Estimated cost</dt><dd>{'US$' + metrics.estimated_cost_usd.toFixed(6)} ({metrics.pricing_source})</dd>
          </>}
        </>}
      </dl>
      {run.error && <p className="status error" role="alert">{run.error.message}</p>}
      <RowList ordered className={styles.trace}>{run.events.map((event, index) => <li key={index}>
        <Disclosure label={event.type + (event.payload.name ? ' / ' + event.payload.name : '')}>
          <pre>{JSON.stringify(event.payload, null, 2)}</pre>
        </Disclosure>
      </li>)}</RowList>
    </>}
  </section>;
}
