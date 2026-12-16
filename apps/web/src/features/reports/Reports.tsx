import { useEffect, useRef, useState } from 'react';
import { ActionIcon, Button, FileButton, Modal } from '@mantine/core';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { IconChevronRight, IconFileDescription, IconMessageCircle, IconTrash, IconUpload } from '@tabler/icons-react';
import { motion, useReducedMotion } from 'motion/react';
import { Link, useLocation, useNavigate, useParams, useSearchParams } from 'react-router';
import { fromApp, ScreenHeader, useBack } from '../../app/AppShell';
import * as api from '../../services/api';
import { createConversation, errorText, sessionKey, sessionsKey, useSession } from '../care/queries';
import { useCareWorkspace } from '../care/useWorkspace';
import { keyboardPunctuation } from '../../styles/copy';
import { objectTransition } from '../../styles/motion';
import styles from './Reports.module.css';

export function ReportUpload() {
  const [params] = useSearchParams();
  const location = useLocation();
  const [error, setError] = useState('');
  const resetFile = useRef<() => void>(null);
  const mounted = useRef(false);
  const query = useQueryClient();
  const navigate = useNavigate();
  const reduce = useReducedMotion();
  const { response } = useCareWorkspace();
  const id = params.get('session') ?? undefined;
  const existing = useSession(id);
  const [created, setCreated] = useState<api.Session>();
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);
  const upload = useMutation({
    mutationFn: async (file: File) => {
      const current = existing.data ?? created ?? await createConversation(query);
      setCreated(current);
      const report = await api.uploadReport(current.id, file);
      query.setQueryData<api.Session>(sessionKey(current.id), (previous) => ({ ...(previous ?? current), report }));
      void query.invalidateQueries({ queryKey: sessionsKey });
      return { id: current.id, report };
    },
    onSuccess: ({ id: sessionId, report }) => {
      if (mounted.current) void navigate('/reports/' + sessionId + '/' + report.id, { replace: true, state: location.state });
    },
  });
  const replacing = Boolean(existing.data?.report);

  return <section className="page reading-page">
    <ScreenHeader title={replacing ? 'Replace report' : 'Upload report'} back={id ? '/care/' + id : '/'} />
    <div className={styles.upload}>
      <motion.div className={styles.paper} layoutId={reduce ? undefined : 'report-upload'}
        transition={objectTransition} aria-hidden><IconFileDescription size={70} stroke={1.25} /></motion.div>
      <FileButton resetRef={resetFile} accept="application/pdf,.pdf" onChange={(file) => {
        if (!file) return;
        resetFile.current?.();
        upload.reset();
        setError('');
        if (file.type !== 'application/pdf' && !file.name.toLowerCase().endsWith('.pdf')) setError('Choose a PDF.');
        else if (file.size > 5 * 1024 * 1024) setError('Choose a PDF under 5 MB.');
        else upload.mutate(file);
      }}>
        {(props) => <Button {...props} loading={upload.isPending} className="press"
          disabled={Boolean(response) || Boolean(id && !existing.data)} leftSection={<IconUpload size={19} stroke={1.7} />}>
          Choose PDF
        </Button>}
      </FileButton>
      {upload.isPending && <p className="status" role="status">Reading report...</p>}
      {response && <p className="status" role="status">Wait for the response to finish.</p>}
      {id && existing.isPending && <p className="status" role="status">Loading conversation...</p>}
      {(error || upload.isError || existing.isError) &&
        <p className="status error" role="alert">{error || errorText(upload.error ?? existing.error)}</p>}
      {existing.isError && <Button variant="light" onClick={() => void existing.refetch()}>Retry</Button>}
    </div>
  </section>;
}

export function ReportDetail() {
  const { sessionId, reportId } = useParams();
  const query = useQueryClient();
  const navigate = useNavigate();
  const { response, setDraft } = useCareWorkspace();
  const [confirm, setConfirm] = useState(false);
  const session = useSession(sessionId);
  const report = session.data?.report;
  const reduce = useReducedMotion();
  const goBack = useBack('/records?kind=reports');
  const remove = useMutation({
    mutationFn: api.removeReport,
    onSuccess: (_, id) => {
      query.setQueryData<api.Session>(sessionKey(id), (previous) => previous && { ...previous, report: null });
      void query.invalidateQueries({ queryKey: sessionsKey });
      goBack();
    },
  });
  const present = report && report.id === reportId;
  const carePath = '/care/' + sessionId;

  return <section className={'page reading-page ' + styles.detail}>
    <ScreenHeader title="Dental report" back="/records?kind=reports"
      right={present && <ActionIcon className="icon-button press" aria-label="Remove report"
        disabled={Boolean(response)} onClick={() => setConfirm(true)}><IconTrash size={22} stroke={1.65} /></ActionIcon>} />
    {session.isPending ? <p className="empty status" role="status">Loading report...</p>
      : session.isError ? <div className="empty">
        <p className="status error" role="alert">{errorText(session.error)}</p>
        <Button variant="light" onClick={() => void session.refetch()}>Retry</Button>
      </div>
      : !present ? <p className="empty status">Report unavailable.</p>
      : <>
        <motion.div className={styles.documentStage} layoutId={reduce ? undefined : 'report-' + report.id} transition={objectTransition}>
          <div className={styles.paper}><IconFileDescription size={78} stroke={1.25} aria-hidden /></div>
        </motion.div>
        <div className={styles.findings}>
          <div className={styles.findingsHeader}>
            <h2>Findings</h2>
            <Button component={Link} to={carePath} state={fromApp} variant="light" size="sm" className="press"
              leftSection={<IconMessageCircle size={18} stroke={1.7} />}>Open conversation</Button>
          </div>
          {report.findings.length === 0 && <p className="status">No findings extracted.</p>}
          <ul>{report.findings.map((finding, index) => <li key={index}>
            <div>
              <p>{keyboardPunctuation(finding.text)}</p>
              <span className="status">Page {finding.page}</span>
            </div>
            <ActionIcon aria-label={'Explain finding ' + (index + 1)} title="Explain finding"
              className="icon-button press" disabled={Boolean(response)} onClick={() => {
                setDraft(sessionId!, keyboardPunctuation('Explain this finding from my attached report (page ' +
                  finding.page + ', ' + finding.section + '): "' + finding.text + '"'));
                void navigate(carePath, { state: fromApp });
              }}>
              <IconChevronRight size={21} stroke={1.65} />
            </ActionIcon>
          </li>)}</ul>
        </div>
      </>}
    <Modal opened={confirm} onClose={() => !remove.isPending && setConfirm(false)} title="Remove report?"
      closeButtonProps={{ 'aria-label': 'Close confirmation' }}>
      <p className="status">Earlier messages keep their sources.</p>
      {remove.isError && <p role="alert" className="status error">{errorText(remove.error)}</p>}
      <div className={styles.confirmActions}>
        <Button variant="default" onClick={() => setConfirm(false)} disabled={remove.isPending}>Cancel</Button>
        <Button color="red.8" loading={remove.isPending} onClick={() => sessionId && remove.mutate(sessionId)}>Remove</Button>
      </div>
    </Modal>
  </section>;
}
