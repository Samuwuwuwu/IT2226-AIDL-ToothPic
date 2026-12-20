import { IconArrowRight, IconCameraOff, IconChevronRight, IconDental, IconMessageCircle2 } from '@tabler/icons-react';
import { Button } from '@mantine/core';
import { Link } from 'react-router';
import { useEffect, useRef, useState } from 'react';
import { fromApp, ScreenHeader } from '../../app/AppShell';
import { useSession, useSessions } from '../../services/sessionQueries';
import { keyboardPunctuation } from '../../styles/copy';
import { HeroAction } from '../../components/HeroAction';
import { ReportArtwork } from '../../components/ReportArtwork';
import { ReportLink } from '../../components/ReportLink';
import { RowLink } from '../../components/Rows';
import { getScreeningStatus, screenPhoto } from '../../services/api';
import type { Screening } from '../../services/api';
import styles from './Home.module.css';

function ScanObject() {
  return <div className={styles.object} aria-hidden="true">
    <div className={styles.lens}>
      <div className={styles.frame}><i /><i /><i /><i /></div>
      <IconDental className={styles.tooth} size={96} stroke={1.25} />
    </div>
  </div>;
}

export function Home() {
  const { data: sessions } = useSessions();
  const recent = sessions?.[0];
  const { data: detail } = useSession(recent?.id);
  const report = detail?.report;
  return <div className={'page ' + styles.home}>
    <header className={styles.brandRow}>
      <h1><span className={styles.mark} aria-hidden="true"><IconDental size={20} stroke={1.7} /></span>ToothPic</h1>
    </header>

    <div className={styles.composition}>
      <HeroAction className={styles.reportEntry} to="/reports/upload" state={fromApp}
        illustration={<ReportArtwork placement="home" />}
        rightSection={<IconArrowRight size={19} stroke={1.7} aria-hidden />}>
        Explain a report
      </HeroAction>
      <Button component={Link} to="/care" state={fromApp} variant="default" size="lg" fullWidth
        classNames={{ label: styles.questionLabel }}
        leftSection={<IconMessageCircle2 size={25} stroke={1.65} aria-hidden />}
        rightSection={<IconChevronRight size={19} stroke={1.65} aria-hidden />}>
        Ask a question
      </Button>
    </div>

    {detail && recent && (report || detail.messages.length > 0) && <section className={styles.recent}>
      <h2>Recent</h2>
      {report ? <ReportLink sessionId={recent.id} reportId={report.id} state={fromApp} /> :
        <RowLink icon={IconMessageCircle2} to={'/care/' + recent.id} state={fromApp}>
          {keyboardPunctuation(recent.title)}
        </RowLink>}
    </section>}
  </div>;
}

export function Scan() {
  const [available, setAvailable] = useState<boolean | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState('');
  const [result, setResult] = useState<Screening | null>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const mounted = useRef(false);
  useEffect(() => {
    mounted.current = true;
    const controller = new AbortController();
    getScreeningStatus(controller.signal).then((s) => setAvailable(s.available))
      .catch(() => { if (!controller.signal.aborted) setAvailable(false); });
    return () => { mounted.current = false; controller.abort(); };
  }, []);
  useEffect(() => {
    if (!file) { setPreview(''); return; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  async function screen() {
    if (!file) return;
    setLoading(true);
    setResult(null);
    setError('');
    try {
      const response = await screenPhoto(file);
      if (mounted.current) setResult(response);
    } catch (e) {
      if (mounted.current) setError(e instanceof Error ? e.message : 'Screening failed.');
    } finally {
      if (mounted.current) setLoading(false);
    }
  }
  return <div className={'page reading-page ' + styles.scanPage}>
    <ScreenHeader title="Scan" back="/" />
    {available === false && <div className={styles.scanStatus}>
      <div className={styles.scanDisplay}><ScanObject /></div>
      <h2><IconCameraOff size={21} stroke={1.65} aria-hidden /> Photo screening unavailable</h2>
    </div>}
    {available === null && <p role="status">Checking screening availability...</p>}
    {available && <section className={styles.screening}>
      <label>Choose an oral photo
        <input type="file" accept="image/jpeg,image/png,image/webp" disabled={loading}
          onChange={(e) => { setFile(e.target.files?.[0] || null); setResult(null); setError(''); }} />
      </label>
      {preview && <div className={styles.preview}>
        <img src={preview} alt="Selected oral photo" />
        {result?.findings.map((finding, i) => {
          const [x1, y1, x2, y2] = finding.box;
          return <span key={i} className={styles.box} aria-hidden="true" style={{
            left: x1 * 100 + '%', top: y1 * 100 + '%',
            width: (x2 - x1) * 100 + '%', height: (y2 - y1) * 100 + '%',
          }} />;
        })}
      </div>}
      <Button disabled={!file} loading={loading} onClick={screen}>Screen photo</Button>
      {error && <p role="alert">{error}</p>}
      {result && <div role="status">
        <h2>Screening findings</h2>
        {result.findings.length ? <ul>{result.findings.map((f, i) =>
          <li key={i}>{f.class_name.replaceAll('_', ' ')} - model score {Math.round(f.confidence * 100)}%</li>
        )}</ul> : <p>No findings were proposed. This does not establish oral health.</p>}
        <p>These suggestions require assessment by a dental professional.</p>
      </div>}
    </section>}
  </div>;
}
