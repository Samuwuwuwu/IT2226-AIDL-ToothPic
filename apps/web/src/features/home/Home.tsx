import { IconArrowRight, IconCameraOff, IconChevronRight, IconDental, IconMessageCircle2 } from '@tabler/icons-react';
import { Button } from '@mantine/core';
import { Link } from 'react-router';
import { fromApp, ScreenHeader } from '../../app/AppShell';
import { useSession, useSessions } from '../../services/sessionQueries';
import { keyboardPunctuation } from '../../styles/copy';
import { HeroAction } from '../../components/HeroAction';
import { ReportArtwork } from '../../components/ReportArtwork';
import { ReportLink } from '../../components/ReportLink';
import { RowLink } from '../../components/Rows';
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
  return <div className={'page reading-page ' + styles.scanPage}>
    <ScreenHeader title="Scan" back="/" />
    <div className={styles.scanStatus}>
      <div className={styles.scanDisplay}><ScanObject /></div>
      <h2><IconCameraOff size={21} stroke={1.65} aria-hidden /> Photo screening unavailable</h2>
    </div>
  </div>;
}
