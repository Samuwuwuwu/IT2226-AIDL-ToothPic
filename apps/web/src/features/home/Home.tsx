import { IconArrowRight, IconCameraOff, IconChevronRight, IconDental, IconFileDescription, IconMessageCircle2 } from '@tabler/icons-react';
import { Button } from '@mantine/core';
import { motion, useReducedMotion } from 'motion/react';
import { Link } from 'react-router';
import { fromApp, ScreenHeader } from '../../app/AppShell';
import { useSession, useSessions } from '../care/queries';
import { keyboardPunctuation } from '../../styles/copy';
import { objectTransition } from '../../styles/motion';
import reportStyles from '../reports/Reports.module.css';
import themeStyles from '../../app/Theme.module.css';
import styles from './Home.module.css';

function ScanObject() {
  return <div className={styles.object} aria-hidden="true">
    <div className={styles.lens}>
      <div className={styles.frame}><i /><i /><i /><i /></div>
      <div className={styles.tooth}><IconDental className="feature-icon scan-icon" size={96} stroke={1.25} /></div>
    </div>
  </div>;
}

export function Home() {
  const { data: sessions } = useSessions();
  const recent = sessions?.[0];
  const { data: detail } = useSession(recent?.id);
  const report = detail?.report;
  const reduce = useReducedMotion();
  return <div className={'page ' + styles.home}>
    <header className={styles.brandRow}>
      <h1><span className={styles.mark} aria-hidden="true"><IconDental size={20} stroke={1.7} /></span>ToothPic</h1>
    </header>

    <div className={styles.composition}>
      <Link className={styles.reportEntry} to="/reports/upload" state={fromApp}>
        <motion.span className={reportStyles.paper} layoutId={reduce ? undefined : 'report-upload'}
          transition={objectTransition} aria-hidden><IconFileDescription className="feature-icon report-icon" size={59} stroke={1.35} /></motion.span>
        <span className={themeStyles.heroFace + ' control-text'}>
          <span className="control-text">Explain a report</span><IconArrowRight size={19} stroke={1.7} aria-hidden />
        </span>
      </Link>
      <Button component={Link} to="/care" state={fromApp} variant="default" size="lg" fullWidth
        classNames={{ label: styles.questionLabel }}
        leftSection={<IconMessageCircle2 size={25} stroke={1.65} aria-hidden />}
        rightSection={<IconChevronRight size={19} stroke={1.65} aria-hidden />}>
        Ask a question
      </Button>
    </div>

    {detail && recent && (report || detail.messages.length > 0) && <section className={styles.recent}>
      <h2>Recent</h2>
      <Link className="item-row" to={report ? '/reports/' + recent.id + '/' + report.id : '/care/' + recent.id} state={fromApp}>
        {report ? <IconFileDescription size={20} stroke={1.65} aria-hidden /> :
          <IconMessageCircle2 size={20} stroke={1.65} aria-hidden />}
        <span>{report ? 'Dental report' : keyboardPunctuation(recent.title)}</span><IconArrowRight size={17} stroke={1.7} aria-hidden />
      </Link>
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
