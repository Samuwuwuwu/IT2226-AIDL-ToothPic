import { ActionIcon } from '@mantine/core';
import { IconArchive, IconArrowRight, IconCameraOff, IconChevronRight, IconDental, IconFileDescription, IconMessageCircle2, IconScan } from '@tabler/icons-react';
import { motion, useReducedMotion } from 'motion/react';
import { Link } from 'react-router';
import { fromApp, ScreenHeader } from '../../app/AppShell';
import { useSessions } from '../care/queries';
import { objectTransition } from '../../styles/motion';
import styles from './Home.module.css';

function ScanObject({ showLabel = true }: { showLabel?: boolean }) {
  const reducedMotion = useReducedMotion();
  return <motion.div className={styles.object} layoutId={reducedMotion ? undefined : 'scan-frame'}
    transition={objectTransition} aria-hidden="true">
    <div className={styles.lens}>
      <div className={styles.frame}><i /><i /><i /><i /></div>
      <div className={styles.tooth}><IconDental size={96} stroke={1.25} /></div>
    </div>
    {showLabel && <span className={styles.scanLabel}><IconScan size={20} stroke={1.7} /> Scan <IconArrowRight size={17} stroke={1.8} /></span>}
  </motion.div>;
}

export function Home() {
  const { data: sessions } = useSessions();
  const recent = sessions?.[0];
  return <div className={'page ' + styles.home}>
    <header className={styles.brandRow}>
      <h1><span className={styles.mark}><IconDental size={20} stroke={1.7} /></span>ToothPic</h1>
      <ActionIcon component={Link} to="/records" aria-label="Open records" className={styles.utility + ' icon-button press'}>
        <IconArchive size={21} stroke={1.65} />
      </ActionIcon>
    </header>

    <div className={styles.composition}>
      <div className={styles.stage}>
        <Link to="/scan" className={styles.scanEntry + ' press'} aria-label="Scan">
          <ScanObject />
        </Link>
      </div>
      <section className={styles.tiles} aria-label="Care actions">
        <Link to="/care" className={styles.tile + ' press'}>
          <IconMessageCircle2 size={35} stroke={1.55} aria-hidden />
          <span>Ask a question</span><IconChevronRight size={17} stroke={1.7} aria-hidden />
        </Link>
        <Link to="/reports/upload" state={fromApp} className={styles.tile + ' press'}>
          <IconFileDescription size={35} stroke={1.55} aria-hidden />
          <span>Explain a report</span><IconChevronRight size={17} stroke={1.7} aria-hidden />
        </Link>
      </section>
    </div>

    {recent && <section className={styles.recent}>
      <h2>Recent</h2>
      <Link to={'/care/' + recent.id}>
        <IconMessageCircle2 size={20} stroke={1.65} aria-hidden />
        <span>{recent.title}</span><IconArrowRight size={17} stroke={1.7} aria-hidden />
      </Link>
    </section>}
  </div>;
}

export function Scan() {
  return <div className={'page reading-page ' + styles.scanPage}>
    <ScreenHeader title="Scan" />
    <div className={styles.scanStatus}>
      <div className={styles.scanDisplay}><ScanObject showLabel={false} /></div>
      <h2><IconCameraOff size={21} stroke={1.65} aria-hidden /> Photo screening unavailable</h2>
    </div>
  </div>;
}
