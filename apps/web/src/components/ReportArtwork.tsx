import { IconFileDescription } from '@tabler/icons-react';
import { motion, useReducedMotion } from 'motion/react';
import { objectTransition } from '../styles/motion';
import styles from './ReportArtwork.module.css';

export function ReportArtwork({ placement, className }: {
  placement: 'home' | 'upload' | 'detail' | 'tile'; className?: string;
}) {
  const reduce = useReducedMotion();
  if (placement === 'tile') {
    return <span className={[styles.preview, className].filter(Boolean).join(' ')} aria-hidden>
      <IconFileDescription className={styles.icon} size={38} stroke={1.45} />
    </span>;
  }
  const detail = placement === 'detail';
  return <motion.span
    className={[styles.paper, detail && styles.small, className].filter(Boolean).join(' ')}
    layoutId={detail || reduce ? undefined : 'report-upload'}
    transition={objectTransition}
    aria-hidden>
    <IconFileDescription className={styles.icon} size={detail ? 55 : placement === 'home' ? 59 : 70}
      stroke={placement === 'upload' ? 1.25 : 1.35} />
  </motion.span>;
}
