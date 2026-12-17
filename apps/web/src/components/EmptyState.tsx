import { IconArchive, IconFileDescription, IconMessageCircle, IconSearch } from '@tabler/icons-react';
import type { ReactNode } from 'react';
import styles from './EmptyState.module.css';

const icons = {
  records: IconArchive,
  reports: IconFileDescription,
  chats: IconMessageCircle,
  search: IconSearch,
};

export function EmptyState({ kind, title, titleAs: Title = 'h2', message, announcement, action, className }: {
  kind?: keyof typeof icons;
  title?: string;
  titleAs?: 'h1' | 'h2';
  message?: string;
  announcement?: 'status' | 'alert';
  action?: ReactNode;
  className?: string;
}) {
  const Icon = kind && icons[kind];
  return <div className={className ? styles.empty + ' ' + className : styles.empty}>
    {Icon && <Icon className={styles.icon} stroke={2} aria-hidden />}
    {title && <Title className={styles.title}>{title}</Title>}
    {message && <p role={announcement} className={announcement === 'alert' ? 'status error' : styles.message}>
      {message}
    </p>}
    {action}
  </div>;
}
