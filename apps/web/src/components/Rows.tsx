import { IconChevronDown, IconChevronRight } from '@tabler/icons-react';
import type { Icon } from '@tabler/icons-react';
import type { ReactNode } from 'react';
import { Link } from 'react-router';
import type { LinkProps } from 'react-router';
import styles from './Rows.module.css';

export function RowList({ children, className, ordered = false }: {
  children: ReactNode; className?: string; ordered?: boolean;
}) {
  const List = ordered ? 'ol' : 'ul';
  return <List className={className ? styles.list + ' ' + className : styles.list}>{children}</List>;
}

type RowLinkProps = Pick<LinkProps, 'to' | 'state' | 'onClick' | 'className'> & {
  icon: Icon;
  children: ReactNode;
  description?: string;
};

export function RowLink({ icon: Leading, children, description, className, ...link }: RowLinkProps) {
  return <Link {...link} className={[styles.row, styles.link, className].filter(Boolean).join(' ')}>
    <Leading className={styles.leading} stroke={1.65} aria-hidden />
    <span>{children}{description && <span className={styles.description}>{description}</span>}</span>
    <IconChevronRight className={styles.trailing} stroke={1.65} aria-hidden />
  </Link>;
}

export function Disclosure({ label, children }: { label: string; children: ReactNode }) {
  return <details className={styles.disclosure}>
    <summary className={styles.row + ' ' + styles.trigger}>
      <span>{label}</span>
      <IconChevronDown className={styles.trailing} stroke={1.65} aria-hidden />
    </summary>
    <div className={styles.content}>{children}</div>
  </details>;
}
