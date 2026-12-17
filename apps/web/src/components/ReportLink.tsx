import { UnstyledButton } from '@mantine/core';
import { IconFileDescription } from '@tabler/icons-react';
import { Link } from 'react-router';
import type { LinkProps } from 'react-router';
import { ReportArtwork } from './ReportArtwork';
import { RowLink } from './Rows';
import styles from './ReportLink.module.css';

export function ReportLink({ sessionId, reportId, state, finding, tile = false }: Pick<LinkProps, 'state'> & {
  sessionId: string; reportId: string; finding?: string; tile?: boolean;
}) {
  const to = '/reports/' + sessionId + '/' + reportId;
  if (!tile) return <RowLink to={to} state={state} icon={IconFileDescription} description={finding}>Dental report</RowLink>;
  return <UnstyledButton component={Link} to={to} state={state} variant="raised" className={styles.tile}>
    <ReportArtwork placement="tile" />
    <span className={styles.label}>
      Dental report
      {finding && <span>{finding}</span>}
    </span>
  </UnstyledButton>;
}
