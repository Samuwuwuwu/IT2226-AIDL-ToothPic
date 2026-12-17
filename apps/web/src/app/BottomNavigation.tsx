import { Fragment } from 'react';
import { ActionIcon } from '@mantine/core';
import { IconArchive, IconArchiveFilled, IconCamera, IconCompass, IconCompassFilled, IconHome, IconHomeFilled, IconUser, IconUserFilled } from '@tabler/icons-react';
import { Link, NavLink } from 'react-router';
import styles from './BottomNavigation.module.css';

const destinations = [
  { path: '/', label: 'Home', icon: IconHome, activeIcon: IconHomeFilled },
  { path: '/explore', label: 'Explore', icon: IconCompass, activeIcon: IconCompassFilled },
  { path: '/records', label: 'Records', icon: IconArchive, activeIcon: IconArchiveFilled },
  { path: '/me', label: 'Me', icon: IconUser, activeIcon: IconUserFilled },
];

export function BottomNavigation({ cameraState, className }: {
  cameraState: { fromApp: boolean };
  className: string;
}) {
  return <nav className={styles.navigation + ' ' + className} aria-label="Main navigation">
    <div className={styles.material} aria-hidden="true" />
    <div className={styles.inner}>
      {destinations.map(({ path, label, icon: Icon, activeIcon: ActiveIcon }) => <Fragment key={path}>
        {path === '/records' && <ActionIcon component={Link} to="/scan" state={cameraState}
          variant="filled" size="var(--camera-size)" className={styles.camera}>
          <IconCamera aria-hidden size={25} stroke={1.8} />
          <span className={styles.cameraLabel}>Camera</span>
        </ActionIcon>}
        <NavLink className={styles.destination} to={path} end>
          <span className={styles.destinationLabel}>
            <span className={styles.destinationIcons} aria-hidden="true">
              <Icon stroke={1.75} /><ActiveIcon stroke={1.75} />
            </span>
            <span>{label}</span>
          </span>
        </NavLink>
      </Fragment>)}
    </div>
  </nav>;
}
