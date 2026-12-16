import { Fragment } from 'react';
import { IconArchive, IconArchiveFilled, IconCamera, IconCompass, IconCompassFilled, IconHome, IconHomeFilled, IconUser, IconUserFilled } from '@tabler/icons-react';
import { Link, NavLink } from 'react-router';
import styles from './BottomNavigation.module.css';
import themeStyles from './Theme.module.css';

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
        {path === '/records' && <>
          <span className={styles.cameraSlot} aria-hidden="true" />
          <Link to="/scan" state={cameraState} className={styles.camera}>
            <span className={styles.cameraFace + ' ' + themeStyles.accentFace}><IconCamera aria-hidden size={25} stroke={1.8} /></span>
            <span>Camera</span>
          </Link>
        </>}
        <NavLink className={styles.destination} to={path} end>
          <span className={styles.destinationLabel}>
            <span className={styles.destinationIcons + ' icon-dimensional'} aria-hidden="true">
              <Icon size="var(--navigation-icon-size)" stroke={1.75} /><ActiveIcon className="icon-filled" size="var(--navigation-icon-size)" stroke={1.75} />
            </span>
            <span>{label}</span>
          </span>
        </NavLink>
      </Fragment>)}
    </div>
  </nav>;
}
