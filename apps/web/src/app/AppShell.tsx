import { useEffect, useRef } from 'react';
import type { ReactNode } from 'react';
import { ActionIcon } from '@mantine/core';
import { IconArchive, IconArrowLeft, IconHome, IconMessageCircle, IconScan } from '@tabler/icons-react';
import { LayoutGroup, motion, useReducedMotion } from 'motion/react';
import { NavLink, Outlet, ScrollRestoration, useLocation, useMatches, useNavigate } from 'react-router';
import { useWorkspace } from '../features/care/useWorkspace';
import { screenTransition } from '../styles/motion';
import styles from './Shell.module.css';

const destinations = [
  { path: '/', label: 'Home', icon: IconHome },
  { path: '/scan', label: 'Scan', icon: IconScan },
  { path: '/care', label: 'Care', icon: IconMessageCircle },
  { path: '/records', label: 'Records', icon: IconArchive },
];

export function AppShell() {
  const workspace = useWorkspace();
  const location = useLocation();
  const main = useRef<HTMLElement>(null);
  const previousPath = useRef(location.pathname);
  const focused = useMatches().some(({ handle }) => (handle as { focused?: boolean } | undefined)?.focused);
  const reducedMotion = useReducedMotion();
  useEffect(() => {
    if (previousPath.current !== location.pathname) main.current?.focus({ preventScroll: true });
    previousPath.current = location.pathname;
  }, [location.pathname]);

  return <LayoutGroup>
    <a href="#content" className={styles.skip}>Skip to content</a>
    <div className={focused ? styles.focused : styles.shell}>
      <motion.main ref={main} id="content" tabIndex={-1} key={location.pathname}
        initial={reducedMotion ? false : { opacity: 0.72, y: 4 }}
        animate={{ opacity: 1, y: 0 }} transition={screenTransition}>
        <Outlet context={workspace} />
      </motion.main>
    </div>
    {!focused && <nav className={styles.navigation} aria-label="Main navigation">
      <div className={styles.navigationInner}>
        {destinations.map(({ path, label, icon: Icon }) => (
          <NavLink className={styles.destination} key={path} to={path} end={path === '/' || path === '/records'}>
            {({ isActive }) => <><Icon aria-hidden size={24} stroke={isActive ? 2 : 1.65} /><span>{label}</span></>}
          </NavLink>
        ))}
      </div>
    </nav>}
    <ScrollRestoration />
  </LayoutGroup>;
}

export function useBack(fallback: string) {
  const location = useLocation();
  const navigate = useNavigate();
  return () => location.state?.fromApp ? navigate(-1) : navigate(fallback, { replace: true });
}

export const fromApp = { fromApp: true };

export function ScreenHeader({ title, back, left, right }: {
  title: string; back?: string; left?: ReactNode; right?: ReactNode;
}) {
  const goBack = useBack(back ?? '/');
  return <header className={styles.header}>
    <div>{back ? <ActionIcon className="icon-button press" aria-label="Back" onClick={goBack}>
      <IconArrowLeft size={23} stroke={1.7} />
    </ActionIcon> : left}</div>
    <h1 title={title}>{title}</h1>
    <div>{right}</div>
  </header>;
}
