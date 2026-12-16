import { Button } from '@mantine/core';
import { createBrowserRouter, Link } from 'react-router';
import type { RouteObject } from 'react-router';
import { AppShell } from './AppShell';
import { Home, Scan } from '../features/home/Home';
import { Records } from '../features/records/Records';
import { Explore } from '../features/explore/Explore';
import { Me } from '../features/me/Me';
import { ReportDetail, ReportUpload } from '../features/reports/Reports';
import { lazy, Suspense } from 'react';

const Care = lazy(() => import('../features/care/Care'));
const developerRoutes: RouteObject[] = [];

if (import.meta.env.DEV) {
  const RunInspector = lazy(() => import('../features/developer/RunInspector'));
  developerRoutes.push({
    path: 'dev/runs/:sessionId/:runId',
    handle: { focused: true },
    element: <Suspense fallback={<p role="status" className="page empty status">Loading run...</p>}><RunInspector /></Suspense>,
  });
}

export const router = createBrowserRouter([{
  Component: AppShell,
  children: [
    { index: true, Component: Home },
    { path: 'scan', Component: Scan, handle: { focused: true } },
    { path: 'explore', Component: Explore },
    { path: 'me', Component: Me },
    {
      path: 'care/:sessionId?',
      handle: { conversationViewport: true },
      element: <Suspense fallback={<p role="status" className="page empty status">Loading conversation...</p>}><Care /></Suspense>,
    },
    { path: 'records', Component: Records },
    { path: 'reports/upload', Component: ReportUpload, handle: { focused: true } },
    { path: 'reports/:sessionId/:reportId', Component: ReportDetail, handle: { focused: true } },
    ...developerRoutes,
    { path: '*', element: <section className="page empty"><h1>Page not found</h1><Button component={Link} to="/" variant="light">Home</Button></section> },
  ],
}]);
