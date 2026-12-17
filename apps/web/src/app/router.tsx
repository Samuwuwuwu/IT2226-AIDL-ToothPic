import { Button } from '@mantine/core';
import { createBrowserRouter, Link } from 'react-router';
import type { RouteObject } from 'react-router';
import { AppShell } from './AppShell';
import { EmptyState } from '../components/EmptyState';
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
    element: <Suspense fallback={<EmptyState className="page" announcement="status" message="Loading run..." />}><RunInspector /></Suspense>,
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
      handle: { focused: true, conversationViewport: true },
      element: <Suspense fallback={<EmptyState className="page" announcement="status" message="Loading conversation..." />}><Care /></Suspense>,
    },
    { path: 'records', Component: Records },
    { path: 'reports/upload', Component: ReportUpload, handle: { focused: true } },
    { path: 'reports/:sessionId/:reportId', Component: ReportDetail, handle: { focused: true } },
    ...developerRoutes,
    { path: '*', element: <EmptyState className="page" title="Page not found" titleAs="h1"
      action={<Button component={Link} to="/" variant="light">Home</Button>} /> },
  ],
}]);
