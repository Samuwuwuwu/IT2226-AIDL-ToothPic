import { Button, Select } from '@mantine/core';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { ScreenHeader, useReadingPreferences } from '../../app/AppShell';
import { ConfirmDialog } from '../../components/ConfirmDialog';
import { deleteSession, listSessions } from '../../services/api';
import { errorText, sessionKey, sessionsKey } from '../../services/sessionQueries';
import { useCareWorkspace } from '../care/useWorkspace';
import styles from './Me.module.css';

const readingSizes = [
  { label: 'Standard', value: 'standard' },
  { label: 'Large', value: 'large' },
];

export function Me() {
  const { readingSize, setReadingSize } = useReadingPreferences();
  const { response, setDraft, threadPositions } = useCareWorkspace();
  const query = useQueryClient();
  const [confirm, setConfirm] = useState(false);
  const remove = useMutation({
    mutationFn: async () => {
      const sessions = await listSessions();
      const results = await Promise.allSettled(sessions.map(async ({ id }) => {
        await deleteSession(id);
        query.removeQueries({ queryKey: sessionKey(id), exact: true });
        setDraft(id, '');
        threadPositions.current.delete(id);
      }));
      if (results.some((result) => result.status === 'rejected')) {
        throw new Error('Some records could not be deleted. Try again.');
      }
    },
    onSettled: () => query.invalidateQueries({ queryKey: sessionsKey }),
    onSuccess: () => setConfirm(false),
  });

  return <section className="page reading-page">
    <ScreenHeader title="Me" />
    <div className={styles.settings}>
      <Select label="Reading size" value={readingSize} data={readingSizes}
        onChange={(value) => { if (value === 'standard' || value === 'large') setReadingSize(value); }} />
      <section className={styles.privacy}>
        <h2>Privacy and data</h2>
        <p>When you send a question, its text and any selected report findings can be sent to the configured AI provider.</p>
        <Button variant="danger" disabled={Boolean(response)} onClick={() => {
          remove.reset();
          setConfirm(true);
        }}>Delete local history</Button>
      </section>
    </div>
    <ConfirmDialog opened={confirm} title="Delete local history?"
      description="This deletes all conversations and attached reports from ToothPic on this server."
      action="Delete" pending={remove.isPending} error={remove.isError ? errorText(remove.error) : undefined}
      onClose={() => setConfirm(false)} onConfirm={() => remove.mutate()} />
  </section>;
}
