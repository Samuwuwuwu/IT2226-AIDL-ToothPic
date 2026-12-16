import { Button, Modal, NativeSelect, Stack, Title } from '@mantine/core';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { ScreenHeader, useReadingPreferences } from '../../app/AppShell';
import { deleteSession, listSessions } from '../../services/api';
import { errorText, sessionKey, sessionsKey } from '../care/queries';
import { useCareWorkspace } from '../care/useWorkspace';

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
    <Stack gap="xl" pb="xl">
      <NativeSelect label="Reading size" value={readingSize}
        data={[{ label: 'Standard', value: 'standard' }, { label: 'Large', value: 'large' }]}
        onChange={(event) => setReadingSize(event.currentTarget.value === 'large' ? 'large' : 'standard')} />
      <Stack component="section" gap="xs">
        <Title order={2} size="h4">Privacy and data</Title>
        <p className="status">When you send a question, its text and any selected report findings can be sent to the configured AI provider.</p>
        <div><Button variant="default" disabled={Boolean(response)} onClick={() => {
          remove.reset();
          setConfirm(true);
        }}>Delete local history</Button></div>
      </Stack>
    </Stack>
    <Modal opened={confirm} onClose={() => !remove.isPending && setConfirm(false)}
      title="Delete local history?" closeButtonProps={{ 'aria-label': 'Close confirmation' }}>
      <Stack gap="sm">
        <p className="status">This deletes all conversations and attached reports from ToothPic on this server.</p>
        {remove.isError && <p role="alert" className="status error">{errorText(remove.error)}</p>}
        <Button variant="default" disabled={remove.isPending} onClick={() => setConfirm(false)}>Cancel</Button>
        <Button color="red.8" loading={remove.isPending} onClick={() => remove.mutate()}>Delete</Button>
      </Stack>
    </Modal>
  </section>;
}
