import { Button, Group, Modal } from '@mantine/core';
import { useIsPresent } from 'motion/react';

export function ConfirmDialog({ opened, title, description, action, pending, error, onClose, onConfirm }: {
  opened: boolean;
  title: string;
  description: string;
  action: string;
  pending: boolean;
  error?: string;
  onClose: () => void;
  onConfirm: () => void;
}) {
  const present = useIsPresent();
  return <Modal opened={opened && present} onClose={onClose} title={title}
    closeOnEscape={!pending} closeOnClickOutside={!pending}
    closeButtonProps={{ 'aria-label': 'Close confirmation', disabled: pending }}>
    <p>{description}</p>
    {error && <p role="alert" className="status error" style={{ marginTop: 'var(--mantine-spacing-xs)' }}>{error}</p>}
    <Group gap="xs" mt="lg" justify="flex-end">
      <Button miw="6rem" variant="default" data-autofocus disabled={pending} onClick={onClose}>Cancel</Button>
      <Button miw="6rem" variant="danger" loading={pending} aria-busy={pending} onClick={onConfirm}>{action}</Button>
    </Group>
  </Modal>;
}
