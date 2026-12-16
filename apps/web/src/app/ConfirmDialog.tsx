import { Button, Modal } from '@mantine/core';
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
    {error && <p role="alert" className="status error dialog-error">{error}</p>}
    <div className="dialog-actions">
      <Button variant="default" data-autofocus disabled={pending} onClick={onClose}>Cancel</Button>
      <Button variant="danger" loading={pending} aria-busy={pending} onClick={onConfirm}>{action}</Button>
    </div>
  </Modal>;
}
