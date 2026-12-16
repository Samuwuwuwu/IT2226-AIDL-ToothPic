import { IconArchive, IconFileDescription, IconMessageCircle, IconSearch } from '@tabler/icons-react';

const icons = {
  records: IconArchive,
  reports: IconFileDescription,
  chats: IconMessageCircle,
  search: IconSearch,
};

export function EmptyStateIcon({ kind }: { kind: keyof typeof icons }) {
  const Icon = icons[kind];
  return <Icon className="empty-icon" size="var(--empty-icon-size)" stroke={2} aria-hidden="true" />;
}
