import { IconActivity, IconBrush, IconDental, IconFileDescription } from '@tabler/icons-react';
import { fromApp, ScreenHeader } from '../../app/AppShell';
import { RowLink, RowList } from '../../components/Rows';
import { useCareWorkspace } from '../care/useWorkspace';

const tasks = [
  { label: 'Understand a dental concern', question: 'What can cause bleeding gums?', icon: IconActivity },
  { label: 'Learn about a treatment', question: 'What happens during a dental cleaning?', icon: IconDental },
  { label: 'Improve my oral care', question: 'How should I clean between my teeth?', icon: IconBrush },
];

export function Explore() {
  const { setDraft } = useCareWorkspace();
  return <section className="page reading-page">
    <ScreenHeader title="Explore" />
    <RowList>
      <li><RowLink icon={IconFileDescription} to="/records?kind=reports">Understand a report</RowLink></li>
      {tasks.map(({ label, question, icon }) => <li key={label}>
        <RowLink icon={icon} to="/care" state={fromApp} onClick={(event) => {
          if (event.button === 0 && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey) {
            setDraft('new', question);
          }
        }}>
          {label}
        </RowLink>
      </li>)}
    </RowList>
  </section>;
}
