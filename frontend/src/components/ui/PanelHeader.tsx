import type { ReactNode } from "react";

interface PanelHeaderProps {
  eyebrow?: string;
  title: string;
  action?: ReactNode;
}

export function PanelHeader({ eyebrow, title, action }: PanelHeaderProps) {
  return (
    <header className="panel-header">
      <div>
        {eyebrow && <p className="eyebrow">{eyebrow}</p>}
        <h2>{title}</h2>
      </div>
      {action && <div className="panel-action">{action}</div>}
    </header>
  );
}
