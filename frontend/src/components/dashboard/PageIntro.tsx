interface PageIntroProps {
  eyebrow: string;
  title: string;
  description: string;
  aside?: React.ReactNode;
}

export function PageIntro({ eyebrow, title, description, aside }: PageIntroProps) {
  return (
    <header className="page-intro">
      <div><p className="eyebrow">{eyebrow}</p><h1>{title}</h1><p>{description}</p></div>
      {aside && <div className="page-intro-aside">{aside}</div>}
    </header>
  );
}
