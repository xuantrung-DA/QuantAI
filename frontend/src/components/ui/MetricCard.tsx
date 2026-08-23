interface MetricCardProps {
  label: string;
  value: string;
  delta?: string;
  tone?: "default" | "positive" | "negative" | "gold";
  detail?: string;
}

export function MetricCard({ label, value, delta, tone = "default", detail }: MetricCardProps) {
  return (
    <article className="metric-card">
      <span className="metric-label">{label}</span>
      <div className="metric-value-row">
        <strong className="metric-value data">{value}</strong>
        {delta && <span className={`metric-delta data ${tone}`}>{delta}</span>}
      </div>
      {detail && <span className="metric-detail">{detail}</span>}
    </article>
  );
}
