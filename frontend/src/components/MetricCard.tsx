type MetricCardProps = {
  title: string;
  value: string | number;
  subtitle?: string;
  accent?: "blue" | "green" | "amber" | "slate" | "teal" | "violet";
};

export default function MetricCard({ title, value, subtitle, accent = "blue" }: MetricCardProps) {
  return (
    <div className={`metric-card ${accent}`}>
      <div className="metric-name">{title}</div>
      <div className="metric-value">{value}</div>
      {subtitle && <div className="metric-subtitle">{subtitle}</div>}
    </div>
  );
}
