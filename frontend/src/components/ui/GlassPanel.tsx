import type { HTMLAttributes, ReactNode } from "react";

interface GlassPanelProps extends HTMLAttributes<HTMLElement> {
  children: ReactNode;
  as?: "section" | "article" | "div";
  gradient?: boolean;
}

export function GlassPanel({ children, as: Tag = "section", gradient = false, className = "", ...props }: GlassPanelProps) {
  return (
    <Tag className={`glass-panel ${gradient ? "gradient-panel" : ""} ${className}`.trim()} {...props}>
      {children}
    </Tag>
  );
}
