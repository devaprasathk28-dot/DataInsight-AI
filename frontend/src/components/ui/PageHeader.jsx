import React from "react";
import { ChevronRight } from "lucide-react";

/**
 * Standardized Page Header Component
 * Provides clean title, category breadcrumb, description, status badge, and action slots.
 */
export default function PageHeader({
  title,
  subtitle,
  category,
  badge,
  actions,
  className = "",
}) {
  return (
    <div className={`mb-6 pb-4 border-b border-slate-800 flex flex-col sm:flex-row sm:items-center justify-between gap-4 ${className}`}>
      <div className="min-w-0">
        {category && (
          <div className="flex items-center gap-1.5 text-xs text-slate-400 font-medium mb-1">
            <span>{category}</span>
            <ChevronRight className="w-3 h-3 text-slate-600" aria-hidden="true" />
            <span className="text-slate-300 font-semibold">{title}</span>
          </div>
        )}

        <div className="flex flex-wrap items-center gap-3">
          <h1 className="text-xl font-bold tracking-tight text-slate-100">
            {title}
          </h1>
          {badge && <div>{badge}</div>}
        </div>

        {subtitle && (
          <p className="text-xs text-slate-400 mt-1 max-w-3xl leading-relaxed">
            {subtitle}
          </p>
        )}
      </div>

      {actions && (
        <div className="flex items-center gap-2.5 shrink-0 sm:self-center">
          {actions}
        </div>
      )}
    </div>
  );
}
