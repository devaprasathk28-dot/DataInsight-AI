import React from "react";
import Button from "./Button";

/**
 * Enterprise Empty State Component
 */
export default function EmptyState({
  icon: Icon,
  title,
  description,
  actionLabel,
  onAction,
  actionVariant = "primary",
  className = "",
}) {
  return (
    <div
      className={`flex flex-col items-center justify-center p-8 text-center bg-slate-900/40 border border-dashed border-slate-800 rounded-lg ${className}`}
    >
      {Icon && (
        <div className="p-3 bg-slate-800/80 border border-slate-700/60 rounded-full text-slate-400 mb-3">
          <Icon className="w-6 h-6" aria-hidden="true" />
        </div>
      )}

      {title && (
        <h3 className="text-sm font-semibold text-slate-200 mb-1">{title}</h3>
      )}

      {description && (
        <p className="text-xs text-slate-400 max-w-sm mb-4 leading-relaxed">
          {description}
        </p>
      )}

      {actionLabel && onAction && (
        <Button variant={actionVariant} size="sm" onClick={onAction}>
          {actionLabel}
        </Button>
      )}
    </div>
  );
}
