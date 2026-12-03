import React from "react";

/**
 * Enterprise Surface Panel Component
 * Standardized neutral card container with consistent padding, subtle borders, and header slots.
 */
export default function Panel({
  children,
  title,
  subtitle,
  badge,
  actions,
  icon: Icon,
  className = "",
  bodyClassName = "",
  headerClassName = "",
  footer,
  ...props
}) {
  return (
    <div
      className={`bg-slate-900/70 border border-slate-800 rounded-lg shadow-sm overflow-hidden ${className}`}
      {...props}
    >
      {(title || subtitle || actions || badge || Icon) && (
        <div
          className={`px-5 py-4 border-b border-slate-800/80 flex flex-wrap items-center justify-between gap-3 ${headerClassName}`}
        >
          <div className="flex items-center gap-3 min-w-0">
            {Icon && (
              <div className="p-2 rounded-md bg-slate-800 border border-slate-700/60 text-slate-300 shrink-0">
                <Icon className="w-4 h-4" aria-hidden="true" />
              </div>
            )}
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                {title && (
                  <h3 className="text-sm font-semibold text-slate-100 truncate">
                    {title}
                  </h3>
                )}
                {badge && <div>{badge}</div>}
              </div>
              {subtitle && (
                <p className="text-xs text-slate-400 mt-0.5 truncate">
                  {subtitle}
                </p>
              )}
            </div>
          </div>

          {actions && <div className="flex items-center gap-2 shrink-0">{actions}</div>}
        </div>
      )}

      <div className={`p-5 ${bodyClassName}`}>{children}</div>

      {footer && (
        <div className="px-5 py-3 border-t border-slate-800/80 bg-slate-950/40 text-xs text-slate-400">
          {footer}
        </div>
      )}
    </div>
  );
}
