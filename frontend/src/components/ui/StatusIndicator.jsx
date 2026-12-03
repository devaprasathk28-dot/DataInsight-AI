import React from "react";

/**
 * Enterprise Status Indicator
 * Renders a color-coded dot and accompanying text label.
 */
export default function StatusIndicator({
  status = "neutral",
  label,
  pulse = false,
  className = "",
}) {
  const dotStyles = {
    active: "bg-emerald-500",
    success: "bg-emerald-500",
    warning: "bg-amber-500",
    error: "bg-rose-500",
    critical: "bg-rose-500",
    info: "bg-sky-500",
    neutral: "bg-slate-400",
    idle: "bg-slate-500",
  };

  const textStyles = {
    active: "text-emerald-400",
    success: "text-emerald-400",
    warning: "text-amber-400",
    error: "text-rose-400",
    critical: "text-rose-400",
    info: "text-sky-400",
    neutral: "text-slate-400",
    idle: "text-slate-400",
  };

  const currentDot = dotStyles[status] || dotStyles.neutral;
  const currentText = textStyles[status] || textStyles.neutral;

  return (
    <div className={`inline-flex items-center gap-2 ${className}`}>
      <span className="relative flex h-2 w-2">
        {pulse && (
          <span
            className={`animate-ping absolute inline-flex h-full w-full rounded-full opacity-75 ${currentDot}`}
          />
        )}
        <span className={`relative inline-flex rounded-full h-2 w-2 ${currentDot}`} />
      </span>
      {label && (
        <span className={`text-xs font-medium ${currentText}`}>
          {label}
        </span>
      )}
    </div>
  );
}
