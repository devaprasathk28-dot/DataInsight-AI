import React from "react";

/**
 * Standard Status & Tag Badge
 * Always pairs color with text/icon for WCAG 2.2 AA non-color-only communication.
 */
export default function Badge({
  children,
  variant = "neutral",
  size = "sm",
  icon: Icon,
  className = "",
  ...props
}) {
  const baseStyles = "inline-flex items-center font-medium rounded-full select-none";

  const sizeStyles = {
    xs: "px-2 py-0.5 text-[10px] gap-1",
    sm: "px-2.5 py-0.5 text-xs gap-1.5",
    md: "px-3 py-1 text-xs gap-1.5 font-semibold",
  };

  const variantStyles = {
    neutral: "bg-slate-800/80 text-slate-300 border border-slate-700/60",
    primary: "bg-blue-950/50 text-blue-300 border border-blue-800/50",
    success: "bg-emerald-950/50 text-emerald-300 border border-emerald-800/50",
    warning: "bg-amber-950/50 text-amber-300 border border-amber-800/50",
    error: "bg-rose-950/50 text-rose-300 border border-rose-800/50",
    info: "bg-sky-950/50 text-sky-300 border border-sky-800/50",
    purple: "bg-purple-950/50 text-purple-300 border border-purple-800/50",
  };

  const currentSize = sizeStyles[size] || sizeStyles.sm;
  const currentVariant = variantStyles[variant] || variantStyles.neutral;

  return (
    <span className={`${baseStyles} ${currentSize} ${currentVariant} ${className}`} {...props}>
      {Icon && <Icon className="w-3 h-3 shrink-0" aria-hidden="true" />}
      <span>{children}</span>
    </span>
  );
}
