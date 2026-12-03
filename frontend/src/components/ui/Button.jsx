import React from "react";
import { Loader2 } from "lucide-react";

/**
 * Standard Enterprise Button Component
 * Supports variants: primary, secondary, outline, ghost, danger, success
 * Supports sizes: xs, sm, md, lg
 */
export default function Button({
  children,
  variant = "secondary",
  size = "md",
  isLoading = false,
  disabled = false,
  icon: Icon,
  iconPosition = "left",
  className = "",
  type = "button",
  onClick,
  ariaLabel,
  title,
  ...props
}) {
  const baseStyles = "inline-flex items-center justify-center font-medium rounded-md transition-all duration-150 focus-visible:outline-2 focus-visible:outline-blue-500 focus-visible:outline-offset-2 disabled:opacity-50 disabled:cursor-not-allowed select-none";

  const sizeStyles = {
    xs: "px-2 py-1 text-xs gap-1.5",
    sm: "px-2.5 py-1.5 text-xs gap-1.5",
    md: "px-3.5 py-2 text-sm gap-2",
    lg: "px-4 py-2.5 text-base gap-2.5",
  };

  const variantStyles = {
    primary: "bg-blue-600 hover:bg-blue-500 active:bg-blue-700 text-white shadow-sm border border-blue-500/30",
    secondary: "bg-slate-800 hover:bg-slate-700 active:bg-slate-850 text-slate-100 border border-slate-700 shadow-sm",
    outline: "bg-transparent hover:bg-slate-800/80 text-slate-200 border border-slate-700 hover:border-slate-600",
    ghost: "bg-transparent hover:bg-slate-800/60 text-slate-300 hover:text-slate-100 border border-transparent",
    danger: "bg-rose-950/40 hover:bg-rose-900/60 active:bg-rose-900 text-rose-300 border border-rose-800/50",
    success: "bg-emerald-950/40 hover:bg-emerald-900/60 active:bg-emerald-900 text-emerald-300 border border-emerald-800/50",
  };

  const currentSize = sizeStyles[size] || sizeStyles.md;
  const currentVariant = variantStyles[variant] || variantStyles.secondary;

  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled || isLoading}
      aria-label={ariaLabel}
      aria-busy={isLoading}
      title={title}
      className={`${baseStyles} ${currentSize} ${currentVariant} ${className}`}
      {...props}
    >
      {isLoading ? (
        <Loader2 className="w-4 h-4 animate-spin shrink-0 text-current" />
      ) : Icon && iconPosition === "left" ? (
        <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
      ) : null}

      <span>{children}</span>

      {!isLoading && Icon && iconPosition === "right" ? (
        <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
      ) : null}
    </button>
  );
}
