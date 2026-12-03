import React from "react";

/**
 * Accessible Input Component
 */
export default function Input({
  id,
  label,
  value,
  onChange,
  placeholder,
  type = "text",
  error,
  helperText,
  icon: Icon,
  disabled = false,
  required = false,
  className = "",
  inputClassName = "",
  ...props
}) {
  const inputId = id || (label ? `input-${label.toLowerCase().replace(/\s+/g, "-")}` : undefined);

  return (
    <div className={`flex flex-col gap-1.5 ${className}`}>
      {label && (
        <label htmlFor={inputId} className="text-xs font-semibold text-slate-300">
          {label}
          {required && <span className="text-rose-400 ml-1">*</span>}
        </label>
      )}

      <div className="relative flex items-center">
        {Icon && (
          <div className="absolute left-3 text-slate-400 pointer-events-none">
            <Icon className="w-4 h-4" aria-hidden="true" />
          </div>
        )}

        <input
          id={inputId}
          type={type}
          value={value}
          onChange={onChange}
          placeholder={placeholder}
          disabled={disabled}
          required={required}
          aria-invalid={!!error}
          aria-describedby={error ? `${inputId}-error` : helperText ? `${inputId}-desc` : undefined}
          className={`w-full bg-slate-900 border rounded-md text-sm text-slate-100 placeholder-slate-500 py-2 transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-blue-500 focus-visible:outline-offset-1 disabled:opacity-50 disabled:cursor-not-allowed ${
            Icon ? "pl-9" : "pl-3"
          } pr-3 ${
            error
              ? "border-rose-600 focus-visible:outline-rose-500"
              : "border-slate-700 hover:border-slate-600 focus:border-blue-500"
          } ${inputClassName}`}
          {...props}
        />
      </div>

      {error ? (
        <p id={`${inputId}-error`} className="text-xs text-rose-400">
          {error}
        </p>
      ) : helperText ? (
        <p id={`${inputId}-desc`} className="text-xs text-slate-400">
          {helperText}
        </p>
      ) : null}
    </div>
  );
}
