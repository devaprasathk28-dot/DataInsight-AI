import React from "react";

/**
 * Accessible Select Component
 */
export default function Select({
  id,
  label,
  value,
  onChange,
  options = [],
  placeholder,
  error,
  helperText,
  disabled = false,
  required = false,
  className = "",
  selectClassName = "",
  ...props
}) {
  const selectId = id || (label ? `select-${label.toLowerCase().replace(/\s+/g, "-")}` : undefined);

  return (
    <div className={`flex flex-col gap-1.5 ${className}`}>
      {label && (
        <label htmlFor={selectId} className="text-xs font-semibold text-slate-300">
          {label}
          {required && <span className="text-rose-400 ml-1">*</span>}
        </label>
      )}

      <select
        id={selectId}
        value={value}
        onChange={onChange}
        disabled={disabled}
        required={required}
        aria-invalid={!!error}
        aria-describedby={error ? `${selectId}-error` : helperText ? `${selectId}-desc` : undefined}
        className={`w-full bg-slate-900 border rounded-md text-sm text-slate-100 py-2 px-3 transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-blue-500 focus-visible:outline-offset-1 disabled:opacity-50 disabled:cursor-not-allowed ${
          error
            ? "border-rose-600 focus-visible:outline-rose-500"
            : "border-slate-700 hover:border-slate-600 focus:border-blue-500"
        } ${selectClassName}`}
        {...props}
      >
        {placeholder && (
          <option value="" disabled>
            {placeholder}
          </option>
        )}
        {options.map((opt) => {
          const val = typeof opt === "object" ? opt.value : opt;
          const lbl = typeof opt === "object" ? opt.label : opt;
          return (
            <option key={val} value={val} className="bg-slate-900 text-slate-100">
              {lbl}
            </option>
          );
        })}
      </select>

      {error ? (
        <p id={`${selectId}-error`} className="text-xs text-rose-400">
          {error}
        </p>
      ) : helperText ? (
        <p id={`${selectId}-desc`} className="text-xs text-slate-400">
          {helperText}
        </p>
      ) : null}
    </div>
  );
}
