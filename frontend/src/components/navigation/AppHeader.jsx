import React from "react";
import {
  Menu,
  Search,
  Download,
  Database,
  ChevronRight,
  ShieldCheck,
  CheckCircle2,
} from "lucide-react";
import { getToolById } from "./navConfig";
import Button from "../ui/Button";
import Badge from "../ui/Badge";

/**
 * Enterprise Application Header
 * Standardized context bar with breadcrumbs, dataset status pill, search launcher, and global actions.
 */
export default function AppHeader({
  currentTab,
  data,
  onOpenMobileNav,
  onOpenCommandPalette,
  onDownloadJSON,
}) {
  const currentTool = getToolById(currentTab);

  return (
    <header
      className="h-16 border-b border-slate-800/80 bg-slate-950/70 backdrop-blur-md flex items-center justify-between px-4 sm:px-6 z-10 shrink-0 gap-4"
      role="banner"
    >
      {/* Left section: Mobile Hamburger + Breadcrumb */}
      <div className="flex items-center gap-3 min-w-0">
        <button
          onClick={onOpenMobileNav}
          className="lg:hidden p-2 rounded-md text-slate-400 hover:text-slate-100 hover:bg-slate-800 transition-colors"
          aria-label="Open navigation menu"
        >
          <Menu className="w-5 h-5" />
        </button>

        <div className="flex items-center gap-2 min-w-0">
          {currentTool && (
            <div className="hidden sm:flex items-center gap-1.5 text-xs text-slate-400 font-medium truncate">
              <span>{currentTool.category}</span>
              <ChevronRight className="w-3 h-3 text-slate-600 shrink-0" aria-hidden="true" />
            </div>
          )}
          <h2 className="text-sm font-semibold text-slate-100 truncate">
            {currentTool?.label || "Workspace"}
          </h2>
        </div>
      </div>

      {/* Right section: Active Dataset Pill + Quick Search + Actions */}
      <div className="flex items-center gap-3 shrink-0">
        {/* Dataset Status Pill */}
        {data ? (
          <div className="hidden md:flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-900 border border-slate-700/80 text-xs">
            <span className="w-2 h-2 rounded-full bg-emerald-500 shrink-0" />
            <span className="font-semibold text-slate-200 truncate max-w-[150px]">
              {data?.metadata?.source_filename || data?.metadata?.display_name || "Dataset Loaded"}
            </span>
            <span className="text-slate-400">
              ({data?.features?.num_rows || data?.row_count || 0} rows, {data?.features?.num_columns || data?.column_count || 0} cols)
            </span>
          </div>
        ) : (
          <div className="hidden lg:flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-slate-900/60 border border-slate-800 text-[11px] text-slate-400">
            <Database className="w-3 h-3 text-slate-500" />
            <span>Ready for Ingestion</span>
          </div>
        )}

        {/* Global Search Button */}
        <button
          onClick={onOpenCommandPalette}
          className="flex items-center gap-2 px-3 py-1.5 rounded-md bg-slate-900 hover:bg-slate-850 border border-slate-800 hover:border-slate-700 text-xs text-slate-400 hover:text-slate-200 transition-colors"
          aria-label="Search all tools"
          title="Search all tools (Ctrl+K)"
        >
          <Search className="w-3.5 h-3.5 text-slate-400" />
          <span className="hidden sm:inline">Jump to tool...</span>
          <kbd className="hidden sm:inline-block font-mono text-[10px] px-1 py-0.2 bg-slate-800 rounded text-slate-400">
            ⌘K
          </kbd>
        </button>

        {/* Export JSON Report Action */}
        {data && onDownloadJSON && (
          <Button
            variant="outline"
            size="sm"
            onClick={onDownloadJSON}
            icon={Download}
            ariaLabel="Export JSON Report"
            title="Download full analysis report as JSON"
          >
            <span className="hidden sm:inline">Export JSON</span>
          </Button>
        )}
      </div>
    </header>
  );
}
