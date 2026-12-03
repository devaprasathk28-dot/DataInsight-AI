import React, { useState, useEffect } from "react";
import {
  ChevronDown,
  ChevronRight,
  Search,
  Activity,
  PanelLeftClose,
  PanelLeftOpen,
  X,
  Database,
  Lock,
} from "lucide-react";
import { NAVIGATION_GROUPS } from "./navConfig";
import Badge from "../ui/Badge";

/**
 * Enterprise Application Sidebar
 * Structured 6-group navigation with collapse/expand, search shortcut, and mobile support.
 */
export default function AppSidebar({
  selectedTab,
  onSelectTab,
  hasData = false,
  isMobileOpen = false,
  onCloseMobile,
  isCollapsed = false,
  onToggleCollapse,
  onOpenCommandPalette,
}) {
  // Track open state of navigation groups (all open by default)
  const [openGroups, setOpenGroups] = useState({
    overview_data: true,
    discovery_verification: true,
    problem_algo: true,
    model_eval: true,
    governance_risk: true,
    resilience_ops: true,
  });

  // Mobile drawer Escape listener
  useEffect(() => {
    if (!isMobileOpen) return;
    const handleKeyDown = (e) => {
      if (e.key === "Escape" && onCloseMobile) {
        e.preventDefault();
        onCloseMobile();
      }
    };
    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [isMobileOpen, onCloseMobile]);

  const toggleGroup = (groupId) => {
    setOpenGroups((prev) => ({
      ...prev,
      [groupId]: !prev[groupId],
    }));
  };

  const sidebarContent = (
    <div className="flex flex-col h-full bg-slate-950 border-r border-slate-800/80 text-slate-200 select-none">
      {/* Platform Branding Header */}
      <div className="h-16 px-4 flex items-center justify-between border-b border-slate-800/80 shrink-0">
        <div className="flex items-center gap-3 min-w-0">
          <div className="p-2 rounded-lg bg-blue-950/60 border border-blue-800/50 text-blue-400 shrink-0">
            <Activity className="w-5 h-5" aria-hidden="true" />
          </div>
          {!isCollapsed && (
            <div className="min-w-0">
              <h1 className="text-sm font-bold text-slate-100 tracking-tight truncate">
                DataInsight AI
              </h1>
              <p className="text-[10px] uppercase font-semibold tracking-wider text-slate-400 truncate">
                Decision Intelligence
              </p>
            </div>
          )}
        </div>

        {/* Desktop Collapse Toggle */}
        <button
          onClick={onToggleCollapse}
          className="hidden lg:flex p-1.5 rounded-md text-slate-400 hover:text-slate-100 hover:bg-slate-800 transition-colors"
          aria-label={isCollapsed ? "Expand sidebar" : "Collapse sidebar"}
          title={isCollapsed ? "Expand sidebar" : "Collapse sidebar"}
        >
          {isCollapsed ? (
            <PanelLeftOpen className="w-4 h-4" />
          ) : (
            <PanelLeftClose className="w-4 h-4" />
          )}
        </button>

        {/* Mobile Close Button */}
        <button
          onClick={onCloseMobile}
          className="lg:hidden p-1.5 rounded-md text-slate-400 hover:text-slate-100 hover:bg-slate-800"
          aria-label="Close navigation"
        >
          <X className="w-5 h-5" />
        </button>
      </div>

      {/* Quick Search Button */}
      <div className="p-3 border-b border-slate-800/60 shrink-0">
        <button
          onClick={onOpenCommandPalette}
          className={`w-full flex items-center justify-between px-3 py-2 rounded-md bg-slate-900 border border-slate-800 text-xs text-slate-400 hover:text-slate-200 hover:border-slate-700 transition-colors ${
            isCollapsed ? "justify-center px-2" : ""
          }`}
          title="Search tools (Ctrl+K)"
        >
          <div className="flex items-center gap-2">
            <Search className="w-4 h-4 shrink-0 text-slate-400" />
            {!isCollapsed && <span>Search all 33 tools...</span>}
          </div>
          {!isCollapsed && (
            <kbd className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-800 border border-slate-700 text-slate-400">
              ⌘K
            </kbd>
          )}
        </button>
      </div>

      {/* Navigation Groups Container */}
      <nav
        className="flex-1 overflow-y-auto p-3 space-y-4"
        role="navigation"
        aria-label="Main Navigation"
      >
        {NAVIGATION_GROUPS.map((group) => {
          const isOpen = openGroups[group.id];
          const hasActiveChild = group.items.some((i) => i.id === selectedTab);

          return (
            <div key={group.id} className="space-y-1">
              {/* Group Accordion Header */}
              {!isCollapsed ? (
                <button
                  type="button"
                  onClick={() => toggleGroup(group.id)}
                  className="w-full flex items-center justify-between px-2 py-1.5 text-[11px] font-semibold text-slate-400 hover:text-slate-200 uppercase tracking-wider transition-colors"
                  aria-expanded={isOpen}
                >
                  <span className="truncate">{group.label}</span>
                  <div className="flex items-center gap-1 shrink-0">
                    {hasActiveChild && (
                      <span className="w-1.5 h-1.5 rounded-full bg-blue-500" />
                    )}
                    {isOpen ? (
                      <ChevronDown className="w-3.5 h-3.5 text-slate-400" />
                    ) : (
                      <ChevronRight className="w-3.5 h-3.5 text-slate-400" />
                    )}
                  </div>
                </button>
              ) : (
                <div className="h-px bg-slate-800/80 my-2" />
              )}

              {/* Group Nav Items */}
              {(isOpen || isCollapsed) && (
                <div className="space-y-0.5">
                  {group.items.map((item) => {
                    const Icon = item.icon;
                    const isActive = selectedTab === item.id;
                    const isDisabled = item.requiresData && !hasData;

                    return (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => {
                          if (!isDisabled) {
                            onSelectTab(item.id);
                            if (onCloseMobile) onCloseMobile();
                          }
                        }}
                        disabled={isDisabled}
                        title={
                          isDisabled
                            ? `${item.label} (Requires dataset load)`
                            : item.description
                        }
                        aria-current={isActive ? "page" : undefined}
                        className={`w-full flex items-center justify-between px-2.5 py-2 rounded-md text-xs font-medium transition-colors select-none ${
                          isActive
                            ? "bg-slate-800 text-white border-l-2 border-blue-500 font-semibold shadow-sm"
                            : "text-slate-300 hover:bg-slate-900 hover:text-slate-100"
                        } ${
                          isDisabled
                            ? "opacity-40 cursor-not-allowed hover:bg-transparent hover:text-slate-300"
                            : ""
                        } ${isCollapsed ? "justify-center px-2" : ""}`}
                      >
                        <div className="flex items-center gap-2.5 min-w-0">
                          <Icon
                            className={`w-4 h-4 shrink-0 ${
                              isActive ? "text-blue-400" : "text-slate-400"
                            }`}
                            aria-hidden="true"
                          />
                          {!isCollapsed && (
                            <span className="truncate">{item.label}</span>
                          )}
                        </div>

                        {!isCollapsed && (
                          <div className="flex items-center gap-1.5 shrink-0 ml-2">
                            {isDisabled && (
                              <Lock
                                className="w-3 h-3 text-slate-400"
                                aria-label="Requires loaded dataset"
                              />
                            )}
                            {item.badge && (
                              <span className="text-[10px] font-mono px-1 py-0.2 rounded bg-slate-800 border border-slate-700 text-slate-400">
                                {item.badge}
                              </span>
                            )}
                          </div>
                        )}
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          );
        })}
      </nav>

      {/* Sidebar Footer info */}
      {!isCollapsed && (
        <div className="p-3.5 border-t border-slate-800/80 bg-slate-950 text-[11px] text-slate-400 flex items-center justify-between shrink-0">
          <div>
            <span className="font-semibold text-slate-400">v19.0 Enterprise</span>
            <p className="text-[10px] text-slate-400 mt-0.5">33 Core Modules</p>
          </div>
          <div className="flex items-center gap-1 text-[10px] text-emerald-400 font-medium">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
            <span>Operational</span>
          </div>
        </div>
      )}
    </div>
  );

  return (
    <>
      {/* Desktop Sidebar */}
      <aside
        className={`hidden lg:flex shrink-0 transition-all duration-200 z-20 ${
          isCollapsed ? "w-16" : "w-64"
        }`}
      >
        {sidebarContent}
      </aside>

      {/* Mobile Drawer Backdrop & Container */}
      {isMobileOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-950/80 backdrop-blur-sm transition-opacity"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <div className="relative w-72 max-w-[85vw] h-full shadow-2xl z-50">
            {sidebarContent}
          </div>
        </div>
      )}
    </>
  );
}
