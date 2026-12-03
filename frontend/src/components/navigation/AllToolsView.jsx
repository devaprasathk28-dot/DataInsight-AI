import React, { useState } from "react";
import { Search, ArrowRight, Lock, Sparkles, Filter } from "lucide-react";
import { NAVIGATION_GROUPS, ALL_TOOLS } from "./navConfig";
import Panel from "../ui/Panel";
import Badge from "../ui/Badge";
import Button from "../ui/Button";

/**
 * All Tools Directory View
 * Comprehensive visual catalog of all 33 platform tools grouped by functional domain.
 */
export default function AllToolsView({
  onSelectTool,
  currentTab,
  hasData = false,
}) {
  const [searchQuery, setSearchQuery] = useState("");
  const [filterGroup, setFilterGroup] = useState("ALL");

  const filteredGroups = NAVIGATION_GROUPS.map((group) => {
    if (filterGroup !== "ALL" && group.id !== filterGroup) {
      return null;
    }
    const matchingItems = group.items.filter((item) => {
      if (!searchQuery.trim()) return true;
      const q = searchQuery.toLowerCase();
      return (
        item.label.toLowerCase().includes(q) ||
        item.description.toLowerCase().includes(q) ||
        group.label.toLowerCase().includes(q) ||
        item.id.toLowerCase().includes(q)
      );
    });

    if (matchingItems.length === 0) return null;

    return {
      ...group,
      items: matchingItems,
    };
  }).filter(Boolean);

  return (
    <div className="space-y-6">
      {/* Search & Filter Header Panel */}
      <Panel className="bg-slate-900/90 border-slate-800">
        <div className="flex flex-col md:flex-row items-stretch md:items-center justify-between gap-4">
          <div className="relative flex-1">
            <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search across all 33 platform intelligence tools..."
              className="w-full bg-slate-950 border border-slate-700 rounded-md py-2 pl-9 pr-3 text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:border-blue-500"
            />
          </div>

          <div className="flex items-center gap-2 overflow-x-auto pb-1 md:pb-0">
            <span className="text-xs text-slate-400 shrink-0 font-medium">Domain:</span>
            <button
              onClick={() => setFilterGroup("ALL")}
              className={`px-2.5 py-1 rounded text-xs font-medium whitespace-nowrap transition-colors ${
                filterGroup === "ALL"
                  ? "bg-blue-600 text-white"
                  : "bg-slate-800 text-slate-300 hover:bg-slate-700"
              }`}
            >
              All (33)
            </button>
            {NAVIGATION_GROUPS.map((g) => (
              <button
                key={g.id}
                onClick={() => setFilterGroup(g.id)}
                className={`px-2.5 py-1 rounded text-xs font-medium whitespace-nowrap transition-colors ${
                  filterGroup === g.id
                    ? "bg-blue-600 text-white"
                    : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                }`}
              >
                {g.label.split(" ")[0]}
              </button>
            ))}
          </div>
        </div>
      </Panel>

      {/* Domain Groups Grid */}
      <div className="space-y-8">
        {filteredGroups.map((group) => (
          <div key={group.id} className="space-y-3">
            <div className="flex items-center justify-between border-b border-slate-800 pb-2">
              <div>
                <h3 className="text-sm font-bold text-slate-200 tracking-wide">
                  {group.label}
                </h3>
                <p className="text-xs text-slate-400">{group.description}</p>
              </div>
              <Badge variant="neutral" size="xs">
                {group.items.length} tools
              </Badge>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
              {group.items.map((tool) => {
                const Icon = tool.icon;
                const isCurrent = tool.id === currentTab;
                const isDisabled = tool.requiresData && !hasData;

                return (
                  <div
                    key={tool.id}
                    onClick={() => {
                      if (!isDisabled) onSelectTool(tool.id);
                    }}
                    className={`p-4 rounded-lg border transition-all duration-150 flex flex-col justify-between ${
                      isCurrent
                        ? "bg-slate-800/90 border-blue-500 shadow-md ring-1 ring-blue-500/30"
                        : "bg-slate-900/70 border-slate-800 hover:border-slate-700 hover:bg-slate-850"
                    } ${
                      isDisabled
                        ? "opacity-50 cursor-not-allowed hover:border-slate-800 hover:bg-slate-900/70"
                        : "cursor-pointer"
                    }`}
                  >
                    <div>
                      <div className="flex items-center justify-between gap-2 mb-2">
                        <div className="flex items-center gap-2.5 min-w-0">
                          <div
                            className={`p-2 rounded-md ${
                              isCurrent
                                ? "bg-blue-600 text-white"
                                : "bg-slate-800 text-slate-300"
                            }`}
                          >
                            <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
                          </div>
                          <h4 className="text-sm font-semibold text-slate-100 truncate">
                            {tool.label}
                          </h4>
                        </div>
                        {tool.badge && (
                          <Badge variant="neutral" size="xs">
                            {tool.badge}
                          </Badge>
                        )}
                      </div>

                      <p className="text-xs text-slate-400 leading-relaxed mb-4">
                        {tool.description}
                      </p>
                    </div>

                    <div className="pt-2 border-t border-slate-800/60 flex items-center justify-between text-xs">
                      {isDisabled ? (
                        <span className="inline-flex items-center gap-1 text-[11px] text-amber-400 font-medium">
                          <Lock className="w-3 h-3" /> Requires loaded dataset
                        </span>
                      ) : isCurrent ? (
                        <span className="text-blue-400 font-semibold">Active Screen</span>
                      ) : (
                        <span className="text-slate-400 hover:text-slate-200 inline-flex items-center gap-1 font-medium">
                          Launch <ArrowRight className="w-3 h-3" />
                        </span>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
