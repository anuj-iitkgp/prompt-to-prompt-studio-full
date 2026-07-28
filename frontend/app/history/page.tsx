"use client";

import * as React from "react";
import { ChevronDown, Download, Loader2, Trash2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { toast } from "@/components/ui/use-toast";
import { api, ApiError, type HistoryItem } from "@/lib/api";
import { cn } from "@/lib/utils";

export default function HistoryPage() {
  const [items, setItems] = React.useState<HistoryItem[]>([]);
  const [loading, setLoading] = React.useState(true);
  const [expandedId, setExpandedId] = React.useState<string | null>(null);
  const [deletingId, setDeletingId] = React.useState<string | null>(null);

  const load = React.useCallback(async () => {
    setLoading(true);
    try {
      const res = await api.history(50, 0);
      setItems(res.items);
    } catch (err) {
      const detail = err instanceof ApiError ? String(err.detail) : "Could not reach the backend.";
      toast({ variant: "destructive", title: "Couldn't load history", description: detail });
    } finally {
      setLoading(false);
    }
  }, []);

  React.useEffect(() => {
    load();
  }, [load]);

  const handleDelete = async (id: string) => {
    setDeletingId(id);
    try {
      await api.deleteHistory(id);
      setItems((prev) => prev.filter((i) => i.id !== id));
      toast({ title: "Deleted" });
    } catch (err) {
      const detail = err instanceof ApiError ? String(err.detail) : "Could not reach the backend.";
      toast({ variant: "destructive", title: "Couldn't delete", description: detail });
    } finally {
      setDeletingId(null);
    }
  };

  const handleExport = (item: HistoryItem) => {
    const payload = {
      prompt: item.prompt,
      edited_prompt: item.edited_prompt,
      edit_type: item.edit_type,
      seed: item.seed,
      model: item.model,
      guidance_scale: item.guidance_scale,
      num_inference_steps: item.num_inference_steps,
      created_at: item.created_at,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `prompt-${item.id.slice(0, 8)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex flex-col gap-6">
      <div>
        <h1 className="font-display text-2xl">History</h1>
        <p className="text-sm text-text-muted">Full parameter record for every run.</p>
      </div>

      {loading && (
        <div className="flex justify-center py-20">
          <Loader2 className="h-6 w-6 animate-spin text-safelight" />
        </div>
      )}

      {!loading && items.length === 0 && (
        <div className="rounded-lg border border-dashed border-border py-20 text-center text-sm text-text-muted">
          No history yet.
        </div>
      )}

      <div className="flex flex-col divide-y divide-border rounded-lg border border-border">
        {items.map((item) => {
          const expanded = expandedId === item.id;
          return (
            <div key={item.id} className="bg-surface">
              <button
                className="flex w-full items-center gap-4 p-4 text-left"
                onClick={() => setExpandedId(expanded ? null : item.id)}
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={item.thumbnail_url ?? item.image_url}
                  alt=""
                  className="h-14 w-14 shrink-0 rounded object-cover"
                />
                <div className="min-w-0 flex-1">
                  <p className="truncate text-sm">{item.edited_prompt ?? item.prompt}</p>
                  <p className="frame-number text-xs text-text-muted">
                    {item.edit_type ? `${item.edit_type} edit` : "generation"} · seed {item.seed} ·{" "}
                    {new Date(item.created_at).toLocaleString()}
                  </p>
                </div>
                <ChevronDown className={cn("h-4 w-4 shrink-0 text-text-muted transition-transform", expanded && "rotate-180")} />
              </button>

              {expanded && (
                <div className="flex flex-col gap-3 border-t border-border p-4 text-sm">
                  <dl className="grid grid-cols-2 gap-x-6 gap-y-2 sm:grid-cols-3">
                    <Field label="Original prompt" value={item.prompt} />
                    {item.edited_prompt && <Field label="Edited prompt" value={item.edited_prompt} />}
                    {item.edit_type && <Field label="Edit type" value={item.edit_type} />}
                    <Field label="Seed" value={String(item.seed)} mono />
                    <Field label="Model" value={item.model} />
                    <Field label="Guidance scale" value={item.guidance_scale.toFixed(1)} mono />
                    <Field label="Steps" value={String(item.num_inference_steps)} mono />
                    <Field label="Created" value={new Date(item.created_at).toLocaleString()} />
                  </dl>
                  <div className="flex gap-2">
                    <Button size="sm" variant="outline" onClick={() => handleExport(item)}>
                      <Download className="h-3.5 w-3.5" /> Export prompt
                    </Button>
                    <Button
                      size="sm"
                      variant="outline"
                      className="text-destructive hover:bg-destructive/10"
                      onClick={() => handleDelete(item.id)}
                      disabled={deletingId === item.id}
                    >
                      {deletingId === item.id ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Trash2 className="h-3.5 w-3.5" />
                      )}
                      Delete
                    </Button>
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function Field({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div>
      <dt className="text-[10px] uppercase tracking-wide text-text-muted">{label}</dt>
      <dd className={cn("truncate", mono && "frame-number")}>{value}</dd>
    </div>
  );
}
