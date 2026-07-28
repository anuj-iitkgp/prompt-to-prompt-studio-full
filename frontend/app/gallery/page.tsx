"use client";

import * as React from "react";
import { Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { ImageCard } from "@/components/image-card";
import { toast } from "@/components/ui/use-toast";
import { api, ApiError, type HistoryItem } from "@/lib/api";

const PAGE_SIZE = 12;

export default function GalleryPage() {
  const [items, setItems] = React.useState<HistoryItem[]>([]);
  const [total, setTotal] = React.useState(0);
  const [offset, setOffset] = React.useState(0);
  const [loading, setLoading] = React.useState(true);

  const load = React.useCallback(async (nextOffset: number) => {
    setLoading(true);
    try {
      const res = await api.history(PAGE_SIZE, nextOffset);
      setItems((prev) => (nextOffset === 0 ? res.items : [...prev, ...res.items]));
      setTotal(res.total);
      setOffset(nextOffset);
    } catch (err) {
      const detail = err instanceof ApiError ? String(err.detail) : "Could not reach the backend.";
      toast({ variant: "destructive", title: "Couldn't load gallery", description: detail });
    } finally {
      setLoading(false);
    }
  }, []);

  React.useEffect(() => {
    load(0);
  }, [load]);

  return (
    <div className="flex flex-col gap-6">
      <div>
        <h1 className="font-display text-2xl">Gallery</h1>
        <p className="text-sm text-text-muted">Every generation and edit, newest first.</p>
      </div>

      {loading && items.length === 0 && (
        <div className="flex justify-center py-20">
          <Loader2 className="h-6 w-6 animate-spin text-safelight" />
        </div>
      )}

      {!loading && items.length === 0 && (
        <div className="rounded-lg border border-dashed border-border py-20 text-center text-sm text-text-muted">
          Nothing here yet — generate or edit an image to see it in the gallery.
        </div>
      )}

      <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4">
        {items.map((item, i) => (
          <ImageCard
            key={item.id}
            src={item.image_url}
            prompt={item.edited_prompt ?? item.prompt}
            frameNumber={String(items.length - i).padStart(2, "0")}
            meta={item.edit_type ? `${item.edit_type} edit · seed ${item.seed}` : `generation · seed ${item.seed}`}
          />
        ))}
      </div>

      {items.length < total && (
        <Button variant="outline" onClick={() => load(offset + PAGE_SIZE)} disabled={loading} className="mx-auto">
          {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : null}
          Load more
        </Button>
      )}
    </div>
  );
}
