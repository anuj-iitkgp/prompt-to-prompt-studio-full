"use client";

import { Download, Copy } from "lucide-react";
import { Button } from "@/components/ui/button";
import { toast } from "@/components/ui/use-toast";

interface ImageCardProps {
  src: string;
  prompt: string;
  meta?: string;
  frameNumber?: string;
}

export function ImageCard({ src, prompt, meta, frameNumber }: ImageCardProps) {
  const handleDownload = () => {
    const a = document.createElement("a");
    a.href = src;
    a.download = `reveal-${Date.now()}.png`;
    a.click();
  };

  const handleCopyPrompt = async () => {
    await navigator.clipboard.writeText(prompt);
    toast({ title: "Prompt copied", description: prompt.slice(0, 60) + (prompt.length > 60 ? "…" : "") });
  };

  return (
    <div className="group relative overflow-hidden rounded-lg border border-border bg-surface">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={src} alt={prompt} className="aspect-square w-full object-cover" />

      {frameNumber && (
        <span className="frame-number absolute left-2 top-2 rounded bg-bg/70 px-1.5 py-0.5 text-[10px] text-text-muted backdrop-blur-sm">
          {frameNumber}
        </span>
      )}

      <div className="absolute inset-x-0 bottom-0 flex items-center justify-between gap-2 bg-gradient-to-t from-bg/95 to-transparent p-3 opacity-0 transition-opacity group-hover:opacity-100">
        <p className="truncate text-xs text-text-muted" title={prompt}>
          {prompt}
        </p>
        <div className="flex shrink-0 gap-1">
          <Button size="icon" variant="ghost" className="h-7 w-7" onClick={handleCopyPrompt} aria-label="Copy prompt">
            <Copy className="h-3.5 w-3.5" />
          </Button>
          <Button size="icon" variant="ghost" className="h-7 w-7" onClick={handleDownload} aria-label="Download image">
            <Download className="h-3.5 w-3.5" />
          </Button>
        </div>
      </div>

      {meta && (
        <p className="frame-number border-t border-border px-3 py-2 text-[11px] text-text-muted">{meta}</p>
      )}
    </div>
  );
}
