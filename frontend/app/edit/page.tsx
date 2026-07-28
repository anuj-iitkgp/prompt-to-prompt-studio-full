"use client";

import * as React from "react";
import { Suspense } from "react";
import { useSearchParams } from "next/navigation";
import { Loader2, Sparkles, Undo2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { CompareSlider } from "@/components/compare-slider";
import { ImageCard } from "@/components/image-card";
import { toast } from "@/components/ui/use-toast";
import { api, ApiError, KNOWN_MODELS, type EditResponse, type EditType } from "@/lib/api";

function EditPageInner() {
  const searchParams = useSearchParams();

  const [prompt, setPrompt] = React.useState(searchParams.get("prompt") ?? "a red sports car");
  const [editedPrompt, setEditedPrompt] = React.useState("a blue sports car");
  const [editHistory, setEditHistory] = React.useState<string[]>([]);
  const [editType, setEditType] = React.useState<EditType>("replace");
  const [seed, setSeed] = React.useState("8888");
  const [model, setModel] = React.useState(KNOWN_MODELS[0].id);
  const [crossReplace, setCrossReplace] = React.useState([0.8]);
  const [selfReplace, setSelfReplace] = React.useState([0.4]);
  const [blendWord, setBlendWord] = React.useState("");
  const [equalizerWord, setEqualizerWord] = React.useState("");
  const [equalizerValue, setEqualizerValue] = React.useState([2]);
  const [useSourceLatent, setUseSourceLatent] = React.useState(!!searchParams.get("latent"));
  const [latentId, setLatentId] = React.useState(searchParams.get("latent") ?? "");

  const [loading, setLoading] = React.useState(false);
  const [result, setResult] = React.useState<EditResponse | null>(null);
  const [batchResults, setBatchResults] = React.useState<EditResponse[]>([]);

  const updateEditedPrompt = (value: string) => {
    setEditHistory((h) => [...h, editedPrompt]);
    setEditedPrompt(value);
  };

  const handleUndo = () => {
    setEditHistory((h) => {
      if (h.length === 0) return h;
      const prev = h[h.length - 1];
      setEditedPrompt(prev);
      return h.slice(0, -1);
    });
  };

  const runOne = (targetPrompt: string) =>
    api.edit({
      prompt,
      edited_prompt: targetPrompt,
      edit_type: editType,
      seed: seed ? Number(seed) : undefined,
      model,
      cross_replace_steps: crossReplace[0],
      self_replace_steps: selfReplace[0],
      blend_words: blendWord.trim() ? [[blendWord.trim()], [blendWord.trim()]] : undefined,
      equalizer_words: editType === "reweight" && equalizerWord.trim() ? [equalizerWord.trim()] : undefined,
      equalizer_values: editType === "reweight" && equalizerWord.trim() ? [equalizerValue[0]] : undefined,
      source_latent_id: useSourceLatent && latentId ? latentId : undefined,
    });

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setBatchResults([]);
    try {
      // Batch editing: one edited-prompt per line runs sequentially against
      // the same original prompt/seed/settings.
      const targets = editedPrompt.split("\n").map((s) => s.trim()).filter(Boolean);

      if (targets.length > 1) {
        const results: EditResponse[] = [];
        for (const target of targets) {
          const res = await runOne(target);
          results.push(res);
        }
        setBatchResults(results);
        setResult(results[results.length - 1]);
        toast({ title: `Batch complete`, description: `${results.length} edits generated.` });
      } else {
        const res = await runOne(targets[0] ?? editedPrompt);
        setResult(res);
        toast({ title: "Edit complete", description: `${res.edit_type} · seed ${res.seed}` });
      }
    } catch (err) {
      const detail = err instanceof ApiError ? String(err.detail) : "Could not reach the backend.";
      toast({ variant: "destructive", title: "Edit failed", description: detail });
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="grid gap-8 lg:grid-cols-[380px_1fr]">
      <Card className="h-fit">
        <CardHeader>
          <CardTitle>Edit</CardTitle>
          <CardDescription>Change a word in the prompt; only what it touches changes.</CardDescription>
        </CardHeader>
        <CardContent>
          <form className="flex flex-col gap-5" onSubmit={handleSubmit}>
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="prompt">Original prompt</Label>
              <Textarea id="prompt" value={prompt} onChange={(e) => setPrompt(e.target.value)} required />
            </div>

            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between">
                <Label htmlFor="edited-prompt">
                  Edited prompt{" "}
                  <span className="normal-case text-text-muted">(one per line for batch)</span>
                </Label>
                {editHistory.length > 0 && (
                  <button
                    type="button"
                    onClick={handleUndo}
                    className="flex items-center gap-1 text-xs text-text-muted hover:text-text"
                  >
                    <Undo2 className="h-3 w-3" /> Undo
                  </button>
                )}
              </div>
              <Textarea
                id="edited-prompt"
                value={editedPrompt}
                onChange={(e) => updateEditedPrompt(e.target.value)}
                required
              />
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="edit-type">Edit type</Label>
                <Select value={editType} onValueChange={(v) => setEditType(v as EditType)}>
                  <SelectTrigger id="edit-type">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="replace">Replace</SelectItem>
                    <SelectItem value="refine">Refine</SelectItem>
                    <SelectItem value="reweight">Reweight</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="seed">Seed</Label>
                <Input
                  id="seed"
                  inputMode="numeric"
                  value={seed}
                  onChange={(e) => setSeed(e.target.value.replace(/[^0-9]/g, ""))}
                />
              </div>
            </div>

            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between">
                <Label htmlFor="cross-replace">Cross-replace steps</Label>
                <span className="frame-number text-xs text-text">{crossReplace[0].toFixed(2)}</span>
              </div>
              <Slider id="cross-replace" min={0} max={1} step={0.05} value={crossReplace} onValueChange={setCrossReplace} />
              <p className="text-xs text-text-muted">How long the edited word's attention is steered by the original.</p>
            </div>

            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between">
                <Label htmlFor="self-replace">Self-replace steps</Label>
                <span className="frame-number text-xs text-text">{selfReplace[0].toFixed(2)}</span>
              </div>
              <Slider id="self-replace" min={0} max={1} step={0.05} value={selfReplace} onValueChange={setSelfReplace} />
              <p className="text-xs text-text-muted">Higher preserves more of the original layout/geometry.</p>
            </div>

            <div className="flex flex-col gap-1.5">
              <Label htmlFor="blend-word">Local blend word (optional)</Label>
              <Input
                id="blend-word"
                value={blendWord}
                onChange={(e) => setBlendWord(e.target.value)}
                placeholder="e.g. car"
              />
              <p className="text-xs text-text-muted">Restricts the edit to the region attending to this word.</p>
            </div>

            {editType === "reweight" && (
              <div className="flex flex-col gap-3 rounded border border-border p-3">
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="eq-word">Word to reweight</Label>
                  <Input id="eq-word" value={equalizerWord} onChange={(e) => setEqualizerWord(e.target.value)} placeholder="e.g. fluffy" required />
                </div>
                <div className="flex flex-col gap-1.5">
                  <div className="flex items-center justify-between">
                    <Label htmlFor="eq-value">Weight</Label>
                    <span className="frame-number text-xs text-text">{equalizerValue[0].toFixed(1)}×</span>
                  </div>
                  <Slider id="eq-value" min={-2} max={5} step={0.1} value={equalizerValue} onValueChange={setEqualizerValue} />
                </div>
              </div>
            )}

            {latentId && (
              <label className="flex items-center gap-2 text-xs text-text-muted">
                <input
                  type="checkbox"
                  checked={useSourceLatent}
                  onChange={(e) => setUseSourceLatent(e.target.checked)}
                  className="accent-safelight"
                />
                Reuse latent from Generate ({latentId.slice(0, 8)}…)
              </label>
            )}

            <Button type="submit" disabled={loading} size="lg">
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
              {loading ? "Editing…" : "Run edit"}
            </Button>
          </form>
        </CardContent>
      </Card>

      <div className="flex flex-col gap-4">
        {loading && (
          <div className="flex aspect-square w-full max-w-xl flex-col items-center justify-center gap-3 rounded-lg border border-dashed border-border">
            <Loader2 className="h-6 w-6 animate-spin text-safelight" />
            <p className="frame-number text-xs text-text-muted">steering cross-attention…</p>
          </div>
        )}

        {!loading && result && (
          <div className="flex max-w-xl flex-col gap-3">
            <CompareSlider
              beforeSrc={result.original_image?.url ?? result.image.url}
              afterSrc={result.image.url}
              beforeLabel={result.prompt.toUpperCase()}
              afterLabel={result.edited_prompt.toUpperCase()}
            />
            <div className="flex items-center justify-between">
              <p className="frame-number text-xs text-text-muted">
                {result.edit_type} · seed {result.seed} · {result.model}
              </p>
            </div>
          </div>
        )}

        {!loading && batchResults.length > 1 && (
          <div className="flex flex-col gap-2">
            <p className="text-xs uppercase tracking-wide text-text-muted">Batch results</p>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
              {batchResults.map((r, i) => (
                <ImageCard
                  key={r.id}
                  src={r.image.url}
                  prompt={r.edited_prompt}
                  frameNumber={String(i + 1).padStart(2, "0")}
                />
              ))}
            </div>
          </div>
        )}

        {!loading && !result && (
          <div className="flex aspect-square w-full max-w-xl flex-col items-center justify-center gap-2 rounded-lg border border-dashed border-border text-center">
            <p className="text-sm text-text-muted">Your before/after comparison will appear here.</p>
          </div>
        )}
      </div>
    </div>
  );
}

export default function EditPage() {
  return (
    <Suspense fallback={null}>
      <EditPageInner />
    </Suspense>
  );
}
