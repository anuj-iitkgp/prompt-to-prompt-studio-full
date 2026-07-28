"use client";

import * as React from "react";
import Link from "next/link";
import { Loader2, Wand2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { ImageCard } from "@/components/image-card";
import { toast } from "@/components/ui/use-toast";
import { api, ApiError, KNOWN_MODELS, type GenerateResponse } from "@/lib/api";

export default function GeneratePage() {
  const [prompt, setPrompt] = React.useState("a photo of a house on a mountain");
  const [negativePrompt, setNegativePrompt] = React.useState("");
  const [seed, setSeed] = React.useState<string>("8888");
  const [guidanceScale, setGuidanceScale] = React.useState([7.5]);
  const [steps, setSteps] = React.useState([50]);
  const [model, setModel] = React.useState(KNOWN_MODELS[0].id);
  const [storeAttention, setStoreAttention] = React.useState(false);
  const [loading, setLoading] = React.useState(false);
  const [result, setResult] = React.useState<GenerateResponse | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    try {
      const res = await api.generate({
        prompt,
        negative_prompt: negativePrompt || undefined,
        seed: seed ? Number(seed) : undefined,
        guidance_scale: guidanceScale[0],
        num_inference_steps: steps[0],
        model,
        store_attention: storeAttention,
      });
      setResult(res);
      toast({ title: "Generation complete", description: `Seed ${res.seed} · ${res.model}` });
    } catch (err) {
      const detail = err instanceof ApiError ? String(err.detail) : "Could not reach the backend.";
      toast({ variant: "destructive", title: "Generation failed", description: detail });
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="grid gap-8 lg:grid-cols-[380px_1fr]">
      <Card className="h-fit">
        <CardHeader>
          <CardTitle>Generate</CardTitle>
          <CardDescription>Produce a baseline image before editing it.</CardDescription>
        </CardHeader>
        <CardContent>
          <form className="flex flex-col gap-5" onSubmit={handleSubmit}>
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="prompt">Prompt</Label>
              <Textarea
                id="prompt"
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder="a photo of a house on a mountain"
                required
              />
            </div>

            <div className="flex flex-col gap-1.5">
              <Label htmlFor="negative-prompt">Negative prompt</Label>
              <Textarea
                id="negative-prompt"
                value={negativePrompt}
                onChange={(e) => setNegativePrompt(e.target.value)}
                placeholder="blurry, low quality"
                className="min-h-[52px]"
              />
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="seed">Seed</Label>
                <Input
                  id="seed"
                  inputMode="numeric"
                  value={seed}
                  onChange={(e) => setSeed(e.target.value.replace(/[^0-9]/g, ""))}
                  placeholder="random"
                />
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="model">Model</Label>
                <Select value={model} onValueChange={setModel}>
                  <SelectTrigger id="model">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {KNOWN_MODELS.map((m) => (
                      <SelectItem key={m.id} value={m.id}>
                        {m.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            </div>

            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between">
                <Label htmlFor="guidance">Guidance scale</Label>
                <span className="frame-number text-xs text-text">{guidanceScale[0].toFixed(1)}</span>
              </div>
              <Slider id="guidance" min={1} max={20} step={0.5} value={guidanceScale} onValueChange={setGuidanceScale} />
            </div>

            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between">
                <Label htmlFor="steps">Inference steps</Label>
                <span className="frame-number text-xs text-text">{steps[0]}</span>
              </div>
              <Slider id="steps" min={10} max={100} step={1} value={steps} onValueChange={setSteps} />
            </div>

            <div className="flex items-center justify-between rounded border border-border p-3">
              <div>
                <Label htmlFor="store-attention" className="normal-case tracking-normal text-text">
                  Store attention maps
                </Label>
                <p className="text-xs text-text-muted">Keeps cross-attention for later visualization.</p>
              </div>
              <Switch id="store-attention" checked={storeAttention} onCheckedChange={setStoreAttention} />
            </div>

            <Button type="submit" disabled={loading} size="lg">
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Wand2 className="h-4 w-4" />}
              {loading ? "Generating…" : "Generate image"}
            </Button>
          </form>
        </CardContent>
      </Card>

      <div className="flex flex-col gap-4">
        {loading && (
          <div className="flex aspect-square w-full max-w-xl flex-col items-center justify-center gap-3 rounded-lg border border-dashed border-border">
            <Loader2 className="h-6 w-6 animate-spin text-safelight" />
            <p className="frame-number text-xs text-text-muted">running {steps[0]} inference steps…</p>
          </div>
        )}

        {!loading && result && (
          <div className="flex max-w-xl flex-col gap-3">
            <ImageCard
              src={result.image.url}
              prompt={result.prompt}
              frameNumber={`SEED ${result.seed}`}
              meta={`${result.model} · guidance ${guidanceScale[0]} · ${steps[0]} steps`}
            />
            <Button variant="outline" asChild className="w-fit">
              <Link href={{ pathname: "/edit", query: { prompt: result.prompt, latent: result.latent_id } }}>
                Edit this image →
              </Link>
            </Button>
          </div>
        )}

        {!loading && !result && (
          <div className="flex aspect-square w-full max-w-xl flex-col items-center justify-center gap-2 rounded-lg border border-dashed border-border text-center">
            <p className="text-sm text-text-muted">Your generated image will appear here.</p>
          </div>
        )}
      </div>
    </div>
  );
}
