"use client";

import * as React from "react";
import { useTheme } from "next-themes";
import { CircleCheck, CircleX, Loader2, Moon, Sun } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { api, type HealthResponse } from "@/lib/api";
import { cn } from "@/lib/utils";

export default function SettingsPage() {
  const { theme, setTheme } = useTheme();
  const [health, setHealth] = React.useState<HealthResponse | null>(null);
  const [checking, setChecking] = React.useState(true);

  const checkHealth = React.useCallback(async () => {
    setChecking(true);
    try {
      setHealth(await api.health());
    } catch {
      setHealth(null);
    } finally {
      setChecking(false);
    }
  }, []);

  React.useEffect(() => {
    checkHealth();
  }, [checkHealth]);

  return (
    <div className="flex max-w-xl flex-col gap-6">
      <div>
        <h1 className="font-display text-2xl">Settings</h1>
        <p className="text-sm text-text-muted">Backend status and appearance.</p>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Backend</CardTitle>
          <CardDescription>Connection to the FastAPI inference service.</CardDescription>
        </CardHeader>
        <CardContent className="flex flex-col gap-3">
          {checking ? (
            <p className="flex items-center gap-2 text-sm text-text-muted">
              <Loader2 className="h-4 w-4 animate-spin" /> Checking…
            </p>
          ) : health ? (
            <div className="flex items-center gap-2 text-sm">
              <CircleCheck className="h-4 w-4 text-attention" />
              Connected · {health.model_loaded ? `model loaded (${health.model_id})` : "model not loaded yet"}
            </div>
          ) : (
            <div className="flex items-center gap-2 text-sm text-destructive">
              <CircleX className="h-4 w-4" /> Could not reach the backend.
            </div>
          )}

          {health && (
            <dl className="grid grid-cols-2 gap-2 text-xs text-text-muted">
              <div>
                <dt className="uppercase tracking-wide">Device</dt>
                <dd className="frame-number text-text">{health.device ?? "—"}</dd>
              </div>
              <div>
                <dt className="uppercase tracking-wide">API version</dt>
                <dd className="frame-number text-text">{health.version}</dd>
              </div>
            </dl>
          )}

          <Button size="sm" variant="outline" onClick={checkHealth} className="w-fit">
            Re-check
          </Button>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Appearance</CardTitle>
          <CardDescription>Reveal defaults to dark — the studio's native mode.</CardDescription>
        </CardHeader>
        <CardContent className="flex gap-2">
          <button
            onClick={() => setTheme("dark")}
            className={cn(
              "flex flex-1 flex-col items-center gap-2 rounded border p-4 text-sm transition-colors",
              theme === "dark" ? "border-safelight bg-surface-2" : "border-border"
            )}
          >
            <Moon className="h-4 w-4" /> Dark
          </button>
          <button
            onClick={() => setTheme("light")}
            className={cn(
              "flex flex-1 flex-col items-center gap-2 rounded border p-4 text-sm transition-colors",
              theme === "light" ? "border-safelight bg-surface-2" : "border-border"
            )}
          >
            <Sun className="h-4 w-4" /> Light
          </button>
        </CardContent>
      </Card>
    </div>
  );
}
