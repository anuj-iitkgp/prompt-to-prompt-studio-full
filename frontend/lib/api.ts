// lib/api.ts
//
// All calls go through /api/backend/* which next.config.mjs rewrites to
// the FastAPI backend - so this file never needs to know the backend's
// real origin (localhost:8000 in dev, a Docker service name in prod).

const BASE = "/api/backend";

export class ApiError extends Error {
  status: number;
  detail: unknown;
  constructor(status: number, detail: unknown) {
    super(typeof detail === "string" ? detail : JSON.stringify(detail));
    this.status = status;
    this.detail = detail;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers:
      init?.body && !(init.body instanceof FormData)
        ? { "Content-Type": "application/json", ...init.headers }
        : init?.headers,
  });
  if (!res.ok) {
    let detail: unknown;
    try {
      detail = (await res.json()).detail;
    } catch {
      detail = res.statusText;
    }
    throw new ApiError(res.status, detail);
  }
  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

// ---------------------------------------------------------------------
// Types (mirrors backend/app/models/schemas.py)
// ---------------------------------------------------------------------

export interface ImageOut {
  url: string;
  width: number;
  height: number;
}

export interface GenerateRequest {
  prompt: string;
  negative_prompt?: string;
  seed?: number;
  guidance_scale?: number;
  num_inference_steps?: number;
  model?: string;
  store_attention?: boolean;
}

export interface GenerateResponse {
  id: string;
  image: ImageOut;
  seed: number;
  model: string;
  latent_id: string;
  prompt: string;
  created_at: string;
}

export type EditType = "replace" | "refine" | "reweight";

export interface EditRequest {
  prompt: string;
  edited_prompt: string;
  edit_type: EditType;
  seed?: number;
  guidance_scale?: number;
  num_inference_steps?: number;
  model?: string;
  cross_replace_steps?: number;
  self_replace_steps?: number;
  blend_words?: string[][];
  blend_threshold?: number;
  equalizer_words?: string[];
  equalizer_values?: number[];
  source_latent_id?: string;
}

export interface EditResponse {
  id: string;
  image: ImageOut;
  original_image?: ImageOut;
  seed: number;
  model: string;
  latent_id: string;
  prompt: string;
  edited_prompt: string;
  edit_type: EditType;
  created_at: string;
}

export interface UploadResponse {
  upload_id: string;
  url: string;
  width: number;
  height: number;
}

export interface HistoryItem {
  id: string;
  prompt: string;
  edited_prompt: string | null;
  edit_type: EditType | null;
  seed: number;
  model: string;
  guidance_scale: number;
  num_inference_steps: number;
  image_url: string;
  thumbnail_url: string | null;
  created_at: string;
}

export interface HistoryListResponse {
  items: HistoryItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_id: string | null;
  device: string | null;
  version: string;
}

// ---------------------------------------------------------------------
// Endpoints
// ---------------------------------------------------------------------

export const api = {
  health: () => request<HealthResponse>("/health"),

  generate: (body: GenerateRequest) =>
    request<GenerateResponse>("/generate", { method: "POST", body: JSON.stringify(body) }),

  edit: (body: EditRequest) =>
    request<EditResponse>("/edit", { method: "POST", body: JSON.stringify(body) }),

  upload: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<UploadResponse>("/upload", { method: "POST", body: form });
  },

  history: (limit = 20, offset = 0) =>
    request<HistoryListResponse>(`/history?limit=${limit}&offset=${offset}`),

  deleteHistory: (id: string) => request<void>(`/history/${id}`, { method: "DELETE" }),
};

export const KNOWN_MODELS = [
  { id: "CompVis/stable-diffusion-v1-4", label: "Stable Diffusion v1.4" },
  { id: "runwayml/stable-diffusion-v1-5", label: "Stable Diffusion v1.5" },
  { id: "stabilityai/stable-diffusion-2-1-base", label: "Stable Diffusion 2.1 (base)" },
];
