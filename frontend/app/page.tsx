import Link from "next/link";
import { ArrowRight, Layers, Scale3d, SlidersHorizontal } from "lucide-react";
import { Button } from "@/components/ui/button";
import { CompareSlider } from "@/components/compare-slider";

const EDIT_MODES = [
  {
    icon: Layers,
    title: "Replace",
    tag: "AttentionReplace",
    body: "Swap a subject entirely while the composition holds — \"a red sports car\" becomes \"a blue sports car\" without redrawing the scene.",
  },
  {
    icon: SlidersHorizontal,
    title: "Refine",
    tag: "AttentionRefine",
    body: "Add or adjust detail with a longer edited prompt — appending \"at winter\" or \"made of silver\" without disturbing what's already there.",
  },
  {
    icon: Scale3d,
    title: "Reweight",
    tag: "AttentionReweight",
    body: "Turn a single word up or down — make the fluffiness fluffier, the smile subtler — by scaling its cross-attention directly.",
  },
];

export default function HomePage() {
  return (
    <div className="flex flex-col gap-24">
      {/* Hero */}
      <section className="grid gap-10 pt-6 md:grid-cols-2 md:items-center md:gap-14">
        <div className="flex flex-col gap-6">
          <span className="frame-number w-fit rounded-full border border-border px-3 py-1 text-[11px] text-text-muted">
            BUILT ON GOOGLE'S PROMPT-TO-PROMPT
          </span>
          <h1 className="font-display text-4xl leading-[1.05] tracking-tight md:text-5xl">
            Edit the image by
            <br />
            editing the <span className="text-safelight">sentence</span>.
          </h1>
          <p className="max-w-md text-text-muted">
            Reveal runs the original cross-attention control algorithm end to end: change one
            word in your prompt, and only what that word touches changes in the image.
            Everything else — pose, layout, lighting — stays exactly where it was.
          </p>
          <div className="flex flex-wrap gap-3">
            <Button size="lg" asChild>
              <Link href="/generate">
                Start generating <ArrowRight className="h-4 w-4" />
              </Link>
            </Button>
            <Button size="lg" variant="outline" asChild>
              <Link href="/edit">Try an edit</Link>
            </Button>
          </div>
        </div>

        <div className="flex flex-col gap-3">
          <CompareSlider
            beforeSrc="https://picsum.photos/seed/reveal-house-summer/800/800"
            afterSrc="https://picsum.photos/seed/reveal-house-winter/800/800"
            beforeLabel="A HOUSE ON A MOUNTAIN"
            afterLabel="...AT WINTER"
          />
          <p className="text-center text-xs text-text-muted">
            Drag to compare · placeholder frames — connect the backend to see real output
          </p>
        </div>
      </section>

      {/* Process */}
      <section className="grid gap-8 border-t border-border pt-14 md:grid-cols-3">
        {[
          { n: "01", title: "Generate", body: "Write a prompt, set your seed and steps, and produce a starting image — this is your baseline." },
          { n: "02", title: "Edit the prompt", body: "Change a word, add a phrase, or reweight a single token. Reveal reuses the same attention maps." },
          { n: "03", title: "Compare", body: "Slide between the original and the edit to see exactly what moved — and what didn't." },
        ].map((step) => (
          <div key={step.n} className="flex flex-col gap-2">
            <span className="frame-number text-2xl text-safelight">{step.n}</span>
            <h3 className="font-display text-lg">{step.title}</h3>
            <p className="text-sm text-text-muted">{step.body}</p>
          </div>
        ))}
      </section>

      {/* Edit modes */}
      <section className="border-t border-border pt-14">
        <h2 className="font-display text-2xl">Three ways to edit an attention map</h2>
        <p className="mt-2 max-w-xl text-sm text-text-muted">
          Each mode is a direct, unmodified port of the original notebook's controller classes.
        </p>
        <div className="mt-8 grid gap-4 md:grid-cols-3">
          {EDIT_MODES.map((mode) => (
            <div key={mode.title} className="rounded-lg border border-border bg-surface p-5">
              <mode.icon className="h-5 w-5 text-attention" strokeWidth={1.5} />
              <h3 className="mt-3 font-display text-base">{mode.title}</h3>
              <span className="frame-number text-[10px] text-text-muted">{mode.tag}</span>
              <p className="mt-2 text-sm text-text-muted">{mode.body}</p>
            </div>
          ))}
        </div>
      </section>

      <footer className="border-t border-border py-8 text-xs text-text-muted">
        Inference engine: unmodified port of{" "}
        <a
          href="https://github.com/google/prompt-to-prompt"
          className="underline underline-offset-2 hover:text-text"
          target="_blank"
          rel="noreferrer"
        >
          google/prompt-to-prompt
        </a>{" "}
        (Hertz et al., 2022) — Apache License 2.0.
      </footer>
    </div>
  );
}
