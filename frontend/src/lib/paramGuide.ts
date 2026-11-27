import type { AceRoute, ComposerState } from "../types/studio";

export interface AutoGuidanceResult {
  value: number;
  reason: string;
  ignoredByCheckpoint: boolean;
}

export interface ParameterImpactAnalysis {
  effectiveGuidance: number;
  autoGuidance: AutoGuidanceResult;
  headline: string;
  effects: {
    label: string;
    detail: string;
    tone?: "neutral" | "accent" | "warn";
  }[];
  warnings: string[];
}

const TURBO_VARIANTS = new Set(["xl_turbo_q8dit", "turbo_bf16", "turbo_q8_0"]);

export const ACE_ROUTE_DESCRIPTIONS: Record<AceRoute, string> = {
  text2music: "Creates an original 48 kHz stereo track from your style prompt and lyrics.",
  cover: "Re-interprets the source track into a new arrangement/style using quantized audio tokens.",
  "cover-nofsq":
    "Direct latent cover: preserves the source groove, timing, and instrumentation much more closely; style prompt is optional.",
  repaint:
    "Regenerates only the selected [Start..End] time window and splices it seamlessly back into the source audio.",
  complete: "Continues and extends the uploaded source track forward in time.",
  lego: "Adds a new stem layer (e.g. vocals, guitar, drums) on top of the source mix.",
  extract: "Isolates a single stem (vocals, drums, bass, etc.) out of the source audio.",
};

export const ACE_VARIANT_DESCRIPTIONS: Record<string, string> = {
  xl_turbo_q8dit:
    "Fast 8-step XL distilled DiT (Q8) + BF16 planner. Best speed/quality balance; ignores CFG guidance.",
  xl_sft_q8dit:
    "Un-distilled XL SFT DiT (Q8). Supports 15–50 steps and active CFG guidance for finer detail and prompt control.",
  turbo_bf16:
    "Full-precision BF16 1.5 Turbo DiT (8 steps max, ignores CFG guidance).",
  turbo_q8_0:
    "Compact Q8_0 1.5 Turbo DiT (6.7 GB). Lower VRAM footprint, 8 steps max, ignores CFG guidance.",
  base_q8_0:
    "1.5 Base Q8_0 DiT. Supports CFG guidance and stem routes (extract / lego / cover) with higher step counts.",
};

export const YUE2_COT_DESCRIPTIONS: Record<ComposerState["cot"], string> = {
  off: "Skips symbolic ABC scoring and generates semantic audio tokens directly (fastest).",
  melody: "Plans a melodic ABC lead sheet before audio synthesis for stronger tune structure.",
  full: "Plans a full multi-part ABC score before synthesis (richest harmonic structure, slower).",
};

export function resolveAutoGuidance(composer: ComposerState): AutoGuidanceResult {
  if (composer.engine_model === "yue2") {
    const effectiveCot =
      composer.abc_override.trim() && composer.cot === "off" ? "melody" : composer.cot;
    if (effectiveCot === "off") {
      return {
        value: 1.01,
        reason: "YuE2 upstream default when score planning is Off.",
        ignoredByCheckpoint: false,
      };
    }
    return {
      value: 1.0,
      reason: `YuE2 upstream default for ${effectiveCot} ABC score planning.`,
      ignoredByCheckpoint: false,
    };
  }

  const isTurbo = TURBO_VARIANTS.has(composer.ace_variant);
  if (composer.ace_route === "extract") {
    return {
      value: 7.0,
      reason: "Extract stem route uses strong 7.0 CFG for clean stem isolation.",
      ignoredByCheckpoint: isTurbo,
    };
  }
  if (!isTurbo) {
    return {
      value: 5.0,
      reason: "Balanced CFG (5.0) for SFT/Base checkpoints: clear prompt adherence without harsh artifacts.",
      ignoredByCheckpoint: false,
    };
  }
  return {
    value: 1.0,
    reason: "Turbo checkpoints are step-distilled and use 1.0 internally (CFG is ignored).",
    ignoredByCheckpoint: true,
  };
}

export function analyzeComposerParams(composer: ComposerState): ParameterImpactAnalysis {
  const auto = resolveAutoGuidance(composer);
  const effectiveGuidance = composer.auto_guidance ? auto.value : composer.guidance;
  const warnings: string[] = [];
  const effects: ParameterImpactAnalysis["effects"] = [];

  if (composer.engine_model === "yue2") {
    const maxSec =
      composer.semantic_max_tokens > 0
        ? `~${Math.round(composer.semantic_max_tokens / 25)}s cap (${composer.semantic_max_tokens} tokens)`
        : "Auto length (up to ~360s / 9000 tokens)";

    effects.push({
      label: "Planning",
      detail: YUE2_COT_DESCRIPTIONS[composer.cot],
    });
    effects.push({
      label: "Guidance",
      detail:
        effectiveGuidance <= 1.05
          ? `Scale ${effectiveGuidance}: natural vocal & harmonic phrasing.`
          : effectiveGuidance <= 2.5
            ? `Scale ${effectiveGuidance}: tighter prompt/tag adherence.`
            : `Scale ${effectiveGuidance}: very strong prompt steering; values > 3 may sound over-constrained.`,
      tone: effectiveGuidance > 3 ? "warn" : "neutral",
    });
    effects.push({
      label: "Steps & Length",
      detail: `${composer.steps} NAR ODE steps · ${maxSec} · ${composer.quantization.toUpperCase()} weights.`,
    });

    if (composer.steps < 4) {
      warnings.push("Fewer than 4 NAR steps can sound rough or noisy in YuE2.");
    }
    if (composer.quantization === "q4_0") {
      warnings.push("Q4_0 saves VRAM but may soften vocal clarity compared to Q8_0 or BF16.");
    }

    return {
      effectiveGuidance,
      autoGuidance: auto,
      headline: `YuE2 ${composer.quantization.toUpperCase()} · ${composer.cot === "off" ? "Direct" : `${composer.cot} CoT`} · ${composer.steps} steps`,
      effects,
      warnings,
    };
  }

  // ACE-Step 1.5
  const isTurbo = TURBO_VARIANTS.has(composer.ace_variant);
  const effectiveSteps = isTurbo ? Math.min(8, composer.steps) : composer.steps;

  effects.push({
    label: "Mode",
    detail: ACE_ROUTE_DESCRIPTIONS[composer.ace_route],
  });

  if (isTurbo) {
    effects.push({
      label: "Steps",
      detail:
        effectiveSteps <= 2
          ? `${effectiveSteps} step${effectiveSteps === 1 ? "" : "s"}: ultra-fast draft/sketch, looser detail.`
          : effectiveSteps <= 5
            ? `${effectiveSteps} steps: quick preview quality.`
            : `${effectiveSteps} steps: full Turbo fidelity (distilled sweet spot is 8 steps).`,
      tone: effectiveSteps < 4 ? "warn" : "accent",
    });
    if (composer.steps > 8) {
      warnings.push(
        `Turbo checkpoints cap steps at 8 (your ${composer.steps} steps will run as 8). Switch to XL SFT or Base for 15–50 steps.`,
      );
    }
  } else {
    effects.push({
      label: "Steps",
      detail:
        effectiveSteps < 15
          ? `${effectiveSteps} steps: fast draft, may sound under-denoised on SFT/Base (try 20–35).`
          : effectiveSteps <= 35
            ? `${effectiveSteps} steps: crisp detail and clean stereo separation.`
            : `${effectiveSteps} steps: maximum refinement, slower diffusion time.`,
      tone: effectiveSteps < 12 ? "warn" : "accent",
    });
  }

  if (isTurbo && !composer.auto_guidance && Math.abs(composer.guidance - 1.0) > 0.05) {
    effects.push({
      label: "Guidance",
      detail: `Manual ${composer.guidance} is ignored by Turbo checkpoints (runs at 1.0). Enable Auto or switch to XL SFT / Base to use CFG.`,
      tone: "warn",
    });
    warnings.push("Turbo checkpoints ignore Guidance; switch to XL SFT or Base to steer CFG.");
  } else if (isTurbo) {
    effects.push({
      label: "Guidance",
      detail: `Auto ${effectiveGuidance}: Turbo checkpoint uses distilled 1.0 guidance.`,
    });
  } else {
    effects.push({
      label: "Guidance",
      detail:
        effectiveGuidance <= 1.2
          ? `CFG ${effectiveGuidance}: minimal prompt steering, more varied/freeform output.`
          : effectiveGuidance <= 6.5
            ? `CFG ${effectiveGuidance}: strong prompt & lyric alignment with natural dynamics.`
            : `CFG ${effectiveGuidance}: aggressive prompt lock; great for extract, may over-saturate text2music above 8.`,
      tone: effectiveGuidance > 8 && composer.ace_route !== "extract" ? "warn" : "neutral",
    });
  }

  if (composer.ace_route === "cover" || composer.ace_route === "cover-nofsq") {
    const cs = composer.audio_cover_strength;
    effects.push({
      label: "Cover strength",
      detail:
        cs >= 0.85
          ? `${cs}: closely locks onto the source melody, rhythm, and structure.`
          : cs >= 0.45
            ? `${cs}: blends source groove with noticeable re-imagination from your prompt.`
            : `${cs}: loosely inspired by source; prompt dominates the output.`,
    });
  } else if (composer.ace_route === "repaint") {
    effects.push({
      label: "Repaint",
      detail: `Rewrites ${composer.repainting_start}s–${composer.repainting_end}s at ${composer.repaint_strength} strength (${composer.repaint_mode}).`,
    });
  }

  if (composer.sampler_mode === "heun") {
    effects.push({
      label: "Sampler",
      detail: "Heun (2nd-order): smoother transients & harmonics, ~2x diffusion time vs Euler.",
    });
  } else {
    effects.push({
      label: "Sampler",
      detail: `Euler + ${composer.enable_thinking ? "Planner Thinking ON (auto structure/tempo)" : "Planner Thinking OFF (raw prompt)"}.`,
    });
  }

  if (!composer.mem_saver) {
    warnings.push(
      "Free phase buffers is unchecked; on 16 GB GPUs the backend auto-enables it to avoid VAE decode stalls.",
    );
  }

  return {
    effectiveGuidance,
    autoGuidance: auto,
    headline: `${isTurbo ? "Turbo" : "CFG"} · ${effectiveSteps} steps · Guidance ${effectiveGuidance}${composer.auto_guidance ? " (Auto)" : ""}`,
    effects,
    warnings,
  };
}
