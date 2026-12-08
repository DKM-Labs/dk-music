import { AlertTriangle, ChevronDown, ChevronUp, Power, SlidersHorizontal, Trash2 } from "lucide-react";
import {
  EFFECT_DEFINITIONS,
  createDefaultEffect,
  type EffectConfig,
  type EffectParamDef,
  type EffectType,
} from "../../lib/effects";

interface EffectsRackProps {
  effects: EffectConfig[];
  onChange: (next: EffectConfig[]) => void;
  className?: string;
}

const EFFECT_TYPES = Object.keys(EFFECT_DEFINITIONS) as EffectType[];

function isEffectType(value: string): value is EffectType {
  return Object.prototype.hasOwnProperty.call(EFFECT_DEFINITIONS, value);
}

function formatParamValue(value: number, def: EffectParamDef): string {
  const decimals =
    def.step >= 1 ? 0 : Math.min(3, Math.max(1, Math.ceil(-Math.log10(def.step))));
  const text = Number(value.toFixed(decimals)).toString();
  return def.unit ? `${text} ${def.unit}` : text;
}

/**
 * Controlled effect-chain editor. Renders one compact card per effect with
 * bypass, reorder, remove and parameter sliders generated from the effect
 * definitions. It owns no audio state; the parent decides what the chain drives.
 */
export function EffectsRack({ effects, onChange, className }: EffectsRackProps) {
  const patchEffect = (id: string, patch: Partial<EffectConfig>) => {
    onChange(effects.map((effect) => (effect.id === id ? { ...effect, ...patch } : effect)));
  };

  const patchParam = (id: string, key: string, value: number) => {
    onChange(
      effects.map((effect) =>
        effect.id === id ? { ...effect, params: { ...effect.params, [key]: value } } : effect,
      ),
    );
  };

  const moveEffect = (index: number, direction: -1 | 1) => {
    const target = index + direction;
    if (target < 0 || target >= effects.length) return;
    const next = [...effects];
    const current = next[index];
    next[index] = next[target];
    next[target] = current;
    onChange(next);
  };

  return (
    <section
      aria-label="Effects rack"
      className={`flex min-h-0 flex-col ${className ?? ""}`}
      style={{ backgroundColor: "var(--color-paper)" }}
    >
      <header className="flex h-10 shrink-0 items-center gap-2 border-b px-3 kiln-seam">
        <SlidersHorizontal className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
        <span
          className="text-[11px] font-semibold uppercase tracking-wider"
          style={{ color: "var(--color-muted)" }}
        >
          Effects
        </span>
        <select
          aria-label="Add effect"
          value=""
          onChange={(event) => {
            const value = event.target.value;
            if (!isEffectType(value)) return;
            onChange([...effects, createDefaultEffect(value)]);
          }}
          className="kiln-input ml-auto max-w-[46%] px-2 text-[11px]"
          style={{ minHeight: 26 }}
        >
          <option value="">Add effect…</option>
          {EFFECT_TYPES.map((type) => (
            <option key={type} value={type}>
              {EFFECT_DEFINITIONS[type].label}
            </option>
          ))}
        </select>
      </header>

      <div className="kiln-scroll min-h-0 flex-1 space-y-2 overflow-y-auto p-2">
        {effects.length === 0 ? (
          <p
            className="px-1 py-3 text-[11px] leading-relaxed"
            style={{ color: "var(--color-muted)" }}
          >
            No effects in the chain yet. Add one above to start shaping the sound.
          </p>
        ) : (
          effects.map((effect, index) => {
            const def = EFFECT_DEFINITIONS[effect.type];
            if (!def) {
              // The backend accepts any non-empty effect type string, so an
              // unknown type must render safely instead of crashing here.
              return (
                <article
                  key={effect.id}
                  className="kiln-well space-y-2 p-2.5"
                  style={{
                    borderLeft: "3px solid var(--color-err)",
                    opacity: 0.8,
                  }}
                >
                  <div className="flex items-start gap-1.5">
                    <AlertTriangle
                      className="mt-0.5 h-3.5 w-3.5 shrink-0"
                      style={{ color: "var(--color-err)" }}
                    />
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-xs font-medium">
                        Unknown effect “{effect.type}”
                      </div>
                      <p
                        className="text-[10px] leading-snug"
                        style={{ color: "var(--color-muted)" }}
                      >
                        This effect type is not supported by this build. Remove it or
                        update the app.
                      </p>
                    </div>
                    <button
                      type="button"
                      aria-label={`Remove unknown effect ${effect.type}`}
                      onClick={() =>
                        onChange(effects.filter((item) => item.id !== effect.id))
                      }
                      className="kiln-btn-ghost shrink-0 px-1"
                      style={{ minHeight: 22, color: "var(--color-err)" }}
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                </article>
              );
            }
            return (
              <article
                key={effect.id}
                className="kiln-well space-y-2 p-2.5"
                style={{
                  borderLeft: `3px solid ${
                    effect.enabled ? "var(--color-accent)" : "var(--color-rule)"
                  }`,
                  opacity: effect.enabled ? 1 : 0.6,
                }}
              >
                <div className="flex items-start gap-1.5">
                  <button
                    type="button"
                    aria-label={`${effect.enabled ? "Disable" : "Enable"} ${def.label}`}
                    aria-pressed={effect.enabled}
                    onClick={() => patchEffect(effect.id, { enabled: !effect.enabled })}
                    className="kiln-btn-ghost shrink-0 px-1.5"
                    style={{ minHeight: 22 }}
                  >
                    <Power className="h-3 w-3" />
                  </button>
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-xs font-medium">{def.label}</div>
                    <p
                      className="text-[10px] leading-snug"
                      style={{ color: "var(--color-muted)" }}
                    >
                      {def.description}
                    </p>
                  </div>
                  <button
                    type="button"
                    aria-label={`Move ${def.label} ${index + 1} up`}
                    onClick={() => moveEffect(index, -1)}
                    disabled={index === 0}
                    className="kiln-btn-ghost shrink-0 px-1"
                    style={{ minHeight: 22 }}
                  >
                    <ChevronUp className="h-3 w-3" />
                  </button>
                  <button
                    type="button"
                    aria-label={`Move ${def.label} ${index + 1} down`}
                    onClick={() => moveEffect(index, 1)}
                    disabled={index === effects.length - 1}
                    className="kiln-btn-ghost shrink-0 px-1"
                    style={{ minHeight: 22 }}
                  >
                    <ChevronDown className="h-3 w-3" />
                  </button>
                  <button
                    type="button"
                    aria-label={`Remove ${def.label} ${index + 1}`}
                    onClick={() =>
                      onChange(effects.filter((item) => item.id !== effect.id))
                    }
                    className="kiln-btn-ghost shrink-0 px-1"
                    style={{ minHeight: 22, color: "var(--color-err)" }}
                  >
                    <Trash2 className="h-3 w-3" />
                  </button>
                </div>

                <div className="space-y-1.5">
                  {def.params.map((param) => {
                    const value = effect.params[param.key] ?? param.default;
                    return (
                      <label key={param.key} className="block">
                        <span className="mb-0.5 flex items-center justify-between text-[10px]">
                          <span style={{ color: "var(--color-muted)" }}>{param.label}</span>
                          <span
                            className="kiln-figure"
                            style={{ color: "var(--color-ink-2)" }}
                          >
                            {formatParamValue(value, param)}
                          </span>
                        </span>
                        <input
                          type="range"
                          min={param.min}
                          max={param.max}
                          step={param.step}
                          value={value}
                          aria-label={`${def.label} ${param.label}`}
                          disabled={!effect.enabled}
                          onChange={(event) =>
                            patchParam(effect.id, param.key, Number(event.target.value))
                          }
                          className="kiln-range block w-full"
                        />
                      </label>
                    );
                  })}
                </div>
              </article>
            );
          })
        )}
      </div>
    </section>
  );
}
