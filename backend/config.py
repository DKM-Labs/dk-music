"""Configuration, filesystem paths, and audio.cpp model registry."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs"
UPLOAD_DIR = ROOT_DIR / "uploads"
MODELS_DIR = ROOT_DIR / "models"
YUE2_MODEL_DIR = MODELS_DIR / "Yue2-3B-GGUF"
ACESTEP_MODEL_DIR = MODELS_DIR / "ACE-Step1.5-GGUF"
AUDIOCPP_DIR = ROOT_DIR / "audio_cpp"
AUDIOCPP_SERVER_EXE = AUDIOCPP_DIR / "audiocpp_server.exe"
AUDIOCPP_CLI_EXE = AUDIOCPP_DIR / "audiocpp_cli.exe"
AUDIOCPP_SPECS_DIR = AUDIOCPP_DIR / "model_specs"
AUDIOCPP_MANAGER_PY = AUDIOCPP_DIR / "tools" / "model_manager_v2.py"
AUDIOCPP_CONFIG_PATH = ROOT_DIR / "audiocpp_config.json"
FRONTEND_DIST_DIR = ROOT_DIR / "frontend" / "dist"
DB_PATH = ROOT_DIR / "dk_music.db"

AUDIOCPP_HOST = "127.0.0.1"
AUDIOCPP_PORT = 8085
AUDIOCPP_BASE_URL = f"http://{AUDIOCPP_HOST}:{AUDIOCPP_PORT}"

for _d in (OUTPUT_DIR, UPLOAD_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

YUE2_MAIN_MAP = {
    "q8_0": ("yue2-3b-q8_0.gguf", "yue2_main_q8_0"),
    "q4_0": ("yue2-3b-q4_0.gguf", "yue2_main_q4_0"),
    "bf16": ("yue2-3b-bf16.gguf", "yue2_main_bf16"),
}

YUE2_VAE_MAP = {
    "f16": ("yue2-vae-f16.gguf", "yue2_vae_f16"),
    "f32": ("yue2-vae-f32.gguf", "yue2_vae_f32"),
}

ACESTEP_VARIANT_MAP = {
    "xl_turbo_q8dit": ("xl-turbo-q8dit/ace-step-1.5-xl-turbo-q8dit.gguf", "ace_step_xl_turbo_q8dit"),
    "xl_sft_q8dit": ("xl-sft-q8dit/ace-step-1.5-xl-sft-q8dit.gguf", "ace_step_xl_sft_q8dit"),
    "turbo_bf16": ("turbo/ace-step-1.5-turbo-bf16.gguf", "ace_step_turbo_bf16"),
    "turbo_q8_0": ("turbo/ace-step-1.5-turbo-q8_0.gguf", "ace_step_turbo_q8_0"),
    "base_q8_0": ("base/ace-step-1.5-base-q8_0.gguf", "ace_step_base_q8_0"),
}

MODEL_CATALOG = [
    {
        "package_id": "ace_step_xl_turbo_q8dit",
        "family": "ace_step",
        "variant": "xl_turbo_q8dit",
        "display_name": "ACE-Step 1.5 XL Turbo (Q8 DiT + BF16 Planner)",
        "size_gb": 10.71,
        "recommended": True,
        "description": "Fast 8-step 48 kHz stereo generation, 50+ languages, cover/repaint/stem edit routes.",
        "rel_path": "xl-turbo-q8dit/ace-step-1.5-xl-turbo-q8dit.gguf",
    },
    {
        "package_id": "ace_step_xl_sft_q8dit",
        "family": "ace_step",
        "variant": "xl_sft_q8dit",
        "display_name": "ACE-Step 1.5 XL SFT (Q8 DiT + BF16 Planner)",
        "size_gb": 10.71,
        "recommended": False,
        "description": "Higher-step SFT XL checkpoint for maximum detail with CFG guidance.",
        "rel_path": "xl-sft-q8dit/ace-step-1.5-xl-sft-q8dit.gguf",
    },
    {
        "package_id": "ace_step_turbo_bf16",
        "family": "ace_step",
        "variant": "turbo_bf16",
        "display_name": "ACE-Step 1.5 Turbo (BF16)",
        "size_gb": 10.09,
        "recommended": False,
        "description": "Unquantized 1.5 Turbo DiT + planner.",
        "rel_path": "turbo/ace-step-1.5-turbo-bf16.gguf",
    },
    {
        "package_id": "ace_step_turbo_q8_0",
        "family": "ace_step",
        "variant": "turbo_q8_0",
        "display_name": "ACE-Step 1.5 Turbo (Q8_0)",
        "size_gb": 6.70,
        "recommended": False,
        "description": "Compact Q8_0 build for lower VRAM footprint.",
        "rel_path": "turbo/ace-step-1.5-turbo-q8_0.gguf",
    },
    {
        "package_id": "ace_step_base_q8_0",
        "family": "ace_step",
        "variant": "base_q8_0",
        "display_name": "ACE-Step 1.5 Base (Q8_0)",
        "size_gb": 6.70,
        "recommended": False,
        "description": "Base DiT supporting extract/lego/cover with CFG.",
        "rel_path": "base/ace-step-1.5-base-q8_0.gguf",
    },
    {
        "package_id": "yue2_main_q8_0",
        "family": "yue2",
        "variant": "q8_0",
        "display_name": "YuE2-3B Main (Q8_0)",
        "size_gb": 4.27,
        "recommended": True,
        "description": "Quantized YuE2-3B AR/NAR music generator with symbolic ABC Chain-of-Thought.",
        "rel_path": "yue2-3b-q8_0.gguf",
    },
    {
        "package_id": "yue2_main_q4_0",
        "family": "yue2",
        "variant": "q4_0",
        "display_name": "YuE2-3B Main (Q4_0)",
        "size_gb": 2.40,
        "recommended": False,
        "description": "Ultra-light 4-bit YuE2-3B weights.",
        "rel_path": "yue2-3b-q4_0.gguf",
    },
    {
        "package_id": "yue2_main_bf16",
        "family": "yue2",
        "variant": "bf16",
        "display_name": "YuE2-3B Main (BF16)",
        "size_gb": 7.26,
        "recommended": False,
        "description": "Unquantized BF16 YuE2-3B weights for RTX 5080 16 GB.",
        "rel_path": "yue2-3b-bf16.gguf",
    },
    {
        "package_id": "yue2_vae_f16",
        "family": "yue2",
        "variant": "vae_f16",
        "display_name": "YuE2 Oobleck VAE (F16)",
        "size_gb": 0.27,
        "recommended": True,
        "description": "Required F16 VAE decoder for YuE2.",
        "rel_path": "yue2-vae-f16.gguf",
    },
    {
        "package_id": "yue2_vae_f32",
        "family": "yue2",
        "variant": "vae_f32",
        "display_name": "YuE2 Oobleck VAE (F32)",
        "size_gb": 0.53,
        "recommended": False,
        "description": "Full-precision F32 VAE decoder for YuE2.",
        "rel_path": "yue2-vae-f32.gguf",
    },
]

BUILTIN_PRESETS = [
    {
        "id": "builtin-indie-acoustic",
        "name": "Indie Acoustic",
        "family": "ace_step",
        "style": "indie pop, warm acoustic guitar, female vocals, uplifting, 110 bpm",
        "lyrics": "[verse]\nCity lights are fading into gold\nEvery quiet story left untold\n[chorus]\nWe are dancing through the midnight rain\nNothing left to lose and all to gain",
        "params": {"bpm": 110, "language": "en"},
    },
    {
        "id": "builtin-neon-synthwave",
        "name": "Neon Synthwave",
        "family": "ace_step",
        "style": "upbeat synthwave, retro 80s, analog synth bass, driving drums, female vocals, 122 bpm",
        "lyrics": "[verse]\nChrome horizon burning in the night\nChasing shadows at the speed of light\n[chorus]\nTurn the radio up, never slowing down\nWe own the neon skyline of this town",
        "params": {"bpm": 122, "language": "en"},
    },
    {
        "id": "builtin-cyber-metal",
        "name": "Cyber Metal",
        "family": "ace_step",
        "style": "cyber metal, heavy distorted guitars, industrial synths, double kick drums, aggressive male vocals, 145 bpm",
        "lyrics": "[verse]\nSteel and static running through my veins\nBreaking out of algorithmic chains\n[chorus]\nRise above the noise, shatter the machine\nLoudest revolution you have ever seen",
        "params": {"bpm": 145, "language": "en"},
    },
    {
        "id": "builtin-lofi-chill",
        "name": "Lo-Fi Chill",
        "family": "ace_step",
        "style": "lo-fi hip hop, warm Rhodes piano, dusty vinyl crackle, mellow bass, instrumental, 82 bpm",
        "lyrics": "[instrumental]",
        "params": {"bpm": 82, "language": "en"},
    },
]
