# comfy_workflows.py - 프롬프트 항상 강화 (원래대로)
import random
import copy
import os
from typing import Dict, Optional, Any, Tuple

# 환경 변수 로드
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    print("⚠️ python-dotenv가 설치되지 않았습니다. .env 파일을 사용하려면 설치하세요.")
    print("pip install python-dotenv")

# 기본값 설정
DEFAULT_VIDEO_PROMPT = os.getenv("DEFAULT_VIDEO_PROMPT", "high quality, detailed, smooth motion, cinematic")
DEFAULT_NEGATIVE_PROMPT = os.getenv("DEFAULT_NEGATIVE_PROMPT", "blurry, low quality, worst quality, static")
DEFAULT_IMAGE_PROMPT = os.getenv("DEFAULT_IMAGE_PROMPT", "high quality, detailed, masterpiece")
DEFAULT_IMAGE_NEGATIVE = os.getenv("DEFAULT_IMAGE_NEGATIVE", "blurry, low quality, worst quality")

# 크기 및 파라미터 제한
DEFAULT_WIDTH = 768
DEFAULT_HEIGHT = 768
DEFAULT_BATCH_SIZE = 1
MIN_SIZE = 256
MAX_SIZE = 2048
MIN_STEPS = 1
MAX_STEPS = 150
MIN_CFG = 1.0
MAX_CFG = 30.0
SEED_MAX = 2 ** 32 - 1

# 비디오 설정
DEFAULT_VIDEO_FRAMES = 20
DEFAULT_VIDEO_FPS = 8
MIN_FRAMES = 8
MAX_FRAMES = 120

# 공통 네거티브 프롬프트
COMMON_NEGATIVE = "text, watermark, lowres, low quality, worst quality, deformed, glitch, low contrast, noisy, saturation, blurry"

# 유효한 샘플러 및 스케줄러
VALID_SAMPLERS = ["euler", "euler_a", "heun", "dpm_2", "dpm_2_a", "lms", "dpm_fast", "dpm_adaptive",
                  "dpmpp_2s_a", "dpmpp_2m", "dpmpp_sde", "dpmpp_2m_sde", "dpmpp_3m_sde", "ddim", "uni_pc", "uni_pc_bh2"]
VALID_SCHEDULERS = ["normal", "karras", "exponential", "simple", "ddim_uniform"]

# 모델 프리셋
MODEL_PRESETS = {
    "dreamshaper": {
        "name": "DreamShaper 8",
        "file": "dreamshaper_8.safetensors",
        "description": "범용 모델 - 사실적이고 예술적인 이미지 생성에 적합",
        "steps": 28,
        "cfg": 7.5,
        "sampler": "dpmpp_2m",
        "scheduler": "karras",
        "negative": "text, watermark, lowres, low quality, worst quality, deformed"
    },
    "realistic": {
        "name": "Realistic Vision V5.1",
        "file": "realisticVisionV51_v51VAE.safetensors",
        "description": "사실적인 사진 스타일",
        "steps": 33,
        "cfg": 8.0,
        "sampler": "dpmpp_2m",
        "scheduler": "karras",
        "negative": "cartoon, anime, painting, illustration, worst quality, low quality, blurry, bad hands"
    },
    "anime": {
        "name": "Anything V5",
        "file": "anythingV5_PrtRE.safetensors",
        "description": "애니메이션 스타일",
        "steps": 28,
        "cfg": 8.5,
        "sampler": "euler",
        "scheduler": "normal",
        "negative": "realistic, photo, 3d, lowres, bad anatomy, bad hands, text, error"
    }
}

# ✅ 모델별 품질 키워드 (항상 적용)
MODEL_QUALITY_KEYWORDS = {
    "dreamshaper": {
        "image": "masterpiece, best quality, highly detailed, sharp focus",
        "video": "centered composition, clear and sharp, highly detailed, static pose"
    },
    "realistic": {
        "image": "photorealistic, 4k, ultra detailed, sharp focus, professional photography",
        "video": "centered composition, photorealistic, highly detailed, professional photography, static pose"
    },
    "anime": {
        "image": "anime masterpiece, best quality, highly detailed, vibrant colors, clean lines",
        "video": "anime style, centered composition, highly detailed, vibrant colors, clean lines, static pose"
    }
}

# ✅ 모델별 네거티브 키워드
MODEL_NEGATIVE_KEYWORDS = {
    "dreamshaper": "blurry, low quality, worst quality, bad quality, deformed, ugly, distorted",
    "realistic": "cartoon, anime, painting, illustration, low quality, worst quality, blurry, bad anatomy, bad hands",
    "anime": "realistic, photo, photorealistic, 3d render, low quality, worst quality, blurry, bad anatomy"
}


# ✅ 헬퍼 함수
def enhance_prompt(prompt: str, model: str, content_type: str = "image") -> str:
    """모델별 프롬프트 강화 (항상 적용)"""
    if model not in MODEL_QUALITY_KEYWORDS:
        model = "dreamshaper"

    keywords = MODEL_QUALITY_KEYWORDS[model][content_type]
    return f"{prompt}, {keywords}"


def get_negative_prompt(base_negative: Optional[str], model: str, content_type: str = "image") -> str:
    """모델별 네거티브 프롬프트"""
    if model not in MODEL_NEGATIVE_KEYWORDS:
        model = "dreamshaper"

    model_negative = MODEL_NEGATIVE_KEYWORDS[model]

    if content_type == "video":
        video_negative = "extra limbs, extra tails, duplicate, multiple subjects, motion blur"
        model_negative = f"{model_negative}, {video_negative}"

    if base_negative:
        return f"{base_negative}, {model_negative}"
    return model_negative


def validate_parameters(width: int, height: int, steps: Optional[int], cfg: Optional[float]) -> Tuple[
    int, int, Optional[int], Optional[float]]:
    """파라미터 검증 및 조정"""
    try:
        width = int(width)
        height = int(height)
    except (ValueError, TypeError):
        width, height = DEFAULT_WIDTH, DEFAULT_HEIGHT

    width = max(MIN_SIZE, min(MAX_SIZE, width))
    width = (width // 8) * 8
    height = max(MIN_SIZE, min(MAX_SIZE, height))
    height = (height // 8) * 8

    if steps is not None:
        try:
            steps = int(steps)
            steps = max(MIN_STEPS, min(MAX_STEPS, steps))
        except (ValueError, TypeError):
            steps = None

    if cfg is not None:
        try:
            cfg = float(cfg)
            cfg = max(MIN_CFG, min(MAX_CFG, cfg))
        except (ValueError, TypeError):
            cfg = None

    return width, height, steps, cfg


# ✅ 메인 워크플로우 함수들
def get_txt2img_workflow(
        prompt: str = None,
        model: str = "dreamshaper",
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        steps: Optional[int] = None,
        cfg: Optional[float] = None,
        seed: Optional[int] = None,
        negative_prompt: Optional[str] = None
) -> Dict[str, Any]:
    """텍스트에서 이미지 생성 워크플로우 (항상 프롬프트 강화)"""

    if not prompt:
        prompt = DEFAULT_IMAGE_PROMPT

    prompt = str(prompt).strip()
    if not prompt:
        raise ValueError("프롬프트가 비어있습니다")

    if model not in MODEL_PRESETS:
        model = "dreamshaper"

    preset = MODEL_PRESETS[model]
    width, height, steps, cfg = validate_parameters(width, height, steps, cfg)

    if seed is None:
        seed = random.randint(0, SEED_MAX)

    # ✅ 항상 프롬프트 강화
    enhanced_prompt = enhance_prompt(prompt, model, "image")

    # ✅ 네거티브는 항상 모델별로
    enhanced_negative = get_negative_prompt(negative_prompt, model, "image")

    workflow = {
        "3": {
            "inputs": {
                "seed": seed,
                "steps": steps if steps else preset["steps"],
                "cfg": cfg if cfg else preset["cfg"],
                "sampler_name": preset["sampler"],
                "scheduler": preset["scheduler"],
                "denoise": 1.0,
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0]
            },
            "class_type": "KSampler"
        },
        "4": {
            "inputs": {
                "ckpt_name": preset["file"]
            },
            "class_type": "CheckpointLoaderSimple"
        },
        "5": {
            "inputs": {
                "width": width,
                "height": height,
                "batch_size": 1
            },
            "class_type": "EmptyLatentImage"
        },
        "6": {
            "inputs": {
                "text": enhanced_prompt,  # ✅ 항상 강화된 프롬프트
                "clip": ["4", 1]
            },
            "class_type": "CLIPTextEncode"
        },
        "7": {
            "inputs": {
                "text": enhanced_negative,  # ✅ 항상 강화된 네거티브
                "clip": ["4", 1]
            },
            "class_type": "CLIPTextEncode"
        },
        "8": {
            "inputs": {
                "samples": ["3", 0],
                "vae": ["4", 2]
            },
            "class_type": "VAEDecode"
        },
        "9": {
            "inputs": {
                "filename_prefix": "ComfyUI",
                "images": ["8", 0]
            },
            "class_type": "SaveImage"
        }
    }

    return workflow


def get_svd_workflow(
        prompt: str = None,
        model: str = "dreamshaper",
        width: int = 1024,
        height: int = 576,
        frames: int = 20,
        fps: int = 8,
        motion_bucket_id: int = 90,
        steps: Optional[int] = None,
        cfg: Optional[float] = None,
        seed: Optional[int] = None,
        negative_prompt: Optional[str] = None
) -> Dict[str, Any]:
    """SVD 워크플로우 (항상 프롬프트 강화)"""

    if not prompt or not prompt.strip():
        raise ValueError("프롬프트가 비어있습니다")

    if model not in MODEL_PRESETS:
        model = "dreamshaper"

    preset = MODEL_PRESETS[model]

    # ✅ 항상 프롬프트 강화
    enhanced_prompt = enhance_prompt(prompt, model, "video")

    if seed is None:
        seed = random.randint(0, SEED_MAX)

    # ✅ 네거티브 강화
    enhanced_negative = get_negative_prompt(negative_prompt, model, "video")

    workflow = {
        # === 1단계: 이미지 생성 ===
        "1": {
            "inputs": {
                "ckpt_name": preset["file"]
            },
            "class_type": "CheckpointLoaderSimple"
        },
        "2": {
            "inputs": {
                "text": enhanced_prompt,  # ✅ 항상 강화
                "clip": ["1", 1]
            },
            "class_type": "CLIPTextEncode"
        },
        "3": {
            "inputs": {
                "text": enhanced_negative,
                "clip": ["1", 1]
            },
            "class_type": "CLIPTextEncode"
        },
        "4": {
            "inputs": {
                "width": width,
                "height": height,
                "batch_size": 1
            },
            "class_type": "EmptyLatentImage"
        },
        "5": {
            "inputs": {
                "seed": seed,
                "steps": (steps if steps else preset["steps"]) + 15,
                "cfg": (cfg if cfg else preset["cfg"]) + 1.5,
                "sampler_name": preset["sampler"],
                "scheduler": preset["scheduler"],
                "denoise": 1.0,
                "model": ["1", 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0]
            },
            "class_type": "KSampler"
        },
        "6": {
            "inputs": {
                "samples": ["5", 0],
                "vae": ["1", 2]
            },
            "class_type": "VAEDecode"
        },

        # === 2단계: SVD ===
        "10": {
            "inputs": {
                "ckpt_name": "svd_xt.safetensors"
            },
            "class_type": "ImageOnlyCheckpointLoader"
        },
        "11": {
            "inputs": {
                "width": width,
                "height": height,
                "video_frames": frames,
                "motion_bucket_id": motion_bucket_id,
                "fps": fps,
                "augmentation_level": 0.0,
                "clip_vision": ["10", 1],
                "vae": ["10", 2],
                "init_image": ["6", 0]
            },
            "class_type": "SVD_img2vid_Conditioning"
        },
        "12": {
            "inputs": {
                "model": ["10", 0],
                "min_cfg": 1.0
            },
            "class_type": "VideoLinearCFGGuidance"
        },
        "13": {
            "inputs": {
                "seed": seed + 1,
                "steps": 30,
                "cfg": 2.5,
                "sampler_name": "euler",
                "scheduler": "karras",
                "denoise": 1.0,
                "model": ["12", 0],
                "positive": ["11", 0],
                "negative": ["11", 1],
                "latent_image": ["11", 2]
            },
            "class_type": "KSampler"
        },
        "14": {
            "inputs": {
                "samples": ["13", 0],
                "vae": ["10", 2]
            },
            "class_type": "VAEDecode"
        },
        "15": {
            "inputs": {
                "frame_rate": fps,
                "loop_count": 0,
                "filename_prefix": "SVD_output",
                "format": "video/h264-mp4",
                "pix_fmt": "yuv420p",
                "crf": 22,
                "save_output": True,
                "pingpong": False,
                "images": ["14", 0]
            },
            "class_type": "VHS_VideoCombine"
        }
    }

    return workflow


def list_available_models() -> Dict[str, Dict[str, str]]:
    """사용 가능한 모델 목록 반환"""
    return {
        key: {
            "name": preset["name"],
            "description": preset["description"],
            "file": preset["file"]
        }
        for key, preset in MODEL_PRESETS.items()
    }


def get_model_info(model_key: str) -> Optional[Dict[str, Any]]:
    """특정 모델의 정보 반환"""
    if model_key in MODEL_PRESETS:
        return copy.deepcopy(MODEL_PRESETS[model_key])
    return None
