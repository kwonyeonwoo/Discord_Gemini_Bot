# ComfyUI Workflow for Text-to-Image Generation
import random

BASIC_WORKFLOW = {
    "3": {
        "inputs": {
            "seed": 0,
            "steps": 20,
            "cfg": 7.0,
            "sampler_name": "euler",
            "scheduler": "normal",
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
            "ckpt_name": "dreamshaper_8.safetensors"
        },
        "class_type": "CheckpointLoaderSimple"
    },
    "5": {
        "inputs": {
            "width": 512,
            "height": 512,
            "batch_size": 1
        },
        "class_type": "EmptyLatentImage"
    },
    "6": {
        "inputs": {
            "text": "beautiful scenery",
            "clip": ["4", 1]
        },
        "class_type": "CLIPTextEncode"
    },
    "7": {
        "inputs": {
            "text": "text, watermark, lowres, low quality, worst quality, deformed, glitch, low contrast, noisy, saturation, blurry",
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


def get_txt2img_workflow(prompt, width=512, height=512, steps=20, cfg=7.0, seed=None):
    """
    텍스트-이미지 생성 워크플로우 반환

    Args:
        prompt (str): 이미지 생성 프롬프트
        width (int): 이미지 너비
        height (int): 이미지 높이
        steps (int): 샘플링 스텝 수
        cfg (float): CFG 스케일
        seed (int): 랜덤 시드 (None이면 랜덤 생성)

    Returns:
        dict: ComfyUI 워크플로우
    """
    import copy

    workflow = copy.deepcopy(BASIC_WORKFLOW)

    # 프롬프트 설정
    workflow["6"]["inputs"]["text"] = prompt

    # 이미지 크기 설정
    workflow["5"]["inputs"]["width"] = width
    workflow["5"]["inputs"]["height"] = height

    # 샘플링 설정
    workflow["3"]["inputs"]["steps"] = steps
    workflow["3"]["inputs"]["cfg"] = cfg

    # 시드 설정
    if seed is None:
        seed = random.randint(0, 2 ** 32 - 1)
    workflow["3"]["inputs"]["seed"] = seed

    return workflow
