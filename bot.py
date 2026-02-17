# bot.py - Discord 품질 최적화 버전 (프롬프트 항상 강화)
import discord
from discord.ext import commands
from discord import app_commands
import os
import aiohttp
import urllib.parse
import re
import json
import time
import asyncio
import io
from PIL import Image
from dotenv import load_dotenv
from gemini import GeminiAgent
from comfy_workflows import get_txt2img_workflow, get_svd_workflow, list_available_models, MODEL_PRESETS

load_dotenv()
DISCORD_TOKEN = os.getenv('DISCORD_TOKEN')
COMFYUI_URL = os.getenv('COMFYUI_URL', 'http://127.0.0.1:7860')
TRANSLATION_MODEL = os.getenv('TRANSLATION_MODEL', 'models/gemini-2.0-flash')

# 상수 정의
COMFY_TIMEOUT = 60
COMFY_POLL_INTERVAL = [0.5, 0.5, 1, 1, 1, 2, 2, 2, 3, 3]
SEARCH_TIMEOUT = 10

intents = discord.Intents.default()
intents.message_content = True


class MyBot(commands.Bot):
    def __init__(self):
        super().__init__(command_prefix='!', intents=intents)
        self.gemini_agent = None
        self.comfy_available = False
        self.session = None

    async def setup_hook(self):
        self.session = aiohttp.ClientSession()
        print("=" * 50)
        print("Syncing slash commands...")
        await self.tree.sync()
        print("✅ Slash commands synced")
        print("=" * 50)

    async def close(self):
        if self.session:
            await self.session.close()
        await super().close()

    async def check_comfy_connection(self):
        """ComfyUI 연결 확인"""
        try:
            async with self.session.get(
                    f"{COMFYUI_URL}/system_stats",
                    timeout=aiohttp.ClientTimeout(total=5)
            ) as response:
                if response.status == 200:
                    print(f"✅ ComfyUI connected")
                    self.comfy_available = True
                    return True
        except Exception as e:
            print(f"❌ ComfyUI not available: {type(e).__name__}")
            self.comfy_available = False
        return False

    def contains_korean(self, text):
        """한글 포함 여부 확인"""
        return bool(re.search('[가-힣]', text))

    async def translate_to_english(self, text):
        """Gemini를 사용한 번역"""
        if not self.gemini_agent:
            return None

        try:
            translation_prompt = (
                "Translate the following Korean text to English for Stable Diffusion. "
                "Keep it concise. Only return the English translation.\n\n"
                f"Korean: {text}\n"
                "English:"
            )

            translation = await asyncio.to_thread(
                self.gemini_agent.get_response,
                translation_prompt,
                retry=False
            )

            translation = translation.replace("English:", "").strip()

            error_keywords = ["⚠️", "실패", "오류", "error", "failed", "ClientError", "quota", "exceeded"]
            if any(keyword in translation.lower() for keyword in error_keywords):
                print(f"⚠️ Translation failed (error detected): '{translation}'")
                return None

            if translation and 10 <= len(translation) <= 500:
                print(f"📝 Translated: '{translation}'")
                return translation
            else:
                print(f"⚠️ Translation invalid (length: {len(translation)})")
                return None

            return None

        except Exception as e:
            print(f"❌ Translation error: {type(e).__name__}")
            return None

    async def on_ready(self):
        print("=" * 50)
        print(f'✅ Logged in as {self.user} (ID: {self.user.id})')
        print(f'Bot is in {len(self.guilds)} guilds')
        print(f'ComfyUI URL: {COMFYUI_URL}')

        await self.check_comfy_connection()

        try:
            self.gemini_agent = GeminiAgent(
                system_instruction="너는 친절한 Discord 봇이야. 간결하게 답변해.",
                auto_fallback=True
            )
            print(f"✅ Gemini model loaded: {self.gemini_agent.model_name}")
        except Exception as e:
            print(f"❌ Gemini failed: {type(e).__name__}")
            import traceback
            traceback.print_exc()
        print("=" * 50)

    async def safe_send_message(self, channel, content, **kwargs):
        if not content:
            return
        if len(content) <= 2000:
            return await channel.send(content, **kwargs)

        parts = []
        while len(content) > 2000:
            split_idx = content.rfind('\n', 0, 2000)
            if split_idx == -1:
                split_idx = 1990
            parts.append(content[:split_idx])
            content = content[split_idx:].strip()
        parts.append(content)

        for i, p in enumerate(parts[:3]):
            if p:
                await channel.send(p, **kwargs)

    def compress_image_to_jpeg(self, image_data: bytes, quality: int = 92) -> bytes:
        """PNG를 고품질 JPEG로 압축 (용량 50-70% 감소)"""
        try:
            img = Image.open(io.BytesIO(image_data))

            # RGB로 변환 (JPEG는 투명도 미지원)
            if img.mode in ('RGBA', 'LA', 'P'):
                background = Image.new('RGB', img.size, (255, 255, 255))
                if img.mode == 'P':
                    img = img.convert('RGBA')
                if img.mode in ('RGBA', 'LA'):
                    background.paste(img, mask=img.split()[-1])
                    img = background
                else:
                    img = background
            elif img.mode != 'RGB':
                img = img.convert('RGB')

            # JPEG로 저장
            output = io.BytesIO()
            img.save(output, format='JPEG', quality=quality, optimize=True)
            output.seek(0)

            compressed_size = len(output.getvalue())
            original_size = len(image_data)
            reduction = ((original_size - compressed_size) / original_size) * 100

            print(f"📦 Compressed: {original_size / 1024:.1f}KB → {compressed_size / 1024:.1f}KB ({reduction:.1f}% 감소)")

            return output.getvalue()

        except Exception as e:
            print(f"⚠️ Compression failed: {e}, using original")
            return image_data

    async def handle_image_generation(self, ctx_or_interaction, prompt, model="dreamshaper"):
        print(f"\n{'=' * 50}")
        print(f"🎨 IMAGE GENERATION (ComfyUI)")
        print(f"Original Prompt: '{prompt}'")
        print(f"Model: {model}")

        is_interaction = isinstance(ctx_or_interaction, discord.Interaction)
        send_func = ctx_or_interaction.followup.send if is_interaction else ctx_or_interaction.channel.send

        # 한글 번역
        if self.contains_korean(prompt):
            print(f"🔄 Korean detected, translating...")
            translated_prompt = await self.translate_to_english(prompt)
            if translated_prompt:
                print(f"✅ Translated: '{translated_prompt}'")
                prompt = translated_prompt
            else:
                print(f"⚠️ Translation failed, using original")

        if not self.comfy_available:
            await self.check_comfy_connection()

        if not self.comfy_available:
            print("❌ ComfyUI not available")
            await send_func(content="⚠️ ComfyUI가 실행되지 않았습니다.")
            return

        try:
            workflow = get_txt2img_workflow(
                prompt=prompt,
                model=model,
                width=768,
                height=768
            )

            prompt_data = {"prompt": workflow}
            print(f"Sending to ComfyUI...")

            # Prompt 제출
            async with self.session.post(
                    f"{COMFYUI_URL}/prompt",
                    json=prompt_data,
                    timeout=aiohttp.ClientTimeout(total=10)
            ) as response:
                if response.status != 200:
                    print(f"❌ Failed: {response.status}")
                    await send_func(content="⚠️ 이미지 생성 요청 실패")
                    return

                result = await response.json()
                prompt_id = result.get('prompt_id')
                print(f"✅ Prompt ID: {prompt_id}")

            # 완료 대기
            for attempt in range(COMFY_TIMEOUT):
                wait_time = COMFY_POLL_INTERVAL[min(attempt, len(COMFY_POLL_INTERVAL) - 1)]
                await asyncio.sleep(wait_time)

                async with self.session.get(f"{COMFYUI_URL}/history/{prompt_id}") as hist_resp:
                    if hist_resp.status == 200:
                        history = await hist_resp.json()

                        if prompt_id in history:
                            outputs = history[prompt_id].get('outputs', {})
                            print(f"[{attempt + 1}s] Complete!")

                            for node_id, output in outputs.items():
                                if 'images' in output:
                                    for img_data in output['images']:
                                        filename = img_data['filename']
                                        subfolder = img_data.get('subfolder', '')
                                        folder_type = img_data.get('type', 'output')

                                        img_url = f"{COMFYUI_URL}/view?filename={filename}&type={folder_type}"
                                        if subfolder:
                                            img_url += f"&subfolder={subfolder}"

                                        async with self.session.get(img_url) as img_resp:
                                            if img_resp.status == 200:
                                                image_data = await img_resp.read()
                                                print(f"✅ Downloaded ({len(image_data) / 1024:.1f}KB)")

                                                # JPEG 압축 적용
                                                compressed_data = self.compress_image_to_jpeg(image_data, quality=92)

                                                file = discord.File(
                                                    io.BytesIO(compressed_data),
                                                    filename="generated.jpg"
                                                )
                                                await send_func(file=file)
                                                print(f"✅ Uploaded to Discord")

                                                del image_data, compressed_data
                                                return
                        else:
                            print(f"[{attempt + 1}s] Processing...")

            print(f"❌ Timeout")
            await send_func(content="⚠️ 시간 초과")

        except asyncio.TimeoutError:
            print(f"❌ Timeout Error")
            await send_func(content="⏱️ ComfyUI 응답 시간 초과")
        except aiohttp.ClientError as e:
            print(f"❌ Network Error: {type(e).__name__}")
            await send_func(content=f"🌐 네트워크 오류")
        except Exception as e:
            print(f"❌ Error: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            await send_func(content=f"⚠️ 실패: {type(e).__name__}")

    async def handle_video_generation(self, ctx_or_interaction, prompt, model="dreamshaper", frames=20, motion=90):
        """SVD 영상 생성 (Discord 최적화)"""
        print(f"\n{'=' * 50}")
        print(f"🎬 SVD VIDEO GENERATION")
        print(f"Original Prompt: '{prompt}'")
        print(f"Model: {model}, Frames: {frames}, Motion: {motion}")

        is_interaction = isinstance(ctx_or_interaction, discord.Interaction)
        send_func = ctx_or_interaction.followup.send if is_interaction else ctx_or_interaction.channel.send

        # 한글 번역
        if self.contains_korean(prompt):
            print(f"🔄 Korean detected, translating...")
            translated_prompt = await self.translate_to_english(prompt)
            if translated_prompt:
                print(f"✅ Translated: '{translated_prompt}'")
                prompt = translated_prompt
            else:
                print(f"⚠️ Translation failed, using original")

        if not self.comfy_available:
            await self.check_comfy_connection()

        if not self.comfy_available:
            print("❌ ComfyUI not available")
            await send_func(content="⚠️ ComfyUI가 실행되지 않았습니다.")
            return

        try:
            workflow = get_svd_workflow(
                prompt=prompt,
                model=model,
                width=1024,
                height=576,
                frames=frames,
                fps=8,
                motion_bucket_id=motion
            )

            prompt_data = {"prompt": workflow}
            print(f"Sending to ComfyUI...")

            # Prompt 제출
            async with self.session.post(
                    f"{COMFYUI_URL}/prompt",
                    json=prompt_data,
                    timeout=aiohttp.ClientTimeout(total=10)
            ) as response:
                if response.status != 200:
                    print(f"❌ Failed: {response.status}")
                    await send_func(content="⚠️ 영상 생성 요청 실패")
                    return

                result = await response.json()
                prompt_id = result.get('prompt_id')
                print(f"✅ Prompt ID: {prompt_id}")

            # 완료 대기 (영상은 시간이 더 걸림)
            for attempt in range(120):  # 2분
                wait_time = 2 if attempt < 10 else 3
                await asyncio.sleep(wait_time)

                async with self.session.get(f"{COMFYUI_URL}/history/{prompt_id}") as hist_resp:
                    if hist_resp.status == 200:
                        history = await hist_resp.json()

                        if prompt_id in history:
                            outputs = history[prompt_id].get('outputs', {})
                            print(f"[{attempt * wait_time}s] Complete!")

                            for node_id, output in outputs.items():
                                if 'gifs' in output:
                                    for video_data in output['gifs']:
                                        filename = video_data['filename']
                                        subfolder = video_data.get('subfolder', '')
                                        folder_type = video_data.get('type', 'output')

                                        video_url = f"{COMFYUI_URL}/view?filename={filename}&type={folder_type}"
                                        if subfolder:
                                            video_url += f"&subfolder={subfolder}"

                                        async with self.session.get(video_url) as video_resp:
                                            if video_resp.status == 200:
                                                video_bytes = await video_resp.read()
                                                file_size_mb = len(video_bytes) / (1024 * 1024)
                                                print(f"✅ Downloaded ({file_size_mb:.2f}MB)")

                                                file = discord.File(
                                                    io.BytesIO(video_bytes),
                                                    filename=f"svd_{filename}"
                                                )

                                                embed = discord.Embed(
                                                    title="🎬 SVD 영상 생성 완료!",
                                                    description=f"**프롬프트:** {prompt}\n**모델:** {model}\n**프레임:** {frames}\n**모션:** {motion}\n**용량:** {file_size_mb:.2f}MB",
                                                    color=discord.Color.green()
                                                )

                                                await send_func(embed=embed, file=file)
                                                print(f"✅ Uploaded to Discord")

                                                del video_bytes
                                                return
                        else:
                            print(f"[{attempt * wait_time}s] Processing...")

            print(f"❌ Timeout")
            await send_func(content="⚠️ 영상 생성 시간 초과 (2분)")

        except Exception as e:
            print(f"❌ Error: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            await send_func(content=f"⚠️ 영상 생성 실패: {type(e).__name__}")

    async def on_message(self, message):
        if message.author == self.user:
            return

        if message.content.startswith('!'):
            await self.process_commands(message)
            return

        if self.user in message.mentions:
            if not self.gemini_agent:
                await message.channel.send("Gemini is not connected.")
                return

            clean_content = message.content.replace(f'<@{self.user.id}>', '').strip()

            if not clean_content:
                await message.channel.send("Hello!")
                return

            async with message.channel.typing():
                try:
                    response = self.gemini_agent.get_response(clean_content)
                except Exception as e:
                    response = "⚠️ 대화 서비스 오류"
                    print(f"❌ Gemini error: {type(e).__name__}")

            await self.safe_send_message(message.channel, response)


bot = MyBot()


# Discord 명령어
@bot.tree.command(name="그려줘", description="AI 이미지 생성 (고품질)")
@app_commands.describe(
    prompt='이미지 설명',
    model='모델 선택'
)
@app_commands.choices(model=[
    app_commands.Choice(name='DreamShaper (범용)', value='dreamshaper'),
    app_commands.Choice(name='Realistic (사실적)', value='realistic'),
    app_commands.Choice(name='Anime (애니메이션)', value='anime'),
])
async def draw_ko(interaction: discord.Interaction, prompt: str, model: str = "dreamshaper"):
    """이미지 생성 - 768x768 고품질"""
    if model not in MODEL_PRESETS:
        available = ", ".join(MODEL_PRESETS.keys())
        await interaction.response.send_message(f"⚠️ 잘못된 모델입니다. 사용 가능: {available}")
        return

    await interaction.response.defer()
    await bot.handle_image_generation(interaction, prompt, model)


@bot.tree.command(name="영상만들기", description="텍스트로 영상 생성 (SVD - Discord 최적화)")
@app_commands.describe(
    prompt='영상 설명',
    model='모델 선택',
    frames='프레임 수 (20 권장)',
    motion='모션 강도 (낮음: 80-100, 보통: 110-130, 높음: 140-160)'
)
@app_commands.choices(
    model=[
        app_commands.Choice(name='DreamShaper (범용)', value='dreamshaper'),
        app_commands.Choice(name='Realistic (사실적)', value='realistic'),
        app_commands.Choice(name='Anime (애니메이션)', value='anime'),
    ],
    frames=[
        app_commands.Choice(name='14 (1.4초)', value=14),
        app_commands.Choice(name='20 (2초) 권장 - Discord 최적화', value=20),
        app_commands.Choice(name='25 (2.5초)', value=25),
    ]
)
async def video_generate(
        interaction: discord.Interaction,
        prompt: str,
        model: str = "dreamshaper",
        frames: int = 20,
        motion: int = 90
):
    """SVD 영상 생성 - 품질↑ 용량↓"""
    await interaction.response.defer()
    await bot.handle_video_generation(interaction, prompt, model, frames, motion)


@bot.tree.command(name="상태", description="봇 상태 확인")
async def status_ko(interaction: discord.Interaction):
    """봇 상태 확인"""
    gemini_status = "✅ 연결됨" if bot.gemini_agent else "❌ 연결 안됨"
    comfy_status = "✅ 사용 가능" if bot.comfy_available else "❌ 사용 불가"

    if bot.gemini_agent:
        stats = bot.gemini_agent.get_usage_stats()
        model_info = f" ({stats['current_model'].split('/')[-1]})"
        gemini_info = f" | 요청: {stats['request_count']}회"
    else:
        model_info = ""
        gemini_info = ""

    msg = (
        "**🤖 봇 상태 (품질 최적화 버전)**\n\n"
        f"**💬 Gemini:** {gemini_status}{model_info}{gemini_info}\n"
        f"**🎨 ComfyUI:** {comfy_status}\n"
        f"**📡 서버:** {len(bot.guilds)}개\n"
        f"**⏱️ Ping:** {round(bot.latency * 1000)}ms\n\n"
        "**품질 향상:**\n"
        "• 이미지: 768x768 고해상도 + 28-33 steps\n"
        "• 영상: 1024x576 + 품질 최적화\n"
        "• Discord 8MB 최적화 적용\n"
        "• 프롬프트 자동 강화 (모델별 최적화)\n\n"
        "**명령어:**\n"
        "• `/그려줘` - 이미지 생성\n"
        "• `/영상만들기` - SVD 영상 생성\n"
        "• `/상태` - 봇 상태"
    )

    await interaction.response.send_message(msg)


@bot.tree.command(name="도움말", description="봇 사용법")
async def help_ko(interaction: discord.Interaction):
    help_text = (
        "**🤖 Discord Bot 사용법 (품질 최적화 버전)**\n\n"
        "**🎨 이미지 생성**\n"
        "• `/그려줘 [설명]`: 768x768 고품질 이미지\n"
        "• 모델: DreamShaper/Realistic/Anime\n"
        "• 한글/영어 모두 지원\n"
        "• 자동 JPEG 압축 (용량 50% 감소)\n"
        "• 프롬프트 자동 강화 적용\n\n"
        "**🎬 영상 생성 (SVD)**\n"
        "• `/영상만들기 [설명]`: 1024x576 고품질 영상\n"
        "• 프레임: 14/20(권장)/25\n"
        "• Discord 8MB 최적화\n"
        "• 모션 강도: 80-100(낮음), 110-130(보통), 140-160(높음)\n\n"
        "**💬 AI 대화**\n"
        "• 봇 멘션: `@봇이름 안녕?`\n\n"
        "**📊 정보**\n"
        "• `/상태`: 봇 상태 확인\n"
        "• `/도움말`: 이 메시지"
    )
    await interaction.response.send_message(help_text)


if __name__ == "__main__":
    if DISCORD_TOKEN:
        print("Starting Bot (Quality Optimized)...")
        bot.run(DISCORD_TOKEN)
    else:
        print("❌ DISCORD_TOKEN not found")
