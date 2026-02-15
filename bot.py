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
from dotenv import load_dotenv
from gemini import GeminiAgent
from comfy_workflows import get_txt2img_workflow

load_dotenv()
DISCORD_TOKEN = os.getenv('DISCORD_TOKEN')
COMFYUI_URL = os.getenv('COMFYUI_URL', 'http://127.0.0.1:7860')

intents = discord.Intents.default()
intents.message_content = True


class MyBot(commands.Bot):
    def __init__(self):
        super().__init__(command_prefix='!', intents=intents)
        self.gemini_agent = None
        self.comfy_available = False

    async def setup_hook(self):
        print("=" * 50)
        print("Syncing slash commands...")
        await self.tree.sync()
        print("✅ Slash commands synced")
        print("=" * 50)

    async def check_comfy_connection(self):
        """ComfyUI 연결 확인"""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                        f"{COMFYUI_URL}/system_stats",
                        timeout=aiohttp.ClientTimeout(total=5)
                ) as response:
                    if response.status == 200:
                        stats = await response.json()
                        print(f"✅ ComfyUI connected")
                        self.comfy_available = True
                        return True
        except Exception as e:
            print(f"❌ ComfyUI not available: {type(e).__name__}")
            self.comfy_available = False
        return False

    def contains_korean(self, text):
        """한글이 포함되어 있는지 확인"""
        return bool(re.search('[가-힣]', text))

    async def translate_to_english(self, text):
        """Gemini를 사용해서 한글을 영어로 번역"""
        if not self.gemini_agent:
            return None

        try:
            translation_prompt = (
                f"Translate the following Korean text to English for Stable Diffusion image generation. "
                f"Keep it concise and use descriptive keywords. Only return the English translation, nothing else.\n\n"
                f"Korean: {text}\n"
                f"English:"
            )

            # 임시 생성 사용 (메인 대화 히스토리 오염 방지)
            import google.generativeai as genai
            model = genai.GenerativeModel('gemini-2.0-flash-exp')
            response = model.generate_content(translation_prompt)
            translation = response.text.strip()

            return translation
        except Exception as e:
            print(f"Translation error: {type(e).__name__}: {e}")
            return None

    async def on_ready(self):
        print("=" * 50)
        print(f'✅ Logged in as {self.user} (ID: {self.user.id})')
        print(f'Bot is in {len(self.guilds)} guilds')
        print(f'ComfyUI URL: {COMFYUI_URL}')

        await self.check_comfy_connection()

        try:
            self.gemini_agent = GeminiAgent()
            print("✅ Gemini Agent connected")
        except Exception as e:
            print(f"❌ Gemini failed: {type(e).__name__}: {e}")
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

    async def handle_image_generation(self, ctx_or_interaction, prompt):
        print(f"\n{'=' * 50}")
        print(f"🎨 IMAGE GENERATION (ComfyUI)")
        print(f"Original Prompt: '{prompt}'")

        is_interaction = isinstance(ctx_or_interaction, discord.Interaction)
        send_func = ctx_or_interaction.followup.send if is_interaction else ctx_or_interaction.channel.send

        # 한글 감지 및 자동 번역
        if self.contains_korean(prompt):
            print(f"🔄 Korean detected, translating...")
            translated_prompt = await self.translate_to_english(prompt)
            if translated_prompt:
                print(f"📝 Translated: '{translated_prompt}'")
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
            workflow = get_txt2img_workflow(prompt=prompt, width=512, height=512, steps=20)

            client_id = f"discord_{int(time.time())}"
            prompt_data = {"prompt": workflow, "client_id": client_id}

            print(f"Sending to ComfyUI...")

            async with aiohttp.ClientSession() as session:
                # Prompt 제출
                async with session.post(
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
                for attempt in range(60):
                    await asyncio.sleep(1)

                    async with session.get(f"{COMFYUI_URL}/history/{prompt_id}") as hist_resp:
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

                                            async with session.get(img_url) as img_resp:
                                                if img_resp.status == 200:
                                                    image_data = await img_resp.read()
                                                    print(f"✅ Downloaded ({len(image_data)} bytes)")

                                                    file = discord.File(io.BytesIO(image_data),
                                                                        filename=f"comfy_{filename}")
                                                    await send_func(file=file)
                                                    print(f"✅ Uploaded to Discord")
                                                    return
                            else:
                                print(f"[{attempt + 1}s] Processing...")

                print(f"❌ Timeout")
                await send_func(content="⚠️ 시간 초과")

        except Exception as e:
            print(f"❌ Error: {type(e).__name__}: {e}")
            await send_func(content=f"⚠️ 실패: {type(e).__name__}")

    async def handle_real_image_search(self, ctx_or_interaction, query):
        print(f"\n{'=' * 50}")
        print(f"🔍 IMAGE SEARCH: '{query}'")

        is_interaction = isinstance(ctx_or_interaction, discord.Interaction)
        send_func = ctx_or_interaction.followup.send if is_interaction else ctx_or_interaction.channel.send

        async def do_search():
            try:
                url = f"https://www.bing.com/images/search?q={urllib.parse.quote(query)}&first=1"
                headers = {'User-Agent': 'Mozilla/5.0'}

                async with aiohttp.ClientSession(headers=headers) as session:
                    async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as response:
                        if response.status == 200:
                            html = await response.text()
                            matches = re.findall(r'm="({.*?})"', html)

                            if matches:
                                metadata = json.loads(matches[0].replace('&quot;', '"'))
                                image_url = metadata.get('murl')
                                if image_url:
                                    print(f"✅ Found")
                                    await send_func(content=image_url)
                                    return

                            await send_func(content="❌ 찾을 수 없습니다")
            except Exception as e:
                print(f"❌ Error: {type(e).__name__}")
                await send_func(content="⚠️ 검색 오류")

        if not is_interaction:
            async with ctx_or_interaction.channel.typing():
                await do_search()
        else:
            await do_search()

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

            search_keywords = ["찾아줘", "검색", "사진", "이미지"]
            draw_keywords = ["그려줘", "생성", "만들어줘"]

            is_search = any(k in clean_content for k in search_keywords)
            is_draw = any(k in clean_content for k in draw_keywords)

            if is_search or is_draw:
                query = clean_content
                for k in (search_keywords + draw_keywords):
                    query = query.replace(k, "").strip()

                if not query:
                    await message.channel.send("⚠️ 검색어를 입력하세요!")
                    return

                if is_search and not is_draw:
                    await self.handle_real_image_search(message, query)
                else:
                    await self.handle_image_generation(message, query)
                return

            async with message.channel.typing():
                try:
                    response = self.gemini_agent.get_response(clean_content)
                except Exception as e:
                    response = "⚠️ 대화 서비스 오류"

            await self.safe_send_message(message.channel, response)


bot = MyBot()


@bot.hybrid_command(name='찾아줘', description='이미지 검색')
@app_commands.describe(query='검색어')
async def find_ko(ctx: commands.Context, query: str):
    if ctx.interaction:
        await ctx.interaction.response.defer()
        await bot.handle_real_image_search(ctx.interaction, query)
    else:
        await bot.handle_real_image_search(ctx, query)


@bot.hybrid_command(name='그려줘', description='AI 이미지 생성 (ComfyUI)')
@app_commands.describe(prompt='이미지 설명')
async def draw_ko(ctx: commands.Context, prompt: str):
    if ctx.interaction:
        await ctx.interaction.response.defer()
        await bot.handle_image_generation(ctx.interaction, prompt)
    else:
        await bot.handle_image_generation(ctx, prompt)


@bot.hybrid_command(name='도움말', description='봇 사용법')
async def help_ko(ctx: commands.Context):
    help_text = (
        "**🤖 Gemini Bot 사용법**\n\n"
        "**💬 AI 대화**\n"
        "• 봇 멘션: `@D-GPT 안녕?`\n\n"
        "**🖼️ 이미지**\n"
        "• `/찾아줘 [검색어]`: 실제 이미지 검색\n"
        "• `/그려줘 [설명]`: AI 이미지 생성\n"
        "• 한글/영어 모두 지원 (자동 번역)\n\n"
        "**📊 정보**\n"
        "• `/사용량`: Gemini API 사용량\n"
        "• `/상태`: 봇 상태 확인\n"
        "• `/초기화`: 대화 기록 초기화\n\n"
        "**⚙️ 시스템**\n"
        "• GPU: RTX 5070 Ti (ComfyUI)\n"
        "• 모델: DreamShaper 8\n"
        "• 무료 무제한 사용"
    )

    if ctx.interaction:
        await ctx.interaction.response.send_message(help_text)
    else:
        await bot.safe_send_message(ctx.channel, help_text)


@bot.hybrid_command(name='사용량', description='Gemini API 사용량 확인')
async def usage_ko(ctx: commands.Context):
    """API 사용량 통계 표시"""
    if not bot.gemini_agent:
        msg = "⚠️ Gemini Agent가 연결되지 않았습니다."
    else:
        stats = bot.gemini_agent.get_usage_stats()

        msg = (
            "**📊 Gemini API 사용량**\n\n"
            f"**🔢 총 요청 수:** {stats['request_count']:,}회\n"
            f"**⏱️ 가동 시간:** {stats['uptime_str']}\n"
            f"**📝 사용 토큰:** {stats['total_tokens']:,} tokens\n"
            f"  • 입력: {stats['input_tokens']:,}\n"
            f"  • 출력: {stats['output_tokens']:,}\n\n"
            "**📋 무료 한도 (Gemini 2.0 Flash)**\n"
            "• 분당 요청: 15 RPM\n"
            "• 일일 요청: 1,500 RPD\n"
            "• 분당 토큰: 1,000,000 TPM\n"
            "• 일일 토큰: 무제한\n\n"
            f"**💡 예상 일일 사용:** {stats['request_count'] * 24 / max(stats['uptime_hours'], 0.1):.0f}회"
        )

    if ctx.interaction:
        await ctx.interaction.response.send_message(msg)
    else:
        await ctx.channel.send(msg)


@bot.hybrid_command(name='초기화', description='Gemini 대화 기록 초기화')
async def reset_ko(ctx: commands.Context):
    """대화 히스토리 초기화"""
    if not bot.gemini_agent:
        msg = "⚠️ Gemini Agent가 연결되지 않았습니다."
    else:
        msg = bot.gemini_agent.reset_chat()

    if ctx.interaction:
        await ctx.interaction.response.send_message(msg)
    else:
        await ctx.channel.send(msg)


@bot.hybrid_command(name='상태', description='봇 상태 확인')
async def status_ko(ctx: commands.Context):
    """봇 전체 상태 확인"""
    gemini_status = "✅ 연결됨" if bot.gemini_agent else "❌ 연결 안됨"
    comfy_status = "✅ 사용 가능" if bot.comfy_available else "❌ 사용 불가"

    if bot.gemini_agent:
        stats = bot.gemini_agent.get_usage_stats()
        gemini_info = f" ({stats['request_count']}회 사용)"
    else:
        gemini_info = ""

    msg = (
        "**🤖 봇 상태**\n\n"
        f"**💬 Gemini:** {gemini_status}{gemini_info}\n"
        f"**🎨 ComfyUI:** {comfy_status}\n"
        f"**📡 서버:** {len(bot.guilds)}개\n"
        f"**⏱️ Ping:** {round(bot.latency * 1000)}ms\n\n"
        "**명령어:**\n"
        "• `/사용량` - API 사용량\n"
        "• `/초기화` - 대화 초기화\n"
        "• `/도움말` - 사용법"
    )

    if ctx.interaction:
        await ctx.interaction.response.send_message(msg)
    else:
        await ctx.channel.send(msg)


if __name__ == "__main__":
    if DISCORD_TOKEN:
        print("Starting Bot...")
        bot.run(DISCORD_TOKEN)
    else:
        print("❌ DISCORD_TOKEN not found")
