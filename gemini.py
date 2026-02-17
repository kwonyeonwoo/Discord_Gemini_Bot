"""
Gemini Agent - google.genai SDK
확장된 자동 모델 전환 (10단계 fallback)

2026년 2월 기준 실제 사용 가능한 모든 주요 모델
"""

from google import genai
from google.genai import types
import os
from datetime import datetime
import time
from threading import Lock


class GeminiAgent:
    """Gemini AI 챗봇 에이전트 (확장된 자동 모델 전환)"""

    MAX_RETRIES = 3
    RETRY_DELAY = 2

    MODEL_PRIORITY = [
        # === Tier 1: 최신 & 안정적 (최우선) ===
        "models/gemini-3-flash-preview",          # ✅ 1순위: Gemini 3.0 최신
        "models/gemini-2.5-flash-lite",           # ✅ 2순위: 가볍고 빠름
        "models/gemini-2.0-flash",                # ✅ 3순위: 안정적

        # === Tier 2: 경량 모델 ===
        "models/gemini-2.0-flash-lite",           # ✅ 4순위: 매우 가벼움
        "models/gemini-flash-lite-latest",        # ✅ 5순위: 최신 Lite

        # === Tier 3: 실험 버전 ===
        "models/gemini-exp-1206",                 # ✅ 6순위: 실험적 2.5 Pro
        "models/gemini-2.5-flash",                # 7순위: 일일 한도 초과 가능

        # === Tier 4: 범용 Latest ===
        "models/gemini-flash-latest",             # 8순위: 자동 최신 Flash
        "models/gemini-pro-latest",               # 9순위: 자동 최신 Pro

        # === Tier 5: Pro 모델 (느림) ===
        "models/gemini-2.5-pro",                  # 10순위: Pro (고급)
        "models/gemini-3-pro-preview",            # 11순위: 3.0 Pro
    ]

    def __init__(self, model_name=None, system_instruction=None, auto_fallback=True):
        api_key = os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY')
        if not api_key:
            raise ValueError("❌ GEMINI_API_KEY 또는 GOOGLE_API_KEY 환경변수가 필요합니다")

        self.client = genai.Client(api_key=api_key)
        self.auto_fallback = auto_fallback
        self.system_instruction = system_instruction
        self.current_model_index = 0

        if model_name:
            if not model_name.startswith('models/'):
                model_name = f'models/{model_name}'

            if model_name in self.MODEL_PRIORITY:
                self.current_model_index = self.MODEL_PRIORITY.index(model_name)
            else:
                self.MODEL_PRIORITY.insert(0, model_name)
                self.current_model_index = 0

        self.model_name = self.MODEL_PRIORITY[self.current_model_index]
        self.history = []
        self.history_lock = Lock()

        print(f"✅ Gemini model loaded: {self.model_name}")
        print(f"🔋 Fallback 모델: {len(self.MODEL_PRIORITY) - 1}개 대기중")

        self.request_count = 0
        self.error_count = 0
        self.model_switch_count = 0
        self.start_time = datetime.now()
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.model_fail_counts = {model: 0 for model in self.MODEL_PRIORITY}
        self.last_request_time = 0
        self.min_request_interval = 0.1
        self.rate_limit_lock = Lock()

    def _switch_to_next_model(self):
        """다음 모델로 전환"""
        if not self.auto_fallback:
            print("⚠️ 자동 모델 전환이 비활성화되어 있습니다.")
            return False

        old_model = self.model_name
        self.current_model_index += 1

        if self.current_model_index >= len(self.MODEL_PRIORITY):
            print("❌ 사용 가능한 모델이 모두 소진되었습니다.")
            print(f"   총 {len(self.MODEL_PRIORITY)}개 모델 시도 완료")
            return False

        self.model_name = self.MODEL_PRIORITY[self.current_model_index]
        self.model_switch_count += 1

        remaining = len(self.MODEL_PRIORITY) - self.current_model_index - 1
        print(f"🔄 모델 전환 ({self.model_switch_count}회): {old_model} → {self.model_name}")
        print(f"   남은 fallback 모델: {remaining}개")
        return True

    def _is_quota_error(self, error):
        """할당량 오류 확인"""
        error_str = str(error).lower()
        quota_keywords = [
            'quota', 'rate limit', 'resource exhausted',
            '429', 'too many requests', 'limit exceeded',
            'resource_exhausted'
        ]
        return any(keyword in error_str for keyword in quota_keywords)

    def _is_not_found_error(self, error):
        """모델을 찾을 수 없는 오류 확인"""
        error_str = str(error).lower()
        return '404' in error_str or 'not found' in error_str

    def _is_blocked_error(self, error):
        """안전 필터 차단 오류 확인"""
        error_str = str(error).lower()
        return 'blocked' in error_str or 'safety' in error_str

    def _wait_for_rate_limit(self):
        """Rate limit 대기"""
        with self.rate_limit_lock:
            elapsed = time.time() - self.last_request_time
            if elapsed < self.min_request_interval:
                time.sleep(self.min_request_interval - elapsed)
            self.last_request_time = time.time()

    def _build_contents(self, user_input):
        """대화 히스토리와 함께 요청 내용 구성"""
        contents = []

        with self.history_lock:
            for msg in self.history:
                contents.append(types.Content(
                    role=msg['role'],
                    parts=[types.Part(text=msg['text'])]
                ))

        contents.append(types.Content(
            role='user',
            parts=[types.Part(text=user_input)]
        ))

        return contents

    def get_response(self, user_input, retry=True):
        """Gemini API로부터 응답 받기"""
        if not user_input or not user_input.strip():
            return "⚠️ 입력이 비어있습니다."

        user_input = user_input.strip()
        self._wait_for_rate_limit()

        retries = self.MAX_RETRIES if retry else 1
        last_error = None

        for attempt in range(retries):
            try:
                config = types.GenerateContentConfig()
                if self.system_instruction:
                    config.system_instruction = self.system_instruction

                contents = self._build_contents(user_input)

                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=config
                )

                self.request_count += 1
                self.model_fail_counts[self.model_name] = 0

                response_text = response.text

                with self.history_lock:
                    self.history.append({'role': 'user', 'text': user_input})
                    self.history.append({'role': 'model', 'text': response_text})

                if hasattr(response, 'usage_metadata') and response.usage_metadata:
                    metadata = response.usage_metadata
                    self.total_input_tokens += getattr(metadata, 'prompt_token_count', 0)
                    self.total_output_tokens += getattr(metadata, 'candidates_token_count', 0)

                return response_text

            except Exception as e:
                last_error = e

                if self._is_blocked_error(e):
                    print(f"❌ Blocked by safety filter: {e}")
                    return "⚠️ 요청이 안전 필터에 의해 차단되었습니다."

                if self._is_not_found_error(e) or self._is_quota_error(e):
                    if self._is_not_found_error(e):
                        print(f"⚠️ Model not found: {self.model_name}")
                    else:
                        print(f"⚠️ Quota exceeded for {self.model_name}")

                    self.model_fail_counts[self.model_name] += 1

                    if self.auto_fallback and self._switch_to_next_model():
                        print(f"🔄 다음 모델로 재시도 중... ({self.model_name})")
                        attempt = -1
                        continue
                    else:
                        return f"❌ 모든 모델({len(self.MODEL_PRIORITY)}개)의 사용량이 초과되었습니다.\n💡 나중에 다시 시도해주세요."

                elif 'connection' in str(e).lower() or 'timeout' in str(e).lower():
                    print(f"⚠️ Network error, retrying... (attempt {attempt + 1}/{retries})")
                    if attempt < retries - 1:
                        time.sleep(self.RETRY_DELAY)
                        continue
                    return "⚠️ 네트워크 연결 오류."

                else:
                    print(f"❌ Gemini Error: {type(e).__name__}: {e}")
                    if attempt < retries - 1:
                        time.sleep(self.RETRY_DELAY)
                        continue

        self.error_count += 1
        return f"⚠️ 응답 생성 실패: {type(last_error).__name__}"

    def get_usage_stats(self):
        """사용량 통계 반환"""
        uptime = datetime.now() - self.start_time
        hours = uptime.total_seconds() / 3600

        return {
            'request_count': self.request_count,
            'error_count': self.error_count,
            'success_rate': (self.request_count - self.error_count) / max(self.request_count, 1) * 100,
            'model_switch_count': self.model_switch_count,
            'current_model': self.model_name.replace('models/', ''),
            'available_models': [m.replace('models/', '') for m in self.MODEL_PRIORITY[self.current_model_index:]],
            'total_models': len(self.MODEL_PRIORITY),
            'used_models': self.current_model_index + 1,
            'uptime_hours': hours,
            'uptime_str': str(uptime).split('.')[0],
            'input_tokens': self.total_input_tokens,
            'output_tokens': self.total_output_tokens,
            'total_tokens': self.total_input_tokens + self.total_output_tokens,
            'avg_tokens_per_request': (self.total_input_tokens + self.total_output_tokens) / max(self.request_count, 1),
        }

    def reset_chat(self):
        """대화 기록 초기화"""
        try:
            with self.history_lock:
                self.history = []
            return "✅ 대화 기록이 초기화되었습니다."
        except Exception as e:
            print(f"❌ Reset error: {e}")
            return "⚠️ 대화 초기화 중 오류가 발생했습니다."

    def get_chat_history(self):
        """대화 기록 반환"""
        with self.history_lock:
            return self.history.copy()

    def set_history(self, history):
        """대화 기록 설정"""
        try:
            with self.history_lock:
                self.history = history.copy()
            return True
        except Exception as e:
            print(f"❌ Set history error: {e}")
            return False

    def count_tokens(self, text):
        """토큰 수 계산"""
        try:
            result = self.client.models.count_tokens(
                model=self.model_name,
                contents=text
            )
            return result.total_tokens
        except Exception as e:
            print(f"❌ Token count error: {e}")
            return 0

    def manually_switch_model(self, model_name=None):
        """수동 모델 전환"""
        if model_name:
            if not model_name.startswith('models/'):
                model_name = f'models/{model_name}'

            if model_name in self.MODEL_PRIORITY:
                old_model = self.model_name
                self.current_model_index = self.MODEL_PRIORITY.index(model_name)
                self.model_name = model_name
                print(f"🔄 수동 전환: {old_model} → {self.model_name}")
                return True
            else:
                print(f"❌ 알 수 없는 모델: {model_name}")
                return False
        else:
            return self._switch_to_next_model()

    def get_available_models(self):
        """사용 가능한 모델 목록 반환"""
        return [m.replace('models/', '') for m in self.MODEL_PRIORITY[self.current_model_index:]]

    def generate_streaming(self, user_input, max_fallback_attempts=3):
        """스트리밍 응답 생성"""
        if not user_input or not user_input.strip():
            yield "⚠️ 입력이 비어있습니다."
            return

        user_input = user_input.strip()
        fallback_attempts = 0

        while fallback_attempts < max_fallback_attempts:
            try:
                self._wait_for_rate_limit()

                config = types.GenerateContentConfig()
                if self.system_instruction:
                    config.system_instruction = self.system_instruction

                contents = self._build_contents(user_input)

                response_stream = self.client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=config
                )

                full_text = ""
                for chunk in response_stream:
                    if chunk.text:
                        full_text += chunk.text
                        yield chunk.text

                with self.history_lock:
                    self.history.append({'role': 'user', 'text': user_input})
                    self.history.append({'role': 'model', 'text': full_text})

                self.request_count += 1
                self.model_fail_counts[self.model_name] = 0

                if hasattr(response_stream, 'usage_metadata') and response_stream.usage_metadata:
                    metadata = response_stream.usage_metadata
                    self.total_input_tokens += getattr(metadata, 'prompt_token_count', 0)
                    self.total_output_tokens += getattr(metadata, 'candidates_token_count', 0)

                return

            except Exception as e:
                if (self._is_quota_error(e) or self._is_not_found_error(e)) and self.auto_fallback:
                    if self._switch_to_next_model():
                        fallback_attempts += 1
                        print(f"🔄 스트리밍 재시도 ({fallback_attempts}/{max_fallback_attempts})")
                        continue
                    else:
                        yield f"❌ 모든 모델({len(self.MODEL_PRIORITY)}개)의 사용량이 초과되었습니다."
                        return
                else:
                    print(f"❌ Streaming error: {type(e).__name__}: {e}")
                    yield "⚠️ 스트리밍 응답 생성 실패"
                    return

        yield f"❌ 최대 재시도 횟수({max_fallback_attempts})를 초과했습니다."