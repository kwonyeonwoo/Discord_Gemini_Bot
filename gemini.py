from google import genai
from google.genai import types
import os
from datetime import datetime


class GeminiAgent:
    def __init__(self):
        api_key = os.getenv('GEMINI_API_KEY')
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in .env")

        # 새 SDK 초기화
        self.client = genai.Client(api_key=api_key)

        # 대화 히스토리
        self.chat_history = []

        # 사용량 추적
        self.request_count = 0
        self.start_time = datetime.now()
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def get_response(self, user_input):
        """사용자 입력에 대한 응답 생성"""
        try:
            # 사용자 메시지 추가
            self.chat_history.append(types.Content(
                role="user",
                parts=[types.Part(text=user_input)]
            ))

            # 응답 생성
            response = self.client.models.generate_content(
                model='gemini-2.0-flash-exp',
                contents=self.chat_history
            )

            # 요청 카운터 증가
            self.request_count += 1

            # 토큰 사용량 추적
            if hasattr(response, 'usage_metadata'):
                self.total_input_tokens += response.usage_metadata.prompt_token_count
                self.total_output_tokens += response.usage_metadata.candidates_token_count

            # 응답 텍스트 추출
            response_text = response.text

            # 어시스턴트 응답 히스토리에 추가
            self.chat_history.append(types.Content(
                role="model",
                parts=[types.Part(text=response_text)]
            ))

            return response_text

        except Exception as e:
            print(f"Gemini Error: {type(e).__name__}: {e}")
            return "⚠️ 응답 생성 중 오류가 발생했습니다."

    def get_usage_stats(self):
        """사용량 통계 반환"""
        uptime = datetime.now() - self.start_time
        hours = uptime.total_seconds() / 3600

        return {
            'request_count': self.request_count,
            'uptime_hours': hours,
            'uptime_str': str(uptime).split('.')[0],
            'input_tokens': self.total_input_tokens,
            'output_tokens': self.total_output_tokens,
            'total_tokens': self.total_input_tokens + self.total_output_tokens
        }

    def reset_chat(self):
        """대화 히스토리 초기화"""
        self.chat_history = []
        return "✅ 대화 기록이 초기화되었습니다."
