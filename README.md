# 장기 기억 기반 AI 카운슬러 (잔망루피 핑크 에디션)

세션 관리, 단기·장기 기억(SQLite), 감정 분석(슬픔·불안·분노) 및 공감 톤 전환, 감정 변화 대시보드, 장기 기억 검색·편집·삭제, 응답 스케줄링(알림), 음성 입출력(STT/TTS), 그리고 넉넉한 멀티라인 입력창 UI를 갖춘 웹 기반 AI 카운슬러 애플리케이션입니다.

## 주요 기능

* **세션 및 기억 지속성:** 사용자 전환, 새 세션 시작, 세션 종료 시 대화 요약 및 장기 기억 저장(`counselor.db`), 세션 시작 시 이전 장기 기억 불러오기
* **실시간 스트리밍 상담 및 감정 톤 전환:** SSE(`/api/chat/stream`) 기반 스트리밍 응답과 발화 감정(슬픔·불안·분노) 분석에 따른 말투 모드(`friendly_companion`, `warm_empathetic`, `steady_reassuring`, `calm_grounding`) 반영
* **OpenAI API 연동 및 안전한 폴백:** `OPENAI_API_KEY` 환경변수 설정 시 `gpt-4o-mini`(기본값)로 맥락 기반 답변을 생성하며, 키가 없거나 외부 호출이 실패할 경우에도 자연스러운 폴백 응답으로 동작
* **넓고 자동 조절되는 질문 입력창:** 여러 줄 `textarea` 입력창으로 긴 고민을 편하게 작성할 수 있으며, 글자 수에 맞춰 높이가 자동 조절되고 `Enter`로 전송·`Shift + Enter`로 줄바꿈을 지원
* **감정 변화 대시보드:** 턴별 슬픔·불안·분노 추이 그래프 3종과 평균·최고 감정 요약 카드 제공
* **장기 기억 관리 및 알림 등록:** 기억 키워드 검색, 요약·키워드 수정(`PUT /api/memories/{id}`), 삭제(`DELETE /api/memories/{id}`), 응답 스케줄링 알림 등록 및 조회

## 프로젝트 구조

```text
ai-counselor/
├── backend/
│   └── app.py               # FastAPI 서버, SQLite DB 초기화, 감정 분석, OpenAI API 연동, SSE 스트리밍
├── frontend/
│   ├── index.html           # 잔망루피 핑크 에디션 UI, 자동 확장 textarea, 대시보드, STT/TTS
│   └── assets/
│       ├── loopy-header.png # 헤더 아바타 이미지
│       └── loopy-chat.png   # 카운슬러 말풍선 아바타 이미지
├── .env.example
├── .gitignore
├── README.md
└── 코랩세션리포트 설유빈.md
