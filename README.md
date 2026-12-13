# 장기 기억 기반 AI 카운슬러 (Codyssey Project A)

세션 관리, 단기·장기 기억(SQLite + JSON 백업), 감정 분석(0.0~1.0) 및 공감 톤 전환, 개인정보(PII) 마스킹, 안전 가드레일, 대시보드 시각화, 보너스 기능을 포함한 웹 기반 AI 카운슬러 프로젝트입니다.

## 주요 기능
- **세션 관리 및 기억 지속성**: 세션 시작·종료 시 장기 기억을 불러오고 요약 저장(`counselor.db` 및 `memories_backup.json` 동기화)
- **단기 + 장기 기억 조합**: 최근 대화 턴(단기 기억)과 상위 K개 요약 기억(장기 기억)을 결합해 응답 생성
- **감정 분석 및 페르소나 전환**: 슬픔(`sadness`), 불안(`anxiety`), 분노(`anger`) 점수를 0.0~1.0 범위로 산출하고 임계치 이상 시 공감 모드(`empathetic`) 전환
- **개인정보(PII) 마스킹 및 안전 가드레일**: 이메일·전화번호·주소 마스킹, 전문 상담 대체 불가 안내 문구 및 위기 상황 상담 번호 안내
- **감정 변화 대시보드**: 평균·최고 감정 요약 카드 및 슬픔·불안·분노 턴별 추이 그래프 3종 제공
- **보너스 기능**:
  - 다중 사용자 등록 및 전환(`/api/users`)
  - 장기 기억 키워드 검색 및 수정·삭제(`/api/memories`)
  - 응답/체크인 알림 스케줄링(`/api/reminders`)
  - 브라우저 기반 음성 입력(STT) 및 음성 출력(TTS)

## 프로젝트 구조
```text
ai-counselor/
├── .env.example
├── .gitignore
├── README.md
├── backend/
│   ├── app.py
│   ├── requirements.txt
│   └── data/
│       ├── counselor.db
│       └── memories_backup.json
└── frontend/
    └── index.html