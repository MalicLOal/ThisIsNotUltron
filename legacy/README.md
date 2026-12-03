# legacy (이전 버전 보관함)

지금 쓰는 코드(v6.3 ~ v6.6)가 나오기 전의 버전들입니다. 기록용으로 남겨 둡니다.
Earlier versions kept for the record. The current code (v6.3–v6.6) is in the repo root.

| 파일 | 내용 |
|---|---|
| `field_net.py` | v1: 노드 위치 + 등방 가우시안 장 |
| `field_net_v2.py` | v2: 차원별 반지름, 겹침 적분 |
| `field_net_v3.py` | v3: 흥분 장 + 억제 장 |
| `field_net_v4.py`, `field_net_v4_fashion.py` | v4: 픽셀 평면 위 회전 타원 블롭 (MNIST / Fashion) |
| `field_net_v5.py`, `field_net_v5_1.py` | v5: 탈출 통로(저랭크 보정), v5.1: 벌점 λ 비교 (v5.1은 실행한 적 없음) |
| `field_net_v6.py` ~ `field_net_v6_2.py` | v6: 첫 구형 모델과 개선판 |
| `replay_v62.py` | v6.2 전용 3D 재생 페이지 만들기 |
| `test_v6_4_dale.py` | 흥분/억제 노드 나누기 첫 실험 (v6.6으로 대체됨) |

이 폴더 안에서 실행하면 됩니다 (`cd legacy` 후 `python field_net_v6_2.py` 등).
