# 항만 야드 3D 레이더 고스트 제거

60 GHz FMCW 레이더(`TI IWR6843ISK`)가 철제 컨테이너 밀집 구역에서 겪는 다중경로 반사(고스트) 오탐 문제를 4D 포인트 클라우드 딥러닝 모델로 해결하는 프로젝트입니다.

- **결과 페이지 바로 열기**: [항만 야드 3D 레이더 고스트 제거](https://raw.githack.com/geeeee22222/ai-learning/main/creations/smart-port-ghost-radar/index.html)

## 실험 결과 (비노출 시험 10,000 프레임)

실제 TI mmWave 보행자 데이터(`UCLA NESL RadHAR`)와 항만 컨테이너 다중경로 시뮬레이션을 결합해 100,000 프레임으로 학습하고, 학습에 쓰지 않은 10,000 프레임(약 1,280만 포인트)으로 평가했습니다.

| 방식 | 탐지 F1 | 정밀도 | 재현율 | 고스트 제거율 | 오급제동률 | 추론 속도 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 기존 DBSCAN | 61.15% | 51.12% | 76.08% | 40.62% | 94.98% | 1.85 ms |
| 거울반사 필터 | 76.59% | 78.68% | 74.60% | 83.66% | 54.62% | 0.92 ms |
| **제안 모델** | **99.75%** | **99.75%** | **99.75%** | **99.90%** | **0.12%** | **2.21 ms (453 FPS)** |

## 구성 파일

- `index.html`: 3D 이동 시뮬레이션, 2D 레이더 스코프, 10,000 프레임 정량 평가 결과 페이지
- `run_massive_port_sim.py`: `RadHAR` 실측 데이터 결합 110,000 프레임 생성 및 GPU 학습·평가 스크립트
- `iwr6843_live_runner.py`: 실제 `TI IWR6843ISK` UART TLV 수신 및 실시간 추론 스크립트 (`DCA1000EVM` 불필요)
- `assets/pro_metrics.json`: 10,000 프레임 정량 평가 결과
- `assets/moving_episodes.json`: 3개 이동 시나리오(각 60 프레임) 실제 모델 추론 궤적 데이터

## 실제 IWR6843ISK 연결 실행

```bash
python iwr6843_live_runner.py --cli-port COM3 --data-port COM4 --model models/ghostnet4d_pro.pt
```
