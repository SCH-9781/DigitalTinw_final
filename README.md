# Digital Twin Task 2 · 석찬희

MuJoCo에서 Franka Panda가 블록을 밀거나 공을 던진 뒤, 물체가 목표에서 반복적으로 빗나가는 거리를 측정해 다음 동작의 조준점을 보정한다.

| α · 블록을 밀어 목표에 정지 | β · 공을 한 번 튀겨 바구니에 넣기 |
|---|---|
| ![블록 밀기 시연](task2/fig/alpha_residual_seed0.gif) | ![공 던지기 시연](task2/fig/beta_residual_seed0.gif) |
| [MP4 원본](task2/results/placeholder_residual/alpha_seed0.mp4) | [MP4 원본](task2/results/placeholder_residual/beta_seed0.mp4) |

## 방법

기존 ABC는 물체 단독 실험으로 마찰·반발·충돌 후 수평속도 비율을 추정한다. 여기서는 기본 계수(nominal)와 동일한 Panda 동작을 사용하면서, 로봇이 실제로 밀거나 던진 시뮬레이션의 끝점을 이용해 조준 위치를 보정한다.

1. 각 Task 1 트윈에서 α, β 각각 목표와 로봇 시작 자세를 무작위화해 별도 보정 시행을 수행한다(기본 seed 1000–1009).
2. α는 손을 뗀 뒤 정지한 블록 중심, β는 환경이 기록한 두 번째 충돌 위치를 사용한다. 각 축에서 `목표 − 관측 끝점`의 중앙값을 구한다. 유효 끝점이 3개 미만이면 중단한다.
3. 평가 시에는 목표에 이 보정 벡터를 더해 기존 제어기에 전달한다. 시뮬레이터의 실제 목표, 바구니 위치, 성공 판정은 세 방법에서 동일하다. 평가 seed 0–9의 결과는 보정에 사용하지 않는다.

### 재현

저장소 루트에서 아래 명령을 실행한다. 측정된 팀원별 설정이 있으면 `--twin placeholder`를 해당 JSON 경로로 바꾸고 출력 폴더를 따로 지정한다.

```bash
pip install -r requirements.txt
cd task2
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie
git -C third_party/mujoco_menagerie sparse-checkout set franka_emika_panda
python residual.py --task alpha --twin placeholder --video --out results/placeholder_residual
python residual.py --task beta  --twin placeholder --video --out results/placeholder_residual
```

`nominal`은 보정을 끈 ablation, `ABC`는 팀원의 물리계수 보정, `residual`은 제안 방법이다. 제안 방법은 트윈당 각 과제에 10회의 추가 로봇 보정 시행이 필요하다. 일정한 방향으로 빗나가는 오차를 보상하며, 목표 방향이나 거리에 따라 달라지는 오차까지 모델링하지는 않는다.

### 결과 — placeholder 트윈

MuJoCo 3.8.1, Menagerie `526cc497`. 정지 오차는 블록 중심과 목표 사이의 평면 거리이고, β 오차는 두 번째 충돌 지점과 바구니 중심 사이의 평면 거리다. 평균 ± 표준편차(cm), 각 10회. 정량 원자료와 seed 0 시연 동영상은 [결과 폴더](task2/results/placeholder_residual)에 있다.

| 방법 | α 성공 | α 정지 오차 (cm) | β 성공 | β 충돌 오차 (cm) |
|---|---:|---:|---:|---:|
| nominal | 0% | 5.09 ± 0.67 | 100% | 4.73 ± 1.38 |
| ABC | 90% | 1.74 ± 0.97 | 100% | 4.34 ± 0.65 |
| residual | 100% | 1.68 ± 0.64 | 100% | 1.06 ± 0.44 |

β는 세 방법 모두 10회 성공했다. 차이는 바구니 중심에 얼마나 가깝게 도달했는지에서 나타났다. 이 결과는 저장소 기본 가상 물성에서 얻었으며 팀원별 실측 트윈에서의 일반화는 아직 검증하지 않았다.

## 코드 구성

| 위치 | 내용 |
|---|---|
| [task2/residual.py](task2/residual.py) | 조준점 보정, 비교 실험, 영상 저장 |
| [task2/env.py](task2/env.py) · [task2/scene.py](task2/scene.py) | 로봇 환경과 과제 성공 판정 |
| [task2/policies.py](task2/policies.py) · [task2/probe.py](task2/probe.py) | 팀원의 해석식 제어 및 물리계수 추정 |
| [task2/twins](task2/twins) | 트윈별 물성 설정 |
| [task2/results/placeholder_residual](task2/results/placeholder_residual) | 보정 및 평가 시행별 원자료와 영상 |

로봇 환경과 기존 비교 방법은 [팀원 저장소](https://github.com/55155/DigitalTwin_final)를 기반으로 한다.
