# Project 2 모델 연동 및 보고서 참고 가이드 (팀원 전달용)

함께 전달된 학습 완료 가중치 파일 **`random_maze_v5_best.pth`**를 추론(Inference) 코드에서 불러오고, 보고서(Solution PDF) 및 발표(PPT)를 작성할 때 바로 사용하실 수 있도록 필요한 핵심 정보만 정리했습니다.

---

## 1. 추론(`Inference.ipynb`) 구현 필수 연동 규격

### ① 환경 래퍼 및 입력 전처리
- 환경 생성 시 반드시 `RGBImgObsWrapper(env, tile_size=8)`을 적용해야 `(64, 64, 3)` 이미지가 출력됩니다.
- 행동 공간: `0 = Left`, `1 = Right`, `2 = Forward` (`num_actions = 3`)

```python
env = SimpleEnv(render_mode="rgb_array", max_steps=100, random_start=False)
env = RGBImgObsWrapper(env, tile_size=8)  # obs["image"].shape == (64, 64, 3)

def pre_state(obs):
    img = obs["image"]
    return torch.tensor(img, dtype=torch.float32).permute(2, 0, 1) / 255.0
```

### ② 신경망 클래스 (`GridAlignedModel`) — 반드시 아래 구조 그대로 사용
> ⚠️ 전달된 가중치(`random_maze_v5_best.pth`)는 `GridAlignedModel` 구조로 학습되었습니다. 레이어 크기가 다르면 `load_state_dict` 시 에러가 발생합니다.

```python
class GridAlignedModel(nn.Module):
    def __init__(self, input_shape=(3, 64, 64), num_actions=3):
        super(GridAlignedModel, self).__init__()
        c, h, w = input_shape
        self.conv1 = nn.Conv2d(c, 32, kernel_size=8, stride=8)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)

        with torch.no_grad():
            dummy = torch.zeros(1, c, h, w)
            fc_in_features = self._forward_conv(dummy).view(1, -1).size(1)  # 4096

        self.fc1 = nn.Linear(fc_in_features, 256)
        self.fc2 = nn.Linear(256, num_actions)

    def _forward_conv(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        return x

    def forward(self, x):
        x = self._forward_conv(x)
        x = x.reshape(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)
```

### ③ 가중치 로드 및 주행 루프 (루프 탈출 적용)
- 낯선 랜덤 미로에서 제자리 회전/왕복으로 멈추는 것을 막기 위해 `select_action_loop_aware`를 사용합니다. (기본 고정 미로에서도 이론 최단 `23`스텝으로 동일하게 동작합니다.)
- **Colab 실행 시**: `display_video(frames)`는 **GPU(T4) 런타임**에서 실행해야 합니다 (TPU 런타임 오류 발생).

```python
model_load = GridAlignedModel(input_shape=(3, 64, 64), num_actions=3).to(device)
model_load.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model_load.eval()

def select_action_loop_aware(model, state, state_key, visit_counts):
    with torch.no_grad():
        q_values = model(state.unsqueeze(0).to(device)).squeeze(0)
        ranked = torch.argsort(q_values, descending=True).tolist()
    k = visit_counts.get(state_key, 0)
    visit_counts[state_key] = k + 1
    return ranked[k % len(ranked)]

obs, info = env.reset()
state = pre_state(obs)
frames = [env.render()]
visit_counts = {}
done = False

while not done:
    s_key = (tuple(env.unwrapped.agent_pos), int(env.unwrapped.agent_dir))
    action = select_action_loop_aware(model_load, state, s_key, visit_counts)
    next_obs, reward, terminated, truncated, info = env.step(action)
    state = pre_state(next_obs)
    frames.append(env.render())
    done = terminated or truncated
```

---

## 2. 보고서(Solution PDF) / 발표(PPT) 핵심 요약

*(자세한 수치와 실패 분석 과정은 함께 전달된 `EXPERIMENT_LOG.md`를 참고해 주세요.)*

### ① 신경망 구조 및 설계 이유
- **구조**: 3층 CNN (`Conv2d(3→32, k=8, s=8)` → `Conv2d(32→64, k=3, p=1)` → `Conv2d(64→64, k=3, p=1)`) + 2층 FC (`4096 → 256 → 3`)
- **설계 이유**: `64×64` 관측 이미지는 `8×8` 격자의 각 칸이 정확히 `8×8` 픽셀로 이루어져 있습니다. 첫 합성곱에 `kernel_size=8, stride=8`을 적용해 **격자 1칸을 1개 특징 셀로 1:1 매핑**함으로써, 매 판 장애물과 목표 위치가 바뀌는 랜덤 미로에서도 인접 칸의 벽·용암·목표 여부를 일반화하도록 설계했습니다.

### ② 적용한 핵심 하이퍼파라미터
| 하이퍼파라미터 | 설정값 | 역할 및 설정 이유 |
|---|---|---|
| **Learning Rate (`lr`)** | `1e-4` → `5e-5` → `2e-5` | 초기 빠른 학습 후 후반 단계에서 보폭을 줄여 치명적 망각(정책 붕괴) 방지 |
| **Discount Factor (`gamma`)** | `0.99` | 목표 도달(+1.0) 등 장기 보상을 중시해 최단 경로 유도 |
| **Epsilon Decay** | `1.0 → 0.02` (`decay=0.9997`) | 초기 충분한 탐색 후 점진적으로 학습된 정책 활용 비율 증가 |
| **Batch Size / Buffer** | `128` / `80,000` | 다양한 랜덤 맵 경험을 충분히 저장하고 안정적인 기울기 추정 |
| **Target Update** | `20` 에피소드 | 타겟 Q-값의 급격한 변동을 막아 Double DQN 학습 안정화 |

### ③ 최종 모델(`random_maze_v5_best.pth`) 성능 요약
*(MiniGrid 기본 `highlight=True` 평가 기준)*
- **기본 6×6 고정 미로**: **도달 성공 (`23` 스텝 — 이론적 최단 경로, 총 보상 `0.780`)**
- **랜덤 벽 미로 30회**: **`29/30 (96.7%)`** 성공
- **고난도 4종 장애물(벽·용암·공·상자) + 긴 복도 30회**: **`22/30 (73.3%)`** 성공
- **랜덤 목표 위치 30회**: **`17/30 (56.7%)`** 성공
- **단계별 개선 추이**: 1차(0%) → 2차(Double DQN+맨해튼 거리: 50%/6.7%) → 3차(GridCNN+BFS 보상: 80%/73.3%) → 4차(고정+랜덤 통합: 23스텝) → 5차(4종 장애물+Loop-Break: 96.7%/73.3%)

---

## 3. 최종 제출물 체크리스트 (마감: Dec. 15, Tue. 23:59 / zip 압축)

- [ ] **학습용 코드**: `Project2_11_{이름}_{학번}_training.ipynb`
- [ ] **추론용 코드**: `Project2_11_{이름}_{학번}_Inference.ipynb`
- [ ] **학습 파라미터**: `random_maze_v5_best.pth`
- [ ] **Solution PDF** (하이퍼파라미터 원리·변화 설명, 신경망 구조/설계 이유, 실험 결과 포함)
- [ ] **PPT Slide**
- [ ] **발표 동영상** (10~12분, 최대 200MB 이하, 모든 팀원 얼굴 화면 등장)
