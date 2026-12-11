# 팀 인계 및 연동 가이드 (모델 학습 파트 → 추론 / 보고서 / 발표)

본 문서는 **모델 학습(Model Training)** 파트에서 완료한 코드, 실험 결과, 그리고 **추론(`Inference.ipynb`)·보고서(Solution PDF)·발표(PPT)** 담당 팀원이 그대로 이어받아 작업할 수 있는 연동 규격을 정리한 가이드입니다.

---

## 1. 프로젝트 내 문서 및 코드 안내

| 파일 | 용도 | 담당자 참고 사항 |
|---|---|---|
| `Project2_11_이호수_202402076_training.ipynb` | 최종 학습용 노트북 (Colab/로컬 GPU 호환) | 제출용 학습 코드 원본 (제출 전 기본 `main()`·비교실험 실행 결과 반영 권장) |
| `MODEL_TRAINING_PLAN.md` | 학습 설계 및 하이퍼파라미터 원리표 | Solution PDF의 **하이퍼파라미터 원리 및 변화 설명** 작성 시 그대로 참고 |
| `EXPERIMENT_LOG.md` | 1~5차 실험 일지 및 성능 비교표 | Solution PDF/PPT의 **모델 개선 과정·실패 분석·최종 성능 수치**에 활용 |
| `[이호수_202402076]코드 샘플/[이름_학번]Project2_DQN_maze_Inference.ipynb` | 추론 코드 템플릿 | 추론 담당자가 아래 3절 규격을 반영해 완성 |

---

## 2. 학습 완료 모델(`.pth`) 파일 안내 및 공유 방법

> **중요 (`.gitignore` 설정)**: `checkpoints/` 폴더와 `*.pth` 파일은 용량 관리와 체크포인트 난립 방지를 위해 `.gitignore`로 GitHub 업로드에서 제외되어 있습니다.

- **팀원에게 전달할 최종 추천 모델 파일** (학습 서버의 `./checkpoints/random_maze/` 경로에 생성됨):
  1. **`random_maze_v5_best.pth` (최우선 추천 — `GridAlignedModel` 아키텍처)**
     - `highlight=True`/`False` 환경 모두 호환
     - 기본 고정 미로: **이론 최단 경로 `23`스텝 통과 (`보상 0.780`)**
     - 랜덤 벽 미로(`Loop-Break`): **`96.7%` (29/30)**
     - 고난도 4종 장애물+긴 복도(`Loop-Break`): **`73.3%` (22/30)**
  2. *(참고/비교용)* `random_maze_v4_best.pth` (`GridAlignedModel`, `highlight=False` 환경 특화, 기본 미로 `23`스텝)
  3. *(고정 미로 전용 Baseline)* `DQN_best.pth` (기존 `Model` 아키텍처, 고정 미로 ~500 에피소드 수렴)

- **공유 방법**:
  - **방법 A (Google Drive / 메신저 직접 전달 — 가장 간편)**: `random_maze_v5_best.pth` 파일만 다운로드하여 팀 Google Drive나 카톡/디스코드로 공유합니다.
  - **방법 B (최종 제출용 1개 파일만 GitHub에 강제 포함할 경우)**:
    ```bash
    git add -f checkpoints/random_maze/random_maze_v5_best.pth
    git commit -m "Add: 최종 제출용 학습 완료 가중치(random_maze_v5_best.pth)"
    ```

---

## 3. 추론(`Inference.ipynb`) 구현 담당자 필수 연동 규격

학습된 `random_maze_v5_best.pth` 가중치를 추론 노트북에서 에러 없이 불러오려면 **환경 래퍼, 전처리, 신경망 클래스 구조, 행동 선택 방식**이 아래와 정확히 일치해야 합니다.

### ① 환경 및 관측 이미지 전처리 (`RGBImgObsWrapper` + `pre_state`)
- `SimpleEnv`는 학습 노트북과 동일한 클래스를 사용하며, 반드시 `tile_size=8`로 감싸 `(64, 64, 3)` 입력을 만듭니다.
- 행동 공간은 3개입니다: `0 = Turn left`, `1 = Turn right`, `2 = Move forward`

```python
env = SimpleEnv(render_mode="rgb_array", max_steps=100, random_start=False)
env = RGBImgObsWrapper(env, tile_size=8)  # obs["image"].shape == (64, 64, 3)

def pre_state(obs):
    img = obs["image"]
    return torch.tensor(img, dtype=torch.float32).permute(2, 0, 1) / 255.0
```

### ② 신경망 클래스 정의 (`GridAlignedModel`) — 반드시 동일 구조 사용
> ⚠️ `random_maze_v5_best.pth`는 기존 샘플의 `Model(kernel=8, stride=4)`이 아니라 **타일 정합 `GridAlignedModel(kernel=8, stride=8)`**으로 학습되었습니다. 구조가 다르면 `load_state_dict`에서 크기 불일치 에러가 발생합니다.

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

### ③ 가중치 로드 및 루프 탈출(`Loop-Break`) 추론 코드
랜덤 미로 평가 시 제자리 회전/왕복 루프(`TIMEOUT`)를 방지하려면 아래 `select_action_loop_aware` 함수를 사용하세요.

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

# 추론 루프 예시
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

- **Colab 실행 주의사항**: `display_video(frames)`는 **GPU(T4) 런타임**에서 정상 동작하며, TPU 런타임에서는 오류가 발생합니다.

---

## 4. 보고서(Solution PDF) & 발표(PPT) 작성 가이드

명세서 요구사항에 맞춰 아래 자료를 바로 인용하시면 됩니다.

1. **신경망 구조 및 설계 이유** (`Project2-1 (2).pdf` 슬라이드 8, 17):
   - 기본 `Model(kernel=8, stride=4)`은 고정 맵에서는 수렴(~500 ep)하지만, `8×8` 타일 경계를 걸치기 때문에 랜덤 미로에서 일반화가 제한됨을 확인.
   - 이를 해결하기 위해 **타일 경계와 1:1 정렬되는 `GridAlignedModel(kernel=8, stride=8)`**으로 재설계하여 랜덤 벽 성공률을 `50.0% → 80.0% → 96.7%`로 향상시킨 스토리 구성 (`EXPERIMENT_LOG.md` 참고).
2. **하이퍼파라미터 원리 및 변화 실험** (`Project2-1 (2).pdf` 슬라이드 4):
   - `MODEL_TRAINING_PLAN.md` 3절 표 활용 + 학습 노트북의 `# 하이퍼파라미터 비교 실험` 섹션 실행 결과 그래프(`hyperparameter_comparison.png`) 첨부.
3. **보상 설계 및 커리큘럼/루프 탈출 개선 과정**:
   - `EXPERIMENT_LOG.md`의 **1차(0%) → 2차(맨해튼 거리, 50%/6.7%) → 3차(BFS 보상+GridCNN, 80%/73.3%) → 4차(고정+랜덤 통합, 23스텝) → 5차(4종 장애물+Loop-Break, 96.7%/73.3%)** 수치 및 시각화 궤적 이미지 첨부.

---

## 5. 최종 제출물 체크리스트 (Dec. 15, Tue. 23:59, zip 압축)

- [ ] **발표 동영상** (10~12분, 최대 200MB, 모든 팀원 얼굴 화면 등장)
- [ ] **학습용 소스코드**: `Project2_11_{이름}_{학번}_training.ipynb` (기능별 주석 완비)
- [ ] **추론용 소스코드**: `Project2_11_{이름}_{학번}_Inference.ipynb` (동영상 시각화 포함)
- [ ] **학습 완료 파라미터**: `.pth` 파일 (`random_maze_v5_best.pth`)
- [ ] **Solution PDF** (파일명: 팀번호/이름/학번 규칙 준수)
- [ ] **PPT Slide**
