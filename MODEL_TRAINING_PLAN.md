# 모델 학습(Model Training) 파트 수행 계획서

본 문서는 `Project2-1 (2).pdf` 요구사항과 제공된 샘플 코드(`[이름_학번]Project2_DQN_maze_training.ipynb`, `[이름_학번]Project2_DQN_maze_Inference.ipynb`)를 바탕으로, **모델 학습 파트**에서 수행해야 할 전체 작업 목록과 구현·실험·제출 기준을 정리한 계획서입니다.

---

## 1. 담당 파트 개요 및 목표

- **목표**: 6×6 크기의 MiniGrid 미로 환경(`SimpleEnv`)에서 에이전트가 시작 지점 `(1, 1)`로부터 목표 지점 `(6, 6)`까지 최단 경로로 도달하도록 **DQN(Deep Q-Network)** 모델을 학습시키고, 학습이 완료된 가중치 파일(`.pth`) 및 학습 곡선·실험 결과를 산출합니다.
- **개발 환경**: Python, PyTorch, Google Colab (GPU 런타임 권장 — TPU 런타임에서는 영상 시각화 등 일부 기능에서 오류가 발생할 수 있음)
- **제출 파일명 규칙**: `Project2_{팀 번호}_{이름}_{학번}.ipynb` (본 프로젝트 기준: `Project2_11_이호수_202402076_training.ipynb`)

---

## 2. 단계별 수행 할 일 (To-Do 체크리스트)

### Step 1. Colab 개발 환경 및 Google Drive 저장 경로 구성
- [ ] Colab 런타임 유형을 **GPU (T4 등)** 로 설정합니다.
- [ ] 필수 패키지를 설치합니다: `gymnasium==0.29.1`, `minigrid`, `torch`, `numpy`, `matplotlib`, `tqdm`.
- [ ] Google Drive를 마운트(`/content/drive`)하고 체크포인트 및 최종 `.pth` 파일을 저장할 폴더(`SAVE_DIR`)를 지정합니다.

### Step 2. 미로 환경(`SimpleEnv`) 연동 및 상태(State) 전처리
- [ ] `MiniGridEnv`를 상속한 `SimpleEnv`가 슬라이드 14의 6×6 미로(외곽 벽 포함 8×8 격자) 구조와 일치하는지 확인합니다.
  - 시작 상태: `(1, 1)`, 목표 상태: `(6, 6)` (초록색 `Goal`)
  - 내부 벽 좌표(11개): `(1, 2), (3, 1), (3, 2), (3, 3), (3, 4), (3, 5), (2, 5), (5, 2), (5, 3), (5, 5), (5, 6)`
  - 행동 공간(Action Space): `0 = Left`, `1 = Right`, `2 = Forward` (3개 이산 행동)
- [ ] **학습 효율을 위한 무작위 시작(`random_start=True`) 적용**:
  - 슬라이드 25의 권장 사항에 따라 학습 에피소드마다 에이전트의 초기 위치·방향을 통로 내 임의 위치로 설정하면 상태 공간 탐색 효율이 크게 향상됩니다.
  - 단, 실제 목표 평가 시작점인 `(1, 1)`(오른쪽 방향) 정책도 충분히 학습되도록 일정 비율(예: 20%)은 `(1, 1)`에서 시작하도록 구성합니다.
- [ ] **보상 함수(Reward Shaping) 설계**:
  - 목표 도달(`terminated`): `+1.0`
  - 일반 이동 스텝: `-0.01` (최단 경로 탐색 유도)
  - 전진(`Forward`) 시 벽에 막혀 제자리에 머문 경우: `-0.03` (불필요한 벽 충돌 억제)
- [ ] **상태 전처리(`pre_state`)**:
  - `RGBImgObsWrapper(env, tile_size=8)`로 `(64, 64, 3)` RGB 이미지 관측치를 획득합니다.
  - PyTorch Conv2d 입력 형식에 맞게 `(3, 64, 64)`로 차원을 재배열(`permute(2, 0, 1)`)하고 `0.0 ~ 1.0` 범위로 정규화(`/ 255.0`)합니다.

### Step 3. Replay Buffer 구현
- [ ] `collections.deque(maxlen=capacity)` 기반의 `ReplayBuffer` 클래스를 구현합니다.
- [ ] `push(state, action, reward, next_state, done)`: 경험 튜플 `(s_t, a_t, r_t, s_{t+1}, done)`을 버퍼에 저장합니다.
- [ ] `sample(batch_size)`: 버퍼에서 `batch_size`만큼 무작위로 샘플링하여 미니배치 텐서/튜플로 반환합니다. (경험 간 시간적 상관관계를 깨고 학습을 안정화)

### Step 4. Q-Network(`Model`) 신경망 설계 및 문서화
- [ ] `(3, 64, 64)` 이미지를 입력받아 3개 행동의 Q-값을 출력하는 **CNN + FC 구조**의 `Model(nn.Module)`을 구현합니다.
  - `Conv1`: `Conv2d(3, 32, kernel_size=8, stride=4)` + ReLU → 출력 `(32, 15, 15)`
  - `Conv2`: `Conv2d(32, 64, kernel_size=4, stride=2)` + ReLU → 출력 `(64, 6, 6)`
  - `Conv3`: `Conv2d(64, 64, kernel_size=3, stride=1)` + ReLU → 출력 `(64, 4, 4)`
  - `Flatten` → `1024`차원 특징 벡터
  - `FC1`: `Linear(1024, 256)` + ReLU
  - `FC2`: `Linear(256, 3)` (Left, Right, Forward 각 행동의 Q-값)
- [ ] **Solution PDF 작성 대비**: 설계한 신경망의 계층별 입력/출력 크기 및 CNN을 선택한 이유(2차원 미로 격자의 공간적 특징·에이전트 위치/방향 추출)를 정리해 둡니다.

### Step 5. 행동 선택 정책(`eps_greedy`) 및 타겟 네트워크(`update_target`)
- [ ] **$\epsilon$-greedy 정책**: 확률 $\epsilon$으로 무작위 탐색(Exploration), 확률 $1 - \epsilon$으로 $\arg\max_a Q(s_t, a)$ 활용(Exploitation)을 수행합니다.
- [ ] **Epsilon Decay**: 에피소드가 진행될수록 $\epsilon \leftarrow \max(\epsilon \times \text{epsilon\_decay},\ \epsilon_{\min})$으로 점진 감소시킵니다.
- [ ] **Target Network 동기화**: `target_model.load_state_dict(model.state_dict())`를 `Target_Update` 주기마다 실행하여 TD 타겟이 매 스텝 흔들리는 현상을 방지합니다.

### Step 6. TD 오차 및 손실 함수 계산(`compute_td_error`)
- [ ] `len(replay_buffer) < batch_size`일 때는 학습을 건너뛰고 `None`을 반환합니다.
- [ ] 타겟 Q-값 계산 시 `torch.no_grad()` 블록 내에서 `target_model(next_state).max(1)[0]`을 계산하고, 종료 여부 `mask = 1 - done`을 곱해 벨만 최적 방정식 타겟을 생성합니다:
  $$y_j = r_j + \gamma \cdot (1 - \text{done}_j) \cdot \max_{a'} Q_{\text{target}}(s_{j+1}, a')$$
- [ ] 손실 함수로 **Huber Loss(`F.smooth_l1_loss`)**를 사용하고, `clip_grad_norm_(..., max_norm=10.0)`을 적용해 기울기 폭발을 방지한 뒤 `optimizer.step()`으로 정책 신경망 가중치를 갱신합니다.
- [ ] **주의사항**: 에피소드가 `max_steps` 초과로 중단(`truncated=True`)된 경우에는 실제 종료(`terminated`)가 아니므로 `ReplayBuffer`에 `terminated`만 `done`으로 전달해야 부트스트래핑이 깨지지 않습니다.

### Step 7. DQN 메인 학습 루프(`run`, `main`) 및 결과 저장
- [ ] `n_episodes` 동안 에피소드를 반복하며 전이 수집 → TD 오차 업데이트 → 타겟 네트워크 동기화 → Epsilon 감쇠를 수행합니다.
- [ ] 500 에피소드마다 중간 체크포인트(`DQN_parameters_ep{i}.pth`)를 저장하고, 주기적으로 `(1, 1)` 고정 시작 평가를 수행해 최단 스텝으로 목표에 도달한 최고 성능 모델(`DQN_best.pth`)을 별도 저장합니다.
- [ ] 학습 완료 후 `reward_plot(total_reward)`로 에피소드별 총 보상 및 이동 평균(Moving Average) 그래프를 시각화하고 최종 모델(`DQN_parameters.pth`)을 저장합니다.

### Step 8. 자체 검증 및 추론(Inference) 파트 연동
- [ ] 학습이 끝난 `.pth` 가중치를 로드하여 `(1, 1)` 고정 시작 환경에서 `epsilon=0`으로 주행시켰을 때 목표 `(6, 6)`에 도달하는지 및 소요 스텝 수를 확인합니다.
- [ ] 추론(Inference) 담당 노트북(`..._Inference.ipynb`)에서 동일한 `SimpleEnv`, `RGBImgObsWrapper`, `pre_state`, `Model` 구조를 사용하여 `.pth`를 불러올 수 있도록 모델 클래스 정의와 가중치 파일을 팀과 공유합니다.

---

## 3. 하이퍼파라미터 원리·설정값·변화 실험 계획 (필수 보고 항목)

명세서 슬라이드 4에 따라 **각 하이퍼파라미터의 원리, 설정값 근거, 값 변화에 따른 결과 변화**를 실험하고 Solution PDF 및 발표 자료에 포함해야 합니다.

| 하이퍼파라미터 | 원리 및 역할 | 기본 설정값 | 값을 키웠을 때 예상 변화 | 값을 줄였을 때 예상 변화 |
|---|---|---|---|---|
| **Learning Rate (`lr`)** | Adam 옵티마이저가 신경망 가중치를 한 번에 갱신하는 보폭 | `1e-4` | 수렴이 빠를 수 있으나 Q-값이 발산하거나 진동하기 쉬움 | 학습 안정성은 높으나 수렴까지 매우 많은 에피소드 필요 |
| **Discount Factor (`gamma`)** | 미래 보상의 현재 가치 반영 비율 ($\gamma \in [0, 1]$) | `0.99` | 목표 도달 등 장기 보상을 중시하여 최단 경로 학습에 유리 | 단기 보상(스텝 페널티 회피 등)에 치우쳐 목표 도달 실패 위험 |
| **Epsilon Decay (`epsilon_decay`)** | 매 에피소드 $\epsilon$을 줄여 탐색에서 활용으로 전환하는 속도 | `0.997` | 탐색 기간이 길어져 다양한 경로 학습 후 안정적 수렴 | 너무 빨리 활용으로 전환되어 국소 최적해에 갇힐 위험 |
| **Batch Size (`batch_size`)** | 한 번의 가중치 업데이트에 사용하는 경험 샘플 수 | `64` | 기울기 추정이 안정적이나 스텝당 연산 시간 증가 | 업데이트가 빠르나 배치 내 노이즈가 커져 손실이 요동침 |
| **Replay Buffer Capacity** | 과거 경험을 저장할 수 있는 최대 큐 크기 | `20000` | 오래된 초기 정책의 경험까지 유지해 망각 방지(단, 오래된 분포 잔존) | 최신 경험 위주로 학습하나 과거 경로를 빠르게 잊을(Catastrophic Forgetting) 위험 |
| **Target Update Period** | 정책 네트워크 가중치를 타겟 네트워크에 복사하는 주기 | `20` (에피소드) | 타겟이 안정적이나 최신 Q-값 반영이 느려 학습 속도 저하 | 최신 Q-값을 빠르게 반영하나 타겟이 자주 변해 학습이 불안정해질 수 있음 |
| **Episodes (`n_episodes`)** | 전체 학습 에피소드 수 | `2000` | 충분한 수렴 및 이동 평균 보상 안정화 | 학습 미완료 상태에서 종료되어 목표 도달 성공률 저하 |

### 권장 비교 실험 시나리오 및 노트북 별도 실험 섹션 사용법
노트북(`Project2_11_이호수_202402076_training.ipynb`) 하단의 **`# 하이퍼파라미터 비교 실험 (별도 실행 섹션)`**을 실행하면 아래 비교 실험이 순차 수행됩니다.
1. **`baseline`**: 기본 권장 설정 (`lr=1e-4, epsilon_decay=0.997, random_start=True, random_maze=False`)
2. **`lr_high_1e3`**: 학습률 과다 시 Q-값 진동/수렴 비교 (`lr=1e-3`)
3. **`eps_fast_099`**: 탐색률 급감 시 조기 수렴 여부 비교 (`epsilon_decay=0.99`)
4. **`fixed_start`**: 초기 위치 고정 대비 무작위 시작의 수렴 속도 비교 (`random_start=False`)

- **실험별 `.pth` 모델 분리 저장**: 각 실험마다 `SAVE_DIR/experiments/{exp_name}_best.pth`, `{exp_name}_final.pth`가 개별 저장되며, 통합 이동 평균 곡선(`hyperparameter_comparison.png`)과 요약 표가 자동 생성됩니다.

### 고정 미로 vs 랜덤 장애물 미로(`random_maze`) 선택 가이드
- **과제 제출 기준 (`random_maze=False`, 기본값)**: 명세서 슬라이드 14의 고정 6×6 미로(회색 벽 11칸 + 검은색 통로, 함정 장애물 없음)에서 최단 경로를 빠르고 안정적으로 수렴시키는 용도입니다. 추론(Inference) 평가 및 최종 제출용 `.pth`는 이 설정을 기준으로 합니다.
- **랜덤 장애물 미로 장시간 학습 (`# 랜덤 장애물 미로 장시간 학습` 별도 심화 섹션)**: 하이퍼파라미터 비교 실험과 분리된 노트북 맨 하단 섹션에서 실행합니다. 매 에피소드 **랜덤 벽(`Wall`) + 용암 장애물(`Lava`, 밟으면 즉시 종료 및 `-1.0` 페널티)**이 생성되며 BFS 검증으로 `(1, 1) → (6, 6)` 경로를 보장합니다. **거리 기반 보상(`distance_shaping=True`) + Double DQN + 4단계 커리큘럼 학습(12,000 에피소드, 버퍼 `60,000`, 배치 `128`)**으로 학습한 뒤, `SAVE_DIR/random_maze/`에 `random_maze_best.pth` 및 `random_maze_final.pth`를 저장하고 고정 미로 / 랜덤 벽 미로 30회 / 랜덤 벽+용암 미로 30회 일반화 성공률 및 실패 원인(용암 사망·시간 초과)을 평가합니다.

---

## 4. 최종 제출물 및 주의사항 체크리스트

- [ ] **코드 주석 (슬라이드 5)**: 모든 코드 셀에 기능별 한국어 주석 작성 완료
- [ ] **제출 소스코드 (슬라이드 2, 6, 28)**:
  - 학습용 `.ipynb` (`Project2_11_이호수_202402076_training.ipynb`)
  - 추론용 `.ipynb` (팀/추론 파트 연동)
- [ ] **학습 완료 파라미터 (`.pth`)**: `DQN_parameters.pth` (또는 최고 성능 `DQN_best.pth`)
- [ ] **Solution PDF & PPT Slide**:
  - 미로 환경 설계 설명 (`SimpleEnv`)
  - DQN 알고리즘, Replay Buffer, 신경망 구조(CNN+FC) 및 설계 이유
  - 하이퍼파라미터 원리·설정값 설명 및 값 변화 실험 결과 그래프/비교표
- [ ] **발표 동영상 (10~12분, 200MB 이하)**: 모든 팀원 화면 등장 및 파트별 발표 녹화 병합
