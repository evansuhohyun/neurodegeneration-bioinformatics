# Day L1 — 신경망 첫걸음: 로지스틱 회귀는 뉴런 하나다

> **주차:** 심화 파트 L — 보행 신호 딥러닝 · **예상 시간:** 75–90분 · **산출물:** `notebooks/advanced/L/L1_first_neuron.ipynb`
>
> **먼저 끝내 둘 레슨:** [Day 32](../../week-5/day-32.md)(로지스틱 회귀, 표준화), [Day 33](../../week-5/day-33.md)(참가자 단위 분할), [Day 34](../../week-5/day-34.md)(ROC-AUC). 선택: [심화 I — Day I13](../I-gait/day-I13.md)(보행 변수)
>
> **이 파트의 원칙:** ① 분할이 항상 먼저, 한 사람은 한쪽에만 ② 정규화 값은 학습 참가자에서만 ③ 성능은 참가자 단위로, 신뢰구간·기준 모델과 함께 ④ "딥러닝이 더 낫다"를 전제하지 않는다 ⑤ 가상 데이터의 성능은 실제 성능이 아니다 ⑥ 개인 진단 도구가 아니다

## 오늘의 목표
- tensor, 손실, 경사하강이 각각 무슨 일을 하는지 설명할 수 있다.
- PyTorch 학습 루프 5단계(예측, 손실, 기울기 초기화, 역전파, 갱신)를 직접 쓸 수 있다.
- 뉴런 하나와 scikit-learn 로지스틱 회귀의 계수를 비교하고, 규제를 맞춰야 값이 같아지는 이유를 설명할 수 있다.

## 🎬 영상으로 먼저 보기

- [Gradient descent, how neural networks learn | Deep Learning Chapter 2 — 3Blue1Brown](https://www.youtube.com/watch?v=IHZwWFHWa-w) (20분 33초)
- **무엇에 주목할까:** 손실을 "낮은 곳을 찾아 내려가는 지형"으로 그리는 장면을 보세요. 영상의 예는 손글씨 그림이지만, 손실을 줄이는 방향으로 가중치를 조금씩 옮긴다는 원리는 오늘의 보행 변수 표와 같습니다.

- [The StatQuest Introduction to PyTorch — StatQuest with Josh Starmer](https://www.youtube.com/watch?v=FHdlXe1bSe4) (23분 22초)
- **무엇에 주목할까:** 선택 시청입니다. `backward()`와 `step()`이 나오는 순서, 그리고 기울기를 지우는 줄이 왜 필요한지 확인하세요. 코드의 모양은 조금 달라도 순서는 오늘 쓰는 루프와 같습니다.

## 개념 설명

### 로지스틱 회귀를 뉴런 하나로 다시 보기

[Day 32](../../week-5/day-32.md)의 로지스틱 회귀는 두 단계였습니다. feature마다 가중치를 곱해 모두 더하고(절편도 더하고), 그 점수를 S자 곡선에 넣어 0과 1 사이의 확률로 바꿉니다. 신경망에서 말하는 **뉴런(neuron)** 하나가 하는 계산이 바로 이것입니다. 이름은 신경세포에서 빌려 왔습니다. 여러 입력을 받아 합하고, 그 합에 따라 출력을 정한다는 점이 닮았기 때문입니다. 비슷한 점은 거기까지이고, 실제 신경세포의 모형은 아닙니다.

같은 계산인데 부르는 말이 다릅니다. 계수는 **가중치(weight)**, 절편은 **편향(bias)**, S자 곡선은 **시그모이드(sigmoid)**, 곡선에 넣기 전의 점수는 **로짓(logit)** 이라고 합니다. 달라지는 것은 **값을 찾는 방법**입니다. scikit-learn은 `fit()` 안에서 알아서 찾아 주었지만, PyTorch에서는 찾는 과정을 우리가 직접 씁니다. 번거로워 보여도 이렇게 해 두면 뉴런이 하나든 수천 개든 같은 코드로 학습시킬 수 있습니다.

PyTorch는 숫자를 **텐서(tensor)** 에 담습니다. NumPy 배열과 거의 같지만 기능이 하나 더 있습니다. 어떤 계산을 거쳐 나온 값인지 기록해 두었다가 **기울기(gradient)** 를 자동으로 구해 줍니다. 정수나 64비트 실수를 그대로 넣으면 자료형이 맞지 않는다는 오류가 나므로, 보통 `torch.float32`로 바꿔 넣습니다.

### 손실과 경사하강: 틀린 정도를 숫자로 만들고, 줄이는 쪽으로 간다

**손실(loss)** 은 지금 가중치가 얼마나 틀리는지를 숫자 하나로 나타낸 값입니다. 군을 구분하는 문제에서는 **이진 교차 엔트로피(binary cross-entropy, BCE)** 를 씁니다. 정답이 PD군인데 확률을 0.9로 냈으면 손실이 작고, 0.1로 냈으면 큽니다. 자신 있게 틀릴수록 벌점이 가파르게 커집니다. PyTorch의 `BCEWithLogitsLoss`는 시그모이드까지 안에서 계산하므로, 모델은 확률이 아니라 로짓을 내놓으면 됩니다.

**경사하강(gradient descent)** 은 이 손실을 줄이는 방법입니다. 가중치를 아주 조금 늘렸을 때 손실이 얼마나 변하는지가 기울기입니다. 기울기가 양수면 가중치를 늘릴수록 손실이 커지므로 줄이는 쪽으로, 음수면 늘리는 쪽으로 옮깁니다. 적정(titration)과 비슷합니다. 지시약의 색을 보고 어느 쪽으로 얼마나 더 넣을지 정하고, 조금 넣고, 다시 확인합니다. 한 번에 얼마나 움직일지를 정하는 값이 **학습률(learning rate)** 입니다. 너무 작으면 오래 걸리고, 너무 크면 최저점을 건너뛰어 오히려 손실이 커집니다.

### 학습 루프 5단계

PyTorch로 무엇을 학습시키든 이 다섯 줄이 반복됩니다.

| 단계 | 코드 | 하는 일 |
|---|---|---|
| 1. 예측 | `logit = model(X)` | 지금 가중치로 답을 내 본다 |
| 2. 손실 | `loss = loss_fn(logit, y)` | 정답과 비교해 틀린 정도를 숫자로 만든다 |
| 3. 기울기 초기화 | `opt.zero_grad()` | 지난번에 계산한 기울기를 지운다 |
| 4. 역전파 | `loss.backward()` | 가중치마다 기울기를 구한다 |
| 5. 갱신 | `opt.step()` | 기울기 반대 방향으로 가중치를 조금 옮긴다 |

3단계를 빼먹기 쉽습니다. PyTorch는 새 기울기를 지난 기울기에 **더해서** 저장하기 때문에, 지우지 않으면 예전 방향까지 섞인 채 움직입니다. 오류는 나지 않고 결과만 이상해집니다. 4단계의 **역전파(backpropagation)** 는 손실에서 출발해 계산을 거꾸로 따라가며 기울기를 구하는 방법입니다. 이 루프를 데이터 전체에 한 번 돌리는 것을 **epoch**라고 부릅니다.

### 은닉층과 비선형 함수: 직선 하나로 안 되는 문제

뉴런 하나는 입력을 더하기만 하므로 두 군을 **직선(평면) 하나**로만 가를 수 있습니다. "값이 가운데면 0, 너무 작거나 너무 크면 1" 같은 규칙은 직선 하나로 나눌 수 없습니다. 입력과 출력 사이에 뉴런 여러 개를 한 줄 더 둔 것을 **은닉층(hidden layer)** 이라고 하고, 이것이 있으면 휜 경계도 그릴 수 있습니다.

조건이 하나 있습니다. 층 사이에 **비선형 함수**를 끼워야 합니다. 가장 흔한 것은 0보다 작으면 0으로, 크면 그대로 두는 **ReLU**입니다. 이것 없이 층만 쌓으면, 더하기를 여러 번 한 것은 결국 더하기 한 번과 같아서 뉴런 하나와 똑같은 일밖에 못 합니다. 예시 3에서 확인합니다. 은닉층을 쌓으면 표현할 수 있는 규칙이 늘어나지만, 그만큼 학습 자료를 외울 능력도 커집니다. 그 문제는 [Day L4](day-L4.md)에서 다룹니다.

## 예시로 이해하기

### 예시 1 — 기울기를 구하고 한 걸음씩 내려가기

배울 값이 하나뿐인 가장 작은 예입니다. 입력이 2이고 정답이 6일 때, `w × 2`가 6이 되게 하는 `w`를 찾습니다. 답은 3입니다.

```python
import torch

w = torch.tensor(0.0, requires_grad=True)     # 배울 값 하나. 기울기를 기록해 달라고 표시
loss = (w * 2 - 6) ** 2                       # 입력 2, 정답 6. 잘 맞는 값은 w = 3
loss.backward()                               # 역전파: d(loss)/dw 계산
print("loss =", loss.item(), "| 기울기 =", w.grad.item())

h = 0.001                                     # w를 아주 조금 움직여 손으로 확인
print("손 계산 기울기 =", round((((0 + h) * 2 - 6) ** 2 - ((0 - h) * 2 - 6) ** 2) / (2 * h), 3))

for step in range(5):
    loss = (w * 2 - 6) ** 2
    w.grad = None                             # 지난 기울기 지우기
    loss.backward()
    with torch.no_grad():
        w -= 0.05 * w.grad                    # 기울기 반대 방향으로 조금(학습률 0.05)
    print(f"step {step + 1}: w = {w.item():.3f}")
```

실행 결과:

```text
loss = 36.0 | 기울기 = -24.0
손 계산 기울기 = -24.0
step 1: w = 1.200
step 2: w = 1.920
step 3: w = 2.352
step 4: w = 2.611
step 5: w = 2.767
```

`w = 0`에서 기울기가 −24입니다. 음수이므로 `w`를 늘리면 손실이 줄어듭니다. PyTorch가 구한 값은 `w`를 위아래로 0.001씩 움직여 직접 잰 값과 같습니다. 그 뒤 다섯 걸음 만에 `w`가 3에 가까워집니다. 3에 가까워질수록 기울기도 작아져서 걸음 폭이 저절로 줄어드는 것도 보세요.

### 예시 2 — 같은 표를 scikit-learn과 뉴런 하나로 풀기

이제 참가자 200명의 **가상** 보행 변수 표를 만듭니다. 한 행이 한 사람입니다. 먼저 참가자를 학습 140명과 평가 60명으로 나누고, 평균과 표준편차는 학습 참가자에서만 구합니다. scikit-learn의 `C`는 **규제(regularization)** 의 세기를 정합니다. 규제는 계수가 너무 커지지 않게 잡아당기는 장치이고, `C`가 작을수록 셉니다.

```python
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

FEATS = ["speed", "stride_cv", "swing_asym"]

def make_table(n=200, seed=0):
    """가상 보행 변수 표. 한 행 = 한 참가자. 실제 환자 데이터가 아니다."""
    rng = np.random.default_rng(seed)
    is_pd = np.arange(n) % 2
    return pd.DataFrame({"participant_id": [f"V{i:03d}" for i in range(n)], "is_pd": is_pd,
                         "speed": rng.normal(1.25 - 0.15 * is_pd, 0.18),        # m/s
                         "stride_cv": rng.normal(2.6 + 0.5 * is_pd, 0.8),       # %
                         "swing_asym": rng.normal(2.5 + 1.0 * is_pd, 1.5)})     # %

df = make_table()
train, test = train_test_split(df, test_size=0.3, stratify=df["is_pd"], random_state=0)   # 분할이 먼저
assert not set(train["participant_id"]) & set(test["participant_id"])
mean, std = train[FEATS].mean(), train[FEATS].std()                 # 학습 참가자에서만 계산
Z_train = ((train[FEATS] - mean) / std).to_numpy()
Z_test = ((test[FEATS] - mean) / std).to_numpy()
y_train, y_test = train["is_pd"].to_numpy(), test["is_pd"].to_numpy()
n = len(train)
print(f"학습 {n}명, 평가 {len(test)}명")

def show(name, coef, intercept):
    print(f"{name:<34}" + "".join(f"{c:>8.3f}" for c in coef) + f"{intercept:>8.3f}")

print(f"{'':<34}{'speed':>8}{'cv':>8}{'asym':>8}{'절편':>7}")
for C in [np.inf, 0.1]:                                             # C가 작을수록 규제가 강하다
    lr = LogisticRegression(C=C, tol=1e-8, max_iter=1000).fit(Z_train, y_train)
    show(f"scikit-learn C={C}", lr.coef_[0], lr.intercept_[0])
```

실행 결과:

```text
학습 140명, 평가 60명
                                     speed      cv    asym     절편
scikit-learn C=inf                  -0.767   0.601   0.746  -0.008
scikit-learn C=0.1                  -0.523   0.435   0.535  -0.004
```

규제가 없으면(`C=inf`) 계수가 크고, 규제를 세게 걸면(`C=0.1`) 0 쪽으로 줄어듭니다. 이제 같은 문제를 PyTorch 뉴런 하나로 풉니다. 5단계 루프가 그대로 들어 있습니다.

```python
Xt = torch.tensor(Z_train, dtype=torch.float32)                     # (140, 3)
yt = torch.tensor(y_train, dtype=torch.float32)                     # (140,)

def train_neuron(weight_decay=0.0, lr=0.5, steps=3000):
    torch.manual_seed(0)
    neuron = nn.Linear(3, 1)                                        # 가중치 3개 + 절편 1개
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.SGD([{"params": neuron.weight, "weight_decay": weight_decay},
                           {"params": neuron.bias, "weight_decay": 0.0}], lr=lr)   # 절편은 규제하지 않는다
    history = []
    for step in range(steps):
        logit = neuron(Xt)[:, 0]          # 1. 예측
        loss = loss_fn(logit, yt)         # 2. 손실
        opt.zero_grad()                   # 3. 기울기 초기화
        loss.backward()                   # 4. 역전파
        opt.step()                        # 5. 갱신
        history.append(loss.item())
    return neuron, history

for name, wd in [("뉴런, 규제 없음", 0.0), ("뉴런, weight_decay = 1/(C*n)", 1 / (0.1 * n))]:
    neuron, _ = train_neuron(wd)
    show(name, neuron.weight.detach().numpy()[0], neuron.bias.item())
```

실행 결과:

```text
뉴런, 규제 없음                           -0.767   0.601   0.746  -0.008
뉴런, weight_decay = 1/(C*n)          -0.523   0.435   0.535  -0.004
```

소수점 셋째 자리까지 짝이 맞습니다. 규제 없는 뉴런은 `C=inf`와, 규제를 맞춘 뉴런은 `C=0.1`과 같습니다. **로지스틱 회귀는 뉴런 하나**라는 말이 비유가 아니라 계산 그대로라는 뜻입니다.

규제를 맞추는 식이 `1/(C×n)`인 이유는 두 도구가 손실을 다르게 세기 때문입니다. scikit-learn은 참가자 `n`명의 손실을 **더한** 값에 `C`를 곱하고 규제를 더합니다. PyTorch의 손실은 `n`명의 **평균**입니다. 식 전체를 `C×n`으로 나누면 규제 쪽에 `1/(C×n)`이 남고, 이것이 `weight_decay` 자리에 들어갑니다. 이 식을 모른 채 두 도구의 기본값을 그대로 쓰면 계수가 달라집니다(scikit-learn의 기본값은 `C=1`, PyTorch의 기본값은 규제 없음). 어느 한쪽이 틀린 것이 아니라 **서로 다른 문제를 푼 것**입니다.

### 예시 3 — 직선 하나로 안 되는 문제와 은닉층

변수 두 개가 모두 평균 근처면 0, 어느 쪽으로든 멀리 벗어나면 1인 **가상** 규칙입니다. 세 모델을 같은 참가자로 학습하고 평가합니다. `auc_ci`는 평가 참가자를 다시 뽑아(bootstrap, [Day 30](../../week-5/day-30.md)) AUC의 95% 신뢰구간을 구하는 함수이고, 이 파트 내내 씁니다.

```python
def auc_ci(y, p, B=2000, seed=0):
    """참가자를 군 안에서 복원추출한 ROC-AUC와 bootstrap 95% CI. 한 값 = 한 참가자."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boots = []
    for _ in range(B):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        boots.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), *np.percentile(boots, [2.5, 97.5])

rng = np.random.default_rng(1)                                      # 가상 참가자 300명, 변수 2개
X = rng.normal(size=(300, 2)).astype("float32")
y = ((X ** 2).sum(1) > 1.4).astype(int)                             # 정답 1 = 가운데에서 멀다(어느 쪽이든)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)

torch.manual_seed(0)
models = {"뉴런 하나": nn.Linear(2, 1),
          "은닉층 8개 + ReLU": nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1)),
          "은닉층 8개, ReLU 없음": nn.Sequential(nn.Linear(2, 8), nn.Linear(8, 1))}
for name, model in models.items():
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    for step in range(500):
        loss = nn.functional.binary_cross_entropy_with_logits(model(torch.tensor(X_tr))[:, 0],
                                                              torch.tensor(y_tr, dtype=torch.float32))
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(X_te))[:, 0]).numpy()
    auc, lo, hi = auc_ci(y_te, p)
    print(f"{name:<18} AUC {auc:.2f} [{lo:.2f}, {hi:.2f}]")
print(f"기준값(다수 군만 찍기) AUC 0.50 | 평가 {len(y_te)}명")
```

실행 결과:

```text
뉴런 하나              AUC 0.56 [0.42, 0.69]
은닉층 8개 + ReLU      AUC 0.99 [0.97, 1.00]
은닉층 8개, ReLU 없음    AUC 0.56 [0.42, 0.69]
기준값(다수 군만 찍기) AUC 0.50 | 평가 90명
```

뉴런 하나의 AUC는 0.56이고 신뢰구간이 기준값 0.50을 포함합니다. 직선으로는 이 규칙을 나눌 수 없습니다. 은닉층과 ReLU를 넣으면 거의 완벽하게 나눕니다. 그런데 같은 은닉층에서 **ReLU만 빼면** 다시 0.56으로 돌아갑니다. 층을 쌓는 것만으로는 부족하고, 비선형 함수가 있어야 합니다.

은닉층이 크게 이긴 것은 정답 규칙을 일부러 휘게 만들었기 때문입니다. 예시 2의 표처럼 직선으로 충분한 문제라면 은닉층은 이득이 없습니다. 실제 보행 데이터가 어느 쪽인지는 미리 알 수 없고, 비교해 봐야 합니다.

## 직접 해보기

1. `notebooks/advanced/L/L1_first_neuron.ipynb`를 만들고 예시 1–3을 직접 입력해 실행합니다. 첫 셀에 "가상 데이터"라고 적어 둡니다.
2. 예시 2의 `train_neuron`으로 **학습률 세 가지**(0.01, 1, 50)의 손실 곡선을 한 그림에 그립니다. 아래 코드를 이어서 실행합니다.

```python
import os
import matplotlib.pyplot as plt

os.makedirs("figures/advanced/L", exist_ok=True)
fig, ax = plt.subplots(figsize=(6, 4))
for lr in [0.01, 1, 50]:
    _, history = train_neuron(weight_decay=0.0, lr=lr, steps=100)
    ax.plot(history, label=f"lr = {lr}")
    print(f"lr = {lr:<5} 처음 {history[0]:.3f}  10번째 {history[9]:.3f}  100번째 {history[-1]:.3f}")
ax.set(xlabel="step", ylabel="training loss", yscale="log", title="Synthetic table: learning rate")
ax.legend()
fig.savefig("figures/advanced/L/L1_learning_rate.png", dpi=150, bbox_inches="tight")
```

실행 결과:

```text
lr = 0.01  처음 0.785  10번째 0.772  100번째 0.680
lr = 1     처음 0.785  10번째 0.534  100번째 0.531
lr = 50    처음 0.785  10번째 1.550  100번째 4.449
```

3. 그림을 보고 세 곡선을 한 줄씩 설명합니다. 0.01은 100번을 돌아도 아직 내려가는 중이고, 1은 열 번 만에 거의 바닥에 닿습니다. 50은 최저점을 건너뛰며 튀어서 처음보다 손실이 커졌습니다. **손실이 줄지 않을 때 가장 먼저 의심할 것은 학습률입니다.**
4. 평가 참가자 60명에서 뉴런 하나의 성능을 확인합니다. 학습률은 학습 손실만 보고 골랐으므로 평가 참가자는 여기서 처음 씁니다.

```python
neuron, _ = train_neuron(weight_decay=1 / (0.1 * n))
with torch.no_grad():
    p_test = torch.sigmoid(neuron(torch.tensor(Z_test, dtype=torch.float32))[:, 0]).numpy()
auc, lo, hi = auc_ci(y_test, p_test)
print(f"뉴런 하나(가상 표)  참가자 {len(y_test)}명  AUC {auc:.2f} [{lo:.2f}, {hi:.2f}]  | 기준값 0.50")
```

실행 결과:

```text
뉴런 하나(가상 표)  참가자 60명  AUC 0.79 [0.66, 0.89]  | 기준값 0.50
```

5. 이 숫자를 문장으로 씁니다. 예: "**가상** 참가자 60명에서 뉴런 하나의 ROC-AUC는 0.79(95% CI 0.66–0.89)였다. 두 군의 차이를 직접 정해 만든 자료이므로 실제 PD 분류 성능이 아니다."

⚠️ **흔한 오류 1 — `RuntimeError: ... dtype`.** NumPy 배열은 대개 64비트 실수인데 `nn.Linear`의 가중치는 32비트입니다. `torch.tensor(배열, dtype=torch.float32)`로 바꿔 넣습니다. 정답 `y`도 정수가 아니라 `float32`여야 `BCEWithLogitsLoss`가 받습니다.

⚠️ **흔한 오류 2 — 시그모이드를 두 번 쓰기.** `BCEWithLogitsLoss`에 확률을 넣으면 오류 없이 돌아가지만 학습이 잘 안 됩니다. 손실에는 **로짓**을 넣고, 확률이 필요할 때만 `torch.sigmoid()`를 씁니다.

### 실제 데이터로 해보기 (선택)

> **데이터:** Hausdorff JM. *Gait in Parkinson's Disease* (v1.0.0). PhysioNet; 2008. [doi:10.13026/C24H3N](https://doi.org/10.13026/C24H3N), 라이선스 ODC-By 1.0. PhysioNet 표준 인용도 함께 적습니다: Pollard T, et al. *Nature Health* (2026). [doi:10.1038/s44360-026-00096-z](https://doi.org/10.1038/s44360-026-00096-z). 오늘은 참가자 표 `demographics.txt`(약 16 KB)만 받습니다. 신호 파일은 [Day L2](day-L2.md)에서 받습니다.

`-L`을 꼭 붙입니다. PhysioNet은 다른 주소로 넘겨 주므로(302 응답), 없으면 0바이트 파일이 저장됩니다.

```bash
curl -L --create-dirs -o data/gaitpdb/demographics.txt https://physionet.org/files/gaitpdb/1.0.0/demographics.txt
```

보행 속도(`Speed_01`, 평소 걷기)와 나이 두 변수로 예시 2를 되풀이합니다. 표의 `Group`은 1이 PD, 2가 대조군입니다. 코드의 `EXCLUDE`는 파일이 중복되었거나 같은 사람일 수 있는 다섯 명입니다. 이유는 [Day L2](day-L2.md)에서 확인합니다.

```python
EXCLUDE = ["JuCo26", "JuPt01", "GaPt18", "SiCo03", "SiCo16"]       # 이유는 Day L2의 실제 데이터 절에서
demo = pd.read_csv("data/gaitpdb/demographics.txt", sep="\t", usecols=range(20))
demo = demo.dropna(subset=["ID"])                                   # 파일 끝의 빈 줄 제거
print("참가자 행:", len(demo), "| Group 1(PD), 2(대조군):", demo["Group"].value_counts().sort_index().tolist())
demo = demo[~demo["ID"].isin(EXCLUDE + ["Juc010"])].dropna(subset=["Speed_01", "Age"])   # Juc010은 신호 파일이 없다
demo["is_pd"] = (demo["Group"] == 1).astype(int)

R = ["Speed_01", "Age"]
tr, te = train_test_split(demo, test_size=0.3, stratify=demo["Study"] + demo["is_pd"].astype(str), random_state=0)
m, s = tr[R].mean(), tr[R].std()
Ztr, Zte = ((tr[R] - m) / s).to_numpy("float32"), ((te[R] - m) / s).to_numpy("float32")
ytr, yte = tr["is_pd"].to_numpy(), te["is_pd"].to_numpy()

sk = LogisticRegression(C=1.0, tol=1e-8).fit(Ztr, ytr)
torch.manual_seed(0)
neuron = nn.Linear(2, 1)
opt = torch.optim.SGD([{"params": neuron.weight, "weight_decay": 1 / (1.0 * len(tr))},
                       {"params": neuron.bias, "weight_decay": 0.0}], lr=0.5)
for step in range(3000):
    loss = nn.functional.binary_cross_entropy_with_logits(neuron(torch.tensor(Ztr))[:, 0],
                                                          torch.tensor(ytr, dtype=torch.float32))
    opt.zero_grad(); loss.backward(); opt.step()
print("scikit-learn 계수", sk.coef_[0].round(3), " 뉴런 계수", neuron.weight.detach().numpy()[0].round(3))
auc, lo, hi = auc_ci(yte, sk.predict_proba(Zte)[:, 1])
print(f"학습 {len(tr)}명, 평가 {len(te)}명(PD {yte.sum()}명)  AUC {auc:.2f} [{lo:.2f}, {hi:.2f}]  | 기준값 0.50")
```

실행 결과(gaitpdb v1.0.0):

```text
참가자 행: 166 | Group 1(PD), 2(대조군): [93, 73]
scikit-learn 계수 [-1.422 -0.029]  뉴런 계수 [-1.422 -0.029]
학습 111명, 평가 48명(PD 28명)  AUC 0.68 [0.52, 0.83]  | 기준값 0.50
```

실제 표에서도 두 계수가 같습니다. 속도의 계수가 음수인 것은 이 모델이 "느리면 PD군 쪽"으로 답한다는 뜻입니다. 나이의 계수는 0에 가깝습니다. 평가 참가자는 48명뿐이라 AUC의 신뢰구간이 0.52부터 0.83까지 넓고, 아래 끝이 기준값에 거의 닿습니다.

여기서 기억해 둘 점이 있습니다. **신호를 하나도 보지 않고 속도와 나이만으로도 어느 정도 구분됩니다.** 그래서 앞으로 CNN이 두 군을 구분하더라도, 병의 특징을 배운 것인지 느린 걸음을 알아본 것인지 따로 확인해야 합니다. [Day L5](day-L5.md)가 그 확인입니다.

## 퀴즈

**1.** 학습 루프에서 `opt.zero_grad()`를 빼먹으면 어떻게 됩니까?
- (a) 오류가 나며 멈춘다
- (b) 지난 기울기가 계속 더해져 엉뚱한 크기와 방향으로 움직인다
- (c) 가중치가 전부 0이 된다
- (d) 아무 차이가 없다

<details><summary>정답 보기</summary>

**(b)**. PyTorch는 새 기울기를 지난 기울기에 더해서 저장합니다. 지우지 않아도 오류가 나지 않으므로 더 위험합니다. 손실이 이상하게 튀면 이 줄이 있는지 확인합니다.

</details>

**2.** 같은 표를 scikit-learn(기본값)과 PyTorch 뉴런 하나(`weight_decay=0`)로 풀었더니 계수가 조금 달랐습니다. 가장 그럴듯한 이유는?
- (a) PyTorch가 틀렸다
- (b) 뉴런 하나는 로지스틱 회귀와 다른 모델이다
- (c) 규제 설정이 다르다
- (d) 참가자 순서가 다르다

<details><summary>정답 보기</summary>

**(c)**. scikit-learn의 기본값은 `C=1`로 규제가 걸려 있고, PyTorch 쪽은 규제가 없습니다. `weight_decay = 1/(C×n)`으로 맞추고 충분히 학습시키면 같은 값이 나옵니다.

</details>

**3.** 은닉층을 넣었는데 ReLU를 빼먹었습니다. 이 모델이 그릴 수 있는 경계는?
- (a) 휜 곡선
- (b) 직선(평면) 하나
- (c) 원
- (d) 층 수만큼의 직선

<details><summary>정답 보기</summary>

**(b)**. 더하기를 여러 번 이어 붙여도 결국 더하기 한 번으로 정리됩니다. 예시 3에서 ReLU를 뺀 모델의 AUC가 뉴런 하나와 똑같이 0.56이었습니다.

</details>

**4.** 학습률을 크게 올렸더니 손실이 처음보다 커졌습니다. 무슨 일이 일어났고, 무엇을 바꿔 봅니까? (단답)

<details><summary>정답 보기</summary>

한 번에 너무 멀리 움직여 최저점을 건너뛰고 반대편으로 튀었습니다. 학습률을 10분의 1 정도로 줄여 봅니다. 이때 비교는 학습 손실이나 검증 자료로 하고, 평가 참가자의 성능을 보며 고르지 않습니다.

</details>

**5.** 표준화의 평균과 표준편차를 200명 전체에서 구하면 왜 안 됩니까? (단답)

<details><summary>정답 보기</summary>

평가 참가자의 정보가 학습 과정에 들어가는 누수입니다([Day 33](../../week-5/day-33.md)). 처음 보는 사람을 만났을 때는 그 사람의 값을 미리 알 수 없으므로, 학습 참가자에서 구한 값을 평가 참가자에게 그대로 적용합니다.

</details>

## 오늘의 산출물 체크리스트
- [ ] `notebooks/advanced/L/L1_first_neuron.ipynb`: 예시 1–3과 직접 해보기 실행. 뉴런과 scikit-learn의 계수가 소수점 둘째 자리까지 같다.
- [ ] `figures/advanced/L/L1_learning_rate.png`: 학습률 세 가지의 손실 곡선과 설명 세 줄.
- [ ] 학습 루프 5단계를 보지 않고 순서대로 적어 보았다.
- [ ] 성능 문장에 참가자 수, 신뢰구간, 기준값, "가상 데이터"가 모두 들어 있다.
- [ ] (선택) 실제 `demographics.txt`로 두 계수가 같은지 확인했다.

## 더 읽을거리
- PyTorch 튜토리얼: [Optimizing Model Parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html), 문서: [BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html)
- scikit-learn 문서: [Linear Models](https://scikit-learn.org/stable/modules/linear_model.html)의 Logistic regression 절(`C`와 손실의 정의)
- 이 과정에서 PyTorch를 쓴 다른 레슨: [심화 G — Day G2](../G-ai-biomed/day-G2.md)(VAE)

---
[← 이전](../K-multimodal-fog/day-K5.md) · [코스 지도](../../../README.md) · [다음 →](day-L2.md)
