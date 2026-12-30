# Day L3 — 1D CNN: 스스로 배우는 필터

> **주차:** 심화 파트 L — 보행 신호 딥러닝 · **예상 시간:** 75–90분 · **산출물:** `notebooks/advanced/L/L3_cnn1d.ipynb`
>
> **먼저 끝내 둘 레슨:** [Day L2](day-L2.md)(구간과 분할), [Day 23](../../week-4/day-23.md)(이동평균과 필터), [심화 I — Day I13](../I-gait/day-I13.md)(stride time)
>
> **이 파트의 원칙:** ① 분할이 항상 먼저, 한 사람은 한쪽에만 ② 정규화 값은 학습 참가자에서만 ③ 성능은 참가자 단위로, 신뢰구간·기준 모델과 함께 ④ "딥러닝이 더 낫다"를 전제하지 않는다 ⑤ 가상 데이터의 성능은 실제 성능이 아니다 ⑥ 개인 진단 도구가 아니다

## 오늘의 목표
- 합성곱을 손으로 계산하고 `nn.Conv1d`의 결과와 같음을 확인할 수 있다.
- 층을 쌓을 때 한 칸이 보는 범위(receptive field)와 파라미터 수를 계산할 수 있다.
- 3층짜리 1D CNN을 CPU에서 학습시키고, 첫 층 필터를 그려 조심스럽게 해석할 수 있다.

## 🎬 영상으로 먼저 보기

- [But what is a convolution? — 3Blue1Brown](https://www.youtube.com/watch?v=KuXjwB4LzSA) (23분 1초)
- **무엇에 주목할까:** 짧은 숫자 목록을 긴 목록 위에서 밀어 가며 곱하고 더하는 장면을 보세요. 영상의 수학적 합성곱은 목록 하나를 **뒤집은 뒤** 밉니다. 딥러닝의 "합성곱"은 뒤집지 않습니다. 이 차이를 예시 1에서 확인합니다.

- [Neural Networks Part 8: Image Classification with Convolutional Neural Networks (CNNs) — StatQuest with Josh Starmer](https://www.youtube.com/watch?v=HGwBXDKFk9I) (15분 23초)
- **무엇에 주목할까:** 필터, ReLU, pooling이 이어지는 순서를 보세요. 영상은 그림(2차원)을 다루지만 오늘은 시간축 하나만 따라 밉니다. 순서와 역할은 같습니다.

## 개념 설명

### 사람이 정한 필터, 데이터가 정하는 필터

[Day 23](../../week-4/day-23.md)에서 이동평균을 썼습니다. 이웃한 값 몇 개에 같은 가중치를 곱해 더하는 필터였고, 가중치는 **사람이 정했습니다**. 잡음을 줄이겠다는 목적이 분명했기 때문입니다.

**합성곱 신경망(convolutional neural network, CNN)** 도 똑같이 짧은 가중치 묶음을 신호 위에서 밀며 곱하고 더합니다. 이 묶음을 **필터** 또는 **kernel**이라고 합니다. 다른 점은 하나입니다. 가중치를 사람이 정하지 않고 **손실이 줄어드는 방향으로 학습**합니다. 항체에 빗대면, 이동평균은 이미 알고 있는 항원에 맞춰 고른 항체이고 CNN의 필터는 여러 후보에서 출발해 표적에 맞게 다듬어지는 항체입니다. 다만 무엇에 맞게 다듬어졌는지는 우리가 정해 주지 않았으므로, 원하던 특징에 붙는다는 보장이 없습니다.

필터 하나를 신호 전체에 밀어 쓰므로, 발이 닿는 모양이 구간의 앞에 있든 뒤에 있든 같은 필터가 찾아냅니다. 그리고 시간마다 다른 가중치를 두지 않아도 되어 파라미터 수가 크게 줄어듭니다.

### 층을 쌓으면 더 넓게 본다: receptive field

kernel이 9칸이면 50 Hz에서 0.18초를 봅니다. 뒤꿈치가 닿는 순간은 볼 수 있어도 한 걸음 주기(약 1.1초)는 볼 수 없습니다. 그래서 층을 쌓습니다. 둘째 층은 첫 층의 출력을 보므로, 원래 신호로 따지면 더 넓은 범위를 보게 됩니다. 이렇게 **출력 한 칸이 원래 신호에서 보는 범위**를 **receptive field(수용 영역)** 라고 합니다. 망막 신경절세포의 수용장과 같은 말이고 뜻도 비슷합니다.

범위를 빨리 넓히는 방법이 **pooling**입니다. `MaxPool1d(4)`는 네 칸마다 최댓값 하나만 남겨 시간축을 4분의 1로 줄입니다. 그다음 층의 9칸은 원래 신호에서 4표본씩 떨어진 아홉 곳을 보는 것과 같습니다. 모델을 만들기 전에 **"마지막 층이 한 걸음 주기보다 넓게 보는가"** 를 계산해 봅니다. 그보다 좁으면 걸음 사이의 시간 간격은 직접 볼 수 없습니다.

### 파라미터 수를 왜 세는가

**파라미터**는 학습으로 정하는 가중치와 편향의 개수입니다. 합성곱 층에서는 `(입력 channel × kernel 길이 + 1) × 필터 수`로 셉니다. 이 숫자를 참가자 수와 나란히 놓아 봅니다. 파라미터가 3,657개이고 학습 참가자가 60명이라면 외울 능력이 충분히 있다는 뜻입니다. 그래서 작은 모델로 시작하고, [Day L4](day-L4.md)에서 외우는 것을 막는 방법을 씁니다.

파라미터가 많다고 반드시 나쁜 것은 아니고, 적다고 안전한 것도 아닙니다. 다만 "우리 자료에 비해 모델이 얼마나 큰가"를 말할 수 있어야 결과를 읽는 사람이 판단할 수 있습니다.

## 예시로 이해하기

### 예시 1 — 손으로 한 합성곱과 `nn.Conv1d`는 같다

8점짜리 신호 위에서 3칸 kernel `[-1, 0, 2]`를 밉니다. 겹친 곳끼리 곱해 더하면 됩니다. 뒤집었는지 아닌지 드러나도록 일부러 좌우가 다른 kernel을 골랐습니다.

```python
import numpy as np
import torch
from torch import nn

x = np.array([0, 0, 1, 3, 3, 1, 0, 0], dtype="float32")      # 짧은 신호 8점
k = np.array([-1, 0, 2], dtype="float32")                    # kernel 3칸(일부러 비대칭)

by_hand = [float((x[i:i + 3] * k).sum()) for i in range(len(x) - 2)]   # 겹쳐 놓고 곱해서 더하기
layer = nn.Conv1d(1, 1, kernel_size=3, bias=False)
layer.weight.data = torch.tensor(k).view(1, 1, 3)            # (출력 channel, 입력 channel, kernel)
by_torch = layer(torch.tensor(x).view(1, 1, -1)).detach().numpy().ravel()   # (batch, channel, time)

print("손 계산           ", by_hand)
print("nn.Conv1d         ", by_torch.tolist())
print("np.correlate      ", np.correlate(x, k, mode="valid").tolist())
print("np.convolve       ", np.convolve(x, k, mode="valid").tolist(), "← kernel을 뒤집는다")
print("np.convolve(k[::-1])", np.convolve(x, k[::-1], mode="valid").tolist())
```

실행 결과:

```text
손 계산            [2.0, 6.0, 5.0, -1.0, -3.0, -1.0]
nn.Conv1d          [2.0, 6.0, 5.0, -1.0, -3.0, -1.0]
np.correlate       [2.0, 6.0, 5.0, -1.0, -3.0, -1.0]
np.convolve        [-1.0, -3.0, -1.0, 5.0, 6.0, 2.0] ← kernel을 뒤집는다
np.convolve(k[::-1]) [2.0, 6.0, 5.0, -1.0, -3.0, -1.0]
```

첫 칸을 직접 따라가 봅니다. 신호의 앞 세 점은 `0, 0, 1`이고 kernel은 `-1, 0, 2`이므로 0 + 0 + 2 = 2입니다. `nn.Conv1d`와 `np.correlate`가 같은 답을 냅니다.

`np.convolve`는 다릅니다. 수학에서 말하는 합성곱은 kernel을 뒤집은 뒤 밀기 때문입니다. PyTorch의 `Conv1d`는 뒤집지 않으므로 정확히는 **상호상관(cross-correlation)** 입니다. 어차피 가중치를 학습으로 정하니 성능에는 차이가 없지만, 학습된 필터를 그려서 해석하거나 SciPy로 다시 계산할 때는 방향을 헷갈리면 안 됩니다.

### 예시 2 — 모델을 층마다 따라가기

L2에서 만든 `(batch, 2, 250)` 입력이 층을 지날 때마다 어떤 모양이 되는지, 파라미터가 몇 개인지 출력합니다.

```python
def make_cnn(dropout=0.0):
    return nn.Sequential(
        nn.Conv1d(2, 8, kernel_size=9, padding=4), nn.ReLU(), nn.MaxPool1d(4),
        nn.Conv1d(8, 16, kernel_size=9, padding=4), nn.ReLU(), nn.MaxPool1d(4),
        nn.Conv1d(16, 16, kernel_size=9, padding=4), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
        nn.Flatten(), nn.Dropout(dropout), nn.Linear(16, 1))

torch.manual_seed(0)
cnn = make_cnn()
out = torch.zeros(32, 2, 250)                                # window 32개, 두 발, 5초
print(f"{'입력':<20}{str(tuple(out.shape)):<18}")
for layer in cnn:
    out = layer(out)
    n_par = sum(p.numel() for p in layer.parameters())
    print(f"{type(layer).__name__:<22}{str(tuple(out.shape)):<18}{n_par if n_par else ''}")
print("전체 파라미터:", sum(p.numel() for p in cnn.parameters()))
print("첫 층 손 계산: (입력 2 x kernel 9 + 절편 1) x 필터 8 =", (2 * 9 + 1) * 8)
```

실행 결과:

```text
입력                  (32, 2, 250)
Conv1d                (32, 8, 250)      152
ReLU                  (32, 8, 250)
MaxPool1d             (32, 8, 62)
Conv1d                (32, 16, 62)      1168
ReLU                  (32, 16, 62)
MaxPool1d             (32, 16, 15)
Conv1d                (32, 16, 15)      2320
ReLU                  (32, 16, 15)
AdaptiveAvgPool1d     (32, 16, 1)
Flatten               (32, 16)
Dropout               (32, 16)
Linear                (32, 1)           17
전체 파라미터: 3657
첫 층 손 계산: (입력 2 x kernel 9 + 절편 1) x 필터 8 = 152
```

시간축은 250 → 62 → 15 → 1로 줄고, channel은 2 → 8 → 16으로 늘어납니다. 마지막 `AdaptiveAvgPool1d(1)`는 필터마다 시간 전체의 평균을 하나씩 남깁니다. "그 모양이 **언제** 나왔는가"는 버리고 "**얼마나** 나왔는가"만 남기는 셈입니다. 전체 파라미터는 3,657개입니다.

### 예시 3 — 마지막 층은 몇 초를 보는가

```python
FS = 50
def receptive_field(layers):
    """layers = [(이름, kernel, stride)]. 출력 한 칸이 보는 입력 표본 수를 층마다 출력한다."""
    rf, jump = 1, 1
    for name, kernel, stride in layers:
        rf += (kernel - 1) * jump                            # 지금까지의 간격(jump)만큼 넓어진다
        jump *= stride
        print(f"{name:<8} receptive field {rf:>3}표본 = {rf / FS:.2f}초")

receptive_field([("conv1", 9, 1), ("pool1", 4, 4), ("conv2", 9, 1), ("pool2", 4, 4), ("conv3", 9, 1)])
```

실행 결과:

```text
conv1    receptive field   9표본 = 0.18초
pool1    receptive field  12표본 = 0.24초
conv2    receptive field  44표본 = 0.88초
pool2    receptive field  56표본 = 1.12초
conv3    receptive field 184표본 = 3.68초
```

첫 층은 0.18초만 보지만 셋째 합성곱 층은 3.68초를 봅니다. stride가 약 1.1초이므로 걸음 주기가 세 번 들어갑니다. 걸음 사이의 시간이 들쭉날쭉한지도 원리상 볼 수 있는 범위입니다. 볼 **수 있다**는 것과 실제로 그것을 **배웠다**는 것은 다릅니다.

## 직접 해보기

1. `notebooks/advanced/L/L3_cnn1d.ipynb`를 만들고 예시 1–3을 실행합니다.
2. 가상 참가자 100명의 신호를 만들고, **참가자를 먼저 나눈 뒤** 학습 참가자에서만 평균과 표준편차를 구합니다. `make_walk`는 L2와 같은 함수입니다.

```python
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

def make_walk(rng, is_pd, seconds=40):
    """가상 보행 한 기록: (2, 시간) = 왼발·오른발 수직력(N). 실제 환자 데이터가 아니다."""
    t = np.arange(0, seconds, 1 / FS)
    weight = rng.normal(700, 100)                       # 체중(N)
    stride = rng.normal(1.10, 0.08)                     # 이 사람의 평균 stride time(s)
    cv = (0.035 if is_pd else 0.020) * rng.lognormal(0, 0.3)      # 걸음 간 변동(가정)
    hump = rng.normal(0.20 if is_pd else 0.28, 0.06)              # 이중 봉우리의 깊이(가정)
    ic = np.cumsum(rng.normal(stride, cv * stride, int(seconds / 0.6)))   # 왼발 접지 시각
    phase = np.interp(t, ic - ic[0], np.arange(len(ic)))          # 지금 몇 번째 stride의 어디인가
    feet = []
    for shift in (0.0, 0.5):                            # 오른발은 반 주기 차이
        u = ((phase + shift) % 1) / 0.62                # stance = 주기의 62%
        force = np.where(u < 1, np.sin(np.pi * u) + hump * np.sin(3 * np.pi * u), 0)
        feet.append(weight * force.clip(0) + rng.normal(0, 5, len(t)))
    return np.array(feet, dtype="float32")

def windows(walks, win=250):
    """(참가자, 발, 시간) → 체중 정규화 → (참가자, window, 발, 250)"""
    walks = walks / walks.sum(1, keepdims=True).mean(2, keepdims=True)
    return walks.reshape(len(walks), 2, -1, win).transpose(0, 2, 1, 3).astype("float32")

def auc_ci(y, p, B=2000, seed=0):
    """참가자를 군 안에서 복원추출한 ROC-AUC와 bootstrap 95% CI. 한 값 = 한 참가자."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boots = []
    for _ in range(B):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        boots.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), *np.percentile(boots, [2.5, 97.5])

N = 100                                                      # 가상 참가자 100명
rng = np.random.default_rng(3)
is_pd = np.arange(N) % 2
X = windows(np.stack([make_walk(rng, k) for k in is_pd]))    # (100, 8, 2, 250)
train, test = train_test_split(np.arange(N), test_size=0.4, stratify=is_pd, random_state=0)   # 참가자를 먼저 나눈다
assert not set(train) & set(test)
mean = X[train].mean(axis=(0, 1, 3), keepdims=True)[0]       # 학습 참가자에서만
std = X[train].std(axis=(0, 1, 3), keepdims=True)[0]
X = (X - mean) / std
print("학습 window", X[train].reshape(-1, 2, 250).shape, "| 평가 window", X[test].reshape(-1, 2, 250).shape)
```

실행 결과:

```text
학습 window (480, 2, 250) | 평가 window (320, 2, 250)
```

3. CNN을 학습시킵니다. 루프는 L1의 5단계 그대로이고, 묶음(batch)으로 나눠 돌리는 것만 다릅니다. 평가할 때는 한 사람의 구간 8개에서 나온 확률을 평균 내어 **참가자마다 값 하나**로 만듭니다.

```python
def person_prob(model, X_people):
    """(참가자, window, 발, 시간) → 참가자마다 window 확률의 평균"""
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(X_people.reshape(-1, 2, 250)))[:, 0]).numpy()
    return p.reshape(len(X_people), -1).mean(1)

ds = TensorDataset(torch.tensor(X[train].reshape(-1, 2, 250)),
                   torch.tensor(np.repeat(is_pd[train], X.shape[1]), dtype=torch.float32))
torch.manual_seed(0)
cnn = make_cnn()
first_before = cnn[0].weight.detach().clone()                # 학습 전 필터를 복사해 둔다
opt = torch.optim.Adam(cnn.parameters(), lr=0.003)
loss_fn = nn.BCEWithLogitsLoss()
for epoch in range(20):                                      # 20번으로 미리 정해 둠(평가 성능을 보고 고르지 않는다)
    cnn.train()
    total = 0
    for xb, yb in DataLoader(ds, batch_size=32, shuffle=True):
        loss = loss_fn(cnn(xb)[:, 0], yb)                    # 1. 예측, 2. 손실
        opt.zero_grad(); loss.backward(); opt.step()         # 3. 초기화, 4. 역전파, 5. 갱신
        total += loss.item() * len(xb)
    if epoch % 5 == 4:
        print(f"epoch {epoch + 1:>2}  학습 손실 {total / len(ds):.3f}")

p = person_prob(cnn, X[test])
y = is_pd[test]
auc, lo, hi = auc_ci(y, p)
print(f"가상 데이터, 평가 참가자 {len(test)}명: AUC {auc:.2f} [{lo:.2f}, {hi:.2f}]")
print(f"기준값(다수 군만 찍기): AUC 0.50, 정확도 {max(y.mean(), 1 - y.mean()):.2f} | CNN 정확도 {((p > 0.5) == y).mean():.2f}")
```

실행 결과:

```text
epoch  5  학습 손실 0.636
epoch 10  학습 손실 0.609
epoch 15  학습 손실 0.596
epoch 20  학습 손실 0.590
가상 데이터, 평가 참가자 40명: AUC 0.73 [0.56, 0.89]
기준값(다수 군만 찍기): AUC 0.50, 정확도 0.50 | CNN 정확도 0.72
```

   "평가 참가자 40명에서 AUC 0.73(95% CI 0.56–0.89), 기준값 0.50"이라고 씁니다. 신뢰구간이 넓어서 "조금 나은 정도"부터 "꽤 잘 구분함"까지 모두 가능합니다. 그리고 이것은 제가 차이를 넣어 만든 가상 데이터의 점수입니다.

4. 첫 층 필터를 학습 전(점선)과 후(실선)로 겹쳐 그립니다.

```python
import os
import matplotlib.pyplot as plt

os.makedirs("figures/advanced/L", exist_ok=True)
after = cnn[0].weight.detach()                               # (필터 8, 발 2, kernel 9)
fig, axes = plt.subplots(2, 4, figsize=(11, 4.5), sharex=True, sharey=True)
ms = np.arange(9) / FS * 1000
for i, ax in enumerate(axes.ravel()):
    for foot, color in [(0, "tab:blue"), (1, "tab:orange")]:
        ax.plot(ms, after[i, foot], color=color, label=["left", "right"][foot])
        ax.plot(ms, first_before[i, foot], color=color, ls=":", lw=1)
    ax.axhline(0, color="0.7", lw=0.8); ax.set_title(f"filter {i}", fontsize=9)
axes[0, 0].legend(fontsize=8); fig.supxlabel("time in kernel (ms)")
fig.suptitle("First-layer filters: solid = after training, dotted = before (synthetic signals)")
fig.tight_layout(); fig.savefig("figures/advanced/L/L3_filters.png", dpi=150)

change = (after - first_before).abs().mean(dim=(1, 2)).numpy()
print("필터별 평균 변화:", change.round(3))
print("필터별 계수의 합(왼발+오른발):", after.sum(dim=(1, 2)).numpy().round(2))
```

실행 결과:

```text
필터별 평균 변화: [0.04  0.038 0.093 0.067 0.049 0.053 0.079 0.068]
필터별 계수의 합(왼발+오른발): [-0.92 -0.28  1.54  0.75  0.51 -1.01  1.17  1.39]
```

   그림에서 계수가 앞은 음수, 뒤는 양수인 필터는 힘이 **빠르게 늘어나는 순간**에 크게 반응합니다. 모두 비슷한 양수라면 이동평균에 가깝습니다. 점선과 실선이 거의 겹치는 필터도 있습니다. 처음에 무작위로 정해진 모양이 별로 바뀌지 않았다는 뜻입니다.

⚠️ **흔한 오류 1 — 필터 그림에 이야기를 붙이기.** 필터 모양을 보고 "이 필터는 PD의 특징을 찾았다"고 쓰면 안 됩니다. 무작위 시작값의 흔적이 남아 있고, seed를 바꾸면 다른 모양이 나옵니다. 말할 수 있는 것은 "이런 모양의 입력에 크게 반응한다"까지입니다.

⚠️ **흔한 오류 2 — `model.eval()` 빼먹기.** 평가할 때 `model.eval()`을 부르지 않으면 dropout이 켜진 채로 예측해 실행할 때마다 값이 달라집니다. 학습을 시작할 때는 `model.train()`, 예측하기 전에는 `model.eval()`입니다.

### 실제 데이터로 해보기

> **데이터:** Hausdorff JM. *Gait in Parkinson's Disease* (v1.0.0). PhysioNet; 2008. [doi:10.13026/C24H3N](https://doi.org/10.13026/C24H3N), ODC-By 1.0. [Day L2](day-L2.md)의 "실제 데이터로 해보기"에서 만든 `splits.csv`와 `gait_windows.npz`가 필요합니다.

같은 모델을 같은 설정으로 실제 자료에 학습시킵니다. 오늘은 **검증 참가자**의 성능만 봅니다. 평가 참가자는 L4에서 모델을 정한 다음에 엽니다.

```python
people = pd.read_csv("data/gaitpdb/splits.csv")              # Day L2의 산출물
Xr = np.load("data/gaitpdb/gait_windows.npz")["X"]           # 행 순서 = people의 행 순서
idx = {s: np.flatnonzero(people["split"] == s) for s in ["train", "val"]}     # test는 Day L4까지 열지 않는다
yr = people["is_pd"].to_numpy()
m, s = Xr[idx["train"]].mean(axis=(0, 1, 3), keepdims=True)[0], Xr[idx["train"]].std(axis=(0, 1, 3), keepdims=True)[0]
Xr = (Xr - m) / s

ds = TensorDataset(torch.tensor(Xr[idx["train"]].reshape(-1, 2, 250)),
                   torch.tensor(np.repeat(yr[idx["train"]], Xr.shape[1]), dtype=torch.float32))
torch.manual_seed(0)
cnn_real = make_cnn()
opt = torch.optim.Adam(cnn_real.parameters(), lr=0.003)
for epoch in range(20):
    cnn_real.train()
    for xb, yb in DataLoader(ds, batch_size=32, shuffle=True):
        loss = loss_fn(cnn_real(xb)[:, 0], yb)
        opt.zero_grad(); loss.backward(); opt.step()
p, y = person_prob(cnn_real, Xr[idx["val"]]), yr[idx["val"]]
auc, lo, hi = auc_ci(y, p)
print(f"학습 {len(idx['train'])}명, 검증 {len(y)}명(PD {y.sum()}명)")
print(f"검증 참가자 AUC {auc:.2f} [{lo:.2f}, {hi:.2f}] | 정확도 {((p > 0.5) == y).mean():.2f}, 다수 군만 찍기 {max(y.mean(), 1 - y.mean()):.2f}")
```

실행 결과(gaitpdb v1.0.0):

```text
학습 96명, 검증 32명(PD 18명)
검증 참가자 AUC 0.65 [0.43, 0.85] | 정확도 0.66, 다수 군만 찍기 0.56
```

검증 참가자 32명에서 AUC 0.65이고 신뢰구간(0.43–0.85)이 기준값 0.50을 포함합니다. 이 결과로는 CNN이 두 군을 구분한다고 말할 수 없습니다. 실망스러워도 이대로 적습니다. 여기서 점수가 오를 때까지 설정을 바꾸고 싶어지는데, 그렇게 하면 어떤 일이 생기는지가 내일의 주제입니다.

## 퀴즈

**1.** `nn.Conv1d`가 하는 계산은 정확히 무엇입니까?
- (a) kernel을 뒤집은 뒤 밀며 곱해 더한다
- (b) kernel을 뒤집지 않고 밀며 곱해 더한다
- (c) 신호를 주파수로 바꾼다
- (d) 가장 큰 값을 고른다

<details><summary>정답 보기</summary>

**(b)**. 수학에서는 이것을 상호상관이라고 부릅니다. `np.convolve`는 뒤집기 때문에 같은 kernel을 넣어도 답이 다릅니다.

</details>

**2.** 입력 channel 2개, kernel 9, 필터 8개인 합성곱 층의 파라미터 수는? (단답)

<details><summary>정답 보기</summary>

(2 × 9 + 1) × 8 = **152개**입니다. 1은 필터마다 하나씩 있는 편향입니다. 입력의 길이(250)는 들어가지 않습니다. 같은 필터를 시간축 전체에 밀어 쓰기 때문입니다.

</details>

**3.** 50 Hz 신호에서 kernel 9짜리 합성곱 층 **하나만** 쓴 모델이 stride time의 변동을 직접 볼 수 있습니까?
- (a) 볼 수 있다. 필터가 신호 전체를 지나가므로
- (b) 볼 수 없다. 한 번에 0.18초만 보므로
- (c) 필터 수를 늘리면 볼 수 있다
- (d) epoch를 늘리면 볼 수 있다

<details><summary>정답 보기</summary>

**(b)**. 필터가 신호 전체를 지나가더라도 한 번에 보는 폭은 0.18초입니다. 약 1.1초인 stride 두 개를 함께 비교하려면 층이나 pooling을 더해 receptive field를 넓혀야 합니다.

</details>

**4.** 학습된 첫 층 필터가 힘이 빠르게 늘어나는 모양을 닮았습니다. 쓸 수 있는 문장은?
- (a) CNN이 PD의 원인을 찾았다
- (b) 이 필터는 힘이 빠르게 늘어나는 구간에 크게 반응한다
- (c) PD 환자는 힘이 빠르게 늘어난다
- (d) 이 필터가 분류에 가장 중요하다

<details><summary>정답 보기</summary>

**(b)**. 필터 그림은 무엇에 반응하는지를 보여 줄 뿐, 그것이 분류에 얼마나 쓰였는지도 병과 어떤 관계인지도 알려 주지 않습니다.

</details>

**5.** 실제 데이터에서 검증 AUC가 0.65(0.43–0.85)였습니다. 평가 참가자의 성능도 바로 확인해 보면 안 될까요? (단답)

<details><summary>정답 보기</summary>

아직 안 됩니다. 평가 성능을 본 뒤 모델을 고치면 평가 참가자에게 맞춰 고르는 셈이 됩니다. 모델과 설정을 검증 참가자로 모두 정한 다음 한 번만 엽니다.

</details>

## 오늘의 산출물 체크리스트
- [ ] `notebooks/advanced/L/L3_cnn1d.ipynb`: 예시 1–3과 직접 해보기 실행.
- [ ] 손 합성곱과 `nn.Conv1d`의 값이 같고, `np.convolve`와 다른 이유를 한 문장으로 적었다.
- [ ] 첫 층의 파라미터 수(152)와 마지막 합성곱 층의 receptive field(3.68초)를 손으로 계산해 보았다.
- [ ] `figures/advanced/L/L3_filters.png`: 학습 전후 필터와, 과장하지 않은 설명 한 문장.
- [ ] (실제 데이터) 검증 성능만 확인했고 평가 참가자는 열지 않았다.

## 더 읽을거리
- PyTorch 문서: [Conv1d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv1d.html). 첫머리에 상호상관이라고 적혀 있습니다.
- Zeiler MD, Fergus R. (2014). Visualizing and Understanding Convolutional Networks. *ECCV 2014*, LNCS 818–833. [doi:10.1007/978-3-319-10590-1_53](https://doi.org/10.1007/978-3-319-10590-1_53). 필터를 그려 보는 방법과 occlusion의 출발점이 된 논문입니다.

---
[← 이전](day-L2.md) · [코스 지도](../../../README.md) · [다음 →](day-L4.md)
