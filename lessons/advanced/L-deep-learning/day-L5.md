# Day L5 — 캡스톤: 다른 연구의 참가자에게도 통하는가

> **주차:** 심화 파트 L — 보행 신호 딥러닝 · **예상 시간:** 90분 · **산출물:** `notebooks/advanced/L/L5_generalization.ipynb`, `reports/advanced/L/L5_report.md`
>
> **먼저 끝내 둘 레슨:** [Day L4](day-L4.md), [Day 31](../../week-5/day-31.md)(교란변수), [Day 33](../../week-5/day-33.md)(GroupKFold), [심화 I — Day I13](../I-gait/day-I13.md)(속도라는 함정)
>
> **이 파트의 원칙:** ① 분할이 항상 먼저, 한 사람은 한쪽에만 ② 정규화 값은 학습 참가자에서만 ③ 성능은 참가자 단위로, 신뢰구간·기준 모델과 함께 ④ "딥러닝이 더 낫다"를 전제하지 않는다 ⑤ 가상 데이터의 성능은 실제 성능이 아니다 ⑥ 개인 진단 도구가 아니다

## 오늘의 목표
- 참가자 단위 교차검증과 연구 하나 빼기(leave-one-study-out)가 각각 어떤 질문에 답하는지 설명할 수 있다.
- 속도만 쓴 기준 모델과 CNN을 나란히 놓고, CNN이 속도를 넘어서는 것을 배웠는지 따질 수 있다.
- 결과가 나쁘게 나와도 그대로 담은 보고서를 쓰고, occlusion 그림의 한계를 말할 수 있다.

## 🎬 영상으로 먼저 보기

- [Lecture 5: Class Imbalance, Outliers, and Distribution Shift — Introduction to Data-Centric AI](https://www.youtube.com/watch?v=xnSFpswWm_k) (65분 57초)
- **무엇에 주목할까:** 길어서 다 볼 필요는 없습니다. **distribution shift**를 다루는 부분만 골라 보세요. 학습한 자료와 실제로 쓸 자료의 성격이 다를 때 성능이 떨어지는 이야기입니다. 오늘은 "연구가 바뀌는 것"이 그 이동에 해당합니다.

## 개념 설명

### 참가자 단위로 나눴는데도 부족한 이유

지금까지는 **참가자 단위 분할**을 지켰습니다. 이것은 "같은 연구에서 새로 온 사람에게 통하는가"에 답합니다. 그런데 연구가 바뀌면 센서를 다루는 방식, 걷는 장소, 참가자를 모은 기준이 함께 바뀝니다. 한 실험실의 조건에서만 재현되는 결과와, 다른 실험실에서도 재현되는 결과의 차이와 같습니다.

**연구 하나 빼기(leave-one-study-out)** 는 연구 하나를 통째로 빼 두고 나머지 연구로 학습한 뒤, 빼 둔 연구에서 평가합니다. "이 모델이 본 적 없는 연구의 사람에게도 통하는가"라는 더 어려운 질문입니다. gaitpdb는 세 연구(Ga, Ju, Si)의 자료를 합친 것이므로 세 번 되풀이할 수 있습니다. 다만 세 연구 모두 같은 연구실에서 모은 자료이고 연구가 셋뿐이라, 이것을 통과해도 "어디서나 통한다"는 뜻은 아닙니다.

### 지름길: 병이 아니라 속도를 배웠다면

PD군은 대체로 천천히 걷습니다. 그리고 천천히 걸으면 **누구나** stride time이 길어지고 힘의 봉우리가 밋밋해집니다([Day I13](../I-gait/day-I13.md)). 그러면 신호를 받은 CNN은 PD에만 있는 특징을 찾지 않고도 "느린 걸음"만 알아보면 두 군을 어느 정도 구분할 수 있습니다. 모델은 가장 쉬운 단서를 씁니다. 이것이 **지름길 학습(shortcut learning)** 입니다.

지름길 후보는 속도만이 아닙니다. 군마다 나이가 다르면 나이가, 연구마다 PD의 비율이 다르면 **어느 연구인지**가 단서가 됩니다. 그래서 확인할 것이 두 가지입니다.

1. **속도만 쓴 모델과 비교합니다.** CNN이 이것을 넘지 못하면, 신호에서 속도 이상의 것을 배웠다고 말할 근거가 없습니다.
2. **같은 군 안에서도** CNN의 확률이 속도를 따라 움직이는지 봅니다. 대조군끼리만 봐도 느린 사람의 확률이 높다면 속도를 보고 있을 가능성이 큽니다.

조심할 점이 있습니다. 느린 걸음은 PD의 운동 증상이 드러난 결과이기도 합니다. 속도를 단순한 방해물로만 볼 수는 없습니다. 말하려는 것은 "속도는 가짜다"가 아니라 **"속도만으로 되는 일이라면 CNN이 필요했다고 말할 수 없다"** 입니다.

### Occlusion: 가려 보고 반응을 재기

모델이 신호의 어디를 보는지 궁금할 때 쓰는 간단한 방법이 **occlusion(가리기)** 입니다. 신호의 한 부분을 평균값으로 덮고 확률이 얼마나 변하는지 잽니다. 많이 변하면 그 부분이 예측에 쓰였다고 봅니다. 뇌의 한 부위가 손상되었을 때 어떤 기능이 떨어지는지 보는 병변 연구와 논리가 닮았고, 한계도 닮았습니다. 어떤 부위가 필요했다는 것과 그 부위가 무슨 일을 하는지는 다른 이야기입니다.

한계를 정리하면 이렇습니다. ① 평균값으로 덮인 신호는 실제로 있을 수 없는 걸음이라, 모델이 낯선 입력에 놀란 것일 수 있습니다. ② 변동처럼 구간 전체에 퍼져 있는 특징은 한 곳을 가려서는 잘 드러나지 않습니다. ③ 가리는 폭과 구간을 바꾸면 그림이 달라집니다. ④ **모델이** 무엇에 반응하는지를 보여 줄 뿐, 병의 기전을 보여 주지 않습니다.

## 예시로 이해하기

### 예시 1 — 군이 아니라 속도만 신호에 넣은 가상 자료

세 연구 A, B, C의 **가상** 참가자 90명입니다. `make_walk`를 자세히 보세요. 신호의 모양은 **속도로만** 정해지고 군(PD/대조군)은 함수에 들어가지도 않습니다. A와 B에서는 PD군이 느리고, C에서는 두 군의 속도를 같게 맞췄습니다.

```python
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FS = 50                                                 # 이 파트에서 쓰는 표본화 주파수(Hz)

def make_walk(rng, speed, seconds=40):
    """가상 보행 한 기록. 신호의 모양은 보행 속도로만 정해지고, 군(PD/대조군)은 전혀 들어가지 않는다."""
    t = np.arange(0, seconds, 1 / FS)
    weight = rng.normal(700, 100)
    stride = 1.10 - 0.35 * (speed - 1.2) + rng.normal(0, 0.04)    # 느리면 stride time이 길다(가정)
    hump = 0.28 + 0.35 * (speed - 1.2) + rng.normal(0, 0.03)      # 느리면 봉우리가 밋밋하다(가정)
    ic = np.cumsum(rng.normal(stride, 0.025 * stride, int(seconds / 0.6)))
    phase = np.interp(t, ic - ic[0], np.arange(len(ic)))
    feet = []
    for shift in (0.0, 0.5):
        u = ((phase + shift) % 1) / 0.62
        force = np.where(u < 1, np.sin(np.pi * u) + hump * np.sin(3 * np.pi * u), 0)
        feet.append(weight * force.clip(0) + rng.normal(0, 5, len(t)))
    return np.array(feet, dtype="float32")

def windows(walks, win=250):
    """(참가자, 발, 시간) → 체중 정규화 → (참가자, window, 발, 250)"""
    walks = walks / walks.sum(1, keepdims=True).mean(2, keepdims=True)
    return walks.reshape(len(walks), 2, -1, win).transpose(0, 2, 1, 3).astype("float32")

def make_cnn(dropout=0.3):                                  # Day L3의 모델
    return nn.Sequential(
        nn.Conv1d(2, 8, kernel_size=9, padding=4), nn.ReLU(), nn.MaxPool1d(4),
        nn.Conv1d(8, 16, kernel_size=9, padding=4), nn.ReLU(), nn.MaxPool1d(4),
        nn.Conv1d(16, 16, kernel_size=9, padding=4), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
        nn.Flatten(), nn.Dropout(dropout), nn.Linear(16, 1))

def person_prob(model, X_people):
    """(참가자, window, 발, 시간) → 참가자마다 window 확률의 평균"""
    model.eval()                                             # dropout 끄기
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(X_people.reshape(-1, 2, 250)))[:, 0]).numpy()
    return p.reshape(len(X_people), -1).mean(1)

def fit_cnn(Xtr, ytr, Xva, yva, seed, dropout=0.3, weight_decay=1e-3, max_epochs=40, patience=8):
    """검증 손실이 patience번 연속 나아지지 않으면 멈추고, 가장 좋았던 가중치로 되돌린다."""
    to_t = lambda X, y: (torch.tensor(X.reshape(-1, 2, 250)), torch.tensor(np.repeat(y, X.shape[1]), dtype=torch.float32))
    (xt, yt), (xv, yv) = to_t(Xtr, ytr), to_t(Xva, yva)
    torch.manual_seed(seed)                                  # 초기 가중치, dropout, 섞는 순서를 정한다
    model, loss_fn = make_cnn(dropout), nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=weight_decay)
    best, best_state, wait, history = np.inf, None, 0, []
    for epoch in range(max_epochs):
        model.train()
        for b in torch.randperm(len(xt)).split(32):
            loss = loss_fn(model(xt[b])[:, 0], yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            tr_loss, va_loss = loss_fn(model(xt)[:, 0], yt).item(), loss_fn(model(xv)[:, 0], yv).item()
        history.append((tr_loss, va_loss))
        if va_loss < best:
            best, best_state, wait = va_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait == patience:
                break
    model.load_state_dict(best_state)
    return model, np.array(history)

def standardize(X, train):
    """발마다 평균 0, 표준편차 1. 값은 학습 참가자에서만 구한다."""
    m, s = X[train].mean(axis=(0, 1, 3), keepdims=True)[0], X[train].std(axis=(0, 1, 3), keepdims=True)[0]
    return (X - m) / s

def auc_ci(y, p, B=2000, seed=0):
    """참가자를 군 안에서 복원추출한 ROC-AUC와 bootstrap 95% CI. 한 값 = 한 참가자."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boots = []
    for _ in range(B):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        boots.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), *np.percentile(boots, [2.5, 97.5])

rng = np.random.default_rng(5)
rows = [{"participant_id": f"{study}{i:02d}", "study": study, "is_pd": i % 2,
         "speed": rng.normal(slow if i % 2 else fast, 0.12)}
        for study, fast, slow in [("A", 1.28, 1.02), ("B", 1.28, 1.02), ("C", 1.15, 1.15)]     # C는 두 군의 속도를 맞춘 연구
        for i in range(30)]
people = pd.DataFrame(rows)
X = windows(np.stack([make_walk(rng, v) for v in people["speed"]]))
print(people.pivot_table(index="study", columns="is_pd", values="speed", aggfunc=["size", "mean"]).round(2))
print("X:", X.shape)
```

실행 결과:

```text
      size      mean
is_pd    0   1     0     1
study
A       15  15  1.25  1.00
B       15  15  1.28  0.97
C       15  15  1.15  1.10
X: (90, 8, 2, 250)
```

뽑힌 참가자가 군마다 15명뿐이라 C에서도 평균 속도가 1.15와 1.10으로 우연히 조금 벌어졌습니다.

### 예시 2 — 두 가지 검증과 속도만 쓴 모델

CNN과 속도만 쓴 로지스틱 회귀를 두 방식으로 평가합니다. 같은 참가자들의 예측을 연구마다 나눠 비교하므로 두 방식의 숫자를 나란히 볼 수 있습니다. CNN을 18번 학습시켜 CPU에서 2분쯤 걸립니다.

```python
def folds_cv(people, k=3):
    """참가자 단위 k-fold. 연구와 군의 비율을 맞춘다(한 행 = 한 참가자)."""
    strata = people["study"] + people["is_pd"].astype(str)
    return [(f"fold {i}", tr, te) for i, (tr, te) in
            enumerate(StratifiedKFold(k, shuffle=True, random_state=0).split(people, strata))]

def folds_study(people):
    """연구 하나를 통째로 빼기(leave-one-study-out)"""
    s = people["study"].to_numpy()
    return [(name, np.flatnonzero(s != name), np.flatnonzero(s == name)) for name in np.unique(s)]

def predict_all(people, X, tables, folds, seeds=(0, 1, 2)):
    """모든 참가자에게 '그 사람을 학습에 쓰지 않은 모델'의 확률을 하나씩 준다."""
    y = people["is_pd"].to_numpy()
    out = pd.DataFrame(index=people.index, columns=list(tables) + ["CNN"], dtype=float)
    for name, rest, test in folds:
        strata = people["study"] + people["is_pd"].astype(str)
        train, val = train_test_split(rest, test_size=0.25, stratify=strata.iloc[rest], random_state=0)
        ids = people["participant_id"].to_numpy()
        assert not (set(ids[train]) & set(ids[test]) or set(ids[val]) & set(ids[test]) or set(ids[train]) & set(ids[val]))
        for model, T in tables.items():                               # 표 변수 모델: 정규화도 학습 참가자에서만
            lr = make_pipeline(StandardScaler(), LogisticRegression()).fit(T[train], y[train])
            out.loc[test, model] = lr.predict_proba(T[test])[:, 1]
        Z = standardize(X, train)
        out.loc[test, "CNN"] = np.mean([person_prob(fit_cnn(Z[train], y[train], Z[val], y[val], seed=s)[0], Z[test])
                                        for s in seeds], axis=0)      # seed 세 개의 평균
    return out

def by_study(people, preds):
    """같은 참가자들을 두 방식으로 예측한 결과를 연구마다 나란히 놓는다."""
    y, rows = people["is_pd"].to_numpy(), []
    for study in np.unique(people["study"]):
        m = (people["study"] == study).to_numpy()
        for scheme, P in preds.items():
            row = {"평가 연구": study, "방식": scheme, "대조/PD": f"{(y[m] == 0).sum()}/{(y[m] == 1).sum()}"}
            for model in P.columns:
                row[model] = "{:.2f} [{:.2f}, {:.2f}]".format(*auc_ci(y[m], P.loc[m, model].to_numpy()))
            rows.append(row)
    return pd.DataFrame(rows)

tables = {"속도만": people[["speed"]].to_numpy()}
preds = {"참가자 3-fold": predict_all(people, X, tables, folds_cv(people)),
         "연구 빼기": predict_all(people, X, tables, folds_study(people))}
pooled = {m: "{:.2f} [{:.2f}, {:.2f}]".format(*auc_ci(people["is_pd"].to_numpy(), preds["참가자 3-fold"][m].to_numpy())) for m in ["속도만", "CNN"]}
print("세 연구를 합쳐서 본 참가자 3-fold:", pooled)
print(by_study(people, preds).to_string(index=False))
print("모든 칸의 기준값(다수 군만 찍기): AUC 0.50")
```

실행 결과:

```text
세 연구를 합쳐서 본 참가자 3-fold: {'속도만': '0.87 [0.79, 0.94]', 'CNN': '0.85 [0.77, 0.93]'}
평가 연구         방식 대조/PD               속도만               CNN
    A 참가자 3-fold 15/15 0.92 [0.80, 1.00] 0.97 [0.91, 1.00]
    A      연구 빼기 15/15 0.93 [0.83, 1.00] 0.96 [0.87, 1.00]
    B 참가자 3-fold 15/15 0.98 [0.93, 1.00] 0.92 [0.80, 1.00]
    B      연구 빼기 15/15 0.98 [0.93, 1.00] 0.95 [0.85, 1.00]
    C 참가자 3-fold 15/15 0.63 [0.40, 0.83] 0.65 [0.44, 0.84]
    C      연구 빼기 15/15 0.65 [0.43, 0.84] 0.67 [0.46, 0.84]
모든 칸의 기준값(다수 군만 찍기): AUC 0.50
```

첫 줄만 보고 "CNN이 AUC 0.85로 PD를 구분했다"고 쓰기 쉽습니다. 하지만 이 신호에는 군의 정보가 **전혀 없습니다**. CNN이 쓸 수 있는 것은 속도의 흔적뿐이었고, 실제로 속도 하나만 쓴 모델도 0.87입니다. 속도를 맞춘 연구 C만 떼어 보면 CNN은 0.65 안팎으로 떨어지고 신뢰구간이 0.50을 포함합니다.

또 하나 눈여겨볼 점은 **연구 하나 빼기에서도 A와 B의 점수가 떨어지지 않는다**는 것입니다. "느리면 PD군"이라는 지름길이 A와 B에서 똑같이 통하기 때문입니다. 다른 연구에서 통했다고 해서 병의 특징을 배웠다는 증거가 되지는 않습니다. 교란이 연구마다 똑같이 들어 있으면 이 검증도 통과합니다.

### 예시 3 — 같은 군 안에서도 속도를 따라가는가

```python
def speed_check(people, p):
    """군 안에서도 CNN 점수가 속도를 따라가는가(Spearman 상관)"""
    for g, name in [(0, "대조군"), (1, "PD군")]:
        m = (people["is_pd"] == g).to_numpy() & people["speed"].notna().to_numpy()
        print(f"{name} {m.sum()}명: CNN 확률과 속도의 순위 상관 {p[m].corr(people.loc[m, 'speed'], method='spearman'):+.2f}")

speed_check(people, preds["참가자 3-fold"]["CNN"])
```

실행 결과:

```text
대조군 45명: CNN 확률과 속도의 순위 상관 -0.86
PD군 45명: CNN 확률과 속도의 순위 상관 -0.62
```

대조군끼리만 봐도 느린 사람일수록 CNN이 PD군 확률을 높게 줍니다(순위 상관 −0.86). 속도를 보고 있다는 뚜렷한 흔적입니다.

## 직접 해보기

1. `notebooks/advanced/L/L5_generalization.ipynb`를 만들고 예시 1–3을 실행합니다.
2. occlusion 그림을 그립니다. 연구 A를 빼고 학습한 모델에, A의 가상 PD군 참가자 한 명의 구간 세 개를 넣습니다.

```python
import os
import matplotlib.pyplot as plt

y = people["is_pd"].to_numpy()
name, rest, test = folds_study(people)[0]                            # 연구 A를 뺀 fold
train, val = train_test_split(rest, test_size=0.25, stratify=(people["study"] + people["is_pd"].astype(str)).iloc[rest], random_state=0)
Z = standardize(X, train)
model, _ = fit_cnn(Z[train], y[train], Z[val], y[val], seed=0)

def occlusion(model, window, width=20):
    """0.4초(20표본)씩 가렸을 때 PD군 확률이 얼마나 바뀌는지. 가린 곳은 학습 평균(=0)으로 채운다."""
    masked = [window.copy() for _ in range(0, window.shape[1] - width + 1, 5)]
    for i, w in enumerate(masked):
        w[:, i * 5:i * 5 + width] = 0
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(np.stack([window] + masked)))[:, 0]).numpy()
    return p[0], p[1:] - p[0]

person = test[y[test] == 1][0]                                       # 빼 둔 연구의 첫 PD군(가상) 참가자
os.makedirs("figures/advanced/L", exist_ok=True)
fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
for k in range(3):                                                   # 같은 사람의 window 세 개
    base, change = occlusion(model, Z[person, k])
    center = (np.arange(len(change)) * 5 + 10) / FS
    axes[1].plot(center, change, label=f"window {k}")
    print(f"window {k}: 원래 확률 {base:.2f}, 가장 크게 바뀐 때 {center[np.abs(change).argmax()]:.1f}초 (변화 {change[np.abs(change).argmax()]:+.2f})")
axes[0].plot(np.arange(250) / FS, X[person, 0, 0], label="left"); axes[0].plot(np.arange(250) / FS, X[person, 0, 1], label="right")
axes[0].set(ylabel="force / body weight", title="Synthetic walk, window 0"); axes[0].legend()
axes[1].axhline(0, color="0.6", lw=0.8); axes[1].set(xlabel="time (s)", ylabel="change in probability"); axes[1].legend()
fig.savefig("figures/advanced/L/L5_occlusion.png", dpi=150, bbox_inches="tight")
```

실행 결과:

```text
window 0: 원래 확률 0.71, 가장 크게 바뀐 때 3.9초 (변화 -0.06)
window 1: 원래 확률 0.71, 가장 크게 바뀐 때 1.3초 (변화 -0.07)
window 2: 원래 확률 0.71, 가장 크게 바뀐 때 1.0초 (변화 -0.07)
```

   원래 확률 0.71이 가장 크게 바뀌어도 0.07 정도입니다. 가장 크게 바뀐 시각도 구간마다 3.9초, 1.3초, 1.0초로 다릅니다. 한 구간의 그림만 보고 "모델이 3.9초의 이 동작에 주목했다"고 쓰면 다른 구간에서 바로 틀립니다. 쓸 수 있는 문장은 "어느 한 순간을 가려도 예측이 크게 바뀌지 않았다" 정도입니다. 이 모델이 쓰는 단서(속도)가 구간 전체에 퍼져 있다는 사실과 어긋나지 않습니다.

⚠️ **흔한 오류 1 — 연구를 뺀다면서 정규화는 전체에서 하기.** 표준화의 평균에 빼 둔 연구가 들어가면 누수입니다. fold마다 학습 참가자에서 새로 구합니다. `predict_all`에서 `standardize`가 fold 안에 있는 이유입니다.

⚠️ **흔한 오류 2 — 연구마다 다른 PD 비율을 잊고 합친 AUC만 보고하기.** 합친 숫자에는 연구 사이의 차이가 섞입니다. 연구마다 따로 적습니다.

### 실제 데이터로 해보기: 세 연구를 하나씩 빼기

> **데이터:** Hausdorff JM. *Gait in Parkinson's Disease* (v1.0.0). PhysioNet; 2008. [doi:10.13026/C24H3N](https://doi.org/10.13026/C24H3N), ODC-By 1.0. 연구 구분: Ga = Yogev 외 2005, Ju = Hausdorff 외 2007, Si = Frenkel-Toledo 외 2005. [Day L2](day-L2.md)에서 만든 `splits.csv`와 `gait_windows.npz`, 그리고 `demographics.txt`를 씁니다.

L4의 CNN을 설정 그대로 씁니다. 비교 상대는 셋입니다. 속도만, 나이만, 그리고 L4의 보행 변수 5개입니다. 속도 기록이 없는 한 명(Ga 연구, PD군)은 모든 모델에서 똑같이 빼서 159명을 분석합니다. 2분쯤 걸립니다.

```python
def gait_features(X_people):
    """(참가자, window, 발, 시간) → 참가자마다 보행 변수 5개. 체중 정규화된 힘을 넣는다."""
    rows = []
    for person in X_people:
        walk = person.transpose(1, 0, 2).reshape(2, -1)      # window를 다시 이어 붙인다(겹침 없이 잘랐으므로)
        times, duty, dip = [], [], []
        for foot in walk:
            on = foot > 0.05                                 # 체중의 5%를 넘으면 접지
            ic = np.flatnonzero(~on[:-1] & on[1:]) + 1       # 접지 시작
            t = np.diff(ic) / FS
            ok = (t > 0.6) & (t < 2.0)                       # 너무 짧거나 긴 stride는 버린다(미리 정한 규칙)
            times.append(t[ok])
            duty.append(np.mean([on[a:b].mean() for a, b in zip(ic[:-1], ic[1:])]))
            dip.append(np.percentile(foot[on], 95) / foot[on].mean())        # 봉우리의 뾰족한 정도
        t = np.concatenate(times)
        rows.append({"stride_time": t.mean(), "stride_cv": 100 * np.mean([a.std() / a.mean() for a in times]),
                     "stance_pct": 100 * np.mean(duty), "stance_asym": 100 * abs(duty[0] - duty[1]), "peak_ratio": np.mean(dip)})
    return pd.DataFrame(rows)

people = pd.read_csv("data/gaitpdb/splits.csv").drop(columns="split")         # 오늘은 새로 나누므로 split 열은 쓰지 않는다
Xr = np.load("data/gaitpdb/gait_windows.npz")["X"]
demo = pd.read_csv("data/gaitpdb/demographics.txt", sep="\t", usecols=["ID", "Age", "Speed_01"]).dropna(subset=["ID"])
people = people.merge(demo, left_on="participant_id", right_on="ID", how="left", validate="one_to_one").rename(columns={"Speed_01": "speed", "Age": "age"})
print(people.groupby(["study", "is_pd"]).agg(n=("speed", "size"), 속도=("speed", "mean"), 나이=("age", "mean"), 속도_결측=("speed", lambda v: v.isna().sum())).round(2))

has_speed = people["speed"].notna().to_numpy()                                # 속도가 없는 한 명은 모든 모델에서 뺀다
people, Xr = people[has_speed].reset_index(drop=True), Xr[has_speed]
tables = {"속도만": people[["speed"]].to_numpy(), "나이만": people[["age"]].to_numpy(),
          "보행 변수 5개": gait_features(Xr).to_numpy()}
preds_r = {"참가자 3-fold": predict_all(people, Xr, tables, folds_cv(people)),
           "연구 빼기": predict_all(people, Xr, tables, folds_study(people))}
result = by_study(people, preds_r)
print(result.to_string(index=False))
speed_check(people, preds_r["연구 빼기"]["CNN"])
```

실행 결과(gaitpdb v1.0.0):

```text
              n    속도     나이  속도_결측
study is_pd
Ga    0      18  1.23  71.56      0
      1      28  0.98  70.93      1
Ju    0      24  1.23  64.88      0
      1      28  1.00  66.86      0
Si    0      27  1.25  57.59      0
      1      35  1.11  61.57      0
평가 연구         방식 대조/PD               속도만               나이만          보행 변수 5개               CNN
   Ga 참가자 3-fold 18/27 0.78 [0.63, 0.90] 0.49 [0.32, 0.67] 0.81 [0.67, 0.92] 0.57 [0.39, 0.74]
   Ga      연구 빼기 18/27 0.78 [0.64, 0.90] 0.51 [0.33, 0.69] 0.80 [0.67, 0.91] 0.49 [0.31, 0.68]
   Ju 참가자 3-fold 24/28 0.81 [0.69, 0.92] 0.57 [0.41, 0.72] 0.74 [0.60, 0.87] 0.57 [0.41, 0.72]
   Ju      연구 빼기 24/28 0.82 [0.69, 0.92] 0.58 [0.43, 0.74] 0.69 [0.53, 0.83] 0.53 [0.36, 0.68]
   Si 참가자 3-fold 27/35 0.72 [0.58, 0.84] 0.63 [0.48, 0.76] 0.72 [0.59, 0.84] 0.58 [0.42, 0.72]
   Si      연구 빼기 27/35 0.72 [0.59, 0.84] 0.64 [0.50, 0.78] 0.76 [0.63, 0.87] 0.61 [0.46, 0.74]
대조군 69명: CNN 확률과 속도의 순위 상관 -0.55
PD군 90명: CNN 확률과 속도의 순위 상관 -0.52
```

모든 칸의 기준값(다수 군만 찍기)은 AUC 0.50입니다. 같은 참가자에서 CNN과 다른 모델의 차이도 구합니다.

```python
def paired_diff(people, P, a="CNN", b="속도만", B=2000):
    """연구를 뺀 예측에서 두 모델의 AUC 차이. 연구 안에서 같은 참가자를 함께 다시 뽑는다."""
    y, rng = people["is_pd"].to_numpy(), np.random.default_rng(0)
    for study in np.unique(people["study"]):
        m = (people["study"] == study).to_numpy()
        yy, pa, pb = y[m], P.loc[m, a].to_numpy(), P.loc[m, b].to_numpy()
        pos, neg = np.flatnonzero(yy == 1), np.flatnonzero(yy == 0)
        d = []
        for _ in range(B):
            i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
            d.append(roc_auc_score(yy[i], pa[i]) - roc_auc_score(yy[i], pb[i]))
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"{study}: {a} − {b} = {roc_auc_score(yy, pa) - roc_auc_score(yy, pb):+.2f} [{lo:+.2f}, {hi:+.2f}]")

paired_diff(people, preds_r["연구 빼기"], "CNN", "속도만")
paired_diff(people, preds_r["연구 빼기"], "CNN", "보행 변수 5개")
```

실행 결과:

```text
Ga: CNN − 속도만 = -0.29 [-0.48, -0.11]
Ju: CNN − 속도만 = -0.29 [-0.42, -0.17]
Si: CNN − 속도만 = -0.12 [-0.24, +0.00]
Ga: CNN − 보행 변수 5개 = -0.30 [-0.51, -0.12]
Ju: CNN − 보행 변수 5개 = -0.17 [-0.32, -0.02]
Si: CNN − 보행 변수 5개 = -0.15 [-0.30, +0.01]
```

**나온 그대로 읽으면 이렇습니다.**

- **CNN은 빼 둔 연구에서 두 군을 구분하지 못했습니다.** AUC가 Ga 0.49, Ju 0.53, Si 0.61이고 신뢰구간이 모두 0.50을 포함합니다.
- **속도 하나만 쓴 모델이 더 높았습니다.** 0.78, 0.82, 0.72입니다. CNN과의 차이는 Ga와 Ju에서 신뢰구간이 0 아래에 있고, Si에서는 0에 걸칩니다.
- 보행 변수 5개를 쓴 모델도 0.69–0.80으로 CNN보다 높았습니다. 속도만 쓴 모델보다 뚜렷이 낫지는 않습니다.
- **연구를 뺐다고 CNN이 크게 떨어진 것은 아닙니다.** 참가자 3-fold에서도 0.57–0.58로 이미 낮았습니다. "다른 연구라서 실패했다"가 아니라 "이 자료와 이 설정에서는 처음부터 잘 배우지 못했다"가 맞는 말입니다.
- CNN의 확률은 두 군 안에서 모두 속도와 음의 상관(대조군 −0.55, PD군 −0.52)을 보였습니다. 조금 배운 것도 상당 부분 속도와 겹칩니다.

L4에서는 CNN의 AUC가 0.71이었는데 여기서는 0.6에도 못 미치거나 겨우 넘습니다. 이상한 일이 아닙니다. L4의 0.71은 평가 참가자 32명에서 나온 값이고 신뢰구간이 0.50–0.90이었습니다. 어떤 32명이 뽑혔는지에 따라 크게 달라질 수 있는 숫자였던 것입니다. 오늘은 159명 모두가 한 번씩 평가되었습니다. 한편 오늘 쓴 참가자에는 L4의 평가 참가자도 들어 있으므로, 이 결과를 L4와 **독립된 확인**이라고 부르지는 않습니다.

속도만 쓴 모델이 이겼다고 해서 속도로 PD를 진단할 수 있다는 뜻도 아닙니다. 느리게 걷는 이유는 아주 많고, 이 자료에는 PD군과 대조군만 있습니다.

### 보고서 쓰기

마지막으로 표를 담은 보고서 뼈대를 저장합니다.

```python
def to_md(table):
    head = "| " + " | ".join(table.columns) + " |\n|" + "---|" * len(table.columns)
    return head + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in table.to_numpy())

os.makedirs("reports/advanced/L", exist_ok=True)
report = f"""# L5 보고서: 다른 연구의 참가자에게도 통하는가

## 1. 데이터
- Gait in Parkinson's Disease v1.0.0 (PhysioNet, doi:10.13026/C24H3N, ODC-By 1.0), 평소 걷기(_01) 앞 40초
- 분석한 참가자 {len(people)}명 (PD {people['is_pd'].sum()}명, 대조군 {(people['is_pd'] == 0).sum()}명)
- 제외: JuCo26·JuPt01(같은 파일, 다른 군), GaPt18(GaPt17_02와 같은 파일), SiCo03·SiCo16(다른 연구의 참가자와 인적 사항이 같음), 속도 결측 1명

## 2. 방법
- 참가자 단위 3-fold와 연구 하나 빼기. 정규화와 early stopping은 학습·검증 참가자에서만
- CNN은 seed 3개의 평균 확률. 값은 참가자 단위 ROC-AUC [bootstrap 95% CI]. 다수 군만 찍기의 AUC는 0.50

## 3. 결과
{to_md(result)}

## 4. 해석과 한계
- (여기에 직접 쓴다: 어느 연구에서 떨어졌나, 속도만 쓴 모델보다 나은가)
- 이 결과는 개인을 진단하는 도구가 아니다. 연구용으로 모집된 두 군을 이 데이터 안에서 비교한 것이다
"""
with open("reports/advanced/L/L5_report.md", "w", encoding="utf-8") as f:
    f.write(report)
print(report[:220], "...")
```

실행 결과(앞부분만 출력):

```text
# L5 보고서: 다른 연구의 참가자에게도 통하는가

## 1. 데이터
- Gait in Parkinson's Disease v1.0.0 (PhysioNet, doi:10.13026/C24H3N, ODC-By 1.0), 평소 걷기(_01) 앞 40초
- 분석한 참가자 159명 (PD 90명, 대조군 69명)
- 제외: JuCo26·JuPt01(같은 파일, 다른 군), GaPt18(GaPt17 ...
```

파일을 열어 "4. 해석과 한계"를 **직접** 씁니다. 네 문장이면 됩니다.

1. 주된 결과: 어느 연구에서 어떤 모델이 얼마였는가(95% CI와 기준값 포함).
2. CNN이 속도만 쓴 모델보다 나았는가. 아니라면 아니라고 씁니다.
3. 남는 다른 설명: 속도, 나이, 연구 조건, 표본 크기 가운데 확인하지 못한 것.
4. 이 결과로 말할 수 없는 것: 개인의 진단, 다른 병과의 구분, 다른 병원에서의 성능.

## 퀴즈

**1.** 연구 하나 빼기가 참가자 단위 교차검증보다 더 묻는 것은?
- (a) 구간 길이가 적당한가
- (b) 학습 때 본 적 없는 연구의 사람에게도 통하는가
- (c) 학습률이 적당한가
- (d) 군의 비율이 같은가

<details><summary>정답 보기</summary>

**(b)**. 연구가 바뀌면 측정 조건과 모집 기준이 함께 바뀝니다. 참가자 단위 교차검증은 같은 연구 안의 새 사람에 대한 질문입니다.

</details>

**2.** CNN의 AUC가 0.85, 속도만 쓴 모델이 0.87입니다. 쓸 수 있는 문장은?
- (a) CNN이 PD의 고유한 보행 특징을 찾았다
- (b) CNN이 속도 이상의 것을 배웠다는 근거가 없다
- (c) 속도가 PD의 원인이다
- (d) CNN에 층을 더 쌓아야 한다

<details><summary>정답 보기</summary>

**(b)**. 예시 2에서는 신호에 군의 정보가 아예 없었는데도 CNN이 0.85를 냈습니다. 속도의 흔적만으로 충분했기 때문입니다.

</details>

**3.** 모델이 연구 하나 빼기를 통과했습니다. 지름길을 쓰지 않았다고 말할 수 있습니까? (단답)

<details><summary>정답 보기</summary>

말할 수 없습니다. 모든 연구에서 PD군이 느리게 걸었다면 "느리면 PD군"이라는 지름길이 어느 연구에서나 통합니다. 속도만 쓴 모델과 비교하고, 같은 군 안에서 속도와의 상관도 확인해야 합니다.

</details>

**4.** occlusion 그림에서 2.1초를 가렸을 때 확률이 가장 크게 떨어졌습니다. 알맞은 해석은?
- (a) 2.1초의 동작이 PD의 병리를 반영한다
- (b) 이 모델의 예측이 이 구간에서는 그 부분의 값에 기댄다. 다른 구간에서도 그런지 확인해야 한다
- (c) 2.1초만 남기고 나머지는 지워도 된다
- (d) 모델이 올바르게 배웠다

<details><summary>정답 보기</summary>

**(b)**. 가린 신호는 실제로 없는 모양이고, 가리는 폭과 구간에 따라 그림이 달라집니다. 모델에 관한 관찰이지 병에 관한 관찰이 아닙니다.

</details>

**5.** 빼 둔 연구에서 CNN의 AUC가 0.49였습니다. 보고서에서 이 결과를 빼면 왜 안 됩니까? (단답)

<details><summary>정답 보기</summary>

잘 나온 연구만 남기면 읽는 사람이 모델의 실력을 실제보다 높게 믿게 됩니다. 분석하기 전에 세 번 되풀이하기로 정했으므로 세 결과를 모두 적습니다. 통하지 않았다는 결과도 다음 연구를 설계하는 데 필요한 정보입니다.

</details>

## 오늘의 산출물 체크리스트
- [ ] `notebooks/advanced/L/L5_generalization.ipynb`: 예시 1–3과 직접 해보기 실행.
- [ ] 속도만 쓴 모델과 CNN을 같은 참가자에서 비교한 표(신뢰구간과 기준값 포함).
- [ ] `figures/advanced/L/L5_occlusion.png`: 구간 세 개의 그림과, 병의 기전으로 읽지 않은 설명.
- [ ] `reports/advanced/L/L5_report.md`: 세 연구의 결과를 모두 담았고 "4. 해석과 한계"를 직접 썼다.
- [ ] 보고서에 "개인 진단 도구가 아니다"와 "이 자료에서 확인하지 못한 것"이 들어 있다.

## 더 읽을거리
- Geirhos R, et al. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence* 2, 665–673. [doi:10.1038/s42256-020-00257-z](https://doi.org/10.1038/s42256-020-00257-z)
- Frenkel-Toledo S, et al. (2005). Effect of gait speed on gait rhythmicity in Parkinson's disease: variability of stride time and swing time respond differently. *J NeuroEng Rehabil* 2:23. [doi:10.1186/1743-0003-2-23](https://doi.org/10.1186/1743-0003-2-23)
- gaitpdb의 원 연구: Yogev G, et al. (2005) *Eur J Neurosci* 22:1248–1256, [doi:10.1111/j.1460-9568.2005.04298.x](https://doi.org/10.1111/j.1460-9568.2005.04298.x) / Hausdorff JM, et al. (2007) *Eur J Neurosci* 26:2369–2375, [doi:10.1111/j.1460-9568.2007.05810.x](https://doi.org/10.1111/j.1460-9568.2007.05810.x) / Frenkel-Toledo S, et al. (2005) *Mov Disord* 20:1109–1114, [doi:10.1002/mds.20507](https://doi.org/10.1002/mds.20507)

---
[← 이전](day-L4.md) · [코스 지도](../../../README.md)
