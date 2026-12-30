# Day L4 — 과적합과 공정한 비교: CNN이 정말 나은가

> **주차:** 심화 파트 L — 보행 신호 딥러닝 · **예상 시간:** 75–90분 · **산출물:** `notebooks/advanced/L/L4_fair_comparison.ipynb`, `reports/advanced/L/L4_comparison_synthetic.csv`(모델 비교표)
>
> **먼저 끝내 둘 레슨:** [Day L3](day-L3.md), [Day 32](../../week-5/day-32.md)(기준 모델), [Day 33](../../week-5/day-33.md)(누수), [Day 34](../../week-5/day-34.md)(ROC-AUC, 민감도, 특이도), [심화 I — Day I13](../I-gait/day-I13.md)(보행 변수)
>
> **이 파트의 원칙:** ① 분할이 항상 먼저, 한 사람은 한쪽에만 ② 정규화 값은 학습 참가자에서만 ③ 성능은 참가자 단위로, 신뢰구간·기준 모델과 함께 ④ "딥러닝이 더 낫다"를 전제하지 않는다 ⑤ 가상 데이터의 성능은 실제 성능이 아니다 ⑥ 개인 진단 도구가 아니다

## 오늘의 목표
- 학습 손실과 검증 손실이 갈라지는 지점을 찾아 과적합을 설명하고, early stopping·dropout·weight decay가 하는 일을 말할 수 있다.
- 평가 참가자를 보고 모델이나 epoch를 고르면 성능이 부풀려지는 것을 숫자로 보일 수 있다.
- CNN, 로지스틱 회귀, random forest를 **같은 참가자**에서 비교해 AUC·민감도·특이도와 95% 신뢰구간이 있는 표를 만들고, CNN이 지더라도 그대로 쓸 수 있다.

## 🎬 영상으로 먼저 보기

- [Machine Learning Fundamentals: Bias and Variance — StatQuest with Josh Starmer](https://www.youtube.com/watch?v=EuBBz3bI-aA) (6분 36초)
- **무엇에 주목할까:** 구불구불한 선이 학습 자료에는 꼭 맞지만 새 자료에서 틀리는 장면을 보세요. 오늘 그릴 학습 곡선은 같은 현상을 epoch를 따라가며 본 것입니다.

- [Regularization Part 1: Ridge (L2) Regression — StatQuest with Josh Starmer](https://www.youtube.com/watch?v=Q81RR3yKn30) (20분 26초)
- **무엇에 주목할까:** 선택 시청입니다. 계수가 커지지 않게 벌점을 주면 새 자료에서 오히려 나아질 수 있다는 부분을 보세요. L1에서 쓴 `weight_decay`가 바로 이 벌점입니다.

## 개념 설명

### 과적합: 이해하지 않고 외우기

족보의 답만 외운 학생은 족보에서는 만점을 받지만 새 문제에서는 틀립니다. 모델이 학습 참가자에게만 있는 우연한 특징까지 외운 상태를 **과적합(overfitting)** 이라고 합니다. 학습 손실만 보면 알 수 없습니다. 외울수록 학습 손실은 계속 좋아지기 때문입니다. 그래서 학습에 쓰지 않은 **검증 참가자**의 손실을 나란히 봅니다. 학습 손실은 내려가는데 검증 손실이 올라가기 시작하면 거기서부터 외우고 있는 것입니다.

막는 방법으로 오늘은 세 가지를 씁니다.

- **Early stopping(조기 종료):** 검증 손실이 여러 번 연속 나아지지 않으면 멈추고, 가장 좋았던 때의 가중치로 되돌립니다.
- **Dropout:** 학습하는 동안 일부 값을 무작위로 0으로 만들어, 특정 뉴런 하나에 기대지 못하게 합니다. 예측할 때는 끕니다.
- **Weight decay:** 가중치가 커지면 벌점을 줍니다. L1에서 본 규제와 같은 것입니다.

### 평가 참가자를 두 번 보면 그 순간 검증 참가자가 된다

"epoch마다 평가 성능을 재고 가장 좋은 값을 보고했다." 흔히 보이지만 **누수**입니다. 구간을 섞지 않았어도, 평가 참가자의 정답이 모델을 고르는 데 쓰였기 때문입니다. 모델 50개를 평가해 최고 하나를 고르면 그 점수에는 실력과 함께 **운**이 들어 있습니다. 새 참가자에게 가면 운은 따라오지 않습니다.

그래서 역할을 나눕니다. 언제 멈출지, 규제를 얼마나 걸지, 어떤 모델을 쓸지는 **모두 검증 참가자로** 정합니다. 평가 참가자는 다 정한 뒤 한 번만 엽니다. 연 다음에는 결과가 마음에 들지 않아도 되돌아가 고치지 않습니다. 고치고 싶다면 새로운 평가 참가자가 필요합니다.

### 공정한 비교의 조건

"CNN의 AUC는 0.85였다"만으로는 아무것도 알 수 없습니다. 비교할 상대가 없기 때문입니다. 공정하게 비교하려면 네 가지가 맞아야 합니다.

1. **같은 참가자.** 모든 모델이 같은 사람으로 학습하고 같은 사람으로 평가받습니다.
2. **같은 기회.** CNN의 설정만 공들여 고르고 로지스틱 회귀는 기본값으로 두면 안 됩니다. 모두 검증 참가자로 고릅니다.
3. **참가자 단위.** 구간 8개의 확률을 평균 내어 한 사람에 값 하나를 만들고, 신뢰구간도 사람을 다시 뽑아 구합니다.
4. **기준값.** 아무것도 배우지 않고 **다수 군만 찍는 모델**을 표에 함께 넣습니다.

상대는 [Day I13](../I-gait/day-I13.md)의 보행 변수로 만든 **로지스틱 회귀**와 random forest입니다. 사람이 이미 아는 지식(stride를 찾고 변동을 계산한다)을 넣은 모델이라 만만하지 않습니다. 참가자가 수십 명뿐일 때는 이런 단순한 모델이 이기는 일이 드물지 않습니다. 무엇이 이길지는 미리 정하지 않습니다.

### seed: 같은 코드, 다른 점수

CNN은 처음 가중치를 무작위로 정하고, 묶음을 무작위로 섞고, dropout도 무작위입니다. 이 무작위를 정하는 번호가 **seed**입니다. 자료가 작으면 seed만 바꿔도 AUC가 0.05 넘게 흔들릴 수 있습니다. 가장 잘 나온 seed만 보고하는 것은 앞 절의 "50개 중 최고 고르기"와 같은 일입니다. 여기서는 seed 세 개를 **미리 정해** 각각의 값을 모두 적고, 비교표에는 세 모델의 확률을 평균 낸 값을 씁니다.

## 예시로 이해하기

### 예시 1 — 준비: 데이터, 모델, early stopping

오늘 쓸 함수를 한 번에 준비합니다. 새로운 것은 `fit_cnn`입니다. `patience=8`은 검증 손실이 8번 연속 나아지지 않으면 멈춘다는 뜻입니다. 신호는 **가상**입니다.

```python
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FS = 50                                                 # 이 파트에서 쓰는 표본화 주파수(Hz)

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

rng = np.random.default_rng(4)
N = 160                                                      # 가상 참가자 160명
is_pd = np.arange(N) % 2
X = windows(np.stack([make_walk(rng, k) for k in is_pd]))    # (160, 8, 2, 250)
rest, test = train_test_split(np.arange(N), test_size=40, stratify=is_pd, random_state=0)
train, val = train_test_split(rest, test_size=30, stratify=is_pd[rest], random_state=0)
assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
print("학습", len(train), "검증", len(val), "평가", len(test), "명 | X", X.shape)
```

실행 결과:

```text
학습 90 검증 30 평가 40 명 | X (160, 8, 2, 250)
```

### 예시 2 — 과적합 곡선 그리기

과적합이 잘 보이도록 일부러 불리하게 만듭니다. 학습 참가자를 24명으로 줄이고, dropout과 weight decay를 끄고, 100 epoch까지 멈추지 않고 돌립니다. **설명하려고 고른 설정**이며, 항상 이렇게 뚜렷하게 갈라지는 것은 아닙니다.

```python
import os
import matplotlib.pyplot as plt

few = train[:24]                                             # 일부러 학습 참가자를 24명만
Z = standardize(X, few)
_, hist = fit_cnn(Z[few], is_pd[few], Z[val], is_pd[val], seed=0, dropout=0.0, weight_decay=0.0,
                  max_epochs=100, patience=100)                # 멈추지 않고 끝까지
best = hist[:, 1].argmin()
for e in sorted({0, int(best), 49, 99}):
    print(f"epoch {e + 1:>3}  학습 손실 {hist[e, 0]:.3f}  검증 손실 {hist[e, 1]:.3f}" + ("  ← 검증 손실 최저" if e == best else ""))

os.makedirs("figures/advanced/L", exist_ok=True)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(np.arange(1, 101), hist[:, 0], label="train (24 people)")
ax.plot(np.arange(1, 101), hist[:, 1], label="validation (30 people)")
ax.axvline(best + 1, color="0.5", ls="--", label="early stopping point")
ax.set(xlabel="epoch", ylabel="loss", title="Overfitting on synthetic signals"); ax.legend()
fig.savefig("figures/advanced/L/L4_overfitting.png", dpi=150, bbox_inches="tight")
```

실행 결과:

```text
epoch   1  학습 손실 0.685  검증 손실 0.691
epoch   9  학습 손실 0.623  검증 손실 0.674  ← 검증 손실 최저
epoch  50  학습 손실 0.439  검증 손실 0.894
epoch 100  학습 손실 0.410  검증 손실 1.058
```

학습 손실은 끝까지 내려가는데 검증 손실은 9번째 epoch에서 바닥을 치고 올라갑니다. 마지막에는 1.058로, 아무것도 배우지 않은 첫 epoch(0.691)보다 나쁩니다. Early stopping은 9번째의 가중치로 되돌아갑니다. 검증 손실의 최저점(0.674)이 시작점과 크게 다르지 않다는 것도 보세요. 24명으로는 애초에 배운 것이 별로 없었습니다.

### 예시 3 — 평가 참가자를 보고 고르면

아무것도 모르는 모델 50개를 만듭니다. 예측은 무작위 숫자이고 정답은 동전 던지기입니다.

```python
rng_fake = np.random.default_rng(0)
y_fake = rng_fake.integers(0, 2, 40)                         # 평가 참가자 40명, 정답은 동전 던지기
aucs = [roc_auc_score(y_fake, rng_fake.random(40)) for _ in range(50)]     # 아무것도 모르는 모델 50개
print(f"모델 하나를 미리 정했을 때(평균) AUC {np.mean(aucs):.2f}")
print(f"평가 성능을 보고 50개 중 최고를 골랐을 때 AUC {np.max(aucs):.2f}")
```

실행 결과:

```text
모델 하나를 미리 정했을 때(평균) AUC 0.49
평가 성능을 보고 50개 중 최고를 골랐을 때 AUC 0.66
```

50개 가운데 최고를 고르면 0.66입니다. 실력은 하나도 없습니다. **epoch 50번 가운데 평가 성능이 가장 좋은 때를 골라 보고하는 것**도 같은 종류의 부풀림입니다. 다만 이웃한 epoch의 모델은 서로 닮아서 부푸는 크기는 이 예와 다를 수 있습니다.

## 직접 해보기

1. `notebooks/advanced/L/L4_fair_comparison.ipynb`를 만들고 예시 1–3을 실행합니다.
2. 기준 모델에 넣을 **보행 변수 5개**를 만듭니다. 구간을 다시 이어 붙여 접지 시점을 찾고, stride time의 평균과 변동, 접지 비율, 좌우 차이, 봉우리의 모양을 계산합니다. 접지 문턱(체중의 5%)과 stride를 버리는 규칙은 미리 정한 값입니다([Day I12](../I-gait/day-I12.md)).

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

F = gait_features(X)
print(F.groupby(is_pd).mean().round(2))
```

실행 결과:

```text
   stride_time  stride_cv  stance_pct  stance_asym  peak_ratio
0          1.1       2.03       61.06         0.17        1.30
1          1.1       3.22       60.96         0.15        1.28
```

   가상 PD군(1)의 stride time 변동(`stride_cv`)이 더 큽니다. 제가 그렇게 만들었으니 당연합니다.

3. 네 모델을 같은 참가자로 비교합니다. `run_models`는 설정을 모두 검증 참가자로 고르고, `boot_table`은 **같은 참가자를 함께 다시 뽑아** 모델 사이의 AUC 차이와 신뢰구간도 구합니다.

```python
def boot_table(y, probs, ref="logistic", B=2000, seed=0):
    """모델마다 AUC, 민감도, 특이도와 95% CI, 그리고 ref와의 AUC 차이. 같은 참가자를 함께 다시 뽑는다."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    draws = [np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(B)]
    stats = {"AUC": roc_auc_score, "민감도": lambda y, p: (p[y == 1] >= 0.5).mean(), "특이도": lambda y, p: (p[y == 0] < 0.5).mean()}
    ci = lambda v: "[{:.2f}, {:.2f}]".format(*np.percentile(v, [2.5, 97.5]))
    rows, boot_auc = [], {}
    for name, p in probs.items():
        row = {"모델": name}
        for key, f in stats.items():
            v = [f(y[i], p[i]) for i in draws]
            row[key] = f"{f(y, p):.2f} {ci(v)}"
            if key == "AUC":
                boot_auc[name] = np.array(v)
        rows.append(row)
    for row in rows:
        name = row["모델"]
        diff = roc_auc_score(y, probs[name]) - roc_auc_score(y, probs[ref])
        row[f"AUC 차이(−{ref})"] = "–" if name == ref else f"{diff:+.2f} {ci(boot_auc[name] - boot_auc[ref])}"
    return pd.DataFrame(rows)

def run_models(X, F, y, train, val, test, seeds=(0, 1, 2)):
    """세 모델을 같은 참가자로 학습·선택·평가한다. 고를 것은 모두 검증 참가자로 고른다."""
    Z, F = standardize(X, train), F.to_numpy()
    val_auc = lambda m: roc_auc_score(y[val], m.predict_proba(F[val])[:, 1])
    lr = max((make_pipeline(StandardScaler(), LogisticRegression(C=C)).fit(F[train], y[train]) for C in [0.01, 0.1, 1]), key=val_auc)
    leaf = max([1, 5, 10], key=lambda k: val_auc(RandomForestClassifier(300, min_samples_leaf=k, random_state=0).fit(F[train], y[train])))
    p_rf = [RandomForestClassifier(300, min_samples_leaf=leaf, random_state=s).fit(F[train], y[train]).predict_proba(F[test])[:, 1] for s in seeds]
    p_cnn = [person_prob(fit_cnn(Z[train], y[train], Z[val], y[val], seed=s)[0], Z[test]) for s in seeds]
    for name, ps in [("random forest", p_rf), ("CNN", p_cnn)]:
        print(f"{name:<14} seed별 AUC:", [round(float(roc_auc_score(y[test], p)), 2) for p in ps])
    majority = np.full(len(test), float(y[train].mean() >= 0.5))
    return {"다수 군만 찍기": majority, "logistic": lr.predict_proba(F[test])[:, 1],
            "random forest": np.mean(p_rf, axis=0), "CNN": np.mean(p_cnn, axis=0)}     # seed 세 개의 평균 확률

probs = run_models(X, F, is_pd, train, val, test)
result = boot_table(is_pd[test], probs)
os.makedirs("reports/advanced/L", exist_ok=True)
result.to_csv("reports/advanced/L/L4_comparison_synthetic.csv", index=False)
print(result.to_string(index=False))
```

실행 결과:

```text
random forest  seed별 AUC: [0.91, 0.91, 0.91]
CNN            seed별 AUC: [0.82, 0.8, 0.81]
           모델               AUC               민감도               특이도    AUC 차이(−logistic)
     다수 군만 찍기 0.50 [0.50, 0.50] 1.00 [1.00, 1.00] 0.00 [0.00, 0.00] -0.41 [-0.49, -0.31]
     logistic 0.91 [0.81, 0.99] 0.85 [0.70, 1.00] 0.95 [0.85, 1.00]                    –
random forest 0.91 [0.81, 0.98] 0.75 [0.55, 0.90] 0.75 [0.55, 0.95]  +0.00 [-0.06, 0.07]
          CNN 0.81 [0.66, 0.93] 0.55 [0.35, 0.75] 0.80 [0.60, 0.95]  -0.10 [-0.25, 0.03]
```

4. 표를 읽는 순서입니다.
   - **기준값부터 봅니다.** 다수 군만 찍기는 AUC 0.50입니다. 모두를 PD군이라고 답했으므로 민감도는 1.00, 특이도는 0.00입니다. 민감도 하나만 보고하면 이 모델이 가장 좋아 보입니다.
   - **차이의 신뢰구간을 봅니다.** CNN은 로지스틱 회귀보다 AUC가 0.10 낮고, 차이의 구간은 −0.25에서 0.03입니다. 0을 포함하므로 "CNN이 확실히 나쁘다"고도 할 수 없습니다. 분명한 것은 **CNN이 더 낫다는 근거가 없다**는 점입니다.
   - **왜 그런지 생각합니다.** 이 가상 자료에서 군의 차이는 stride 변동으로 만들었고, 보행 변수에는 그것을 바로 재는 `stride_cv`가 있습니다. 답을 아는 변수를 받은 쪽이 유리한 시험이었습니다. 그러므로 이 표는 "로지스틱 회귀가 보행 분석에 더 좋다"는 근거도 되지 못합니다.
5. 결과를 문장으로 씁니다. 예: "**가상** 평가 참가자 40명에서 CNN의 AUC는 0.81(95% CI 0.66–0.93)로 로지스틱 회귀 0.91(0.81–0.99)보다 낮았으나 차이의 신뢰구간은 0을 포함했다(−0.10, −0.25–0.03). 다수 군만 찍는 기준값은 0.50이었다."

⚠️ **흔한 오류 1 — 두 신뢰구간이 겹치니 차이가 없다고 말하기.** 같은 참가자로 평가한 두 모델은 함께 오르내립니다. 구간 두 개를 눈으로 비교하지 말고, 표의 마지막 열처럼 **차이 자체의 신뢰구간**을 구합니다.

⚠️ **흔한 오류 2 — 평가를 연 뒤 CNN 고치기.** 로지스틱 회귀에 졌다고 층을 더 쌓고 다시 평가하면, 이길 때까지 되풀이하게 됩니다. 그 순간 평가 참가자는 검증 참가자가 됩니다. 고칠 것이 있으면 "다음 연구에서 바꿀 점"에 적습니다.

### 실제 데이터로 해보기

> **데이터:** Hausdorff JM. *Gait in Parkinson's Disease* (v1.0.0). PhysioNet; 2008. [doi:10.13026/C24H3N](https://doi.org/10.13026/C24H3N), ODC-By 1.0. [Day L2](day-L2.md)에서 만든 `splits.csv`와 `gait_windows.npz`를 씁니다.

L2에서 나눠 둔 평가 참가자 32명을 여기서 **처음이자 한 번만** 엽니다. 모델과 설정은 위 가상 자료에 쓴 것 그대로입니다.

```python
people = pd.read_csv("data/gaitpdb/splits.csv")              # Day L2의 산출물
Xr = np.load("data/gaitpdb/gait_windows.npz")["X"]
yr = people["is_pd"].to_numpy()
tr, va, te = [np.flatnonzero(people["split"] == s) for s in ["train", "val", "test"]]
Fr = gait_features(Xr)
print("보행 변수 결측:", int(Fr.isna().sum().sum()), "| 학습", len(tr), "검증", len(va), "평가", len(te), "명, 평가 중 PD", yr[te].sum(), "명")
print(Fr.iloc[tr].groupby(yr[tr]).mean().round(2))           # 학습 참가자만 들여다본다
probs_r = run_models(Xr, Fr, yr, tr, va, te)
result_r = boot_table(yr[te], probs_r)
result_r.to_csv("reports/advanced/L/L4_comparison_gaitpdb.csv", index=False)
print(result_r.to_string(index=False))
```

실행 결과(gaitpdb v1.0.0):

```text
보행 변수 결측: 0 | 학습 96 검증 32 평가 32 명, 평가 중 PD 19 명
   stride_time  stride_cv  stance_pct  stance_asym  peak_ratio
0         1.09       5.46       62.69         0.79        1.40
1         1.12       5.77       64.20         1.99        1.39
random forest  seed별 AUC: [0.85, 0.85, 0.86]
CNN            seed별 AUC: [0.71, 0.66, 0.72]
           모델               AUC               민감도               특이도    AUC 차이(−logistic)
     다수 군만 찍기 0.50 [0.50, 0.50] 1.00 [1.00, 1.00] 0.00 [0.00, 0.00] -0.38 [-0.48, -0.24]
     logistic 0.88 [0.74, 0.98] 0.84 [0.63, 1.00] 0.69 [0.46, 0.92]                    –
random forest 0.86 [0.70, 0.97] 0.79 [0.58, 0.95] 0.69 [0.46, 0.92]  -0.02 [-0.14, 0.07]
          CNN 0.71 [0.50, 0.90] 0.84 [0.68, 1.00] 0.54 [0.31, 0.77]  -0.17 [-0.38, 0.03]
```

**CNN이 가장 낮습니다.** AUC는 0.71(0.50–0.90)이고, 같은 사람들에서 로지스틱 회귀는 0.88(0.74–0.98), random forest는 0.86(0.70–0.97)입니다. CNN과 로지스틱 회귀의 차이는 −0.17(−0.38–0.03)로, 신뢰구간이 0을 조금 넘습니다. 그래서 쓸 수 있는 문장은 이렇습니다.

> "평가 참가자 32명(PD군 19명)에서 1D CNN이 보행 변수 5개를 쓴 로지스틱 회귀보다 낫다는 근거는 없었다. 점추정치는 CNN이 더 낮았다."

그 밖에 짚어 둘 점입니다.

- seed에 따라 CNN의 AUC는 0.66에서 0.72까지 달라졌습니다. 0.72만 보고했다면 이 흔들림을 숨긴 것이 됩니다.
- 특이도는 어느 모델이든 0.54–0.69이고 구간이 매우 넓습니다. 대조군이 13명뿐이라 한 명이 바뀌면 0.08이 움직입니다.
- 이 결과는 **이 구조, 이 설정, 이 분할**에 대한 것입니다. "CNN은 보행에 맞지 않는다"는 결론이 아닙니다. 참가자가 훨씬 많거나 다른 구조라면 달라질 수 있습니다.
- 로지스틱 회귀의 0.88도 병을 알아본 점수라고 단정할 수 없습니다. 보행 변수는 속도에 따라 변합니다. 내일 확인합니다.
- 어느 모델도 개인을 진단하는 도구가 아닙니다. 이미 진단받은 사람과 대조군을 모아 비교한 연구용 자료이기 때문입니다.

## 퀴즈

**1.** 학습 손실은 계속 내려가는데 검증 손실은 9번째 epoch부터 올라갑니다. 어떻게 합니까?
- (a) 학습 손실이 0이 될 때까지 계속한다
- (b) 9번째 epoch의 가중치로 되돌린다
- (c) 검증 참가자를 학습에 넣는다
- (d) 평가 손실이 가장 낮은 epoch를 찾는다

<details><summary>정답 보기</summary>

**(b)**. 9번째 뒤로는 학습 참가자에게만 맞는 특징을 외우고 있습니다. (d)는 평가 참가자를 보고 고르는 누수입니다.

</details>

**2.** 모델 50개를 평가 참가자에서 재고 가장 높은 AUC를 보고했습니다. 무엇이 문제입니까? (단답)

<details><summary>정답 보기</summary>

가장 높은 점수에는 운이 섞여 있어 새 참가자에서는 그만큼 나오지 않습니다. 예시 3에서는 아무것도 모르는 모델들에서도 최고 점수가 0.66이었습니다. 모델은 검증 참가자로 고르고 평가는 한 번만 합니다.

</details>

**3.** CNN과 로지스틱 회귀의 AUC 차이가 −0.17(95% CI −0.38–0.03)이었습니다. 알맞은 해석은?
- (a) CNN이 확실히 더 나쁘다
- (b) 두 모델의 성능은 같다
- (c) CNN이 더 낫다는 근거가 없고, 더 나쁠 가능성부터 거의 같을 가능성까지 남아 있다
- (d) CNN을 더 크게 만들면 이긴다

<details><summary>정답 보기</summary>

**(c)**. 구간이 0을 포함하므로 (a)라고 단정할 수 없습니다. 하지만 "차이를 확인하지 못했다"와 "같다"도 다릅니다. 참가자가 32명이라 차이를 정밀하게 잴 수 없었습니다.

</details>

**4.** 민감도가 1.00인 모델이 있습니다. 좋은 모델입니까?
- (a) 그렇다. 환자를 놓치지 않는다
- (b) 특이도를 함께 봐야 알 수 있다. 모두를 PD군이라고 답해도 민감도는 1.00이다
- (c) AUC보다 민감도가 중요하므로 그렇다
- (d) 민감도는 1.00이 될 수 없다

<details><summary>정답 보기</summary>

**(b)**. 표의 "다수 군만 찍기"가 바로 그런 모델입니다. 민감도 1.00, 특이도 0.00, AUC 0.50입니다.

</details>

**5.** seed 다섯 개를 돌려 하나가 유난히 잘 나왔습니다. 무엇을 보고합니까? (단답)

<details><summary>정답 보기</summary>

다섯 개를 모두 적고, 평균이나 확률을 평균 낸 결과를 대표값으로 씁니다. 어떤 방식으로 대표값을 만들지는 돌리기 전에 정해 둡니다.

</details>

## 오늘의 산출물 체크리스트
- [ ] `notebooks/advanced/L/L4_fair_comparison.ipynb`: 예시 1–3과 직접 해보기 실행.
- [ ] `figures/advanced/L/L4_overfitting.png`: 학습·검증 손실 곡선과 멈출 지점.
- [ ] `reports/advanced/L/L4_comparison_synthetic.csv`: 네 모델의 AUC·민감도·특이도와 95% CI, 차이의 CI.
- [ ] CNN의 seed 세 개 값을 모두 적었다.
- [ ] 평가 참가자는 한 번만 열었고, 연 뒤에 설정을 바꾸지 않았다.
- [ ] (실제 데이터) 어느 모델이 이겼든 결과를 그대로 적은 문장.

## 더 읽을거리
- PyTorch 문서: [Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html). seed를 고정해도 컴퓨터와 버전이 다르면 값이 조금 달라질 수 있는 이유가 나옵니다.
- scikit-learn 문서: [Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
- 이 과정에서 신뢰구간과 함께 모델을 비교한 다른 레슨: [심화 K — Day K5](../K-multimodal-fog/day-K5.md)

---
[← 이전](day-L3.md) · [코스 지도](../../../README.md) · [다음 →](day-L5.md)
