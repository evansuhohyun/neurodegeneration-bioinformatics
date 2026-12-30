# Day L2 — 보행 신호를 학습 자료로: 구간, 정규화, 참가자 분할

> **주차:** 심화 파트 L — 보행 신호 딥러닝 · **예상 시간:** 75–90분(실제 데이터 내려받기 별도) · **산출물:** `notebooks/advanced/L/L2_windows_dataset.ipynb`, `splits.csv`
>
> **먼저 끝내 둘 레슨:** [Day L1](day-L1.md), [Day 23](../../week-4/day-23.md)(표본화), [Day 24](../../week-4/day-24.md)(gaitpdb 파일 구조), [Day 33](../../week-5/day-33.md)(GroupKFold와 누수), [심화 I — Day I12](../I-gait/day-I12.md)(gait event)
>
> **이 파트의 원칙:** ① 분할이 항상 먼저, 한 사람은 한쪽에만 ② 정규화 값은 학습 참가자에서만 ③ 성능은 참가자 단위로, 신뢰구간·기준 모델과 함께 ④ "딥러닝이 더 낫다"를 전제하지 않는다 ⑤ 가상 데이터의 성능은 실제 성능이 아니다 ⑥ 개인 진단 도구가 아니다

## 오늘의 목표
- 긴 보행 신호를 일정한 길이의 구간(window)으로 자르고, 길이와 겹침을 고른 이유를 말할 수 있다.
- 체중 정규화를 하지 않으면 체중이 단서가 될 수 있음을 숫자로 보일 수 있다.
- 참가자 단위로 나눈 `splits.csv`를 만들고, PyTorch `Dataset`과 `DataLoader`로 `(batch, channel, time)` 모양의 묶음을 꺼낼 수 있다.

## 🎬 영상으로 먼저 보기

- [PyTorch Tutorial 09 - Dataset and DataLoader - Batch Training — Patrick Loeber](https://www.youtube.com/watch?v=PXOzkkB5eH0) (15분 27초)
- **무엇에 주목할까:** `Dataset`에 꼭 있어야 하는 함수 두 개(`__len__`, `__getitem__`)와, `DataLoader`가 그것을 묶음으로 꺼내 주는 장면을 보세요. 영상은 표 데이터를 쓰지만 오늘은 한 칸에 "두 발의 5초 신호"가 들어갑니다. 영상에는 참가자 단위 분할 이야기가 없으니, 그 부분은 오늘 본문에서 챙깁니다.

## 개념 설명

### 구간으로 자르기: 길이와 겹침

모델에는 길이가 같은 입력을 넣어야 다루기 쉽습니다. 그런데 보행 기록은 사람마다 길이가 다릅니다. 그래서 일정한 길이의 **구간(window)** 으로 자릅니다. 긴 조직을 같은 두께의 절편으로 써는 것과 비슷합니다. 절편이 너무 얇으면 구조가 보이지 않고, 너무 두꺼우면 장수가 줄어듭니다.

길이는 **보고 싶은 현상의 주기**로 정합니다. 한 걸음 주기(stride)는 약 1.1초이므로 1초 구간에는 한 주기도 다 들어가지 않습니다. 이 파트에서는 stride가 네 번쯤 들어가는 5초를 씁니다. 5초가 정답이라는 뜻은 아닙니다. 결과를 보기 전에 정하고 적어 두는 것이 중요합니다.

**겹침(overlap)** 은 이웃한 구간이 신호를 나눠 갖는 정도입니다. 50% 겹치면 구간 수가 거의 두 배가 됩니다. 하지만 새로 측정한 것이 아니라 같은 신호를 두 번 쓰는 것이므로 정보가 두 배가 되지는 않습니다. 더 중요한 점은, 구간이 아무리 많아도 **표본 수는 참가자 수**라는 것입니다. 60명을 8개씩 자르면 구간은 480개지만 사람은 여전히 60명입니다.

### 체중 정규화: 모델이 체중을 보고 맞히지 않게

깔창 센서의 값은 힘(N)이라 무거운 사람일수록 큽니다. 만약 모은 자료에서 우연히 한 군이 더 무거웠다면, 모델은 걸음을 볼 필요 없이 **체중만 보고** 군을 맞힐 수 있습니다. 이런 엉뚱한 단서를 지름길(shortcut)이라고 부릅니다.

[Day I4](../I-gait/day-I4.md)에서 보았듯이, 일정한 속도로 걷는 동안 두 발 수직력의 합은 평균하면 체중과 같습니다. 그래서 **그 기록 자신의 두 발 합 평균**으로 나누면 값이 "체중의 몇 배"로 바뀌고 체중의 차이가 사라집니다. 이 값은 그 사람의 기록 안에서만 계산하므로 다른 참가자의 정보가 섞이지 않습니다. 뒤에 나올 **표준화**(평균 0, 표준편차 1)와는 다릅니다. 표준화는 여러 사람의 평균을 쓰므로 반드시 학습 참가자에서만 구해야 합니다.

### Dataset, DataLoader, 그리고 `(batch, channel, time)`

PyTorch는 자료를 두 단계로 다룹니다. **`Dataset`** 은 "i번째 구간과 그 정답을 달라"고 하면 꺼내 주는 상자이고, **`DataLoader`** 는 거기서 여러 개를 한 묶음(**batch**)으로 담아 옵니다. 묶음으로 학습하는 이유는 전체를 한꺼번에 넣는 것보다 가볍고, 가중치를 더 자주 고칠 수 있기 때문입니다.

1차원 합성곱 신경망에 넣을 입력의 모양은 `(batch, channel, time)`입니다. 한 묶음이 32개이고 channel이 왼발·오른발 둘, 시간이 250표본이면 `(32, 2, 250)`입니다. **channel**은 같은 시각에 함께 잰 서로 다른 신호를 말합니다. 순서를 `(batch, time, channel)`로 잘못 넣는 실수가 흔한데, 이 경우 대개 오류가 나므로 모양을 출력해 보면 바로 찾을 수 있습니다.

### 분할이 먼저다

순서는 언제나 같습니다. **① 참가자를 나눈다 → ② 학습 참가자에서 평균과 표준편차를 구한다 → ③ 구간을 펼친다.** 구간을 먼저 만들어 섞은 뒤 나누면 같은 사람의 구간이 학습과 평가에 함께 들어갑니다. 모델은 병이 아니라 **그 사람의 걸음새**를 외워 맞힙니다([Day 33](../../week-5/day-33.md)).

오늘은 셋으로 나눕니다. **학습(train)** 은 가중치를 배우는 데, **검증(validation)** 은 언제 멈출지와 어떤 설정을 쓸지 고르는 데, **평가(test)** 는 마지막에 한 번만 씁니다. 왜 검증과 평가를 따로 두는지는 [Day L4](day-L4.md)에서 숫자로 확인합니다. 나눈 결과는 `splits.csv`에 저장해, 이 파트의 모든 모델이 **같은 사람들로** 학습하고 평가받게 합니다.

## 예시로 이해하기

### 예시 1 — 가상 보행 신호를 만들고 구간으로 자르기

`make_walk`는 두 발의 수직력을 흉내 낸 **가상** 신호를 만듭니다. 두 군의 차이는 제가 정한 가정입니다. PD군은 걸음 간 변동이 크고 봉우리가 조금 밋밋하다고 두었습니다. 실제 환자의 값이 아닙니다. 표본화 주파수는 50 Hz로 둡니다. 걸음의 모양을 보기에 충분하면서 CPU에서 빨리 돌아갑니다.

```python
import numpy as np
import pandas as pd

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

rng = np.random.default_rng(0)
N = 60                                                  # 가상 참가자 60명
is_pd = np.arange(N) % 2                                # 0 = 대조군, 1 = PD군(가정)
walks = np.stack([make_walk(rng, k) for k in is_pd])
print("walks:", walks.shape, "= (참가자, 발, 시간)")
print("한 사람의 두 발 합 평균(N):", walks[:4].sum(1).mean(1).round(0))
```

실행 결과:

```text
walks: (60, 2, 2000) = (참가자, 발, 시간)
한 사람의 두 발 합 평균(N): [616. 560. 625. 638.]
```

이제 5초씩 자르고, 기록마다 자기 체중으로 정규화합니다.

```python
def cut(walk, win_s=5.0, step_s=5.0):
    """(발, 시간) → (window, 발, 시간). 끝에 남는 조각은 버린다."""
    w, s = int(win_s * FS), int(step_s * FS)
    return np.stack([walk[:, a:a + w] for a in range(0, walk.shape[1] - w + 1, s)])

print("겹침 없음 :", cut(walks[0]).shape)
print("50% 겹침 :", cut(walks[0], step_s=2.5).shape)

normed = walks / walks.sum(1, keepdims=True).mean(2, keepdims=True)   # 그 기록의 두 발 합 평균으로 나누기
X = np.stack([cut(w) for w in normed])                                # (참가자, window, 발, 시간)
print("X:", X.shape)
```

실행 결과:

```text
겹침 없음 : (8, 2, 250)
50% 겹침 : (15, 2, 250)
X: (60, 8, 2, 250)
```

40초 기록에서 겹침 없이 자르면 8개, 50% 겹치면 15개입니다. 이 파트에서는 겹치지 않게 자릅니다. `X`의 맨 앞자리가 **참가자**인 것을 보세요. 이렇게 두면 참가자를 먼저 고르고 나중에 구간을 펼칠 수 있어서, 실수로 섞일 일이 줄어듭니다.

### 예시 2 — 체중이 단서가 되는 순간

대조군이 우연히 20% 무거운 자료를 가정합니다. 신호의 **최댓값 하나만** 보고 두 군을 구분해 봅니다.

```python
from sklearn.metrics import roc_auc_score

def auc_ci(y, p, B=2000, seed=0):
    """참가자를 군 안에서 복원추출한 ROC-AUC와 bootstrap 95% CI. 한 값 = 한 참가자."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boots = []
    for _ in range(B):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        boots.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), *np.percentile(boots, [2.5, 97.5])

heavy = walks * np.where(is_pd == 0, 1.2, 1.0)[:, None, None]         # 우연히 대조군이 20% 무겁다고 가정
for name, W in [("N 그대로", heavy), ("체중 정규화", heavy / heavy.sum(1, keepdims=True).mean(2, keepdims=True))]:
    peak = W.max(axis=(1, 2))                                         # 가장 단순한 특징: 최댓값 하나
    auc, lo, hi = auc_ci(is_pd, -peak)
    print(f"{name:<8} 최댓값 하나로 구분: AUC {auc:.2f} [{lo:.2f}, {hi:.2f}]")
```

실행 결과:

```text
N 그대로    최댓값 하나로 구분: AUC 0.82 [0.70, 0.92]
체중 정규화   최댓값 하나로 구분: AUC 0.51 [0.35, 0.67]
```

걸음을 전혀 분석하지 않았는데도 N 단위 그대로에서는 AUC가 0.82입니다. 체중으로 나누면 0.51로, 기준값 0.50과 구분되지 않습니다. 앞의 0.82는 걸음이 아니라 몸무게를 맞힌 점수였습니다.

### 예시 3 — 구간을 섞으면 얼마나 부풀려질까

같은 자료를 두 가지로 나눕니다. 구간을 무작위로 섞어 나눈 경우(❌)와 참가자 단위로 나눈 경우(✅)입니다. 학습이 빠르도록 신호를 주파수별 크기(스펙트럼)로 바꾼 뒤 random forest를 씁니다. 마지막에는 정답을 사람끼리 무작위로 뒤섞어, **배울 것이 전혀 없는 자료**에서도 점수가 나오는지 봅니다.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold, StratifiedGroupKFold, cross_val_predict

pid = np.repeat(np.arange(N), 8)                                      # window마다 누구 것인지(한 사람 8개)

def make_spectra(seed):
    """가상 참가자 60명의 window마다 0–8 Hz 스펙트럼"""
    rng = np.random.default_rng(seed)
    X = np.stack([cut(w / w.sum(0).mean()) for w in (make_walk(rng, k) for k in is_pd)])
    return np.abs(np.fft.rfft(X - X.mean(-1, keepdims=True)))[..., :40].reshape(len(pid), -1)

def person_scores(spec, label):
    """두 가지 분할로 4-fold 예측 → 참가자마다 window 예측의 평균"""
    splits = {"window 섞기": KFold(4, shuffle=True, random_state=0).split(spec),                                   # ❌
              "참가자 단위": StratifiedGroupKFold(4, shuffle=True, random_state=0).split(spec, label[pid], pid)}   # ✅
    rf = RandomForestClassifier(100, random_state=0, n_jobs=-1)
    return {how: cross_val_predict(rf, spec, label[pid], cv=list(cv), method="predict_proba")[:, 1].reshape(N, 8).mean(1)
            for how, cv in splits.items()}

for seed in range(3):
    for how, p in person_scores(make_spectra(seed), is_pd).items():
        auc, lo, hi = auc_ci(is_pd, p)
        print(f"가상 데이터 {seed} | {how}  참가자 AUC {auc:.2f} [{lo:.2f}, {hi:.2f}]")

spec, fake = make_spectra(0), {"window 섞기": [], "참가자 단위": []}
for r in range(10):                                                   # 정답을 사람끼리 뒤섞기 10번: 배울 것이 없다
    label = np.random.default_rng(100 + r).permutation(is_pd)
    for how, p in person_scores(spec, label).items():
        fake[how].append(roc_auc_score(label, p))
for how, a in fake.items():
    print(f"뒤섞은 정답   | {how}  참가자 AUC 평균 {np.mean(a):.2f} (10번 중 {min(a):.2f}–{max(a):.2f})")
print("평가는 모두 참가자 60명 | 기준값(다수 군만 찍기) AUC 0.50")
```

실행 결과:

```text
가상 데이터 0 | window 섞기  참가자 AUC 0.94 [0.87, 0.98]
가상 데이터 0 | 참가자 단위  참가자 AUC 0.79 [0.67, 0.89]
가상 데이터 1 | window 섞기  참가자 AUC 0.85 [0.74, 0.94]
가상 데이터 1 | 참가자 단위  참가자 AUC 0.70 [0.56, 0.82]
가상 데이터 2 | window 섞기  참가자 AUC 0.83 [0.72, 0.93]
가상 데이터 2 | 참가자 단위  참가자 AUC 0.73 [0.60, 0.85]
뒤섞은 정답   | window 섞기  참가자 AUC 평균 0.78 (10번 중 0.69–0.82)
뒤섞은 정답   | 참가자 단위  참가자 AUC 평균 0.48 (10번 중 0.33–0.60)
평가는 모두 참가자 60명 | 기준값(다수 군만 찍기) AUC 0.50
```

가상 데이터 세 벌 모두에서 구간을 섞었을 때 AUC가 0.10–0.15 높습니다. 결정적인 것은 마지막 두 줄입니다. 정답을 뒤섞었으므로 배울 것이 없는데도 구간을 섞은 쪽은 평균 0.78이 나옵니다. 모델이 "이 걸음새는 아까 그 사람"이라고 알아보고 그 사람의 정답을 꺼내 쓴 것입니다. 참가자 단위에서는 평균 0.48로, 우연 수준으로 돌아옵니다. 한 번만 하면 0.33이나 0.60도 나올 수 있어서 열 번 되풀이해 평균을 냈습니다.

## 직접 해보기

1. `notebooks/advanced/L/L2_windows_dataset.ipynb`를 만들고 예시 1–3을 실행합니다.
2. 참가자를 60:20:20으로 나누고 `splits.csv`에 저장합니다. 군의 비율을 맞추려고 `stratify`를 씁니다. 한 사람이 한 줄뿐이므로 두 칸에 동시에 들어갈 수 없습니다.

```python
from sklearn.model_selection import train_test_split

table = pd.DataFrame({"participant_id": [f"V{i:03d}" for i in range(N)], "is_pd": is_pd})
rest, test = train_test_split(table, test_size=0.2, stratify=table["is_pd"], random_state=2026)
train, val = train_test_split(rest, test_size=0.25, stratify=rest["is_pd"], random_state=2026)
table["split"] = "train"
table.loc[val.index, "split"] = "val"
table.loc[test.index, "split"] = "test"
table.to_csv("splits.csv", index=False)
assert table["participant_id"].is_unique                              # 한 사람 = 한 줄 = 한 칸
print(pd.crosstab(table["split"], table["is_pd"]))
```

실행 결과:

```text
is_pd   0   1
split
test    6   6
train  18  18
val     6   6
```

3. **학습 참가자에서만** 평균과 표준편차를 구해 세 묶음에 모두 적용합니다.

```python
part = {s: X[(table["split"] == s).to_numpy()] for s in ["train", "val", "test"]}   # 참가자를 먼저 고르고
mean = part["train"].mean(axis=(0, 1, 3), keepdims=True)[0]           # 발(channel)마다 하나, 학습 참가자에서만
std = part["train"].std(axis=(0, 1, 3), keepdims=True)[0]
flat = {s: ((a - mean) / std).reshape(-1, 2, 250) for s, a in part.items()}          # 그다음 window를 펼친다
print("학습에서 구한 평균", mean.ravel().round(3), "표준편차", std.ravel().round(3))
for s, a in flat.items():
    print(f"{s:<5} {a.shape}  평균 {a.mean():+.4f}  표준편차 {a.std():.4f}")
```

실행 결과:

```text
학습에서 구한 평균 [0.502 0.498] 표준편차 [0.453 0.453]
train (288, 2, 250)  평균 +0.0000  표준편차 1.0000
val   (96, 2, 250)  평균 +0.0000  표준편차 0.9932
test  (96, 2, 250)  평균 +0.0000  표준편차 1.0122
```

   학습 묶음의 표준편차는 정확히 1이고 검증과 평가는 1에서 조금 벗어납니다. 이것이 정상입니다. 세 묶음이 모두 정확히 1이라면 묶음마다 자기 값으로 따로 정규화했다는 뜻이므로 코드를 다시 봅니다. 평균이 셋 다 0인 것은 앞에서 체중으로 나누었기 때문입니다. 두 발의 합을 기록마다 1로 맞췄으므로 사람마다 평균이 거의 같습니다.

4. `Dataset`과 `DataLoader`를 만들고 한 묶음을 꺼내 모양을 확인합니다.

```python
import torch
from torch.utils.data import DataLoader, Dataset

class GaitWindows(Dataset):
    """window 하나와 그 정답을 번호로 꺼내 주는 상자"""
    def __init__(self, windows, labels):
        self.x = torch.tensor(windows, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.float32)
    def __len__(self):
        return len(self.x)
    def __getitem__(self, i):
        return self.x[i], self.y[i]

y_train = np.repeat(is_pd[(table["split"] == "train").to_numpy()], X.shape[1])   # 참가자 정답을 window 수만큼
ds = GaitWindows(flat["train"], y_train)
torch.manual_seed(0)
loader = DataLoader(ds, batch_size=32, shuffle=True)
xb, yb = next(iter(loader))
print("window 수", len(ds), "| batch 수", len(loader))
print("xb", tuple(xb.shape), "= (batch, channel, time) | yb", tuple(yb.shape))
```

실행 결과:

```text
window 수 288 | batch 수 9
xb (32, 2, 250) = (batch, channel, time) | yb (32,)
```

⚠️ **흔한 오류 1 — 한쪽 군만 들어 있는 fold.** 참가자 단위로 나눴는데 AUC가 0.2처럼 0.5보다 한참 낮게 나온다면 fold의 구성을 세어 봅니다. `GroupKFold`는 군의 비율을 맞춰 주지 않습니다.

```python
from sklearn.model_selection import GroupKFold

for cv in [GroupKFold(4), StratifiedGroupKFold(4, shuffle=True, random_state=0)]:
    share = [is_pd[np.unique(pid[te])].mean() for _, te in cv.split(spec, is_pd[pid], pid)]
    print(f"{type(cv).__name__:<21} fold마다 PD군 비율:", [round(float(v), 2) for v in share])
```

실행 결과:

```text
GroupKFold            fold마다 PD군 비율: [1.0, 0.0, 1.0, 0.0]
StratifiedGroupKFold  fold마다 PD군 비율: [0.53, 0.47, 0.5, 0.5]
```

   `GroupKFold`에서는 어떤 fold가 전부 PD군이고 어떤 fold는 전부 대조군입니다. 참가자 번호가 홀짝으로 군이 갈리는 자료라서 생긴 일입니다. `StratifiedGroupKFold`를 쓰면 비율이 맞습니다. **나눈 뒤에는 항상 군의 수를 세어 봅니다.**

⚠️ **흔한 오류 2 — 구간마다 다른 값으로 체중 정규화하기.** 구간마다 따로 나누면 구간 사이의 차이까지 지워집니다. 기록 하나에서 값 하나를 구해 모든 구간에 씁니다.

### 실제 데이터로 해보기

> **데이터:** Hausdorff JM. *Gait in Parkinson's Disease* (v1.0.0). PhysioNet; 2008. [doi:10.13026/C24H3N](https://doi.org/10.13026/C24H3N), 라이선스 ODC-By 1.0. PhysioNet 표준 인용: Pollard T, et al. *Nature Health* (2026). [doi:10.1038/s44360-026-00096-z](https://doi.org/10.1038/s44360-026-00096-z). 신호는 100 Hz, 19열이고 18·19열이 왼발·오른발의 총 힘(N)입니다([Day 24](../../week-4/day-24.md)). 여기서는 평소 걷기의 첫 기록(`_01`)만 씁니다.

전체 zip 파일(약 302 MB)을 받아 `_01` 파일과 참가자 표만 풉니다. `-L`을 빼면 넘겨받는 주소를 따라가지 않아 빈 파일이 저장됩니다. 마지막 줄의 결과는 165여야 합니다.

```bash
mkdir -p data/gaitpdb
curl -L -o data/gaitpdb/gaitpdb.zip https://physionet.org/content/gaitpdb/get-zip/1.0.0/
unzip -q -o -j data/gaitpdb/gaitpdb.zip '*_01.txt' '*demographics.txt' -d data/gaitpdb
ls data/gaitpdb/*_01.txt | wc -l
```

**먼저 파일을 의심합니다.** 분할이 의미 있으려면 "ID가 다르면 다른 사람"이어야 합니다. 정말 그런지 확인합니다.

```python
import glob
import hashlib
import os

demo = pd.read_csv("data/gaitpdb/demographics.txt", sep="\t", usecols=range(20)).dropna(subset=["ID"])
files = {os.path.basename(p)[:6]: p for p in sorted(glob.glob("data/gaitpdb/*_01.txt"))}
print("demographics:", demo["ID"].str[2:4].value_counts().to_dict())
print("신호 파일  :", pd.Series(list(files)).str[2:4].value_counts().to_dict(), "| 파일이 없는 ID:", sorted(set(demo["ID"]) - set(files)))

digest = pd.Series({k: hashlib.sha256(open(p, "rb").read()).hexdigest() for k, p in files.items()})
print("내용이 똑같은 _01 파일:", [list(g.index) for _, g in digest.groupby(digest) if len(g) > 1])
print("키(Height) 범위:", demo.groupby("Study")["Height"].agg(["min", "max"]).to_dict("index"))

same = demo.assign(cm=np.where(demo["Height"] < 3, demo["Height"] * 100, demo["Height"]).round())
twins = same.dropna(subset=["cm", "Weight"]).groupby(["Group", "Gender", "Age", "cm", "Weight"])["ID"].agg(list)
print("성별·나이·키·체중이 모두 같은 ID:", [v for v in twins if len(v) > 1])
```

실행 결과(gaitpdb v1.0.0):

```text
demographics: {'Pt': 93, 'Co': 72, 'c0': 1}
신호 파일  : {'Pt': 93, 'Co': 72} | 파일이 없는 ID: ['Juc010']
내용이 똑같은 _01 파일: [['JuCo26', 'JuPt01']]
키(Height) 범위: {'Ga': {'min': 1.45, 'max': 1.95}, 'Ju': {'min': 150.0, 'max': 185.0}, 'Si': {'min': 1.53, 'max': 1.9}}
성별·나이·키·체중이 모두 같은 ID: [['JuCo21', 'SiCo16'], ['GaCo12', 'SiCo03']]
```

그냥 지나치면 결과를 망칠 수 있는 것이 네 가지 나옵니다.

- **`JuCo26_01`과 `JuPt01_01`은 내용이 완전히 같은 파일**입니다. 한쪽은 대조군, 한쪽은 PD군으로 적혀 있습니다. 어느 쪽이 맞는지 파일만으로는 알 수 없으므로 둘 다 뺍니다. PhysioNet이 공개한 `SHA256SUMS.txt`에도 두 파일의 값이 같게 적혀 있어, 내려받다 생긴 문제가 아닙니다.
- 전체 파일을 비교하면 `GaPt18_01`은 `GaPt17_02`와도 같습니다. 여기서는 `_01`만 풀었으므로 위 출력에는 나오지 않습니다. 두 사람이 같은 신호를 가진 셈이라 `GaPt18`을 뺍니다.
- `GaCo12`와 `SiCo03`, `JuCo21`과 `SiCo16`은 성별·나이·키·체중이 모두 같습니다. 신호는 서로 다르지만 **같은 사람이 두 연구에 참가했을 가능성**이 있습니다. 확인할 방법이 없으므로 조심하는 쪽을 택해 Si 쪽 두 명을 뺍니다. 확인된 사실이 아니라 추측에 근거한 결정이라고 적어 둡니다.
- 키의 단위가 연구마다 다릅니다. Ju는 cm, Ga와 Si는 m입니다. 표를 합쳐 쓸 때 반드시 맞춰야 합니다.

ID가 다르다는 것만 믿고 나눴다면 같은 신호가 학습과 평가에 함께 들어갈 수 있었습니다. 이 규칙은 **모델의 성능을 보기 전에** 정했습니다. 이제 신호를 읽습니다. 가장 짧은 기록이 40.34초이므로 모두 앞 40초만 써서, 기록의 길이가 단서가 되지 않게 합니다.

```python
EXCLUDE = {"JuCo26": "JuPt01과 파일이 똑같은데 군이 다름", "JuPt01": "JuCo26과 파일이 똑같은데 군이 다름",
           "GaPt18": "GaPt17의 두 번째 걷기(GaPt17_02)와 파일이 똑같음",
           "SiCo03": "GaCo12와 같은 사람일 수 있음", "SiCo16": "JuCo21과 같은 사람일 수 있음"}

rows, signals = [], []
for pid, path in files.items():
    if pid in EXCLUDE:
        continue
    d = np.loadtxt(path)
    assert d.shape[1] == 19 and np.isfinite(d).all() and len(d) >= 4000       # 19열, 결측 없음, 40초 이상
    force = d[:4000, 17:19].T                                                 # 18·19열 = 왼발·오른발 총 힘, 앞 40초
    force = force.reshape(2, -1, 2).mean(-1)                                  # 이웃한 두 표본 평균: 100 → 50 Hz
    signals.append(cut(force / force.sum(0).mean()))                          # 자기 기록으로 체중 정규화 → 5초 window
    rows.append({"participant_id": pid, "study": pid[:2], "is_pd": int(pid[2:4] == "Pt"), "seconds": len(d) / 100})
X_real, people = np.stack(signals).astype("float32"), pd.DataFrame(rows)
print("X_real:", X_real.shape, "| 기록 길이(초):", people["seconds"].min(), "–", people["seconds"].max())
print(pd.crosstab(people["study"], people["is_pd"], margins=True))
```

실행 결과:

```text
X_real: (160, 8, 2, 250) | 기록 길이(초): 40.34 – 263.66
is_pd   0   1  All
study
Ga     18  28   46
Ju     24  28   52
Si     27  35   62
All    69  91  160
```

160명(PD군 91명, 대조군 69명)이 남았습니다. 연구와 군의 비율을 함께 맞춰 나누고 저장합니다.

```python
strata = people["study"] + people["is_pd"].astype(str)                        # 연구 × 군 비율을 맞춰 나눈다
rest, test = train_test_split(people, test_size=0.2, stratify=strata, random_state=2026)
train, val = train_test_split(rest, test_size=0.25, stratify=strata[rest.index], random_state=2026)
people["split"] = "train"
people.loc[val.index, "split"] = "val"
people.loc[test.index, "split"] = "test"
people.to_csv("data/gaitpdb/splits.csv", index=False)
np.savez_compressed("data/gaitpdb/gait_windows.npz", X=X_real)                # 행 순서 = splits.csv의 행 순서
print(pd.crosstab(people["split"], [people["study"], people["is_pd"]]))
```

실행 결과:

```text
study  Ga      Ju      Si
is_pd   0   1   0   1   0   1
split
test    3   6   5   6   5   7
train  11  17  14  16  17  21
val     4   5   5   6   5   7
```

`data/` 폴더는 Git이 무시하므로 이 파일들은 공개 저장소에 올라가지 않습니다. `splits.csv`와 `gait_windows.npz`는 L3와 L4, L5에서 계속 씁니다.

마지막으로, 표에 적힌 체중으로 나누지 않고 **기록 자신의 평균**으로 나눈 이유를 확인합니다. 두 값이 같다면 비는 1이어야 합니다.

```python
kg = demo.set_index("ID")["Weight"]
total = pd.Series({k: np.loadtxt(p, usecols=(17, 18)).sum(1).mean() for k, p in files.items()})
ratio = (total / (kg * 9.81)).dropna()
print(f"두 발 합 평균 ÷ 체중(N): {len(ratio)}명, 중앙값 {ratio.median():.2f}, 범위 {ratio.min():.2f}–{ratio.max():.2f}")
```

실행 결과:

```text
두 발 합 평균 ÷ 체중(N): 162명, 중앙값 1.28, 범위 0.81–1.95
```

가운데 값이 1.28이고 0.81부터 1.95까지 흩어져 있습니다. 센서가 재는 힘이 실제 체중보다 전반적으로 크고 그 정도가 사람마다 다르다는 뜻입니다. 표의 체중으로 나누면 이 차이가 그대로 남아 또 다른 단서가 될 수 있습니다. 왜 이런 차이가 나는지(센서 보정, 신발, 착용 상태 등)는 이 파일만으로 알 수 없습니다.

## 퀴즈

**1.** 참가자 60명의 기록을 8구간씩 잘라 480개를 만들었습니다. 이 연구의 표본 수는?
- (a) 480
- (b) 60
- (c) 8
- (d) 겹침에 따라 다르다

<details><summary>정답 보기</summary>

**(b)**. 같은 사람의 구간들은 서로 닮아 있어 독립된 표본이 아닙니다. 신뢰구간도 참가자를 다시 뽑아 구해야 합니다.

</details>

**2.** 정답을 무작위로 뒤섞었는데 AUC가 0.78이 나왔습니다. 무엇을 의심합니까?
- (a) 모델이 아주 뛰어나다
- (b) 같은 사람의 구간이 학습과 평가에 함께 들어갔다
- (c) 학습률이 너무 작다
- (d) 구간이 너무 짧다

<details><summary>정답 보기</summary>

**(b)**. 배울 것이 없는 자료에서 점수가 나온다면 모델이 사람을 알아보고 있다는 뜻입니다. 정답 뒤섞기는 누수를 찾는 좋은 점검입니다.

</details>

**3.** 체중 정규화 값은 평가 참가자의 기록에서 구해도 되는데, 표준화의 평균은 왜 안 됩니까? (단답)

<details><summary>정답 보기</summary>

체중 정규화는 그 사람 자신의 기록만으로 계산하므로, 처음 보는 사람이 한 명만 와도 똑같이 할 수 있습니다. 표준화의 평균은 여러 사람을 모아 구하는 값이라, 평가 참가자를 넣으면 평가 집단의 정보가 학습에 새어 들어갑니다.

</details>

**4.** `(32, 2, 250)`에서 2는 무엇입니까?
- (a) 군의 수
- (b) 참가자 수
- (c) 왼발과 오른발, 즉 channel 수
- (d) 구간 길이

<details><summary>정답 보기</summary>

**(c)**. 순서는 `(batch, channel, time)`입니다. 구간 32개, 두 발, 250표본(50 Hz × 5초)을 뜻합니다.

</details>

**5.** 두 ID의 파일이 바이트까지 똑같고 군만 다르게 적혀 있었습니다. 성능이 더 잘 나오는 쪽만 남겨도 될까요? (단답)

<details><summary>정답 보기</summary>

안 됩니다. 결과를 보고 자료를 고르는 일이 되어 성능이 부풀려집니다. 어느 쪽이 맞는지 알 수 없으면 둘 다 빼고, 그 이유와 규칙을 결과를 보기 전에 적어 둡니다.

</details>

## 오늘의 산출물 체크리스트
- [ ] `notebooks/advanced/L/L2_windows_dataset.ipynb`: 예시 1–3과 직접 해보기 실행.
- [ ] `splits.csv`: 한 참가자가 한 줄이고, 학습·검증·평가 가운데 하나만 적혀 있다.
- [ ] 정규화 평균과 표준편차를 학습 참가자에서만 구했고, 검증·평가의 표준편차가 1에서 조금 벗어나는 것을 확인했다.
- [ ] 한 묶음의 모양이 `(32, 2, 250)`이다.
- [ ] (실제 데이터) `data/gaitpdb/splits.csv`와 `gait_windows.npz`를 저장했고, 뺀 참가자 5명과 이유를 적었다.

## 더 읽을거리
- PyTorch 튜토리얼: [Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)
- scikit-learn 문서: [Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)의 grouped data 절
- Saeb S, et al. (2017). The need to approximate the use-case in clinical machine learning. *GigaScience* 6(5). [doi:10.1093/gigascience/gix019](https://doi.org/10.1093/gigascience/gix019). 구간 단위로 나눈 연구와 참가자 단위로 나눈 연구를 비교합니다.

---
[← 이전](day-L1.md) · [코스 지도](../../../README.md) · [다음 →](day-L3.md)
