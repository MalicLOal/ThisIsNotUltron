# ============================================================
# 밤샘 실험 3탄: 아직 안 해 본 실험 전부 (v7을 만들기 전 마지막 점검)
#
#   실험 1. CNN과 정면 승부   : 줄무늬 눈 구 vs 작은 CNN. 둘 다 20바퀴, 코사인, 시드 5개 (MNIST, Fashion)
#   실험 2. 흔들린 이미지     : 실험 1에서 학습한 모델에 2·4칸 옮긴 / 15° 돌린 / 잡음 섞은 시험 이미지를 보여 줌
#   실험 3. 작은 크기         : 노드 320개 구(약 1.1만 개) vs 같은 크기 CNN vs 같은 크기 MLP
#   실험 4. 적은 데이터       : 학습 이미지 1천 장 / 5천 장만으로 배웠을 때
#   실험 5. 하나의 입구       : 이미지 전용 눈 없이, "위치표 + 값"을 받는 범용 입구로 이미지를 볼 때 얼마나 잃는지
#   실험 6. 순서 MNIST        : 이미지를 한 줄씩 28걸음에 넣어서, 앞 줄을 기억해야 맞히는 과제 (언어로 가기 위한 기억력 시험)
#                               즉시 학습 / 짧은 되감기 / 끝까지 되감기 비교 + 같은 크기 LSTM(순서 처리 표준 모델)
#
# 맨 끝에는 실험마다 "의미 있음 기준"을 넘었는지 자동 판정표가 나와요.
#
# 실행: 저장소 폴더 안에서  python run_overnight3.py
# 결과: result_overnight3.txt (실험 하나 끝날 때마다 표 추가), progress_log.txt (모델 하나 끝날 때마다 한 줄)
# 예상 시간: 자취방 GPU 약 3~4시간, Colab T4 약 9~11시간
# ============================================================

import os                            # 파일 확인, 환경 변수
import math                          # 원주율, 로그
import time                          # 시간 재기
import traceback                     # 오류 내용 출력
import torch                         # PyTorch 본체
import torch.nn as nn                # 신경망 부품
import torch.nn.functional as F      # 오차 계산, 이미지 돌리기
try:                                 # 저장소 폴더가 아닌 곳(예전 파일이 있는 홈 폴더 등)에서 실행했는지 확인
    from test_v6_3_efficiency import save_progress as _check   # 최신 파일에만 있는 기능
except ImportError:                  # 없으면 예전 파일을 불러온 것
    raise SystemExit('\n[안내] 예전 버전 파일을 불러왔어요. 저장소 폴더에서 실행하세요:\n'
                     '  cd ~\\ThisIsNotUltron\n  git pull\n  python run_overnight3.py\n')
import field_net_v6_3 as M           # 노드 수 설정, MLP
import field_net_v6_6 as V6          # v6.6 (흥분/억제 분리 + 즉시 학습)
from run_overnight2 import train_eval, gabor_net, get_data, set_nodes, small_cnn, SMOKE   # 2탄에서 만든 도구들
from test_v6_3_efficiency import table, save_progress   # 정리 표, 진행 기록

# --- 설정 ---
SEEDS = [0, 1, 2]                    # 기본 시드 3개
SEEDS_MAIN = [0, 1, 2, 3, 4]         # 정면 승부(실험 1)는 시드 5개
LONG = 20                            # 오래 학습할 때 바퀴 수
SEQ_EPOCHS = 10                      # 순서 MNIST 학습 바퀴 수 (걸음이 32개라 오래 걸려서 10바퀴)
EXTRA = 4                            # 순서 MNIST: 28줄을 다 넣은 뒤 생각할 시간(걸음) 몇 번 더 줄지
RUN = {1: True, 3: True, 4: True, 5: True, 6: True}   # 실험별 켜기/끄기 (실험 2는 실험 1 안에서 같이 돎)
SAVE_AS = 'result_overnight3.txt'    # 표를 덧붙일 파일
if SMOKE:                            # 코드 점검 모드 (OVERNIGHT_SMOKE=1): 아주 짧게
    SEEDS, SEEDS_MAIN, LONG, SEQ_EPOCHS = [0], [0, 1], 1, 1


# ============================================================
# 0. 비교 모델들
# ============================================================
def tiny_cnn():
    # 노드 320개 구(10,902개)와 같은 크기의 CNN: 필터 수를 줄인 작은 CNN (10,896개)
    return nn.Sequential(
        nn.Conv2d(1, 4, 3), nn.ReLU(), nn.MaxPool2d(2),      # 필터 4개: 28→26→13
        nn.Conv2d(4, 8, 3), nn.ReLU(), nn.MaxPool2d(2),      # 필터 8개: 13→11→5
        nn.Flatten(),                                        # 8 x 5 x 5 = 200개
        nn.Linear(200, 50), nn.ReLU(),                       # 은닉층 50개
        nn.Linear(50, 10))                                   # 답 10개


class SeqLSTM(nn.Module):
    # 순서 MNIST 비교용 LSTM (순서 있는 데이터를 처리하는 표준 모델). 은닉 90개 → 파라미터 약 43,750개 (v6.6 구와 비슷)
    def __init__(self, hidden=90):
        super().__init__()
        self.lstm = nn.LSTM(28, hidden, batch_first=True)    # 한 걸음에 한 줄(28픽셀)씩 받음
        self.out = nn.Linear(hidden, 10)                     # 마지막 기억으로 답

    def forward(self, x):
        rows = x.view(x.shape[0], 28, 28)                    # (이미지 수, 줄 28개, 픽셀 28개)
        h, _ = self.lstm(rows)                               # 줄을 차례로 읽음
        return self.out(h[:, -1])                            # 마지막 줄까지 읽은 뒤의 상태로 답


# ============================================================
# 0. 새 구 모델: 하나의 입구 (v7 후보)
# ============================================================
class UniversalNet(V6.SphereFieldNet):
    # v6.6 구에서 "이미지 전용 눈"을 빼고 "범용 입구"를 단 모델
    #   입력 하나하나는 "위치표(tags) + 값"을 가진 점. 이미지면 위치표 = 픽셀의 (가로, 세로), 순서 MNIST면 = 픽셀의 가로 위치
    #   노드마다 위치표 공간에 덩어리 K개를 갖고, 덩어리마다 세기(+/-)를 배움
    #   K=2면 "+ 덩어리 옆에 - 덩어리"를 스스로 만들어 경계를 보는 법을 배울 수 있음 (줄무늬를 미리 넣어 주지 않음)

    def __init__(self, K=2, tags=None, **kw):
        kw.setdefault('gabor', False)                        # 줄무늬 눈은 안 씀
        super().__init__(**kw)                               # v6.6 그대로 만들기
        n = self.n                                           # 노드 수
        if tags is None:
            tags = self.pix                                  # 위치표를 안 주면 이미지 픽셀 위치 (784 x 2)
        self.register_buffer('tags', tags)                   # 입력 점들의 위치표 (입력 수 x 위치표 차원)
        D = tags.shape[1]                                    # 위치표 차원 (이미지 2, 순서 MNIST 1)
        if D == 2:
            start = self.eye_c.detach()                      # 이미지면 기존 눈과 같은 자리에서 시작
        else:
            start = torch.rand(n, D) * 2 - 1                 # 그 밖에는 -1~1 사이 무작위 자리
        centers = start[:, None, :].repeat(1, K, 1)          # 덩어리 K개를 같은 자리에 놓고
        centers[:, 1:] += 0.1 * torch.randn(n, K - 1, D)     # 두 번째부터는 살짝 옆으로 밀어 둠
        self.u_c = nn.Parameter(centers)                     # 덩어리 중심 (n x K x D)
        self.u_r = nn.Parameter(torch.full((n, K, D), math.log(0.15)) + 0.2 * torch.randn(n, K, D))   # 덩어리 크기(log), 차원마다 따로
        self.u_a = nn.Parameter(torch.randn(n, K) * 0.5)     # 덩어리 세기 (+면 그 자리가 밝을 때 켬, -면 끔)
        for name in ['eye_c', 'eye_r', 'eye_ang', 'eye_amp', 'eye_freq', 'eye_phase']:
            delattr(self, name)                              # 이미지 전용 눈의 값들은 지움 (파라미터 수도 정확해짐)

    def eye_weight(self):
        # 입력 점 → 노드 연결 세기 (입력 수 x 노드 수)
        r2 = torch.exp(2 * self.u_r.clamp(math.log(0.03), math.log(1.0)))   # 덩어리 크기 제곱 (범위 제한)
        diff = self.tags[:, None, None, :] - self.u_c[None]  # 점과 덩어리 중심의 차이 (입력 x n x K x D)
        g = torch.exp(-(diff.pow(2) / (2 * r2[None])).sum(-1))   # 종 모양: 가까울수록 1 (입력 x n x K)
        return (g * self.u_a[None]).sum(-1)                  # 덩어리별 세기를 곱해서 더함 (입력 x n)


class SeqNet(UniversalNet):
    # 순서 MNIST용 구: 걸음마다 이미지 한 줄(28픽셀)씩 넣고, 다 넣은 뒤 EXTRA걸음 더 생각한 다음 답
    #   trunc: 과거로 몇 걸음까지 되감아 배울지. 1 = 즉시 학습(매 걸음 끊음), 8 = 8걸음마다 끊음, 0 = 끝까지 되감기

    def __init__(self, trunc=1, **kw):
        tags = torch.linspace(-1, 1, 28)[:, None]            # 한 줄 안 픽셀 28개의 가로 위치 (28 x 1)
        super().__init__(tags=tags, steps=28 + EXTRA, **kw)  # 걸음 수 = 줄 28개 + 생각할 시간
        self.trunc = trunc                                   # 되감기 길이

    def forward(self, x, record=False):
        b = x.shape[0]
        rows = x.view(b, 28, 28)                             # (이미지 수, 줄, 픽셀)
        W = self.eye_weight()                                # 한 줄 → 노드 연결 (28 x n)
        gain = 2 * torch.sigmoid(self.gain_raw)              # 증폭률
        brake = torch.exp(self.brake_raw)                    # 브레이크
        keep = torch.sigmoid(self.recover_raw)               # 피로 유지 비율
        hold = torch.sigmoid(self.hold_raw)                  # 이전 상태 유지 비율
        w_wide, w_narrow = self.weight(1.0), self.weight(0.5)   # 넓은 장, 좁은 장
        s = torch.zeros(b, self.n, device=x.device)          # 노드 상태
        tired = torch.zeros_like(s)                          # 피로도
        states = []
        for t in range(self.steps):
            if self.trunc and t % self.trunc == 0:           # 정해진 걸음마다 과거와의 연결을 끊음 (trunc=0이면 안 끊음)
                s, tired = s.detach(), tired.detach()
            drive = rows[:, t] @ W if t < 28 else 0          # 이번 걸음에 들어오는 줄 (다 넣은 뒤엔 입력 없음)
            mix = tired / (1 + tired)                        # 피곤할수록 좁은 장
            spread = (s * (1 - mix)) @ w_wide + (s * mix) @ w_narrow   # 이웃에게서 받은 신호
            u = gain * spread + drive + self.bias - brake * tired      # 받은 신호 + 입력 + 기본값 - 피로
            fire = torch.tanh(F.relu(u))                     # 새로 켜지는 정도
            s = hold * s + (1 - hold) * fire                 # 이전 상태 일부 유지 → 이게 기억이 됨
            tired = keep * tired + fire                      # 피로 쌓기
            states.append(s)
        w = torch.softmax(self.step_w, 0)                    # 걸음별 비중 (학습으로 뒤쪽 걸음을 중요하게 볼 수 있음)
        avg = (w[:, None, None] * torch.stack(states)).sum(0)
        out = self.readout(avg)                              # 답
        return (out, [st.detach() for st in states]) if record else out


# ============================================================
# 0. 흔들린 이미지 만들기 (실험 2)
# ============================================================
def shift(x, k, g):
    # 이미지마다 8방향 중 하나로 k칸 옮김 (밀려난 자리는 검게)
    dirs = torch.tensor([[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]])   # 8방향
    pick = torch.randint(0, 8, (x.shape[0],), generator=g)   # 이미지마다 방향 하나
    out = torch.zeros_like(x)
    for d in range(8):
        idx = (pick == d).nonzero().flatten()                # 이 방향으로 옮길 이미지들
        if len(idx) == 0:
            continue
        dy, dx = (dirs[d] * k).tolist()                      # 옮길 칸 수 (세로, 가로)
        moved = torch.roll(x[idx], shifts=(dy, dx), dims=(2, 3))   # 통째로 굴려 옮기고
        if dy > 0: moved[:, :, :dy] = 0                      # 반대편에서 넘어온 부분은 지움
        if dy < 0: moved[:, :, dy:] = 0
        if dx > 0: moved[:, :, :, :dx] = 0
        if dx < 0: moved[:, :, :, dx:] = 0
        out[idx] = moved
    return out


def rotate(x, deg, g):
    # 이미지마다 +deg° 또는 -deg°로 돌림
    sign = torch.randint(0, 2, (x.shape[0],), generator=g).float() * 2 - 1   # 방향 (+1 또는 -1)
    a = sign * math.radians(deg)                             # 돌릴 각도
    theta = torch.zeros(x.shape[0], 2, 3)                    # 회전 행렬 (이미지마다)
    theta[:, 0, 0], theta[:, 0, 1] = torch.cos(a), -torch.sin(a)
    theta[:, 1, 0], theta[:, 1, 1] = torch.sin(a), torch.cos(a)
    grid = F.affine_grid(theta, x.shape, align_corners=False)   # 돌린 좌표
    return F.grid_sample(x, grid, align_corners=False)       # 그 좌표에서 픽셀 가져오기


def noise(x, sigma, g):
    # 잡음 섞기 (밝기 0~1 범위 유지)
    return (x + sigma * torch.randn(x.shape, generator=g)).clamp(0, 1)


CORRUPT = [('2칸 이동', lambda x, g: shift(x, 2, g)), ('4칸 이동', lambda x, g: shift(x, 4, g)),
           ('15° 회전', lambda x, g: rotate(x, 15, g)), ('잡음 0.2', lambda x, g: noise(x, 0.2, g))]


def robust_eval(model, test):
    # 흔들린 시험 이미지에서의 정확도 (모든 모델이 똑같이 흔들린 이미지를 보도록 매번 같은 시드)
    dev = next(model.parameters()).device                   # 모델이 있는 장치
    model.eval()
    res = {}
    for name, fn in CORRUPT:
        g = torch.Generator().manual_seed(123)               # 흔들기 무작위값 고정
        correct = 0
        with torch.no_grad():
            for x, y in test:
                xx = fn(x, g)                                # 흔든 이미지
                correct += (model(xx.to(dev)).argmax(1).cpu() == y).sum().item()
        res[name] = correct / len(test.dataset)
    return res


# ============================================================
# 0. 공통 도구
# ============================================================
def compare(results, name, make_model, train, test, epochs=LONG, nodes=1280, seeds=None, cosine=True, after=None):
    # 시드만 바꿔 여러 번 학습. after(model, test)가 있으면 학습 직후 추가 평가 (흔들린 이미지 등)
    seeds = seeds or SEEDS
    accs, secs, extras, p = [], [], [], 0
    for seed in seeds:
        torch.manual_seed(seed)                              # 무작위 출발점 고정
        set_nodes(nodes)                                     # 노드 수
        try:
            model = make_model()                             # 모델 만들기
            t0 = time.time()
            p, acc = train_eval(model, train, test, epochs, cosine=cosine)   # 학습 + 평가 (기본: 코사인 학습률)
            secs.append(time.time() - t0)
            if after:
                extras.append(after(model, test))            # 추가 평가
        except Exception:                                    # 오류가 나면 이 모델만 건너뜀
            print(f'  {name} seed={seed}: 오류 → 이 모델은 건너뜀')
            traceback.print_exc()
            results.append({'name': name, 'params': p, 'accs': None})
            save_progress(f'{name} | 오류로 건너뜀')
            return
        finally:
            set_nodes(1280)                                  # 노드 수 원래대로
            if torch.cuda.is_available():
                torch.cuda.empty_cache()                     # GPU 메모리 비우기
        accs.append(acc)
        print(f'  {name} seed={seed}: {acc:.4f}  ({secs[-1] / 60:.1f}분)')
    mean = sum(accs) / len(accs)
    sd = (sum((a - mean) ** 2 for a in accs) / len(accs)) ** 0.5   # 시드별 흩어짐
    r = {'name': name, 'params': p, 'accs': accs, 'mean': mean, 'sd': sd,
         'min': min(accs), 'max': max(accs), 'sec': sum(secs) / len(secs)}
    if extras:                                               # 추가 평가는 시드 평균으로
        r['extra'] = {k: sum(e[k] for e in extras) / len(extras) for k in extras[0]}
    results.append(r)
    print(f'{name} | 파라미터 {p:,} | 평균 {mean:.4f} | 범위 {min(accs):.4f} ~ {max(accs):.4f}\n')
    save_progress(f'{name} | 파라미터 {p:,} | 평균 {mean:.4f} | 범위 {min(accs):.4f} ~ {max(accs):.4f} | 시드별 '
                  + ' '.join(f'{a:.4f}' for a in accs))


def find(results, name):
    # 결과 목록에서 이름으로 찾기 (없거나 오류면 None)
    for r in results:
        if r['name'] == name and r['accs'] is not None:
            return r
    return None


def verdict(a, b):
    # a가 b를 이겼는지: 범위가 안 겹치게 높으면 이김, 안 겹치게 낮으면 짐, 겹치면 비김
    if a is None or b is None:
        return '결과 없음'
    if a['min'] > b['max']:
        return '이김'
    if a['max'] < b['min']:
        return '짐'
    return '비김'


def spread_line(results):
    # 표 아래 "흩어짐" 한 줄
    return '흩어짐(표준편차): ' + ' / '.join(f'{r["name"]} {r["sd"]:.4f}' for r in results if r['accs'] is not None)


ALL_TABLES = []                      # 이번 실행의 표 모음
VERDICTS = []                        # 판정표에 들어갈 줄들


def save_table(text):
    # 표를 화면에 보여 주고 파일에 덧붙임 (드라이브가 있으면 드라이브에도)
    ALL_TABLES.append(text)
    print('\n' + text + '\n')
    targets = [SAVE_AS] + (['/content/drive/MyDrive/' + SAVE_AS] if os.path.isdir('/content/drive/MyDrive') else [])
    for path in targets:
        with open(path, 'a', encoding='utf-8') as f:
            f.write(text + '\n\n')


def subset_loader(train, size):
    # 학습 데이터에서 앞쪽 size장만 쓰는 데이터 묶음 (모든 모델이 같은 이미지를 씀)
    g = torch.Generator().manual_seed(0)                     # 어떤 이미지를 고를지 고정
    idx = torch.randperm(len(train.dataset), generator=g)[:size]   # 무작위로 size장 고르기
    sub = torch.utils.data.Subset(train.dataset, idx.tolist())
    return torch.utils.data.DataLoader(sub, batch_size=128, shuffle=True)


GABOR = '구: 줄무늬 눈'               # 실험에서 공통으로 쓰는 이름들
CNN = '작은 CNN'


# ============================================================
# 실험들
# ============================================================
def exp1_head_to_head():
    # 실험 1 + 2. 정면 승부와 흔들린 이미지
    for ds in ['FashionMNIST', 'MNIST']:
        train, test = get_data(ds)
        res = []
        kw = dict(seeds=SEEDS_MAIN, after=robust_eval)       # 시드 5개 + 흔들린 이미지 평가
        compare(res, CNN, small_cnn, train, test, **kw)
        compare(res, GABOR, gabor_net(3.0), train, test, **kw)
        compare(res, 'MLP h=61', lambda: M.small_mlp(61), train, test, **kw)
        v = verdict(find(res, GABOR), find(res, CNN))
        save_table(table(f'실험 1. CNN과 정면 승부 ({ds}, {LONG}바퀴, 코사인, 시드 {len(SEEDS_MAIN)}개)', res, CNN,
                         [spread_line(res),
                          '구: 줄무늬 눈 = v6.6 (노드 1,280개, 12걸음, 즉시 학습) + 줄무늬 시작 3 + 물결 위치 무작위',
                          '참고 (2탄, 같은 조건): CNN Fashion 0.9055 / MNIST 0.9909, 덩어리 눈 구 Fashion 0.8846 / MNIST 0.9861',
                          f'판정: 구 vs CNN = {v} (의미 있음 기준: 비김 이상)']))
        VERDICTS.append(f'1. 정면 승부 ({ds}): 구 vs CNN = {v}')
        # --- 실험 2. 흔들린 이미지 표 ---
        lines = ['=' * 104, f' 실험 2. 흔들린 이미지 ({ds}, 실험 1에서 학습한 모델, 시드 평균)', '=' * 104,
                 ' 모델            | 원본    | ' + ' | '.join(f'{n:8s}' for n, _ in CORRUPT), '-' * 104]
        drops = {}
        for r in res:
            if r['accs'] is None or 'extra' not in r:
                continue
            e = r['extra']
            lines.append(f' {r["name"]:15s} | {r["mean"]:.4f}  | ' + ' | '.join(
                f'{e[n]:.4f} ({e[n] - r["mean"]:+.3f})' for n, _ in CORRUPT))
            drops[r['name']] = {n: e[n] - r['mean'] for n, _ in CORRUPT}   # 원본보다 얼마나 떨어졌나
        lines.append('-' * 104)
        lines.append(' 괄호 = 원본보다 떨어진 정도 (0에 가까울수록 흔들림에 강함)')
        if GABOR in drops and CNN in drops:
            better = [n for n, _ in CORRUPT if drops[GABOR][n] > drops[CNN][n] + 0.005]   # 구가 0.5%p 이상 덜 떨어진 조건
            lines.append(f' 판정: 구가 CNN보다 덜 떨어진 조건 = {", ".join(better) if better else "없음"} (의미 있음 기준: 하나 이상)')
            VERDICTS.append(f'2. 흔들린 이미지 ({ds}): 구가 덜 떨어진 조건 = {", ".join(better) if better else "없음"}')
        lines.append('=' * 104)
        save_table('\n'.join(lines))


def exp3_small():
    # 실험 3. 작은 크기 (약 1.1만 개끼리)
    for ds in ['FashionMNIST', 'MNIST']:
        train, test = get_data(ds)
        res = []
        compare(res, '작은 CNN (1.1만)', tiny_cnn, train, test)
        compare(res, '구 320개: 줄무늬 눈', gabor_net(3.0), train, test, nodes=320)
        compare(res, 'MLP h=14', lambda: M.small_mlp(14), train, test)
        v = verdict(find(res, '구 320개: 줄무늬 눈'), find(res, '작은 CNN (1.1만)'))
        save_table(table(f'실험 3. 작은 크기 ({ds}, {LONG}바퀴, 코사인)', res, '작은 CNN (1.1만)',
                         [spread_line(res),
                          '작은 CNN (1.1만) = 필터 4·8개 + 은닉층 50개, 10,896개 / 구 320개 = 약 1.1만 개 / MLP h=14 = 11,140개',
                          '참고 (2탄): 덩어리 눈 구 320개 Fashion 0.8720 / MNIST 0.9830',
                          f'판정: 구 vs 같은 크기 CNN = {v} (의미 있음 기준: 이김)']))
        VERDICTS.append(f'3. 작은 크기 ({ds}): 구 vs 같은 크기 CNN = {v}')


def exp4_few_data():
    # 실험 4. 적은 데이터: 1천 장 / 5천 장 (학습 횟수가 너무 적지 않게 바퀴 수를 늘림)
    for ds in ['FashionMNIST', 'MNIST']:
        train, test = get_data(ds)
        gaps = []
        for size, ep in [(1000, 100), (5000, 40)]:           # (장 수, 바퀴 수): 둘 다 약 800~1,600번 배움
            sub = subset_loader(train, min(size, len(train.dataset)))
            ep = 1 if SMOKE else ep
            res = []
            compare(res, CNN, small_cnn, sub, test, epochs=ep)
            compare(res, GABOR, gabor_net(3.0), sub, test, epochs=ep)
            compare(res, '구: 범용 입구 2', lambda: UniversalNet(K=2), sub, test, epochs=ep)
            compare(res, 'MLP h=61', lambda: M.small_mlp(61), sub, test, epochs=ep)
            g, c = find(res, GABOR), find(res, CNN)
            if g and c:
                gaps.append((size, g['mean'] - c['mean']))   # 구 - CNN 차이
            save_table(table(f'실험 4. 적은 데이터 ({ds}, 학습 {size:,}장, {ep}바퀴, 코사인)', res, CNN,
                             [spread_line(res), f'판정: 구 vs CNN = {verdict(g, c)}']))
        if gaps:
            trend = ' → '.join(f'{s:,}장 {d:+.4f}' for s, d in gaps)   # 데이터가 적을 때 차이가 어떻게 변하나
            VERDICTS.append(f'4. 적은 데이터 ({ds}): 구-CNN 차이 {trend} (의미 있음 기준: 데이터가 적을수록 구가 유리)')


def exp5_universal():
    # 실험 5. 하나의 입구: 이미지 전용 눈 없이 얼마나 잃는지
    for ds in ['FashionMNIST', 'MNIST']:
        train, test = get_data(ds)
        res = []
        compare(res, GABOR, gabor_net(3.0), train, test)
        compare(res, '구: 범용 입구 1 (덩어리 1개)', lambda: UniversalNet(K=1), train, test)
        compare(res, '구: 범용 입구 2 (덩어리 2개)', lambda: UniversalNet(K=2), train, test)
        compare(res, '구: 범용 입구 3 (덩어리 3개)', lambda: UniversalNet(K=3), train, test)
        g = find(res, GABOR)
        best = max([r for r in res if r['accs'] and r['name'] != GABOR], key=lambda r: r['mean'], default=None)
        lost = f'{best["mean"] - g["mean"]:+.4f} ({best["name"]})' if g and best else '결과 없음'
        save_table(table(f'실험 5. 하나의 입구 ({ds}, {LONG}바퀴, 코사인)', res, GABOR,
                         [spread_line(res),
                          '범용 입구 = 입력을 "위치표 + 값"으로 받고, 노드마다 위치표 공간에 덩어리 K개(세기 +/-)를 배움. 이미지용 가정(줄무늬) 없음',
                          '덩어리 2개 이상이면 "+ 옆에 -"를 스스로 만들어 경계를 볼 수 있는지가 관심사',
                          f'가장 좋은 범용 입구가 줄무늬 눈보다 {lost}']))
        VERDICTS.append(f'5. 하나의 입구 ({ds}): 줄무늬 눈 대비 {lost} (0에 가까울수록 범용으로 가도 잃는 게 적음)')


def exp6_sequential():
    # 실험 6. 순서 MNIST: 기억력 시험
    train, test = get_data('MNIST')
    res = []
    kw = dict(epochs=SEQ_EPOCHS)
    compare(res, 'LSTM (순서 표준)', SeqLSTM, train, test, **kw)
    compare(res, '구: 즉시 학습', lambda: SeqNet(trunc=1), train, test, **kw)
    compare(res, '구: 8걸음 되감기', lambda: SeqNet(trunc=8), train, test, **kw)
    compare(res, '구: 끝까지 되감기', lambda: SeqNet(trunc=0), train, test, **kw)
    best = max([r for r in res if r['accs'] and r['name'].startswith('구')], key=lambda r: r['mean'], default=None)
    v = verdict(best, find(res, 'LSTM (순서 표준)'))
    save_table(table(f'실험 6. 순서 MNIST (한 줄씩 28걸음 + 생각 {EXTRA}걸음, {SEQ_EPOCHS}바퀴, 코사인)', res, 'LSTM (순서 표준)',
                     [spread_line(res),
                      '구 = v6.6 + 범용 입구 2 (한 줄 28픽셀의 가로 위치가 위치표). 앞 줄을 기억해야 숫자를 맞힐 수 있음',
                      '즉시 학습 = 매 걸음 과거와 끊음 (지금 방식) / 8걸음 되감기 / 끝까지 되감기 = 32걸음 전부 되감음',
                      '참고: 한 번에 다 본 MNIST는 구 0.98 이상. 이보다 많이 낮으면 기억을 못 하는 것',
                      f'판정: 가장 좋은 구 ({best["name"] if best else "-"}) vs LSTM = {v}']))
    inst, full = find(res, '구: 즉시 학습'), find(res, '구: 끝까지 되감기')
    gap = f'{full["mean"] - inst["mean"]:+.4f}' if inst and full else '결과 없음'
    VERDICTS.append(f'6. 순서 MNIST: 가장 좋은 구 vs LSTM = {v} / 끝까지 되감기 - 즉시 학습 = {gap} (클수록 기억에 되감기가 필요)')


# ============================================================
# 실행
# ============================================================
if __name__ == '__main__':
    t_all = time.time()
    with open(SAVE_AS, 'a', encoding='utf-8') as f:          # 시작 시각 기록
        f.write(f'##### 밤샘 실험 3탄 시작: {time.strftime("%Y-%m-%d %H:%M")} {"(점검 모드)" if SMOKE else ""}\n\n')
    for num, fn in [(1, exp1_head_to_head), (3, exp3_small), (4, exp4_few_data), (5, exp5_universal), (6, exp6_sequential)]:
        if not RUN[num]:
            continue
        print(f'\n########## 실험 {num} 시작 ##########\n')
        try:
            fn()
        except Exception:                                    # 실험 전체가 멈춰도 다음 실험으로
            print(f'실험 {num} 도중 오류 → 다음 실험으로 넘어감')
            traceback.print_exc()
            save_table(f'실험 {num}: 오류로 중단됨 (화면의 오류 메시지를 확인)')
    total = (time.time() - t_all) / 60
    judge = '\n'.join(['=' * 104, ' 판정 요약 (CNN 대안으로서 의미가 있는가 + 범용으로 갈 수 있는가)', '=' * 104]
                      + [' ' + v for v in VERDICTS] + ['=' * 104])
    save_table(judge)                                        # 판정표도 파일에 저장
    print('\n\n' + '#' * 104 + '\n 이번 실행 결과 전체 요약\n' + '#' * 104)   # 맨 끝: 이번 실행의 표 전부
    for t in ALL_TABLES:
        print('\n' + t)
    print(f'\n모든 실험 끝 ({total:.0f}분). 결과는 {SAVE_AS}에 모여 있어요.')
    with open(SAVE_AS, 'a', encoding='utf-8') as f:
        f.write(f'##### 밤샘 실험 3탄 끝: {time.strftime("%Y-%m-%d %H:%M")} (총 {total:.0f}분)\n\n')
