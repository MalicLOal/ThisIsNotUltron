# ============================================================
# 밤샘 실험 6탄: v7 ("감각은 겉에, 기억은 속에") 확인 실험
#
# 지금까지의 벽: 순서 MNIST에서 v6.6 구가 같은 크기 LSTM에 짐 (0.9565 vs 0.9877) → 기억이 약함 → 언어로 못 감
# v7이 이 벽을 넘는지, 넘는다면 무엇 덕분인지 확인하는 실험 (중요한 순서대로 실행)
#
#   A. 기억 시험 1: 순서 MNIST (한 줄씩 28걸음)  — v7 vs 같은 크기 LSTM (v6.6 결과는 3탄 값을 참고로 씀)
#   B. 기억 거리 시험: 기호 하나를 보여 주고 방해 기호 5 / 15 / 30개 뒤에 처음 기호 맞히기
#                     → 기억이 몇 걸음까지 가는지 (찍으면 12.5%)
#   C. 언어 첫걸음: 영어 글자 단위로 다음 글자 맞히기 (Tiny Shakespeare)
#                  v7 vs 같은 크기 LSTM vs 같은 크기 작은 트랜스포머. 점수 = 글자당 비트(bpc, 낮을수록 좋음)
#                  끝에 모델마다 직접 쓴 글 200자도 보여 줌
#   D. 이미지 유지: Fashion-MNIST에서 v7이 v6.6만큼 하는지 (기억 장치를 달고 이미지를 잃으면 안 됨)
#   E. 빼기 실험: 순서 MNIST에서 잊는 속도 / 문 / 연결 흔적을 하나씩 끄기 → 무엇이 효과를 냈는지
#
# 맨 끝에는 판정 요약과 "다음에 무엇을 할지" 자동 안내가 나와요.
#
# 실행: 저장소 폴더 안에서  python run_overnight6.py
# 결과: result_overnight6.txt (실험 하나 끝날 때마다 표 추가), progress_log.txt (모델 하나 끝날 때마다 한 줄)
# 예상 시간: 자취방 GPU 약 2시간 (아직 실제로 재 보지 않은 추정값)
# 점검: OVERNIGHT_SMOKE=1 python run_overnight6.py  → 가짜 데이터로 몇 분 안에 코드만 점검
# ============================================================

import os                            # 파일 확인
import math                          # 로그
import time                          # 시간 재기
import traceback                     # 오류 내용 출력
import urllib.request                # 글 데이터 내려받기
import torch                         # PyTorch 본체
import torch.nn as nn                # 신경망 부품
import torch.nn.functional as F      # 오차 계산
try:                                 # 저장소 폴더가 아닌 곳에서 실행했는지 확인
    from field_net_v7 import SeqV7, CopyV7, CharV7, ImageV7
except ImportError:
    raise SystemExit('\n[안내] 예전 버전 파일을 불러왔어요. 저장소 폴더에서 실행하세요:\n'
                     '  cd ~\\ThisIsNotUltron\n  git pull\n  python run_overnight6.py\n')
from run_overnight2 import get_data, set_nodes, SMOKE      # 데이터, 노드 수 바꾸기, 점검 모드
from run_overnight3 import compare, find, verdict, spread_line, SeqLSTM   # 3탄 도구 (시드 반복 학습, 판정 등)
from test_v6_3_efficiency import table, save_progress      # 정리 표, 진행 기록
from field_net_v6_3 import pad                             # 한글 폭을 맞춰 칸 채우기

# --- 설정 ---
SEEDS = [0, 1, 2]                    # 기본 시드 3개
SEEDS_SHORT = [0, 1]                 # 오래 걸리는 실험(빼기, 기억 거리, 언어)은 시드 2개
SEQ_EPOCHS = 10                      # 순서 MNIST 학습 바퀴 (3탄과 같음)
IMG_EPOCHS = 20                      # 이미지 학습 바퀴 (3탄과 같음)
COPY_DIST = [5, 15, 30]              # B: 방해 기호 개수 (= 기억해야 하는 거리)
COPY_SYM = 8                         # B: 기호 종류 (찍으면 1/8 = 12.5%)
COPY_N = (20000, 2000)               # B: 학습용, 시험용 문제 수
COPY_EPOCHS = 5                      # B: 학습 바퀴
SMALL = 640                          # B, C에서 쓰는 노드 수 (속도 때문에 절반 크기)
CTX = 64                             # C: 한 번에 보는 글자 수
LM_UPDATES = 2000                    # C: 학습 횟수 (묶음 단위)
LM_BATCH = 64                        # C: 묶음 크기
SAVE_AS = 'result_overnight6.txt'    # 결과 파일
RUN = {'A': True, 'B': True, 'C': True, 'D': True, 'E': True}   # 실험별 켜기/끄기
if SMOKE:                            # 코드 점검 모드: 아주 짧게
    SEEDS, SEEDS_SHORT, SEQ_EPOCHS, IMG_EPOCHS, COPY_EPOCHS = [0], [0], 1, 1, 1
    COPY_DIST, COPY_N, SMALL, CTX, LM_UPDATES, LM_BATCH = [3], (256, 128), 160, 16, 3, 8

# 3탄에서 이미 나온 값 (같은 조건, 시드 3개 평균) → 다시 돌리지 않고 참고로 씀
PREV_SEQ = {'v6.6 구: 즉시 학습 (3탄)': 0.9451, 'v6.6 구: 8걸음 되감기 (3탄)': 0.9565, 'LSTM (3탄)': 0.9877}
PREV_IMG = {'v6.6 구: 줄무늬 눈 (3탄)': 0.9135, 'v6.6 구: 범용 입구 2 (3탄)': 0.8929}

ALL_TABLES, VERDICTS = [], []        # 이번 실행의 표들, 판정 한 줄들
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'   # GPU 있으면 GPU


def save_table(text):
    # 표를 화면에 보여 주고 결과 파일에 덧붙임
    ALL_TABLES.append(text)
    print('\n' + text + '\n')
    with open(SAVE_AS, 'a', encoding='utf-8') as f:
        f.write(text + '\n\n')


def n_params(model):
    # 파라미터 수
    return sum(p.numel() for p in model.parameters())


def ref_line(prev):
    # 지난 실험 참고값을 한 줄로
    return '참고 (3탄, 같은 조건): ' + ' / '.join(f'{k} {v:.4f}' for k, v in prev.items())


# ============================================================
# A. 기억 시험 1: 순서 MNIST
# ============================================================
SEQ_RES = []                         # E(빼기 실험)에서 v7 전체 결과를 다시 씀


def exp_a():
    train, test = get_data('MNIST')
    res = SEQ_RES
    kw = dict(epochs=SEQ_EPOCHS, seeds=SEEDS)
    compare(res, 'LSTM (순서 표준)', SeqLSTM, train, test, **kw)
    compare(res, 'v7 구 (전체)', SeqV7, train, test, **kw)
    v = verdict(find(res, 'v7 구 (전체)'), find(res, 'LSTM (순서 표준)'))
    r7 = find(res, 'v7 구 (전체)')
    gain = f'{r7["mean"] - PREV_SEQ["v6.6 구: 8걸음 되감기 (3탄)"]:+.4f}' if r7 else '결과 없음'
    save_table(table(f'A. 순서 MNIST (한 줄씩 28걸음 + 생각 4걸음, {SEQ_EPOCHS}바퀴, 코사인)', res, 'LSTM (순서 표준)',
                     [spread_line(res), ref_line(PREV_SEQ),
                      'v7 = 겉면 빨리 잊고 핵심 천천히 잊기 + 입력 문 + 핵심 연결 흔적 + 8걸음 되감기',
                      f'판정: v7 vs LSTM = {v} / v7 - v6.6(8걸음 되감기) = {gain}']))
    VERDICTS.append(f'A. 순서 MNIST: v7 vs LSTM = {v} / v6.6보다 {gain}')


# ============================================================
# B. 기억 거리 시험: 처음 본 기호를 k걸음 뒤에 맞히기
# ============================================================
def copy_data(dist, n, seed):
    # 문제: [처음 기호, 방해 기호 dist개]를 차례로 보여 주고 처음 기호를 맞히기. 입력은 기호마다 한 칸만 켜짐
    g = torch.Generator().manual_seed(seed)                  # 문제는 항상 같게
    seq = torch.randint(0, COPY_SYM, (n, dist + 1), generator=g)   # 기호 순서 (문제 수 x 길이)
    x = F.one_hot(seq, COPY_SYM).float()                     # 켜짐 표시 (문제 수 x 길이 x 기호 종류)
    return torch.utils.data.TensorDataset(x, seq[:, 0])      # 정답 = 처음 기호


def copy_loaders(dist):
    # 학습용, 시험용 묶음
    tr = torch.utils.data.DataLoader(copy_data(dist, COPY_N[0], 1), batch_size=128, shuffle=True)
    te = torch.utils.data.DataLoader(copy_data(dist, COPY_N[1], 2), batch_size=500)
    return tr, te


class CopyLSTM(nn.Module):
    # 기억 거리 시험용 LSTM
    def __init__(self, hidden):
        super().__init__()
        self.lstm = nn.LSTM(COPY_SYM, hidden, batch_first=True)   # 기호를 차례로 읽음
        self.out = nn.Linear(hidden, COPY_SYM)               # 마지막 상태로 답

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.out(h[:, -1])


def lstm_params(n_in, h, n_out):
    # LSTM 하나 + 출력층의 파라미터 수
    return 4 * h * (n_in + h + 2) + h * n_out + n_out


def match_hidden(n_in, n_out, target):
    # 파라미터 수가 target에 가장 가까운 LSTM 은닉 크기
    return min(range(4, 600), key=lambda h: abs(lstm_params(n_in, h, n_out) - target))


def exp_b():
    for dist in COPY_DIST:
        train, test = copy_loaders(dist)
        set_nodes(SMALL)
        target = n_params(CopyV7(COPY_SYM, dist + 1))        # v7 크기를 재서
        set_nodes(1280)
        h = match_hidden(COPY_SYM, COPY_SYM, target)         # 같은 크기 LSTM
        res = []
        kw = dict(epochs=COPY_EPOCHS, seeds=SEEDS_SHORT, nodes=SMALL)
        compare(res, f'LSTM (은닉 {h})', lambda: CopyLSTM(h), train, test, **kw)
        compare(res, 'v7 구 (전체)', lambda: CopyV7(COPY_SYM, dist + 1), train, test, **kw)
        compare(res, 'v7 구 (기억 장치 끔 = v6.6식)',
                lambda: CopyV7(COPY_SYM, dist + 1, timescale=False, gate=False, trace=False), train, test, **kw)
        base = f'LSTM (은닉 {h})'
        r7, r6 = find(res, 'v7 구 (전체)'), find(res, 'v7 구 (기억 장치 끔 = v6.6식)')
        save_table(table(f'B. 기억 거리 {dist}걸음 (기호 {COPY_SYM}종류, 찍으면 0.125, 노드 {SMALL}개, {COPY_EPOCHS}바퀴)',
                         res, base,
                         [spread_line(res), '문제: 처음 기호 → 방해 기호들 → 처음 기호 맞히기. 0.125 근처면 기억 못 함']))
        VERDICTS.append(f'B. 기억 거리 {dist}: v7 {r7["mean"] if r7 else float("nan"):.3f} / '
                        f'기억 장치 끔 {r6["mean"] if r6 else float("nan"):.3f} / LSTM {find(res, base)["mean"] if find(res, base) else float("nan"):.3f}')


# ============================================================
# C. 언어 첫걸음: 글자 단위 다음 글자 맞히기
# ============================================================
TEXT_URL = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'


def get_text():
    # Tiny Shakespeare (약 1MB 영어 글). 못 받으면 저장소의 영어 README로 대신 (작아서 결과는 참고만)
    if SMOKE:
        return 'hello world, this is a tiny smoke test text. ' * 40
    path = os.path.join('data', 'tinyshakespeare.txt')
    if not os.path.exists(path):
        try:
            os.makedirs('data', exist_ok=True)
            urllib.request.urlretrieve(TEXT_URL, path)       # 한 번만 내려받아 data 폴더에 저장
        except Exception:
            print('[안내] Tiny Shakespeare를 못 받아서 README.md 글로 대신해요 (결과는 참고만)')
            return open('README.md', encoding='utf-8').read() * 20
    return open(path, encoding='utf-8').read()


class CharLSTM(nn.Module):
    # 글자 예측용 LSTM
    def __init__(self, vocab, hidden):
        super().__init__()
        self.lstm = nn.LSTM(vocab, hidden, batch_first=True)  # 글자(켜짐 표시)를 차례로 읽음
        self.out = nn.Linear(hidden, vocab)                  # 글자마다 다음 글자 점수

    def forward_lm(self, x):
        h, _ = self.lstm(x)
        return self.out(h)


class CharTransformer(nn.Module):
    # 글자 예측용 작은 트랜스포머 (층 2개, 머리 2개, 앞 글자만 보도록 가림)
    def __init__(self, vocab, d):
        super().__init__()
        self.emb = nn.Linear(vocab, d, bias=False)           # 글자 → 벡터 (켜짐 표시를 받으니 Linear = 임베딩)
        self.pos = nn.Parameter(torch.zeros(CTX, d))         # 자리 정보
        layer = nn.TransformerEncoderLayer(d, 2, 2 * d, dropout=0.0, batch_first=True)   # 층 하나
        self.body = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)          # 층 2개
        self.out = nn.Linear(d, vocab)                       # 다음 글자 점수

    def forward_lm(self, x):
        L = x.shape[1]
        mask = torch.triu(torch.full((L, L), float('-inf'), device=x.device), 1)   # 뒤 글자는 못 보게 가림
        return self.out(self.body(self.emb(x) + self.pos[:L], mask=mask))


def match_d(vocab, target):
    # 파라미터 수가 target에 가장 가까운 트랜스포머 폭 d (짝수)
    best = min(range(8, 256, 2), key=lambda d: abs(n_params(CharTransformer(vocab, d)) - target))
    return best


def lm_batch(data, vocab, g):
    # 글에서 무작위 위치 CTX+1글자를 잘라 묶음 만들기 → (입력 켜짐 표시, 정답 글자)
    idx = torch.randint(0, len(data) - CTX - 1, (LM_BATCH,), generator=g)
    chunk = torch.stack([data[i:i + CTX + 1] for i in idx])  # (묶음 x CTX+1)
    return F.one_hot(chunk[:, :-1], vocab).float(), chunk[:, 1:]


def lm_eval(model, data, vocab, batches=50):
    # 시험용 글에서 글자당 비트(bpc). 모든 모델이 같은 조각을 보도록 시드 고정
    g = torch.Generator().manual_seed(999)
    model.eval()
    total = 0.0
    with torch.no_grad():
        for _ in range(batches if not SMOKE else 2):
            x, y = lm_batch(data, vocab, g)
            logits = model.forward_lm(x.to(DEV))
            total += F.cross_entropy(logits.reshape(-1, vocab), y.to(DEV).reshape(-1)).item()
    return total / (batches if not SMOKE else 2) / math.log(2)   # 자연로그 → 비트


def lm_sample(model, itos, stoi, vocab, prompt='ROMEO:', n=200):
    # 모델이 직접 글 쓰기: 앞 CTX글자를 보고 다음 글자를 뽑는 걸 n번 반복 (온도 0.8)
    g = torch.Generator().manual_seed(0)
    ids = [stoi.get(c, 0) for c in prompt]
    model.eval()
    with torch.no_grad():
        for _ in range(n if not SMOKE else 5):
            ctx = torch.tensor(ids[-CTX:])
            x = F.one_hot(ctx, vocab).float()[None].to(DEV)
            p = torch.softmax(model.forward_lm(x)[0, -1] / 0.8, 0).cpu()   # 마지막 글자 뒤에 올 글자 확률
            ids.append(torch.multinomial(p, 1, generator=g).item())
    return ''.join(itos[i] for i in ids)


def lm_train(make_model, train_data, val_data, vocab, seed, lr):
    # 모델 하나 학습 → (파라미터 수, 시험 bpc, 걸린 시간, 학습된 모델)
    torch.manual_seed(seed)
    model = make_model().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=LM_UPDATES)   # 코사인 학습률
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for i in range(LM_UPDATES):
        model.train()
        x, y = lm_batch(train_data, vocab, g)
        logits = model.forward_lm(x.to(DEV))
        loss = F.cross_entropy(logits.reshape(-1, vocab), y.to(DEV).reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 기울기 자르기
        opt.step()
        sched.step()
        if i % 200 == 0:
            print(f'    {i}/{LM_UPDATES} 학습 오차 {loss.item() / math.log(2):.3f} bpc')
    return n_params(model), lm_eval(model, val_data, vocab), time.time() - t0, model


def exp_c():
    text = get_text()
    chars = sorted(set(text))                                # 글자 종류
    vocab = len(chars)
    stoi = {c: i for i, c in enumerate(chars)}               # 글자 → 번호
    itos = {i: c for c, i in stoi.items()}                   # 번호 → 글자
    data = torch.tensor([stoi[c] for c in text])
    cut = int(len(data) * 0.9)                               # 앞 90% 학습, 뒤 10% 시험
    train_data, val_data = data[:cut], data[cut:]
    set_nodes(SMALL)
    target = n_params(CharV7(vocab, CTX))                    # v7 크기 재기
    set_nodes(1280)
    h, d = match_hidden(vocab, vocab, target), match_d(vocab, target)   # 같은 크기 LSTM, 트랜스포머
    models = [(f'LSTM (은닉 {h})', lambda: CharLSTM(vocab, h), 3e-3, 1280),
              (f'트랜스포머 (폭 {d})', lambda: CharTransformer(vocab, d), 1e-3, 1280),
              ('v7 구 (전체)', lambda: CharV7(vocab, CTX), 3e-3, SMALL)]
    rows, samples = [], []
    for name, make, lr, nodes in models:
        bpcs, secs, p, model = [], [], 0, None
        try:
            for seed in SEEDS_SHORT:
                set_nodes(nodes)
                try:
                    p, bpc, sec, model = lm_train(make, train_data, val_data, vocab, seed, lr)
                finally:
                    set_nodes(1280)
                bpcs.append(bpc)
                secs.append(sec)
                print(f'  {name} seed={seed}: {bpc:.3f} bpc ({sec / 60:.1f}분)')
            samples.append(f'[{name}]\n{lm_sample(model, itos, stoi, vocab)}')
            rows.append({'name': name, 'params': p, 'bpcs': bpcs, 'mean': sum(bpcs) / len(bpcs),
                         'min': min(bpcs), 'max': max(bpcs), 'sec': sum(secs) / len(secs)})
            save_progress(f'C. {name} | 파라미터 {p:,} | bpc ' + ' '.join(f'{b:.3f}' for b in bpcs))
        except Exception:
            print(f'  {name}: 오류 → 건너뜀')
            traceback.print_exc()
            rows.append({'name': name, 'params': p, 'bpcs': None})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    # 언어 표 (bpc는 낮을수록 좋아서 판정 방향이 반대)
    base = rows[0]
    bar = '=' * 96
    lines = [bar, f' C. 글자 단위 언어 모델 (글자 {vocab}종류, 앞 {CTX}글자 보고 다음 글자, {LM_UPDATES}번 학습, 시드 {len(SEEDS_SHORT)}개)',
             bar, ' 모델                     | 파라미터 | 평균 bpc | 범위          | 1개 학습 | LSTM 대비', '-' * 96]
    for r in rows:
        if r['bpcs'] is None:
            lines.append(' ' + pad(r['name'], 25) + '| 오류로 건너뜀')
            continue
        if r is base or base['bpcs'] is None:
            v = '기준'
        else:
            v = '이김 (범위 안 겹침)' if r['max'] < base['min'] else ('짐 (범위 안 겹침)' if r['min'] > base['max'] else '비김')
        lines.append(' ' + pad(r['name'], 25) + '| ' + pad(f'{r["params"]:,}', 9) + '| ' + pad(f'{r["mean"]:.3f}', 9)
                     + '| ' + pad(f'{r["min"]:.3f}~{r["max"]:.3f}', 14) + '| ' + pad(f'{r["sec"] / 60:.1f}분', 9) + '| ' + v)
    lines += ['-' * 96, ' bpc = 다음 글자를 맞히는 데 드는 비트 수. 낮을수록 좋음. 아무것도 못 배우면 약 6, 글자 빈도만 알면 약 3.3',
              ' 참고: 이 정도 크기의 LSTM은 보통 2점대 초반~1점대 후반', bar]
    save_table('\n'.join(lines))
    save_table('C. 모델이 직접 쓴 글 (시작: "ROMEO:", 온도 0.8)\n\n' + '\n\n'.join(samples))
    r7 = next((r for r in rows if r['name'].startswith('v7') and r['bpcs']), None)
    if r7 and base['bpcs']:
        VERDICTS.append(f'C. 언어: v7 {r7["mean"]:.3f} bpc vs LSTM {base["mean"]:.3f} bpc (차이 {r7["mean"] - base["mean"]:+.3f}, 낮을수록 좋음)')


# ============================================================
# D. 이미지 유지: Fashion-MNIST
# ============================================================
def exp_d():
    train, test = get_data('FashionMNIST')
    res = []
    compare(res, 'v7 구 (범용 입구)', ImageV7, train, test, epochs=IMG_EPOCHS, seeds=SEEDS)
    r = find(res, 'v7 구 (범용 입구)')
    diff = f'{r["mean"] - PREV_IMG["v6.6 구: 범용 입구 2 (3탄)"]:+.4f}' if r else '결과 없음'
    save_table(table(f'D. 이미지 유지 (FashionMNIST, {IMG_EPOCHS}바퀴, 코사인)', res, 'v7 구 (범용 입구)',
                     [spread_line(res), ref_line(PREV_IMG),
                      '같은 범용 입구(덩어리 2개)를 쓰는 v6.6과 비교. 0에 가까우면 기억 장치를 달아도 이미지 실력을 안 잃은 것',
                      f'v7 - v6.6(범용 입구 2) = {diff}']))
    VERDICTS.append(f'D. 이미지 유지 (Fashion): v7 - v6.6 범용 입구 = {diff}')


# ============================================================
# E. 빼기 실험: 순서 MNIST에서 하나씩 끄기
# ============================================================
def exp_e():
    train, test = get_data('MNIST')
    res = []
    full = find(SEQ_RES, 'v7 구 (전체)')                     # A에서 돌린 v7 전체 결과를 기준으로 다시 씀
    if full:
        res.append(full)
    kw = dict(epochs=SEQ_EPOCHS, seeds=SEEDS_SHORT)
    variants = [('잊는 속도 같게 (timescale 끔)', dict(timescale=False)),
                ('문 없이 (gate 끔)', dict(gate=False)),
                ('연결 흔적 없이 (trace 끔)', dict(trace=False)),
                ('셋 다 끔 (= v6.6 + 8걸음)', dict(timescale=False, gate=False, trace=False)),
                ('즉시 학습 (되감기 1걸음)', dict(trunc=1))]
    for name, opts in variants:
        compare(res, name, lambda o=opts: SeqV7(**o), train, test, **kw)
    if not full:
        save_table('E. 빼기 실험: A의 v7 결과가 없어서 판정을 못 함')
        return
    notes = [spread_line(res), '기준 = A의 v7 전체 (시드 3개). 나머지는 시드 2개',
             '많이 떨어질수록 그 장치가 중요하다는 뜻']
    save_table(table(f'E. 빼기 실험 (순서 MNIST, {SEQ_EPOCHS}바퀴)', res, 'v7 구 (전체)', notes))
    drops = [(r['name'], full['mean'] - r['mean']) for r in res if r is not full and r.get('accs')]
    if drops:
        top = max(drops, key=lambda d: d[1])
        VERDICTS.append(f'E. 가장 중요한 장치: "{top[0]}"일 때 {top[1]:.4f} 떨어짐')


# ============================================================
# 실행
# ============================================================
def next_steps():
    # 판정에 따라 다음에 무엇을 할지 안내
    a = find(SEQ_RES, 'v7 구 (전체)')
    l = find(SEQ_RES, 'LSTM (순서 표준)')
    if not a or not l:
        return '다음 할 일: A가 안 돌았어요. 오류 메시지를 확인하세요.'
    v = verdict(a, l)
    if v in ('이김', '비김'):
        return '다음 할 일: 기억 벽을 넘었어요 → C(언어) 결과를 보고 글자 모델을 키우는 쪽으로 가요.'
    if a['mean'] > PREV_SEQ['v6.6 구: 8걸음 되감기 (3탄)'] + 0.01:
        return '다음 할 일: LSTM엔 아직 지지만 v6.6보다 확실히 좋아졌어요 → E에서 효과가 큰 장치를 더 키워요.'
    return '다음 할 일: v7 장치들이 기억을 거의 못 늘렸어요 → E 결과로 원인을 보고 기억 방식을 다시 설계해요.'


if __name__ == '__main__':
    t_all = time.time()
    with open(SAVE_AS, 'a', encoding='utf-8') as f:
        f.write(f'##### 밤샘 실험 6탄 시작: {time.strftime("%Y-%m-%d %H:%M")} {"(점검 모드)" if SMOKE else ""}\n\n')
    for key, fn in [('A', exp_a), ('B', exp_b), ('C', exp_c), ('D', exp_d), ('E', exp_e)]:
        if not RUN[key]:
            continue
        print(f'\n########## 실험 {key} 시작 ##########\n')
        try:
            fn()
        except Exception:                                    # 실험 하나가 멈춰도 다음 실험으로
            print(f'실험 {key} 도중 오류 → 다음 실험으로 넘어감')
            traceback.print_exc()
            save_table(f'실험 {key}: 오류로 중단됨 (화면의 오류 메시지를 확인)')
    total = (time.time() - t_all) / 60
    judge = '\n'.join(['=' * 96, ' 판정 요약 (v7이 기억 벽을 넘었나)', '=' * 96]
                      + [' ' + v for v in VERDICTS] + [' ' + next_steps(), '=' * 96])
    save_table(judge)
    print('\n\n' + '#' * 96 + '\n 이번 실행 결과 전체 요약\n' + '#' * 96)   # 맨 끝: 이번 실행의 표 전부
    for t in ALL_TABLES:
        print('\n' + t)
    print(f'\n모든 실험 끝 ({total:.0f}분). 결과는 {SAVE_AS}에 모여 있어요.')
    with open(SAVE_AS, 'a', encoding='utf-8') as f:
        f.write(f'##### 밤샘 실험 6탄 끝: {time.strftime("%Y-%m-%d %H:%M")} (총 {total:.0f}분)\n\n')
