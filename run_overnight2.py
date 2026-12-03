# ============================================================
# 밤샘 실험 2탄 (첫 밤샘 실험 결과를 보고 이어서 할 것 3개)
#
#   실험 A. 학습률 일정   : 처음엔 크게, 끝으로 갈수록 작게 배우면 시드별로 들쑥날쑥한 게 줄어드는지 (20바퀴, 시드 5개)
#   실험 B. 줄무늬 눈 재시험: 물결을 처음부터 촘촘하게 넣고 시작하면 줄무늬 눈이 효과가 있는지 (Fashion, 5바퀴)
#   실험 C. 작은 구 오래 학습: 노드 320개 구도 20바퀴 배우면 같은 크기 MLP와 차이가 더 벌어지는지
#
# 실행: 저장소 폴더(ThisIsNotUltron) 안에서  python run_overnight2.py
# 결과: result_overnight2.txt (실험 하나 끝날 때마다 표 추가), progress_log.txt (모델 하나 끝날 때마다 한 줄)
# 예상 시간: 자취방 GPU 약 2.5시간, Colab T4 약 7시간 (실험 A가 절반 이상)
# ============================================================

import os                            # 파일 확인, 환경 변수
import math                          # 로그, 원주율
import time                          # 시간 재기
import traceback                     # 오류 내용 출력
import torch                         # PyTorch 본체
import torch.nn as nn                # 신경망 부품
import torch.nn.functional as F      # 오차 계산
import field_net_v6_3 as M           # v6.3 (노드 수 설정, MLP)
import field_net_v6_6 as V6          # v6.6 (흥분/억제 분리 + 즉시 학습, 줄무늬 눈 포함)
from test_v6_3_efficiency import table, loaders, save_progress   # 정리 표, 데이터 불러오기, 진행 기록

# --- 설정 ---
SEEDS = [0, 1, 2]                    # 기본 시드 3개
SEEDS_A = [0, 1, 2, 3, 4]            # 실험 A는 들쑥날쑥함을 재는 실험이라 시드 5개
RUN = {'A': True, 'B': True, 'C': True}   # 실험별 켜기/끄기 (False면 건너뜀)
LONG = 20                            # 오래 학습할 때 바퀴 수
SAVE_AS = 'result_overnight2.txt'    # 표를 덧붙일 파일

# --- 코드 점검용 (평소엔 신경 안 써도 됨): OVERNIGHT_SMOKE=1이면 가짜 데이터로 1바퀴만 ---
SMOKE = os.environ.get('OVERNIGHT_SMOKE') == '1'
if SMOKE:
    SEEDS, SEEDS_A, LONG = [0], [0, 1], 1


# ============================================================
# 0. 공통 도구
# ============================================================
def get_data(name):
    # 데이터 불러오기 (점검 모드면 작은 가짜 데이터)
    if not SMOKE:
        return loaders(name)
    g = torch.Generator().manual_seed(0)                     # 가짜 데이터도 항상 같게
    x = torch.rand(256, 1, 28, 28, generator=g)              # 가짜 이미지 256장
    y = torch.randint(0, 10, (256,), generator=g)            # 가짜 정답
    ds = torch.utils.data.TensorDataset(x, y)                # 이미지와 정답 묶기
    return (torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True),
            torch.utils.data.DataLoader(ds, batch_size=128))


def set_nodes(n):
    # 노드 수 바꾸기 (겉면 20 / 중간 40 / 핵심 40%). 모델 만들기 직전에 부름
    M.N_SURF = n // 5
    M.N_MID = n * 2 // 5
    M.N_CORE = n - M.N_SURF - M.N_MID


def small_cnn():
    # 비교용 작은 CNN (파라미터 42,358개, 첫 밤샘 실험과 똑같음)
    return nn.Sequential(
        nn.Conv2d(1, 8, 3), nn.ReLU(), nn.MaxPool2d(2),      # 필터 8개
        nn.Conv2d(8, 16, 3), nn.ReLU(), nn.MaxPool2d(2),     # 필터 16개
        nn.Flatten(),                                        # 400개 숫자로 펼침
        nn.Linear(400, 100), nn.ReLU(),                      # 은닉층 100개
        nn.Linear(100, 10))                                  # 답 10개


def train_eval(model, train, test, epochs, lr=3e-3, cosine=False):
    # 학습 + 평가. M.run과 똑같고, cosine=True면 학습률을 처음엔 크게 → 끝으로 갈수록 0에 가깝게 줄임
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'     # GPU 있으면 GPU
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)        # 기존과 같은 Adam
    total = epochs * len(train)                              # 전체 학습 횟수 (바퀴 x 묶음 수)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total) if cosine else None   # 코사인 곡선 모양으로 줄이기
    for ep in range(epochs):
        model.train()
        for i, (x, y) in enumerate(train):
            x, y = x.to(dev), y.to(dev)
            loss = F.cross_entropy(model(x), y)              # 순전파 + 오차
            opt.zero_grad()
            loss.backward()                                  # 역전파
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 기울기 자르기
            opt.step()                                       # 한 걸음 배우기
            if sched:
                sched.step()                                 # 학습률 조금 줄이기
            if i % 200 == 0:                                 # 중간 상황 출력
                print(f'    epoch {ep + 1} batch {i}/{len(train)} loss {loss.item():.3f}')
    model.eval()
    correct = 0
    with torch.no_grad():                                    # 평가 때는 기울기 계산 끔
        for x, y in test:
            correct += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()
    params = sum(p.numel() for p in model.parameters())      # 파라미터 수
    return params, correct / len(test.dataset)


def stripe_ratio(model):
    # 줄무늬가 실제로 생긴 노드 비율 (덩어리 반경 안에 물결이 0.5개 이상 들어가는 노드)
    if not getattr(model, 'gabor', False):                   # 줄무늬 눈이 꺼져 있으면 0
        return 0.0
    freq = torch.exp(model.eye_freq.detach().clamp(math.log(0.1), math.log(6.0)))   # 물결 촘촘함
    r_long = torch.exp(model.eye_r.detach().clamp(math.log(0.03), math.log(1.0))).max(1).values   # 덩어리 긴 반경
    return ((freq * r_long) >= 0.5).float().mean().item()   # 0~1 비율


def compare(results, name, make_model, train, test, epochs=5, nodes=1280, seeds=None,
            lr=3e-3, cosine=False, inspect=None):
    # 같은 모델을 시드만 바꿔 여러 번 학습. 오류가 나도 그 모델만 건너뜀
    # inspect: 학습이 끝난 모델을 받아 숫자 하나를 돌려주는 함수 (예: 줄무늬 비율). 시드 평균을 이름 옆에 붙임
    seeds = seeds or SEEDS
    accs, secs, extra, p = [], [], [], 0
    for seed in seeds:
        torch.manual_seed(seed)                              # 무작위 출발점 고정
        set_nodes(nodes)                                     # 이 모델의 노드 수
        try:
            model = make_model()                             # 모델 만들기
            t0 = time.time()
            p, acc = train_eval(model, train, test, epochs, lr, cosine)   # 학습 + 평가
            secs.append(time.time() - t0)
            if inspect:
                extra.append(inspect(model))                 # 학습 후 들여다볼 값
        except Exception:                                    # 어떤 오류든 (메모리 부족 포함)
            print(f'  {name} seed={seed}: 오류 → 이 모델은 건너뜀')
            traceback.print_exc()
            results.append({'name': name, 'params': p, 'accs': None})
            save_progress(f'{name} | 오류로 건너뜀')
            return
        finally:
            set_nodes(1280)                                  # 원래 노드 수로 되돌림
            if torch.cuda.is_available():
                torch.cuda.empty_cache()                     # GPU 메모리 비우기
        accs.append(acc)
        print(f'  {name} seed={seed}: {acc:.4f}  ({secs[-1] / 60:.1f}분)')
    mean = sum(accs) / len(accs)
    if extra:                                                # 들여다본 값이 있으면 이름 옆에 표시
        name = f'{name} [줄무늬 {sum(extra) / len(extra) * 100:.0f}%]'
    sd = (sum((a - mean) ** 2 for a in accs) / len(accs)) ** 0.5   # 시드별 흩어짐 (표준편차)
    print(f'{name} | 파라미터 {p:,} | 평균 {mean:.4f} | 범위 {min(accs):.4f} ~ {max(accs):.4f} | 흩어짐 {sd:.4f}\n')
    results.append({'name': name, 'params': p, 'accs': accs, 'mean': mean, 'sd': sd,
                    'min': min(accs), 'max': max(accs), 'sec': sum(secs) / len(secs)})
    save_progress(f'{name} | 파라미터 {p:,} | 평균 {mean:.4f} | 범위 {min(accs):.4f} ~ {max(accs):.4f} | 흩어짐 {sd:.4f} | 시드별 '
                  + ' '.join(f'{a:.4f}' for a in accs))


def spread_line(results):
    # 표 아래에 붙일 "모델별 흩어짐(표준편차)" 한 줄. 작을수록 시드에 상관없이 결과가 고름
    return '흩어짐(표준편차, 작을수록 고름): ' + ' / '.join(
        f'{r["name"]} {r["sd"]:.4f}' for r in results if r['accs'] is not None)


ALL_TABLES = []                      # 이번 실행의 표 모음 (맨 끝에 한꺼번에 다시 출력)


def save_table(text):
    # 실험 하나가 끝날 때마다 표를 화면에 보여 주고 파일에 덧붙임 (드라이브가 있으면 드라이브에도)
    ALL_TABLES.append(text)
    print('\n' + text + '\n')
    targets = [SAVE_AS]
    if os.path.isdir('/content/drive/MyDrive'):
        targets.append('/content/drive/MyDrive/' + SAVE_AS)
    for path in targets:
        with open(path, 'a', encoding='utf-8') as f:
            f.write(text + '\n\n')


def gabor_net(freq0):
    # 줄무늬 눈을 물결 촘촘함 freq0에서 시작하는 v6.6 만들기 (물결 시작 위치는 노드마다 무작위)
    def make():
        m = V6.SphereFieldNet()                              # v6.6 (줄무늬 눈은 원래 켜져 있음, 기본 시작값 0.5)
        with torch.no_grad():
            m.eye_freq.fill_(math.log(freq0))                # 물결 촘촘함 시작값 바꾸기
            m.eye_phase.uniform_(0, 2 * math.pi)             # 물결 시작 위치를 노드마다 다르게 (방향·모양 다양하게)
        return m
    return make


# ============================================================
# 실험들
# ============================================================
def exp_a_schedule():
    # 실험 A. 학습률 일정: 그대로(고정) vs 코사인으로 줄이기. 20바퀴, 시드 5개
    for ds in ['FashionMNIST', 'MNIST']:                     # Fashion이 더 중요해서 먼저
        train, test = get_data(ds)
        res = []
        kw = dict(epochs=LONG, seeds=SEEDS_A)                # 공통 조건
        compare(res, 'MLP h=61 (고정)', lambda: M.small_mlp(61), train, test, **kw)
        compare(res, 'MLP h=61 (코사인)', lambda: M.small_mlp(61), train, test, cosine=True, **kw)
        compare(res, '작은 CNN (코사인)', small_cnn, train, test, cosine=True, **kw)
        compare(res, 'v6.6 (고정)', lambda: V6.SphereFieldNet(), train, test, **kw)
        compare(res, 'v6.6 (코사인)', lambda: V6.SphereFieldNet(), train, test, cosine=True, **kw)
        compare(res, 'v6.6 (코사인, 시작 학습률 1/3)', lambda: V6.SphereFieldNet(), train, test, cosine=True, lr=1e-3, **kw)
        save_table(table(f'실험 A. 학습률 일정 ({ds}, {LONG}바퀴, 시드 {len(SEEDS_A)}개)', res, 'v6.6 (고정)',
                         [spread_line(res),
                          '고정 = 처음부터 끝까지 같은 학습률(0.003) / 코사인 = 0.003에서 시작해 끝에 0에 가깝게 줄임',
                          '참고 (첫 밤샘, 20바퀴, 시드 3개): Fashion — MLP 0.8794, CNN 0.8971, v6.6 0.8828 (0.8736~0.8929)',
                          '볼 점: 코사인에서 v6.6의 흩어짐이 줄어드는지, 평균이 CNN 쪽으로 올라가는지']))


def exp_b_gabor():
    # 실험 B. 줄무늬 눈 재시험: 물결을 처음부터 촘촘하게. v6.6, Fashion, 5바퀴
    train, test = get_data('FashionMNIST')
    res = []
    compare(res, '덩어리 눈 (줄무늬 끔)', lambda: V6.SphereFieldNet(gabor=False), train, test, inspect=stripe_ratio)
    compare(res, '줄무늬 시작 0.5 (기존)', gabor_net(0.5), train, test, inspect=stripe_ratio)
    compare(res, '줄무늬 시작 3', gabor_net(3.0), train, test, inspect=stripe_ratio)
    compare(res, '줄무늬 시작 5', gabor_net(5.0), train, test, inspect=stripe_ratio)
    base = res[0]['name'] if res else ''                     # 기준 = 덩어리 눈 (이름에 [줄무늬 0%]가 붙어 있음)
    save_table(table('실험 B. 줄무늬 눈 재시험 (FashionMNIST, v6.6, 12걸음, 5바퀴)', res, base,
                     [spread_line(res),
                      '줄무늬 시작 값 = 이미지 폭(좌표 2) 1당 물결 수. 0.5면 덩어리 안에 물결 0.1개(사실상 덩어리), 3이면 약 2개, 5면 약 3개',
                      '[줄무늬 N%] = 학습이 끝났을 때 실제로 줄무늬가 있는 노드 비율 (시드 평균)',
                      '볼 점: 줄무늬가 실제로 생겼을 때(시작 3, 5) 덩어리 눈보다 나은지 → 아니면 "입구는 Fashion 문제의 원인이 아님"']))


def exp_c_small_long():
    # 실험 C. 작은 구(노드 320개)도 오래 배우면 차이가 벌어지는지. 20바퀴
    for ds in ['FashionMNIST', 'MNIST']:
        train, test = get_data(ds)
        res = []
        compare(res, 'MLP h=14', lambda: M.small_mlp(14), train, test, epochs=LONG)
        compare(res, 'MLP h=27', lambda: M.small_mlp(27), train, test, epochs=LONG)
        compare(res, 'v6.6 노드 320개 (고정)', lambda: V6.SphereFieldNet(), train, test, epochs=LONG, nodes=320)
        compare(res, 'v6.6 노드 320개 (코사인)', lambda: V6.SphereFieldNet(), train, test, epochs=LONG, nodes=320, cosine=True)
        save_table(table(f'실험 C. 작은 구 오래 학습 ({ds}, {LONG}바퀴)', res, 'MLP h=14',
                         [spread_line(res),
                          '크기 짝: v6.6 노드 320개(10,902개) ↔ MLP h=14(11,140개). MLP h=27(21,475개)은 2배 크기',
                          '참고 (첫 밤샘, 5바퀴): MNIST — MLP h=14 0.9375, 구 320개 0.9738 / Fashion — MLP h=14 0.8403, 구 320개 0.8480',
                          '볼 점: 20바퀴에서도 구가 같은 크기 MLP를 이기는지, 2배 큰 MLP와는 어떤지']))


# ============================================================
# 실행
# ============================================================
if __name__ == '__main__':
    t_all = time.time()
    with open(SAVE_AS, 'a', encoding='utf-8') as f:          # 시작 시각 기록
        f.write(f'##### 밤샘 실험 2탄 시작: {time.strftime("%Y-%m-%d %H:%M")} {"(점검 모드)" if SMOKE else ""}\n\n')
    for key, fn in [('B', exp_b_gabor), ('C', exp_c_small_long), ('A', exp_a_schedule)]:   # 빨리 끝나는 것부터
        if not RUN[key]:
            continue
        print(f'\n########## 실험 {key} 시작 ##########\n')
        try:
            fn()
        except Exception:                                    # 실험 전체가 멈춰도 다음 실험으로
            print(f'실험 {key} 도중 오류 → 다음 실험으로 넘어감')
            traceback.print_exc()
            save_table(f'실험 {key}: 오류로 중단됨 (화면의 오류 메시지를 확인)')
    total = (time.time() - t_all) / 60
    print('\n\n' + '#' * 104 + '\n 이번 실행 결과 전체 요약\n' + '#' * 104)   # 맨 끝: 이번 실행의 표 전부
    for t in ALL_TABLES:
        print('\n' + t)
    print(f'\n모든 실험 끝 ({total:.0f}분). 결과는 {SAVE_AS}에 모여 있어요.')
    with open(SAVE_AS, 'a', encoding='utf-8') as f:
        f.write(f'##### 밤샘 실험 2탄 끝: {time.strftime("%Y-%m-%d %H:%M")} (총 {total:.0f}분)\n\n')
