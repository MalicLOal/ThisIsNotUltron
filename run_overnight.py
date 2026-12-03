# ============================================================
# 밤새 돌리는 실험 모음 (자는 동안 한 번에 전부 돌리기)
#
# 지금까지 남은 질문들을 실험 5개로 모았어요. 빨리 끝나는 것부터 순서대로 돌아가고,
# 실험 하나가 끝날 때마다 그 표를 result_overnight.txt에 바로 덧붙여 저장해요.
# (중간에 꺼져도 끝난 실험 결과는 남음. 모델 하나 끝날 때마다 progress_log.txt에도 한 줄씩 저장)
# 어떤 모델이 오류로 멈춰도 그 모델만 건너뛰고 다음으로 넘어가요.
#
#   실험 1. 작은 구 + 최신 기능   : 노드 320/640개짜리 v6.6이 같은 크기 MLP를 얼마나 이기는지 (MNIST, Fashion)
#   실험 2. CNN 기준선            : 레딧/세미나에서 꼭 나올 질문 "CNN이랑은?" (같은 크기 작은 CNN, 5 epoch)
#   실험 3. 줄무늬 눈 점검        : v6.4의 줄무늬 눈이 실제로 줄무늬를 배웠는지 학습된 물결 간격을 들여다봄
#   실험 4. 다채널 노드 (표현 차원): 노드 하나가 숫자 여러 개(채널)를 갖게 하면? 같은 크기에서 "노드 늘리기"와 비교
#   실험 5. 오래 학습 (20 epoch)  : 5 epoch에서 비겼던 Fashion이 오래 배우면 달라지는지 (MLP, CNN, v6.6)
#
# 실행: 저장소 폴더(ThisIsNotUltron) 안에서  python run_overnight.py
#   (field_net_v6_3 ~ v6_6.py, test_v6_3_flow.py, test_v6_3_nodes.py, test_v6_3_efficiency.py가 같은 폴더에 있어야 함)
# 예상 시간: 자취방 GPU 약 2~3시간, Colab T4 약 5~7시간 (실험 5가 절반 이상 차지)
# ============================================================

import os                            # 파일 확인, 환경 변수
import math                          # 로그
import time                          # 시간 재기
import traceback                     # 오류 내용 출력
import torch                         # PyTorch 본체
import torch.nn as nn                # 신경망 부품
import torch.nn.functional as F      # relu 등
import field_net_v6_3 as M           # v6.3 (노드 배치, 학습 함수 run, MLP)
import field_net_v6_4 as V4          # v6.4 (줄무늬 눈)
import field_net_v6_6 as V6          # v6.6 (흥분/억제 분리 + 즉시 학습 + 이전 상태 유지)
from test_v6_3_efficiency import table, loaders, save_progress   # 정리 표, 데이터 불러오기, 진행 기록
from test_v6_3_nodes import mlp_params, matching_mlp_width       # MLP 크기 계산

# --- 설정 ---
SEEDS = [0, 1, 2]                    # 시드 (모든 실험 공통)
RUN = {1: True, 2: True, 3: True, 4: True, 5: True}   # 실험별 켜기/끄기 (False면 건너뜀)
LONG_EPOCHS = 20                     # 실험 5의 학습 바퀴 수
SAVE_AS = 'result_overnight.txt'     # 실험이 끝날 때마다 표를 덧붙일 파일

# --- 코드 점검용 (평소엔 신경 안 써도 됨) ---
# 환경 변수 OVERNIGHT_SMOKE=1이면 진짜 데이터 대신 작은 가짜 데이터로 1바퀴만 돌려서 코드가 끝까지 도는지만 확인
SMOKE = os.environ.get('OVERNIGHT_SMOKE') == '1'
if SMOKE:
    SEEDS, LONG_EPOCHS = [0], 1


# ============================================================
# 0. 공통 도구
# ============================================================
def get_data(name):
    # 데이터 불러오기 (점검 모드면 가짜 데이터)
    if not SMOKE:
        return loaders(name)
    g = torch.Generator().manual_seed(0)
    x = torch.rand(256, 1, 28, 28, generator=g)              # 가짜 이미지 256장
    y = torch.randint(0, 10, (256,), generator=g)            # 가짜 정답
    ds = torch.utils.data.TensorDataset(x, y)
    return (torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True),
            torch.utils.data.DataLoader(ds, batch_size=128))


def set_nodes(n):
    # v6.x 모델의 노드 수 바꾸기: 모델을 만들기 직전에 v6.3 파일의 영역별 노드 수를 바꿔 줌 (겉면 20 / 중간 40 / 핵심 40%)
    M.N_SURF = n // 5
    M.N_MID = n * 2 // 5
    M.N_CORE = n - M.N_SURF - M.N_MID


def count_params(make_model):
    # 모델을 한 번 만들어 보고 파라미터 수만 세기
    m = make_model()
    return sum(p.numel() for p in m.parameters())


def small_cnn():
    # 비교용 작은 CNN (파라미터 42,358개, MLP h=61(48,505개)·v6.6(43,542개)과 비슷한 크기)
    return nn.Sequential(
        nn.Conv2d(1, 8, 3), nn.ReLU(), nn.MaxPool2d(2),      # 28x28 → 26x26 → 13x13, 필터 8개
        nn.Conv2d(8, 16, 3), nn.ReLU(), nn.MaxPool2d(2),     # 13x13 → 11x11 → 5x5, 필터 16개
        nn.Flatten(),                                        # 16 x 5 x 5 = 400개 숫자로 펼침
        nn.Linear(400, 100), nn.ReLU(),                      # 은닉층 100개
        nn.Linear(100, 10))                                  # 답 10개


def compare(results, name, make_model, train, test, epochs=5, nodes=1280):
    # 같은 모델을 시드만 바꿔 여러 번 학습. 오류가 나도 그 모델만 건너뛰고 계속 진행
    accs, secs, p = [], [], 0
    for seed in SEEDS:
        torch.manual_seed(seed)                              # 무작위 출발점 고정
        set_nodes(nodes)                                     # 이 모델의 노드 수 맞추기
        try:
            model = make_model()                             # 모델 만들기
            t0 = time.time()
            p, acc = M.run(model, train, test, epochs=epochs)   # 학습 + 평가
            secs.append(time.time() - t0)
        except Exception:                                    # 어떤 오류든 (메모리 부족 포함)
            print(f'  {name} seed={seed}: 오류 → 이 모델은 건너뜀')
            traceback.print_exc()
            results.append({'name': name, 'params': p, 'accs': None})
            save_progress(f'{name} | 오류로 건너뜀')
            set_nodes(1280)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return
        finally:
            set_nodes(1280)                                  # 다음 모델을 위해 원래 노드 수로 되돌림
        accs.append(acc)
        print(f'  {name} seed={seed}: {acc:.4f}  ({secs[-1] / 60:.1f}분)')
        model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    mean = sum(accs) / len(accs)
    print(f'{name} | 파라미터 {p:,} | 평균 {mean:.4f} | 범위 {min(accs):.4f} ~ {max(accs):.4f}\n')
    results.append({'name': name, 'params': p, 'accs': accs, 'mean': mean,
                    'min': min(accs), 'max': max(accs), 'sec': sum(secs) / len(secs)})
    save_progress(f'{name} | 파라미터 {p:,} | 평균 {mean:.4f} | 범위 {min(accs):.4f} ~ {max(accs):.4f} | 시드별 '
                  + ' '.join(f'{a:.4f}' for a in accs))


ALL_TABLES = []                      # 이번 실행에서 나온 표 모음 (맨 끝에 한꺼번에 다시 보여 줌)


def save_table(text):
    # 실험 하나가 끝날 때마다 표를 화면에 보여 주고 파일 끝에 덧붙임
    ALL_TABLES.append(text)                                  # 맨 끝 요약용으로 모아 둠
    print('\n' + text + '\n')
    with open(SAVE_AS, 'a', encoding='utf-8') as f:
        f.write(text + '\n\n')
    if os.path.isdir('/content/drive/MyDrive'):              # Colab에서 구글 드라이브를 연결했으면 드라이브에도
        with open('/content/drive/MyDrive/' + SAVE_AS, 'a', encoding='utf-8') as f:
            f.write(text + '\n\n')


# ============================================================
# 실험 4용: 다채널 노드 모델 (v6.6 + 노드마다 채널 C개)
# ============================================================
class SphereMulti(V6.SphereFieldNet):
    # v6.6(흥분/억제 분리 8:2, 12걸음, 즉시 학습)을 물려받고, 노드 상태를 숫자 1개 → C개 묶음으로 바꿈
    #   - 장(연결 세기)은 그대로 하나: 같은 장을 타고 C개 채널이 함께 퍼짐 (공간은 3차원 그대로)
    #   - 채널끼리 섞기: 걸음마다 C x C 섞기 표(모든 노드 공통)로 채널 사이 정보를 주고받음
    #   - 입력: 눈 덩어리로 본 값 하나를 노드별·채널별 세기(C개)로 나눠 받음
    #   - 읽기: 모든 노드의 모든 채널(노드 수 x C개)을 보고 답을 냄

    def __init__(self, channels=4, steps=12):
        super().__init__(steps=steps, inh_ratio=0.2)         # v6.6 그대로 만들기
        n, C = self.n, channels
        self.C = C
        self.in_gain = nn.Parameter(1 + 0.5 * torch.randn(n, C))   # 노드별·채널별 입력 세기 (채널마다 다르게 시작)
        self.ch_mix = nn.Parameter(torch.eye(C) + 0.1 * torch.randn(C, C))   # 채널 섞기 표 (처음엔 거의 안 섞음)
        self.readout = nn.Linear(n * C, 10)                  # 읽기: 노드 수 x 채널 수 → 답 10개

    def forward(self, x, record=False):
        b = x.shape[0]
        x = x.flatten(1)
        gain = 2 * torch.sigmoid(self.gain_raw)[None, :, None]     # 증폭률 (노드별, 채널 공통)
        drive = (x @ self.eye_weight())[:, :, None] * self.in_gain[None]   # 입력 (이미지 수 x 노드 x 채널)
        brake = torch.exp(self.brake_raw)[None, :, None]     # 브레이크
        keep = torch.sigmoid(self.recover_raw)[None, :, None]   # 피로 유지 비율
        hold = torch.sigmoid(self.hold_raw)[None, :, None]   # 이전 상태 유지 비율
        bias = self.bias[None, :, None]                      # 기본값
        w_wide, w_narrow = self.weight(1.0), self.weight(0.5)   # 넓은 장, 좁은 장 (n x n)
        s = torch.zeros(b, self.n, self.C, device=x.device)  # 노드 상태 (채널 C개)
        tired = torch.zeros_like(s)                          # 피로도 (채널마다)
        states = []
        for t in range(self.steps):
            s, tired = s.detach(), tired.detach()            # 즉시 학습: 과거로 되감지 않게 끊음
            mix = tired / (1 + tired)                        # 피곤할수록 좁은 장
            spread = torch.einsum('bnc,nm->bmc', s * (1 - mix), w_wide) \
                   + torch.einsum('bnc,nm->bmc', s * mix, w_narrow)   # 같은 장을 타고 채널별로 퍼짐
            spread = spread @ self.ch_mix                    # 채널끼리 섞기
            u = gain * spread + drive + bias - brake * tired
            fire = torch.tanh(F.relu(u))                     # 새로 켜지는 정도
            s = hold * s + (1 - hold) * fire                 # 이전 상태 일부 유지
            tired = keep * tired + fire                      # 피로 쌓기
            states.append(s)
        w = torch.softmax(self.step_w, 0)                    # 걸음별 비중
        avg = (w[:, None, None, None] * torch.stack(states)).sum(0)   # (이미지 수 x 노드 x 채널)
        out = self.readout(avg.flatten(1))                   # 모든 노드·채널을 보고 답
        return (out, [st.detach() for st in states]) if record else out


# ============================================================
# 실험들
# ============================================================
def exp1_small_sphere():
    # 실험 1. 작은 구 + 최신 기능 (v6.6, 노드 320 / 640개)
    for ds in ['MNIST', 'FashionMNIST']:
        train, test = get_data(ds)
        res = []
        set_nodes(320); p320 = count_params(lambda: V6.SphereFieldNet()); set_nodes(1280)   # 320개 v6.6 크기
        set_nodes(640); p640 = count_params(lambda: V6.SphereFieldNet()); set_nodes(1280)   # 640개 v6.6 크기
        h320, h640 = matching_mlp_width(p320), matching_mlp_width(p640)                      # 같은 크기 MLP 폭
        compare(res, f'MLP h={h320}', lambda: M.small_mlp(h320), train, test)
        compare(res, 'v6.6 노드 320개', lambda: V6.SphereFieldNet(), train, test, nodes=320)
        compare(res, 'v6.5 구조 노드 320개 (분리 없음)', lambda: V6.SphereFieldNet(inh_ratio=None), train, test, nodes=320)
        compare(res, f'MLP h={h640}', lambda: M.small_mlp(h640), train, test)
        compare(res, 'v6.6 노드 640개', lambda: V6.SphereFieldNet(), train, test, nodes=640)
        save_table(table(f'실험 1. 작은 구 + 최신 기능 ({ds}, 12걸음, 즉시 학습)', res, f'MLP h={h320}',
                         ['기준 = 노드 320개 v6.6과 크기를 맞춘 MLP. 640개는 아래 MLP h=' + str(h640) + '와 비교',
                          '참고 (지난 실험): v6.3 노드 320개 (4걸음, 역전파) MNIST 0.9733 / Fashion 0.8433, MLP h=15 MNIST 0.9411 / Fashion 0.8498',
                          '볼 점: 최신 기능을 넣은 작은 구가 v6.3 320개보다 나아졌는지, 같은 크기 MLP를 얼마나 이기는지']))


def exp2_cnn():
    # 실험 2. CNN 기준선 (5 epoch, 지난 실험들과 같은 조건)
    res_all = []
    for ds in ['MNIST', 'FashionMNIST']:
        train, test = get_data(ds)
        res = []
        compare(res, f'작은 CNN ({ds})', small_cnn, train, test)
        res_all += res
    save_table(table('실험 2. CNN 기준선 (5 epoch)', res_all, f'작은 CNN (MNIST)',
                     ['작은 CNN = 합성곱 2층(필터 8, 16) + 은닉층 100개, 파라미터 42,358개',
                      '참고 (지난 실험, 5 epoch): MNIST — MLP h=61 0.9683, v6.6 8:2 (43,542개) 0.9767 / Fashion — MLP h=61 0.8601, v6.6 8:2 0.8585',
                      '볼 점: CNN은 이미지 전용 구조라 이길 가능성이 큼. 얼마나 차이 나는지가 중요 (판정 칸은 무시)']))


def exp3_gabor_check():
    # 실험 3. 줄무늬 눈 점검: v6.4를 Fashion에서 학습한 뒤, 학습된 물결 간격(eye_freq)을 들여다봄
    train, test = get_data('FashionMNIST')
    torch.manual_seed(0)
    model = V4.SphereFieldNet(steps=4)                       # v6.4 (줄무늬 눈 켬)
    start_freq = torch.exp(model.eye_freq.detach()).clone()  # 학습 전 물결 촘촘함
    p, acc = M.run(model, train, test)                       # 학습
    freq = torch.exp(model.eye_freq.detach().clamp(math.log(0.1), math.log(6.0))).cpu()   # 학습 후 물결 촘촘함
    r_long = torch.exp(model.eye_r.detach().clamp(math.log(0.03), math.log(1.0))).max(1).values.cpu()   # 덩어리 긴 반경
    stripes = (freq * r_long).cpu()                          # 덩어리 안에 들어가는 물결 수 (0.5 이상이면 +/- 줄이 실제로 생김)
    q = torch.tensor([0.1, 0.5, 0.9])
    fq, sq = torch.quantile(freq, q), torch.quantile(stripes, q)
    lines = ['=' * 80, ' 실험 3. 줄무늬 눈 점검 (v6.4, Fashion, 4걸음, 시드 0)', '=' * 80,
             f' 정확도: {acc:.4f}  (참고: v6.4 Fashion 3시드 평균 0.8593, 덩어리 눈 0.8589)',
             f' 물결 촘촘함 — 학습 전: 모두 {start_freq[0]:.2f}',
             f' 물결 촘촘함 — 학습 후: 하위 10% {fq[0]:.2f} / 가운데 {fq[1]:.2f} / 상위 10% {fq[2]:.2f}',
             f' 덩어리 안 물결 수: 하위 10% {sq[0]:.2f} / 가운데 {sq[1]:.2f} / 상위 10% {sq[2]:.2f}',
             f' 실제로 줄무늬가 생긴 노드 (덩어리 안 물결 0.5개 이상): {(stripes >= 0.5).float().mean() * 100:.1f}%',
             ' 볼 점: 줄무늬가 생긴 노드가 거의 없으면 "줄무늬를 못 배웠다", 많은데도 성능이 같으면 "입구가 범인이 아니다"',
             '=' * 80]
    save_table('\n'.join(lines))
    save_progress(f'실험 3 줄무늬 눈 점검 | 정확도 {acc:.4f} | 줄무늬 노드 {(stripes >= 0.5).float().mean() * 100:.1f}%')


def exp4_multichannel():
    # 실험 4. 다채널 노드: 같은 크기에서 "채널 늘리기" vs "노드 늘리기"
    for ds in ['MNIST', 'FashionMNIST']:
        train, test = get_data(ds)
        res = []
        set_nodes(320); p4 = count_params(lambda: SphereMulti(4)); set_nodes(1280)   # 320개 x 4채널 크기
        h4 = matching_mlp_width(p4)
        compare(res, f'MLP h={h4}', lambda: M.small_mlp(h4), train, test)
        compare(res, '노드 320개 x 1채널', lambda: SphereMulti(1), train, test, nodes=320)
        compare(res, '노드 320개 x 2채널', lambda: SphereMulti(2), train, test, nodes=320)
        compare(res, '노드 320개 x 4채널', lambda: SphereMulti(4), train, test, nodes=320)
        compare(res, '노드 640개 x 1채널', lambda: SphereMulti(1), train, test, nodes=640)
        save_table(table(f'실험 4. 다채널 노드 ({ds}, v6.6 기반, 12걸음, 즉시 학습)', res, f'MLP h={h4}',
                         [f'기준 = 노드 320개 x 4채널과 크기를 맞춘 MLP',
                          '노드 640개 x 1채널은 320개 x 4채널과 파라미터가 비슷 → "채널 늘리기 vs 노드 늘리기" 공정 비교',
                          '볼 점: 채널이 늘수록 좋아지는지(특히 Fashion), 같은 크기에서 채널과 노드 중 무엇이 나은지']))


def exp5_long_training():
    # 실험 5. 오래 학습 (LONG_EPOCHS바퀴): 5바퀴에서 비겼던 Fashion이 달라지는지
    for ds in ['FashionMNIST', 'MNIST']:                     # Fashion이 더 중요해서 먼저
        train, test = get_data(ds)
        res = []
        compare(res, 'MLP h=61', lambda: M.small_mlp(61), train, test, epochs=LONG_EPOCHS)
        compare(res, '작은 CNN', small_cnn, train, test, epochs=LONG_EPOCHS)
        compare(res, 'v6.6 8:2 (12걸음)', lambda: V6.SphereFieldNet(), train, test, epochs=LONG_EPOCHS)
        save_table(table(f'실험 5. 오래 학습 ({ds}, {LONG_EPOCHS} epoch)', res, 'MLP h=61',
                         ['참고 (5 epoch): MLP h=61 MNIST 0.9683 / Fashion 0.8601, v6.6 8:2 MNIST 0.9767 / Fashion 0.8585',
                          '볼 점: 오래 배우면 구가 MLP를 따라잡거나 앞서는지, 차이가 벌어지는지 좁혀지는지']))


# ============================================================
# 실행
# ============================================================
if __name__ == '__main__':
    t_all = time.time()
    with open(SAVE_AS, 'a', encoding='utf-8') as f:          # 파일 맨 위에 시작 시각 기록
        f.write(f'##### 밤샘 실험 시작: {time.strftime("%Y-%m-%d %H:%M")} {"(점검 모드)" if SMOKE else ""}\n\n')
    for num, fn in [(1, exp1_small_sphere), (2, exp2_cnn), (3, exp3_gabor_check),
                    (4, exp4_multichannel), (5, exp5_long_training)]:
        if not RUN[num]:
            continue
        print(f'\n########## 실험 {num} 시작 ##########\n')
        try:
            fn()
        except Exception:                                    # 실험 전체가 오류로 멈춰도 다음 실험으로
            print(f'실험 {num} 도중 오류 → 다음 실험으로 넘어감')
            traceback.print_exc()
            save_table(f'실험 {num}: 오류로 중단됨 (화면의 오류 메시지를 확인)')
    total = (time.time() - t_all) / 60
    print('\n\n' + '#' * 104 + '\n 이번 실행 결과 전체 요약\n' + '#' * 104)   # 맨 끝: 이번 실행의 표 전부 다시 출력
    for t in ALL_TABLES:                                     # 실험 순서대로
        print('\n' + t)
    print(f'\n모든 실험 끝 ({total:.0f}분). 결과는 {SAVE_AS}에 모여 있어요.')
    with open(SAVE_AS, 'a', encoding='utf-8') as f:
        f.write(f'##### 밤샘 실험 끝: {time.strftime("%Y-%m-%d %H:%M")} (총 {total:.0f}분)\n\n')
