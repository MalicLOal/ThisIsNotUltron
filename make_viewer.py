# ============================================================
# 실시간 뷰어 만들기: 학습된 구형 모델을 웹 페이지(viewer.html) 하나에 통째로 담기
#
# 만들어진 페이지에서 할 수 있는 것
#   - 마우스(휴대폰은 손가락)로 숫자를 그리거나, 시험 이미지를 골라서 모델에 보여 주기
#   - 구 안의 노드 1,280개가 걸음(1~12)마다 어떻게 켜지는지 3D로 보기 (끌어서 돌리기)
#   - 노드를 누르면 그 노드의 장이 어느 노드들에 닿는지(흥분 +, 억제 -) 선으로 보기
#   - 걸음이 지날수록 답(0~9 확률)이 어떻게 정해지는지 보기
#   모델 계산은 브라우저 안에서 직접 함 → 인터넷도, 파이썬도 필요 없음. 파일만 더블클릭하면 됨
#
# 쓰는 모델: 지금까지 가장 좋았던 조합
#   v6.6 (흥분/억제 노드 분리, 12걸음, 즉시 학습) + 줄무늬 눈 (시작 3, 물결 위치 무작위) + 코사인 학습률
#
# 실행: 저장소 폴더 안에서  python make_viewer.py
#   → 처음엔 데이터셋마다 학습 (자취방 GPU로 MNIST + Fashion 합쳐 약 3분)
#   → 학습한 모델은 viewer_<데이터셋>.pt로 저장, 다음부터는 불러와서 바로 페이지만 만듦
#   → 끝나면 viewer.html이 생김 (약 12MB)
# ============================================================

import os                            # 파일 확인
import json                          # 페이지에 넣을 데이터를 글자(JSON)로 바꾸기
import base64                        # 숫자 묶음을 글자로 바꾸기 (파일 크기 줄이려고)
import numpy as np                   # 숫자 배열 계산
import torch                         # PyTorch
import torch.nn.functional as F      # 소프트맥스 등
import field_net_v6_3 as M           # 노드 수 설정
from run_overnight2 import train_eval, gabor_net, get_data   # 학습 함수(코사인), 줄무늬 눈 모델, 데이터

# --- 설정 ---
DATASETS = ['MNIST', 'FashionMNIST']  # 페이지에 넣을 모델들 (하나만 원하면 하나만 남기기)
EPOCHS = 5                           # 학습 바퀴 수 (20으로 올리면 조금 더 정확, 시간 4배)
GABOR_START = 3.0                    # 줄무늬 눈 시작 촘촘함 (2탄 실험에서 가장 좋았던 값)
SAMPLES_PER_CLASS = 4                # 페이지에 넣을 시험 이미지 수 (종류마다)
PAGE = 'viewer.html'                 # 만들 페이지 이름
TEMPLATE = 'viewer_template.html'    # 페이지 틀 (그림 그리는 코드가 들어 있음)

CLASS_NAMES = {                      # 답 이름 (화면 표시용)
    'MNIST': [str(i) for i in range(10)],
    'FashionMNIST': ['티셔츠', '바지', '스웨터', '드레스', '코트', '샌들', '셔츠', '운동화', '가방', '앵클부츠'],
}


def b64(arr, dtype):
    # 숫자 배열을 정해진 형식(dtype)으로 바꾼 뒤 글자(base64)로 만들기
    return base64.b64encode(np.ascontiguousarray(arr, dtype=dtype).tobytes()).decode('ascii')


def quantize(w):
    # 큰 연결 표를 -127~127 정수로 줄여 담기 (줄마다 배율 1개). 파일 크기가 1/4로 줄고, 계산 차이는 아주 작음
    scale = np.abs(w).max(axis=1, keepdims=True) / 127.0     # 줄마다 가장 큰 값이 127이 되도록
    scale[scale == 0] = 1.0                                  # 전부 0인 줄은 배율 1
    q = np.round(w / scale).astype(np.int8)                  # 정수로 반올림
    return {'q': b64(q, np.int8), 's': b64(scale[:, 0], np.float32)}, q * scale   # (페이지용, 되돌린 값)


def forward_numpy(x, E, Ww, Wn, v):
    # 페이지 안 계산(자바스크립트)과 똑같은 순서로 계산 → 파이썬 모델과 답이 같은지 확인용
    drive = x @ E                                            # 눈으로 받은 입력
    s = np.zeros((x.shape[0], E.shape[1]), np.float32)      # 노드 상태
    tired = np.zeros_like(s)                                 # 피로도
    avg = np.zeros_like(s)                                   # 걸음별 가중 평균
    for t in range(len(v['stepw'])):
        mix = tired / (1 + tired)                            # 피곤할수록 좁은 장
        spread = (s * (1 - mix)) @ Ww + (s * mix) @ Wn       # 이웃에게서 받은 신호
        u = v['gain'] * spread + drive + v['bias'] - v['brake'] * tired
        fire = np.tanh(np.maximum(u, 0))                     # 새로 켜지는 정도
        s = v['hold'] * s + (1 - v['hold']) * fire           # 이전 상태 일부 유지
        tired = v['keep'] * tired + fire                     # 피로 쌓기
        avg += v['stepw'][t] * s                             # 걸음별 비중으로 더하기
    return avg @ v['R'].T + v['Rb']                          # 답 10개 점수


def build_model(ds):
    # 모델 학습 (저장된 게 있으면 불러오기)
    torch.manual_seed(0)                                     # 항상 같은 출발점
    model = gabor_net(GABOR_START)()                         # v6.6 + 줄무늬 눈
    path = f'viewer_{ds}.pt'                                 # 저장 파일 이름
    train, test = get_data(ds)                               # 데이터
    if os.path.exists(path):                                 # 저장된 모델이 있으면
        model.load_state_dict(torch.load(path, map_location='cpu'))
        print(f'{ds}: 저장된 모델 불러옴 ({path})')
        acc = None
    else:                                                    # 없으면 학습
        print(f'{ds}: 학습 시작 ({EPOCHS}바퀴, 코사인 학습률)')
        _, acc = train_eval(model, train, test, EPOCHS, cosine=True)
        torch.save(model.state_dict(), path)
        print(f'{ds}: 정확도 {acc:.4f}, {path}에 저장')
    return model.cpu().eval(), test, acc


def export(ds):
    # 모델 하나를 페이지에 넣을 데이터로 바꾸기
    model, test, acc = build_model(ds)
    with torch.no_grad():
        E = model.eye_weight().numpy()                       # 눈: 픽셀 784 → 노드 (784 x n)
        Ww = model.weight(1.0).numpy()                       # 넓은 장 연결 (n x n)
        Wn = model.weight(0.5).numpy()                       # 좁은 장 연결 (n x n)
        v = {'gain': (2 * torch.sigmoid(model.gain_raw)).numpy(),   # 증폭률
             'bias': model.bias.numpy(),                     # 기본값
             'brake': torch.exp(model.brake_raw).numpy(),    # 브레이크
             'keep': torch.sigmoid(model.recover_raw).numpy(),   # 피로 유지 비율
             'hold': torch.sigmoid(model.hold_raw).numpy(),  # 이전 상태 유지 비율
             'stepw': torch.softmax(model.step_w, 0).numpy(),    # 걸음별 비중
             'R': model.readout.weight.numpy(),              # 읽기 (10 x n)
             'Rb': model.readout.bias.numpy()}               # 읽기 기본값
    Eq, E2 = quantize(E)                                     # 정수로 줄이기
    Wwq, Ww2 = quantize(Ww)
    Wnq, Wn2 = quantize(Wn)

    # --- 시험 이미지 고르기 (종류마다 몇 장) + 정확도 확인 ---
    xs, ys = [], []
    for x, y in test:                                        # 시험 데이터 전체를 훑으며
        xs.append(x.flatten(1).numpy()); ys.append(y.numpy())
    X, Y = np.concatenate(xs), np.concatenate(ys)
    pick = np.concatenate([np.where(Y == c)[0][:SAMPLES_PER_CLASS] for c in range(10)])   # 종류마다 앞에서 몇 장
    with torch.no_grad():
        ref = model(torch.tensor(X[:2000])).numpy()          # 파이썬 모델 답 (앞 2,000장)
    mine = forward_numpy(X[:2000], E2, Ww2, Wn2, v)          # 페이지와 같은 계산 (정수로 줄인 표 사용)
    same = (ref.argmax(1) == mine.argmax(1)).mean()          # 답이 같은 비율
    if acc is None:                                          # 불러온 모델이면 정확도 직접 계산 (앞 2,000장)
        acc = float((ref.argmax(1) == Y[:2000]).mean())
    print(f'{ds}: 페이지 계산과 파이썬 모델의 답 일치율 {same * 100:.2f}% (2,000장)')

    n = model.n
    return {
        'name': ds, 'classes': CLASS_NAMES[ds], 'acc': round(float(acc), 4),
        'n': n, 'nSurf': M.N_SURF, 'nMid': M.N_MID,
        'pos': b64(model.pos.numpy(), np.float32),           # 노드 위치 (n x 3)
        'inh': b64(model.is_inh.numpy(), np.uint8),          # 억제 노드 표시 (1이면 억제)
        'E': Eq, 'Ww': Wwq, 'Wn': Wnq,                       # 연결 표 (정수 + 배율)
        **{k: b64(v[k], np.float32) for k in ['gain', 'bias', 'brake', 'keep', 'hold']},
        'stepw': [round(float(a), 5) for a in v['stepw']],
        'R': b64(v['R'], np.float32), 'Rb': [float(a) for a in v['Rb']],
        'samples': {'x': b64(np.round(X[pick] * 255), np.uint8), 'y': [int(a) for a in Y[pick]]},
    }


if __name__ == '__main__':
    models = [export(ds) for ds in DATASETS]                 # 데이터셋마다 모델 만들고 바꾸기
    page = open(TEMPLATE, encoding='utf-8').read()           # 페이지 틀 읽기
    page = page.replace('__MODEL_DATA__', json.dumps({'models': models}))   # 데이터 끼워 넣기
    with open(PAGE, 'w', encoding='utf-8') as f:
        f.write(page)
    print(f'\n완성: {PAGE} ({os.path.getsize(PAGE) / 1e6:.1f}MB). 더블클릭하면 브라우저에서 열려요.')
    lines = ['===== 뷰어 만들기 요약 =====']                    # 이번 실행 요약 표
    for m in models:
        lines.append(f' {m["name"]:13s} | 노드 {m["n"]:,}개 | 정확도 {m["acc"]:.4f} | 시험 이미지 {len(m["samples"]["y"])}장')
    print('\n' + '\n'.join(lines))                          # 화면에 출력
    with open('result_viewer.txt', 'w', encoding='utf-8') as f:   # 파일로도 저장
        f.write('\n'.join(lines) + '\n')
