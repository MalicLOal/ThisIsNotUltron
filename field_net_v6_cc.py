# ============================================================
# V6_CC: 학습하면서 노드가 늘어나는 구 (v6.6 + 줄무늬 눈 기반)
#
# 처음엔 노드를 적게(예: 320개) 두고, 학습 도중 "바쁜 노드"를 둘로 나눠 노드를 늘려요(예: 640개까지).
#   - 언제·어디에 : 성장하는 신경 기체(Growing Neural Gas) 방식. 노드마다 "바쁨 점수"(기울기 크기)를 쌓아 두고,
#                   정해진 바퀴마다 점수가 높은 노드를 고름. 비교용으로 "무작위로 고르기"도 가능
#   - 새 노드     : 기능 유지 나누기. 바쁜 노드를 복사해 바로 옆에 두고, 내보내는 세기와 읽기 비중을 둘이 반씩 나눔
#                   → 나누는 순간 모델의 답이 거의 그대로 (부모-자식 사이 연결 하나와 작은 위치 차이만 생김)
#   - 늘어난 뒤   : Adam이면 부모의 "학습 기록"(움직인 방향·크기)을 자식에게 복사.
#                   일정 없는 AdamW(schedulefree 패키지)도 쓸 수 있음
#
# 이 파일은 모델과 학습 함수만 담고 있어요. 실험은 run_overnight4.py
# ============================================================

import math                          # 로그, 원주율, 코사인
import time                          # 시간 재기
import torch                         # PyTorch 본체
import torch.nn.functional as F      # 오차 계산
import field_net_v6_3 as M           # 노드 수 설정
import field_net_v6_6 as V6          # v6.6 (흥분/억제 분리 + 즉시 학습)

try:
    import schedulefree              # 일정 없는 AdamW (pip install schedulefree)
except ImportError:                  # 없으면 그 방식만 못 씀
    schedulefree = None


class SphereCC(V6.SphereFieldNet):
    # v6.6 + 줄무늬 눈(시작 3, 물결 위치 무작위) + 노드 늘리기 기능

    def __init__(self, gabor_start=3.0, **kw):
        super().__init__(**kw)                               # v6.6 그대로 만들기 (노드 수는 만들기 전에 정해 둔 값)
        n = self.n
        with torch.no_grad():
            self.eye_freq.fill_(math.log(gabor_start))       # 줄무늬 촘촘함 시작값 (2탄에서 가장 좋았던 3)
            self.eye_phase.uniform_(0, 2 * math.pi)          # 물결 시작 위치 무작위 (가장자리 감지)
        region = torch.zeros(n, dtype=torch.long)            # 노드가 속한 영역: 0 겉면, 1 중간, 2 핵심
        region[M.N_SURF:M.N_SURF + M.N_MID] = 1              # 중간 껍질
        region[M.N_SURF + M.N_MID:] = 2                      # 핵심부
        self.register_buffer('region', region)               # 영역 표시 (자식은 부모 영역을 물려받음)
        self.register_buffer('born', torch.zeros(n, dtype=torch.long))   # 0 = 처음부터 있던 노드, 1 = 자라서 생긴 노드
        self.register_buffer('busy', torch.zeros(n))         # 바쁨 점수 (기울기 크기를 계속 쌓음)

    # ---------- 바쁨 점수 ----------
    def node_params(self):
        # 노드마다 하나씩 갖는 값들의 (이름, 값) 목록 (읽기 무게는 따로 처리)
        return [(k, p) for k, p in self.named_parameters()
                if p.dim() >= 1 and p.shape[0] == self.n and not k.startswith('readout')]

    def accumulate_busy(self):
        # 역전파 직후에 부름: 노드별 기울기 크기를 점수에 더함 (성장하는 신경 기체의 "누적 오차" 역할)
        with torch.no_grad():
            score = torch.zeros(self.n, device=self.busy.device)
            for _, p in self.node_params():
                if p.grad is not None:
                    score += p.grad.pow(2).reshape(self.n, -1).sum(1)   # 노드마다 기울기 제곱합
            rw = self.readout.weight.grad                    # 읽기 무게(10 x n)의 기울기도 노드별로 더함
            if rw is not None:
                score += rw.pow(2).sum(0)
            self.busy += score.sqrt()                        # 크기로 바꿔서 쌓기

    # ---------- 노드 나누기 ----------
    def expand(self, t, idx, along=0):
        # 노드 차원(along)에서 idx번 노드들을 복사해 끝에 붙임
        return torch.cat([t, t.index_select(along, idx)], along)

    @torch.no_grad()
    def split(self, idx, jitter=0.03):
        # idx번 노드들을 둘로 나눔. 반환: 원래 노드 수 (학습 도구 기록을 늘릴 때 씀)
        n_old = self.n
        idx = idx.to(self.pos.device)
        new = {}                                             # 새로 만들 값들
        for k, p in self.named_parameters():
            if k == 'readout.weight':                        # 읽기 무게: 부모와 자식이 반씩 나눠 가짐 → 합은 그대로
                w = self.expand(p.data, idx, along=1)
                w[:, idx] *= 0.5                             # 부모 몫 절반
                w[:, n_old:] *= 0.5                          # 자식 몫 절반
                new[k] = w
            elif p.dim() >= 1 and p.shape[0] == n_old and k != 'step_w':   # 노드마다 하나씩인 값
                v = self.expand(p.data, idx)
                if k == 'a_exc':                             # 내보내는 장의 세기(log): 둘 다 절반 → log 2만큼 뺌
                    v[idx] -= math.log(2)
                    v[n_old:] -= math.log(2)
                new[k] = v
        for k, v in new.items():                             # 계산한 값으로 파라미터 교체
            mod, name = self, k
            if '.' in k:                                     # 'readout.weight'처럼 안쪽 부품의 값
                sub, name = k.split('.')
                mod = getattr(self, sub)
            setattr(mod, name, torch.nn.Parameter(v))
        pos = self.expand(self.pos, idx)                     # 노드 위치
        pos[n_old:] += jitter * torch.randn_like(pos[n_old:])   # 자식은 부모 바로 옆으로 살짝 (같은 자리면 영원히 똑같이 움직임)
        r = pos.norm(dim=1, keepdim=True)                    # 구 밖으로 나가지 않게
        pos = torch.where(r > 0.98, pos / r * 0.98, pos)
        self.pos = pos
        for name in ['speed', 'sign', 'is_inh', 'region']:   # 부모 것을 그대로 물려받는 표시들
            setattr(self, name, self.expand(getattr(self, name), idx))
        self.born = torch.cat([self.born, torch.ones(len(idx), dtype=torch.long, device=self.born.device)])
        n_new = n_old + len(idx)
        self.no_self = 1 - torch.eye(n_new, device=self.pos.device)   # 자기 연결 제거 표 다시 만들기
        self.busy = torch.zeros(n_new, device=self.pos.device)        # 바쁨 점수는 나눈 뒤 다시 처음부터
        self.n = n_new                                       # 노드 수 갱신
        return n_old


def make_optimizer(model, kind, lr):
    # 학습 도구 만들기: 'adam' 또는 'sf'(일정 없는 AdamW)
    if kind == 'sf':
        if schedulefree is None:
            raise RuntimeError('일정 없는 AdamW를 쓰려면 먼저: pip install schedulefree')
        return schedulefree.AdamWScheduleFree(model.parameters(), lr=lr, warmup_steps=200)   # 처음 200걸음은 천천히
    return torch.optim.Adam(model.parameters(), lr=lr)       # 지금까지 쓰던 Adam


def grow_optimizer(model, old_opt, old_named, kind, lr, idx, n_old):
    # 노드를 나눈 뒤 학습 도구를 새로 만들고, 부모의 학습 기록을 자식에게 복사
    #   old_named: 나누기 전 (이름 → 파라미터) 목록 (기록을 이름으로 찾기 위해)
    new_opt = make_optimizer(model, kind, lr)
    if kind == 'sf':
        new_opt.train()                                      # 일정 없는 AdamW는 학습 모드로 켜 둬야 함
    new_named = dict(model.named_parameters())
    idx = idx.to(next(model.parameters()).device)
    for k, p_old in old_named.items():
        st = old_opt.state.get(p_old)                        # 나누기 전 이 값의 학습 기록
        if not st:
            continue
        p_new = new_named[k]
        copied = {}
        for key, val in st.items():
            if not torch.is_tensor(val) or val.dim() == 0:   # 숫자(걸음 수 등)는 그대로
                copied[key] = val.clone() if torch.is_tensor(val) else val
            elif k == 'readout.weight' and val.shape[1] == n_old:
                v = model.expand(val, idx, along=1)          # 읽기 무게 기록: 열 복사
                if key in ('z', 'x'):                        # 일정 없는 AdamW의 "기준 위치"는 값과 똑같이 반씩
                    v[:, idx] *= 0.5
                    v[:, n_old:] *= 0.5
                copied[key] = v
            elif val.shape[0] == n_old and k != 'step_w':
                v = model.expand(val, idx)                   # 노드별 기록: 부모 줄 복사
                if k == 'a_exc' and key in ('z', 'x'):       # 세기(log)의 기준 위치도 값과 똑같이 조정
                    v[idx] -= math.log(2)
                    v[n_old:] -= math.log(2)
                copied[key] = v
            else:
                copied[key] = val.clone()                    # 노드와 상관없는 값(걸음별 비중 등)은 그대로
        new_opt.state[p_new] = copied
    return new_opt


def evaluate(model, test, dev):
    # 시험 데이터 정확도
    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in test:
            correct += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()
    return correct / len(test.dataset)


def train_cc(model, train, test, epochs=20, grow_at=(), grow_to=None, mode='busy', opt_kind='adam',
             lr=3e-3, cosine=True, log=print):
    # 학습 + (정해진 바퀴마다) 노드 늘리기
    #   grow_at : 노드를 늘릴 바퀴 번호들 (예: (2, 4, 6, 8, 10) → 그 바퀴가 끝난 뒤 늘림). 비우면 고정 크기
    #   grow_to : 최종 노드 수. 늘릴 때마다 (grow_to - 처음 노드 수) / 늘리는 횟수 만큼 추가
    #   mode    : 'busy'(바쁜 노드부터) 또는 'random'(무작위, 비교용)
    #   opt_kind: 'adam' 또는 'sf'(일정 없는 AdamW). 'sf'면 코사인 일정은 쓰지 않음
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(dev)
    opt = make_optimizer(model, opt_kind, lr)
    if opt_kind == 'sf':
        opt.train()
    total, step = epochs * len(train), 0                     # 전체 학습 횟수, 지금까지 횟수
    per_grow = ((grow_to or model.n) - model.n) // max(1, len(grow_at))   # 한 번에 늘릴 노드 수
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        for i, (x, y) in enumerate(train):
            x, y = x.to(dev), y.to(dev)
            if cosine and opt_kind == 'adam':                # 코사인: 학습률을 처음엔 크게 → 끝으로 갈수록 0에 가깝게
                for g in opt.param_groups:
                    g['lr'] = lr * 0.5 * (1 + math.cos(math.pi * step / total))
            loss = F.cross_entropy(model(x), y)              # 순전파 + 오차
            opt.zero_grad()
            loss.backward()                                  # 역전파
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 기울기 자르기
            if grow_at:
                model.accumulate_busy()                      # 바쁨 점수 쌓기 (늘릴 계획이 있을 때만)
            opt.step()                                       # 한 걸음 배우기
            step += 1
            if i % 200 == 0:
                log(f'    epoch {ep} batch {i}/{len(train)} loss {loss.item():.3f} 노드 {model.n}')
        if ep in grow_at and per_grow > 0:                   # 이번 바퀴가 늘리는 바퀴면
            if mode == 'busy':
                idx = torch.topk(model.busy, per_grow).indices   # 바쁨 점수가 높은 노드
            else:
                idx = torch.randperm(model.n, device=model.busy.device)[:per_grow]   # 무작위 노드
            old_named = dict(model.named_parameters())       # 나누기 전 값 목록 (기록 복사용)
            n_old = model.split(idx)                         # 나누기
            opt = grow_optimizer(model, opt, old_named, opt_kind, lr, idx, n_old)   # 학습 도구 맞추기
            log(f'  → {ep}바퀴 뒤 노드 {n_old} → {model.n}개')
    if opt_kind == 'sf':
        opt.eval()                                           # 일정 없는 AdamW는 평가 전에 평가 모드로 (평균 위치 사용)
    acc = evaluate(model, test, dev)
    params = sum(p.numel() for p in model.parameters())
    return params, acc, time.time() - t0


def growth_report(model):
    # 자라서 생긴 노드가 어디에 몰렸는지 (영역별 비율, 억제 노드 비율)
    b = model.born.bool()
    if b.sum() == 0:
        return None
    reg = model.region[b]
    share = [(reg == r).float().mean().item() for r in range(3)]   # 겉면, 중간, 핵심 비율
    inh = model.is_inh[b].float().mean().item()              # 새 노드 중 억제 노드 비율
    return {'surface': share[0], 'middle': share[1], 'core': share[2], 'inh': inh}
