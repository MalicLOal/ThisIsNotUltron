# ============================================================
# 학습된 구형 모델(v6.2)이 숫자를 볼 때, 구 안의 노드들이 걸음마다 어떻게 켜지는지
# 저장해서 웹 브라우저에서 3D로 재생하는 코드 (주석 버전)
#
# 하는 일
#   1. field_net_v6_2.py의 구형 모델을 학습 (퍼짐 8번, 시드 0)
#      → 학습이 끝나면 sphere_v62.pt 파일로 저장해 둠
#      → 다음에 다시 실행하면 저장된 파일을 불러와서 학습을 건너뜀
#   2. 시험 이미지 중 숫자 0~9를 하나씩 골라 모델에 보여 주고,
#      노드 1,280개의 상태(켜짐 정도, 피로도)를 8걸음 동안 기록
#   3. 그 기록을 그림 재생 페이지(sphere_replay.html) 하나에 담아 저장
#      → 파일을 더블클릭하면 크롬 같은 브라우저에서 바로 열림 (인터넷 필요 없음)
#
# 실행: 이 파일을 field_net_v6_2.py와 같은 폴더에 두고  python replay_v62.py
# ============================================================

import os                            # 파일이 있는지 확인하는 도구
import json                          # 기록을 글자(JSON)로 바꿔 페이지에 넣는 도구
import torch                         # PyTorch
from torchvision import datasets, transforms   # MNIST 데이터
from field_net_v6_2 import SphereFieldNet, run, N_SURF, N_MID   # v6.2 파일에서 모델과 학습 함수를 가져옴

MODEL_FILE = 'sphere_v62.pt'         # 학습된 모델을 저장할 파일 이름
PAGE_FILE  = 'sphere_replay.html'    # 만들 재생 페이지 이름


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'   # GPU 있으면 GPU
    tf = transforms.ToTensor()
    train = torch.utils.data.DataLoader(datasets.MNIST('data', True, tf, download=True), batch_size=128, shuffle=True)
    test_set = datasets.MNIST('data', False, tf, download=True)
    test = torch.utils.data.DataLoader(test_set, batch_size=1000)

    # --- 1. 모델 준비: 저장된 게 있으면 불러오고, 없으면 학습 ---
    torch.manual_seed(0)
    model = SphereFieldNet(steps=8)
    if os.path.exists(MODEL_FILE):
        model.load_state_dict(torch.load(MODEL_FILE, map_location='cpu'))   # 저장된 숫자들을 모델에 채워 넣음
        model.to(dev)
        print(f'{MODEL_FILE}를 불러왔어요 (학습 건너뜀).')
    else:
        print('구형 모델 학습 중 (퍼짐 8번, 시드 0)...')
        params, acc = run(model, train, test)                # v6.2와 같은 학습
        torch.save(model.state_dict(), MODEL_FILE)           # 다음에 다시 쓰려고 저장
        print(f'학습 끝: 파라미터 {params}, 정확도 {acc:.4f} → {MODEL_FILE}에 저장')
    model.eval()                                             # 평가 모드

    # --- 2. 숫자 0~9를 하나씩 골라서 기록 ---
    picks = {}                                               # 숫자 → 시험 이미지 번호
    for idx in range(len(test_set)):
        label = int(test_set[idx][1])                        # 이 이미지의 정답 숫자
        if label not in picks:
            picks[label] = idx                               # 처음 나온 이미지를 그 숫자의 대표로
        if len(picks) == 10:
            break

    keep = torch.sigmoid(model.recover_raw).detach().cpu()  # 노드별 피로 유지 비율 (피로도 계산에 씀)
    samples = []
    with torch.no_grad():                                    # 기록만 하니까 기울기 계산은 끔
        for label in range(10):
            img, _ = test_set[picks[label]]                  # 이미지 (1 x 28 x 28)
            out, hist = model(img.unsqueeze(0).to(dev), record=True)   # 걸음마다 노드 상태 기록
            pred = int(out.argmax(1).item())                 # 모델이 고른 숫자
            states, tireds = [], []
            tired = torch.zeros(model.n)                     # 피로도를 모델과 같은 규칙으로 다시 계산
            for s in hist:                                   # 걸음 하나씩
                s = s[0].cpu()                               # 노드 1,280개 상태
                tired = keep * tired + s                     # 피로도 = 남은 피로 + 새로 켜진 만큼
                states.append([round(float(v), 2) for v in s])     # 소수 둘째 자리까지만 (파일 크기 줄이기)
                tireds.append([round(float(v), 2) for v in tired])
            samples.append({
                'label': label,                              # 정답
                'pred': pred,                                # 모델의 답
                'image': [round(float(v), 2) for v in img.flatten()],   # 28x28 픽셀
                'states': states,                            # [걸음][노드] 켜짐 정도
                'tired': tireds,                             # [걸음][노드] 피로도
            })
            print(f'  숫자 {label}: 모델의 답 {pred}')

    data = {
        'pos': [[round(float(v), 3) for v in p] for p in model.pos.cpu()],   # 노드 위치
        'nSurf': N_SURF, 'nMid': N_MID,                      # 영역 구분용
        'samples': samples,
    }

    # --- 3. 재생 페이지 만들기: 아래 PAGE 글자 속 __DATA__ 자리에 기록을 끼워 넣음 ---
    html = PAGE.replace('__DATA__', json.dumps(data))
    with open(PAGE_FILE, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f'\n{PAGE_FILE}를 만들었어요. 파일을 더블클릭해서 브라우저로 열어 보세요.')


# ============================================================
# 재생 페이지 (HTML + JavaScript). 브라우저가 이걸 읽고 3D 구를 그림.
# 파이썬 코드가 아니라 페이지 내용이라 주석은 생략했어요.
# ============================================================
PAGE = r'''<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>구형 모델 v6.2 재생</title>
<style>
body{margin:0;font-family:system-ui,sans-serif;background:#111;color:#eee}
.wrap{max-width:900px;margin:0 auto;padding:16px}
.top{display:flex;gap:16px;align-items:center;flex-wrap:wrap}
button{background:#222;color:#eee;border:1px solid #444;border-radius:8px;padding:6px 12px;cursor:pointer}
button.on{border-color:#EF9F27;color:#EF9F27}
canvas#cv{width:100%;height:560px;display:block}
.bars{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:8px}
.bar{background:#1b1b1b;border-radius:8px;padding:8px 10px;font-size:13px;color:#aaa}
.bar b{display:block;font-size:20px;color:#eee}
.track{height:4px;background:#333;border-radius:2px;margin-top:6px}.fill{height:4px;background:#EF9F27;width:0}
.lg{font-size:13px;color:#aaa;display:flex;gap:16px;margin-top:6px}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}
</style></head><body><div class="wrap">
<div class="top"><canvas id="img" width="112" height="112" style="border:1px solid #444;border-radius:6px;image-rendering:pixelated"></canvas>
<div><div id="info" style="font-size:18px"></div><div id="digits" style="margin-top:8px;display:flex;gap:6px;flex-wrap:wrap"></div>
<div style="margin-top:8px;display:flex;gap:8px;align-items:center"><button id="play">일시정지</button><span id="step" style="color:#aaa"></span>
<label style="color:#aaa;font-size:13px"><input type="range" id="sp" min="1" max="10" value="4"> 속도</label></div></div></div>
<canvas id="cv"></canvas>
<div class="lg"><span><span class="dot" style="background:#EF9F27"></span>켜짐</span><span><span class="dot" style="background:#378ADD"></span>휴식 중 (피로)</span><span><span class="dot" style="background:#888"></span>꺼짐</span><span>드래그해서 돌려 보기</span></div>
<div class="bars"><div class="bar">겉면 켜짐<b id="v0">0%</b><div class="track"><div class="fill" id="f0"></div></div></div>
<div class="bar">중간 켜짐<b id="v1">0%</b><div class="track"><div class="fill" id="f1"></div></div></div>
<div class="bar">핵심 켜짐<b id="v2">0%</b><div class="track"><div class="fill" id="f2"></div></div></div></div>
</div><script>
const D=__DATA__;const P=D.pos,N=P.length,S=D.nSurf,M=D.nMid;
let cur=0,t=0,playing=true,ang=0,tilt=0.35,drag=null,last=0;
const dg=document.getElementById('digits');
D.samples.forEach((s,i)=>{const b=document.createElement('button');b.textContent=s.label;b.onclick=()=>{cur=i;t=0;show()};dg.appendChild(b)});
function show(){const s=D.samples[cur];[...dg.children].forEach((b,i)=>b.className=i===cur?'on':'');
 document.getElementById('info').innerHTML='정답 <b>'+s.label+'</b> · 모델의 답 <b style="color:'+(s.pred===s.label?'#5DCAA5':'#F09595')+'">'+s.pred+'</b>';
 const c=document.getElementById('img').getContext('2d'),im=c.createImageData(28,28);
 for(let i=0;i<784;i++){const v=Math.round(s.image[i]*255);im.data.set([v,v,v,255],i*4)}
 const tmp=document.createElement('canvas');tmp.width=28;tmp.height=28;tmp.getContext('2d').putImageData(im,0,0);c.imageSmoothingEnabled=false;c.drawImage(tmp,0,0,112,112)}
function stats(){const st=D.samples[cur].states[t],on=[0,0,0],cnt=[S,M,N-S-M];
 for(let i=0;i<N;i++)if(st[i]>0.05)on[i<S?0:i<S+M?1:2]++;
 for(let k=0;k<3;k++){const p=Math.round(100*on[k]/cnt[k]);document.getElementById('v'+k).textContent=p+'%';document.getElementById('f'+k).style.width=p+'%'}
 document.getElementById('step').textContent='걸음 '+(t+1)+' / '+D.samples[cur].states.length}
const cv=document.getElementById('cv'),ctx=cv.getContext('2d');
function resize(){const r=cv.getBoundingClientRect(),d=devicePixelRatio||1;cv.width=r.width*d;cv.height=r.height*d;ctx.setTransform(d,0,0,d,0,0)}
resize();addEventListener('resize',resize);
cv.onmousedown=e=>drag=[e.clientX,e.clientY];onmouseup=()=>drag=null;
onmousemove=e=>{if(!drag)return;ang+=(e.clientX-drag[0])*0.01;tilt+=(e.clientY-drag[1])*0.01;drag=[e.clientX,e.clientY]};
const order=[...Array(N).keys()];
function draw(){const w=cv.clientWidth,h=cv.clientHeight,cx=w/2,cy=h/2,sc=Math.min(w,h)*0.42,ca=Math.cos(ang),sa=Math.sin(ang),ct=Math.cos(tilt),st=Math.sin(tilt);
 const S0=D.samples[cur],s=S0.states[t],td=S0.tired[t];ctx.clearRect(0,0,w,h);
 ctx.beginPath();ctx.arc(cx,cy,sc,0,7);ctx.strokeStyle='rgba(136,136,136,.35)';ctx.setLineDash([4,4]);ctx.stroke();ctx.setLineDash([]);
 const pr=P.map(([x,y,z])=>{const x1=x*ca+z*sa,z1=-x*sa+z*ca,y2=y*ct-z1*st,z2=y*st+z1*ct,f=3/(3+z2);return[cx+x1*sc*f,cy+y2*sc*f,z2,f]});
 order.sort((a,b)=>pr[b][2]-pr[a][2]);
 for(const i of order){const[px,py,,f]=pr[i],r=(i<S?2.6:2.1)*f,v=s[i];
  if(v>0.05){ctx.fillStyle='rgba(239,159,39,'+(0.15*v)+')';ctx.beginPath();ctx.arc(px,py,r*3.2,0,7);ctx.fill();ctx.fillStyle='rgba(239,159,39,'+(0.45+0.55*v)+')';ctx.beginPath();ctx.arc(px,py,r*1.35,0,7);ctx.fill()}
  else if(td[i]>0.12){ctx.fillStyle='rgba(55,138,221,'+Math.min(.75,.25+td[i]*.35)+')';ctx.beginPath();ctx.arc(px,py,r,0,7);ctx.fill()}
  else{ctx.fillStyle='rgba(136,136,136,.25)';ctx.beginPath();ctx.arc(px,py,r*.85,0,7);ctx.fill()}}}
function loop(ts){if(!drag)ang+=0.003;const iv=1300-document.getElementById('sp').value*110;
 if(playing&&ts-last>iv){last=ts;t=(t+1)%D.samples[cur].states.length;stats()}draw();requestAnimationFrame(loop)}
document.getElementById('play').onclick=function(){playing=!playing;this.textContent=playing?'일시정지':'재생'};
show();stats();requestAnimationFrame(loop);
</script></body></html>'''


if __name__ == '__main__':
    main()
