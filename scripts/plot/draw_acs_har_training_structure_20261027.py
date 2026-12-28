"""Draw an editable SVG and matching PNG from the actual pilot implementation.

No model execution and no fabricated signal trace. Coordinates and labels are shared
between the vector and raster renderers so the figure remains easy to edit.
"""
from pathlib import Path
import hashlib
import json
import math
from html import escape
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'paper/results/20261027_acs_har_model_structure'
OUT.mkdir(parents=True, exist_ok=True)
W, H = 1800, 1410
S = 2
FONT = '/System/Library/Fonts/STHeiti Light.ttc'
BOLD = '/System/Library/Fonts/STHeiti Medium.ttc'
INK = '#203344'
MUTED = '#536579'
LINE = '#627588'
BLUE = '#355D91'
TEAL = '#087F78'
WHITE = '#FFFFFF'
image = Image.new('RGB', (W*S, H*S), WHITE)
draw = ImageDraw.Draw(image)
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
       '<rect width="100%" height="100%" fill="white"/>']

def rect(x, y, w, h, fill, stroke='#CCD7E2', radius=13, width=2):
    draw.rounded_rectangle((x*S, y*S, (x+w)*S, (y+h)*S), radius=radius*S,
                           fill=fill, outline=stroke, width=width*S)
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
               f'fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')

def text(x, y, value, size=27, color=INK, bold=False, anchor='center'):
    font = ImageFont.truetype(BOLD if bold else FONT, size*S)
    bbox = draw.textbbox((0, 0), value, font=font)
    width, height = bbox[2]-bbox[0], bbox[3]-bbox[1]
    left = x*S - width/2 if anchor == 'center' else x*S
    top = y*S - height/2 - bbox[1]
    draw.text((left, top), value, font=font, fill=color)
    alignment = 'middle' if anchor == 'center' else 'start'
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{alignment}" dominant-baseline="central" '
               f'font-family="STHeiti, PingFang SC, Microsoft YaHei, sans-serif" font-size="{size}" '
               f'font-weight="{600 if bold else 400}" fill="{color}">{escape(value)}</text>')

def arrow(points, color=LINE, width=3, dashed=False):
    points = [(float(x), float(y)) for x,y in points]
    if dashed:
        for (x1,y1),(x2,y2) in zip(points,points[1:]):
            length=math.hypot(x2-x1,y2-y1)
            for offset in range(0, int(length), 15):
                a=offset/max(length,1); b=min(offset+8,length)/max(length,1)
                draw.line(((x1+(x2-x1)*a)*S,(y1+(y2-y1)*a)*S,
                           (x1+(x2-x1)*b)*S,(y1+(y2-y1)*b)*S),fill=color,width=width*S)
    else:
        draw.line([(x*S,y*S) for x,y in points],fill=color,width=width*S,joint='curve')
    x2,y2=points[-1]; x1,y1=points[-2]
    a=math.atan2(y2-y1,x2-x1)
    ends=[(x2,y2),(x2-12*math.cos(a-.45),y2-12*math.sin(a-.45)),
          (x2-12*math.cos(a+.45),y2-12*math.sin(a+.45))]
    draw.polygon([(x*S,y*S) for x,y in ends],fill=color)
    svg.append('<polyline points="'+' '.join(f'{x},{y}' for x,y in points)+f'" fill="none" stroke="{color}" '
               f'stroke-width="{width}"'+(' stroke-dasharray="8 7"' if dashed else '')+'/>')
    svg.append('<polygon points="'+' '.join(f'{x:.2f},{y:.2f}' for x,y in ends)+f'" fill="{color}"/>')

def box(x,y,w,h,label,sub=None,fill='#F2F5F9',stroke='#C4D0DE',color=INK,size=28):
    rect(x,y,w,h,fill,stroke)
    if sub:
        text(x+w/2,y+h/2-16,label,size,color,True)
        text(x+w/2,y+h/2+22,sub,size-4,MUTED)
    else:
        text(x+w/2,y+h/2,label,size,color,True)

text(900,58,'纯监督与 ACS-HAR：模型相同，训练方式不同',43,bold=True)
text(900,109,'本次皮划艇实验 · 6轴 IMU 输入 · 每个采样点识别一个相位',27,MUTED)

# Shared inference architecture, exactly matching model.py at the stated abstraction.
rect(40,153,1720,246,'#F8FAFC','#CED8E2',18)
text(72,190,'两种方法共同使用的模型 Fθ',30,bold=True,anchor='left')
network = [
    (70,205,'6轴 IMU','4秒 / 400个点'),
    (325,205,'输入编码','卷积嵌入'),
    (580,295,'PConv 特征块','部分通道卷积 · 4个阶段'),
    (925,245,'双向 GRU','利用前后时序'),
    (1220,510,'逐点分类','特征投影 → 恢复400点 → 判4类'),
]
for i,(x,w,label,sub) in enumerate(network):
    box(x,236,w,92,label,sub,fill=('#E8F4F1' if i==2 else '#EEF3F8'),size=28)
    if i<len(network)-1:
        nx=network[i+1][0]
        arrow([(x+w,282),(nx,282)])
text(1470,367,'输出：入水、拉桨、出水、回桨',25,MUTED)

# Pure supervision: true labels supply the only loss.
rect(40,431,1720,255,'#F8FAFE','#BCCEE2',18)
text(72,472,'A  纯监督：只从人工标签学习',32,BLUE,True,anchor='left')
for x,w,label,sub in [
    (80,220,'有标签信号','少量人工标注'),
    (390,220,'弱增强','轻微改变幅值'),
    (710,220,'模型 Fθ','上方同一结构'),
    (1030,230,'逐点预测','预测四个相位'),
    (1410,310,'监督损失 Ls','与真实标签比较'),
]:
    box(x,523,w,82,label,sub,fill='#EAF0F9',stroke='#AFC5E1',color=BLUE,size=27)
for x1,x2 in [(300,390),(610,710),(930,1030),(1260,1410)]:
    arrow([(x1,564),(x2,564)],BLUE)
arrow([(190,605),(190,652),(1565,652),(1565,605)],BLUE,2)
rect(700,631,345,40,'#F8FAFE','#F8FAFE',1,1)
text(872,650,'真实标签提供标准答案',24,BLUE)

# ACS-HAR, three calls to a shared model within each training step.
rect(40,718,1720,540,'#F7FBFA','#AFCFC8',18)
text(72,762,'B  ACS-HAR：保留人工标签，再利用无标签信号',32,TEAL,True,anchor='left')
label_y=815
box(80,label_y,210,80,'有标签信号',fill='#EAF0F9',stroke='#AFC5E1',color=BLUE,size=27)
box(360,label_y,200,80,'弱增强',fill='#EAF0F9',stroke='#AFC5E1',color=BLUE,size=27)
box(640,label_y,250,80,'模型 Fθ',fill='#EAF0F9',stroke='#AFC5E1',color=BLUE,size=27)
box(1000,label_y,310,80,'预测与人工标签比较',fill='#EAF0F9',stroke='#AFC5E1',color=BLUE,size=26)
box(1430,label_y,290,80,'监督损失 Ls',fill='#EAF0F9',stroke='#AFC5E1',color=BLUE,size=27)
for x1,x2 in [(290,360),(560,640),(890,1000),(1310,1430)]: arrow([(x1,855),(x2,855)],BLUE)

box(80,1001,210,82,'同一段','无标签信号',fill='#E8F4F0',stroke='#AFCFC8',color=TEAL,size=28)
box(360,935,200,82,'弱增强','轻微变化',fill='#E8F4F0',stroke='#AFCFC8',color=TEAL,size=27)
box(360,1085,200,82,'强增强','较大变化',fill='#E8F4F0',stroke='#AFCFC8',color=TEAL,size=27)
arrow([(290,1042),(325,1042),(325,976),(360,976)],TEAL)
arrow([(325,1042),(325,1126),(360,1126)],TEAL)
for y in [935,1085]:
    box(640,y,250,82,'模型 Fθ',fill='#E8F4F0',stroke='#AFCFC8',color=TEAL,size=28)
    arrow([(560,y+41),(640,y+41)],TEAL)
    arrow([(890,y+41),(1000,y+41)],TEAL)
box(1000,935,310,82,'时间对齐＋动态筛选','弱预测生成临时答案',fill='#E8F4F0',stroke='#AFCFC8',color=TEAL,size=27)
box(1430,935,290,82,'通过筛选的临时答案',fill='#E8F4F0',stroke='#AFCFC8',color=TEAL,size=25)
arrow([(1310,976),(1430,976)],TEAL)
box(1000,1085,310,82,'强视图预测','与临时答案保持一致',fill='#E8F4F0',stroke='#AFCFC8',color=TEAL,size=27)
box(1430,1085,290,82,'无标签损失','Lu ＋ 0.05 Li',fill='#D7ECE5',stroke='#8FB8AC',color=TEAL,size=28)
arrow([(1310,1126),(1430,1126)],TEAL)
arrow([(1575,1017),(1575,1085)],TEAL)
text(80,1213,'三个 Fθ 共享参数',26,TEAL,True,anchor='left')
text(880,1213,'时间扭曲会移动边界，临时答案的位置也同步移动。',25,MUTED,anchor='left')

text(450,1310,'纯监督：L = Ls',29,BLUE,True)
text(1275,1310,'ACS-HAR：L = Ls + Lu + 0.05 Li',29,TEAL,True)
text(900,1370,'测试时只运行上方模型；数据增强、临时答案和动态筛选只用于训练。',26,MUTED)
svg.append('</svg>')
(OUT/'supervised_vs_acshar_structure.svg').write_text('\n'.join(svg),encoding='utf-8')
# One high-resolution raster export; no editing of pre-existing images.
image.save(OUT/'supervised_vs_acshar_structure.png',dpi=(240,240))
sources=[
    'src/main/acs_har_pilot_20261026/model.py',
    'src/main/acs_har_pilot_20261026/method.py',
    'src/main/acs_har_pilot_20261026/run_pilot.py',
    'src/main/acs_har_pilot_20261026/upstream_backbone_port.py',
]
manifest={
    'date':'2026-10-27','construction':'editable SVG and direct Pillow raster drawing',
    'source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
    'scope':'actual dense kayak pilot implementation, shared architecture and two training regimes',
    'backbone':['patch embedding','four PConv stages','Bi-GRU','feature projection','97-to-400 feature interpolation','pointwise four-class head'],
    'notes':['The three F_theta nodes in ACS-HAR share trainable parameters.',
             'Weak probabilities are detached, warped to the strong-view time map, and thresholded.',
             'Unlabeled loss shown is Lu + 0.05 Li; true-label branch adds Ls.',
             'EMA evaluation weights are used by both experiments; omitted from this simple training diagram.',
             'PConv applies Conv1d to one quarter of channels; others pass through before channel mixing.'],
    'caption':'两种方法使用相同的PConv＋双向GRU逐点模型。纯监督从人工标签学习；ACS-HAR增加无标签弱/强视图的一致性训练，所有分支共享参数。',
    'outputs':['supervised_vs_acshar_structure.png','supervised_vs_acshar_structure.svg'],
    'feishu_uploaded':False,
}
(OUT/'figure_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'png':str(OUT/'supervised_vs_acshar_structure.png'),
                  'svg':str(OUT/'supervised_vs_acshar_structure.svg')},ensure_ascii=False))
