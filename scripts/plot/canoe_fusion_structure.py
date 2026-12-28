"""Draw the 2 x 2 design and the shared online path for the canoe report."""
from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/canoe_fusion_realtime_v1/structure.png'
S = 2
W, H = 1320, 837
image = Image.new('RGB', (W*S, H*S), 'white')
d = ImageDraw.Draw(image)
BLACK, BLUE, ORANGE, TEAL = '#111111', '#1765AA', '#C46C13', '#007D78'
RULE = '#C9D2D9'


@lru_cache(None)
def font(size, bold):
    face = 'Medium' if bold else 'Light'
    return ImageFont.truetype(f'/System/Library/Fonts/STHeiti {face}.ttc', size*S, index=1)


def label(x, y, txt, size=25, bold=False, anchor='center', maxw=None):
    f = font(size, bold)
    l,t,r,b = d.textbbox((0,0), txt, font=f)
    if maxw is not None:
        assert (r-l)/S < maxw, (txt, (r-l)/S, maxw)
    x0 = x*S - l - ((r-l)/2 if anchor == 'center' else 0)
    y0 = y*S - (t+b)/2
    d.text((round(x0), round(y0)), txt, fill=BLACK, font=f)


def line(x1,y1,x2,y2,color=RULE,width=1):
    d.line((x1*S,y1*S,x2*S,y2*S),fill=color,width=round(width*S))


def arrow(x1,x2,y):
    line(x1,y,x2-4,y,BLACK,2)
    d.polygon([(x2*S,y*S),((x2-11)*S,(y-6)*S),((x2-11)*S,(y+6)*S)],fill=BLACK)


def frame(x1,y1,x2,y2,stroke,fill='#FFFFFF'):
    d.rounded_rectangle((x1*S,y1*S,x2*S,y2*S),radius=8*S,
                        fill=fill,outline=stroke,width=round(1.6*S))


label(660, 42, '单桨划艇的实时桨频计算', 36, True)
for x1,x2,text in [(38,320,'100 Hz 三轴角速度'),(380,595,'导数找峰'),
                   (655,974,'复核提前出现的峰'),(1034,1282,'确认后立即输出')]:
    frame(x1,93,x2,164,BLACK)
    label((x1+x2)/2,129,text,26,True,maxw=x2-x1-16)
for x in [320,595,974]:
    arrow(x+10,x+50,129)

label(173,224,'周期参考与选轴',24,True)
label(555,224,'仅用角速度',25,True)
label(1043,224,'加入腕部加速度',25,True)
line(38,253,1282,253,BLACK,1.5)
line(38,404,1282,404)
line(38,556,1282,556,BLACK,1.5)
line(313,254,313,556)
line(794,254,794,556)
for y,top,sub,color in [(329,'100 Hz 周期参考','频谱与自相关',BLUE),
                        (481,'25 Hz 周期参考','自相关与峰间隔',TEAL)]:
    line(44,y-35,44,y+35,color,6)
    label(178,y-21,top,25,True)
    label(178,y+22,sub,23)

def method(x,y,letter,name,desc,color):
    frame(x-200,y-41,x-151,y+8,color, '#FFF5E9' if color==ORANGE else '#F1F8FF' if color==BLUE else '#EDF9F7')
    label(x-175.5,y-16,letter,27,True)
    label(x-133,y-17,name,27,True,'left',324)
    label(x-199,y+31,desc,23,False,'left',427)

method(555,329,'A','角速度基线','根据预计周期复核提前峰',BLUE)
method(1043,329,'B','六轴融合','在 A 上增加相位匹配',ORANGE)
method(555,481,'C','轻量角速度对照','沿用 A 的提前峰复核规则',TEAL)
method(1043,481,'D','轻量六轴融合','在 C 上增加相位匹配',ORANGE)
frame(42,577,91,626,ORANGE,'#FFF5E9')
label(66,602,'E',27,True)
label(111,602,'轻量融合 + 谐波复核',27,True,'left')
label(416,602,'在 D 上复查两倍、三倍周期，证据接近时选有峰间隔支持的短周期。',23,False,'left',865)
line(38,646,1282,646,BLACK,1.5)
label(45,681,'周期参考使用过去 12 秒的数据，每 2 秒更新一次。五组的找峰频率均为 100 Hz。',24,False,'left',1210)
label(45,721,'首个有效峰记录时间，之后每确认一个有效间隔就立即输出一次。',24,False,'left',1210)
label(660,784,'桨频（桨/分钟）＝ 60 ÷ 相邻两次有效划桨的间隔（秒）',29,True)

OUT.parent.mkdir(parents=True,exist_ok=True)
image.save(OUT, optimize=True)
print(OUT)
