"""Stage 076 · model topology, independent of Fig. 5. Run from the project root.

The waveform, attention cells and phase ribbon are schematic, not observations.
Only reads the frozen protocol and recorded shape checks. No model loading.
"""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle
from plot_oxford_20261221 import Canvas, DEFAULT, ROOT, INK, MUTED, COPYRIGHT, fonts

TEAL = ("#007F76", "#AAE6DB", "#E7FBF6")
BLUE = ("#2064B5", "#9CC8FF", "#DFEEFF")
GREY = ("#526A7E", "#BCCEDB", "#EDF3F7")


def draw(out=DEFAULT):
    work = ROOT / "experiments/oxford_compare/20261221/gpu_v1"
    test = json.loads((work / "p0.json").read_text())
    plan = ROOT / "configs/oxford_compare/protocol.yaml"
    assert hashlib.sha256(plan.read_bytes()).hexdigest() == test["plan"]
    assert test["status"] == "passed" and test["shapes"]["120"] == [[3, 3, 120], [3, 64, 60]]
    assert "LIMU-BERT" in plan.read_text()
    fonts()
    c = Canvas(650)
    ax = c.ax

    def slab(x, y, tone, w=12, h=58, slant=10):
        edge, face, top = tone
        for dx, fill in [(-4, top), (0, face)]:
            a, b = x-w/2+dx, y-h/2+slant/2
            ax.add_patch(Polygon([(a,b), (a+w,b-slant), (a+w,b+h-slant), (a,b+h)],
                                 fc=fill, ec=edge, lw=1, zorder=5))
        c.line(x-w/2-4, b, x-w/2, b, edge)

    def dot(x, y, r, fill, edge="none"):
        ax.add_patch(Circle((x, y), r, fc=fill, ec=edge, lw=1.15, zorder=5))

    def residual(x, y, tone, count):
        # Each short-cut and its two convolutions meet at the same sum node.
        for i in range(count):
            a = x + i*62
            b = a + 50
            c.line(a, y, b, y, tone[0], 1.25)
            ax.plot([a,a,b,b], [y,y-46,y-46,y-8], color=tone[0], lw=1.1)
            dot(a, y, 2.4, tone[0])
            for k in (15, 32):
                slab(a+k, y, tone, 9, 50, 8)
            dot(b, y, 7.6, "white", tone[0])
            c.center(b, y-0.7, "+", 13, tone[0], True)
            if i < count-1:
                c.line(b+7, y, a+62, y, tone[0], 1.2)

    def grid(x, y, tone, attention=False):
        for i in range(6):
            for j in range(6):
                level = (2 if i==j else int(abs(i-j)<3)) if attention else (3*i+2*j+i*j)%3
                ax.add_patch(Rectangle((x-30+j*10, y-30+i*10), 8.5, 8.5,
                                       fc=tone[2-level], ec=tone[1], lw=0.32))

    def waveform(x, y, n):
        t = np.linspace(0,1,120)
        for k in range(n):
            z = np.sin(4*np.pi*t+k*1.3) + .5*np.cos(10*np.pi*t+k)
            z += (1-2*(k%2))*np.exp(-((t-.31-.02*k)/.055)**2)*1.35
            ax.plot(x+98*(t-.5),y+(k-(n-1)/2)*(20 if n==3 else 13)+z*2.6,
                    color=MUTED, lw=1.1, solid_capstyle="round")

    def alignment(x,y):
        for i in range(9):
            a, b = y+(i-4)*8, y+(i-4)*5
            c.line(x-17,a,x+17,b,"#B6C9D5",.95)
            dot(x-17,a,2.6,GREY[0])
        for i in range(5):
            dot(x+17,y+(i-2)*10,3.1,GREY[0])

    def row(y, har):
        name, coding, raw, axes, rate, channels = (
            ("Oxford HARNet5", "H1 预训练   /   H2 随机", "H0", "三轴加速度", 30, 3) if har else
            ("LIMU-BERT", "L3 预训练   /   L4 随机", "L0", "六轴 IMU", 20, 6))
        c.text(32, y-104, name, 17, INK, True)
        c.text(263, y-104, coding, 13.4, TEAL[0], True)
        c.text(1248, y-104, raw+" 直接使用原始信号，跳过编码器", 13, MUTED, False, "right")
        waveform(86,y,channels)
        captions = [(86,axes, str(rate)+" Hz"), (207,"卷积 k=5" if har else "线性嵌入",
                     "120 × 64" if har else "80 × 72"),
                    (346, "残差块 × 2" if har else "Transformer", "卷积 k=5" if har else "第 1 次迭代"),
                    (484, "低通后减半" if har else "编码特征", "60 × 64" if har else "80 × 72"),
                    (600, "时间对齐","50 步"), (727,"LN + 1×1","50 × 256"),
                    (920, "时序卷积", "4 个残差块"), (1093,"1×1 分类","50 × 4"),
                    (1204, "插值 × 8","400 × 4")]
        for x,label,size in captions:
            c.center(x,y-68,label,12.8,INK,True)
            c.center(x,y+57,size,12.6,MUTED)
        for x in [195,207,219]:
            slab(x,y,TEAL,16,54,10)
        if har:
            residual(290,y,TEAL,2)
        else:
            for x in [299,311,323]:
                slab(x,y,TEAL,14,46,10)
            grid(358,y,TEAL,True)
        grid(484,y,TEAL)
        alignment(600,y)
        for x in (719,735):
            slab(x,y,BLUE,14)
        residual(803,y,BLUE,4)
        slab(1093,y,BLUE,17)
        for a,b in [(140,183),(235,285 if har else 281),(416,447),(520,575),(625,702),
                    (751,799),(1049,1075),(1110,1150)]:
            c.arrow(a,y,b,y,MUTED)
        for dy in range(-3,4):
            c.line(1155,y,1182,y+dy*8, GREY[0], .9)
        for j, color in enumerate(["#2978CE","#13A895","#F1A43C","#8B77C5"]):
            ax.add_patch(Rectangle((1189+j*15,y-12),14.5,24,fc=color,ec="none"))
        # Alternative routes. Never add raw data to encoder outputs.
        for a,b in [(158,262),(436,553)]:
            ax.plot([a,b],[y+92]*2, color=MUTED, lw=1.1, ls="--")
        ax.plot([158,158],[y+8,y+92],color=MUTED,lw=1.1,ls="--")
        ax.plot([553,553],[y+92,y+15],color=MUTED,lw=1.1,ls="--")
        c.arrow(553,y+16,553,y+3,MUTED)
        c.center(348,y+91,raw+"    "+str(rate*4)+" × "+str(channels)+"  直通",12.6,MUTED,True)
        c.center(927,y+92, "膨胀率   1、2、4、8",12,MUTED)

    c.text(32,38,"两种冻结编码器与原始信号对照",21,INK,True)
    for x,tone,label in [(821,TEAL,"冻结参数"),(976,BLUE,"训练参数"),(1130,GREY,"固定操作")]:
        slab(x,38,tone,14,19,6)
        c.text(x+19,38,label,13.7,tone[0],True)
    for y in (78,319,558):
        c.line(32,y,1248,y)
    row(207,True)
    row(448,False)
    c.text(32,586,"每窗 4 秒。实线与虚线表示不同实验，各组独立训练。维度为时间步 × 通道数。",13.1,INK)
    c.text(32,621,"波形、特征矩阵和四色相位条仅作结构示意。",12.3,MUTED)
    c.text(1248,621,COPYRIGHT,11.4,MUTED,False,"right")
    out.mkdir(parents=True,exist_ok=True)
    c.save(out,"networks")


if __name__=="__main__":
    draw()
