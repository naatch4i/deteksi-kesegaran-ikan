"""Aplikasi Web Deteksi Kesegaran Ikan - Kelompok 07 (Streamlit).

Jalankan : streamlit run app.py
Butuh    : model_kesegaran_ikan.keras dan class_names.json (satu folder dengan file ini)
Opsional : ringkasan_*.csv dan confusion_matrix_*.png (ditampilkan di tab "Tentang Model")
"""
import glob
import hashlib
import json
import os
import random
import time
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

# ============================================================ KONFIGURASI
IMG = 224                                   
MODEL_PATH = "model_kesegaran_ikan.keras"
CLASSES_PATH = "class_names.json"
CAMPUS = "Universitas Jabal Ghafur"
TEAM = [("Naatasya Chaizura", "22105111067"), ("Cut Nursilul", "23105111103")]
MAX_HISTORY = 24
RING_LEN = 339.29                         

FACTS = [
  "Mata: Ikan segar punya mata cembung, bening, dan jernih; ikan tidak segar tampak keruh, redup, dan cekung."
  "Insang: Ikan segar berwarna merah cerah hingga merah tua dengan lendir tipis bening; ikan tidak segar cenderung pucat, kecokelatan, keabuan, atau berlendir pekat."
  "Tekstur daging: Ikan segar padat dan elastis (cepat kembali saat ditekan); ikan tidak segar lembek, mudah hancur, dan seratnya rapuh."
  "Kulit & sisik: Ikan segar berkilau dengan sisik menempel kuat; ikan tidak segar kusam, kering/pecah, dan sisik mudah rontok."
  "Aroma: Ikan segar berbau khas laut atau jenis ikannya secara ringan; ikan tidak segar berbau amis menyengat, asam, atau busuk."

COMPARE = [  # (parameter, ciri segar, ciri tidak segar)
    ("👁️ Mata", "Cembung, utuh, dan jernih dengan pupil hitam cerah mengilat", "Cekung (tenggelam) dan keruh, tampak suram keabu-abuan"),
    ("𓆡 Insang", "Merah tua cerah dengan lapisan lendir tipis yang transparan", "Pucat, kecokelatan, atau abu-abu, tertutup lendir tebal dan keruh"),
    ("🐟︎ Kulit & lendir", "Sisik menempel kuat, kulit tampak cerah dan mengilap alami", "Sisik mudah rontok/terlepas, kulit tampak kusam, pudar, dan berlendir berlebih"),
    ("🥩 Daging", "Elastis, padat, melekat pada tulang", "Lembek, serat otot terlihat mulai hancur atau mudah sobek"),
    ("👃 Bau", "Segar, khas laut/air tawar", "Amis tajam, berbau busuk (amonia)"),
]

st.set_page_config(page_title="Deteksi Kesegaran Ikan", page_icon="🐋", layout="centered")

# ============================================================ TAMPILAN (CSS)
STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@400;500;600;700&family=Press+Start+2P&family=VT323&display=swap');
:root{--sky:#2f9bff;--sky-d:#1565c0;--coral:#ff6b4a;--cream:#fff8e7;--ink:#23324a;--mint:#6dffb3;--red:#ff5d6c}
.stApp{background:linear-gradient(180deg,#b9e3ff 0%,#e6f5ff 40%,#fff4e8 100%);color:var(--ink)}
.stApp,.stMarkdown,.stTabs button,.stRadio label,.stButton button,.stDownloadButton button{font-family:'Fredoka','Segoe UI',sans-serif}
.stMarkdown p,.stMarkdown li,.stRadio label p,.stToggle p,label p{color:var(--ink)}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1000px;padding-top:1.2rem;position:relative;z-index:1}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#fff8e7,#e6f5ff)}

/* ---------- animasi ---------- */
@keyframes pop{from{opacity:0;transform:translateY(18px) scale(.94)}to{opacity:1;transform:none}}
@keyframes wiggle{0%,100%{transform:rotate(-8deg)}50%{transform:rotate(-2deg) scale(1.06)}}
@keyframes bob{0%,100%{transform:translateY(-5px)}50%{transform:translateY(6px)}}
@keyframes swim{from{left:105%}to{left:-12%}}
@keyframes rise{to{transform:translateY(-115vh) translateX(30px)}}
@keyframes wave{to{transform:translateX(-50%)}}
@keyframes typing{from{width:0}to{width:23ch}}
@keyframes caret{50%{border-color:transparent}}
@keyframes blink{50%{opacity:0}}
@keyframes marq{to{transform:translateX(-100%)}}
@keyframes glow{from{text-shadow:0 0 4px var(--mint)}to{text-shadow:0 0 14px var(--mint),0 0 2px #fff}}
@keyframes flicker{0%,100%{filter:brightness(1)}48%{filter:brightness(1.07)}50%{filter:brightness(.95)}}
@keyframes shake{0%,100%{transform:none}20%{transform:translateX(-8px)}40%{transform:translateX(8px)}60%{transform:translateX(-5px)}80%{transform:translateX(5px)}}
@keyframes ring{to{stroke-dashoffset:var(--off)}}
@keyframes grow{to{width:var(--w)}}
@keyframes press{0%,80%,100%{transform:none}90%{transform:translateY(4px)}}
@keyframes paddle{from{transform:translateX(-42px) scaleX(1)}to{transform:translateX(42px) scaleX(-1)}}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 #2f9bff66}50%{box-shadow:0 0 0 10px #2f9bff00}}

/* ---------- gelembung latar ---------- */
.bubbles{position:fixed;inset:0;overflow:hidden;pointer-events:none;z-index:0}
.bubbles span{position:absolute;bottom:-90px;border-radius:50%;border:1px solid #ffffffaa;
background:radial-gradient(circle at 30% 30%,#ffffffcc,#ffffff22 60%,transparent);animation:rise linear infinite}

/* ---------- hero ---------- */
.hero{position:relative;overflow:hidden;border-radius:28px;padding:34px 26px 74px;color:#fff;
background:linear-gradient(135deg,#2f9bff 0%,#1d6fe0 58%,#ff6b4a 135%);box-shadow:0 14px 34px #1565c055;animation:pop .8s both}
.hero .eyebrow{font-family:'Press Start 2P',monospace;font-size:.6rem;letter-spacing:1px;opacity:.9}
.hero h1{font-size:clamp(2rem,6.5vw,3.3rem)!important;margin:10px 0 4px!important;padding:0!important;font-weight:700!important;
color:#fff!important;text-shadow:0 4px 0 #0d47a1aa;line-height:1.1!important}
.hero .tagline{margin:0!important}
.typing{display:inline-block;font-family:'VT323',monospace;font-size:1.8rem;color:#fff;overflow:hidden;white-space:nowrap;
border-right:3px solid #fff;width:23ch;animation:typing 4s steps(23) infinite alternate,caret .7s step-end infinite}
.hero .sub{color:#eaf5ff!important;margin:6px 0 0!important;max-width:560px}
.swim{position:absolute;left:105%;font-size:1.9rem;animation:swim linear infinite;pointer-events:none}
.swim b{display:inline-block;animation:bob 1.6s ease-in-out infinite}
.wave{position:absolute;left:0;bottom:-1px;width:200%;height:48px;animation:wave 9s linear infinite}
.sticker{position:absolute;padding:6px 13px;border-radius:999px;background:#fff;color:var(--coral);font-weight:700;
font-size:.85rem;box-shadow:0 4px 0 #0003;animation:wiggle 3s ease-in-out infinite}
.s1{top:16px;right:18px}.s2{top:58px;right:34px;background:#fff3a8;color:#8a5a00;animation-delay:-1s}
.s3{bottom:12px;right:16px;background:var(--sky);color:#fff}

/* ---------- bubble fakta ---------- */
.fact{background:#fff;border:2px dashed var(--sky);border-radius:18px;padding:12px 16px;margin:18px 0 6px;
color:var(--ink);animation:bob 4s ease-in-out infinite}

/* ---------- clipboard tim ---------- */
.clip{position:relative;background:var(--cream);border:6px solid #d9b98a;border-radius:22px;padding:40px 24px 26px;
box-shadow:0 12px 28px #0002;margin:22px 0 8px;animation:pop .7s .15s both}
.clip:before{content:"";position:absolute;top:-17px;left:50%;width:120px;height:30px;transform:translateX(-50%);
background:linear-gradient(#c3c7cc,#8d939a);border-radius:8px;box-shadow:0 3px 0 #0003}
.tape{position:absolute;width:92px;height:24px;background:#8fd0ff99;top:8px}
.t1{left:8px;transform:rotate(-14deg)}.t2{right:8px;transform:rotate(14deg);background:#ffb3a199}
.clip h3{font-family:'Press Start 2P',monospace;font-size:.78rem;color:var(--sky-d);margin:0 0 10px;padding:0}
.row{display:flex;gap:12px;border-bottom:2px dashed #cdb89a;padding:7px 2px;color:var(--ink)}
.row .k{width:92px;flex:none;color:#b4552f;font-weight:600}
.members{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:12px;margin-top:14px}
.member{display:flex;align-items:center;gap:14px;background:#fff;border-radius:16px;padding:12px 14px;
box-shadow:0 6px 0 #0001;transition:transform .25s;animation:pop .6s both}
.member:hover{transform:translateY(-5px) rotate(-1.2deg)}
.avatar{width:54px;height:54px;flex:none;border-radius:50%;display:grid;place-items:center;font-weight:700;
font-size:1.4rem;color:#fff;background:linear-gradient(135deg,var(--sky),var(--coral));animation:pulse 3s infinite}
.mname{font-weight:600;font-size:1.05rem;color:var(--ink)}
.nim{font-family:'VT323',monospace;font-size:1.35rem;color:var(--sky-d);letter-spacing:1px}

/* ---------- mesin arcade ---------- */
.arcade{background:linear-gradient(#3a3f47,#23272d);border-radius:26px 26px 14px 14px;padding:16px 16px 18px;
box-shadow:0 18px 36px #0005,inset 0 2px 0 #fff2;margin:6px 0;animation:pop .6s both}
.marquee{font-family:'Press Start 2P',monospace;font-size:.6rem;color:var(--mint);background:#0b1d26;border-radius:10px;
padding:12px 0;margin-bottom:12px;overflow:hidden;white-space:nowrap;animation:glow 2s ease-in-out infinite alternate}
.marquee span{display:inline-block;padding-left:100%;animation:marq 14s linear infinite}
.screen{position:relative;border-radius:18px;padding:22px 18px;min-height:210px;border:8px solid #15191e;overflow:hidden;
background:radial-gradient(circle at 50% 35%,#146178,#082a38 75%);box-shadow:inset 0 0 40px #000a;
color:#d9fff0;font-family:'VT323',monospace;font-size:1.3rem;animation:flicker 4s infinite}
.screen:after{content:"";position:absolute;inset:0;pointer-events:none;background:repeating-linear-gradient(0deg,#0000 0 2px,#0003 2px 4px)}
.screen.bad{background:radial-gradient(circle at 50% 35%,#7a2a3a,#2a0c14 75%);animation:shake .6s 1,flicker 4s infinite}
.idle{text-align:center;position:relative;z-index:1}
.idle .fish{font-size:3rem;display:inline-block;animation:bob 1.4s ease-in-out infinite}
.idle .big{font-family:'Press Start 2P',monospace;font-size:clamp(.9rem,3.4vw,1.3rem);margin:12px 0;color:var(--mint);text-shadow:0 0 10px var(--mint)}
.blink{animation:blink 1s steps(2) infinite}
.res{display:flex;gap:20px;align-items:center;flex-wrap:wrap;position:relative;z-index:1}
.ring{width:132px;height:132px;flex:none}
.ring-bg{fill:none;stroke:#ffffff22;stroke-width:10}
.ring-fg{fill:none;stroke:var(--mint);stroke-width:10;stroke-linecap:round;stroke-dasharray:339.29;stroke-dashoffset:339.29;
transform:rotate(-90deg);transform-origin:60px 60px;filter:drop-shadow(0 0 6px var(--mint));animation:ring 1.4s .2s ease-out forwards}
.bad .ring-fg{stroke:#ff8a98;filter:drop-shadow(0 0 6px #ff8a98)}
.ring-txt{fill:#e8fff5;font-family:'Press Start 2P',monospace;font-size:15px}
.verdict{font-family:'Press Start 2P',monospace;font-size:clamp(1.05rem,4vw,1.7rem);margin:6px 0;color:var(--mint);text-shadow:0 0 12px currentColor}
.bad .verdict{color:#ff8a98}
.bars{margin-top:16px;position:relative;z-index:1}
.bar{display:flex;align-items:center;gap:10px;margin:6px 0}
.bar .n{width:118px;flex:none}.bar .p{width:64px;text-align:right}
.track{flex:1;min-width:90px;height:14px;background:#ffffff1f;border-radius:99px;overflow:hidden}
.fill{height:100%;width:0;border-radius:99px;background:linear-gradient(90deg,#3dd6a0,#9dffd0);animation:grow 1.2s .3s ease-out forwards}
.fill.bad{background:linear-gradient(90deg,#ff5d6c,#ffb3bb)}
.controls{display:flex;justify-content:space-between;align-items:center;margin-top:14px;padding:0 20px}
.joy{width:26px;height:26px;border-radius:50%;background:radial-gradient(circle at 30% 30%,#ff7a7a,#b3202a);box-shadow:0 10px 0 -2px #666,0 14px 0 -2px #333}
.btns i{display:inline-block;width:22px;height:22px;border-radius:50%;margin:0 5px;animation:press 2.4s infinite;
background:radial-gradient(circle at 30% 30%,#ff8a8a,#c0262f);box-shadow:0 4px 0 #6a1217}
.btns i:nth-child(odd){background:radial-gradient(circle at 30% 30%,#6aa6ff,#1f4fa8);box-shadow:0 4px 0 #14306b;animation-delay:.6s}
.btns i:nth-child(3){animation-delay:1.2s}.btns i:nth-child(4){animation-delay:1.8s}

/* ---------- catatan hasil, loading, statistik ---------- */
.note{border-radius:16px;padding:14px 16px;margin-top:12px;font-weight:500;color:var(--ink);animation:pop .5s both}
.note.ok{background:#e6fff3;border:2px solid #3dd6a0}.note.bad{background:#fff0f1;border:2px solid var(--red)}
.note.warn{background:#fff8e0;border:2px solid #ffb703}
.loading{text-align:center;padding:26px 0;font-weight:600;color:var(--sky-d)}
.loading .f{display:inline-block;font-size:2.4rem;animation:paddle 1s ease-in-out infinite alternate}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:8px 0 16px}
.stat{background:#fff;border-radius:18px;padding:14px 8px;text-align:center;color:var(--ink);box-shadow:0 6px 0 #0001;animation:pop .6s both}
.stat b{display:block;font-family:'Press Start 2P',monospace;font-size:1.3rem;color:var(--sky-d);margin-bottom:6px}

/* ---------- panduan & alur model ---------- */
.cmp{display:grid;grid-template-columns:128px 1fr 1fr;gap:8px;margin:8px 0}
.cmp div{background:#fff;border-radius:14px;padding:10px 12px;color:var(--ink);animation:pop .5s both;transition:transform .2s}
.cmp div:hover{transform:scale(1.02)}
.cmp .h{background:var(--sky);color:#fff;font-weight:700;text-align:center}.cmp .h.b{background:var(--coral)}
.cmp .k{background:var(--cream);font-weight:600}
.flow{display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:6px;margin:14px 0}
.flow div{background:#fff;border:2px solid #cfe6ff;border-radius:16px;padding:10px 14px;text-align:center;color:var(--ink);
font-weight:600;animation:pop .6s both}
.flow span{font-size:1.5rem;color:var(--coral);animation:blink 1.4s steps(2) infinite}
.footer{text-align:center;margin:30px 0 8px;color:#4b6384;font-size:.92rem}

/* ---------- komponen Streamlit ---------- */
.stTabs [data-baseweb="tab-list"]{gap:8px}
.stTabs [data-baseweb="tab"]{background:#fff;border-radius:999px;padding:8px 18px;height:auto;border:2px solid #cfe6ff;transition:all .2s}
.stTabs [data-baseweb="tab"]:hover{transform:translateY(-2px);border-color:var(--sky)}
.stTabs [aria-selected="true"]{background:var(--sky);border-color:var(--sky)}
.stTabs [aria-selected="true"],.stTabs [aria-selected="true"] *{color:#fff!important}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none}
.stButton>button,.stDownloadButton>button{border-radius:999px;border:0;background:linear-gradient(135deg,var(--sky),#1d6fe0);
box-shadow:0 5px 0 #0d47a1;padding:.5rem 1.3rem;transition:transform .15s,box-shadow .15s}
.stButton>button p,.stDownloadButton>button p{color:#fff!important;font-weight:600}
.stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-2px);box-shadow:0 7px 0 #0d47a1}
.stButton>button:active,.stDownloadButton>button:active{transform:translateY(3px);box-shadow:0 2px 0 #0d47a1}
[data-testid="stFileUploaderDropzone"]{background:#fff;border:3px dashed var(--sky);border-radius:20px;transition:all .2s}
[data-testid="stFileUploaderDropzone"]:hover{background:#f0f8ff;transform:scale(1.01)}
[data-testid="stImage"] img{border:10px solid #fff;border-bottom-width:28px;border-radius:6px;box-shadow:0 10px 24px #0003;
transform:rotate(-1.5deg);transition:transform .3s}
[data-testid="stImage"] img:hover{transform:rotate(0) scale(1.02)}
@media (max-width:640px){.cmp{grid-template-columns:1fr}.stats{grid-template-columns:1fr}}
</style>
"""


def html(markup: str) -> None:
    """Tampilkan HTML. Spasi awal & baris kosong dibuang agar tidak dianggap blok kode Markdown."""
    st.markdown("\n".join(l.strip() for l in markup.splitlines() if l.strip()), unsafe_allow_html=True)


# ============================================================ MODEL
@st.cache_resource(show_spinner=False)
def load_model():
    from tensorflow import keras  # diimpor di sini agar halaman cepat tampil
    model = keras.models.load_model(MODEL_PATH, compile=False)
    with open(CLASSES_PATH, encoding="utf-8") as f:
        return model, json.load(f)


def preprocess(img: Image.Image) -> np.ndarray:
    """Sama persis dengan pra-pemrosesan di notebook (Langkah 5)."""
    img = ImageOps.exif_transpose(img).convert("RGB").resize((IMG, IMG), Image.LANCZOS)
    return np.asarray(img, dtype=np.float32)[None]  # nilai 0-255, TANPA dibagi 255


def is_fresh(label: str) -> bool:
    return label.strip().lower() == "segar"


# ============================================================ KOMPONEN TAMPILAN
def render_background() -> None:
    rnd = random.Random(7)
    spans = []
    for _ in range(14):
        size = rnd.randint(14, 54)
        spans.append(f'<span style="left:{rnd.randint(2, 96)}%;width:{size}px;height:{size}px;'
                     f'animation-duration:{rnd.randint(12, 26)}s;animation-delay:-{rnd.randint(0, 20)}s"></span>')
    html(STYLE + f'<div class="bubbles">{"".join(spans)}</div>')


def render_hero() -> None:
    html("""
    <div class="hero">
      <span class="sticker s1">AI Powered</span>
      <span class="sticker s2">CNN · Deep Learning</span>
      <span class="swim" style="top:22%;animation-duration:15s"><b>🐋</b></span>
      <span class="swim" style="top:58%;animation-duration:22s;animation-delay:-8s"><b>🐠</b></span>
      <span class="swim" style="top:36%;animation-duration:20s;animation-delay:-5s;"><b>🦈</b></span>
      <span class="swim" style="top:40%;animation-duration:28s;animation-delay:-14s;font-size:1.3rem"><b>🐡</b></span>
      <div class="eyebrow">KELOMPOK 07 · COMPUTER VISION</div>
      <h1>Deteksi Kesegaran Ikan</h1>
      <p class="tagline"><span class="typing">Segar atau Tidak Segar?</span></p>
      <p class="sub">Unggah foto ikan dan model CNN langsung menilai kesegarannya dalam hitungan detik.</p>
      <svg class="wave" viewBox="0 0 2400 40" preserveAspectRatio="none">
        <path d="M0 20 Q150 0 300 20 T600 20 T900 20 T1200 20 T1500 20 T1800 20 T2100 20 T2400 20 V40 H0Z" fill="#dff1ff"/>
      </svg>
    </div>""")


def render_team() -> None:
    members = "".join(
        f'<div class="member" style="animation-delay:{0.25 + i * 0.15}s"><div class="avatar">{name[0]}</div>'
        f'<div><div class="mname">{name}</div><div class="nim">NIM {nim}</div></div></div>'
        for i, (name, nim) in enumerate(TEAM))
    html(f"""
    <div class="clip">
      <i class="tape t1"></i><i class="tape t2"></i>
      <h3>📋 TIM CAPSTONE</h3>
      <div class="row"><span class="k">Kelompok</span><span>07</span></div>
      <div class="row"><span class="k">Kampus</span><span>{CAMPUS}</span></div>
      <div class="row"><span class="k">Topik</span><span>Deteksi Kesegaran Ikan (Klasifikasi CNN)</span></div>
      <div class="members">{members}</div>
      <span class="sticker s3">🐋 Fresh!</span>
    </div>""")


def arcade(inner: str, state: str = "") -> str:
    return (f'<div class="arcade"><div class="marquee"><span>★ FISH FRESHNESS DETECTOR ★ INSERT PHOTO TO PLAY ★ '
            f'KELOMPOK 07 ★</span></div><div class="screen {state}">{inner}</div>'
            '<div class="controls"><div class="joy"></div><div class="btns"><i></i><i></i><i></i><i></i></div></div></div>')


IDLE_SCREEN = arcade('<div class="idle"><div class="fish">🐋🦈🐠</div><div class="big">INSERT FISH PHOTO</div>'
                     '<div class="blink">▶ UNGGAH FOTO / KAMERA UNTUK MULAI</div></div>')


def result_screen(label: str, conf: float, probs, classes) -> str:
    state = "ok" if is_fresh(label) else "bad"
    bars = "".join(
        f'<div class="bar"><span class="n">{c}</span><div class="track"><div class="fill {"" if is_fresh(c) else "bad"}" '
        f'style="--w:{p * 100:.1f}%"></div></div><span class="p">{p * 100:.1f}%</span></div>'
        for c, p in zip(classes, probs))
    inner = (f'<div class="res"><svg class="ring" viewBox="0 0 120 120"><circle class="ring-bg" cx="60" cy="60" r="54"/>'
             f'<circle class="ring-fg" cx="60" cy="60" r="54" style="--off:{RING_LEN * (1 - conf):.2f}"/>'
             f'<text class="ring-txt" x="60" y="66" text-anchor="middle">{conf * 100:.0f}%</text></svg>'
             f'<div><div>HASIL DETEKSI</div><div class="verdict">{label.upper()}</div>'
             f'<div>KEYAKINAN {conf * 100:.1f}%</div></div></div><div class="bars">{bars}</div>')
    return arcade(inner, state)


def verdict_note(label: str, conf: float, threshold: float) -> None:
    if is_fresh(label):
        html('<div class="note ok">☑️ <b>Ikan terlihat segar.</b> Tetap simpan di suhu dingin '
             'dan olah secepatnya untuk menjaga mutunya.</div>')
    else:
        html('<div class="note bad">⚠️ <b>Ikan terindikasi tidak segar.</b> Sebaiknya tidak dikonsumsi; '
             'periksa juga bau dan tekstur daging secara langsung.</div>')
    if conf < threshold:
        html('<div class="note warn">🤔 <b>Model kurang yakin.</b> Coba foto ulang dari atas dengan cahaya cukup '
             'dan seluruh badan ikan terlihat.</div>')


def render_stats() -> None:
    hist = st.session_state.history
    fresh = sum(is_fresh(h["label"]) for h in hist)
    html(f'<div class="stats"><div class="stat"><b>{len(hist)}</b>Total deteksi</div>'
         f'<div class="stat" style="animation-delay:.1s"><b>{fresh}</b>Segar ✅</div>'
         f'<div class="stat" style="animation-delay:.2s"><b>{len(hist) - fresh}</b>Tidak segar ❎</div></div>')


# ============================================================ TAB
def tab_detect(model, classes, threshold: float, celebrate: bool) -> None:
    mode = st.radio("Sumber foto", ["📥 Unggah foto", "📸 Kamera"], horizontal=True, label_visibility="collapsed")
    source = (st.file_uploader("Pilih foto ikan", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
              if mode.startswith("📥") else st.camera_input("Ambil foto ikan", label_visibility="collapsed"))

    if source is None:
        html(IDLE_SCREEN)
        return
    try:
        image = Image.open(source)
        image.load()
    except Exception:
        st.error("File tidak dapat dibaca sebagai gambar. Coba foto lain (JPG/PNG).")
        return

    key = hashlib.md5(source.getvalue()).hexdigest()
    left, right = st.columns([1, 1.3], gap="medium")
    with left:
        st.image(image)

    with right:
        if key not in st.session_state.results:  # foto baru -> jalankan model
            slot = st.empty()
            slot.markdown('<div class="loading"><div class="f">🐋</div><br>Menganalisis foto ikan...</div>',
                          unsafe_allow_html=True)
            probs = model.predict(preprocess(image), verbose=0)[0]
            time.sleep(0.8)  
            slot.empty()
            idx = int(np.argmax(probs))
            st.session_state.results[key] = {"label": classes[idx], "conf": float(probs[idx]), "probs": probs.tolist()}
            thumb = image.convert("RGB")
            thumb.thumbnail((220, 220))
            st.session_state.history.insert(0, {"time": datetime.now().strftime("%H:%M:%S"), "label": classes[idx],
                                                "conf": float(probs[idx]), "thumb": thumb})
            del st.session_state.history[MAX_HISTORY:]
            if celebrate and is_fresh(classes[idx]) and probs[idx] >= threshold:
                st.balloons()

        res = st.session_state.results[key]
        html(result_screen(res["label"], res["conf"], res["probs"], classes))
        verdict_note(res["label"], res["conf"], threshold)


def tab_guide() -> None:
    st.markdown("#### Cara menilai ikan segar")
    st.caption("Mengacu pada penilaian organoleptik SNI 2729:2013.")
    cells = ['<div class="h">Parameter</div><div class="h">✅ Segar</div><div class="h b">❎ Tidak segar</div>']
    for i, (k, fresh, stale) in enumerate(COMPARE):
        d = f"animation-delay:{0.1 * (i + 1):.1f}s"
        cells.append(f'<div class="k" style="{d}">{k}</div><div style="{d}">{fresh}</div><div style="{d}">{stale}</div>')
    html(f'<div class="cmp">{"".join(cells)}</div>')
    html('<div class="note warn">ℹ️ Model hanya melihat <b>foto tampak atas</b>, sehingga insang tidak ikut dinilai. '
         'Gunakan hasil sebagai alat bantu, bukan pengganti pemeriksaan langsung.</div>')


def tab_model(model, classes) -> None:
    st.markdown("#### Bagaimana model bekerja")
    steps = ["📷 Foto ikan", f"🔧 Resize {IMG}×{IMG}", "🧠 CNN", "📊 Softmax", "🏷️ Label + keyakinan"]
    flow = '<span>➜</span>'.join(f'<div style="animation-delay:{0.12 * i:.2f}s">{s}</div>' for i, s in enumerate(steps))
    html(f'<div class="flow">{flow}</div>')
    c1, c2, c3 = st.columns(3)
    c1.metric("Arsitektur", model.name)
    c2.metric("Parameter", f"{model.count_params():,}")
    c3.metric("Kelas", " / ".join(classes))

    st.markdown("#### Hasil pengujian")
    shown = False
    for path, title in [("ringkasan_akurasi_csv.csv", "Akurasi training & validasi (dari CSV log)"),
                        ("ringkasan_uji_test.csv", "Akurasi data uji (total & per kelas)")]:
        if os.path.exists(path):
            shown = True
            st.caption(title)
            df = pd.read_csv(path, index_col=0)
            st.dataframe(df.style.format({c: "{:.2%}" for c in df.select_dtypes("number").columns if c != "Epoch"}))
    for path in sorted(glob.glob("confusion_matrix_*.png")):
        shown = True
        st.image(path, caption=os.path.basename(path), width=420)
    if not shown:
        st.info("Letakkan file `ringkasan_*.csv` dan `confusion_matrix_*.png` dari hasil training di folder "
                "aplikasi agar hasil pengujian tampil di sini.")


def tab_history() -> None:
    hist = st.session_state.history
    render_stats()
    if not hist:
        st.info("Belum ada deteksi. Coba unggah foto ikan di tab Deteksi.")
        return
    for start in range(0, min(len(hist), 6), 3):
        for col, h in zip(st.columns(3), hist[start:start + 3]):
            with col:
                st.image(h["thumb"])
                icon = "✅" if is_fresh(h["label"]) else "❎"
                st.markdown(f"**{icon} {h['label']}** · {h['conf']:.0%} · {h['time']}")
    df = pd.DataFrame([{k: v for k, v in h.items() if k != "thumb"} for h in hist])
    st.dataframe(df.rename(columns={"time": "Waktu", "label": "Hasil", "conf": "Keyakinan"})
                   .style.format({"Keyakinan": "{:.1%}"}), hide_index=True)
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Unduh riwayat (CSV)", df.to_csv(index=False).encode("utf-8"), "riwayat_deteksi.csv", "text/csv")
    if c2.button("🗑️ Hapus riwayat"):
        st.session_state.history, st.session_state.results = [], {}
        st.rerun()


# ============================================================ MAIN
def main() -> None:
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("results", {})
    st.session_state.setdefault("fact", random.choice(FACTS))

    with st.sidebar:
        st.markdown("### ⚙️ Pengaturan")
        threshold = st.slider("Ambang keyakinan", 0.50, 0.95, 0.70, 0.05,
                              help="Hasil di bawah nilai ini ditandai 'model kurang yakin'.")
        celebrate = st.toggle("Efek perayaan 🎈", value=True)
        st.markdown("---")
        st.markdown("**Tips foto**\n\n- Ambil dari atas (*top view*)\n- Latar polos, cahaya cukup\n- Seluruh badan ikan terlihat")
        st.markdown("---")
        for name, nim in TEAM:
            st.caption(f"{name} · {nim}")

    render_background()
    render_hero()
    html(f'<div class="fact">💡 <b>Tahukah kamu?</b> {st.session_state.fact}</div>')
    render_team()

    if not (os.path.exists(MODEL_PATH) and os.path.exists(CLASSES_PATH)):
        st.error(f"File `{MODEL_PATH}` atau `{CLASSES_PATH}` tidak ditemukan di folder aplikasi.")
        st.stop()
    model, classes = load_model()

    t1, t2, t3, t4 = st.tabs(["🔍 Deteksi", "🔖 Panduan", "🧠 Tentang Model", "🕘 Riwayat"])
    with t1:
        tab_detect(model, classes, threshold, celebrate)
    with t2:
        tab_guide()
    with t3:
        tab_model(model, classes)
    with t4:
        tab_history()

    html(f'<div class="footer">Dibuat dengan (つ｡˃ ᵕ ˂)つ ❤️️ oleh Kelompok 07 · {" & ".join(n for n, _ in TEAM)} · {CAMPUS}</div>')


main()
