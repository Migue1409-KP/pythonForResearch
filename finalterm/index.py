#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multimodal Media Classifier
- Images: brightness, colorfulness, edges
- Audio: duration, RMS energy, spectral centroid (if librosa), tempo (if librosa), ZCR
- Text: tokens, length, very simple lexicon-based sentiment
Outputs:
- outputs/summary.csv
- outputs/plots/*.png
- outputs/report.txt
"""
import os
import re
import math
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet


# Try image libs
try:
    import cv2
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False

from PIL import Image

# Try audio libs
try:
    import librosa
    import librosa.display  # noqa: F401
    HAS_LIBROSA = True
except Exception:
    HAS_LIBROSA = False

try:
    from scipy.io import wavfile
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

# ----------------------------
# Paths
# ----------------------------
BASE_DIR = Path('.')
DATA_DIR = BASE_DIR / 'data'
IMG_DIR = DATA_DIR / 'img'
AUD_DIR = DATA_DIR / 'audio'
TXT_DIR = DATA_DIR / 'text'
OUT_DIR = BASE_DIR / 'outputs'
PLOTS_DIR = OUT_DIR / 'plots'

for p in [OUT_DIR, PLOTS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# ----------------------------
# Helper: simple sentiment lexicon (tiny demo list)
# ----------------------------
POS_WORDS = set('good great awesome happy love excellent amazing fantastic positive nice cool win bueno genial increíble feliz amor excelente maravilloso fantástico positivo lindo padre ganar'.split())
NEG_WORDS = set('bad worse worst sad hate terrible awful negative poor angry fail malo peor pésimo triste odio terrible horrible negativo pobre enojado fallar'.split())

def simple_sentiment(text: str) -> Tuple[float, str]:
    tokens = re.findall(r"[A-Za-z']+", (text or '').lower())
    if not tokens:
        return 0.0, 'neutral'
    pos = sum(1 for t in tokens if t in POS_WORDS)
    neg = sum(1 for t in tokens if t in NEG_WORDS)
    score = (pos - neg) / max(1, len(tokens))
    if score > 0.02:
        label = 'positive'
    elif score < -0.02:
        label = 'negative'
    else:
        label = 'neutral'
    return float(score), label

# ----------------------------
# Image features
# ----------------------------
def image_features(path: Path) -> Dict[str, Any]:
    try:
        if HAS_CV2:
            img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("cv2 could not load")
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            img_pil = Image.open(path).convert('RGB')
            img_rgb = np.array(img_pil)
            gray = np.dot(img_rgb[...,:3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)

        brightness = float(np.mean(gray))  # 0-255
        # colorfulness (Hasler–Süsstrunk metric simplified)
        r, g, b = img_rgb[...,0], img_rgb[...,1], img_rgb[...,2]
        rg = (r - g).astype(np.float32)
        yb = ((r + g)/2 - b).astype(np.float32)
        colorfulness = float(np.sqrt(np.std(rg)**2 + np.std(yb)**2) + 0.3*np.sqrt(np.mean(rg)**2 + np.mean(yb)**2))

        # edges (Canny if cv2, otherwise Sobel magnitude)
        if HAS_CV2:
            edges = cv2.Canny(gray, 100, 200)
            edge_density = float(np.mean(edges > 0))
        else:
            # simple sobel
            sx = np.array([[-1,0,1],[-2,0,2],[-1,0,1]])
            sy = np.array([[-1,-2,-1],[0,0,0],[1,2,1]])
            from scipy.signal import convolve2d as conv2
            gx = conv2(gray, sx, mode='same', boundary='symm')
            gy = conv2(gray, sy, mode='same', boundary='symm')
            mag = np.hypot(gx, gy)
            edge_density = float(np.mean(mag > np.percentile(mag, 90)))

        # classification (very simple rules)
        img_class = 'Colorful' if colorfulness > 30 else ('Bright' if brightness > 160 else 'Dark')

        return {
            'media_type': 'image',
            'path': str(path),
            'brightness': brightness,
            'colorfulness': colorfulness,
            'edge_density': edge_density,
            'class': img_class
        }
    except Exception as e:
        return {'media_type':'image','path':str(path),'error':str(e)}

# ----------------------------
# Audio features
# ----------------------------
def audio_features(path: Path) -> Dict[str, Any]:
    try:
        sr_target = 22050
        duration = None
        rms = None
        zcr = None
        centroid = None
        tempo = None

        if HAS_LIBROSA:
            y, sr = librosa.load(path, sr=sr_target, mono=True)
            duration = float(len(y)/sr)
            rms = float(np.mean(librosa.feature.rms(y=y)))
            zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))
            centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
            try:
                tempo_val, _ = librosa.beat.beat_track(y=y, sr=sr)
                tempo = float(tempo_val)
            except Exception:
                tempo = None
        elif HAS_SCIPY:
            sr, y = wavfile.read(path)
            y = y.astype(np.float32)
            if y.ndim == 2:  # stereo to mono
                y = y.mean(axis=1)
            duration = float(len(y)/sr)
            # normalize
            y = y / (np.max(np.abs(y)) + 1e-9)
            rms = float(np.sqrt(np.mean(y**2)))
            zcr = float(np.mean((y[:-1] * y[1:]) < 0))
            centroid = None
            tempo = None
        else:
            raise RuntimeError("No audio backend available (librosa or scipy).")

        # simple class rule
        energy_norm = (rms or 0.0)
        if energy_norm > 0.1 or (tempo and tempo > 110):
            aclass = 'High energy'
        elif energy_norm < 0.05:
            aclass = 'Low energy'
        else:
            aclass = 'Balanced'

        return {
            'media_type': 'audio',
            'path': str(path),
            'duration_sec': duration,
            'rms': rms,
            'zcr': zcr,
            'spectral_centroid': centroid,
            'tempo_bpm': tempo,
            'class': aclass
        }
    except Exception as e:
        return {'media_type':'audio','path':str(path),'error':str(e)}

# ----------------------------
# Text features
# ----------------------------
def text_features(path: Path) -> Dict[str, Any]:
    try:
        text = Path(path).read_text(encoding='utf-8', errors='ignore')
        tokens = re.findall(r"[A-Za-z']+", text.lower())
        length = len(tokens)
        uniq = len(set(tokens))
        score, label = simple_sentiment(text)
        tclass = {'positive':'Positive', 'negative':'Negative', 'neutral':'Neutral'}[label]
        return {
            'media_type': 'text',
            'path': str(path),
            'tokens': length,
            'unique_tokens': uniq,
            'sentiment_score': score,
            'class': tclass
        }
    except Exception as e:
        return {'media_type':'text','path':str(path),'error':str(e)}

# ----------------------------
# Scan and process
# ----------------------------
def scan_and_process() -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    # images
    if IMG_DIR.exists():
        for ext in ('*.jpg','*.jpeg','*.png','*.bmp','*.tif','*.tiff'):
            for p in IMG_DIR.glob(ext):
                rows.append(image_features(p))

    # audio
    if AUD_DIR.exists():
        for ext in ('*.wav','*.mp3','*.flac','*.ogg','*.m4a'):
            for p in AUD_DIR.glob(ext):
                rows.append(audio_features(p))

    # text
    if TXT_DIR.exists():
        for ext in ('*.txt','*.csv','*.md'):
            for p in TXT_DIR.glob(ext):
                rows.append(text_features(p))

    df = pd.DataFrame(rows)
    return df

# ----------------------------
# Visualizations
# ----------------------------
def make_plots(df: pd.DataFrame):
    # bar: counts by media type
    plt.figure(figsize=(6,4))
    sns.countplot(data=df, x='media_type')
    plt.title('Files by Media Type')
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'counts_by_media_type.png', dpi=150)
    plt.close()

    # image features
    df_img = df[df['media_type']=='image'].dropna(subset=['brightness','colorfulness'])
    if not df_img.empty:
        plt.figure(figsize=(6,4))
        sns.scatterplot(data=df_img, x='brightness', y='colorfulness', hue='class')
        plt.title('Images: Brightness vs Colorfulness')
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / 'images_brightness_colorfulness.png', dpi=150)
        plt.close()

    # audio features
    df_aud = df[df['media_type']=='audio'].dropna(subset=['rms'])
    if not df_aud.empty:
        plt.figure(figsize=(6,4))
        sns.histplot(df_aud['rms'], bins=20, kde=True)
        plt.title('Audio: RMS Energy Distribution')
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / 'audio_rms_hist.png', dpi=150)
        plt.close()

    # text sentiment
    df_txt = df[df['media_type']=='text'].dropna(subset=['sentiment_score'])
    if not df_txt.empty:
        plt.figure(figsize=(6,4))
        sns.histplot(df_txt['sentiment_score'], bins=20, kde=True)
        plt.title('Text: Sentiment Score Distribution')
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / 'text_sentiment_hist.png', dpi=150)
        plt.close()

    # class counts overall
    if 'class' in df.columns:
        plt.figure(figsize=(7,4))
        sns.countplot(data=df, x='class', order=df['class'].value_counts().index)
        plt.title('Predicted Classes (All Media)')
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / 'class_counts_overall.png', dpi=150)
        plt.close()

# ----------------------------
# WordCloud generation
# ----------------------------
def generate_wordcloud(df_txt):
    try:
        from wordcloud import WordCloud
        text = " ".join(Path(p).read_text(encoding='utf-8', errors='ignore') for p in df_txt['path'])
        if not text.strip():
            print("⚠️ No text content for WordCloud.")
            return None
        wc = WordCloud(width=800, height=400, background_color='white').generate(text)
        wc_path = PLOTS_DIR / "wordcloud.png"
        wc.to_file(wc_path)
        print("✅ WordCloud saved at:", wc_path)
        return wc_path
    except Exception as e:
        print("⚠️ WordCloud generation failed:", e)
        return None

# ----------------------------
# PDF Report generation
# ----------------------------
def generate_pdf_report(df: pd.DataFrame):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import inch

        pdf_path = OUT_DIR / "report.pdf"
        doc = SimpleDocTemplate(str(pdf_path), pagesize=A4)
        styles = getSampleStyleSheet()
        story = []

        story.append(Paragraph("<b>Multimodal Media Classifier Report</b>", styles['Title']))
        story.append(Spacer(1, 12))
        story.append(Paragraph("This report summarizes the classification of images, audio, and text files.", styles['BodyText']))
        story.append(Spacer(1, 12))

        # Add summary stats
        story.append(Paragraph("<b>File Counts by Media Type:</b>", styles['Heading3']))
        story.append(Paragraph(df['media_type'].value_counts().to_frame().to_html(), styles['Code']))
        story.append(Spacer(1, 12))

        # Add class counts
        story.append(Paragraph("<b>Predicted Classes:</b>", styles['Heading3']))
        story.append(Paragraph(df['class'].value_counts().to_frame().to_html(), styles['Code']))
        story.append(Spacer(1, 12))

        # Add plots
        story.append(Paragraph("<b>Plots and Visualizations:</b>", styles['Heading3']))
        for img_path in sorted((PLOTS_DIR).glob("*.png")):
            story.append(RLImage(str(img_path), width=5.5*inch, height=3*inch))
            story.append(Spacer(1, 12))

        # Add wordcloud if available
        wc_path = PLOTS_DIR / "wordcloud.png"
        if wc_path.exists():
            story.append(Paragraph("<b>WordCloud:</b>", styles['Heading3']))
            story.append(RLImage(str(wc_path), width=5.5*inch, height=3*inch))

        doc.build(story)
        print("✅ PDF report generated:", pdf_path)
    except Exception as e:
        print("⚠️ PDF report generation failed:", e)

# ----------------------------
# Final Step (after plots)
# ----------------------------
def main():
    print("🔎 Scanning data folders:", IMG_DIR, AUD_DIR, TXT_DIR)
    df = scan_and_process()
    if df.empty:
        print("⚠️ No files found. Please add files to data/img, data/audio, data/text.")
        return
    df.to_csv(OUT_DIR / 'summary.csv', index=False)
    print("✅ Saved summary:", OUT_DIR / 'summary.csv')

    make_plots(df)

    # Generate WordCloud
    df_txt = df[df['media_type'] == 'text']
    if not df_txt.empty:
        generate_wordcloud(df_txt)

    # Generate PDF Report
    generate_pdf_report(df)

    print("✅ All tasks completed successfully.")

if __name__ == '__main__':
    main()
