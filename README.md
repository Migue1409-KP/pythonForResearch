# Python for Research — Final Repository

This repository contains all the projects developed during the **Python for Research** course.  
Across six projects (four regular, one midterm, and one final term), different topics were explored — from digital image processing and signal analysis to sentiment classification and multimodal data integration.

---

## 📂 Repository Structure

```

E:.
|   .gitignore
|   requirements.txt
|
+---finalterm
|   |   Final Project.pdf
|   |   index.ipynb
|   |   index.py
|   |   PythonForResearchFinalTerm.pdf
|   |
|   +---data
|   |   +---audio
|   |   +---img
|   |   ---text
|   |
|   ---outputs
|       |   report.pdf
|       |   summary.csv
|       ---plots
|
+---midterm
|       audio.wav
|       final_output.mp4
|       image2.jpg
|       index.ipynb
|       Midterm Project.pdf
|       PythonForResearchProjectMidterm.pdf
|       temp_output.mp4
|
+---project1
|   |   Counting Objects.pdf
|   |   index.ipynb
|   |   PythonForResearchProject1.pdf
|   ---data
|
+---project2
|       index.ipynb
|       Project 2.pdf
|       PythonForResearchProject2.pdf
|       voice_sample.wav
|       voice_sample_english.wav
|
+---project3
|       full-corpus.csv
|       index.ipynb
|       PythonForResearchProject3.pdf
|       Text processing projects.pdf
|
---project4
|       Data processing projects.pdf
|       G10021-noram-stp-1959-2009.v01r00.nc
|       generateCSV.py
|       index.ipynb
|       nasa_precip_temp_sample.csv
|       PythonForResearchProject4.pdf

```

---

## Projects Summary

### 🧮 **Project 1 – Counting Objects**
**Focus:** Image segmentation and object detection using OpenCV and watershed algorithm.  
**Goal:** Automatically count the number of seeds in digital images.  
**Techniques:** Thresholding, morphological operations, contour detection, accuracy metric.

---

### 🎙️ **Project 2 – Digital Analysis of Voice Signals**
**Focus:** Audio signal processing and Fourier Transform.  
**Goal:** Record and digitize a voice signal to analyze its frequency spectrum.  
**Techniques:** Sampling, quantization, FFT, histogram visualization, frequency estimation.

---

### 💬 **Project 3 – Sentiment Analysis of Social Media Posts**
**Focus:** Natural language processing and sentiment classification.  
**Goal:** Analyze social media text data and classify it as positive, negative, or neutral.  
**Techniques:** Text cleaning, lemmatization, VADER, CNN model comparison, word clouds, trend analysis.

---

### 🌎 **Project 4 – NASA Earth Observation Data Analysis**
**Focus:** Climate data analysis using NASA Earthdata (NSIDC).  
**Goal:** Study temperature and precipitation trends across North America (1959–2009).  
**Techniques:** NetCDF data extraction, pandas/xarray processing, geospatial visualization, heatmaps, and correlation analysis.

---

### 🎧 **Midterm Project – Image–Audio Synchronizer (Visual Equalizer)**
**Focus:** Audio–visual synchronization and creative signal mapping.  
**Goal:** Create a dynamic video where image tiles move in sync with the music.  
**Techniques:** Librosa for audio feature extraction, OpenCV for video generation, amplitude mapping, and visual animation.

---

### 🧩 **Final Term Project – Multimodal Media Classifier**
**Focus:** Integration of image, audio, and text analysis.  
**Goal:** Build a unified classifier that extracts main features from different media types and generates a full analytical report.  
**Techniques:** Feature extraction (brightness, RMS energy, sentiment polarity), visualization with Matplotlib, WordClouds, and automated PDF reporting with ReportLab.

---

## Technologies and Libraries Used
- **Core:** Python 3.10+, NumPy, Pandas  
- **Visualization:** Matplotlib, Seaborn  
- **Image Processing:** OpenCV, PIL  
- **Audio Processing:** Librosa, PyDub  
- **Text Analysis:** NLTK, TextBlob, WordCloud  
- **Geospatial Data:** GeoPandas, Xarray  
- **Reporting:** ReportLab  
- **Deep Learning (optional):** TensorFlow / Keras (for CNN sentiment model)

---

## Skills Developed
- Multimodal data processing (image, audio, text)
- Data cleaning and transformation
- Feature extraction and interpretation
- Model evaluation and visualization
- Automated reporting and reproducible pipelines

---

## Author
**Name:** Miguel Angel Mosquera Grisales 
**Course:** Python for Research  
**Role:** Full Stack Developer / Data Science Student  
**Institution:** Universidad Cátolica de Oriente

---

## License
This repository is for academic and research purposes only.  
All datasets used belong to their respective sources (NASA, NSIDC, Kaggle, and public repositories).