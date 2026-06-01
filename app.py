import streamlit as st
import pickle
import numpy as np

# 1. Load Model yang sudah ditraining
# Pastikan file model.pkl berada di folder yang sama dengan app.py
try:
    with open('model.pkl', 'rb') as file:
        model = pickle.load(file)
except FileNotFoundError:
    st.error("File model.pkl tidak ditemukan! Pastikan model sudah ada di folder ini.")

# 2. Buat Judul dan Deskripsi Aplikasi
st.title("Aplikasi Prediksi Sederhana 🚀")
st.write("Aplikasi ini dibuat menggunakan Streamlit untuk mendemonstrasikan deployment model machine learning.")

# 3. Buat Input Form untuk Pengguna
st.header("Masukkan Data Pasien / Pelanggan")

# Contoh input (Sesuaikan dengan fitur yang digunakan saat training model)
fitur_1 = st.number_input("Masukkan Fitur 1 (Contoh: Umur)", min_value=0, max_value=100, value=25)
fitur_2 = st.number_input("Masukkan Fitur 2 (Contoh: Gaji)", min_value=0, value=5000000)

# 4. Tombol Prediksi
if st.button("Prediksi Sekarang"):
    # Siapkan data input menjadi array numpy 2D (sesuai format Scikit-Learn)
    data_input = np.array([[fitur_1, fitur_2]])
    
    # Lakukan prediksi
    hasil_prediksi = model.predict(data_input)
    
    # Tampilkan hasil
    st.success(f"Hasil Prediksi: {hasil_prediksi[0]}")
    st.balloons() # Animasi balon saat berhasil