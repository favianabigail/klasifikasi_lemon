import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
	page_title = "Ulangan Klasifikasi Lemon",
	page_icon = ":lemon:"
)

model = joblib.load("klasifikasi_lemon.joblib")

st.title(":lemon: Ulangan klasifikasi jeruk")
st.markdown("Aplikasi machine learning classification untuk memprediksi kualitas lemon")


diameter = st.slider("Diameter",1.0,10.2,5.7)
berat = st.slider("Berat",105.2,80.4,125.0)
tebal_kulit = st.slider("Tebal Kulit",3.6,5.1,4.7)
kadar_gula =  st.slider("Kadar Gula",0.5,4.2,8.5)
asal_daerah = st.pills("Asal Daerah", ["California","Medan","Malang"], default="California")
musim_panen = st.pills("Musim Panen", ["Puncak","Awal","Akhir"], default="Puncak")
warna = st.pills("Warna",["Hijau pekat","Kuning kehijauan","Kuning cerah"],default="Hijau pekat")

if st.button("Prediksi", type="primary"):
	data_baru = pd.DataFrame([[diameter,berat,tebal_kulit,kadar_gula,asal_daerah,musim_panen,warna]],
	columns=["diameter","berat","tebal_kulit","kadar_gula","asal_daerah","musim_panen","warna"])
	prediksi = model.predict(data_baru)[0]
	presentase = max(model.predict_proba(data_baru)[0])
	st.success(f"model memprediksi **{prediksi}** dengan keyakinan presentase**{presentase*100:.2f}%**")
	st.balloons()

st.divider()
st.caption("Dibuat dengan :lemon: oleh **Favian**")