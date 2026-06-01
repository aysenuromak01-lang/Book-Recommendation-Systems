import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.title("📚 Yapay Zeka Tabanlı Kitap Tavsiye Sistemi")
st.write("Okuduğunuz veya beğendiğiniz bir kitabı seçin; sistem size en benzer 5 kitap önerisinde bulunsun.")

# Gerekli Dosyaları Yükleme
@st.cache_resource
def load_assets():
    try:
        model = joblib.load("book_knn_model.pkl")
        titles_df = pd.read_csv("book_titles.csv")
        features_scaled = np.load("features_scaled.npy")
        return model, titles_df, features_scaled
    except:
        return None, None, None

model, titles_df, features_scaled = load_assets()

if model is not None:
    # 1. Kullanıcıya Kitap Arama ve Seçim Kutusu Sunma
    book_list = titles_df['title'].values
    selected_book = st.selectbox("Bir Kitap Seçin veya İsmini Yazın:", options=book_list)
    
    # 2. Tavsiye Motorunu Çalıştırma
    if st.button("Benzer Kitapları Öner"):
        # Seçilen kitabın veri setindeki satır indeksini bulma
        book_index = titles_df[titles_df['title'] == selected_book].index[0]
        
        # Seçilen kitabın özellik vektörünü alma
        book_features = features_scaled[book_index].reshape(1, -1)
        
        # KNN ile en yakın 6 komşuyu bulma (İlk komşu kitabın kendisidir)
        distances, indices = model.kneighbors(book_features)
        
        st.subheader(f"✨ '{selected_book}' Kitabını Sevenler Bunları da Beğendi:")
        
        # Önerilen kitapları ekrana listeleme (Kendisi hariç sonraki 5 kitap)
        for rank, idx in enumerate(indices[0][1:], start=1):
            recommended_title = titles_df.iloc[idx]['title']
            st.success(f"🎵 **{rank}. Öneri:** {recommended_title}")
else:
    st.error("Model dosyaları bulunamadı! Lütfen önce projeyi çalıştırıp `.pkl`, `.npy` ve `.csv` dosyalarını oluşturun.")
