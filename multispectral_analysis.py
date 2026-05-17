import numpy as np
import matplotlib.pyplot as plt
import tifffile
from sklearn.cluster import KMeans

# Görüntüyü ekranda daha net gösterebilmek için uygulanan normalizasyon fonksiyonu
# Çok parlak veya çok karanlık piksellerin (outliers) görüntüyü bozmaması için %2 ve %98 değerlerini kullanıyoruz
def normalize_band(band):
    p2, p98 = np.percentile(band, (2, 98))
    # Değerleri 0 ile 1 arasına sıkıştırıyoruz (matplotlib imshow, rgb için 0-1 arası değer bekler)
    return np.clip((band - p2) / (p98 - p2 + 1e-8), 0, 1)

def main():
    print("Görüntü yükleniyor...")
    
    # ---------------------------------------------------------
    # 1. GÖRÜNTÜYÜ OKUMA VE BANTLARA AYIRMA
    # ---------------------------------------------------------
    # Multispektral .tif görüntüsünü okuyoruz. 
    # (cv2 veya PIL yerine tiff formatıyla daha uyumlu çalışan tifffile kütüphanesini tercih ettik)
    image_path = 'multispectral.tif'
    img = tifffile.imread(image_path)
    
    # Görüntünün boyutlarını (yükseklik, genişlik) ve kaç banttan oluştuğunu alıyoruz
    h, w, bands = img.shape
    print(f"Görüntü boyutları: {h}x{w}, Bant sayısı: {bands}")
    
    # Veri setinin 4 banda sahip olduğu varsayımıyla (Red, Green, Blue, NIR)
    # Numpy array'den bantları sırasıyla değişkenlere atıyoruz.
    red = img[:, :, 0]   # 1. Bant: Kırmızı (Red)
    green = img[:, :, 1] # 2. Bant: Yeşil (Green)
    blue = img[:, :, 2]  # 3. Bant: Mavi (Blue)
    nir = img[:, :, 3]   # 4. Bant: Yakın Kızılötesi (NIR)
    
    # ---------------------------------------------------------
    # 2. K-MEANS KÜMELEME (LAND COVER CLASSIFICATION)
    # ---------------------------------------------------------
    print("K-Means kümeleme algoritması çalıştırılıyor...")
    
    # KMeans algoritması (n_örnekler, n_özellikler) şeklinde 2 boyutlu bir matris bekliyor.
    # Görüntümüz 3 boyutlu (h, w, 4) olduğu için pikselleri düzleştiriyoruz (reshape).
    # Sonuçta (h*w, 4) boyutunda, her satırı bir pikseli temsil eden bir matris elde ediyoruz.
    pixels = img.reshape(-1, 4)
    
    # K-Means modelini başlatıyoruz (k=5)
    # Mesafe metriği olarak sklearn varsayılan değeri olan Öklid (Euclidean) mesafesi kullanılmaktadır.
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    
    # Modeli eğitip her bir pikselin hangi kümeye (arazi sınıfına) ait olduğunu tahmin ediyoruz.
    labels = kmeans.fit_predict(pixels)
    
    # Tahmin edilen etiketleri tekrar görselleştirebilmek için orijinal boyutlarına (h, w) geri çeviriyoruz.
    kmeans_image = labels.reshape(h, w)
    
    # ---------------------------------------------------------
    # 3. NDVI (NORMALIZE EDİLMİŞ FARK BİTKİ İNDEKSİ) HESAPLAMA
    # ---------------------------------------------------------
    print("NDVI değerleri hesaplanıyor...")
    # NDVI Formülü: (NIR - Red) / (NIR + Red)
    # Taşmaları (overflow) engellemek için işlem öncesi değerleri float tipine çeviriyoruz.
    red_float = red.astype(float)
    nir_float = nir.astype(float)
    
    # Paydanın sıfır olduğu durumlarda ZeroDivisionError almamak için np.divide'ın güvenli bölme özelliğini kullanıyoruz.
    ndvi = np.divide(nir_float - red_float, nir_float + red_float, 
                     out=np.zeros_like(nir_float), where=(nir_float + red_float) != 0)
    
    # ---------------------------------------------------------
    # 4. BANTLAR ARASI KORELASYON MATRİSİ (CORRELATION MATRIX)
    # ---------------------------------------------------------
    print("Korelasyon matrisi hesaplanıyor...")
    # np.corrcoef fonksiyonu değişkenleri satırlarda beklediği için piksellerin transpozesini (.T) alıyoruz.
    corr_matrix = np.corrcoef(pixels.T)
    
    # ---------------------------------------------------------
    # 5. DOĞAL RENKLİ (RGB) GÖRÜNTÜ OLUŞTURMA
    # ---------------------------------------------------------
    # Gözümüzün algıladığı doğal renkleri elde etmek için Red, Green ve Blue bantlarını birleştiriyoruz.
    # Renklerin daha dengeli görünmesi için normalize_band fonksiyonundan geçiriyoruz.
    rgb_combined = np.dstack((normalize_band(red), normalize_band(green), normalize_band(blue)))
    
    # ---------------------------------------------------------
    # 6. GÖRSELLEŞTİRME VE ÇIKTILAR (DASHBOARD)
    # ---------------------------------------------------------
    print("Görseller ekrana çizdiriliyor...")
    
    # 2 satır ve 4 sütunlu (toplam 8 pencereli) genel analiz paneli oluşturuyoruz.
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle('Multispektral Görüntü Analizi ve Arazi Örtüsü Sınıflandırması', fontsize=18, fontweight='bold')
    
    # --- 1. SATIR: TEKLİ BANTLAR ---
    
    # 1. Kırmızı (Red) Bant
    im1 = axes[0, 0].imshow(red, cmap='Reds')
    axes[0, 0].set_title('Red (Kırmızı) Bant')
    plt.colorbar(im1, ax=axes[0, 0], fraction=0.046, pad=0.04)
    axes[0, 0].axis('off')
    
    # 2. Yeşil (Green) Bant
    im2 = axes[0, 1].imshow(green, cmap='Greens')
    axes[0, 1].set_title('Green (Yeşil) Bant')
    plt.colorbar(im2, ax=axes[0, 1], fraction=0.046, pad=0.04)
    axes[0, 1].axis('off')
    
    # 3. Mavi (Blue) Bant
    im3 = axes[0, 2].imshow(blue, cmap='Blues')
    axes[0, 2].set_title('Blue (Mavi) Bant')
    plt.colorbar(im3, ax=axes[0, 2], fraction=0.046, pad=0.04)
    axes[0, 2].axis('off')
    
    # 4. NIR (Yakın Kızılötesi) Bant
    im4 = axes[0, 3].imshow(nir, cmap='gray')
    axes[0, 3].set_title('NIR (Yakın Kızılötesi) Bant')
    plt.colorbar(im4, ax=axes[0, 3], fraction=0.046, pad=0.04)
    axes[0, 3].axis('off')
    
    # --- 2. SATIR: ANALİZ VE İŞLENMİŞ GÖRÜNTÜLER ---
    
    # 5. RGB Birleştirilmiş Görüntü
    axes[1, 0].imshow(rgb_combined)
    axes[1, 0].set_title('RGB Görüntü (Doğal Renk)')
    axes[1, 0].axis('off')
    
    # 6. K-Means Kümeleme (k=5)
    # Sınıfları birbirinden rahat ayırmak için kategorik renk paleti (tab10) tercih ettik.
    im5 = axes[1, 1].imshow(kmeans_image, cmap='tab10')
    axes[1, 1].set_title('K-Means Kümeleme (k=5)')
    plt.colorbar(im5, ax=axes[1, 1], fraction=0.046, pad=0.04, ticks=range(5))
    axes[1, 1].axis('off')
    
    # 7. Korelasyon Matrisi (Correlation Matrix)
    # Değerleri -1 ile +1 arasında göstermek için 'coolwarm' paleti kullandık.
    im6 = axes[1, 2].imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
    axes[1, 2].set_title('Bantlar Arası Korelasyon Matrisi')
    
    labels_names = ['Red', 'Green', 'Blue', 'NIR']
    axes[1, 2].set_xticks(np.arange(len(labels_names)))
    axes[1, 2].set_yticks(np.arange(len(labels_names)))
    axes[1, 2].set_xticklabels(labels_names)
    axes[1, 2].set_yticklabels(labels_names)
    
    # Rakamları matrisin üzerine yazdırıyoruz (Okunabilirlik için siyah/beyaz zıtlığı kullanıyoruz)
    for i in range(len(labels_names)):
        for j in range(len(labels_names)):
            text_color = "black" if -0.5 < corr_matrix[i, j] < 0.5 else "white"
            axes[1, 2].text(j, i, f"{corr_matrix[i, j]:.2f}", ha="center", va="center", color=text_color)
    
    plt.colorbar(im6, ax=axes[1, 2], fraction=0.046, pad=0.04)
    
    # 8. NDVI Görüntüsü
    # Bitki örtüsü yoğunluğunu belirtmek için kırmızıdan yeşile giden (RdYlGn) paleti seçtik.
    im7 = axes[1, 3].imshow(ndvi, cmap='RdYlGn', vmin=-1, vmax=1)
    axes[1, 3].set_title('NDVI Görüntüsü')
    plt.colorbar(im7, ax=axes[1, 3], fraction=0.046, pad=0.04)
    axes[1, 3].axis('off')
    
    # Grafiklerin üst üste binmemesi için boşluk ayarı yapıyoruz
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    
    # Analiz sonuçlarını PNG formatında kaydediyoruz
    plt.savefig('dashboard_sonuclari.png', dpi=300, bbox_inches='tight')
    
    # Grafiği ekrana yansıtıyoruz
    plt.show()

if __name__ == '__main__':
    main()
